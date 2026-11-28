"""Bảng 2 — KV profiling (KE_HOACH §4 bảng 2).

Ô cần đo: L ∈ {128, 512, 1024, 2048} × batch ∈ {1, 8} × cache ∈ {on, off} với các cột
TTFT / TPOT / tokens/s / VRAM peak. Dự đoán phải kiểm chứng được:

  * cache **bật**  -> TPOT gần như PHẲNG theo L (mỗi bước chỉ feed 1 token + đọc cache).
  * cache **tắt**  -> mỗi bước feed lại cả chuỗi -> thời gian tăng theo L, tổng O(L²).
  * KV GQA 12 KB/token -> @2048, batch 8 ≈ 201 MB (lớn hơn weights fp16 84 MB).

`gqa_vs_mha_row` dựng MHA (n_kv_head = n_head) bằng trọng số **ngẫu nhiên** nên hàng đó chỉ
có ý nghĩa về TỐC ĐỘ/VRAM — không dùng để so chất lượng (ghi rõ vào báo cáo).
"""

from __future__ import annotations

import time

import torch

from src.cache.kv_cache import KVCache
from src.eval.common import PeakVRAM, sync, time_call
from src.model.transformer import CausalLM

DEFAULT_LENGTHS = (128, 512, 1024, 2048)
DEFAULT_BATCHES = (1, 8)


def _ids(batch: int, L: int, vocab: int, device, seed: int = 1337) -> torch.Tensor:
    # Generator PHẢI cùng device với tensor: `torch.randint(..., generator=g_cpu, device='cuda')`
    # nổ ngay trên GPU ("Expected a 'cuda' device type for generator") — bug chỉ lộ khi chạy card.
    g = torch.Generator(device=torch.device(device)).manual_seed(seed)
    return torch.randint(0, vocab, (batch, L), generator=g, dtype=torch.long, device=device)


def _cache(cfg, capacity: int, batch: int, device, dtype) -> KVCache:
    return KVCache(n_layers=cfg.n_layer, n_kv_head=cfg.n_kv_head, head_dim=cfg.head_dim,
                   capacity=capacity, batch=batch, dtype=dtype, device=device)


@torch.no_grad()
def profile_case(model: CausalLM, L: int, batch: int, use_cache: bool, n_gen: int = 16,
                 warmup: int = 2, repeat: int = 5, seed: int = 1337) -> dict:
    """Đo đúng MỘT ô của bảng 2. Mọi số đều là median-of-5 sau warmup-2 (AGENTS §Quy trình.3)."""
    dev = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    cfg = model.cfg
    ids = _ids(batch, L, cfg.vocab_size, dev, seed)

    def prefill_once():
        cache = _cache(cfg, L, batch, dev, dtype) if use_cache else None
        model(ids, kv_cache=cache)

    t_prefill, _, _ = time_call(prefill_once, dev, warmup, repeat)

    # --- decode: prefill một lần (KHÔNG tính vào TPOT), rồi sinh n_gen token, đo từng bước
    def decode_run(n: int) -> list[float]:
        cache = _cache(cfg, L + n + 1, batch, dev, dtype) if use_cache else None
        seq = ids
        logits, _, _ = model(seq, kv_cache=cache)
        seq = torch.cat([seq, logits[:, -1, :].argmax(-1, keepdim=True)], dim=1)
        out: list[float] = []
        for _ in range(n):
            sync(dev)
            t0 = time.perf_counter()
            feed = seq[:, -1:] if use_cache else seq      # cache-off: feed lại cả chuỗi
            logits, _, _ = model(feed, kv_cache=cache)
            seq = torch.cat([seq, logits[:, -1, :].argmax(-1, keepdim=True)], dim=1)
            sync(dev)
            out.append(time.perf_counter() - t0)
        return out

    with PeakVRAM(dev) as peak:
        tpot, step_times = _median_steps(decode_run, dev, warmup, repeat, n_gen)

    kv_mb = (_cache(cfg, L, batch, dev, dtype).memory_bytes() / 2**20) if use_cache else 0.0
    return {
        "L": L,
        "batch": batch,
        "cache": "on" if use_cache else "off",
        "ttft_ms": t_prefill * 1000,
        "tpot_ms": tpot * 1000,
        "tpot_first_ms": min(step_times) * 1000,
        "tpot_last_ms": max(step_times) * 1000,
        "tokens_per_s": 1.0 / tpot,
        "prefill_tokens_per_s": L / t_prefill,
        "kv_mb": kv_mb,
        "peak_vram_mb": peak.mib,
        "n_gen": n_gen,
    }


def _median_steps(fn, dev, warmup: int, repeat: int, n_gen: int) -> tuple[float, list[float]]:
    """median của MỌI bước decode qua `repeat` lần chạy (warmup bỏ trước)."""
    for _ in range(warmup):
        fn(4)
        sync(dev)
    alls: list[float] = []
    for _ in range(repeat):
        sync(dev)
        alls.extend(fn(n_gen))
        sync(dev)
    if not alls:
        raise RuntimeError("decode_run không trả về bước nào")
    import statistics
    return statistics.median(alls), alls


def kv_profile_table(model: CausalLM, lengths=DEFAULT_LENGTHS, batches=DEFAULT_BATCHES,
                     n_gen: int = 16, warmup: int = 2, repeat: int = 5,
                     verbose: bool = True) -> list[dict]:
    rows: list[dict] = []
    for L in lengths:
        for b in batches:
            for use_cache in (True, False):
                # n_gen GIỐNG NHAU cho cả cache-on lẫn cache-off để TPOT/tokens/s so được trực
                # tiếp. (Trước đây cache-off bị giảm xuống 8 token ở L≥1024 → hai cột không cùng
                # giao thức, dễ bị phản biện khi đọc bảng.)
                g = n_gen
                r = profile_case(model, L, b, use_cache, n_gen=g, warmup=warmup, repeat=repeat)
                rows.append(r)
                if verbose:
                    print(f"  L={L:>4} B={b} cache={r['cache']:>3} | TTFT={r['ttft_ms']:>9.1f} ms"
                          f" TPOT={r['tpot_ms']:>7.2f} ms | {r['tokens_per_s']:>8.1f} tok/s"
                          f" | KV={r['kv_mb']:>7.1f} MB | VRAM={r['peak_vram_mb']:>8.1f} MB",
                          flush=True)
    return rows


def gqa_vs_mha_row(cfg, L: int = 2048, batch: int = 1, n_gen: int = 16, warmup: int = 2,
                   repeat: int = 5, seed: int = 1337, device: str = "cpu") -> list[dict]:
    """Hàng GQA vs MHA @L: hai model cùng shape, chỉ khác `n_kv_head` (trọng số ngẫu nhiên).

    `cache` được ghi thành "gqa"/"mha" (không phải "on") để hai hàng PHÂN BIỆT được trong
    bảng .md — trước đây cả hai đều ghi "on" nên nhìn bảng không biết dòng nào là dòng nào.
    """
    rows = []
    for name, kv_head in (("gqa", cfg.n_kv_head), ("mha", cfg.n_head)):
        c = cfg.__class__(**{**cfg.to_dict(), "n_kv_head": kv_head, "block_size": L})
        torch.manual_seed(seed)
        m = CausalLM(c).to(device)
        dtype = next(m.parameters()).dtype
        m.eval()
        r = profile_case(m, L, batch, True, n_gen=n_gen, warmup=warmup, repeat=repeat)
        r["cache"] = name
        r["attention"] = name.upper()
        r["n_kv_head"] = kv_head
        r["kv_bytes_per_token"] = c.kv_bytes_per_token(2)
        r["note"] = "trọng số ngẫu nhiên — chỉ so tốc độ/VRAM, không so được chất lượng"
        rows.append(r)
        del m
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return rows


def check_predictions(rows: list[dict], short_ratio: float = 2.0, long_ratio: float = 2.0,
                      kv_bytes_per_token: int | None = None) -> list[str]:
    """In ra 3 dự đoán của §4 và ĐÚNG/SAI theo số đo thật — không tự nhận là đạt.

    So cặp dùng L nhỏ nhất và L lớn nhất CÓ TRONG bảng, nên chạy được cả trên mô hình tiny
    (test) lẫn bản 12 lớp (bảng 2 thật). `short_ratio`/`long_ratio` là ngưỡng dự đoán.

    Hàng GQA/MHA (cache="gqa"/"mha") bị LOẠI khỏi vòng so cặp — chúng là model trọng số ngẫu
    nhiên, chỉ để so KV/VRAM.
    """
    import statistics

    out: list[str] = []
    on = {(r["L"], r["batch"]): r for r in rows if r["cache"] == "on"}
    off = {(r["L"], r["batch"]): r for r in rows if r["cache"] == "off"}
    for b in sorted({bb for _, bb in on}):
        ls = sorted(L for L, bb in on if bb == b)
        if len(ls) < 2:
            continue
        a, z = on[(ls[0], b)], on[(ls[-1], b)]
        ratio = z["tpot_ms"] / max(a["tpot_ms"], 1e-9)
        out.append(f"cache-on  B={b}: TPOT L={ls[0]}->{ls[-1]} tăng {ratio:.2f}x "
                   f"(dự đoán <{short_ratio}x = PHẲNG) {'ĐÚNG' if ratio < short_ratio else 'SAI'}")
        a, z = off[(ls[0], b)], off[(ls[-1], b)]
        ratio = z["tpot_ms"] / max(a["tpot_ms"], 1e-9)
        out.append(f"cache-off B={b}: TPOT L={ls[0]}->{ls[-1]} tăng {ratio:.2f}x "
                   f"(dự đoán >{long_ratio}x) {'ĐÚNG' if ratio > long_ratio else 'SAI'}")

    # KV: sau khi sửa memory_bytes() quên batch, kiểm 2 thứ: (1) KV phải tỉ lệ đúng với L·batch,
    # (2) ngoại suy về ô 2048×8 phải khớp dự đoán "≈201 MB" của §4.
    on_rows = [r for r in rows if r["cache"] == "on" and r["kv_mb"] > 0]
    if on_rows:
        per = [r["kv_mb"] / (r["L"] * r["batch"]) for r in on_rows]
        spread = (max(per) - min(per)) / max(per)
        out.append(f"KV tỉ lệ thuận L·batch (lệch lớn nhất {spread:.2%}, dự đoán 0%) "
                   f"{'ĐÚNG' if spread < 0.01 else 'SAI'}")
        big_l = max(r["L"] for r in rows)
        big_b = max(r["batch"] for r in on_rows)
        got = next((r["kv_mb"] for r in on_rows if r["L"] == big_l and r["batch"] == big_b), None)
        if got is not None:
            out.append(f"KV @{big_l} batch {big_b} = {got:.1f} MB")
        if kv_bytes_per_token:
            est = statistics.median(per) * 2**20
            out.append(f"KV đo được = {est:.0f} B/token (cfg nói {kv_bytes_per_token} B/token) "
                       f"{'ĐÚNG' if abs(est / kv_bytes_per_token - 1) < 0.02 else 'SAI'}")
            mb2048 = kv_bytes_per_token * 2048 * 8 / 2**20
            out.append(f"ngoại suy KV @2048 batch 8 = {mb2048:.1f} MiB "
                       f"(dự đoán §4 ≈201 MB) {'ĐÚNG' if 180 <= mb2048 <= 220 else 'SAI'}")
    return out

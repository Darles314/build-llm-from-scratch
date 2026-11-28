"""CLI — tương đương 1-1 với các target `make` (KE_HOACH §3).

    python -m src.cli dataset --config configs/base512.yaml
    python -m src.cli train   --config configs/base512.yaml
    python -m src.cli smoke   --steps 200
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

from src.model.config import ModelConfig
from src.model.transformer import CausalLM
from src.train.config import TrainConfig, load_train_config, load_yaml_top


def _sys_utf8() -> None:
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8")  # phòng lỗi console cp1252 (KE_HOACH §6)
        except Exception:
            pass


def _device(allow_cpu: bool = False, min_free_mib: float = 1024.0) -> torch.device:
    if torch.cuda.is_available():
        try:
            free, total = torch.cuda.mem_get_info()
        except Exception as e:  # CUDA context không khởi tạo được vì card đã đầy
            if allow_cpu:      # test/eval tự nguyện chạy CPU thì cho đi tiếp, có cảnh báo
                print(f"[cảnh báo] không khởi tạo được CUDA ({type(e).__name__}); "
                      f"buộc chạy CPU vì --allow-cpu", flush=True)
                return torch.device("cpu")
            raise SystemExit(
                f"Không khởi tạo được CUDA context: {type(e).__name__}: {str(e)[:120]}. "
                "Card gần như bị chiếm hết — kiểm tra `nvidia-smi`, giải phóng VRAM rồi chạy lại."
            ) from e
        free_mib = free / 2**20
        print(f"[device] VRAM còn trống {free_mib:,.0f} / {total / 2**20:,.0f} MiB")
        if free_mib < min_free_mib:
            if allow_cpu:
                print(f"[cảnh báo] VRAM trống {free_mib:,.0f} MiB < {min_free_mib:,.0f} MiB — "
                      "buộc chạy CPU vì --allow-cpu", flush=True)
                return torch.device("cpu")
            raise SystemExit(
                f"VRAM trống chỉ {free_mib:,.0f} MiB (< {min_free_mib:,.0f} MiB) — "
                "card đang bị tiến trình khác chiếm (kiểm tra `nvidia-smi`). "
                "Dừng lại để tránh OOM giữa job dài."
            )
        return torch.device("cuda")
    if allow_cpu:
        print("[cảnh báo] train trên CPU — chỉ dùng cho test, KHÔNG dùng cho job thật")
        return torch.device("cpu")
    raise SystemExit("Không thấy CUDA. AGENTS.md cấm train trên CPU. "
                     "(dùng --allow-cpu nếu đây là test)")


# ---------------------------------------------------------------- dataset
def cmd_dataset(a) -> int:
    from src.data.lm import build_dataset

    build_dataset(a.out, vocab_size=a.vocab, corpora=a.corpus, limits=a.limit,
                  bpe_sample_mb=a.bpe_sample_mb)
    return 0


# ---------------------------------------------------------------- train
def _apply_overrides(model_dict: dict, overrides: list[str]) -> None:
    """`--override model.key=value` — ví dụ job 4: `--override model.rope_scaling=base`."""
    for kv in overrides:
        if "=" not in kv:
            raise SystemExit(f"--override phải là key=value, nhận {kv!r}")
        k, v = kv.split("=", 1)
        key = k[6:] if k.startswith("model.") else k
        if key not in model_dict:
            raise SystemExit(f"--override key lạ {k!r} (phải thuộc `model:` trong YAML)")
        old = model_dict[key]
        if isinstance(old, bool):
            new = v.lower() in ("1", "true", "yes", "on")
        elif isinstance(old, (int, float)):
            new = type(old)(v)
        else:
            new = v
        model_dict[key] = new
        print(f"[override] model.{key}: {old} -> {new}", flush=True)


def cmd_train(a) -> int:
    from src.data.streams import MemmapStream
    from src.train.trainer import Trainer, break_router_symmetry

    top = load_yaml_top(a.config)
    model_dict = dict(top.get("model", {}))
    overrides = list(a.override or [])
    _apply_overrides(model_dict, overrides)
    cfg = ModelConfig.from_dict(model_dict)

    tcfg = load_train_config(a.config, a.train_override)
    tcfg.block_size = a.block or cfg.block_size
    if tcfg.block_size > cfg.block_size:
        raise SystemExit(f"block {tcfg.block_size} > block_size model {cfg.block_size}")
    job = a.job or Path(a.config).stem
    tcfg.job = job
    tcfg.out_dir = a.out_dir or f"out/{job}"
    tcfg.compile = a.compile

    dev = _device(a.allow_cpu)
    torch.manual_seed(tcfg.seed)

    print(f"[job {job}] model: total={cfg.n_params():,} active={cfg.n_params_active():,} "
          f"compute_ratio={cfg.compute_ratio_vs_dense():.3f} kv={cfg.kv_bytes_per_token()} B/tok")
    print(f"[job {job}] device={dev} block={tcfg.block_size} "
          f"tokens/step={tcfg.micro_batch * tcfg.grad_accum * tcfg.block_size:,} "
          f"max_steps={tcfg.max_steps:,} lr={tcfg.lr} warmup={tcfg.warmup_steps}")

    init_from = top.get("init_from")
    moe_init = top.get("moe_init")
    if a.init_from is not None:
        init_from = a.init_from
    if a.moe_init is not None:
        moe_init = a.moe_init

    if init_from:
        print(f"[job {job}] init_from={init_from} moe_init={moe_init}", flush=True)
        payload = torch.load(init_from, map_location="cpu", weights_only=False)
        src_cfg_dict = payload.get("extra", {}).get("model_config")
        if src_cfg_dict is None:
            raise SystemExit(f"checkpoint {init_from} thiếu `extra.model_config` "
                             f"(do Trainer cũ viết ra — hãy train lại hoặc thêm tay)")
        dense = CausalLM(ModelConfig.from_dict(src_cfg_dict))
        dense.load_state_dict(payload["model"])
        if cfg.use_moe:
            model = CausalLM.from_dense_checkpoint(dense, cfg, moe_init or "dense_copy")
            n = break_router_symmetry(model, tcfg.seed) if (moe_init or "dense_copy") == "dense_copy" else 0
            print(f"[job {job}] dense_copy: đã phá đối xứng router ở {n} layer "
                  f"(nhiễu std=0.02, seed {tcfg.seed})", flush=True)
        else:
            model = CausalLM(cfg)
            model.load_state_dict(payload["model"])  # continue-training (job 3: 512 -> 2048)
            print(f"[job {job}] continue-training từ step {payload.get('step')}", flush=True)
        del dense
    else:
        model = CausalLM(cfg)

    model = model.to(dev)
    print(f"[job {job}] params thật = {sum(p.numel() for p in model.parameters()):,}")

    data_dir = Path(a.data_dir or "out/data/base512")
    if not (data_dir / "train.bin").exists():
        raise SystemExit(f"thiếu dữ liệu {data_dir/'train.bin'} — chạy `python -m src.cli dataset` trước")
    stream = MemmapStream(data_dir, tcfg.block_size, tcfg.micro_batch, tcfg.seed, dev, "train")
    ev = MemmapStream(data_dir, tcfg.block_size, max(1, tcfg.eval_batches), tcfg.seed, dev, "valid")

    tr = Trainer(model, tcfg, stream, ev, dev, tcfg.out_dir, job, init_from, moe_init)
    s = tr.train(max_steps=a.max_steps, resume=not a.fresh)
    print(f"[job {job}] xong: step_toàn_cục={s.final_step} steps_lần_này={s.steps_ran} last_ce={s.last_loss:.4f} "
          f"best_ppl={s.best_val_ppl} peak_vram={s.peak_vram_mib:.0f} MiB")
    return 0


# ---------------------------------------------------------------- smoke (N4)
SMOKE_MODEL = {
    "vocab_size": 8192, "n_layer": 2, "n_head": 4, "n_kv_head": 2, "d_model": 128,
    "ffn_hidden": 256, "rope_base": 10000.0, "rope_scaling": "none", "rope_factor": 1.0,
    "block_size": 64, "dropout": 0.0, "use_moe": False, "qk_norm": True,
    "tied_embeddings": True, "init_std": 0.02, "dtype": "bfloat16",
}


def cmd_smoke(a) -> int:
    from src.data.streams import SynthStream
    from src.train.trainer import Trainer

    dev = _device(a.allow_cpu)
    cfg = ModelConfig(**SMOKE_MODEL)
    tcfg = TrainConfig(
        lr=3e-4, lr_min=3e-5, warmup_steps=20, max_steps=a.steps,
        micro_batch=8, grad_accum=2, beta1=0.9, beta2=0.95, weight_decay=0.1,
        grad_clip=1.0, log_interval=max(1, a.steps // 8), eval_interval=a.steps,
        eval_batches=4, seed=1337, block_size=cfg.block_size, use_bf16=not a.fp32,
        out_dir=a.out_dir, job="smoke",
    )
    torch.manual_seed(tcfg.seed)

    print(f"[smoke] device={dev} dtype-autocast={'bf16' if tcfg.use_bf16 else 'fp32'} "
          f"data={a.data} params={sum(p.numel() for p in CausalLM(cfg).parameters()):,}")
    if a.data == "repeat":
        print("[smoke] dữ liệu: vòng token nhân tạo CỐ ĐỊNH (overfit-smoke) — mục tiêu là chứng "
              "minh vòng train/backward/optimizer học được, KHÔNG đo chất lượng dữ liệu.")
    else:
        print("[smoke] dữ liệu: token ngẫu nhiên đều — chỉ đo throughput/VRAM, loss sẽ KHÔNG giảm "
              "(tiệm cận ln(vocab)=9.01) nên bỏ tiêu chí 'loss giảm'.")
    model = CausalLM(cfg).to(dev)
    stream = SynthStream(cfg.vocab_size, cfg.block_size, tcfg.micro_batch, tcfg.seed, dev,
                         mode=a.data)
    ev = SynthStream(cfg.vocab_size, cfg.block_size, 1, tcfg.seed, dev, mode=a.data)
    tr = Trainer(model, tcfg, stream, ev, dev, tcfg.out_dir, "smoke")
    s = tr.train(max_steps=a.steps, resume=not a.fresh)

    print("\n=== KẾT QUẢ SMOKE ===")
    print(f"steps              : {s.steps_ran}")
    print(f"loss step đầu      : {s.first_loss:.4f}")
    print(f"loss step cuối     : {s.last_loss:.4f}")
    print(f"loss nhỏ nhất      : {s.min_loss:.4f}")
    print(f"loss lớn nhất      : {s.max_loss:.4f}")
    print(f"số step NaN/inf    : {s.nan_steps}")
    print(f"tokens/s           : {s.tokens_per_sec:,.0f}")
    print(f"VRAM peak (alloc)  : {s.peak_vram_mib:.0f} MiB")
    giam = s.first_loss - s.last_loss
    print(f"mất mát giảm       : {giam:+.4f} ({'GIẢM' if giam > 0 else 'KHÔNG giảm'})")

    if a.data == "repeat":
        ok = (s.nan_steps == 0) and (s.last_loss < 0.5 * s.first_loss)
        print(f"NGƯỠNG §0-[N4]     : không NaN bf16 + loss giảm ≥50% (overfit-smoke) "
              f"-> {'PASS' if ok else 'FAIL'}")
    else:
        ok = (s.nan_steps == 0)
        print(f"NGƯỠNG (§ data=uniform): không NaN/inf -> {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


# ------------------------------------------------------- job 6: eval suite
_DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
EVAL_PARTS = ("profile", "ppl", "quant", "niah")


def _load_eval_model(ckpt: str, device, dtype_name: str, patch: dict | None = None):
    from src.eval.common import load_model

    model, cfg, meta = load_model(ckpt, device, _DTYPES[dtype_name], patch=patch)
    print(f"[eval] {ckpt}: step={meta.get('step')} block={cfg.block_size} "
          f"params={sum(p.numel() for p in model.parameters()):,} dtype={dtype_name} "
          f"Moe={'có' if cfg.use_moe else 'không'}", flush=True)
    return model, cfg, meta


def _eval_patch(a, ckpt: str) -> dict:
    """Baseline '512 + linear interpolation, không FT' ở bảng 4: đổi rope LÚC EVAL."""
    peek = torch.load(ckpt, map_location="cpu", weights_only=False)["extra"]["model_config"]
    patch: dict = {}
    if a.rope_scaling:
        patch["rope_scaling"] = a.rope_scaling
    if a.rope_factor:
        patch["rope_factor"] = float(a.rope_factor)
    if a.block:
        patch["block_size"] = int(a.block)
    elif patch.get("rope_factor", 1.0) != 1.0:
        patch["block_size"] = int(round(peek.get("base_block_size", peek["block_size"])
                                        * patch["rope_factor"]))
    return patch


def cmd_eval(a) -> int:
    from pathlib import Path as _P

    from src.eval.common import save_table
    from src.eval.profiling import (check_predictions, gqa_vs_mha_row, kv_profile_table)

    dev = _device(a.allow_cpu, min_free_mib=512.0)
    patch = _eval_patch(a, a.ckpt)
    model, cfg, _meta = _load_eval_model(a.ckpt, dev, a.dtype, patch)
    stem = _P(a.ckpt).stem
    tag = (_P(a.ckpt).parent.name if stem in ("best", "latest") else stem) + ("_interp" if patch else "")
    out = _P(a.out) if a.out else _P("out/eval") / tag
    out.mkdir(parents=True, exist_ok=True)
    parts = EVAL_PARTS if a.what == ["all"] else tuple(a.what)
    rc = 0

    # ---------------------------------------------------------------- BẢNG 2
    if "profile" in parts:
        print("\n=== BẢNG 2 — KV profiling (TTFT/TPOT/tokens/s/VRAM) ===", flush=True)
        rows = kv_profile_table(model, tuple(a.lengths), tuple(a.batches), n_gen=a.n_gen)
        for line in check_predictions(rows, kv_bytes_per_token=cfg.kv_bytes_per_token(2)):
            print("  " + line, flush=True)
        if a.gqa:
            gl = min(a.gqa_length, cfg.block_size)
            print(f"  --- hàng GQA vs MHA @{gl} (trọng số ngẫu nhiên, chỉ so tốc độ/VRAM) ---",
                  flush=True)
            rows += gqa_vs_mha_row(cfg, L=gl, batch=a.gqa_batch, n_gen=a.n_gen,
                                   device=dev)
        p = save_table(rows, out / "bang2_kv.md")
        print(f"  -> {p}", flush=True)

    # ---------------------------------------------------------------- BẢNG 4a
    if "ppl" in parts:
        from src.eval.ppl import build_wiki_eval, ppl_at_lengths, wiki_ppl

        print("\n=== BẢNG 4a — PPL theo độ dài ngữ cảnh ===", flush=True)
        rows = ppl_at_lengths(model, a.data_dir, lengths=tuple(a.ppl_lengths),
                              n_batches=a.ppl_batches, micro_batch=a.ppl_micro_batch, device=dev)
        p = save_table(rows, out / "bang4_ppl.md")
        print(f"  -> {p}", flush=True)
        if a.wiki:
            build_wiki_eval(out.parent / "wikitext2_test", _P(a.data_dir) / "bpe.json")
            r = wiki_ppl(model, out.parent / "wikitext2_test", block=a.wiki_block,
                         micro_batch=a.ppl_micro_batch, device=dev)
            save_table([r], out / "bang4_ppl_wiki.md")

    # ---------------------------------------------------------------- BẢNG 5
    if "quant" in parts:
        from src.data.streams import MemmapStream
        from src.eval.ppl import ppl_lm
        from src.eval.quant import (calibrate, prefill_throughput, quant_report,
                                    quantize_model)

        print("\n=== BẢNG 5 — Lượng hóa (fake-quant): ΔPPL / ΔVRAM / tokens/s ===", flush=True)
        stream = MemmapStream(a.data_dir, a.ppl_block, 1, 1337, "cpu", "valid")
        modes = list(a.quant_modes)
        scales = None
        if "int8_static" in modes:
            print(f"  hiệu chuẩn int8_static trên {a.calib_batches} batch ...", flush=True)
            scales = calibrate(model, stream, n_batches=a.calib_batches, device=dev)

        # §4 yêu cầu ΔPPL trên WikiText-2 + "độ giữ NIAH sau lượng hóa" -> đo cả hai ở đây
        from pathlib import Path as _Pq

        from src.eval.ppl import wiki_ppl as _wiki_ppl

        wiki_dir = _Pq(a.quant_wiki)
        use_wiki = wiki_dir.exists()
        if use_wiki:
            # Corpus WikiText-2 được tokenize bằng BPE 8192; model nhỏ hơn (vd model tiny trong
            # test) sẽ nổ IndexError ở embedding. Chặn sớm bằng thông báo thay vì để crash.
            import numpy as _np

            head = _np.memmap(wiki_dir / "test.bin", dtype=_np.uint16, mode="r")[:4096]
            if int(head.max()) >= cfg.vocab_size:
                print(f"  [bỏ qua WikiText-2] token id lớn nhất {int(head.max())} ≥ vocab model "
                      f"{cfg.vocab_size} — corpus này không thuộc tokenizer của model đang eval",
                      flush=True)
                use_wiki = False
        if not use_wiki and a.quant_wiki and not wiki_dir.exists():
            print(f"  [bỏ qua] không có {a.quant_wiki} — chạy `eval --what ppl --wiki` để tạo",
                  flush=True)
        bpe_q = pool_q = None
        if a.quant_niah_per_cell:
            from src.eval.niah import niah_eval as _niah_eval, sentence_pool as _sentence_pool
            from src.tokenizer.bpe import BPE as _BPE

            bpe_q = _BPE.load(_Pq(a.data_dir) / "bpe.json")
            pool_q = _sentence_pool(bpe_q, a.data_dir, n_tokens=a.niah_pool_tokens, verbose=False)
            print(f"  đo NIAH sau lượng hóa: {3 * a.quant_niah_per_cell} probe @block "
                  f"{cfg.block_size} cho mỗi chế độ", flush=True)

        base_ppl, base_tps, base_wiki = None, None, None
        rows = []
        for m in modes:
            mm = model if m == "none" else quantize_model(model, m, scales).to(dev).eval()
            pr = ppl_lm(mm, stream, a.ppl_batches)
            tps = prefill_throughput(mm, batch=1, block=a.ppl_block)
            rep = quant_report(model, mm, m)
            w = (_wiki_ppl(mm, wiki_dir, block=a.wiki_block, micro_batch=1, device=dev,
                           verbose=False)["ppl"] if use_wiki else None)
            nc = nt = 0
            if bpe_q is not None:
                rn = _niah_eval(mm, bpe_q, pool_q, lengths=(cfg.block_size,),
                                depths=(0.1, 0.5, 0.9), n_per_cell=a.quant_niah_per_cell,
                                device=dev, verbose=False)
                nc = sum(int(r["correct"]) for r in rn)
                nt = len(rn)
            base_ppl = pr["ppl"] if base_ppl is None else base_ppl
            base_tps = tps if base_tps is None else base_tps
            base_wiki = w if (use_wiki and base_wiki is None) else base_wiki
            rows.append({"mode": m, "ppl": pr["ppl"],
                         "delta_ppl_pct": (pr["ppl"] / base_ppl - 1.0) * 100.0,
                         "wiki_ppl": w,
                         "wiki_delta_pct": ((w / base_wiki - 1.0) * 100.0
                                            if (w and base_wiki) else None),
                         "niah": f"{nc}/{nt}" if nt else None,
                         "tokens_per_s": tps,
                         "delta_tps_pct": (tps / base_tps - 1.0) * 100.0,
                         "weights_mb": rep["weights_mb"],
                         "delta_vram_mb": rep["delta_vram_mb"],
                         "int_mm": rep["int_mm_available"],
                         "scaled_mm": rep["scaled_mm_available"]})
            print("  " + " | ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}"
                                    for k, v in rows[-1].items()), flush=True)
            if m != "none":
                del mm
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        p = save_table(rows, out / "bang5_quant.md")
        print(f"  -> {p}", flush=True)
        print("  LƯU Ý: fake-quant -> ΔPPL/ΔVRAM thật, Δtokens/s KHÔNG phải kernel INT8/FP8 thật.",
              flush=True)

    # ---------------------------------------------------------------- BẢNG 4b
    if "niah" in parts:
        from src.eval.niah import (check_niah_targets, niah_eval, niah_summary, sentence_pool)
        from src.tokenizer.bpe import BPE

        print("\n=== BẢNG 4b — NIAH ===", flush=True)
        bpe = BPE.load(_P(a.data_dir) / "bpe.json")
        pool = sentence_pool(bpe, a.data_dir, n_tokens=a.niah_pool_tokens)
        rows: list[dict] = []
        if a.needle_ckpt and a.niah_skip_base:
            print("  [bỏ qua hàng baseline — đã đo ở bước trước, --niah-skip-base]", flush=True)
        else:
            rows = niah_eval(model, bpe, pool, lengths=tuple(a.niah_lengths),
                             depths=tuple(a.niah_depths), n_per_cell=a.niah_per_cell,
                             max_new=a.niah_max_new, device=dev)
            summ = niah_summary(rows)
            for line in check_niah_targets(summ):
                print("  " + line, flush=True)
            save_table(rows, out / f"bang4_niah_{tag}.md")
            save_table(summ, out / f"bang4_niah_{tag}_summary.md")
        if a.needle_ckpt:
            import gc

            # NAPII 300 probe giữ lại rất nhiều tensor trung gian; nếu không giải phóng model
            # đầu trước khi model thứ hai sống dậy thì tiến trình bị OOM-killer (exit 137) —
            # đúng như lần chạy 17:12 ngày 28/11 khi `strata-host` chiếm 25 GB RAM.
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(f"\n  --- cùng bộ probe với model sau needle-FT: {a.needle_ckpt} ---", flush=True)
            nm, _, _ = _load_eval_model(a.needle_ckpt, dev, a.dtype)
            rows2 = niah_eval(nm, bpe, pool, lengths=tuple(a.niah_lengths),
                              depths=tuple(a.niah_depths), n_per_cell=a.niah_per_cell,
                              max_new=a.niah_max_new, device=dev)
            s2 = niah_summary(rows2)
            for line in check_niah_targets(s2):
                print("  " + line, flush=True)
            save_table(rows2, out / "bang4_niah_needle.md")
            save_table(s2, out / "bang4_niah_needle_summary.md")

    return rc


# ------------------------------------------------------- job 5: needle-FT
def cmd_needle(a) -> int:
    from pathlib import Path as _P

    from src.eval.niah import sentence_pool
    from src.eval.needle_ft import MixedNeedleStream, train_needle
    from src.eval.ppl import ppl_lm
    from src.tokenizer.bpe import BPE

    dev = _device(a.allow_cpu, min_free_mib=512.0)
    model, cfg, meta = _load_eval_model(a.ckpt, dev, "bfloat16")
    model = model.to(dev)
    bpe = BPE.load(_P(a.data_dir) / "bpe.json")
    pool = sentence_pool(bpe, a.data_dir, n_tokens=a.pool_tokens)
    stream = MixedNeedleStream(bpe, pool, block=a.block, micro_batch=a.micro_batch, seed=1337,
                               lengths=tuple(a.lengths), depths=(0.1, 0.3, 0.5, 0.7, 0.9),
                               lm_ratio=a.lm_ratio, lm_data_dir=a.lm_data)
    avg_len = sum(a.lengths) / len(a.lengths)
    n_samples = a.steps * a.micro_batch
    print(f"[needle] block={a.block} lengths={tuple(a.lengths)} micro_batch={a.micro_batch} "
          f"steps={a.steps} lm_ratio={a.lm_ratio} → ~{n_samples:,} mẫu ≈ "
          f"{int(n_samples * avg_len):,} token ({a.lm_ratio*100:.0f}% là dữ liệu LM thường)",
          flush=True)

    def probe_eval(step: int) -> dict:
        """Đo ĐÁNH ĐỔI đang diễn ra: PPL chung (block 512) + NIAH @2048, mỗi 1,000 step."""
        from src.data.streams import MemmapStream
        from src.eval.niah import niah_eval

        st = MemmapStream(a.data_dir, 512, 2, 1337, "cpu", "valid")
        p = ppl_lm(model, st, n_batches=a.eval_ppl_batches)
        rows = niah_eval(model, bpe, pool, lengths=(a.block,), depths=(0.1, 0.5, 0.9),
                         n_per_cell=a.eval_niah_per_cell, seed=4242, device=dev, verbose=False)
        acc = sum(int(r["correct"]) for r in rows) / max(len(rows), 1)
        return {"ppl_valid512": round(p["ppl"], 4), "niah_acc": round(acc, 3),
                "niah_probes": len(rows)}

    r = train_needle(model, stream, steps=a.steps, lr=a.lr, lr_min=a.lr * 0.1,
                     warmup=a.warmup, use_bf16=not a.fp32, out_dir=a.out_dir,
                     save_interval=a.save_interval, resume=not a.fresh,
                     eval_every=a.eval_every,
                     probe_eval=probe_eval if a.eval_every else None)
    hist = r["history"]
    digits = [h["digit_ce"] for h in hist if h.get("kind") == "needle" and h.get("digit_ce") is not None]
    digit_last = digits[-1] if digits else float("nan")
    evals = [h for h in hist if "ppl_valid512" in h]
    print(f"[needle] xong: steps={r['steps_ran']} (needle={r['n_needle']} lm={r['n_lm']}) "
          f"first_ce={r['first_loss']:.4f} last_digit_ce={digit_last:.4f}", flush=True)
    if evals:
        e = evals[-1]
        print(f"[needle] CUỐI: PPL_valid@512={e['ppl_valid512']} "
              f"NIAH@{a.block}={e['niah_acc']*100:.1f}% "
              f"(so trước FT: PPL 3.2506, NIAH 0%)", flush=True)
    if digit_last >= 2.0:
        print("[needle] ⚠️ digit_ce vẫn ≈ ln(10)=2.3026 → model CHƯA học truy xuất (may rủi). "
              "NIAH sẽ ~0%. Đừng báo cáo hàng NIAH này là đã học.", flush=True)
    return 0


# ------------------------------------------------------------------- demo
def cmd_cases(a) -> int:
    """Bảng 6 — Error analysis: rút ca sai có nhãn nguyên nhân từ log NIAH đã đo + tokenizer."""
    import json
    from pathlib import Path as _P

    from src.eval.cases import (bpe_number_cases, cases_from_niah, label_counts,
                                load_jsonl, to_markdown)

    print("=== BẢNG 6 — Error analysis (rút từ dữ liệu đo thật) ===", flush=True)
    cases: list[dict] = []
    for p in sorted(_P(a.eval_dir).glob("*/bang4_niah_*.jsonl")):
        if p.name.endswith("_summary.jsonl"):
            continue
        rows = load_jsonl(p)
        got = cases_from_niah(rows, p.parent.name, limit=a.per_source)
        cases += got
        print(f"  {p.parent.name}: {len(got)} ca / {len(rows)} probe", flush=True)

    from src.tokenizer.bpe import BPE

    bpe = BPE.load(_P(a.data_dir) / "bpe.json")
    cases += bpe_number_cases(bpe)
    print(f"  tokenizer: {len(bpe_number_cases(bpe))} ca về cách BPE mã hóa số/URL", flush=True)

    if a.quant_diff:
        from src.eval.cases import quant_diff_cases
        from src.eval.niah import niah_eval, sentence_pool
        from src.eval.quant import quantize_model

        dev = _device(True, min_free_mib=256.0)
        model, cfg, _ = _load_eval_model(a.ckpt, dev, a.dtype, None)
        pool = sentence_pool(bpe, a.data_dir, n_tokens=a.niah_pool_tokens, verbose=False)
        kw = dict(lengths=(cfg.block_size,), depths=(0.5,),
                  n_per_cell=a.quant_niah_per_cell, verbose=False)
        base = niah_eval(model, bpe, pool, device=dev, **kw)
        qm = quantize_model(model, a.quant_mode).to(dev).eval()
        q = niah_eval(qm, bpe, pool, device=dev, **kw)
        d = quant_diff_cases(base, q, a.quant_mode)
        cases += d
        print(f"  quant/{a.quant_mode}: {len(d)}/{len(base)} probe fp16-đúng bị sai sau lượng hóa",
              flush=True)

    if len(cases) < a.min_cases:
        print(f"  CẢNH BÁO: mới {len(cases)} ca (<{a.min_cases}) — chạy thêm "
              f"`--per-source` lớn hơn hoặc thêm model vào {a.eval_dir}", flush=True)
    md = (f"# Bảng 6 — Error analysis ({len(cases)} ca)\n\n"
          "Nhãn do heuristic ĐO ĐƯỢC (src/eval/cases.py); người viết báo cáo phải đọc lại từng ca "
          "trước khi kết luận.\n\n" + to_markdown(cases)
          + "\n\n## Đếm theo nhãn\n\n" + json.dumps(label_counts(cases), ensure_ascii=False))
    out = _P(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md, encoding="utf-8")
    print(f"  -> {out}", flush=True)
    print(md[:1200], flush=True)
    return 0


def cmd_demo(a) -> int:
    from src.demo.app import main as demo_main

    argv = ["--ckpt", a.ckpt, "--data-dir", a.data_dir, "--device", a.device,
            "--port", str(a.port)]
    if a.share:
        argv.append("--share")
    if a.browser:
        argv.append("--browser")
    return demo_main(argv)


# ---------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    _sys_utf8()
    p = argparse.ArgumentParser("src.cli — tương đương make (KE_HOACH §3)")
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("dataset", help="train BPE 8192 + tokenize ra memmap")
    d.add_argument("--config", required=True)
    d.add_argument("--out", default="out/data/base512")
    d.add_argument("--vocab", type=int, default=8192)
    d.add_argument("--corpus", nargs="+", default=["TinyStories", "wikitext-2"])
    d.add_argument("--limit", nargs="+", type=int, default=[0],
                   help="giới hạn số tài liệu mỗi corpus (0 = tất cả)")
    d.add_argument("--bpe-sample-mb", type=float, default=30.0,
                   help="số MB văn bản đem học BPE (toàn bộ corpus vẫn được encode)")

    t = sub.add_parser("train", help="job 1/2/3")
    t.add_argument("--config", required=True)
    t.add_argument("--job", default=None)
    t.add_argument("--out-dir", default=None)
    t.add_argument("--data-dir", default=None)
    t.add_argument("--override", nargs="*", default=[], help="model.key=value")
    t.add_argument("--train-override", nargs="*", default=[], help="train.key=value")
    t.add_argument("--block", type=int, default=None)
    t.add_argument("--max-steps", type=int, default=None)
    t.add_argument("--init-from", default=None)
    t.add_argument("--moe-init", default=None, choices=["dense_copy", "random"])
    t.add_argument("--compile", action="store_true")
    t.add_argument("--fresh", action="store_true", help="bỏ resume, chạy lại từ đầu")
    t.add_argument("--allow-cpu", action="store_true")

    s = sub.add_parser("smoke", help="[N4] smoke train mô hình tiny")
    s.add_argument("--steps", type=int, default=200)
    s.add_argument("--out-dir", default="out/smoke")
    s.add_argument("--fresh", action="store_true")
    s.add_argument("--fp32", action="store_true", help="tắt autocast bf16")
    s.add_argument("--data", default="repeat", choices=["repeat", "uniform"],
                   help="repeat=overfit-smoke (loss phải giảm) | uniform=đo throughput")
    s.add_argument("--allow-cpu", action="store_true")

    # ---- job 6: eval suite (bảng 2/4/5) -------------------------------------
    e = sub.add_parser("eval", help="job 6: profiling KV (bảng 2) + PPL + quant (bảng 5) + NIAH (bảng 4)")
    e.add_argument("--ckpt", required=True, help="out/base512/best.pt | moe4 | longctx-linear")
    e.add_argument("--what", nargs="+", default=["all"],
                   choices=[*EVAL_PARTS, "all"], help="chọn phần chạy (mặc định all)")
    e.add_argument("--out", default=None, help="thư mục bảng .md (mặc định out/eval/<tên-ckpt>)")
    e.add_argument("--data-dir", default="out/data/base512")
    e.add_argument("--dtype", default="float16", choices=list(_DTYPES))
    # baseline "512 + linear interp, KHÔNG FT" (bảng 4): đổi rope LÚC EVAL, không sửa checkpoint
    e.add_argument("--rope-scaling", default=None, choices=["none", "linear", "base"])
    e.add_argument("--rope-factor", type=float, default=None)
    e.add_argument("--block", type=int, default=None)
    e.add_argument("--allow-cpu", action="store_true")
    # bảng 2
    e.add_argument("--lengths", nargs="+", type=int, default=[128, 512, 1024, 2048])
    e.add_argument("--batches", nargs="+", type=int, default=[1, 8])
    e.add_argument("--n-gen", type=int, default=16)
    e.add_argument("--gqa", action="store_true", help="thêm hàng GQA vs MHA @2048")
    e.add_argument("--gqa-length", type=int, default=2048)
    e.add_argument("--gqa-batch", type=int, default=1)
    # bảng 4a + bảng 5
    e.add_argument("--ppl-lengths", nargs="+", type=int, default=[512, 1024, 2048])
    e.add_argument("--ppl-batches", type=int, default=20)
    e.add_argument("--ppl-micro-batch", type=int, default=2)
    e.add_argument("--ppl-block", type=int, default=512)
    e.add_argument("--wiki", action="store_true", help="thêm PPL WikiText-2 thuần (cần mạng/HF cache)")
    e.add_argument("--quant-wiki", default="out/data/wikitext2_test",
                   help="thư mục WikiText-2 đã tokenize để đo ΔPPL WikiText-2 cho từng chế độ")
    e.add_argument("--quant-niah-per-cell", type=int, default=0,
                   help="đo NIAH sau lượng hóa (số probe mỗi depth, 0=off; 5 -> 15 probe/chế độ)")
    e.add_argument("--wiki-block", type=int, default=1024)
    e.add_argument("--quant-modes", nargs="+", default=["none", "int8_dynamic", "int8_static",
                                                        "fp8_static"])
    e.add_argument("--calib-batches", type=int, default=16)
    # bảng 4b
    e.add_argument("--niah-lengths", nargs="+", type=int, default=[512, 1024, 2048])
    e.add_argument("--niah-depths", nargs="+", type=float, default=[0.1, 0.3, 0.5, 0.7, 0.9])
    e.add_argument("--niah-per-cell", type=int, default=20)
    e.add_argument("--niah-max-new", type=int, default=24,
                   help="≥13 token cho đáp án 6 chữ số; 8 là lỗi từng làm NIAH báo 0% oan")
    e.add_argument("--niah-pool-tokens", type=int, default=400_000)
    e.add_argument("--needle-ckpt", default=None, help="chạy lại NIAH với model sau needle-FT để so")
    e.add_argument("--niah-skip-base", action="store_true",
                   help="chỉ đo model ở --needle-ckpt (hàng baseline đã đo ở bước khác); "
                        "tiết kiệm ~1 lần 300 probe và tránh OOM khi RAM ít")

    # ---- job 5: needle-FT ---------------------------------------------------
    n = sub.add_parser("needle", help="job 5: Needle-FT (mất mát chỉ trên token câu trả lời)")
    n.add_argument("--ckpt", required=True, help="checkpoint 2048 sau job 3")
    n.add_argument("--out-dir", default="out/needle")
    n.add_argument("--data-dir", default="out/data/base512")
    n.add_argument("--block", type=int, default=2048)
    # Trộn độ dài mẫu: trước đây mọi mẫu đều đúng 2048 token -> model không hề quen truy xuất ở
    # ngữ cảnh ngắn, và số mẫu thật chỉ bằng 1/8 ngân sách §2 (18M token).
    n.add_argument("--lengths", type=int, nargs="+", default=[512, 1024, 2048],
                   help="độ dài mẫu huấn luyện (trộn đều); mặc định 512 1024 2048")
    n.add_argument("--micro-batch", type=int, default=1)
    n.add_argument("--steps", type=int, default=15000,
                   help="≈15,000 mẫu × ~1,195 token ≈ 18M token theo ngân sách §2")
    # Needle-FT THUẦN làm PPL chung tụt 3.25 → 6.64 (§10.12). Trộn LM để giữ PPL.
    n.add_argument("--lm-ratio", type=float, default=0.5,
                   help="tỷ lệ mẫu là dữ liệu LM thường (train.bin), mặc định 0.5")
    n.add_argument("--lm-data", default="out/data/base512",
                   help="thư mục chứa train.bin cho mẫu LM (valid.bin vẫn held-out)")
    n.add_argument("--eval-every", type=int, default=1000,
                   help="mỗi N step in PPL_valid@512 + NIAH@block để thấy đánh đổi; 0 = tắt")
    n.add_argument("--eval-ppl-batches", type=int, default=4)
    n.add_argument("--eval-niah-per-cell", type=int, default=2,
                   help="probe NIAH mỗi độ sâu khi eval nội tuyến (3 depth × cell này)")
    n.add_argument("--lr", type=float, default=1e-4)
    n.add_argument("--warmup", type=int, default=100)
    n.add_argument("--save-interval", type=int, default=100)
    n.add_argument("--pool-tokens", type=int, default=400_000)
    n.add_argument("--fp32", action="store_true")
    n.add_argument("--fresh", action="store_true")
    n.add_argument("--allow-cpu", action="store_true")

    # ---- demo Gradio --------------------------------------------------------
    g = sub.add_parser("demo", help="demo Gradio (KE_HOACH §8)")
    g.add_argument("--ckpt", required=True)
    g.add_argument("--data-dir", default="out/data/base512")
    g.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    g.add_argument("--port", type=int, default=7860)
    g.add_argument("--share", action="store_true")
    g.add_argument("--browser", action="store_true")

    c = sub.add_parser("cases", help="bảng 6: error analysis có nhãn nguyên nhân (out/cases.md)")
    c.add_argument("--eval-dir", default="out/eval")
    c.add_argument("--data-dir", default="out/data/base512")
    c.add_argument("--out", default="out/cases.md")
    c.add_argument("--per-source", type=int, default=3, help="số ca tối đa lấy từ mỗi model")
    c.add_argument("--min-cases", type=int, default=5, help="ngưỡng tối thiểu của bảng 6")
    c.add_argument("--quant-diff", action="store_true",
                   help="so NIAH fp16 vs lượng hóa trên CÙNG probe (cần GPU + --ckpt)")
    c.add_argument("--ckpt", default="out/longctx-linear/best.pt")
    c.add_argument("--quant-mode", default="int8_dynamic")
    c.add_argument("--dtype", default="fp16", choices=["fp16", "bf16", "fp32"])
    c.add_argument("--niah-pool-tokens", type=int, default=200_000)
    c.add_argument("--quant-niah-per-cell", type=int, default=3)

    a = p.parse_args(argv)
    return {"dataset": cmd_dataset, "train": cmd_train, "smoke": cmd_smoke,
            "eval": cmd_eval, "needle": cmd_needle, "demo": cmd_demo,
            "cases": cmd_cases}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())

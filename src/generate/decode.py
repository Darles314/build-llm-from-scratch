"""Sinh văn bản từng token, có/bật tắt KV cache (API chốt ở KE_HOACH §3).

`use_cache=False` là đường **cache-off**: mỗi bước feed lại toàn bộ chuỗi và tính lại
attention từ đầu — chính là cái để test "cache-off == cache-on từng token" (§5 G1) và
để đo TPOT tăng theo L (O(L^2)) ở bảng 2.
"""

from __future__ import annotations

import torch

from src.cache.kv_cache import KVCache


@torch.no_grad()
def generate(model, idx: torch.Tensor, max_new_tokens: int, temperature: float = 0.0,
             use_cache: bool = True, eos_id: int | None = None) -> torch.Tensor:
    """idx: (B, T) prompt. Trả về (B, T + n_gen) — greedy khi temperature <= 0."""
    out, _ = generate_timed(model, idx, max_new_tokens, temperature, use_cache, eos_id)
    return out


@torch.no_grad()
def generate_timed(model, idx: torch.Tensor, max_new_tokens: int, temperature: float = 0.0,
                   use_cache: bool = True, eos_id: int | None = None
                   ) -> tuple[torch.Tensor, dict]:
    """Như `generate` nhưng trả thêm số đo TTFT/TPOT/tokens/s để demo Gradio và bảng 2 dùng chung.

    TTFT = thời gian lần feed đầu (prefill cả prompt). TPOT = trung bình các bước còn lại.
    """
    import time

    model.eval()
    cfg = model.cfg
    dev = idx.device
    cuda = dev.type == "cuda"

    def _sync():
        if cuda:
            torch.cuda.synchronize()

    out = idx
    cache = None
    if use_cache:
        cache = KVCache(
            n_layers=cfg.n_layer, n_kv_head=cfg.n_kv_head, head_dim=cfg.head_dim,
            capacity=idx.shape[1] + max_new_tokens, batch=idx.shape[0],
            dtype=next(model.parameters()).dtype, device=dev,
        )

    past = 0
    step_times: list[float] = []
    ttft = None
    for step in range(max_new_tokens):
        feed = out[:, past:] if use_cache else out
        _sync()
        t0 = time.perf_counter()
        logits, _, _ = model(feed, kv_cache=cache)
        _sync()
        dt = time.perf_counter() - t0
        if step == 0:
            ttft = dt                      # bước đầu = prefill
        else:
            step_times.append(dt)
        logits = logits[:, -1, :].float()

        if temperature and temperature > 0:
            probs = torch.softmax(logits / temperature, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1)
        else:
            nxt = logits.argmax(dim=-1, keepdim=True)

        out = torch.cat([out, nxt], dim=1)
        past = out.shape[1] - 1

        if eos_id is not None and bool((nxt == eos_id).all()):
            break

    n_gen = out.shape[1] - idx.shape[1]
    decode_total = sum(step_times)
    stats = {
        "use_cache": use_cache,
        "n_prompt": int(idx.shape[1]),
        "n_gen": int(n_gen),
        "ttft_ms": (ttft or 0.0) * 1000,
        "tpot_ms": (decode_total / len(step_times) * 1000) if step_times else 0.0,
        "decode_tokens_per_s": (n_gen / decode_total) if decode_total > 0 else 0.0,
        "kv_mb": (cache.memory_bytes() / 2**20) if cache is not None else 0.0,
    }
    return out, stats

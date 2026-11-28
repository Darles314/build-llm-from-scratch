"""TEST BẮT BUỘC #1 (Gate G1 / KE_HOACH §5): cache-off ≡ cache-on **từng token**.

Nếu sai một milis giây ở đây thì mọi con số bảng 2 (TTFT/TPOT/tokens/s) và demo sinh
văn bản đều vô nghĩa — KE_HOACH §6 gọi đây là "bug cache âm thầm".
"""

from __future__ import annotations

import torch

from src.cache.kv_cache import KVCache
from src.generate.decode import generate
from src.model.transformer import CausalLM


def _incremental_logits(model, ids):
    """Feed từng token một, có KV cache -> logits (B, T, V) để so với bản full."""
    b, t = ids.shape
    cfg = model.cfg
    cache = KVCache(cfg.n_layer, cfg.n_kv_head, cfg.head_dim, capacity=t, batch=b,
                    dtype=torch.float32, device=ids.device)
    outs = []
    with torch.no_grad():
        for i in range(t):
            logits, _, _ = model(ids[:, i : i + 1], kv_cache=cache)
            outs.append(logits[:, -1, :])
    return torch.stack(outs, dim=1), cache


def test_cache_off_gives_cache_on_tung_token(tiny_cfg, ids):
    torch.manual_seed(1337)
    model = CausalLM(tiny_cfg).eval()

    full, _, _ = model(ids)                       # cache-off: tính full T token
    incr, cache = _incremental_logits(model, ids)  # cache-on: từng token

    diff = (full - incr).abs().max().item()
    print(f"\n[max |Δ| logits cache-off vs cache-on] = {diff:.3e}")
    assert cache.past == ids.shape[1], "KV cache phải giữ đúng số vị trí đã đi qua"
    assert diff < 1e-5, f"cache-on lệch cache-off {diff:.3e} (ngưỡng 1e-5)"
    assert torch.allclose(full, incr, atol=1e-5, rtol=1e-4)


def test_generate_co_voi_khong_cache_giong_het_nhau(tiny_cfg, ids):
    """Đường sinh văn bản thật (dùng trong demo + bảng 2) cũng phải cho cùng chuỗi token."""
    torch.manual_seed(1337)
    model = CausalLM(tiny_cfg).eval()
    with torch.no_grad():
        on = generate(model, ids, max_new_tokens=8, temperature=0.0, use_cache=True)
        off = generate(model, ids, max_new_tokens=8, temperature=0.0, use_cache=False)
    assert torch.equal(on, off), "generate(use_cache=True) != generate(use_cache=False)"


def test_kv_cache_gqa_giuan_nua_mha(tiny_cfg):
    """Bảng 2: GQA 4 KV-head phải giữ 1 nửa KV so với MHA 8/8 (12 KB vs 24 KB/token)."""
    from src.model.config import ModelConfig

    mha = ModelConfig(**{**tiny_cfg.to_dict(), "n_kv_head": tiny_cfg.n_head})
    assert tiny_cfg.kv_bytes_per_token() * 2 == mha.kv_bytes_per_token()

    b, t = 1, tiny_cfg.block_size
    c = KVCache(tiny_cfg.n_layer, tiny_cfg.n_kv_head, tiny_cfg.head_dim, t, b)
    c.append(0, torch.zeros(b, tiny_cfg.n_kv_head, t, tiny_cfg.head_dim),
             torch.zeros(b, tiny_cfg.n_kv_head, t, tiny_cfg.head_dim))
    assert c.keys(0).shape == (b, tiny_cfg.n_kv_head, t, tiny_cfg.head_dim)
    assert c.memory_bytes() == 2 * tiny_cfg.n_layer * tiny_cfg.n_kv_head * t * tiny_cfg.head_dim * 4


def test_kv_cache_tram_phai_bao_loi(tiny_cfg, ids):
    b, t = ids.shape
    c = KVCache(tiny_cfg.n_layer, tiny_cfg.n_kv_head, tiny_cfg.head_dim, capacity=t - 1, batch=b)
    k = torch.zeros(b, tiny_cfg.n_kv_head, t, tiny_cfg.head_dim)
    try:
        c.append(0, k, k)
        raise AssertionError("phải raise khi vượt capacity")
    except ValueError as e:
        assert "tràn" in str(e)


def test_memory_bytes_nhan_voi_batch(tiny_cfg):
    """Hồi quy bug bảng 2: `memory_bytes()` bỏ quên batch -> batch 8 in ra bằng batch 1.

    Số thật: @L=2048, batch 8, model 12 lớp 4 kv-head fp16 phải là 192 MiB (dự đoán §4 ≈201 MB),
    không phải 24 MiB.
    """
    cap = tiny_cfg.block_size
    per_seq = KVCache(tiny_cfg.n_layer, tiny_cfg.n_kv_head, tiny_cfg.head_dim, cap, 1,
                      dtype=torch.float16)
    b4 = KVCache(tiny_cfg.n_layer, tiny_cfg.n_kv_head, tiny_cfg.head_dim, cap, 4,
                 dtype=torch.float16)
    assert b4.memory_bytes() == 4 * per_seq.memory_bytes()

    # mô hình thật: 12 lớp × 4 kv-head × head_dim 64 (d512/8head), fp16, L=2048, batch 8
    # = 201,326,592 B = 192 MiB — khớp dự đoán "≈201 MB @ L=2048, B=8" ở KE_HOACH §4
    c = KVCache(12, 4, 64, 2048, 8, dtype=torch.float16)
    assert c.memory_bytes() == 201_326_592, c.memory_bytes()
    assert abs(c.memory_bytes() / 2**20 - 192.0) < 1e-6, c.memory_bytes() / 2**20

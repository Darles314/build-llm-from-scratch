"""RoPE + 2 kiểu scaling ngữ cảnh dài (bảng 4: linear-interp vs base-scaling)."""

from __future__ import annotations

import torch

from src.model.config import ModelConfig
from src.model.rope import RoPE


def _cos(base: float, scaling: str, factor: float, head: int = 8, block: int = 512):
    cfg = ModelConfig(d_model=head * 8, n_head=8, n_kv_head=4, rope_base=base,
                      rope_scaling=scaling, rope_factor=factor, block_size=block,
                      base_block_size=512 if scaling != "none" else 512)
    return RoPE(cfg)


def test_goc_linear_interp_tai_p_lam_y_goc_tai_p_lam_tren_512():
    """Position Interpolation: góc tại p = factor*L của bản 2048 == góc tại p=L bản 512."""
    base = _cos(10000.0, "none", 1.0)
    interp = _cos(10000.0, "linear", 4.0, block=2048)
    c0, _ = base(torch.tensor([128.0]))
    c4, _ = interp(torch.tensor([512.0]))
    print(f"\nΔcos giữa p=512(factor4) và p=128(factor1) = {(c0 - c4).abs().max():.3e}")
    assert torch.allclose(c0, c4, atol=1e-6)


def test_base_scaling_doi_goc_so_voi_goc_goc():
    base = _cos(10000.0, "none", 1.0)
    scaled = _cos(10000.0, "base", 4.0, block=2048)
    c0, _ = base(torch.tensor([512.0]))
    c1, _ = scaled(torch.tensor([512.0]))
    print(f"\nΔcos base-scaling vs gốc tại p=512 = {(c0 - c1).abs().max():.3e}")
    assert not torch.allclose(c0, c1, atol=1e-3), "base-scaling phải đổi tần số RoPE"


def test_rope_mu_dai_toi_max_seq_va_huu_han():
    cfg = ModelConfig(d_model=64, n_head=4, n_kv_head=2, block_size=2048, base_block_size=512,
                      rope_scaling="linear", rope_factor=4.0)
    r = RoPE(cfg)
    assert cfg.max_seq == 2048
    cos, sin = r(torch.arange(2048), dtype=torch.float32)
    assert cos.shape == (2048, cfg.head_dim) and sin.shape == cos.shape
    assert torch.isfinite(cos).all() and torch.isfinite(sin).all()
    half = cfg.head_dim // 2
    assert (cos[:, :half] == cos[:, half:]).all(), "nửa sau của emb phải trùng nửa đầu"


def test_rope_khong_doi_tai_vi_tri_0():
    r = _cos(10000.0, "none", 1.0)
    cos, sin = r(torch.tensor([0.0]))
    assert torch.allclose(cos, torch.ones_like(cos), atol=1e-6)
    assert torch.allclose(sin, torch.zeros_like(sin), atol=1e-6)

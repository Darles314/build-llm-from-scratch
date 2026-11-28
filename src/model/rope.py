"""RoPE tự viết + 2 chiến lược scaling ngữ cảnh dài (kế hoạch §2, job 3).

`rope_scaling`:
  * "none"   — RoPE gốc, theta = rope_base (10000).
  * "linear" — Position Interpolation (Chen et al. 2023): giữ nguyên tần số, co vị
               trí p' = p / factor. Tính chất kiểm chứng được ở tests/test_rope.py:
               góc tại p = factor*L của bản 2048 == góc tại p = L của bản 512.
  * "base"   — Base-frequency scaling: theta' = base * factor ** (hd/(hd-2)).

Mọi thứ là tensor PyTorch thuần; không dùng class dựng sẵn của transformers.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from src.model.config import ModelConfig


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Chia đầu ra thành 2 nửa rồi xoay: (-x2, x1). Cách chuẩn của RoPE gốc."""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: (B, H, T, head_dim); cos/sin: (T, head_dim) -> trả về cùng dạng/dtype với x."""
    cos = cos.to(x.dtype).unsqueeze(0).unsqueeze(0)
    sin = sin.to(x.dtype).unsqueeze(0).unsqueeze(0)
    return x * cos + _rotate_half(x) * sin


class RoPE(nn.Module):
    """Tính cos/sin theo `positions` (không dựng bảng hằng số — đơn giản và đủ nhanh).

    `inv_freq` là buffer fp32, đăng ký để tự lên GPU theo `.to(device)` của mô hình.
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        hd = cfg.head_dim
        self.head_dim = hd
        self.scaling = cfg.rope_scaling
        self.factor = float(cfg.rope_factor)

        if cfg.rope_scaling == "base":
            # Base-frequency scaling (nâng theta) — công thức linear-scaling của LLaMA.
            theta = float(cfg.rope_base) * (self.factor ** (hd / (hd - 2.0)))
        else:
            theta = float(cfg.rope_base)

        inv_freq = 1.0 / (theta ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, positions: torch.Tensor, dtype: torch.dtype | None = None
                ) -> tuple[torch.Tensor, torch.Tensor]:
        """positions: (T,) -> (cos, sin) dạng (T, head_dim), dtype theo q/k."""
        pos = positions.to(device=self.inv_freq.device, dtype=torch.float32)
        if self.scaling == "linear" and self.factor != 1.0:
            pos = pos / self.factor  # Position Interpolation
        freqs = torch.outer(pos, self.inv_freq)          # fp32 để góc chính xác
        emb = torch.cat((freqs, freqs), dim=-1)
        cos, sin = emb.cos(), emb.sin()                  # lượng giác ở fp32
        if dtype is not None:
            cos, sin = cos.to(dtype), sin.to(dtype)      # hạ precision sau khi đã tính góc
        return cos, sin

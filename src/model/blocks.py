"""Khối dựng sẵn tự viết: RMSNorm + SwiGLU (kế hoạch §1: RMSNorm, SwiGLU hidden 1344)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """RMSNorm(x) = x / RMS(x) * weight, eps=1e-5, tính ở fp32 rồi trả về dtype gốc."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        xf = x.float()
        norm = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (norm * self.weight.float()).to(dtype)


class SwiGLU(nn.Module):
    """SwiGLU(x) = down( silu(gate(x)) * up(x) ) — 3 ma trận, không bias."""

    def __init__(self, d_model: int, hidden: int) -> None:
        super().__init__()
        self.gate = nn.Linear(d_model, hidden, bias=False)
        self.up = nn.Linear(d_model, hidden, bias=False)
        self.down = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))

    @property
    def hidden(self) -> int:
        return self.gate.out_features


class MLP(nn.Module):
    """FFN dense = một SwiGLU duy nhất (nền so sánh của MoE ở bảng 3)."""

    def __init__(self, d_model: int, hidden: int) -> None:
        super().__init__()
        self.act = SwiGLU(d_model, hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x)

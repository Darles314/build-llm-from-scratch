"""Attention decoder-only tự viết: QKV + GQA + QK-norm + RoPE + SDPA + KV cache.

Được phép theo AGENTS.md §2: `F.scaled_dot_product_attention`. Lớp này là
`torch.nn.Module` tự viết hoàn toàn, không kế thừa class dựng sẵn nào.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.blocks import RMSNorm
from src.model.config import ModelConfig
from src.model.rope import RoPE, apply_rotary


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.n_head = cfg.n_head
        self.n_kv_head = cfg.n_kv_head
        self.head_dim = cfg.head_dim
        self.groups = cfg.n_head // cfg.n_kv_head
        self.d_model = cfg.d_model

        self.q_proj = nn.Linear(cfg.d_model, cfg.n_head * cfg.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.kv_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.kv_dim, bias=False)
        self.o_proj = nn.Linear(cfg.n_head * cfg.head_dim, cfg.d_model, bias=False)

        self.qk_norm = cfg.qk_norm
        if cfg.qk_norm:
            self.q_norm = RMSNorm(cfg.head_dim)
            self.k_norm = RMSNorm(cfg.head_dim)
        self.rope = RoPE(cfg)
        self.dropout_p = cfg.dropout

    # ---------------------------------------------------------------- helpers
    def _split_heads(self, x: torch.Tensor, n_heads: int) -> torch.Tensor:
        b, t, _ = x.shape
        return x.view(b, t, n_heads, self.head_dim).transpose(1, 2)  # (B,H,T,D)

    def _causal_mask(self, q_len: int, kv_len: int, device: torch.device) -> torch.Tensor:
        """Mask bool (q_len, kv_len): True = được nhìn. Bottom-right aligned."""
        i = torch.arange(q_len, device=device).unsqueeze(1)
        j = torch.arange(kv_len, device=device).unsqueeze(0)
        past = kv_len - q_len
        return (j <= i + past)

    # ---------------------------------------------------------------- forward
    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        kv_cache=None,
        layer_idx: int = 0,
    ) -> torch.Tensor:
        """x: (B, T, d_model). kv_cache: KVCache|None. Trả về (B, T, d_model).

        - kv_cache=None  -> tính full trên chính T token (dùng cho train / cache-off).
        - kv_cache!=None -> append K,V mới rồi attention trên toàn bộ past+T (cache-on).
        """
        b, t, _ = x.shape

        q = self._split_heads(self.q_proj(x), self.n_head)
        k = self._split_heads(self.k_proj(x), self.n_kv_head)
        v = self._split_heads(self.v_proj(x), self.n_kv_head)

        if self.qk_norm:                      # QK-norm TRƯỚC RoPE (đồng nhất như đã ghi ở KE_HOACH)
            q = self.q_norm(q)
            k = self.k_norm(k)

        cos, sin = self.rope(positions, dtype=q.dtype)
        q = apply_rotary(q, cos, sin)
        k = apply_rotary(k, cos, sin)

        if kv_cache is not None:
            kv_cache.append(layer_idx, k, v)
            k = kv_cache.keys(layer_idx)
            v = kv_cache.values(layer_idx)

        kv_len = k.shape[2]
        is_causal = (kv_len == t)
        attn_mask = None if is_causal else self._causal_mask(t, kv_len, x.device)

        try:
            out = F.scaled_dot_product_attention(
                q, k, v,
                is_causal=is_causal,
                attn_mask=attn_mask,
                dropout_p=self.dropout_p if self.training else 0.0,
                enable_gqa=True,
            )
        except TypeError:                      # torch cũ không có enable_gqa -> lặp KV
            out = F.scaled_dot_product_attention(
                q, _repeat_kv(k, self.groups), _repeat_kv(v, self.groups),
                is_causal=is_causal, attn_mask=attn_mask,
                dropout_p=self.dropout_p if self.training else 0.0,
            )

        out = out.transpose(1, 2).contiguous().view(b, t, self.n_head * self.head_dim)
        return self.o_proj(out)


def _repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return x
    b, h, t, d = x.shape
    return x[:, :, None].expand(b, h, n_rep, t, d).reshape(b, h * n_rep, t, d)

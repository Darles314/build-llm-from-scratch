"""Mixture-of-Experts tự viết: router softmax top-k, aux load-balancing, z-loss.

Kiểu Mixtral (§2.1): MỖI expert giữ nguyên chiều rộng SwiGLU của dense (1344), nên
    tổng params MoE4 = dense + (N-1) x FFN/lớp  = 112.76M
    active/token      = top-2                    =  63.21M   (compute ~1.72x dense)

`moe_mode`:
  * "sparse" — chỉ tính top-k expert (bản chính của job 2).
  * "dense"  — tính CẢ 4 expert, trọng số softmax đầy đủ (ablation throughput bảng 3).

`moe_init: dense_copy` (§1.1): copy trọng số FFN của dense sang CẢ N expert + router = 0
-> mọi expert giống hệt FFN gốc, router đồng đều 1/N -> **logits không đổi** (Gate G1).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.blocks import SwiGLU
from src.model.config import ModelConfig


class Router(nn.Module):
    """Softmax gating đơn giản: Linear(d_model, n_expert), không bias.

    Mặc định khởi tạo **0** (đồng đều tuyệt đối) để test dense_copy so được logits
    bằng đúng 0.0. Đối xứng sẽ được phá bằng nhiễu nhỏ ở bước train (xem
    `src/train/trainer.py::break_router_symmetry`, ghi chú trong KE_HOACH.md §10).
    """

    def __init__(self, d_model: int, n_expert: int) -> None:
        super().__init__()
        self.gate = nn.Linear(d_model, n_expert, bias=False)
        nn.init.zeros_(self.gate.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.gate(x)


class MoEBlock(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.n_expert = cfg.n_expert
        self.top_k = cfg.moe_top_k
        self.mode = cfg.moe_mode
        self.experts = nn.ModuleList(
            [SwiGLU(cfg.d_model, cfg.expert_hidden) for _ in range(cfg.n_expert)]
        )
        self.router = Router(cfg.d_model, cfg.n_expert)

    # ------------------------------------------------------------------ helpers
    def _dispatch(self, x: torch.Tensor
                  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """-> (out (N_tok,D), probs (N_tok,E), mask (N_tok,E) hard, logits fp32)."""
        n_tok = x.shape[0]
        logits = self.router(x).float()
        probs = torch.softmax(logits, dim=-1)

        if self.mode == "sparse":
            topk_val, topk_idx = probs.topk(self.top_k, dim=-1)
            weights = topk_val / topk_val.sum(dim=-1, keepdim=True).clamp_min(1e-9)
            mask = torch.zeros_like(probs)
            mask.scatter_(1, topk_idx, 1.0)
            # Trải trọng số top-k lên đủ E cột để tra cứu theo id expert (w[tok, e]).
            full_w = probs.new_zeros(probs.shape).scatter_(1, topk_idx, weights)
            out = torch.zeros_like(x)
            for e in range(self.n_expert):
                sel = mask[:, e] > 0
                if not bool(sel.any()):
                    continue
                w = full_w[sel, e].unsqueeze(-1).to(x.dtype)
                out[sel] = out[sel] + self.experts[e](x[sel]) * w
            return out, probs, mask, logits

        # dense: tính hết mọi expert, trọng số softmax đầy đủ (ablation)
        out = torch.zeros_like(x)
        for e in range(self.n_expert):
            out = out + self.experts[e](x) * probs[:, e : e + 1].to(x.dtype)
        return out, probs, probs.detach(), logits

    # ------------------------------------------------------------------ forward
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        b, t, d = x.shape
        x2 = x.reshape(-1, d)
        out, probs, mask, logits = self._dispatch(x2)

        n_tok, e = probs.shape
        f = mask.sum(dim=0) / n_tok                       # tỉ lệ token vào từng expert
        p = probs.mean(dim=0)                             # xác suất trung bình (khác 0)
        aux = (e * (f.detach() * p).sum()).to(x.dtype)    # Shazeer 2022
        z_loss = torch.logsumexp(logits, dim=-1).pow(2).mean().to(x.dtype)

        with torch.no_grad():
            p_np = probs.detach()
            entropy = -(p_np.clamp_min(1e-12) * p_np.clamp_min(1e-12).log()).sum(-1).mean()
            metrics = {
                "router_entropy": float(entropy),
                "expert_load": [float(v) for v in f],
                "router_prob_mean": [float(v) for v in p],
                "router_prob_max": float(p_np.max(-1).values.mean()),
            }
        return out.reshape(b, t, d), aux, z_loss, metrics


def init_dense_copy(moe: MoEBlock, ffn: SwiGLU) -> None:
    """moe_init=dense_copy: FFN của dense -> cả N expert, router về 0 (đồng đều).

    Đây là bước bắt buộc để Gate G1 kiểm được "logits không đổi" và để so sánh
    dense vs MoE trên CÙNG nền khởi tạo (§2.1 điểm 3).
    """
    src = ffn.state_dict()  # {"gate.weight","up.weight","down.weight"}
    for expert in moe.experts:
        res = expert.load_state_dict(src, strict=True)
        if res.missing_keys or res.unexpected_keys:  # lưu ý: namedtuple luôn truthy, phải soi 2 list
            raise RuntimeError(f"dense_copy thất bại: {res}")
    nn.init.zeros_(moe.router.gate.weight)

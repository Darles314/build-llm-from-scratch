"""Transformer decoder-only tự viết: pre-norm RMSNorm + Attention(GQA) + MLP/MoE.

API đã chốt ở KE_HOACH §3:
    CausalLM(cfg).forward(input_ids, positions, kv_cache) -> (logits, aux_loss, metrics)

Quy ước:
  * `aux_loss` = moe_aux_alpha * aux + moe_z_alpha * z-loss (tổng mọi layer); dense = 0.
  * `metrics`  dict: router_entropy / expert_load / params để in ra bảng 3.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.attention import Attention
from src.model.blocks import MLP, RMSNorm
from src.model.config import ModelConfig
from src.model.moe import MoEBlock, init_dense_copy


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.input_norm = RMSNorm(cfg.d_model)
        self.attn = Attention(cfg)
        self.post_attn_norm = RMSNorm(cfg.d_model)
        self.mlp: nn.Module = MoEBlock(cfg) if cfg.use_moe else MLP(cfg.d_model, cfg.ffn_hidden)
        self.is_moe = cfg.use_moe

    def forward(self, x, positions, kv_cache=None):
        h = self.attn(self.input_norm(x), positions, kv_cache=kv_cache, layer_idx=self.layer_idx)
        x = x + h
        normed = self.post_attn_norm(x)
        if self.is_moe:
            mlp_out, aux, z, metrics = self.mlp(normed)
        else:
            mlp_out = self.mlp(normed)
            zero = x.new_zeros(())
            aux, z, metrics = zero, zero, {}
        x = x + mlp_out
        return x, aux, z, metrics


class CausalLM(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.transformer = nn.ModuleList([Block(cfg, i) for i in range(cfg.n_layer)])
        self.ln_f = RMSNorm(cfg.d_model)
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.d_model)
        if cfg.tied_embeddings:
            self.lm_head = None
        else:
            self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self._init_weights()

    # ------------------------------------------------------------------- init
    def _init_weights(self) -> None:
        std = self.cfg.init_std
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=std)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=std)
        # Scale projection trên nhánh residual (GPT-2 style): 1/sqrt(2*n_layer).
        scale = std / math.sqrt(2.0 * self.cfg.n_layer)
        for blk in self.transformer:
            nn.init.normal_(blk.attn.o_proj.weight, mean=0.0, std=scale)
            if blk.is_moe:
                for e in blk.mlp.experts:
                    nn.init.normal_(e.down.weight, mean=0.0, std=scale)
            else:
                nn.init.normal_(blk.mlp.act.down.weight, mean=0.0, std=scale)
        if not self.cfg.tied_embeddings:
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=std)

    @property
    def head_weight(self) -> torch.Tensor:
        return self.embed_tokens.weight if self.cfg.tied_embeddings else self.lm_head.weight

    # ---------------------------------------------------------------- forward
    def forward(self, input_ids, positions=None, kv_cache=None):
        """input_ids: (B,T) int64 -> (logits (B,T,V), aux_loss scalar, metrics dict)."""
        if positions is None:
            past = kv_cache.past if kv_cache is not None else 0
            positions = torch.arange(input_ids.shape[1], device=input_ids.device) + past

        x = self.embed_tokens(input_ids)
        aux_sum = x.new_zeros(())
        z_sum = x.new_zeros(())
        ent_sum = 0.0
        load_rows: list[list[float]] = []
        for blk in self.transformer:
            x, aux, z, metrics = blk(x, positions, kv_cache=kv_cache)
            aux_sum = aux_sum + aux
            z_sum = z_sum + z
            if metrics:
                ent_sum += metrics["router_entropy"]
                load_rows.append(metrics["expert_load"])

        n_moe = len(load_rows)
        aux_loss = self.cfg.moe_aux_alpha * aux_sum + self.cfg.moe_z_alpha * z_sum
        metrics = {"n_moe_layers": n_moe}
        if n_moe:
            n_layer = self.cfg.n_layer
            metrics["router_entropy"] = ent_sum / n_moe
            metrics["router_entropy_max"] = math.log(self.cfg.n_expert)
            metrics["expert_load"] = [
                sum(row[i] for row in load_rows) / n_moe for i in range(self.cfg.n_expert)
            ]
            metrics["aux_raw"] = float(aux_sum.detach()) / n_moe
            metrics["z_raw"] = float(z_sum.detach()) / n_moe
            metrics["aux_term"] = float((self.cfg.moe_aux_alpha * aux_sum).detach())
            metrics["z_term"] = float((self.cfg.moe_z_alpha * z_sum).detach())

        logits = F.linear(self.ln_f(x), self.head_weight)
        return logits, aux_loss, metrics

    # ------------------------------------------------------------ sinh logits cuối
    def logits_last(self, input_ids, kv_cache=None, positions=None):
        logits, _, _ = self.forward(input_ids, positions=positions, kv_cache=kv_cache)
        return logits[:, -1, :]

    # ----------------------------------------------------------- dense -> MoE (job 2)
    @classmethod
    def from_dense_checkpoint(cls, dense: "CausalLM", moe_cfg: ModelConfig,
                              moe_init: str = "dense_copy") -> "CausalLM":
        """Job 2: dựng MoE rồi nạp trọng số dense.

        moe_init = "dense_copy": copy FFN của dense sang CẢ N expert, router = 0
        -> logits phải GIỐNG HẸT dense (Gate G1). "random": để nguyên khởi tạo lại.
        """
        if moe_init not in ("dense_copy", "random"):
            raise ValueError(f"moe_init={moe_init} (phải là dense_copy|random)")
        model = cls(moe_cfg)
        dense_sd = {k: v for k, v in dense.state_dict().items()}
        if moe_init == "random":
            model.load_state_dict({k: v for k, v in dense_sd.items()
                                   if _is_non_moe_key(k, model)}, strict=False)
            return model

        dst = model.state_dict()
        mapped: dict[str, torch.Tensor] = {}
        for k, v in dense_sd.items():
            if ".mlp.act." in k:                      # FFN dense -> mỗi expert
                head, tail = k.split(".mlp.act.")     # "transformer.0", "gate.weight"
                for e in range(moe_cfg.n_expert):
                    mapped[f"{head}.mlp.experts.{e}.{tail}"] = v.clone()
            elif k.startswith("transformer.") or k in ("ln_f.weight", "embed_tokens.weight"):
                mapped[k] = v.clone()
            else:
                raise KeyError(f"không nhận diện key dense {k!r} khi dense_copy")
        missing = [k for k in dst if k not in mapped]
        unexpected = [k for k in mapped if k not in dst]
        # Router là mô-đun duy nhất được PHÉP chưa có trọng số dense (khởi tạo 0).
        bad_missing = [k for k in missing if ".router." not in k]
        if bad_missing or unexpected:
            raise RuntimeError(
                f"dense_copy khớp trọng số sai: missing={bad_missing[:6]} "
                f"unexpected={unexpected[:6]}"
            )
        model.load_state_dict(mapped, strict=False)
        for blk in model.transformer:
            if blk.is_moe:
                init_dense_copy(blk.mlp, blk.mlp.experts[0])  # bảo đảm router = 0
        return model


def _is_non_moe_key(k: str, model: CausalLM) -> bool:
    return k in model.state_dict() and ".mlp.experts." not in k and ".router." not in k

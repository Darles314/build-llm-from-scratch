"""Cấu hình mô hình tự chứa — mọi thứ mô hình cần đều nằm trong một file YAML.

Nguyên tắc của repo: một file YAML duy nhất (đã trừ `train:`/`init_from`) là đủ để
khởi tạo lại chính xác một mô hình. `ModelConfig` không đọc từ network, không có
giá trị mặc định ngầm nào nằm ngoài dataclass này.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import yaml


@dataclass
class ModelConfig:
    vocab_size: int = 8192
    n_layer: int = 12
    n_head: int = 8
    n_kv_head: int = 4          # GQA; bằng n_head là tắt GQA (ablation MHA)
    d_model: int = 512
    ffn_hidden: int = 1344      # SwiGLU hidden cho mô hình dense
    rope_base: float = 10000.0
    rope_scaling: str = "none"  # none | linear | base
    rope_factor: float = 1.0    # 4.0 = 512 -> 2048
    block_size: int = 512
    base_block_size: int = 512   # block đã pretrain; rope_factor tính trên base này
    dropout: float = 0.0
    use_moe: bool = False
    n_expert: int = 4
    moe_expert_hidden: int = 1344  # chiều rộng FFN CỦA MỖI expert (mặc định = ffn_hidden, kiểu Mixtral)
    moe_top_k: int = 2
    moe_aux_alpha: float = 0.01
    moe_z_alpha: float = 1e-3
    moe_mode: str = "sparse"    # sparse | dense
    qk_norm: bool = True
    tied_embeddings: bool = True
    init_std: float = 0.02
    dtype: str = "bfloat16"

    def __post_init__(self) -> None:
        self.rope_factor = float(self.rope_factor)   # giữ đúng semantics của property cũ
        if self.d_model % self.n_head:
            raise ValueError(f"d_model {self.d_model} chia hết cho n_head {self.n_head}")
        if self.n_head % self.n_kv_head:
            raise ValueError(f"n_head {self.n_head} phải là bội số của n_kv_head {self.n_kv_head}")
        if self.rope_scaling not in ("none", "linear", "base"):
            raise ValueError(f"rope_scaling={self.rope_scaling} (phải là none|linear|base)")
        if self.moe_mode not in ("sparse", "dense"):
            raise ValueError(f"moe_mode={self.moe_mode} (phải là sparse|dense)")
        if self.moe_top_k > self.n_expert:
            raise ValueError(f"moe_top_k {self.moe_top_k} > n_expert {self.n_expert}")
        if self.moe_expert_hidden <= 0:
            raise ValueError(f"moe_expert_hidden {self.moe_expert_hidden} phải > 0")
        if self.rope_scaling == "none" and self.rope_factor != 1.0:
            raise ValueError("rope_factor != 1.0 khi rope_scaling == 'none'")
        if self.rope_scaling != "none" and round(self.base_block_size * self.rope_factor) != self.block_size:
            raise ValueError(
                f"block_size {self.block_size} phải = base_block_size {self.base_block_size} x rope_factor {self.rope_factor}"
            )

    # ---- dẫn xuất ---------------------------------------------------------
    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_head

    @property
    def kv_dim(self) -> int:
        return self.n_kv_head * self.head_dim

    # Ghi chú (sửa ở máy nhà): `rope_factor` để là property + setter, nhưng khi đó
    # dataclass dùng chính object property làm giá trị mặc định -> `ModelConfig()` gọi
    # không tham số vỡ ra với `TypeError: float() argument ... not 'property'`.
    # Nay bỏ property (field thường là đủ) và ép kiểu float ngay trong __post_init__.

    @property
    def max_seq(self) -> int:
        """Độ dài RoPE cache phải phủ được = block hiện tại (kế hoạch §2).

        `rope_factor` luôn tính trên `base_block_size` (512 -> 2048 là factor 4),
        nên không được nhân factor vào `block_size` đã ở 2048.
        """
        return int(max(self.block_size, round(self.base_block_size * self.rope_factor)))

    @property
    def expert_hidden(self) -> int:
        """Chiều rộng SwiGLU của MỖI expert (kế hoạch §2, bản 1.1).

        Mặc định = `ffn_hidden` (1344): mỗi expert to bằng FFN của mô hình dense, nên
        tổng tham số MoE = dense + (n_expert-1) x FFN/lớp (kiểu Mixtral). Muốn ép ngân
        sách tham số về bằng dense thì đặt `moe_expert_hidden = ffn_hidden // n_expert`.
        """
        return self.moe_expert_hidden

    @property
    def moe_total_ratio(self) -> float:
        """MoE gấp dense bao nhiêu lần về TỔNG tham số (cột bắt buộc ở bảng 3).

        dense 38.4M -> MoE4 112.8M (2.93x); MoE8 212M (5.51x).
        """
        if not self.use_moe:
            return 1.0
        dense = ModelConfig(**{**self.to_dict(), "use_moe": False})
        return self.n_params() / dense.n_params()

    @property
    def dtype_torch(self):
        import torch

        return getattr(torch, self.dtype)

    # ---- serialization ---------------------------------------------------
    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ModelConfig":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in known})

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ModelConfig":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"{path}: thiếu key 'model:'")
        model = raw.get("model", raw)
        return cls.from_dict(model)

    def save_yaml(self, path: str | Path) -> None:
        Path(path).write_text(
            yaml.safe_dump({"model": self.to_dict()}, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )

    def save_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def from_json(cls, path: str | Path) -> "ModelConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    # ---- sizing ----------------------------------------------------------
    def n_params(self) -> int:
        """Tổng tham số, đếm đúng cả phần attention GQA (bảng 'Core sanity').

        Sửa ở máy nhà: công thức cũ **thiếu 2 RMSNorm(head_dim) của QK-norm** nên số
        đếm thật của mô hình lệch so với hợp đồng (tiny lệch 64, bản 12 lớp lệch 1.536).
        Làm đúng rồi thì các con số đã công bố vẫn nguyên khi làm tròn: dense 38.42M,
        MoE4 112.76M (active 63.2156M).
        """
        d = self.d_model
        attn = 2 * d * d + 2 * d * self.kv_dim  # q, o + k, v (không bias)
        if self.qk_norm:
            attn += 2 * self.head_dim           # RMSNorm cho Q và K (từng head)
        if self.use_moe:
            e = self.expert_hidden
            mlp = d * self.n_expert + self.n_expert * 3 * d * e  # router + N x SwiGLU
        else:
            mlp = 3 * d * self.ffn_hidden
        per_layer = 2 * d + attn + mlp  # 2 RMSNorm
        total = self.n_layer * per_layer + d  # ln_f (head dùng chung embedding khi tied)
        return total + self.vocab_size * d

    @property
    def n_experts_active(self) -> int:
        """Số expert chạy thật mỗi token: `moe_mode=dense` bật CẢ N expert, không phải top_k.

        Bug đã gặp 28/11: ablation `moe_mode=dense` in ra active=63.2M / compute_ratio=1.724
        (hệt bản sparse) dù thực tế nó chạy cả 4 expert -> bảng 3 sẽ sai cột định giá compute,
        đúng cột mà AGENTS §5 bắt buộc phải có khi kết luận về MoE.
        """
        if not self.use_moe:
            return 0
        return self.n_expert if self.moe_mode == "dense" else self.moe_top_k

    def n_params_active(self) -> int:
        """Tham số 'chạy' mỗi step/token: MoE sparse chỉ dùng top_k experts (bảng 3).

        Với MoE4 full-width (e=1344, k=2): 112.8M total -> 63.2M active.
        MoE8 full-width cũng 63.2M active (top-2 x 1344) nhưng 212M total.
        `moe_mode=dense`: không có expert nào nằm idle -> active = total.
        """
        if not self.use_moe:
            return self.n_params()
        idle = (self.n_expert - self.n_experts_active) * 3 * self.d_model * self.expert_hidden
        return self.n_params() - self.n_layer * idle

    def compute_ratio_vs_dense(self) -> float:
        """Tỉ lệ FLOPs/token của MoE so với dense (định giá throughput công bằng ở bảng 3).

        Phần attention không đổi; phần FFN chạy `n_experts_active` experts nên gấp ngần ấy lần.
        Với e=ffn_hidden, top_k=2: (attn + 2*FFN) / (attn + FFN) ~ 1.72x trên lớp.
        """
        d = self.d_model
        attn = 2 * d * d + 2 * d * self.kv_dim
        ffn = 3 * d * self.ffn_hidden
        if not self.use_moe:
            return 1.0
        moe = attn + self.n_experts_active * 3 * d * self.expert_hidden
        return moe / (attn + ffn)

    def kv_bytes_per_token(self, bytes_per_el: int = 2) -> int:
        """KV cache = 2 * n_layer * n_kv_head * head_dim * L * batch * dtype_bytes (kế hoạch §4.4)."""
        return 2 * self.n_layer * self.n_kv_head * self.head_dim * bytes_per_el

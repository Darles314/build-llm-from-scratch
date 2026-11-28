"""Fixtures dùng chung — mô hình 2 lớp tiny (AGENTS.md §Quy trình.2: test CPU trước)."""

from __future__ import annotations

import pytest

from src.model.config import ModelConfig

TINY = dict(
    vocab_size=512, n_layer=2, n_head=4, n_kv_head=2, d_model=64, ffn_hidden=128,
    rope_base=10000.0, rope_scaling="none", rope_factor=1.0, block_size=32,
    dropout=0.0, use_moe=False, qk_norm=True, tied_embeddings=True,
    init_std=0.02, dtype="float32",
)

TINY_MOE = dict(TINY, use_moe=True, n_expert=4, moe_expert_hidden=128,
                moe_top_k=2, moe_aux_alpha=0.01, moe_z_alpha=1e-3, moe_mode="sparse")


@pytest.fixture()
def tiny_cfg() -> ModelConfig:
    return ModelConfig(**TINY)


@pytest.fixture()
def tiny_moe_cfg() -> ModelConfig:
    return ModelConfig(**TINY_MOE)


@pytest.fixture()
def ids():
    import torch

    g = torch.Generator().manual_seed(1337)
    return torch.randint(0, 512, (2, 16), generator=g)

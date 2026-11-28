"""Gate G1 (KE_HOACH §5): dense tiny overfit 1 batch — mất mát phải xuống ~0.7.

Đây là hàng rào "mô hình học được thật" trước khi bỏ hàng chục giờ GPU vào job 1.
File này cũng chứa test hồi quy cho `ModelConfig` (lỗi `ModelConfig()` không tham số).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from src.model.config import ModelConfig
from src.model.transformer import CausalLM
from src.train.config import TrainConfig, load_train_config
from src.train.trainer import build_optimizer, lr_at


def test_dense_tiny_overfit_1_batch(tiny_cfg):
    torch.manual_seed(1337)
    model = CausalLM(tiny_cfg).train()

    seq = torch.arange(1, tiny_cfg.block_size + 1)          # 1..32
    x = seq.unsqueeze(0).repeat(4, 1)                        # (4, 32)
    y = torch.roll(seq, -1).unsqueeze(0).repeat(4, 1)         # dự đoán kế tiếp

    opt = build_optimizer(model, lr=3e-3, beta1=0.9, beta2=0.95, weight_decay=0.0)
    trace = []
    for step in range(300):
        opt.zero_grad(set_to_none=True)
        logits, aux, _ = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1)) + aux
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        trace.append(loss.item())

    first, last = trace[0], trace[-1]
    print(f"\n[G1] overfit 1 batch: loss {first:.4f} -> {last:.4f} "
          f"(min={min(trace):.4f}, NaN={sum(1 for v in trace if not math.isfinite(v))})")
    assert all(math.isfinite(v) for v in trace), "loss có NaN/inf khi overfit"
    assert last < 0.7, f"NGƯỠNG G1: loss phải ~0.7 trở xuống, nhận {last:.4f}"
    assert last < first * 0.5, "loss phải giảm rõ rệt"


def test_model_config_goi_khong_tham_so_song():
    """Hồi quy: dataclass có field `rope_factor` + property cùng tên từng làm vỡ dòng này."""
    cfg = ModelConfig()
    assert cfg.rope_factor == 1.0
    assert isinstance(cfg.rope_factor, float)
    assert cfg.n_params() > 0


def test_config_hop_dong_tham_so_that():
    """Đúng bộ số đã chốt ở KE_HOACH §1: dense 38.42M / MoE4 112.76M-63.21M / 12 KB-token."""
    base = ModelConfig.from_yaml("configs/base512.yaml")
    moe = ModelConfig.from_yaml("configs/moe4.yaml")
    print(f"\n[hợp đồng] dense={base.n_params():,}  MoE4={moe.n_params():,} "
          f"active={moe.n_params_active():,} compute={moe.compute_ratio_vs_dense():.3f}")
    assert abs(base.n_params() - 38.42e6) < 1e5, base.n_params()
    assert abs(moe.n_params() - 112.76e6) < 1e5, moe.n_params()
    assert abs(moe.n_params_active() - 63.21e6) < 1e5, moe.n_params_active()
    assert abs(moe.compute_ratio_vs_dense() - 1.72) < 0.02
    assert base.kv_bytes_per_token() == 12 * 1024
    assert moe.kv_bytes_per_token() == 12 * 1024, "MoE không được đổi kích thước KV cache"
    assert sum(p.numel() for p in CausalLM(base).parameters()) == base.n_params()
    assert sum(p.numel() for p in CausalLM(moe).parameters()) == moe.n_params()


def test_cosine_lr_warmup():
    cfg = TrainConfig(lr=3e-4, lr_min=3e-5, warmup_steps=2000, max_steps=18750)
    assert lr_at(0, cfg) == cfg.lr / 2000
    assert abs(lr_at(1999, cfg) - cfg.lr) < 1e-9
    assert abs(lr_at(18749, cfg) - cfg.lr_min) < 1e-6
    assert lr_at(25000, cfg) == cfg.lr_min  # không extrapolate ra ngoài cosine


def test_tai_duoc_checkpoint_lam_loss_tiep_tuc_lam_giam(tmp_path, tiny_cfg):
    """[N4]+§2: checkpoint resume phải tiếp tục được đúng chỗ cũ (job nào cũng có resume)."""
    from src.train.checkpoint import load_checkpoint, save_checkpoint

    seq = torch.arange(1, tiny_cfg.block_size + 1).unsqueeze(0).repeat(2, 1)
    y = torch.roll(seq, -1)

    def run(model, opt, n):
        model.train()
        loss = float("nan")
        for _ in range(n):
            opt.zero_grad(set_to_none=True)
            logits, _, _ = model(seq)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        return loss.item()

    # A: chạy liền 100 bước
    torch.manual_seed(1337)
    ma = CausalLM(tiny_cfg)
    oa = build_optimizer(ma, 1e-3, 0.9, 0.95, 0.0)
    loss_a = run(ma, oa, 100)

    # B: 50 bước -> lưu checkpoint -> model + optimizer mới -> load -> 50 bước tiếp
    torch.manual_seed(1337)
    mb = CausalLM(tiny_cfg)
    ob = build_optimizer(mb, 1e-3, 0.9, 0.95, 0.0)
    run(mb, ob, 50)
    save_checkpoint(tmp_path / "latest.pt", mb, ob, 50,
                    {"job": "t", "model_config": tiny_cfg.to_dict()})

    mc = CausalLM(tiny_cfg)
    oc = build_optimizer(mc, 1e-3, 0.9, 0.95, 0.0)
    payload = load_checkpoint(tmp_path / "latest.pt", mc, oc)
    assert payload["step"] == 50
    assert payload["extra"]["model_config"]["d_model"] == tiny_cfg.d_model
    loss_b = run(mc, oc, 50)

    print(f"\n[resume] liền 100 bước={loss_a:.6f}; 50 + load + 50={loss_b:.6f}")
    assert abs(loss_a - loss_b) < 1e-5, "resume không tái hiện được đường loss"

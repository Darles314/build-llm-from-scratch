"""TEST BẮT BUỘC #2 (Gate G1 / KE_HOACH §2.1 điểm 3): `dense_copy` sang MoE4 **logits không đổi**.

Kỳ vọng lý thuyết: router = 0 -> softmax đồng đều 1/4; top-2 lấy 2 expert có trọng số
bằng nhau (0.5/0.5, chính xác tuyệt đối trong fp32); cả 4 expert được copy nguyên FFN
dense -> tổng có giá trị đúng bằng FFN dense -> logits từng phần tử bằng nhau **từng bit**.
"""

from __future__ import annotations

import math

import torch

from src.model.moe import init_dense_copy
from src.model.transformer import CausalLM
from src.train.trainer import break_router_symmetry


def test_dense_copy_giu_nguyen_logits(tiny_cfg, tiny_moe_cfg, ids):
    torch.manual_seed(1337)
    dense = CausalLM(tiny_cfg).eval()
    moe = CausalLM.from_dense_checkpoint(dense, tiny_moe_cfg, "dense_copy").eval()

    with torch.no_grad():
        logits_dense, aux_dense, _ = dense(ids)
        logits_moe, aux_moe, m = moe(ids)

    diff = (logits_dense - logits_moe).abs().max().item()
    print(f"\n[max |Δ| logits dense vs MoE4-dense_copy] = {diff:.3e}  "
          f"equal={torch.equal(logits_dense, logits_moe)}")
    print(f"router entropy = {m['router_entropy']:.6f} (kỳ vọng ln(4)={math.log(4):.6f})")
    print(f"expert load    = {[round(v, 4) for v in m['expert_load']]}")

    assert torch.equal(logits_dense, logits_moe), f"logits đổi sau dense_copy (maxΔ={diff})"
    assert math.isclose(m["router_entropy"], math.log(4), abs_tol=1e-6)
    assert aux_dense.item() == 0.0, "mô hình dense phải có aux_loss = 0"
    assert aux_moe.item() > 0.0, "MoE phải có phần aux + z-loss trong loss"


def test_dense_copy_khong_lam_doi_dinh_luong_params(tiny_cfg, tiny_moe_cfg):
    """Bảng 3 bắt buộc có cột tổng params / active / compute-ratio — test con số thật."""
    d, m = tiny_cfg.n_params(), tiny_moe_cfg.n_params()
    a = tiny_moe_cfg.n_params_active()
    print(f"\ntiny dense={d:,}  MoE4 total={m:,}  active={a:,}  "
          f"ratio={tiny_moe_cfg.moe_total_ratio:.3f} compute={tiny_moe_cfg.compute_ratio_vs_dense():.3f}")
    assert m > d and a < m
    assert torch_model_params(tiny_moe_cfg) == m, "config.n_params() lệch số đếm thật"

    from src.model.config import ModelConfig

    real_dense = sum(p.numel() for p in CausalLM(tiny_cfg).parameters())
    assert real_dense == tiny_cfg.n_params(), "config.n_params() dense lệch số đếm thật"


def torch_model_params(cfg) -> int:
    return sum(p.numel() for p in CausalLM(cfg).parameters())


def test_dense_copy_ran_phia_voi_trong_so_dong_nhat(tiny_cfg, tiny_moe_cfg, ids):
    """Nạn ngụy biện: nếu router 0 mà expert KHÁC nhau thì logits phải ĐỔI (test không được rỗng)."""
    torch.manual_seed(1337)
    dense = CausalLM(tiny_cfg).eval()
    moe = CausalLM.from_dense_checkpoint(dense, tiny_moe_cfg, "dense_copy").eval()
    with torch.no_grad():
        for e in moe.transformer[0].mlp.experts[1:]:
            for p in e.parameters():
                p.add_(0.05)  # phá tính giống nhau của expert
        l_d, _, _ = dense(ids)
        l_m, _, _ = moe(ids)
    assert not torch.equal(l_d, l_m), "test rỗng: expert khác nhau mà logits vẫn không đổi"


def test_moe_dense_mode_tinh_du_moi_expert(tiny_cfg, tiny_moe_cfg, ids):
    from src.model.config import ModelConfig

    dense_mode = ModelConfig(**{**tiny_moe_cfg.to_dict(), "moe_mode": "dense"})
    torch.manual_seed(1337)
    dense = CausalLM(tiny_cfg).eval()
    moe = CausalLM.from_dense_checkpoint(dense, dense_mode, "dense_copy").eval()
    with torch.no_grad():
        _, _, m = moe(ids)
    # dense dispatch: mọi expert đều được tính -> load đều 1/4
    assert all(abs(v - 0.25) < 1e-6 for v in m["expert_load"]), m["expert_load"]


def test_break_router_symmetry_lam_chuyen_expert(tiny_cfg, tiny_moe_cfg, ids):
    """Sau dense_copy phải phá được đối xứng, nếu không expert 2,3 chết vĩnh viễn."""
    torch.manual_seed(1337)
    dense = CausalLM(tiny_cfg).eval()
    moe = CausalLM.from_dense_checkpoint(dense, tiny_moe_cfg, "dense_copy").eval()
    with torch.no_grad():
        _, _, m0 = moe(ids)
    n = break_router_symmetry(moe, seed=1337)
    with torch.no_grad():
        _, _, m1 = moe(ids)
    print(f"\ntrước phá đối xứng: {m0['expert_load']}")
    print(f"sau  phá đối xứng: {[round(v,3) for v in m1['expert_load']]} (đã đổi {n} layer)")
    assert n == tiny_moe_cfg.n_layer
    assert m1["expert_load"] != m0["expert_load"], "nhiễu router không làm đổi định tuyến"
    assert m1["expert_load"][3] > 0 or m1["expert_load"][2] > 0, "expert 2/3 vẫn chết"

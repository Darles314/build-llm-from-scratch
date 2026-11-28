"""Test CPU cho lượng hóa (bảng 5) — INT8 dynamic/static + FP8 E4M3, module tự viết."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn

from src.eval.ppl import ppl_lm
from src.eval.quant import (HAS_FP8_DTYPE, QuantLinear, calibrate, quant_report,
                            quant_weight_fp8, quant_weight_int8, quantize_model,
                            weight_bytes_by_kind)
from src.model.config import ModelConfig
from src.model.transformer import CausalLM

CFG = ModelConfig(vocab_size=256, n_layer=2, n_head=4, n_kv_head=2, d_model=64,
                  ffn_hidden=128, block_size=64, dtype="float32")
CFG_MOE = ModelConfig(**{**CFG.to_dict(), "use_moe": True, "n_expert": 4,
                         "moe_expert_hidden": 128, "moe_top_k": 2})


class ToyStream:
    def __init__(self, vocab, block, micro_batch, seed=1337):
        self.vocab, self.block, self.micro_batch, self.seed = vocab, block, micro_batch, seed

    def eval_batch(self, i):
        g = torch.Generator().manual_seed(self.seed + i)
        ids = torch.randint(0, self.vocab, (self.micro_batch, self.block + 1),
                            generator=g, dtype=torch.long)
        return ids[:, :-1], ids[:, 1:]


@pytest.fixture()
def model():
    torch.manual_seed(1337)
    return CausalLM(CFG).half().eval()          # baseline fp16 đúng như bảng 5 yêu cầu


@pytest.fixture()
def toy():
    return ToyStream(CFG.vocab_size, 64, 2)


# ----------------------------------------------------------------- lượng hóa weight
def test_int8_roundtrip_sat_nho():
    torch.manual_seed(0)
    w = torch.randn(64, 32)
    q, s = quant_weight_int8(w)
    assert q.dtype == torch.int8 and s.shape == (64, 1)
    err = (q.float() * s - w).norm() / w.norm()
    assert err < 0.02, f"sai số INT8 per-channel = {err:.4f} (kỳ vọng <2%)"
    assert q.abs().max() <= 127


@pytest.mark.skipif(not HAS_FP8_DTYPE, reason="build torch không có float8_e4m3fn")
def test_fp8_e4m3_roundtrip_sat_lon_hon_int8():
    torch.manual_seed(0)
    w = torch.randn(64, 32)
    q, s = quant_weight_fp8(w)
    assert q.dtype == torch.float8_e4m3fn
    err = (q.float() * s - w).norm() / w.norm()
    assert err < 0.08, f"E4M3 sai số {err:.4f} — phải nhỏ hơn vài %"


# ----------------------------------------------------------------- từng chế độ
@pytest.mark.parametrize("mode", ["int8_dynamic", "int8_static", "fp8_static"])
def test_ppl_it_bi_doi_va_byte_giam_half(model, toy, mode):
    scales = None
    if mode == "int8_static":
        scales = calibrate(model, toy, n_batches=4, mode=mode)
        assert scales and all(v > 0 for v in scales.values())
    q = quantize_model(model, mode, scales).eval()
    x, _ = toy.eval_batch(0)
    logits, _aux, _m = q(x)
    assert logits.shape == (x.shape[0], x.shape[1], CFG.vocab_size)

    p0, p1 = ppl_lm(model, toy, 4)["ppl"], ppl_lm(q, toy, 4)["ppl"]
    drift = abs(p1 / p0 - 1.0)
    assert drift < 0.10, f"{mode}: PPL đổi {drift*100:.1f}% — lượng hóa sai rồi"

    b0 = sum(weight_bytes_by_kind(model).values())
    b1 = sum(weight_bytes_by_kind(q).values())
    kinds = weight_bytes_by_kind(q)
    # So trên ĐÚNG phần trọng số bị lượng hóa (embedding không lượng hóa nên không tính),
    # nếu không thì tỉ lệ bị pha loãng bởi embedding và test sẽ thành vô nghĩa.
    base_lin = sum(m.weight.numel() * m.weight.element_size()
                   for _, m in model.named_modules()
                   if isinstance(m, nn.Linear) and "router" not in _)
    q_lin = sum(mod.weight_nbytes() for mod in q.modules() if isinstance(mod, QuantLinear))
    if mode.startswith("int8"):
        assert q_lin < base_lin * 0.55, f"INT8 phải gần giảm 2x: {base_lin:,} -> {q_lin:,}"
        assert b1 < b0, "tổng byte model phải giảm"
        assert any("int8" in k for k in kinds), f"không thấy trọng số int8 trong {kinds}"
    else:
        assert any("float8" in k for k in kinds), f"không thấy trọng số float8 trong {kinds}"


def test_int8_static_thieu_scale_phai_loi(model):
    with pytest.raises(ValueError, match="act_scale"):
        quantize_model(model, "int8_static", None)


def test_mode_none_gan_giong_nguyen_model(model, toy):
    q = quantize_model(model, "none").eval()
    assert ppl_lm(q, toy, 2)["ppl"] == pytest.approx(ppl_lm(model, toy, 2)["ppl"], rel=1e-6)


def test_router_moe_khong_bi_luong_hoa():
    torch.manual_seed(1337)
    m = CausalLM(CFG_MOE).half().eval()
    q = quantize_model(m, "int8_dynamic")
    routers = [mod for _, mod in q.named_modules() if "router" in _ and isinstance(mod, nn.Linear)]
    assert routers, "model MoE phải còn router"
    assert all(not isinstance(r, QuantLinear) for r in routers), "router bị lượng hóa là sai thiết kế"
    n_q = sum(1 for mod in q.modules() if isinstance(mod, QuantLinear))
    assert n_q > 0


def test_moe_luong_hoa_van_chay_duoc_va_co_metrics():
    torch.manual_seed(1337)
    m = CausalLM(CFG_MOE).half().eval()
    q = quantize_model(m, "fp8_static" if HAS_FP8_DTYPE else "int8_dynamic").eval()
    x = ToyStream(CFG_MOE.vocab_size, 32, 1).eval_batch(0)[0]
    logits, aux, metrics = q(x)
    assert logits.shape == (1, 32, CFG_MOE.vocab_size)
    assert torch.isfinite(logits).all() and torch.isfinite(aux)
    assert "router_entropy" in metrics


def test_quant_report_co_dung_khoa(model):
    q = quantize_model(model, "int8_dynamic")
    rep = quant_report(model, q, "int8_dynamic")
    for k in ("mode", "weights_mb", "baseline_weights_mb", "delta_vram_mb",
              "n_quant_linear", "note"):
        assert k in rep
    assert rep["delta_vram_mb"] < 0
    assert "fake-quant" in rep["note"]

"""Lượng hóa cho bảng 5 — KE_HOACH §4: fp16 / INT8-dynamic / INT8-static / FP8-static (E4M3).

Mọi lớp lượng hóa đều là `torch.nn.Module` **tự viết** (AGENTS §Ràng buộc cứng.1). Đường tính
toán là **fake-quant**: làm tròn về lưới int8/fp8 rồi giải lượng hóa và GEMM bằng dtype gốc.

Vì sao fake-quant và nói rõ ở đâu:
  * Số ΔPPL/ΔVRAM là THẬT (đúng sai số làm tròn của INT8/FP8, đúng số byte trọng số).
  * Số Δtokens/s của bản fake-quant KHÔNG phản ánh kernel INT8/FP8 thật (kernel `torch._int_mm`/
    `torch._scaled_mm` trên sm_120 không phải lúc nào cũng có). `HAS_SCALED_MM` / `HAS_INT_MM`
    được in ra để báo cáo ghi đúng vào Limitations.
  * Router MoE và embedding KHÔNG lượng hóa (router 1 chiều rất nhạy, embedding đã tied head).
"""

from __future__ import annotations

import copy
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

MODES = ("none", "int8_dynamic", "int8_static", "fp8_static")
SKIP_DEFAULT = ("router",)          # không lượng hóa router của MoE
INT8_MAX = 127.0
FP8_MAX = 448.0                     # max của E4M3

HAS_FP8_DTYPE = hasattr(torch, "float8_e4m3fn")
HAS_INT_MM = hasattr(torch, "_int_mm")
HAS_SCALED_MM = hasattr(torch, "_scaled_mm")


# --------------------------------------------------------------------- helper
def _absmax(x: torch.Tensor) -> torch.Tensor:
    return x.abs().amax().clamp_min(1e-8)


def quant_weight_int8(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Làm tròn trọng số theo từng hàng (per-output-channel), đối xứng: w ≈ q * scale."""
    scale = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / INT8_MAX
    q = torch.round(w / scale).clamp_(-128, 127).to(torch.int8)
    return q, scale


def quant_weight_fp8(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """E4M3: scale theo tensor để không tràn quá 448, rồi cast thật sang dtype fp8."""
    if not HAS_FP8_DTYPE:
        raise RuntimeError("build torch này không có torch.float8_e4m3fn")
    scale = (w.abs().amax() / FP8_MAX).clamp_min(1e-8)
    q = (w / scale).to(torch.float8_e4m3fn)
    return q, scale


class QuantLinear(nn.Module):
    """Thay thế một `nn.Linear`. `mode` quyết định cách làm tròn weight + activation.

    * int8_dynamic: weight int8 per-channel (cố định), activation int8 per-tensor tính theo
      absmax CỦA TỪNG BATCH (đúng nghĩa "dynamic").
    * int8_static : như trên nhưng activation dùng scale ĐÃ HIỆU CHUẨN (`act_scale`).
    * fp8_static  : weight + activation về E4M3, scale weight cố định, scale activation theo batch.
    """

    def __init__(self, base: nn.Linear, mode: str, act_scale: float | None = None) -> None:
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"mode={mode} (phải là {MODES})")
        self.mode = mode
        self.in_features, self.out_features = base.in_features, base.out_features
        self.register_buffer("bias", base.bias.detach().clone() if base.bias is not None
                             else torch.zeros(0))
        if mode in ("int8_dynamic", "int8_static"):
            q, scale = quant_weight_int8(base.weight.detach())
            self.register_buffer("weight_q", q)
            self.register_buffer("weight_scale", scale.to(torch.float32))
        elif mode == "fp8_static":
            q, scale = quant_weight_fp8(base.weight.detach())
            self.register_buffer("weight_q", q)
            self.register_buffer("weight_scale", scale.to(torch.float32))
        else:                                   # mode == "none" -> bản fp16 làm chuẩn
            self.register_buffer("weight_q", base.weight.detach().clone())
            self.register_buffer("weight_scale", torch.ones(1))
        if mode == "int8_static" and act_scale is None:
            raise ValueError("int8_static cần act_scale từ `calibrate`")
        self.register_buffer("act_scale",
                             torch.tensor([float(act_scale)]) if act_scale else torch.zeros(1))
        self._last_act_scale: float | None = None

    # ------------------------------------------------------------------ forward
    def _dequant_weight(self, dtype: torch.dtype) -> torch.Tensor:
        if self.mode in ("int8_dynamic", "int8_static"):
            return self.weight_q.to(dtype) * self.weight_scale.to(dtype)
        if self.mode == "fp8_static":
            return self.weight_q.to(torch.float32).to(dtype) * self.weight_scale.to(dtype)
        return self.weight_q.to(dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        w = self._dequant_weight(dtype)
        if self.mode == "int8_dynamic":
            s = _absmax(x) / INT8_MAX
            self._last_act_scale = float(s.detach())
            x = torch.round(x / s).clamp_(-128, 127).to(dtype) * s.to(dtype)
        elif self.mode == "int8_static":
            s = self.act_scale.to(dtype).clamp_min(1e-8)
            x = torch.round(x / s).clamp_(-128, 127).to(dtype) * s.to(dtype)
        elif self.mode == "fp8_static":
            if HAS_FP8_DTYPE:
                s = (_absmax(x) / FP8_MAX).to(torch.float32)
                self._last_act_scale = float(s.detach())
                x = ((x / s) .to(torch.float8_e4m3fn).to(torch.float32) * s).to(dtype)
        bias = self.bias.to(dtype) if self.bias.numel() else None
        return F.linear(x, w, bias)

    # ------------------------------------------------------------------- thông tin
    def weight_nbytes(self) -> int:
        return int(self.weight_q.numel() * self.weight_q.element_size())


# ----------------------------------------------------------------- gắn vào model
def _linears(model: nn.Module, skip: tuple[str, ...]):
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and not any(s in name for s in skip):
            parent = model.get_submodule(name.rsplit(".", 1)[0] if "." in name else "")
            yield name, parent, name.rsplit(".", 1)[-1], mod


def quantize_model(model: nn.Module, mode: str, act_scales: dict[str, float] | None = None,
                   skip: tuple[str, ...] = SKIP_DEFAULT) -> nn.Module:
    """Bản sao của model với mọi `nn.Linear` (trừ router) đã thay bằng `QuantLinear`."""
    if mode not in MODES:
        raise ValueError(f"mode={mode} (phải là {MODES})")
    m = copy.deepcopy(model)
    n = 0
    for name, parent, attr, mod in list(_linears(m, skip)):
        m_ = QuantLinear(mod, mode, (act_scales or {}).get(name))
        setattr(parent, attr, m_)
        n += 1
    if n == 0:
        raise RuntimeError("không thay được Linear nào — tên mô-đun không như mong đợi?")
    return m


@torch.no_grad()
def calibrate(model: nn.Module, stream, n_batches: int = 16, device=None,
              mode: str = "int8_static") -> dict[str, float]:
    """Chạy model trên dữ liệu hiệu chuẩn, ghi absmax đầu vào của từng Linear -> scale tĩnh.

    Gọi TRƯỚC `quantize_model` (đọc trên model gốc, key là tên module để tra lại sau lượng hóa).
    """
    model.eval()
    dev = device if device is not None else next(model.parameters()).device
    scales: dict[str, float] = {}

    def make_hook(name: str):
        # chữ ký forward_hook là hook(module, input, output)
        def h(_mod, inputs, _out):
            scales[name] = max(scales.get(name, 0.0), _absmax(inputs[0]).item())
        return h

    hs = [mod.register_forward_hook(make_hook(name)) for name, _, _, mod in
          _linears(model, SKIP_DEFAULT)]
    for i in range(n_batches):
        x, _ = stream.eval_batch(i)
        model(x.to(dev))
    for h in hs:
        h.remove()
    out = {k: v / (INT8_MAX if mode.startswith("int8") else FP8_MAX) for k, v in scales.items()}
    if not out:
        raise RuntimeError("calibrate không ghi được scale nào")
    return out


# ------------------------------------------------------------------- báo cáo
def weight_bytes_by_kind(model: nn.Module) -> dict[str, int]:
    """Phân loại byte trọng số theo dtype thật đang mang (fp16/int8/fp8) — cột ΔVRAM bảng 5."""
    tot: dict[str, int] = {}
    for t in list(model.parameters()) + list(model.buffers()):
        tot[str(t.dtype)] = tot.get(str(t.dtype), 0) + t.numel() * t.element_size()
    return tot


def quant_report(base: nn.Module, quant: nn.Module, mode: str) -> dict:
    b0, b1 = weight_bytes_by_kind(base), weight_bytes_by_kind(quant)
    mib = lambda d: sum(d.values()) / 2**20
    return {
        "mode": mode,
        "weights_mb": mib(b1),
        "baseline_weights_mb": mib(b0),
        "delta_vram_mb": mib(b1) - mib(b0),
        "n_quant_linear": sum(1 for mod in quant.modules() if isinstance(mod, QuantLinear)),
        "int_mm_available": HAS_INT_MM,
        "scaled_mm_available": HAS_SCALED_MM,
        "fp8_dtype_available": HAS_FP8_DTYPE,
        "note": "fake-quant: ΔPPL/ΔVRAM thật, Δtokens/s KHÔNG phải kernel INT8/FP8 thật",
    }


@torch.no_grad()
def prefill_throughput(model: nn.Module, batch: int = 1, block: int = 512, warmup: int = 2,
                       repeat: int = 5) -> float:
    """tokens/s của một lần forward full-block — dùng cho cột Δtokens/s ở bảng 5."""
    from src.eval.common import time_call

    dev = next(model.parameters()).device
    g = torch.Generator(device=dev).manual_seed(1337)   # generator phải cùng device với ids
    ids = torch.randint(0, model.cfg.vocab_size, (batch, block), generator=g,
                        dtype=torch.long, device=dev)
    t, _, _ = time_call(lambda: model(ids), dev, warmup, repeat)
    return batch * block / t

"""Hạ tầng chung cho job 6 (bảng 1/2/4/5/6) — KE_HOACH §4.

Ba thứ bắt buộc theo AGENTS §Quy trình.3 đều nằm ở đây để không chỗ nào quên:
  * `time_call`  -> **median-of-5, warmup-2**, có `torch.cuda.synchronize()` ở cả hai đầu.
  * `PeakVRAM`   -> VRAM lấy từ `torch.cuda.max_memory_allocated` (reset trước khi đo).
  * `load_model` -> dựng `CausalLM` từ `extra.model_config` trong checkpoint (không suy đoán).
"""

from __future__ import annotations

import statistics
import time
from pathlib import Path

import torch

from src.model.config import ModelConfig
from src.model.transformer import CausalLM

# ----------------------------------------------------------------- nạp model
def load_model(ckpt: str | Path, device: str | torch.device = "cpu",
               dtype: torch.dtype | None = None, strict: bool = True,
               patch: dict | None = None) -> tuple[CausalLM, ModelConfig, dict]:
    """(model eval-mode, ModelConfig, payload-checkpoint).

    Checkpoint luôn lưu master weight fp32; `dtype` (vd `torch.float16`) là chỗ duy nhất
    hạ precision xuống — job 6 đo ở fp16 để các hàng fp16/INT8/FP8 ở bảng 5 so được với nhau.

    `patch` là thông số `model:` ghi đè LÚC EVAL (không sửa checkpoint). Dùng cho baseline
    "512 + linear interpolation, KHÔNG fine-tune" ở bảng 4: patch={"rope_scaling":"linear",
    "rope_factor":4.0,"block_size":2048}. RoPE không có weight nên cùng trọng số vẫn chạy được.
    """
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg_dict = payload.get("extra", {}).get("model_config")
    if cfg_dict is None:
        raise KeyError(f"{ckpt}: checkpoint thiếu `extra.model_config` — không dựng lại được model")
    merged = dict(cfg_dict)
    merged.update(patch or {})
    cfg = ModelConfig.from_dict(merged)
    if patch:
        print(f"[load_model] patch config lúc eval: {patch} -> block={cfg.block_size} "
              f"rope={cfg.rope_scaling} x{cfg.rope_factor}", flush=True)
    model = CausalLM(cfg)
    model.load_state_dict(payload["model"], strict=strict)
    model.eval()
    if dtype is not None:
        model = model.to(dtype)
    return model.to(device), cfg, payload


def n_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def weight_bytes(model: torch.nn.Module) -> int:
    """Tổng số byte thật của trọng số + buffer (dùng cho cột ΔVRAM của bảng 5)."""
    tot = 0
    for t in list(model.parameters()) + list(model.buffers()):
        tot += t.numel() * t.element_size()
    return tot


# ------------------------------------------------------------------- bấm giờ
def sync(device: torch.device | str) -> None:
    if (torch.device(device) if isinstance(device, str) else device).type == "cuda":
        torch.cuda.synchronize()


def time_call(fn, device, warmup: int = 2, repeat: int = 5
              ) -> tuple[float, list[float], float]:
    """(median giây, danh sách mọi lần, giây trung bình) — median-of-5 warmup-2."""
    if repeat < 1 or warmup < 0:
        raise ValueError(f"warmup>=0, repeat>=1 (nhận {warmup}/{repeat})")
    dev = torch.device(device) if isinstance(device, str) else device
    for _ in range(warmup):
        fn()
        sync(dev)
    ts: list[float] = []
    for _ in range(repeat):
        sync(dev)
        t0 = time.perf_counter()
        fn()
        sync(dev)
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts), ts, sum(ts) / len(ts)


def time_steps(fn, device, warmup: int = 2, repeat: int = 5) -> tuple[float, list[float]]:
    """Đo MỖI bước trong một lần gọi `fn(n_steps)` (fn phải trả về list giây từng bước).

    Dùng cho TPOT: ta cần phân bố thời gian từng token decode, không phải thời gian cả chuỗi.
    """
    dev = torch.device(device) if isinstance(device, str) else device
    for _ in range(warmup):
        fn(4)
        sync(dev)
    alls: list[float] = []
    for _ in range(repeat):
        sync(dev)
        alls.extend(fn(16))
        sync(dev)
    if not alls:
        raise RuntimeError("time_steps: fn không trả về bước nào")
    return statistics.median(alls), alls


# ---------------------------------------------------------------------- VRAM
class PeakVRAM:
    """Bọc quanh một đoạn code để lấy `max_memory_allocated` (MiB) của đoạn đó.

    Trên CPU trả về 0.0 — bảng 2/5 chỉ có cột VRAM khi chạy GPU (test CPU vẫn chạy được).
    """

    def __init__(self, device) -> None:
        self.device = torch.device(device) if isinstance(device, str) else device
        self.enabled = self.device.type == "cuda" and torch.cuda.is_available()
        self.mib = 0.0

    def __enter__(self) -> "PeakVRAM":
        if self.enabled:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        return self

    def __exit__(self, *exc) -> bool:
        if self.enabled:
            torch.cuda.synchronize()
            self.mib = torch.cuda.max_memory_allocated() / 2**20
        return False

    def __repr__(self) -> str:  # pragma: no cover
        return f"PeakVRAM({self.mib:.1f} MiB)"


# ----------------------------------------------------------------- in bảng
def to_markdown(rows: list[dict], cols: list[str] | None = None) -> str:
    """In list[dict] thành bảng Markdown để dán thẳng vào báo cáo."""
    if not rows:
        return "(bảng trống)"
    cols = cols or list(rows[0].keys())
    def fmt(v):
        if isinstance(v, float):
            return f"{v:.4f}" if abs(v) < 1 else f"{v:,.2f}"
        return f"{v:,}" if isinstance(v, int) else str(v)
    head = "| " + " | ".join(cols) + " |"
    sep = "|" + "|".join("---" for _ in cols) + "|"
    body = ["| " + " | ".join(fmt(r.get(c, "")) for c in cols) + " |" for r in rows]
    return "\n".join([head, sep, *body])


def save_table(rows: list[dict], path: str | Path, cols: list[str] | None = None) -> Path:
    """Lưu bảng thành .md (để dán vào báo cáo) + .jsonl (để tái dựng)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(to_markdown(rows, cols) + "\n", encoding="utf-8")
    import json
    with p.with_suffix(".jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return p

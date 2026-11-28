"""Cấu hình `train:` trong YAML + `--override key=value` (KE_HOACH §3)."""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import yaml


@dataclass
class TrainConfig:
    lr: float = 3.0e-4
    lr_min: float = 3.0e-5
    warmup_steps: int = 2000
    max_steps: int = 18750
    micro_batch: int = 4
    grad_accum: int = 8
    beta1: float = 0.9
    beta2: float = 0.95
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    log_interval: int = 50
    save_interval: int = 2000
    eval_interval: int = 1000
    eval_batches: int = 20
    seed: int = 1337
    # --- tùy chọn thêm (mặc định = hành vi cũ của kế hoạch, không đổi hyper-param gốc)
    block_size: int | None = None      # None -> dùng block_size của model
    use_bf16: bool = True              # autocast bf16, master weight vẫn fp32 (xem ghi chú §10)
    compile: bool = False
    out_dir: str = "out/base512"
    job: str = "base512"

    @property
    def tokens_per_step(self) -> int:
        block = self.block_size or 0
        return self.micro_batch * self.grad_accum * block


_FLOATS = {"lr", "lr_min", "beta1", "beta2", "weight_decay", "grad_clip"}
_INTS = {"warmup_steps", "max_steps", "micro_batch", "grad_accum", "log_interval",
         "save_interval", "eval_interval", "eval_batches", "seed", "block_size"}
_BOOLS = {"use_bf16", "compile"}


def _cast(field_name: str, value: str) -> Any:
    if field_name in _FLOATS:
        return float(value)
    if field_name in _INTS:
        return int(value) if value.strip() not in ("", "none", "None") else None
    if field_name in _BOOLS:
        return value.lower() in ("1", "true", "yes", "on")
    return value


def load_train_config(path: str | Path, overrides: list[str] | None = None) -> TrainConfig:
    """Đọc YAML (`train:`) rồi áp `--override key=value` (in ra log để đối soát)."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    train = raw.get("train", {})
    known = {f.name for f in fields(TrainConfig)}
    cfg = TrainConfig(**{k: v for k, v in train.items() if k in known})
    for kv in overrides or []:
        if "=" not in kv:
            raise ValueError(f"--override phải là key=value, nhận {kv!r}")
        k, v = kv.split("=", 1)
        if k not in known:
            raise ValueError(f"--override key lạ {k!r} (hợp lệ: {sorted(known)})")
        setattr(cfg, k, _cast(k, v))
        print(f"[override] train.{k} = {getattr(cfg, k)}", flush=True)
    return cfg


def load_yaml_top(path: str | Path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}

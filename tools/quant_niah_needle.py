#!/usr/bin/env python
"""Bảng 5 — "độ giữ NIAH sau lượng hóa", đo trên MODEL NEEDLE (mới là model có NIAH > 0%).

Chạy được trên CPU (không cần dành GPU): 4 chế độ × 15 probe @2048.

    ./.venv/bin/python tools/quant_niah_needle.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from src.cli import _load_eval_model
from src.eval.niah import niah_eval, sentence_pool
from src.eval.quant import quantize_model
from src.tokenizer.bpe import BPE

CKPT = "out/needle/latest.pt"
DATA = "out/data/base512"

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model, cfg, _ = _load_eval_model(CKPT, dev, "fp16" if dev.type == "cuda" else "fp32", None)
bpe = BPE.load(Path(DATA) / "bpe.json")
pool = sentence_pool(bpe, DATA, n_tokens=200_000, verbose=False)
kw = dict(lengths=(cfg.block_size,), depths=(0.5,), n_per_cell=5, verbose=False)

print(f"=== NIAH sau lượng hóa trên {CKPT} (device={dev}) ===", flush=True)
rows_out = []
for mode in ("none", "int8_dynamic", "int8_static", "fp8_static"):
    mm = model if mode == "none" else quantize_model(model, mode).to(dev).eval()
    rows = niah_eval(mm, bpe, pool, device=dev, **kw)
    c = sum(int(r["correct"]) for r in rows)
    rows_out.append({"mode": mode, "niah_correct": c, "niah_total": len(rows)})
    print(f"  {mode:14s} NIAH@{cfg.block_size} = {c}/{len(rows)}", flush=True)
    if mode != "none":
        del mm
        if dev.type == "cuda":
            torch.cuda.empty_cache()
print(rows_out)

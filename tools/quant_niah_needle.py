#!/usr/bin/env python
"""Bảng 5 — "độ giữ NIAH sau lượng hóa", đo trên MODEL NEEDLE (mới là model có NIAH > 0%).

Chạy được trên CPU (không cần dành GPU): 4 chế độ × 15 probe @2048.

    ./.venv/bin/python tools/quant_niah_needle.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json

import torch

from src.cli import _load_eval_model
from src.eval.niah import niah_eval, sentence_pool
from src.eval.quant import calibrate, quantize_model
from src.tokenizer.bpe import BPE

CKPT = "out/needle/latest.pt"
DATA = "out/data/base512"

want = sys.argv[1] if len(sys.argv) > 1 else "cpu"   # GPU thường đang bận -> mặc định CPU
dev = torch.device(want if want == "cpu" or torch.cuda.is_available() else "cpu")
model, cfg, _ = _load_eval_model(CKPT, dev, "float16" if dev.type == "cuda" else "float32", None)
bpe = BPE.load(Path(DATA) / "bpe.json")
pool = sentence_pool(bpe, DATA, n_tokens=200_000, verbose=False)
kw = dict(lengths=(cfg.block_size,), depths=(0.5,), n_per_cell=5, verbose=False)

print(f"=== NIAH sau lượng hóa trên {CKPT} (device={dev}) ===", flush=True)

# int8_static cần activation scale từ calibrate — làm đúng như cmd_eval
from src.data.streams import MemmapStream

stream = MemmapStream(DATA, cfg.block_size, 1, 1337, "cpu", "valid")
scales = calibrate(model, stream, n_batches=8, device=dev)
print("  đã hiệu chuẩn act_scale cho int8_static", flush=True)
rows_out = []
for mode in ("none", "int8_dynamic", "int8_static", "fp8_static"):
    mm = model if mode == "none" else quantize_model(model, mode, scales).to(dev).eval()
    rows = niah_eval(mm, bpe, pool, device=dev, **kw)
    c = sum(int(r["correct"]) for r in rows)
    rows_out.append({"mode": mode, "niah_correct": c, "niah_total": len(rows)})
    print(f"  {mode:14s} NIAH@{cfg.block_size} = {c}/{len(rows)}", flush=True)
    if mode != "none":
        del mm
        if dev.type == "cuda":
            torch.cuda.empty_cache()
out = Path("out/quant_niah_needle.json")
out.write_text(json.dumps(rows_out, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"-> {out}")
print(rows_out)

#!/usr/bin/env bash
# Xem tiến độ nhanh: ./scripts/status.sh [job]   (mặc định base512)
set -uo pipefail
cd "$(dirname "$0")/.."
PY=./.venv/bin/python
JOB=${1:-base512}
CKPT="out/$JOB/latest.pt"

echo "=== GPU ==="
nvidia-smi --query-gpu=name,memory.used,memory.free,utilization.gpu,temperature.gpu,power.draw --format=csv
echo
echo "=== checkpoint $CKPT ==="
if [ -f "$CKPT" ]; then
  "$PY" - "$CKPT" <<'PY'
import sys, torch
p = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
x = p.get("extra", {})
print(f"step = {p['step']}  job = {x.get('job')}  finished = {x.get('finished')}")
cfg = x.get("model_config", {})
if cfg:
    print(f"model: {cfg.get('n_layer')} lớp d={cfg.get('d_model')} block={cfg.get('block_size')} "
          f"use_moe={cfg.get('use_moe')}")
PY
else
  echo "(chưa có checkpoint — job chưa chạy hoặc đã chạy quá lâu chưa tới save_interval)"
fi
echo
echo "=== 8 dòng log mới nhất ==="
tail -8 "out/$JOB/train_log.jsonl" 2>/dev/null || echo "(chưa có train_log.jsonl)"
echo
echo "=== 12 dòng run.log cuối ==="
tail -12 "out/$JOB/run.log" 2>/dev/null || echo "(chưa có run.log)"
echo
echo "=== tiến trình đang chạy ==="
pgrep -af "src.cli train" || echo "(không có job nào đang chạy)"
echo
echo "=== đĩa ==="
du -sh out/* 2>/dev/null | tail -8

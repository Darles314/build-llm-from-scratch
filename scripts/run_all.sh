#!/usr/bin/env bash
# Chạy TUẦN TỰ job 1 -> 2 -> 3 (đúng thứ tự phụ thuộc ở KE_HOACH §2), mỗi job tự resume +
# tự khởi động lại. Lệnh này dùng khi bạn muốn "một phát rồi đi làm việc khác".
#
#   nvidia-smi --query-gpu=memory.free --format=csv      # phải ≥ 12000 MiB (tắt strata trước)
#   nohup ./scripts/run_all.sh > out/run_all.log 2>&1 &
#   tail -f out/base512/run.log        # xem job nào đang chạy
#   ./scripts/status.sh base512
#
# Dừng an toàn: pkill -f run_all.sh ; pkill -f "src.cli train"   (checkpoint vẫn còn, chạy lại là tiếp)
set -uo pipefail
cd "$(dirname "$0")/.."

export EXTRA_ARGS=${EXTRA_ARGS:---train-override save_interval=500}
echo "[run_all] bắt đầu $(date '+%F %T')  EXTRA_ARGS=$EXTRA_ARGS"

free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
if [ "${free:-0}" -lt 12000 ]; then
  echo "[run_all] DỪNG: VRAM trống chỉ ${free} MiB (< 12000). Tắt tiến trình đang chiếm card (strata) rồi chạy lại."
  exit 1
fi

step_of() {  # in step gần nhất của job
  ./.venv/bin/python -c "import torch,sys;print(torch.load(sys.argv[1],map_location='cpu',weights_only=False)['step'])" \
    "out/$1/latest.pt" 2>/dev/null || echo "?"
}

echo "[run_all] JOB 1 — pretrain dense 512 (300M token, ~1.5h đo thật)"
./scripts/run_job.sh base512 configs/base512.yaml 50 || { echo "[run_all] job 1 lỗi — dừng"; exit 1; }
[ -f out/base512/best.pt ] || { echo "[run_all] job 1 xong nhưng thiếu out/base512/best.pt — dừng để soi log"; exit 1; }

echo "[run_all] JOB 2 — MoE4 dense-init (job 1 đã xong: step $(step_of base512))"
./scripts/run_job.sh moe4 configs/moe4.yaml 50 || { echo "[run_all] job 2 lỗi — dừng"; exit 1; }

echo "[run_all] JOB 3 — continue-train 512 -> 2048 (linear interpolation)"
./scripts/run_job.sh longctx-linear configs/longctx2048.yaml 50 || { echo "[run_all] job 3 lỗi — dừng"; exit 1; }

echo
echo "[run_all] ===== XONG JOB 1/2/3  $(date '+%F %T') ====="
for j in base512 moe4 longctx-linear; do
  echo "--- $j: step=$(step_of $j)"
  grep -o '"step":[0-9]*,"t":[0-9.]*,"ce":[0-9.]*' "out/$j/train_log.jsonl" 2>/dev/null | tail -1
  grep 'EVAL' "out/$j/run.log" 2>/dev/null | tail -2
done
echo
echo "Việc TIẾP THEO KHÔNG phải của bạn: job 5 (needle) và job 6 (eval/profiling/quant/NIAH)"
echo "cần DeepSeek Harness viết code trước (src/cli.py needle|eval|demo hiện đang trả về 'chưa triển khai')."

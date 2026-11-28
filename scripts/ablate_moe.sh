#!/usr/bin/env bash
# Bảng 3 (KE_HOACH §4): 3 biến thể MoE4 còn thiếu. Chạy NỐI TIẾP, mỗi cái ~1.6 h GPU
# (job 2 chính đã đo 1.58 h / 9,400 step). Hàng "dense @9,400 step" KHÔNG cần chạy —
# đọc từ đường cong EVAL của job 1: `grep 'EVAL step 9000' out/base512/run.log`.
#
#   nohup ./scripts/ablate_moe.sh > out/ablate_moe.log 2>&1 &
#   tail -f out/ablate_moe.log
#
# Chạy lại được từng phần: mỗi biến thể tự resume từ out/<job>/latest.pt.
# Muốn ước lượng trước thời gian: thêm VARIANT_ARGS="--train-override max_steps=500" (chỉ để
# so sánh tương đối, không dùng cho bảng cuối).
set -uo pipefail
cd "$(dirname "$0")/.."

free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
if [ "${free:-0}" -lt 12000 ]; then
  echo "[ablate] DỪNG: VRAM trống chỉ ${free} MiB (<12000). Tắt tiến trình chiếm card rồi chạy lại."
  exit 1
fi

run() {  # run <job> <mô tả> [EXTRA_ARGS...]
  local job=$1 desc=$2; shift 2
  echo; echo "##### $(date '+%F %T')  $job — $desc"
  EXTRA_ARGS="$*" ./scripts/run_job.sh "$job" configs/moe4.yaml 50
}

# 1) MoE4 random-init: expert KHỞI ĐỘNG NGẪU NHIÊN, phần còn lại vẫn nạp từ dense.
#    Isolate:dense-init có thực sự giúp, hay chỉ do nhiều tham số hơn?
run moe4-rand    "moe_init=random (expert ngẫu nhiên)"        --moe-init random

# 2) MoE4 aux=0: bỏ hoàn toàn loss cân bằng tải.
#    Isolate: load balancing có ngăn sập định tuyến (router collapse) không?
run moe4-aux0    "moe_aux_alpha=0 (không load balancing)"     --override model.moe_aux_alpha=0

# 3) moe_mode=dense: giữ nguyên cấu trúc MoE + số tham số, nhưng chạy MỌI expert mỗi token.
#    Isolate: phần thắng đến từ capacity nhiều expert, hay từ việc chỉ bật 2/4 expert?
run moe4-densemode "moe_mode=dense (mọi expert, cùng tham số)" --override model.moe_mode=dense

echo
echo "[ablate] XONG 3 biến thể. Giờ đo PPL + cột params cho từng cái:"
for j in moe4 moe4-rand moe4-aux0 moe4-densemode; do
  echo "  ./.venv/bin/python -m src.cli eval --ckpt out/$j/best.pt --what ppl --ppl-lengths 512"
done
echo "Cột bắt buộc (params/active/compute-ratio/entropy) đọc từ:"
echo "  grep -E 'total=|entropy' out/moe4*/run.log ; python -c \"import json;print([l for l in open('out/moe4/train_log.jsonl')][-1])\""

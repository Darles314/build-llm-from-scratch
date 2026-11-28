#!/usr/bin/env bash
# Job 6 (KE_HOACH §2/§4): chạy ĐỦ bộ eval trên cả 3 checkpoint -> đủ số cho bảng 2/4/5/6.
# (Bảng 3 cần 3 biến thể MoE: ./scripts/ablate_moe.sh — không nằm ở đây vì mỗi cái ~1.6 h GPU.)
# Mỗi lệnh con tự ghi bảng .md + .jsonl vào out/eval/<tag>/.
#
#   nvidia-smi --query-gpu=memory.free --format=csv,noheader      # ≥ 12000 MiB
#   nohup ./scripts/eval_all.sh > out/eval_all.log 2>&1 &
#   tail -f out/eval_all.log
#
# Chạy lại được từng phần: xem lệnh in ra trong log rồi copy chạy riêng.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=./.venv/bin/python
CLI="$PY -m src.cli"
DENSE=${DENSE:-out/base512/best.pt}
MOE=${MOE:-out/moe4/best.pt}
LONG=${LONG:-out/longctx-linear/best.pt}
NEEDLE=${NEEDLE:-out/needle/latest.pt}

free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
if [ "${free:-0}" -lt 12000 ]; then
  echo "[eval_all] DỪNG: VRAM trống chỉ ${free} MiB (<12000). Tắt tiến trình chiếm card rồi chạy lại."
  exit 1
fi

run() {  # in lệnh ra log rồi chạy
  echo; echo "##### $(date '+%T')  $CLI eval $*"
  $CLI eval "$@" || echo "[eval_all] CẢNH BÁO: lệnh trên lỗi (exit=$?) — vẫn chạy tiếp phần còn lại"
}

[ -f "$DENSE" ] || { echo "thiếu $DENSE — chạy job 1 trước"; exit 1; }

echo "=== [1/8] dense 512: bảng 2 (KV profiling + GQA/MHA) + PPL + bảng 5 (quant) ==="
run --ckpt "$DENSE" --what profile ppl quant --lengths 128 512 --batches 1 8 --gqa --quant-niah-per-cell 5

if [ -f "$MOE" ]; then
  echo "=== [2/8] MoE4: bảng 2 + PPL + bảng 5 (MoE phải có đủ cột params/active/compute) ==="
  run --ckpt "$MOE" --what profile ppl quant --lengths 128 512 --batches 1 8 --quant-niah-per-cell 5
else
  echo "[eval_all] bỏ qua MoE (thiếu $MOE)"
fi

if [ -f "$LONG" ]; then
  echo "=== [3/8] longctx 2048: bảng 2 @2048 + PPL@{512,1024,2048} + quant + NIAH 300 probe ==="
  run --ckpt "$LONG" --what profile ppl quant niah --lengths 512 1024 2048 --batches 1 8 --gqa --quant-niah-per-cell 5
  if [ -f "$NEEDLE" ]; then
    echo "=== [4/8] model SAU needle-FT: NIAH (so với hàng không FT ở [3/8]) + PPL kiểm tra quên dữ liệu ==="
    run --ckpt "$LONG" --needle-ckpt "$NEEDLE" --what niah --niah-skip-base
    run --ckpt "$NEEDLE" --what ppl --ppl-lengths 512 1024 2048
  else
    echo "[eval_all] CHƯA có $NEEDLE — chạy job 5 (HUONG_DAN_CHAY §6.5) rồi chạy lại bước [4/8]"
  fi
else
  echo "[eval_all] bỏ qua longctx (thiếu $LONG)"
fi

echo "=== [5/8] baseline '512 + linear interpolation, KHÔNG fine-tune' cho bảng 4 ==="
run --ckpt "$DENSE" --what ppl niah --rope-scaling linear --rope-factor 4 \
    --ppl-lengths 512 1024 2048 --niah-lengths 512 1024 2048

PURE=${PURE:-out/needle_pure/latest.pt}
if [ -f "$PURE" ]; then
  echo "=== [6/8] ablation: needle-FT THUẦN (không trộn LM) — so PPL/NIAH với bản trộn ở [4/8] ==="
  run --ckpt "$PURE" --what ppl niah --ppl-lengths 512 1024 2048
else
  echo "[eval_all] bỏ qua ablation thuần (thiếu $PURE)"
fi

echo "=== [7/8] bảng 5 (thiếu): NIAH SAU LƯỢNG HÓA phải đo trên model needle, không phải model 0% ==="
if [ -f "$NEEDLE" ]; then
  run --ckpt "$NEEDLE" --what quant --quant-niah-per-cell 5 --quant-modes none int8_dynamic fp8_static
else
  echo "[eval_all] bỏ qua bước [7/7] (thiếu $NEEDLE)"
fi

echo "=== [8/8] bảng 6 — error analysis có nhãn nguyên nhân (out/cases.md) ==="
$CLI cases --per-source 3 || echo "[eval_all] CẢNH BÁO: bước cases lỗi (exit=$?)"

echo
echo "[eval_all] XONG. Bảng đã ghi ra trong out/eval/*/ (mỗi file .md kèm .jsonl)."
ls -1 out/eval/*/ 2>/dev/null

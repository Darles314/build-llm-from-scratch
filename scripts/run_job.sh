#!/usr/bin/env bash
# Chạy một job train với TỰ RESUME + TỰ KHỞI ĐỘNG LẠI (chống chết phiên / rớt mạng / OOM lẻ).
#
#   ./scripts/run_job.sh base512                       # job 1
#   ./scripts/run_job.sh moe4 configs/moe4.yaml        # job 2 (sau job 1)
#   nohup ./scripts/run_job.sh base512 > out/base512/nohup.out 2>&1 &   # chạy nền, sống qua đóng terminal
#
# Log: out/<job>/run.log   Checkpoint: out/<job>/latest.pt (+ best.pt)
# Dừng an toàn: kill -INT <pid> (Ctrl-C nếu chạy foreground) — checkpoint gần nhất vẫn còn.
#
# Ba thứ đã thêm để không bị "log đứng im 5 phút":
#   * CANH PHÒNG trước mỗi lần chạy: VRAM trống, RAM còn khả dụng, swap, và TIẾN TRÌNH KHÁC đang
#     chiếm card (vd strata) — in rõ tên pid + MB thay vì để python chết âm thầm.
#   * HEARTBEAT mỗi 60s in vào nohup.log: step hiện tại + RAM + GPU -> tail file nohup vẫn thấy sống.
#   * CHẨN ĐOÁN exit code: 137=OOM-killer (hết RAM), 143=SIGTERM (bị tắt/thu hồi), 1=lỗi guard/config.
set -uo pipefail
cd "$(dirname "$0")/.."

PY=./.venv/bin/python
JOB=${1:?dùng: scripts/run_job.sh <job> [config] [max_attempts]}
CONFIG=${2:-configs/base512.yaml}
MAX_ATTEMPTS=${3:-50}
EXTRA_ARGS=${EXTRA_ARGS:-}

MIN_VRAM_MIB=${MIN_VRAM_MIB:-12000}    # VRAM trống tối thiểu để dám khởi động
MIN_RAM_MIB=${MIN_RAM_MIB:-8000}       # MemAvailable tối thiểu (job 2048 cần room cho CUDA context)
MAX_SWAP_USED_PCT=${MAX_SWAP_USED_PCT:-80}
MAX_OTHER_VRAM_MIB=${MAX_OTHER_VRAM_MIB:-2000}   # tiến trình KHÁC chiếm > mức này là refuse
HEARTBEAT_SEC=${HEARTBEAT_SEC:-60}

mkdir -p "out/$JOB"
LOG="out/$JOB/run.log"

step() {  # in ra step gần nhất trong checkpoint (-1 nếu chưa có)
  "$PY" -c "import torch,sys;p=torch.load(sys.argv[1],map_location='cpu',weights_only=False);print(p['step'])" \
    "out/$JOB/latest.pt" 2>/dev/null || echo -1
}

lastline() { tail -n 1 "$LOG" 2>/dev/null | cut -c1-130; }

preflight() {
  local avail vram swap_pct other
  avail=$(awk '/MemAvailable/{printf "%d", $2/1024}' /proc/meminfo)
  vram=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1)
  swap_pct=$(free | awk '/^Swap/{if($2>0) printf "%d", $3/$2*100; else print 0}')
  other=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null \
          | awk -F', ' -v me=$$ -v lim=$MAX_OTHER_VRAM_MIB \
            '$1!=me && $2>lim {printf "%s(%d MiB) ", $1, $2}' | head -c 200)
  echo "[preflight] VRAM free=${vram:-?} MiB · MemAvailable=${avail} MiB · swap_used=${swap_pct}% $(
    [ -n "$other" ] && echo "· TIẾN TRÌNH KHÁC đang chiếm card: $other")" | tee -a "$LOG"
  if [ "${vram:-0}" -lt "$MIN_VRAM_MIB" ]; then
    echo "[preflight] DỪNG: VRAM trống ${vram:-0} < ${MIN_VRAM_MIB} MiB." | tee -a "$LOG"; return 1; fi
  if [ "$avail" -lt "$MIN_RAM_MIB" ]; then
    echo "[preflight] DỪNG: MemAvailable ${avail} MiB < ${MIN_RAM_MIB} MiB — hệ thống đang thiếu RAM," | tee -a "$LOG"
    echo "            khởi động tiếp chỉ để bị OOM-killer giết (exit 137). T bớt tiến trình ăn RAM" | tee -a "$LOG"
    echo "            (vd strata) rồi chạy lại. Muốn bỏ kiểm tra: MIN_RAM_MIB=0 ./scripts/run_job.sh ..." | tee -a "$LOG"
    return 1
  fi
  if [ "$swap_pct" -gt "$MAX_SWAP_USED_PCT" ]; then
    echo "[preflight] CẢNH BÁO: swap đã dùng ${swap_pct}% — dễ bị OOM-killer. Cân nhắc tắt bớt app nặng." | tee -a "$LOG"
  fi
  if [ -n "$other" ]; then
    echo "[preflight] DỪNG: có tiến trình khác đang giữ VRAM ($other). Trên 1 card thì PHẢI tắt nó trước" | tee -a "$LOG"
    echo "            (nó cũng ngốn hàng chục GB RAM — chính là thủ phạm exit 137 lần trước)." | tee -a "$LOG"
    echo "            Muốn vẫn chạy: MAX_OTHER_VRAM_MIB=99999 ./scripts/run_job.sh ..." | tee -a "$LOG"
    return 1
  fi
  return 0
}

diagnose() {  # in giải thích theo exit code
  case "$1" in
    0)   echo "[run_job] exit=0 → job chạy xong" ;;
    137) echo "[run_job] exit=137 → NHẬN SIGKILL: gần như chắc chắn OOM-killer (hết RAM) hoặc bị ai kill -9."
         echo "            Xem: dmesg | grep -i oom ; free -h ; ps -eo pid,rss,cmd --sort=-rss | head" ;;
    143) echo "[run_job] exit=143 → nhận SIGTERM (bị pkill/tắt máy/tắt phiên), KHÔNG phải lỗi code." ;;
    1)   echo "[run_job] exit=1 → python tự dừng (thường guard VRAM trong src/cli.py, hoặc lỗi config/dữ liệu)."
         echo "            Xem 15 dòng cuối $LOG" ;;
    *)   echo "[run_job] exit=$1 → mã lạ, soi $LOG" ;;
  esac
}

echo "===== [run_job] $JOB bắt đầu $(date '+%F %T') config=$CONFIG =====" | tee -a "$LOG"
echo "[run_job] tiến độ thật của python nằm trong $LOG — tail file đó để xem từng step." | tee -a "$LOG"
for ((i=1; i<=MAX_ATTEMPTS; i++)); do
  before=$(step)
  echo "===== [run_job] attempt $i/$MAX_ATTEMPTS từ step=$before  $(date '+%F %T') =====" | tee -a "$LOG"
  if ! preflight; then
    echo "[run_job] attempt $i không đủ điều kiện — thử lại sau 60s" | tee -a "$LOG"
    sleep 60
    continue
  fi
  # shellcheck disable=SC2086
  "$PY" -m src.cli train --config "$CONFIG" --job "$JOB" $EXTRA_ARGS >>"$LOG" 2>&1 &
  pid=$!
  # heartbeat: cứ HEARTBEAT_SEC lại in 1 dòng vào nohup.log để tail vẫn thấy sống
  while kill -0 "$pid" 2>/dev/null; do
    sleep "$HEARTBEAT_SEC"
    kill -0 "$pid" 2>/dev/null || break
    echo "[heartbeat $(date '+%T')] pid=$pid step≈$(step) | RAM_avail=$(awk '/MemAvailable/{printf "%.1f GiB", $2/1048576}' /proc/meminfo) | GPU=$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null | head -1) | $(lastline)"
  done
  wait "$pid"; code=$?
  after=$(step)
  echo "===== [run_job] attempt $i exit=$code step $before -> $after  $(date '+%F %T') =====" | tee -a "$LOG"
  diagnose "$code" | tee -a "$LOG"

  if [ "$code" -eq 0 ]; then
    echo "[run_job] $JOB HOÀN THÀNH ở step=$after" | tee -a "$LOG"
    break
  fi
  if [ "$after" -le "$before" ]; then
    echo "[run_job] $JOB KHÔNG TIẾN BỘ (exit=$code) — DỪNG để soi log, tránh lặp vô hạn:" | tee -a "$LOG"
    tail -25 "$LOG" | tee -a "$LOG"
    exit 1
  fi
  echo "[run_job] tự khởi động lại sau 20s (resume từ step=$after)" | tee -a "$LOG"
  sleep 20
done

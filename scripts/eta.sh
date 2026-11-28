#!/usr/bin/env bash
# Tính tốc độ THẬT + ETA từ train_log.jsonl của một job.
#   ./scripts/eta.sh calib              # đo tốc độ (đọc tokens/step từ configs/calib.yaml nếu có)
#   ./scripts/eta.sh base512 18750      # + ETA cho 18,750 step nữa
#   TOKENS_PER_STEP=16384 ./scripts/eta.sh calib 18750   # ép số nếu config không khớp
set -uo pipefail
cd "$(dirname "$0")/.."
JOB=${1:?dùng: scripts/eta.sh <job> [số_step_còn_lại]}
STEPS=${2:-}
./.venv/bin/python - "$JOB" "${STEPS:-}" "${TOKENS_PER_STEP:-}" <<'PY'
import json, sys, math
from pathlib import Path

job, steps, hint = sys.argv[1], sys.argv[2], sys.argv[3]
log = Path("out") / job / "train_log.jsonl"
if not log.exists():
    sys.exit(f"không tìm thấy {log}")
rows = [json.loads(x) for x in log.open() if x.strip()]
if len(rows) < 3:
    sys.exit("log quá ngắn để đo tốc độ")
KEY = "tok_per_s" if "tok_per_s" in rows[0] else "tok/s"

# --- tokens/step: ưu tiên hint, rồi suy từ configs/<job>.yaml ---------------------
T = int(hint) if hint else None
if T is None:
    cfgp = Path("configs") / f"{job}.yaml"
    if cfgp.exists():
        import yaml
        y = yaml.safe_load(cfgp.read_text(encoding="utf-8")) or {}
        tr, md = y.get("train", {}), y.get("model", {})
        blk = tr.get("block_size") or md.get("block_size")
        if blk and tr.get("micro_batch") and tr.get("grad_accum"):
            T = int(blk) * int(tr["micro_batch"]) * int(tr["grad_accum"])
            print(f"(tokens/step = {blk} × {tr['micro_batch']} × {tr['grad_accum']} "
                  f"= {T:,} lấy từ {cfgp})")
if T is None:
    # dự phòng: đọc block_size từ checkpoint, giả định micro_batch=4 × grad_accum=8 (mặc định §1)
    ck = Path("out") / job / "latest.pt"
    if ck.exists():
        try:
            import torch
            cfg = torch.load(ck, map_location="cpu", weights_only=False) \
                     .get("extra", {}).get("model_config", {})
            if cfg.get("block_size"):
                T = int(cfg["block_size"]) * 4 * 8
                print(f"(CẢNH BÁO: đoán tokens/step = block {cfg['block_size']} × 4 × 8 = {T:,}"
                      f" — áp đặt số đúng bằng TOKENS_PER_STEP=...)")
        except Exception:
            pass
if T is None:
    sys.exit("không biết tokens/step — chạy: TOKENS_PER_STEP=16384 ./scripts/eta.sh ...")

# --- tốc độ giai đoạn ổn định: loại warmup + các step dính EVAL/checkpoint -------
def elapsed(r):  # tok_per_s = tokens_tích_lũy / elapsed
    return (r["step"] + 1) * T / r[KEY]

pts = [(r["step"], elapsed(r)) for r in rows if r["step"] > 10]
if len(pts) < 2:
    pts = [(r["step"], elapsed(r)) for r in rows]
(a_s, a_e), (b_s, b_e) = pts[0], pts[-1]
tps = (b_s - a_s) * T / max(b_e - a_e, 1e-9)
ms = 1000 / (tps / T)
print(f"{T:,} token/step | {ms:.1f} ms/step | {int(tps):,} tok/s ({tps/1000:.1f}k)")
print(f"(đo trên khoảng step {a_s} -> {b_s}, {int((b_s-a_s))} step)")
if steps:
    print(f"ETA {int(steps):,} step nữa = {int(steps) * ms / 1000 / 3600:.2f} giờ")

# --- đối chiếu hiệu năng với peak lý thuyết của card ------------------------------
try:
    import torch
    p = torch.cuda.get_device_properties(0)
    clk = 3090e6
    fp32 = 2 * p.multi_processor_count * 128 * clk / 1e12
    print(f"GPU: {p.name}, {p.multi_processor_count} SM -> FP32 peak ≈ {fp32:.1f} TFLOPS, "
          f"BF16 tensor ≈ {2*fp32:.0f} TFLOPS (FP16-acc) / {fp32:.0f} (FP32-acc)")
    ck = Path("out") / job / "latest.pt"
    if ck.exists():
        cfg = torch.load(ck, map_location="cpu", weights_only=False).get("extra", {}).get("model_config", {})
        import dataclasses
        sys.path.insert(0, ".")
        from src.model.config import ModelConfig
        n = ModelConfig.from_dict(cfg).n_params()
        flop_step = 6 * n * T
        print(f"6*N*T = {flop_step/1e12:.2f} TFLOP/step -> hiệu dụng {flop_step/(ms/1000)/1e12:.1f} TFLOP/s "
              f"= {flop_step/(ms/1000)/1e12/(2*fp32)*100:.0f}% MFU (so BF16 FP16-acc)")
except Exception as e:
    print("(không tính MFU được:", type(e).__name__, e, ")")
PY

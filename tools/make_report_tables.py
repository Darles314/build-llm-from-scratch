#!/usr/bin/env python
"""Sinh BẢNG 3 (Dense vs MoE) + BẢNG 4 (long-context) trực tiếp từ log/bảng đã đo.

Mục đích: báo cáo không được chép số bằng tay (AGENTS: "bảng trong báo cáo phải dán output
thật"). Mỗi con số ở đây trích từ đúng một nguồn, in kèm nguồn đó ở cuối file.

    ./.venv/bin/python tools/make_report_tables.py            # -> results/bang3_moe_ablation.md
                                                              #    results/bang4_longctx.md
"""

from __future__ import annotations

import json
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
RESULTS = ROOT / "results"

# (job, nhãn trong bảng, ghi chú biến thể)
MOE_VARIANTS = [
    ("base512", "dense (nền)", "job 1 — 1 SwiGLU/token"),
    ("moe4", "MoE4 dense-init (chính)", "top-2, aux=0.01"),
    ("moe4-rand", "MoE4 random-init", "expert khởi tạo ngẫu nhiên"),
    ("moe4-aux0", "MoE4 aux=0", "bỏ load-balancing loss"),
    ("moe4-densemode", "MoE4 moe_mode=dense", "bật CẢ 4 expert mỗi token"),
]


def val_ppl_at(job: str, step: int) -> float | None:
    """val PPL tại đúng `step` (lấy dòng EVAL cuối có step khớp) — cùng giao thức mọi biến thể."""
    p = ROOT / "out" / job / "run.log"
    if not p.exists():
        return None
    hit = None
    for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = re.search(r"\[.*\]\s+EVAL step (\d+) val_ce=([\d.]+) ppl=([\d.]+)", line)
        if m and int(m.group(1)) == step:
            hit = float(m.group(3))
    return hit


def last_router_stats(job: str) -> dict | None:
    p = ROOT / "out" / job / "train_log.jsonl"
    if not p.exists():
        return None
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    last = rows[-1]
    tp = [r["tok_per_s"] for r in rows if r.get("tok_per_s") and r["step"] > 500]
    return {
        "step": last["step"],
        "entropy": last.get("router_entropy"),
        "load": last.get("expert_load"),
        "tok_per_s": statistics.median(tp) if tp else None,
    }


def final_log_fields(job: str) -> dict:
    p = ROOT / "out" / job / "run.log"
    txt = p.read_text(encoding="utf-8", errors="ignore") if p.exists() else ""
    m = re.search(r"model: total=([\d,]+) active=([\d,]+) compute_ratio=([\d.]+)", txt)
    v = re.search(r"peak_vram=(\d+) MiB", txt)
    b = re.search(r"best_ppl=([\d.]+)", txt)
    return {
        "total": int(m.group(1).replace(",", "")) if m else None,
        "active": int(m.group(2).replace(",", "")) if m else None,
        "ratio": float(m.group(3)) if m else None,
        "peak_vram": int(v.group(1)) if v else None,
        "best_ppl": float(b.group(1)) if b else None,
    }


def bang3(step: int = 9000) -> str:
    import yaml

    from src.model.config import ModelConfig

    moe_cfg = yaml.safe_load(open(ROOT / "configs/moe4.yaml", encoding="utf-8"))["model"]
    override = {  # log CŨ in ra số sai cho biến thể này (bug bỏ qua moe_mode) -> tính lại
        "moe4-densemode": ModelConfig(**{**moe_cfg, "moe_mode": "dense"}),
    }
    rows = []
    for job, label, note in MOE_VARIANTS:
        f, st = final_log_fields(job), last_router_stats(job) or {}
        ppl = val_ppl_at(job, step)
        active = st.get("load")
        if job in override:
            c = override[job]
            f = {**f, "active": c.n_params_active(),
                 "ratio": c.compute_ratio_vs_dense()}
        rows.append({
            "biến thể": label, "ghi chú": note,
            "params tổng": f"{f['total']:,}" if f["total"] else "—",
            "params active": f"{f['active']:,}" if f["active"] else "—",
            "compute-ratio": f"{f['ratio']:.3f}" if f["ratio"] else "—",
            f"val PPL @{step}": f"{ppl:.2f}" if ppl else "—",
            "best PPL": f"{f['best_ppl']:.2f}" if f["best_ppl"] else "—",
            "tok/s": f"{st['tok_per_s']:,.0f}" if st.get("tok_per_s") else "—",
            "VRAM train (MiB)": f"{f['peak_vram']}" if f["peak_vram"] else "—",
            "router entropy": f"{st['entropy']:.4f}" if st.get("entropy") else "—",
            "load/expert": ("[" + ", ".join(f"{x:.2f}" for x in active) + "]") if active else "—",
        })
    cols = list(rows[0].keys())
    lines = [f"| {' | '.join(cols)} |", "|" + "|".join(["---"] * len(cols)) + "|"]
    lines += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows]
    return ("\n\n**Hàng `moe4-densemode` lưu ý:** `moe_mode=dense` chạy cả 4 expert nên "
            "active = total và compute-ratio = 3.172 (log cũ in ra 63.2M/1.724 do bug bỏ qua "
            "`moe_mode` — đã sửa, xem `tools/make_report_tables.py`).\n\n" + "\n".join(lines))


def bang4() -> str:
    """Bảng 4: PPL theo length + NIAH 300 probe, đếm trực tiếp từ .jsonl."""
    models = [
        ("base512_interp", "dense 512 + linear-interp, không FT",
         "out/eval/base512_interp"),
        ("longctx-linear", "dense 2048 linear-interp, không FT", "out/eval/longctx-linear"),
        ("needle", "dense 2048 + needle-FT (trộn 50% LM)", "out/eval/longctx-linear"),
        ("needle_pure", "dense 2048 + needle-FT thuần", "out/eval/needle_pure"),
    ]
    rows = []
    for key, label, d in models:
        dp = ROOT / d
        ppl = {}
        f = dp / "bang4_ppl.md"
        if key == "needle":
            f = ROOT / "out/eval/needle/bang4_ppl.md"
        if f.exists():
            for line in f.read_text(encoding="utf-8").splitlines()[2:]:
                c = [x.strip() for x in line.strip("|").split("|")]
                if len(c) >= 2 and re.match(r"[\d,]+", c[0]):
                    ppl[c[0]] = c[1]
        nj = dp / ("bang4_niah_needle.jsonl" if key == "needle"
                   else f"bang4_niah_{key}.jsonl")
        niah = "—"
        if nj.exists():
            r = [json.loads(l) for l in nj.read_text(encoding="utf-8").splitlines() if l.strip()]
            niah = f"{sum(int(x['correct']) for x in r)}/{len(r)}"
        rows.append({"model": label, "PPL@512": ppl.get("512", "—"),
                     "PPL@1024": ppl.get("1,024", "—"), "PPL@2048": ppl.get("2,048", "—"),
                     "NIAH 300 probe": niah})
    cols = list(rows[0].keys())
    lines = [f"| {' | '.join(cols)} |", "|" + "|".join(["---"] * len(cols)) + "|"]
    lines += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows]
    return "\n" + "\n".join(lines)


def main() -> int:
    RESULTS.mkdir(parents=True, exist_ok=True)
    srcs = ("out/*/run.log (dòng EVAL + model: + peak_vram)", "out/*/train_log.jsonl",
            "out/eval/*/bang4_ppl.md", "out/eval/*/bang4_niah_*.jsonl")
    (RESULTS / "bang3_moe_ablation.md").write_text(
        "# Bảng 3 — Dense vs MoE (4 biến thể), số trích tự động\n" + bang3()
        + "\n\nNguồn số: " + "; ".join(srcs) + "\n", encoding="utf-8")
    (RESULTS / "bang4_longctx.md").write_text(
        "# Bảng 4 — Long-context: PPL theo length + NIAH 300 probe, số trích tự động\n"
        + bang4() + "\n\nNguồn số: " + "; ".join(srcs) + "\n", encoding="utf-8")
    print("-> results/bang3_moe_ablation.md\n-> results/bang4_longctx.md")
    print(bang3())
    print(bang4())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

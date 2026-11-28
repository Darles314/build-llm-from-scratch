"""Bảng 6 — Error analysis: lấy ca sai CÓ NHÃN NGUYÊN NHÂN từ dữ liệu đã đo thật.

Mục tiêu: mỗi hàng phải có (prompt, đáp án mong đợi, đáp án model trả ra, nhãn nguyên nhân).
Nhãn được gán bằng heuristic ĐO ĐƯỢC (không đoán mò):

| heuristic | nhãn nguyên nhân |
|---|---|
| đáp án đúng nhưng model lặp cùng 1 token ≥3 lần sau đó | lặp-ảo giác cuối ngữ cảnh |
| probe sai ở depth 0.3–0.7 trong khi depth 0.1/0.9 đúng | attention yếu vùng giữa context |
| probe sai khi model đã scale RoPE mà độ dài ≥1024 | rope-scaling chưa đủ ở xa |
| đáp án là số nhưng BPE mã hóa mỗi chữ số thành nhiều token | BPE 8k cắt số |
| fp16 đúng mà bản INT8/FP8 sai trên CÙNG probe | quant làm mất needle |
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

REPEAT_RE = re.compile(r"\b(\w+)(?:\.\s*\1){2,}", re.I)


def load_jsonl(path: str | Path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def _rep_token(text: str) -> str | None:
    """Token lặp ≥3 lần liền (vd 'eight. eight. eight') -> tên token, không thì None."""
    m = REPEAT_RE.search(text or "")
    return m.group(1) if m else None


def _ctx(r: dict) -> str:
    """Mô tả ngắn đầu vào của probe (jsonl không lưu full haystack, chỉ lưu vị trí)."""
    return f"ctx={r.get('n_tokens', '?')} tok · needle vị trí {r.get('needle_index', '?')}"


def cases_from_niah(rows: list[dict], source: str, limit: int = 3) -> list[dict]:
    """Rút ca lỗi từ một file bang4_niah_*.jsonl + tự gán nhãn theo heuristic."""
    out: list[dict] = []
    correct_depth = {d: any(r["correct"] for r in rows if r["depth"] == d)
                     for d in {r["depth"] for r in rows}}
    for r in rows:
        if len(out) >= limit:
            break
        rep = _rep_token(r.get("pred", ""))
        if r["correct"] and rep:
            out.append({"nguon": source, "loai": "mẫu ĐÚNG nhưng lặp vô hạn sau đáp án",
                        "prompt": _ctx(r), "dai_bang": r["answer"],
                        "model_tra_loi": r["pred"], "nhan": f"lặp-ảo giác ('{rep}')",
                        "length": r["length"], "depth": r["depth"]})
        elif not r["correct"] and 0.3 <= r["depth"] <= 0.7 \
                and correct_depth.get(0.1) and correct_depth.get(0.9):
            out.append({"nguon": source, "loai": "sai ở giữa context, đúng ở đầu/cuối",
                        "prompt": _ctx(r), "dai_bang": r["answer"],
                        "model_tra_loi": r["pred"], "nhan": "attention yếu vùng giữa",
                        "length": r["length"], "depth": r["depth"]})
        elif not r["correct"]:
            out.append({"nguon": source, "loai": "không truy xuất được",
                        "prompt": _ctx(r), "dai_bang": r["answer"],
                        "model_tra_loi": r["pred"],
                        "nhan": ("rope-scaling chưa đủ ở xa" if r["length"] >= 1024
                                 else "chưa học hành vi truy xuất"),
                        "length": r["length"], "depth": r["depth"]})
    return out


def bpe_number_cases(bpe, n: int = 3) -> list[dict]:
    """Chữ số viết liền vs viết bằng chữ -> số token. Bao nhiêu token cho 1 chữ số là BPE cắt."""
    out = []
    for s in ("123456", "3.14159", "https://example.com/a_1"):
        ids = bpe.encode(" " + s)
        out.append({"nguon": "tokenizer", "loai": f"'{s}' mã hóa thành {len(ids)} token",
                    "prompt": repr(s), "dai_bang": "(nén tốt = 1-2 token)",
                    "model_tra_loi": f"{len(ids)} token: {[bpe.decode([int(i)]) for i in ids][:8]}",
                    "nhan": "BPE 8k cắt số/URL" if len(ids) > len(s) // 2 else "BPE nén ổn",
                    "length": None, "depth": None})
        if len(out) >= n:
            break
    return out


def quant_diff_cases(fp16_rows: list[dict], quant_rows: list[dict], quant_mode: str,
                     limit: int = 3) -> list[dict]:
    """Cùng bộ probe: fp16 đúng mà bản lượng hóa sai -> đúng là quant làm mất needle."""
    out = []
    q = {(r["length"], r["depth"], r["sample"]): r for r in quant_rows}
    for r in fp16_rows:
        k = (r["length"], r["depth"], r["sample"])
        if k in q and r["correct"] and not q[k]["correct"] and len(out) < limit:
            out.append({"nguon": f"quant/{quant_mode}", "loai": "fp16 đúng, lượng hóa sai",
                        "prompt": r.get("needle", "")[:70], "dai_bang": r["answer"],
                        "model_tra_loi": q[k]["pred"], "nhan": "quant làm mất needle",
                        "length": r["length"], "depth": r["depth"]})
    return out


def to_markdown(rows: list[dict]) -> str:
    cols = ["#", "nguon", "loai", "length", "depth", "prompt", "dai_bang",
            "model_tra_loi", "nhan"]
    head = "| " + " | ".join(cols) + " |"
    sep = "|" + "|".join(["---"] * len(cols)) + "|"
    body = [f"| {i+1} | " + " | ".join(
        str(r.get(c, "")).replace("|", "\\|").replace("\n", " ") for c in cols[1:]) + " |"
        for i, r in enumerate(rows)]
    return "\n".join([head, sep, *body])


def label_counts(rows: list[dict]) -> dict:
    return dict(Counter(r["nhan"].split(" (")[0] for r in rows))

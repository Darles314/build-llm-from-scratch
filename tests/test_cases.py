"""Test bảng 6 (error analysis) — heuristic gán nhãn phải ĐO được, không đoán."""

import json

from src.eval.cases import (bpe_number_cases, cases_from_niah, label_counts,
                            quant_diff_cases, to_markdown)


def _row(length=2048, depth=0.5, sample=0, correct=True, pred="two three", answer="two three",
         n_tokens=2000, needle_index=5):
    return {"length": length, "depth": depth, "sample": sample, "correct": correct,
            "pred": pred, "answer": answer, "n_tokens": n_tokens,
            "needle_index": needle_index}


def test_phat_hien_lap_ao_giac_tren_mau_dung():
    rows = [_row(pred="two three. three. three. three", correct=True)]
    cs = cases_from_niah(rows, "m")
    assert len(cs) == 1 and "lặp-ảo giác" in cs[0]["nhan"], cs
    assert cs[0]["dai_bang"] == "two three"


def test_nhan_attention_yeu_vua_giua():
    # depth 0.1 và 0.9 đúng, depth 0.5 sai -> đúng pattern "giữa context"
    rows = [_row(depth=0.1, correct=True, pred="ok"),
            _row(depth=0.5, correct=False, pred="the magic word is"),
            _row(depth=0.9, correct=True, pred="ok")]
    cs = cases_from_niah(rows, "m")
    assert cs and cs[0]["nhan"] == "attention yếu vùng giữa", cs


def test_nhan_rope_khi_sai_o_dai_lon():
    rows = [_row(length=2048, depth=0.1, correct=False, pred="nope")]
    cs = cases_from_niah(rows, "m")
    assert cs[0]["nhan"] == "rope-scaling chưa đủ ở xa", cs[0]["nhan"]


def test_quant_lam_mat_needle():
    a = _row(sample=1, correct=True, pred="two three")
    b = _row(sample=1, correct=False, pred="three two")
    cs = quant_diff_cases([a], [b], "int8_dynamic")
    assert len(cs) == 1 and cs[0]["nhan"] == "quant làm mất needle", cs


def test_bpe_so_va_url_co_nhieu_token():
    from pathlib import Path

    from src.tokenizer.bpe import BPE

    p = Path("out/data/base512/bpe.json")
    if not p.exists():
        return  # chưa chạy `make dataset` (CI chạy trên repo sạch)
    cs = bpe_number_cases(BPE.load(p))
    assert cs and all("BPE" in c["nhan"] or "BPE" in c["loai"] for c in cs)


def test_markdown_dung_hinh_va_dem_nhan(tmp_path):
    rows = [_row(pred="a. a. a. a", correct=True)]
    md = to_markdown(cases_from_niah(rows, "m"))
    assert md.splitlines()[0].startswith("| # |") and md.count("\n|") >= 1
    assert "lặp-ảo giác" in json.dumps(label_counts(cases_from_niah(rows, "m")),
                                       ensure_ascii=False)

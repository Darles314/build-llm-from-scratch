"""Test CPU cho NIAH (bảng 4) — harness phải đúng even khi model tiny không trả lời được."""

from __future__ import annotations

import random

import pytest

from src.eval.niah import (check_niah_targets, is_correct, make_probe, niah_eval,
                           niah_summary, _num_phrase)
from src.model.config import ModelConfig
from src.model.transformer import CausalLM
from src.tokenizer.bpe import BPE

# BPE tí hon mã hóa cả câu hỏi thành hàng chục token -> test dùng mẫu NGẮN
Q = "Answer:"
N = "Secret {num}."

WORDS = ["the", "cat", "sat", "on", "a", "mat", "and", "then", "ran", "away", "quickly",
         "because", "a", "dog", "chased", "him", "through", "the", "tall", "green", "field",
         "near", "old", "blue", "house", "while", "rain", "fell", "softly", "down"]


@pytest.fixture(scope="module")
def bpe() -> BPE:
    rng = random.Random(1337)
    corpus = []
    for _ in range(400):
        n = rng.randint(6, 14)
        corpus.append(" ".join(rng.choice(WORDS) for _ in range(n)).capitalize() + ".")
    return BPE.train(corpus, vocab_size=400, min_freq=1)


@pytest.fixture()
def pool(bpe) -> list[str]:
    rng = random.Random(7)
    return [" ".join(rng.choice(WORDS) for _ in range(rng.randint(6, 12))).capitalize() + "."
            for _ in range(300)]


@pytest.fixture()
def model(bpe):
    torch = pytest.importorskip("torch")
    cfg = ModelConfig(vocab_size=bpe.vocab_size, n_layer=2, n_head=4, n_kv_head=2,
                      d_model=64, ffn_hidden=128, block_size=128, dtype="float32")
    torch.manual_seed(1337)
    return CausalLM(cfg).eval()


# --------------------------------------------------------------------- pool
def test_dinh_dang_cau(pool):
    assert len(pool) >= 50
    assert all(s.endswith((".", "!", "?")) for s in pool)
    assert all(len(s.split()) >= 5 for s in pool)


# -------------------------------------------------------------------- probe
def test_probe_chen_needle_dung_depth_va_vua_block(bpe, pool):
    block = 128
    for depth in (0.0, 0.25, 0.5, 0.75, 1.0):
        p = make_probe(pool, random.Random(11), block, depth, block, bpe, N, Q)
        assert p["needle"] in p["prompt"], f"needle mất ở depth={depth}"
        assert p["n_tokens"] <= block - 8, f"prompt {p['n_tokens']} vượt block-8 ở depth={depth}"
        assert p["answer"] in p["needle"]
        n = p["n_sentence"]
        assert 0 <= p["needle_index"] < n
        if depth == 0.0:
            assert p["needle_index"] == 0, "depth=0 phải đặt needle đầu văn bản"
        elif depth == 1.0:
            assert p["needle_index"] == n - 1, "depth=1 phải đặt needle cuối văn bản"


def test_probe_deterministic_theo_seed(bpe, pool):
    a = make_probe(pool, random.Random(5), 128, 0.5, 128, bpe, N, Q)
    b = make_probe(pool, random.Random(5), 128, 0.5, 128, bpe, N, Q)
    assert a["input_ids"] == b["input_ids"] and a["answer"] == b["answer"]
    c = make_probe(pool, random.Random(6), 128, 0.5, 128, bpe, N, Q)
    assert c["answer"] != b["answer"] or c["input_ids"] != b["input_ids"]


def test_probe_khong_du_boi_phai_loi(bpe, pool):
    with pytest.raises(ValueError, match="quá ngắn"):
        make_probe(pool, random.Random(1), 16, 0.5, 16, bpe, N, Q)


# ------------------------------------------------------------------- scoring
def test_is_correct():
    p = {"answer": _num_phrase(48217), "answer_num": 48217}
    assert is_correct("The password is four eight two one seven.", p)
    assert is_correct("48217", p)
    assert not is_correct("I do not know the password.", p)


def test_niah_eval_tra_dung_hinh_dang_va_am_theo_model_ngau_nien(model, bpe, pool):
    rows = niah_eval(model, bpe, pool, lengths=(128,), depths=(0.5,), n_per_cell=3,
                     max_new=4, verbose=False, needle_tpl=N, question=Q)
    assert len(rows) == 3
    for r in rows:
        assert set(("length", "depth", "sample", "correct", "pred", "n_tokens")) <= set(r)
        assert r["n_tokens"] <= 128 - 8
    summ = niah_summary(rows)
    cells = [r for r in summ if "n" in r]
    assert len(cells) == 1 and cells[0]["n"] == 3
    assert 0.0 <= cells[0]["acc"] <= 1.0
    lines = check_niah_targets(summ)
    assert lines and "CHƯA ĐẠT" in lines[0], "model ngẫu nhiên phải báo CHƯA ĐẠT (không tự nhận đạt)"


def test_niah_bo_length_vuot_block(model, bpe, pool, capsys):
    rows = niah_eval(model, bpe, pool, lengths=(128, 256), depths=(0.5,), n_per_cell=1,
                     max_new=2, verbose=True, needle_tpl=N, question=Q)
    out = capsys.readouterr().out
    assert all(r["length"] == 128 for r in rows)
    assert "BỎ length=256" in out


def test_make_probe_tuan_thu_length_khong_lam_dai_ve_full_block(bpe, pool):
    """Cột `length` của bảng 4 chỉ có nghĩa nếu probe dài ĐÚNG length.

    Bằng chứng thật (ca 27/11, out/eval/.../bang4_niah_*.jsonl): mọi probe đều ~2,031 token
    kể cả hàng L=512, vì make_probe tính budget từ `block` chứ không từ `length`.
    """
    import random as _random

    from src.eval.niah import make_probe

    block = 1024
    for L in (256, 512, 1024):
        p = make_probe(pool, _random.Random(1337), L, 0.5, block, bpe,
                       needle_tpl="Secret: {num}.", question="Q: password? A:")
        assert p["n_tokens"] <= min(L, block) - 8, (
            f"L={L} nhưng probe dài {p['n_tokens']} token (block={block})")
        assert p["n_tokens"] > 32
    # cùng seed, L khác nhau -> độ dài phải khác nhau thật sự
    a = make_probe(pool, _random.Random(7), 256, 0.5, block, bpe,
                   needle_tpl="Secret: {num}.", question="Q: password? A:")
    b = make_probe(pool, _random.Random(7), 1024, 0.5, block, bpe,
                   needle_tpl="Secret: {num}.", question="Q: password? A:")
    assert b["n_tokens"] > a["n_tokens"] * 2, (a["n_tokens"], b["n_tokens"])


def test_default_max_new_du_dai_va_is_correct_khong_trach_space(bpe, pool, model):
    """Hồi quy 2 lỗi từng làm NIAH báo 0.0% OAN (KE_HOACH §10.12).

    Lần 1 (27/11): CLI để `--niah-max-new 8`, trong khi đáp án 6 chữ số mã hóa ~13 token
    (BPE byte-level tách space) -> model trả lời ĐÚNG từng chữ số vẫn bị chấm sai.
    Số đo thật sau khi cho đủ token: 27/27 = 100% trên model job 5.
    """
    import inspect

    import torch

    from src.eval.niah import answer_probe

    assert inspect.signature(answer_probe).parameters["max_new"].default >= 24, (
        "max_new phải ≥ 24: đáp án 6 chữ số ≈ 13 token, 8 token là cắt giữa đáp án")

    p = make_probe(pool, random.Random(3), 128, 0.5, model.cfg.block_size, bpe, N, Q)
    ans_ids = bpe.encode(" " + p["answer"] + ".")

    class Oracle:  # model giả: phát ĐÚNG chuỗi token đáp án bằng greedy
        def __init__(self):
            self.k = 0

        def eval(self):
            return self

        def __call__(self, ids):
            v = model.cfg.vocab_size
            logits = torch.zeros(1, ids.shape[1], v)
            logits[0, -1, ans_ids[min(self.k, len(ans_ids) - 1)]] = 10.0
            self.k += 1
            return logits, None, None

    out = answer_probe(Oracle(), bpe, p, max_new=len(ans_ids) + 4, device=torch.device("cpu"))
    assert is_correct(out, p), f"oracle đáp đúng mà harness chấm SAI: {out!r} vs {p['answer']!r}"
    # BPE tí hon trong test mã hóa mỗi chữ số thành nhiều token (byte fallback) -> số token
    # THẬT của đáp án phải lớn hơn 8, chính là lý do max_new=8 cắt giữa đáp án trên BPE 8192.
    assert len(ans_ids) > 8, (
        f"test mất tác dụng: BPE tí hon chỉ cần {len(ans_ids)} token cho đáp án")
    # space thừa / chữ thừa xung quanh không được làm sai phép so
    assert is_correct("The password is   " + p["answer"] + ".   done", p)

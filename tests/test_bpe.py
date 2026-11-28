"""Byte-level BPE tự viết (AGENTS.md §3): round-trip không mất dữ liệu, không có OOV."""

from __future__ import annotations

from src.tokenizer.bpe import BPE, pre_tokenize

CORPUS = [
    "Hôm nay trời rất đẹp, tôi đi học tại Đại học Bách khoa Đà Nẵng. "
    "Mô hình ngôn ngữ lớn cần tokenizer tốt để nén văn bản tiếng Việt hiệu quả. " * 3,
    "The quick brown fox jumps over the lazy dog. " * 5 + "transformer transformer transformer ",
    "Số 1337 là seed cố định; token id phải nhỏ hơn vocab_size 8192.\n" * 4,
    "def forward(self, x): return x + self.sublayer(x)\n" * 6,
    "emoji 🎉 test byte-level: üniversité — café, 你好.\n",
]

TEXTS = [
    "Đại học Bách khoa Đà Nẵng",
    "a\n\tb  c   d",
    "Mất mát cross-entropy giảm dần trong 200 bước.",
    "1337 8192 512 2048",
    "🎉 üniversité — café 你好",
]


def _bpe() -> BPE:
    return BPE.train(CORPUS, vocab_size=300)


def test_round_trip_khong_mat_gi():
    bpe = _bpe()
    for t in TEXTS:
        ids = bpe.encode(t)
        back = bpe.decode(ids)
        assert back == t, f"round-trip hỏng:\n  vào : {t!r}\n  ra  : {back!r}"
    print(f"\nBPE round-trip OK cho {len(TEXTS)} chuỗi")


def test_vocab_khong_vuot_8192_va_khong_co_OOV():
    bpe = _bpe()
    assert bpe.vocab_size == 300, bpe.vocab_size
    assert len(bpe.merges) > 20, "phải học được đủ nhiều merge"
    for t in TEXTS + ["₫", "\x00\x01\x02", "\u200b"]:
        ids = bpe.encode(t)
        assert all(0 <= i < bpe.vocab_size for i in ids)
        assert len(ids) >= 1
    print(f"vocab={bpe.vocab_size}, merges={len(bpe.merges)}")


def test_save_load_giong_het_nhau(tmp_path):
    bpe = _bpe()
    p = tmp_path / "bpe.json"
    bpe.save(p)
    other = BPE.load(p)
    assert other.vocab == bpe.vocab and other.merges == bpe.merges
    assert other.encode(TEXTS[0]) == bpe.encode(TEXTS[0])


def test_pre_tokenize_giu_khong_gian():
    toks = pre_tokenize("ab 12 cd")
    assert "".join(toks) == "ab 12 cd"
    assert toks == ["ab", " ", "12", " ", "cd"], toks


def test_nen_duoc_tu_lap_lai():
    """BPE phải nén: chuỗi lặp dài cần ít token hơn số byte của nó."""
    bpe = _bpe()
    s = "transformer " * 40
    ids = bpe.encode(s)
    print(f"\nBPE: {len(s.encode())} byte -> {len(ids)} token "
          f"(nén {len(s.encode())/len(ids):.2f}x)")
    assert len(ids) < len(s.encode()), "BPE không nén được chút nào"

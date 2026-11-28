"""Byte-level BPE TỰ VIẾT (AGENTS.md §3: vocab 8192, HF `tokenizers` chỉ để đối chiếu).

Không gọi thư viện BPE nào: chỉ dùng `re` + cấu trúc dữ liệu Python thuần.

  * Byte-level: symbol gốc là 256 byte của UTF-8 -> không bao giờ gặp OOV.
  * Pre-tokenizer: chạy cùng loại ký tự (chữ / số / cách / ký hiệu) thành một mảng.
  * Học merge: tham lam, cặp hay gặp nhất trước (BPE gốc của Sennrich 2016).
  * encode/decode đảo ngược đúng (round-trip) — test ở tests/test_bpe.py.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path


def _char_cat(ch: str) -> str:
    if ch.isalpha():
        return "L"
    if ch.isdigit():
        return "D"
    if ch.isspace():
        return "S"
    return "P"


def pre_tokenize(text: str) -> list[str]:
    """Tách sơ bộ theo nhóm ký tự cùng loại — đủ tốt cho LM nhỏ, không cần regex unicode."""
    if not text:
        return []
    out: list[str] = []
    cur = text[0]
    cur_cat = _char_cat(cur)
    for ch in text[1:]:
        cat = _char_cat(ch)
        if cat == cur_cat:
            cur += ch
        else:
            out.append(cur)
            cur, cur_cat = ch, cat
    out.append(cur)
    return out


class BPE:
    def __init__(self, vocab: dict[int, bytes], merges: list[tuple[int, int]]) -> None:
        self.vocab = dict(vocab)
        self.merges = [tuple(m) for m in merges]  # type: ignore[assignment]
        self._rank = {pair: i for i, pair in enumerate(self.merges)}
        self._id_of_bytes = {b: i for i, b in self.vocab.items()}

    # ------------------------------------------------------------------ training
    @classmethod
    def train(cls, corpus: Iterable[str], vocab_size: int = 8192, min_freq: int = 2,
              verbose: bool = False) -> "BPE":
        """Học BPE tới `vocab_size` symbol (256 byte + các merge)."""
        if vocab_size <= 256:
            raise ValueError(f"vocab_size {vocab_size} phải > 256 (byte-level)")

        counts: Counter[tuple[int, ...]] = Counter()
        n_tokens = 0
        for doc in corpus:
            for tok in pre_tokenize(doc):
                ids = tuple(b for b in tok.encode("utf-8"))
                counts[ids] += 1
                n_tokens += 1

        vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        merges: list[tuple[int, int]] = []
        next_id = 256

        while next_id < vocab_size:
            pair_freq: Counter[tuple[int, int]] = Counter()
            for word, freq in counts.items():
                for a, b in zip(word, word[1:]):
                    pair_freq[(a, b)] += freq
            if not pair_freq:
                break
            best, best_freq = max(pair_freq.items(), key=lambda kv: (kv[1], kv[0]))
            if best_freq < min_freq:
                break
            a, b = best
            vocab[next_id] = vocab[a] + vocab[b]
            merges.append((a, b))

            new_counts: Counter[tuple[int, ...]] = Counter()
            for word, freq in counts.items():
                new_counts[_merge_word(word, a, b, next_id)] += freq
            counts = new_counts
            if verbose and (next_id - 256) % 500 == 1:
                print(f"  merge #{next_id - 256:5d} {vocab[a]!r}+{vocab[b]!r} "
                      f"freq={best_freq}", flush=True)
            next_id += 1

        if verbose:
            print(f"BPE: {n_tokens:,} pre-token, vocab={len(vocab)}, merges={len(merges)}")
        return cls(vocab, merges)

    # ------------------------------------------------------------------ encode
    def encode(self, text: str) -> list[int]:
        """text -> list[int]. Không có OOV nhờ byte-level."""
        out: list[int] = []
        for tok in pre_tokenize(text):
            ids = [b for b in tok.encode("utf-8")]
            ids = self._apply_merges(ids)
            out.extend(ids)
        return out

    def _apply_merges(self, ids: list[int]) -> list[int]:
        while len(ids) >= 2:
            best_pos, best_rank = -1, None
            for i in range(len(ids) - 1):
                r = self._rank.get((ids[i], ids[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank, best_pos = r, i
            if best_pos < 0:
                break
            new = self._id_of_bytes[self.vocab[ids[best_pos]] + self.vocab[ids[best_pos + 1]]]
            ids = ids[:best_pos] + [new] + ids[best_pos + 2 :]
        return ids

    # ------------------------------------------------------------------ decode
    def decode(self, ids: Sequence[int]) -> str:
        buf = bytearray()
        for i in ids:
            if i in self.vocab:
                buf += self.vocab[i]
            # id lạ (bị cắt khi checkpoint hỏng) bị bỏ qua; decode(..., errors="replace")
            # vẫn xử lý được các byte UTF-8 dở dang ở cuối chuỗi.
        return buf.decode("utf-8", errors="replace")

    # ------------------------------------------------------------------ persist
    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def save(self, path: str | Path) -> None:
        payload = {
            "version": 1,
            "vocab": {str(i): b.hex() for i, b in self.vocab.items()},
            "merges": [[a, b] for a, b in self.merges],
        }
        Path(path).write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "BPE":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        vocab = {int(i): bytes.fromhex(h) for i, h in raw["vocab"].items()}
        return cls(vocab, [tuple(m) for m in raw["merges"]])  # type: ignore[arg-type]


def _merge_word(word: tuple[int, ...], a: int, b: int, new: int) -> tuple[int, ...]:
    out: list[int] = []
    i = 0
    n = len(word)
    while i < n:
        if i + 1 < n and word[i] == a and word[i + 1] == b:
            out.append(new)
            i += 2
        else:
            out.append(word[i])
            i += 1
    return tuple(out)

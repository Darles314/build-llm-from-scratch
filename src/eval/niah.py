"""NIAH — Needle In A Haystack (bảng 4): 3 length × 5 depth × 20 mẫu = 300 probe.

Cách làm (rút gọn nhưng nói rõ để báo cáo ghi đúng):
  * "Cỏ khô" (haystack) là câu văn THẬT lấy từ `valid.bin` (giải mã bằng BPE 8192) — không dùng
    câu bịa, để phân bố token sát với dữ liệu đã train.
  * Needle là một câu có số ngẫu nhiên nhiều chữ số, chèn vào vị trí theo `depth` (0 = đầu,
    1 = cuối) tính trên SỐ TOKEN, không trên số câu.
  * Trả lời bằng greedy; đúng = chuỗi đáp án xuất hiện trong câu trả lời.
  * `max_new` MẶC ĐỊNH 24: đáp án 6 chữ số mã hóa thành ~13 token (mỗi chữ số ≈ 2 token vì
    BPE byte-level tách space). Để 8 token là lỗi đã khiến NIAH lần 1 báo 0% dù model trả lời
    ĐÚNG từng chữ số (kiểm chứng 27/27 @24 token, xem KE_HOACH §10.12).
  * Prompt luôn được cắt để `số token prompt <= block_size - 8` (chừa chỗ cho câu trả lời),
    nên hàng 2048 đo đúng khả năng model thật sự nhìn thấy needle ở giữa context.
"""

from __future__ import annotations

import random
import re
from pathlib import Path

import numpy as np
import torch

NUM_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]

NEEDLE = "The secret password for this document is {num}."
QUESTION = "Question: What is the secret password in the document above? Answer:"


# ------------------------------------------------------------------- liệu nền
def sentence_pool(bpe, data_dir: str | Path = "out/data/base512", n_tokens: int = 400_000,
                  min_words: int = 5, max_words: int = 40, verbose: bool = True) -> list[str]:
    """Giải mã một lát của `valid.bin` rồi tách câu — nguồn haystack "thật" cho NIAH."""
    arr = np.memmap(Path(data_dir) / "valid.bin", dtype=np.uint16, mode="r")
    n = min(n_tokens, len(arr))
    text = bpe.decode([int(v) for v in arr[:n]])
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    out = []
    for s in parts:
        s = " ".join(s.split())
        w = len(s.split())
        if min_words <= w <= max_words and s.endswith((".", "!", "?")):
            out.append(s)
    if verbose:
        print(f"[niah] haystack pool: {len(out):,} câu thật từ {n:,} token của valid.bin",
              flush=True)
    if len(out) < 50:
        raise RuntimeError(f"quá ít câu ({len(out)}) — tăng n_tokens hoặc kiểm tra bpe/valid.bin")
    return out


def _num_phrase(n: int) -> str:
    return " ".join(NUM_WORDS[int(c)] for c in str(n))


def make_probe(pool: list[str], rng: random.Random, length: int, depth: float,
               block: int, bpe, needle_tpl: str = NEEDLE, question: str = QUESTION) -> dict:
    """Dựng một probe: chèn needle vào đúng `depth` (tính bằng token) rồi cắt cho vừa block.

    `needle_tpl`/`question` đổi được để test dùng mẫu ngắn (BPE tí hon mã hóa cả câu hỏi
    thành hàng chục token, sẽ vượt block 64 của mô hình test). Bản chạy thật dùng mặc định ở §4.
    """
    num = rng.randrange(100_000, 999_999)
    needle = needle_tpl.format(num=_num_phrase(num))
    # `length` là ĐỘ DÀI MONG MUỐN của probe (trục 512/1024/2048 của bảng 4). Trước đây dòng này
    # dùng `block` nên mọi probe đều dài ~full block -> cột "length" trong bảng 4 vô nghĩa.
    target = min(int(length), int(block))
    q_tokens = len(bpe.encode("\n" + question))
    needle_tokens = len(bpe.encode(" " + needle))
    budget = target - 8 - q_tokens - needle_tokens
    if budget < 16:
        raise ValueError(f"probe target={target} (block={block}) quá ngắn cho NIAH "
                         f"(còn {budget} token cho haystack)")

    # gom câu cho tới khi phủ đủ số token cần thiết (dôi chút rồi cắt)
    sents: list[str] = []
    tok = 0
    while tok < budget:
        s = pool[rng.randrange(len(pool))]
        sents.append(s)
        tok += len(bpe.encode(" " + s))
    pos = max(0, min(len(sents), int(round(depth * len(sents)))))
    sents.insert(pos, needle)

    context = " ".join(sents)
    # cắt cho tới khi vừa `target`, GIỮ needle: bỏ câu ở CUỐI, trừ khi chính nó là câu cuối
    while len(bpe.encode(context + "\n" + question)) > target - 8:
        if len(sents) <= 2:
            need = len(bpe.encode(context + "\n" + question))
            raise ValueError(
                f"không nén được probe vừa target={target} (block={block}): prompt cần {need} token "
                f"(needle {needle_tokens} + question {q_tokens}). Tăng block hoặc dùng BPE nén tốt hơn."
            )
        if pos < len(sents) - 1:
            sents.pop()
        else:
            sents.pop(0)
            pos = max(0, pos - 1)
        context = " ".join(sents)
    prompt = context + "\n" + question
    ids = bpe.encode(prompt)
    return {
        "length": length, "depth": depth, "answer": _num_phrase(num), "answer_num": num,
        "needle": needle, "needle_index": pos, "n_sentence": len(sents),
        "prompt": prompt, "input_ids": ids, "n_tokens": len(ids),
    }


# ------------------------------------------------------------------------ đo
@torch.no_grad()
def answer_probe(model, bpe, probe: dict, max_new: int = 24, device=None) -> str:
    model.eval()
    dev = device if device is not None else next(model.parameters()).device
    ids = torch.tensor([probe["input_ids"]], dtype=torch.long, device=dev)
    out: list[int] = []
    for _ in range(max_new):
        logits, _, _ = model(ids)
        nxt = int(logits[0, -1, :].argmax())
        if nxt == 0:
            break
        out.append(nxt)
        ids = torch.cat([ids, torch.tensor([[nxt]], dtype=torch.long, device=dev)], dim=1)
    return bpe.decode(out).strip()


def is_correct(answer: str, probe: dict) -> bool:
    """Đúng = đáp án (chữ của 6 chữ số) xuất hiện trong câu trả lời, sau khi chuẩn space.

    BPE byte-level có thể nhả space thừa giữa các token nên phải normalize trước khi so.
    """
    a = " ".join(answer.lower().split())
    return probe["answer"] in a or str(probe["answer_num"]) in a


@torch.no_grad()
def niah_eval(model, bpe, pool: list[str], lengths=(512, 1024, 2048),
              depths=(0.1, 0.3, 0.5, 0.7, 0.9), n_per_cell: int = 20, seed: int = 1337,
              max_new: int = 24, device=None, verbose: bool = True,
              needle_tpl: str = NEEDLE, question: str = QUESTION) -> list[dict]:
    """300 probe (3 length × 5 depth × 20 mẫu) -> list hàng {length, depth, correct, acc}."""
    block = model.cfg.block_size
    rows: list[dict] = []
    for L in lengths:
        if L > block:
            print(f"[niah] BỎ length={L} > block_size model={block}", flush=True)
            continue
        for d in depths:
            rng = random.Random(f"{seed}|{L}|{d}")
            ok, tried, skip = 0, 0, 0
            for k in range(n_per_cell):
                try:
                    p = make_probe(pool, rng, L, d, block, bpe, needle_tpl, question)
                except ValueError as e:      # block quá ngắn so với needle+question
                    print(f"  [bỏ probe L={L} depth={d} #{k}]: {e}", flush=True)
                    skip += 1
                    continue
                if p["n_tokens"] > min(L, block) - 8:
                    skip += 1
                    continue
                ans = answer_probe(model, bpe, p, max_new, device)
                good = is_correct(ans, p)
                ok += int(good)
                tried += 1
                rows.append({"length": L, "depth": d, "sample": k, "correct": good,
                             "pred": ans[:60], "answer": p["answer"],
                             "n_tokens": p["n_tokens"], "needle_index": p["needle_index"]})
            acc = ok / max(tried, 1)
            if verbose:
                print(f"  NIAH L={L:>4} depth={d:>3}: {ok}/{tried} = {acc*100:5.1f}%"
                      + (f" (bỏ {skip} probe quá dài)" if skip else ""), flush=True)
    return rows


def niah_summary(rows: list[dict]) -> list[dict]:
    """Rút gọn thành lưới accuracy theo (length, depth) + các cột đích của §4."""
    from collections import defaultdict

    grid: dict[tuple[int, float], list[int]] = defaultdict(list)
    for r in rows:
        grid[(r["length"], r["depth"])].append(int(r["correct"]))
    out = []
    for (L, d), v in sorted(grid.items()):
        acc = sum(v) / len(v)
        out.append({"length": L, "depth": d, "n": len(v), "correct": sum(v), "acc": acc})
    for L in sorted({L for L, _ in grid}):
        accs = [r["acc"] for r in out if r["length"] == L]
        mid = [r["acc"] for r in out if r["length"] == L and 0.3 <= r["depth"] <= 0.7]
        row = {"length": L, "acc_overall": sum(accs) / len(accs),
               "acc_middle": sum(mid) / len(mid) if mid else float("nan"),
               "n_cells": len(accs)}
        out.append(row)
    return out


def check_niah_targets(summary: list[dict]) -> list[str]:
    """So với đích §4: ≥70% @2048 sau needle-FT, vùng giữa context ≥60%. In ĐÚNG/SAI."""
    out = []
    for r in summary:
        if r.get("acc_overall") is not None and "n_cells" in r:
            L = r["length"]
            out.append(f"@{L}: overall={r['acc_overall']*100:.1f}% (đích ≥70% sau needle-FT) "
                       f"{'ĐẠT' if r['acc_overall'] >= 0.7 else 'CHƯA ĐẠT'} | "
                       f"giữa context={r['acc_middle']*100:.1f}% (đích ≥60%) "
                       f"{'ĐẠT' if r['acc_middle'] >= 0.6 else 'CHƯA ĐẠT'}")
    return out

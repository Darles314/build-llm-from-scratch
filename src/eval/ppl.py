"""Perplexity cho bảng 4 (PPL@{512,1024,2048}) và bảng 5 (ΔPPL sau lượng hóa).

Điểm cần nhớ khi đọc số:
  * `valid.bin` của job 1/2/3 là **corpus TRỘN** TinyStories + WikiText-2 nên PPL trên đó chỉ
    dùng để SO SÁNH tương đối giữa các model (KE_HOACH §4 đã ghi rõ điều này).
  * Muốn có cột "PPL WikiText-2" đúng nghĩa thì dùng `build_wiki_eval` — nó chỉ tokenize
    split `test` của WikiText-2 bằng BPE 8192 đã học, không trộn gì cả.
  * PPL tính bằng CE trung bình trên token, KHÔNG tính ở vị trí cuối của mỗi chunk; không
    autocast (chạy thẳng dtype của model) để hàng fp16/INT8/FP8 ở bảng 5 so được với nhau.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch

# ------------------------------------------------------------------- PPL
@torch.no_grad()
def ppl_lm(model, stream, n_batches: int = 20, device=None) -> dict:
    """(ppl, ce, n_token) — deterministic: dùng `stream.eval_batch(i)` cho i = 0..n_batches-1."""
    model.eval()
    dev = device if device is not None else next(model.parameters()).device
    tot_ce, tot_tok = 0.0, 0
    for i in range(n_batches):
        x, y = stream.eval_batch(i)
        x, y = x.to(dev), y.to(dev)
        logits, _, _ = model(x)
        ce = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]).float(), y.reshape(-1), reduction="sum")
        tot_ce += float(ce)
        tot_tok += y.numel()
    if tot_tok == 0:
        raise ValueError("stream không nhả token nào")
    ce = tot_ce / tot_tok
    return {"ppl": math.exp(ce), "ce": ce, "n_tokens": tot_tok, "n_batches": n_batches}


def ppl_at_lengths(model, data_dir: str | Path, lengths=(512, 1024, 2048),
                   n_batches: int = 20, micro_batch: int = 2, seed: int = 1337,
                   device=None, verbose: bool = True) -> list[dict]:
    """Hàng cho bảng 4: PPL của cùng một model ở nhiều độ dài ngữ cảnh."""
    from src.data.streams import MemmapStream

    rows = []
    for L in lengths:
        st = MemmapStream(data_dir, L, micro_batch, seed, "cpu", "valid")
        r = ppl_lm(model, st, n_batches, device)
        rows.append({"block": L, **r})
        if verbose:
            print(f"  PPL @block {L:>4}: {r['ppl']:.4f} (ce={r['ce']:.4f}, "
                  f"{r['n_tokens']:,} token)", flush=True)
    return rows


# ------------------------------------------------------- bộ eval WikiText-2 riêng
WIKI_DATASET = ("Salesforce/wikitext", "wikitext-2-raw-v1")


def build_wiki_eval(out_dir: str | Path = "out/data/wikitext2_test",
                    bpe_path: str | Path = "out/data/base512/bpe.json",
                    split: str = "test", verbose: bool = True) -> dict:
    """Tokenize riêng split test của WikiText-2 -> `out_dir/{test.bin, meta.json}`.

    Dùng `datasets` CHỈ để nạp dữ liệu thô (AGENTS §Ràng buộc cứng.2 cho phép), BPE vẫn là
    BPE tự viết đã học ở job dataset. Chạy offline được nếu máy đã từng tải wikitext.
    """
    from datasets import load_dataset

    from src.tokenizer.bpe import BPE

    bpe = BPE.load(bpe_path)
    ds = load_dataset(*WIKI_DATASET, split=split)
    text = "\n".join(ds["text"])
    if verbose:
        print(f"[wiki] nạp {split} của {WIKI_DATASET[1]}: {len(text)/1e6:.2f} MB ký tự, "
              f"đang BPE-encode ...", flush=True)
    ids = np.asarray(bpe.encode(text), dtype=np.uint16)
    p = Path(out_dir)
    p.mkdir(parents=True, exist_ok=True)
    ids.tofile(p / "test.bin")
    meta = {"split": split, "corpus": "wikitext-2-raw-v1", "n_tokens": int(ids.size),
            "vocab_size": bpe.vocab_size, "dtype": "uint16",
            "note": "chỉ split test, KHÔNG trộn TinyStories — dùng cho cột PPL WikiText-2"}
    (p / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    if verbose:
        print(f"[wiki] xong: {ids.size:,} token -> {p/'test.bin'}", flush=True)
    return meta


def wiki_ppl(model, data_dir: str | Path = "out/data/wikitext2_test", block: int = 1024,
             micro_batch: int = 1, seed: int = 1337, device=None,
             max_batches: int | None = None, verbose: bool = True) -> dict:
    """PPL WikiText-2 thuần trên TOÀN BỘ split test (cắt thành chunk `block`, không overlap)."""
    from src.data.streams import MemmapStream

    st = MemmapStream(data_dir, block, micro_batch, seed, "cpu", "test")
    n = max_batches if max_batches is not None else st.n_chunks // micro_batch
    r = ppl_lm(model, st, n, device)
    if verbose:
        print(f"  PPL WikiText-2 (test, block={block}): {r['ppl']:.4f} "
              f"trên {r['n_tokens']:,} token", flush=True)
    return {"dataset": "wikitext2-test", "block": block, **r}

"""Nạp dữ liệu bằng `datasets` (được phép theo AGENTS.md §2) + tokenize bằng BPE tự viết.

Đầu ra: `out/data/<name>/{train,valid}.bin` (uint16) + `meta.json` + `bpe.json`
để `MemmapStream` đọc.

Điểm cần biết trước khi chạy (đã đo thật trên máy nhà):
  * `BPE.train` thuần Python có chi phí O(số từ × số merge) -> chỉ học BPE trên MỘT MẪU
    văn bản (`bpe_sample_mb`, mặc định 30 MB). Đó là chuẩn của BPE: 30 MB đủ đểvocab 8192
    bão hòa. Toàn bộ corpus vẫn được encode đầy đủ để làm dữ liệu pretrain.
  * `BPE.encode` ~1.9 MB/s => 4.5 GB văn bản ~ 40 phút (một lần, chạy nền được).
  * Ghi streaming từng tài liệu xuống đĩa (không giữ toàn bộ token trong RAM).
Ghi chú §4: corpus BPE PHẢI trộn WikiText-2, nếu không PPL WikiText-2 chỉ so sánh tương đối.
"""

from __future__ import annotations

import json
import time
import numpy as np
from pathlib import Path

# Tên gọi tắt trong CLI -> (id thật trên HF hub, config name hoặc None).
HF_IDS = {
    "tinystories": ("roneneldan/TinyStories", None),
    "wikitext-2": ("Salesforce/wikitext", "wikitext-2-raw-v1"),
    "wikitext-103": ("Salesforce/wikitext", "wikitext-103-raw-v1"),
}


def _resolve(name: str) -> tuple[str, str | None]:
    key = name.strip().lower()
    if key in HF_IDS:
        return HF_IDS[key]
    # Cho phép truyền thẳng id HF, kèm config nếu cần: "ns/repo:config"
    if ":" in name and not name.startswith("http"):
        repo, cfg = name.split(":", 1)
        return repo, cfg
    return name, None


def _texts_from(name: str, limit: int):
    """Yield từng tài liệu (không giữ cả dataset trong RAM)."""
    from datasets import load_dataset  # CHỈ để nạp dữ liệu — không dùng model dựng sẵn

    path, cfg = _resolve(name)
    print(f"[dataset] tải {path} (config={cfg}, limit={limit or 'ALL'}) ...", flush=True)
    ds = load_dataset(path, cfg, split="train") if cfg else load_dataset(path, split="train")
    cols = ds.column_names
    field = "text" if "text" in cols else ("story" if "story" in cols else cols[0])
    n = min(limit, len(ds)) if limit else len(ds)
    print(f"[dataset]   {len(ds):,} tài liệu, lấy {n:,}, cột={field}", flush=True)
    for i, row in enumerate(ds.select(range(n)) if limit else ds):
        t = row[field]
        if t:
            yield t


def build_dataset(out_dir: str | Path, vocab_size: int = 8192,
                  corpora: list[str] | None = None, limits: list[int] | None = None,
                  valid_frac: float = 0.005, bpe_sample_mb: float = 30.0) -> dict:
    """Học BPE trên mẫu, rồi tokenize toàn bộ corpus ra memmap uint16 (streaming)."""
    from src.tokenizer.bpe import BPE

    corpora = corpora or ["tinystories", "wikitext-2"]
    limits = list(limits or [])
    while len(limits) < len(corpora):
        limits.append(0)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- 1) học BPE trên một mẫu cố định -------------------------------------
    budget = int(bpe_sample_mb * 1e6)
    sample: list[str] = []
    got = 0
    t0 = time.time()
    for name, limit in zip(corpora, limits):
        for t in _texts_from(name, limit):
            sample.append(t)
            got += len(t)
            if got >= budget:
                break
        if got >= budget:
            break
    print(f"[dataset] mẫu BPE: {len(sample):,} tài liệu, {got/1e6:.1f} MB, "
          f"tải trong {time.time()-t0:.0f}s", flush=True)
    t0 = time.time()
    bpe = BPE.train(sample, vocab_size=vocab_size, verbose=True)
    print(f"[dataset] BPE.train xong sau {time.time()-t0:.0f}s -> {bpe.vocab_size} symbol, "
          f"{len(bpe.merges)} merge", flush=True)
    bpe.save(out_dir / "bpe.json")
    del sample

    # ---- 2) encode toàn bộ corpus, ghi streaming ------------------------------
    train_f = (out_dir / "train.bin").open("wb")
    valid_f = (out_dir / "valid.bin").open("wb")
    n_train = n_valid = n_docs = 0
    valid_left = None  # phần đầu mỗi tài liệu rơi vào valid cho tới khi đủ quota
    t0 = time.time()
    for name, limit in zip(corpora, limits):
        for t in _texts_from(name, limit):
            ids = np.fromiter(bpe.encode(t), dtype=np.uint16, count=-1)
            if ids.size == 0:
                continue
            n_docs += 1
            # chia valid: cứ 200 tài liệu thì 1 tài liệu (~0.5%) vào valid
            if n_docs % 200 == 0:      # cứ 200 tài liệu thì 1 tài liệu vào valid
                valid_f.write(ids.tobytes())
                n_valid += ids.size
            else:
                train_f.write(ids.tobytes())
                n_train += ids.size
            if n_docs % 20000 == 0:
                print(f"[dataset]   {n_docs:,} tài liệu | train {n_train/1e6:.1f}M token "
                      f"| valid {n_valid/1e6:.1f}M | {time.time()-t0:.0f}s", flush=True)
    train_f.close()
    valid_f.close()

    meta = {
        "vocab_size": int(bpe.vocab_size),
        "n_train_tokens": int(n_train),
        "n_valid_tokens": int(n_valid),
        "n_docs": int(n_docs),
        "corpora": corpora,
        "limits": limits,
        "bpe_sample_mb": bpe_sample_mb,
        "dtype": "uint16",
        "note": "valid = 1/200 tài liệu; PPL WikiText-2 chỉ so sánh tương đối (corpus trộn)",
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False),
                                       encoding="utf-8")
    print(f"[dataset] XONG: {meta}", flush=True)
    return meta

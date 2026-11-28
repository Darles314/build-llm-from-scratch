"""Test CPU cho harness PPL (bảng 4/5) — không cần network, không cần GPU."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
import torch

from src.eval.ppl import ppl_at_lengths, ppl_lm
from src.model.config import ModelConfig
from src.model.transformer import CausalLM

CFG = ModelConfig(vocab_size=256, n_layer=2, n_head=4, n_kv_head=2, d_model=64,
                  ffn_hidden=128, block_size=64, dtype="float32")


class ToyStream:
    """Mọi batch là token ngẫu nhiên đều -> CE phải tiệm cận ln(vocab) (định vị đúng/sai)."""

    def __init__(self, vocab, block, micro_batch, seed=1337):
        self.vocab, self.block, self.micro_batch = vocab, block, micro_batch
        self.seed = seed

    def eval_batch(self, i):
        g = torch.Generator().manual_seed(self.seed + i)
        ids = torch.randint(0, self.vocab, (self.micro_batch, self.block + 1),
                            generator=g, dtype=torch.long)
        return ids[:, :-1], ids[:, 1:]


@pytest.fixture()
def model():
    torch.manual_seed(1337)
    return CausalLM(CFG).eval()


@pytest.fixture()
def toy():
    return ToyStream(CFG.vocab_size, 64, 2)


def test_ppl_cua_model_ngau_nien_tiem_can_ln_vocab(model, toy):
    r = ppl_lm(model, toy, n_batches=8)
    assert r["n_tokens"] == 8 * 2 * 64
    assert r["ce"] > 0 and math.isfinite(r["ppl"])
    # model khởi tạo ngẫu nhiên + dữ liệu ngẫu nhiên đều -> ce ~ ln(256)=5.545
    assert 0.7 * math.log(CFG.vocab_size) < r["ce"] < 1.15 * math.log(CFG.vocab_size), \
        f"ce={r['ce']:.3f} quá xa ln(vocab)={math.log(CFG.vocab_size):.3f} " \
        "(nhiều khả năng tính CE sai vị trí)"


def test_ppl_deterministic(model, toy):
    a = ppl_lm(model, toy, n_batches=4)
    b = ppl_lm(model, toy, n_batches=4)
    assert a["ce"] == b["ce"], "cùng seed/cùng batch phải ra đúng cùng một số"


def test_ppl_giam_khi_model_hoc_duoc(model, toy):
    """Model được fit trên chính dữ liệu eval thì PPL phải giảm rõ — chứng minh CE đúng chiều."""
    x, y = toy.eval_batch(0)
    m = CausalLM(CFG)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    for _ in range(150):
        opt.zero_grad()
        logits, _, _ = m(x)
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]).float(), y.reshape(-1))
        loss.backward()
        opt.step()
    before = ppl_lm(model, toy, n_batches=2)["ppl"]
    after = ppl_lm(m.eval(), toy, n_batches=2)["ppl"]
    assert after < before * 0.5, f"PPL phải giảm sau khi fit: {before:.2f} -> {after:.2f}"


def test_ppl_at_lengths_doc_memmap(tmp_path, model):
    # dựng 1 bộ dữ liệu giả 40k token để test đường đọc memmap + nhiều block
    arr = np.random.default_rng(1337).integers(0, CFG.vocab_size, size=40_000, dtype=np.uint16)
    d = tmp_path / "data"
    d.mkdir()
    arr.tofile(d / "valid.bin")
    (d / "meta.json").write_text(json.dumps({"vocab_size": CFG.vocab_size, "n_valid_tokens": 40_000}))
    rows = ppl_at_lengths(model, d, lengths=(64, 128), n_batches=3, micro_batch=2,
                          verbose=False)
    assert [r["block"] for r in rows] == [64, 128]
    assert all(math.isfinite(r["ppl"]) and r["ppl"] > 1 for r in rows)
    assert rows[0]["n_tokens"] == 3 * 2 * 64 and rows[1]["n_tokens"] == 3 * 2 * 128

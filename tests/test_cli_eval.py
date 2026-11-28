"""Test CPU cho CLI job 5/6 + demo: chạy thật `src.cli eval` trên checkpoint tí hon."""

from __future__ import annotations

import json
import random

import numpy as np
import pytest
import torch

from src.cli import main as cli_main
from src.model.config import ModelConfig
from src.model.transformer import CausalLM
from src.tokenizer.bpe import BPE
from src.train.checkpoint import save_checkpoint

WORDS = ["the", "cat", "sat", "on", "a", "mat", "and", "then", "ran", "away", "quickly",
         "because", "a", "dog", "chased", "him", "through", "the", "tall", "green", "field",
         "near", "old", "blue", "house", "while", "rain", "fell", "softly", "down"]


@pytest.fixture(scope="module")
def bpe_and_dir(tmp_path_factory) -> tuple[BPE, "object"]:
    rng = random.Random(1337)
    sents = [" ".join(rng.choice(WORDS) for _ in range(rng.randint(6, 12))).capitalize() + "."
             for _ in range(600)]
    bpe = BPE.train(sents, vocab_size=400, min_freq=1)
    d = tmp_path_factory.mktemp("data")
    ids = np.asarray(bpe.encode(" ".join(sents)), dtype=np.uint16)
    ids.tofile(d / "valid.bin")
    (d / "meta.json").write_text(json.dumps({"vocab_size": bpe.vocab_size}))
    bpe.save(d / "bpe.json")
    return bpe, d


@pytest.fixture()
def ckpt(tmp_path, bpe_and_dir) -> str:
    bpe, _ = bpe_and_dir
    cfg = ModelConfig(vocab_size=bpe.vocab_size, n_layer=2, n_head=4, n_kv_head=2,
                      d_model=64, ffn_hidden=128, block_size=512, dtype="float32")
    torch.manual_seed(1337)
    m = CausalLM(cfg)
    p = tmp_path / "best.pt"
    save_checkpoint(p, m, None, 42, extra={"model_config": cfg.to_dict(), "job": "tiny"})
    return str(p)


def test_cli_eval_profile_ppl_quant(ckpt, bpe_and_dir, tmp_path, capsys):
    _bpe, data = bpe_and_dir
    out = tmp_path / "eval"
    rc = cli_main(["eval", "--ckpt", ckpt, "--what", "profile", "ppl", "quant",
                   "--allow-cpu", "--data-dir", str(data), "--out", str(out),
                   "--lengths", "16", "32", "--batches", "1", "--n-gen", "2",
                   "--ppl-lengths", "32", "64", "--ppl-batches", "2", "--ppl-micro-batch", "1",
                   "--ppl-block", "32", "--quant-modes", "none", "int8_dynamic"])
    assert rc == 0
    assert (out / "bang2_kv.md").exists() and (out / "bang4_ppl.md").exists()
    assert (out / "bang5_quant.md").exists()
    md = (out / "bang5_quant.md").read_text(encoding="utf-8")
    assert "int8_dynamic" in md and "delta_ppl_pct" in md
    lines = [l for l in md.splitlines() if l.startswith("|")]
    assert len(lines) >= 4  # header + separator + 2 chế độ
    printed = capsys.readouterr().out
    assert "BẢNG 2" in printed and "BẢNG 5" in printed
    # bảng 2 phải in ra dòng kiểm dự đoán (không tự nhận đạt)
    assert "cache-off" in printed


def test_cli_eval_niah_tiny(ckpt, bpe_and_dir, tmp_path, capsys):
    _bpe, data = bpe_and_dir
    out = tmp_path / "eval2"
    rc = cli_main(["eval", "--ckpt", ckpt, "--what", "niah", "--allow-cpu",
                   "--data-dir", str(data), "--out", str(out),
                   "--niah-lengths", "512", "--niah-depths", "0.5", "--niah-per-cell", "1",
                   "--niah-max-new", "2"])
    assert rc == 0
    files = list(out.glob("bang4_niah_*.md"))
    assert files, "phải ghi ra bảng NIAH"
    printed = capsys.readouterr().out
    assert "NIAH" in printed and "CHƯA ĐẠT" in printed, \
        "model ngẫu nhiên phải được báo CHƯA ĐẠT, không im lặng"


def test_demo_engine_va_ui_build(ckpt, bpe_and_dir):
    from src.demo.app import DemoEngine, build_ui

    _bpe, data = bpe_and_dir
    eng = DemoEngine(ckpt, device="cpu", data_dir=data, bpe_path=data / "bpe.json")
    assert eng.cfg.block_size == 512
    p = eng.make_probe(512, 0.5)
    assert p["needle"] in p["prompt"] and p["n_tokens"] <= 512 - 8
    ui = build_ui(eng)
    assert type(ui).__name__ == "Blocks", "build_ui phải trả về gradio.Blocks"

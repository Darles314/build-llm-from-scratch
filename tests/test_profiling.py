"""Test CPU cho bảng 2 (KV profiling) — AGENTS §Quy trình.2: phải xanh trước khi chạy GPU."""

from __future__ import annotations

import math

import pytest
import torch

from src.eval.common import PeakVRAM, to_markdown
from src.eval.profiling import (check_predictions, gqa_vs_mha_row, kv_profile_table,
                                profile_case)
from src.model.config import ModelConfig
from src.model.transformer import CausalLM

CFG = ModelConfig(vocab_size=256, n_layer=2, n_head=4, n_kv_head=2, d_model=64,
                  ffn_hidden=128, block_size=64, dtype="float32")


@pytest.fixture()
def model():
    torch.manual_seed(1337)
    return CausalLM(CFG).eval()


def test_profile_case_co_the_va_duong_am(model):
    r = profile_case(model, L=32, batch=1, use_cache=True, n_gen=4, warmup=1, repeat=2)
    for k in ("ttft_ms", "tpot_ms", "tokens_per_s", "prefill_tokens_per_s"):
        assert math.isfinite(r[k]) and r[k] > 0, f"{k}={r[k]}"
    assert r["cache"] == "on"
    # KV phải khớp công thức 2*n_layer*n_kv_head*head_dim*L*2 bytes
    expect = 2 * CFG.n_layer * CFG.n_kv_head * CFG.head_dim * 32 * 4  # fp32 = 4 bytes
    assert r["kv_mb"] * 2**20 == expect


def test_cache_off_tang_nhanh_hon_cache_on_theo_L(model):
    """cache-off feed lại cả chuỗi nên chi phí/bước tăng theo L; cache-on thì không.

    Trên mô hình tiny CPU, phần attention quá nhỏ so với overhead mỗi bước, nên KHÔNG
    đòi tỉ lệ đúng 4x — chỉ đòi cache-off phải tăng NHANH HƠN cache-on (bất đẳng thức
    thật của §4). Trên card thật với L=2048 hiệu ứng O(L^2) hiện rõ (bảng 2 in ra).
    """
    on_small = profile_case(model, 16, 1, True, n_gen=4, warmup=1, repeat=3)["tpot_ms"]
    on_big = profile_case(model, 64, 1, True, n_gen=4, warmup=1, repeat=3)["tpot_ms"]
    off_small = profile_case(model, 16, 1, False, n_gen=4, warmup=1, repeat=3)["tpot_ms"]
    off_big = profile_case(model, 64, 1, False, n_gen=4, warmup=1, repeat=3)["tpot_ms"]

    assert off_big > off_small, "cache-off phải chậm hơn khi L lớn hơn"
    on_ratio, off_ratio = on_big / on_small, off_big / off_small
    assert off_ratio > on_ratio, (
        f"cache-off phải tăng theo L nhanh hơn cache-on: "
        f"off={off_ratio:.2f}x nhưng on={on_ratio:.2f}x")


@pytest.mark.parametrize("use_cache", [True, False])
def test_so_token_feed_moi_buoc(model, monkeypatch, use_cache):
    """Bất đẳng thức cứng (không phụ thuộc bấm giờ): cache-on feed 1 token/bước,
    cache-off feed lại toàn bộ chuỗi đang có."""
    seen: list[int] = []
    orig = CausalLM.forward

    def fwd(self, input_ids, positions=None, kv_cache=None):
        seen.append(int(input_ids.shape[1]))
        return orig(self, input_ids, positions=positions, kv_cache=kv_cache)

    monkeypatch.setattr(CausalLM, "forward", fwd)
    L = 16
    profile_case(model, L, 1, use_cache, n_gen=5, warmup=0, repeat=1)
    # profile_case đo TTFT (1 lần prefill) rồi đo TPOT (prefill nữa + các bước decode).
    # Lấy lần prefill CUỐI -> phần sau nó đúng là các bước decode.
    i = max(k for k, v in enumerate(seen) if v == L)
    decode = seen[i + 1:]
    assert seen[0] == L, "phải có ít nhất một lần prefill cả chuỗi"
    assert decode, "phải có bước decode"
    if use_cache:
        assert set(decode) == {1}, f"cache-on phải feed đúng 1 token/bước, nhận {decode[:8]}"
    else:
        assert all(t > L for t in decode), f"cache-off phải feed cả chuỗi (>L), nhận {decode[:8]}"
        assert decode == sorted(decode) and len(set(decode)) == len(decode), \
            f"cache-off: độ dài feed phải tăng dần từng bước, nhận {decode}"


def test_cache_on_nhanh_hon_cache_off_cung_L(model):
    on = profile_case(model, 64, 1, True, n_gen=8, warmup=1, repeat=2)
    off = profile_case(model, 64, 1, False, n_gen=8, warmup=1, repeat=2)
    assert on["tpot_ms"] < off["tpot_ms"], "bật cache phải nhanh hơn tắt cache"
    assert on["tokens_per_s"] > off["tokens_per_s"]


def test_bang_va_check_predictions(model):
    rows = kv_profile_table(model, lengths=(16, 64), batches=(1,), n_gen=4,
                            warmup=1, repeat=2, verbose=False)
    assert len(rows) == 2 * 1 * 2  # 2 length x 1 batch x (on, off)
    md = to_markdown(rows, ["L", "batch", "cache", "ttft_ms", "tpot_ms", "tokens_per_s", "kv_mb"])
    assert md.count("\n") == len(rows) + 1 and "tpot_ms" in md
    lines = check_predictions(rows)
    assert lines, "check_predictions phải in ra dòng nào đó"
    assert any("cache-off" in l for l in lines)


def test_gqa_vs_mha_co_it_nhat_hang_mha_dung_khoi(model):
    rows = gqa_vs_mha_row(CFG, L=32, batch=1, n_gen=2, warmup=0, repeat=1)
    assert [r["attention"] for r in rows] == ["GQA", "MHA"]
    assert rows[0]["n_kv_head"] == CFG.n_kv_head and rows[1]["n_kv_head"] == CFG.n_head
    assert rows[1]["kv_bytes_per_token"] > rows[0]["kv_bytes_per_token"], \
        "MHA phải giữ KV to hơn GQA"
    assert "ngẫu nhiên" in rows[0]["note"]


def test_peak_vram_tra_ve_0_tren_cpu():
    with PeakVRAM("cpu") as p:
        x = torch.ones(10, 10)
    assert p.mib == 0.0

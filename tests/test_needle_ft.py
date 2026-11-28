"""Test CPU cho job 5 (Needle-FT) — mask mất mát + vòng train + resume + checkpoint tương thích."""

from __future__ import annotations

import random

import pytest
import torch
import torch.nn.functional as F

from src.eval.common import load_model
from src.eval.needle_ft import NeedleStream, masked_ce, train_needle
from src.eval.niah import NUM_WORDS
from src.model.config import ModelConfig
from src.model.transformer import CausalLM
from src.tokenizer.bpe import BPE

WORDS = ["the", "cat", "sat", "on", "a", "mat", "and", "then", "ran", "away", "quickly",
         "because", "a", "dog", "chased", "him", "through", "the", "tall", "green", "field",
         "near", "old", "blue", "house", "while", "rain", "fell", "softly", "down"]
Q = "Answer:"
N = "Secret {num}."


@pytest.fixture(scope="module")
def bpe() -> BPE:
    rng = random.Random(1337)
    corpus = [" ".join(rng.choice(WORDS) for _ in range(rng.randint(6, 14))).capitalize() + "."
              for _ in range(400)]
    return BPE.train(corpus, vocab_size=400, min_freq=1)


@pytest.fixture()
def pool() -> list[str]:
    rng = random.Random(7)
    return [" ".join(rng.choice(WORDS) for _ in range(rng.randint(6, 12))).capitalize() + "."
            for _ in range(200)]


@pytest.fixture()
def model(bpe):
    cfg = ModelConfig(vocab_size=bpe.vocab_size, n_layer=2, n_head=4, n_kv_head=2,
                      d_model=64, ffn_hidden=128, block_size=128, dtype="float32")
    torch.manual_seed(1337)
    return CausalLM(cfg).eval()


@pytest.fixture()
def stream(bpe, pool):
    return NeedleStream(bpe, pool, block=128, micro_batch=2, seed=1337,
                        lengths=(128,), depths=(0.1, 0.5, 0.9), needle_tpl=N, question=Q)


# ------------------------------------------------------------------------- mask
def test_mask_phan_dung_dan_doan_tra_loi(bpe, stream):
    x, y, m = stream.next_batch(0)
    assert x.shape == y.shape == m.shape
    assert m.dtype == torch.bool and m.any(), "phải có ít nhất một vị trí mất mát"
    for i in range(x.shape[0]):
        ans = bpe.decode([int(v) for v in x[i][m[i]]])
        w = ans.strip().rstrip(".").split()
        # đáp án là số 6 chữ số viết bằng chữ (rng.randrange(100_000, 999_999)) -> 6 từ số
        assert 5 <= len(w) <= 8, f"đáp án kỳ vọng ~6 từ số, decode được {w!r}"
        assert all(t in NUM_WORDS for t in w), f"mask chứa ngoài đáp án: {w!r}"
        # mask phải là khối CUỐI của chuỗi chưa pad (không rải rác giữa haystack)
        idx = m[i].nonzero().flatten()
        assert idx.max() - idx.min() + 1 == idx.numel(), "mask phải liên tục"


def test_mask_dich_dung_vi_tri_trong_causal_lm(bpe, stream):
    """y = token kế tiếp và mask phải chỉ đúng vị trí dự đoán token đáp án."""
    x, y, m = stream.next_batch(3)
    for i in range(x.shape[0]):
        idx = m[i].nonzero().flatten()
        # token được dự đoán ở vị trí j là y[j]; decode(y[idx]) phải là 5 từ số
        ans = bpe.decode([int(v) for v in y[i][idx]])
        assert all(t in NUM_WORDS for t in ans.strip().rstrip(".").split())


def test_masked_ce():
    logits = torch.randn(2, 5, 7, requires_grad=True)
    y = torch.randint(0, 7, (2, 5))
    full = torch.ones_like(y, dtype=torch.bool)
    plain = F.cross_entropy(logits.reshape(-1, 7).float(), y.reshape(-1))
    assert torch.allclose(masked_ce(logits, y, full), plain, atol=1e-5)
    zero = torch.zeros_like(y, dtype=torch.bool)
    assert float(masked_ce(logits, y, zero)) == 0.0
    half = torch.zeros_like(y, dtype=torch.bool)
    half[:, 2:] = True
    ref = F.cross_entropy(logits[:, 2:].reshape(-1, 7).float(), y[:, 2:].reshape(-1))
    assert torch.allclose(masked_ce(logits, y, half), ref, atol=1e-5)


# ------------------------------------------------------------------- vòng train
class FixedStream(NeedleStream):
    """Stream luôn nhả CÙNG một mẫu -> overfit được, loss buộc phải giảm."""

    def _one(self, rng):
        ans_ids = self.bpe.encode(" one two three four five .")
        ids = self.bpe.encode(" the cat sat on the mat . " + self.question + " ") + ans_ids
        return ids, len(ans_ids), ans_ids


@pytest.fixture()
def fixed(bpe, pool):
    s = FixedStream(bpe, pool, block=128, micro_batch=2, seed=1337, needle_tpl=N, question=Q)
    return s


def test_train_needle_giam_loss_va_luu_checkpoint(model, fixed, tmp_path):
    out = tmp_path / "needle"
    r = train_needle(model, fixed, steps=120, lr=3e-3, lr_min=3e-4, warmup=10,
                     use_bf16=False, out_dir=out, save_interval=60, log_interval=60,
                     resume=False, verbose=False)
    assert r["steps_ran"] == 120 and r["first_loss"] and r["last_loss"]
    assert r["last_loss"] < r["first_loss"] * 0.7, (
        f"overfit 1 mẫu cố định mà loss không giảm: {r['first_loss']:.3f} -> {r['last_loss']:.3f}")
    assert (out / "latest.pt").exists() and (out / "train_log.jsonl").exists()
    # checkpoint phải nạp lại được bằng đúng hàm mà job 6 dùng
    m2, cfg2, payload = load_model(out / "latest.pt")
    assert cfg2.block_size == 128 and payload["step"] == 120
    assert payload["extra"]["finished"] is True


def test_train_needle_resume_dung_step(model, fixed, tmp_path):
    out = tmp_path / "needle2"
    train_needle(model, fixed, steps=20, lr=3e-3, warmup=5, use_bf16=False,
                 out_dir=out, save_interval=10, log_interval=10, resume=False, verbose=False)
    r2 = train_needle(model, fixed, steps=30, lr=3e-3, warmup=5, use_bf16=False,
                      out_dir=out, save_interval=10, log_interval=10, resume=True, verbose=False)
    assert r2["steps_ran"] == 10, "resume phải chạy tiếp 10 step, không chạy lại từ 0"
    assert r2["history"][0]["step"] == 20
    assert torch.load(out / "latest.pt", map_location="cpu", weights_only=False)["step"] == 30


def test_digit_mask_loai_token_space_khong_lam_me_ce(bpe, pool):
    """`dmask` chỉ phủ token nội dung của đáp án.

    Bằng chứng thật (ca 27/11, out/needle): mask đủ 13 vị trí cho ce=1.02 "trông như đã học",
    nhưng 6 vị trí chữ số thì CE = 1.93/2.28/2.29/2.24/2.33/2.23 ≈ ln(10)=2.3026 = may rủi;
    7 vị trí còn lại là space/dấu chấm có CE≈0.00 kéo trung bình xuống. Test này chốt rằng
    không token whitespace nào được tính vào digit_ce.
    """
    s = NeedleStream(bpe, pool, block=192, micro_batch=1, seed=1337, needle_tpl=N, question=Q)
    x, y, m, dm = s.next_batch(0, return_digits=True)
    assert int(dm.sum()) > 0, "phải có token chữ số nào đó được mask"
    assert int((dm & ~m).sum()) == 0, "dmask phải là tập con của mask đáp án"
    assert int(dm.sum()) <= int(m.sum())
    for t in dm[0].nonzero().flatten().tolist():
        tok_text = bpe.decode([int(y[0, t])])
        assert tok_text.strip(), f"token whitespace lọt vào digit_mask: {tok_text!r}"
    # 3 batch trả về tất định theo step
    a = s.next_batch(5, return_digits=True)
    b = s.next_batch(5, return_digits=True)
    assert torch.equal(a[0], b[0]) and torch.equal(a[3], b[3])


def test_stream_khong_du_boi_phai_loi(bpe, pool):
    with pytest.raises(ValueError, match="quá ngắn"):
        NeedleStream(bpe, pool, block=48, micro_batch=1, needle_tpl=N, question=Q)


# ----------------------------------------------------------- trộn LM (giữ PPL sau needle-FT)
import json as _json  # noqa: E402
import numpy as _np  # noqa: E402


@pytest.fixture()
def lm_dir(tmp_path, bpe):
    """Thư mục dữ liệu LM giả: train.bin toàn token 5, valid.bin toàn token 7 (để phát hiện đọc lầm)."""
    d = tmp_path / "lmdata"
    d.mkdir()
    _np.full(8192, 5, dtype=_np.uint16).tofile(d / "train.bin")
    _np.full(8192, 7, dtype=_np.uint16).tofile(d / "valid.bin")
    (d / "meta.json").write_text(_json.dumps({"vocab_size": bpe.vocab_size}), encoding="utf-8")
    return d


def _mixed(bpe, pool, lm_dir, ratio):
    from src.eval.needle_ft import MixedNeedleStream

    return MixedNeedleStream(bpe, pool, block=128, micro_batch=1, seed=1337,
                             lengths=(128,), depths=(0.5,), needle_tpl=N, question=Q,
                             lm_ratio=ratio, lm_data_dir=lm_dir)


def test_mixed_ratio_0_va_1_chot_loai_mau_deu(bpe, pool, lm_dir):
    for ratio, want in ((0.0, "needle"), (1.0, "lm")):
        s = _mixed(bpe, pool, lm_dir, ratio)
        kinds = {s.next_batch(i, return_digits=True)[4] for i in range(20)}
        assert kinds == {want}, f"lm_ratio={ratio} phải chỉ ra mẫu {want}, nhận {kinds}"


def test_mixed_batch_lm_mask_toan_bo_khong_co_digit(bpe, pool, lm_dir):
    x, y, m, dm, kind = _mixed(bpe, pool, lm_dir, 1.0).next_batch(0, return_digits=True)
    assert kind == "lm"
    assert x.shape == y.shape == m.shape == dm.shape
    assert bool(m.all()), "mẫu LM phải học MỌI vị trí, không mask riêng"
    assert int(dm.sum()) == 0, "mẫu LM không có token chữ số -> digit_ce phải rỗng"
    assert torch.equal(y[:, :-1], x[:, 1:]), "target của LM phải là x dịch 1 trái"


def test_mixed_lay_du_lu_tu_train_khong_bao_gio_doc_valid(bpe, pool, lm_dir):
    """valid.bin toàn token 7 — nếu stream trộn đọc lầm valid thì PPL eval sẽ bị leak."""
    s = _mixed(bpe, pool, lm_dir, 1.0)
    for i in range(8):
        x = s.next_batch(i)[0]
        assert (x != 7).all(), "mẫu LM đã đọc valid.bin (leak dữ liệu eval)"
        assert (x == 5).all()


def test_mixed_tat_dinh_theo_step(bpe, pool, lm_dir):
    a, b = _mixed(bpe, pool, lm_dir, 0.5), _mixed(bpe, pool, lm_dir, 0.5)
    for i in (0, 7, 33):
        ra, rb = a.next_batch(i, return_digits=True), b.next_batch(i, return_digits=True)
        assert ra[4] == rb[4] and torch.equal(ra[0], rb[0]), f"step {i} không tất định"


def test_train_needle_voi_mixed_stream_luu_du_loi(bpe, pool, lm_dir, model, tmp_path):
    s = _mixed(bpe, pool, lm_dir, 0.5)
    out = tmp_path / "needle_mix"
    r = train_needle(model, s, steps=24, lr=3e-3, lr_min=3e-4, warmup=4, use_bf16=False,
                     out_dir=out, save_interval=12, log_interval=24, resume=False, verbose=False)
    kinds = {h["kind"] for h in r["history"] if "kind" in h}
    assert kinds == {"needle", "lm"}, f"phải xuất hiện cả 2 loại mẫu, nhận {kinds}"
    assert r["n_lm"] + r["n_needle"] == 24
    assert (out / "latest.pt").exists()
    assert all(h["digit_ce"] is None for h in r["history"] if h.get("kind") == "lm"), (
        "digit_ce của mẫu LM phải là None chứ không phải 0.0 — 0.0 sẽ làm loãng số liệu")

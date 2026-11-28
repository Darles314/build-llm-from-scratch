"""Job 5 — Needle-FT (KE_HOACH §2: 18M token, ~5h).

Đây KHÔNG phải SFT/DPO đa dụng (đã cắt khỏi phạm vi). Đây là bước tinh chỉnh hẹp để model
học **hành vi truy xuất trong ngữ cảnh**: đưa một văn bản dài có chứa needle, hỏi, và dạy model
nói ra đúng needle. Vì vậy mất mát chỉ tính trên **token của câu trả lời** (`mask`), phần
haystack không bị phạt — nếu tính loss trên cả haystack thì model chỉ học lại phân bố tiếng
Anh và không cải thiện NIAH.

Mất mát/optimizer/lr-history theo đúng quy ước đã dùng ở job 1-3 (AdamW β(0.9,0.95), wd 0.1,
cosine + warmup, clip 1.0, seed 1337) và checkpoint ghi bằng `save_checkpoint` nên `src.cli
eval` nạp lại được ngay.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import torch

from src.eval.niah import NEEDLE, QUESTION, _num_phrase
from src.train.checkpoint import load_checkpoint, rng_state, save_checkpoint


class NeedleStream:
    """Phát (x, y, mask) tất định theo (seed, step). mask=1 chỉ ở token CÂU TRẢ LỜI.

    Cấu trúc một mẫu: {haystack có needle} + "\\n" + QUESTION + " " + answer + "."
    `answer_len` = số token câu trả lời (kèm dấu chấm cuối) -> mask phủ đúng đoạn cuối này.
    """

    def __init__(self, bpe, pool: list[str], block: int, micro_batch: int, seed: int = 1337,
                 lengths: tuple[int, ...] = (2048,), depths: tuple[float, ...] = (0.1, 0.3, 0.5,
                                                                                 0.7, 0.9),
                 needle_tpl: str = NEEDLE, question: str = QUESTION, pad_id: int = 0) -> None:
        self.bpe, self.pool, self.block, self.micro_batch = bpe, pool, block, micro_batch
        self.seed = seed
        self.lengths, self.depths = lengths, depths
        self.needle_tpl, self.question, self.pad_id = needle_tpl, question, pad_id
        if block < 64:
            raise ValueError(f"block {block} quá ngắn cho needle-FT")

    def _one(self, rng: random.Random) -> tuple[list[int], int, list[int]]:
        num = rng.randrange(100_000, 999_999)
        needle = self.needle_tpl.format(num=_num_phrase(num))
        length = min(int(rng.choice(self.lengths)), self.block)   # trộn độ dài: 512/1024/2048
        q_ids = self.bpe.encode("\n" + self.question + " ")
        ans_ids = self.bpe.encode(" " + _num_phrase(num) + ".")
        budget = length - len(q_ids) - len(ans_ids) - len(self.bpe.encode(" " + needle))
        if budget < 32:
            raise ValueError(f"length {length} (block {self.block}) không đủ chỗ cho needle+answer")
        sents, tok = [], 0
        while tok < budget:
            s = self.pool[rng.randrange(len(self.pool))]
            sents.append(s)
            tok += len(self.bpe.encode(" " + s))
        pos = max(0, min(len(sents), int(round(rng.choice(self.depths) * len(sents)))))
        sents.insert(pos, needle)
        # nén cho vừa độ dài (bỏ câu ở cuối, giữ needle)
        ctx = " ".join(sents)
        while (len(self.bpe.encode(ctx)) + len(q_ids) + len(ans_ids)) > length:
            if len(sents) <= 2:
                raise ValueError(f"không nén được mẫu vào length {length}")
            sents.pop() if pos < len(sents) - 1 else sents.pop(0)
            ctx = " ".join(sents)
        ids = self.bpe.encode(ctx) + q_ids + ans_ids
        return ids, len(ans_ids), ans_ids

    def next_batch(self, step: int, return_digits: bool = False):
        """(x, y, mask) — mask=True trên TOÀN bộ đáp án; (thêm dmask) nếu return_digits=True.

        `dmask` chỉ phủ các token CHỮ SỐ của đáp án (bỏ space + dấu chấm). Lý do: CE tính trên
        mask đầy đủ bị các token space (CE≈0.00) kéo trung bình xuống — số đo thật ở §10.11 cho
        thấy digit-CE ≈ 2.30 nat = ln(10) = may rủi, trong khi ce "đủ dùng" trên báo là 1.02.
        """
        rows, lens, digs = [], [], []
        for j in range(self.micro_batch):
            rng = random.Random(f"{self.seed}|{step}|{j}")
            ids, n_ans, ans_ids = self._one(rng)
            rows.append(ids)
            lens.append(n_ans)
            digs.append(ans_ids)
        width = min(self.block, max(len(r) for r in rows))
        x = torch.full((self.micro_batch, width), self.pad_id, dtype=torch.long)
        mask = torch.zeros((self.micro_batch, width), dtype=torch.bool)
        dmask = torch.zeros((self.micro_batch, width), dtype=torch.bool)
        for i, (ids, n_ans, ans_ids) in enumerate(zip(rows, lens, digs)):
            ids = ids[-width:]                      # cắt từ ĐẦU nếu dư (giữ câu trả lời)
            n_ans = min(n_ans, len(ids))
            x[i, :len(ids)] = torch.tensor(ids, dtype=torch.long)
            mask[i, len(ids) - n_ans: len(ids)] = True
            for k, tok in enumerate(ans_ids[-n_ans:]):
                if self.bpe.decode([int(tok)]).strip():
                    dmask[i, len(ids) - n_ans + k] = True
        y = torch.roll(x, shifts=-1, dims=1)
        # target là token kế tiếp; mask cũng dịch sang vị trí của token kế tiếp
        y_mask = torch.roll(mask, shifts=-1, dims=1)
        d_mask = torch.roll(dmask, shifts=-1, dims=1)
        y[:, -1] = self.pad_id
        y_mask[:, -1] = False
        d_mask[:, -1] = False
        return (x, y, y_mask, d_mask) if return_digits else (x, y, y_mask)


def masked_ce(logits: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """CE trung bình trên các vị trí mask=True. Không có vị trí nào -> trả về 0 (không NaN)."""
    v = mask.sum()
    if int(v) == 0:
        return logits.new_zeros(())
    ce = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]).float(), y.reshape(-1), reduction="none")
    return (ce * mask.reshape(-1).to(ce.dtype)).sum() / v


class MixedNeedleStream:
    """Xen kẽ mẫu needle (mask = token đáp án) và mẫu LM thường (mask = mọi token).

    Lý do thật (số đo 28/11, KE_HOACH §10.12): needle-FT THUẦN 15,000 mẫu đưa NIAH 0% -> 100%
    nhưng PPL chung tụt 3.2506 -> 6.6381 (+104%). Trộn LM để giữ PPL mà vẫn học truy xuất.

    Tất định theo (seed, step): cùng step luôn ra cùng loại mẫu + cùng nội dung, nên `--fresh`
    lẫn resume đều tái hiện được. LM lấy từ `train.bin` (valid.bin vẫn là held-out).
    """

    def __init__(self, bpe, pool: list[str], block: int, micro_batch: int, seed: int = 1337,
                 lengths: tuple[int, ...] = (512, 1024, 2048),
                 depths: tuple[float, ...] = (0.1, 0.3, 0.5, 0.7, 0.9),
                 needle_tpl: str = NEEDLE, question: str = QUESTION, pad_id: int = 0,
                 lm_ratio: float = 0.5, lm_data_dir: str | Path = "out/data/base512") -> None:
        self.needle = NeedleStream(bpe, pool, block, micro_batch, seed, lengths, depths,
                                   needle_tpl, question, pad_id)
        self.bpe, self.pad_id = bpe, pad_id
        self.block, self.micro_batch, self.seed = block, micro_batch, seed
        self.lengths, self.depths = tuple(lengths), tuple(depths)
        if not 0.0 <= lm_ratio <= 1.0:
            raise ValueError(f"lm_ratio phải ∈ [0,1], nhận {lm_ratio}")
        self.lm_ratio, self.lm_data_dir = float(lm_ratio), lm_data_dir
        self._lm: dict[int, object] = {}

    def _lm_stream(self, length: int):
        from src.data.streams import MemmapStream

        if length not in self._lm:
            self._lm[length] = MemmapStream(self.lm_data_dir, length, self.micro_batch,
                                            self.seed, "cpu", "train")
        return self._lm[length]

    def _is_lm(self, step: int) -> bool:
        if self.lm_ratio == 0.0:
            return False
        return random.Random(f"{self.seed}|kind|{step}").random() < self.lm_ratio

    def next_batch(self, step: int, return_digits: bool = False):
        """(x, y, mask, dmask, kind) — kind ∈ {"needle","lm"}.

        `dmask` luôn = 0 với mẫu LM (không có "chữ số" để đo), nên digit_ce chỉ có nghĩa ở
        batch needle. `mask` của mẫu LM phủ mọi vị trí vì `MemmapStream` phát (x, y) liền mạch.
        """
        if self._is_lm(step):
            length = min(random.Random(f"{self.seed}|len|{step}").choice(self.lengths), self.block)
            x, y = self._lm_stream(length).next_batch(step)
            mask = torch.ones_like(x, dtype=torch.bool)
            dmask = torch.zeros_like(mask)
            out = (x, y, mask, dmask, "lm")
        else:
            x, y, m, dm = self.needle.next_batch(step, return_digits=True)
            out = (x, y, m, dm, "needle")
        if not return_digits:
            return out[:3]
        return out


def train_needle(model, stream, steps: int, lr: float = 1e-4,
                 lr_min: float = 1e-5, warmup: int = 100, weight_decay: float = 0.1,
                 grad_clip: float = 1.0, seed: int = 1337, use_bf16: bool = True,
                 out_dir: str | Path = "out/needle", job: str = "needle",
                 save_interval: int = 200, log_interval: int = 25,
                 resume: bool = True, verbose: bool = True,
                 eval_every: int = 0, probe_eval=None) -> dict:
    """Vòng train nhỏ gọn cho job 5 (tự resume từ `out_dir/latest.pt`).

    `probe_eval(step) -> dict` (tùy chọn) được gọi mỗi `eval_every` step để in số ĐANG CHẠY ra
    ngoài train loss — vd {"ppl_valid": ..., "niah_acc": ...}. Đây là chỗ duy nhất cho thấy
    đánh đổi PPL ↔ NIAH trong lúc train, không phải đợi tới job 6.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dev = next(model.parameters()).device
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95),
                            weight_decay=weight_decay)
    start, history = 0, []
    ck = out / "latest.pt"
    if resume and ck.exists():
        payload = load_checkpoint(ck, model, opt)
        start = int(payload["step"])
        if verbose:
            print(f"[needle] resume từ step {start}", flush=True)

    def lr_at(s: int) -> float:
        if s < warmup:
            return lr * (s + 1) / max(1, warmup)
        p = (s - warmup) / max(1, steps - warmup)
        return lr_min + 0.5 * (lr - lr_min) * (1 + math.cos(math.pi * min(1.0, p)))

    def dump() -> None:
        with (out / "train_log.jsonl").open("w", encoding="utf-8") as f:
            for h in history:
                f.write(json.dumps(h, ensure_ascii=False) + "\n")

    model.train()
    first = last = last_digit = last_lm = None
    n_lm = n_needle = 0
    for s in range(start, steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(s)
        batch = stream.next_batch(s, return_digits=True)
        x, y, m, dm = batch[:4]
        kind = batch[4] if len(batch) > 4 else "needle"
        x, y, m, dm = x.to(dev), y.to(dev), m.to(dev), dm.to(dev)
        if use_bf16 and dev.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits, _, _ = model(x)
                loss = masked_ce(logits, y, m)
                digit_loss = masked_ce(logits, y, dm)
        else:
            logits, _, _ = model(x)
            loss = masked_ce(logits, y, m)
            digit_loss = masked_ce(logits, y, dm)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        opt.step()
        val = float(loss.detach())
        dval = float(digit_loss.detach())
        first = val if first is None else first
        last = val
        if kind == "lm":
            n_lm += 1
            last_lm = val
        else:
            n_needle += 1
            last_digit = dval
        history.append({"step": s, "kind": kind, "ce": round(val, 4),
                        "digit_ce": (round(dval, 4) if kind == "needle" else None),
                        "lr": round(lr_at(s), 8), "n_masked_tokens": int(m.sum())})
        if verbose and (s % log_interval == 0 or s == steps - 1):
            extra = (f"digit_ce={dval:.4f} (ngẫu nhiên=2.3026)" if kind == "needle"
                     else "mẫu LM (giữ PPL)")
            print(f"[needle] step {s:>6} {kind:>6} ce={val:.4f} {extra} lr={lr_at(s):.2e}",
                  flush=True)
        if eval_every and probe_eval is not None and (s + 1) % eval_every == 0:
            model.eval()
            with torch.no_grad():
                ev = {"step": s + 1, **probe_eval(s)}
            model.train()
            history.append(ev)
            print("[needle] " + json.dumps(ev, ensure_ascii=False), flush=True)
            dump()
        if (s + 1) % save_interval == 0 or s == steps - 1:
            save_checkpoint(ck, model, opt, s + 1,
                            extra={"model_config": model.cfg.to_dict(), "job": job,
                                   "finished": s + 1 >= steps})
            dump()
    model.eval()
    return {"steps_ran": steps - start, "first_loss": first, "last_loss": last,
            "last_digit_loss": last_digit, "last_lm_loss": last_lm,
            "n_lm": n_lm, "n_needle": n_needle, "history": history}

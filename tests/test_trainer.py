"""Đường train thật (Trainer + checkpoint + resume) chạy trên CPU, 6 bước tiny.

Mục đích: bảo vệ [N4] và job 1 khỏi hỏng hóc ở vòng train/checkpoint. Đây là UNIT TEST
mất vài giây, không phải "train trên CPU" theo nghĩa cấm ở AGENTS.md (cấm chạy JOB trên CPU).
"""

from __future__ import annotations

import math
import shutil

import torch

from src.data.streams import SynthStream
from src.model.transformer import CausalLM
from src.train.config import TrainConfig
from src.train.trainer import Trainer


def _cfg(tmp_path, steps=6):
    return TrainConfig(lr=3e-4, lr_min=3e-5, warmup_steps=2, max_steps=steps,
                       micro_batch=4, grad_accum=2, weight_decay=0.1, grad_clip=1.0,
                       log_interval=1, eval_interval=steps, eval_batches=1, seed=1337,
                       block_size=32, use_bf16=False, out_dir=str(tmp_path / "job"), job="t")


def test_trainer_lam_loss_giam_va_lam_checkpoint(tmp_path, tiny_cfg):
    torch.manual_seed(1337)
    model = CausalLM(tiny_cfg)
    tcfg = _cfg(tmp_path)
    stream = SynthStream(tiny_cfg.vocab_size, 32, tcfg.micro_batch, tcfg.seed, "cpu")
    ev = SynthStream(tiny_cfg.vocab_size, 32, 1, tcfg.seed, "cpu")
    tr = Trainer(model, tcfg, stream, ev, torch.device("cpu"), tcfg.out_dir, "t")
    s = tr.train()

    print(f"\n[trainer] first={s.first_loss:.4f} last={s.last_loss:.4f} "
          f"min={s.min_loss:.4f} nan={s.nan_steps} steps={s.steps_ran}")
    assert s.steps_ran == 6 and s.nan_steps == 0
    assert s.last_loss < s.first_loss, "loss phải giảm sau 6 bước"
    assert (tmp_path / "job" / "latest.pt").exists(), "phải có out/<job>/latest.pt"
    assert (tmp_path / "job" / "best.pt").exists(), "phải có best.pt sau lần EVAL"
    assert (tmp_path / "job" / "train_log.jsonl").exists()
    assert tr.model_cfg["d_model"] == tiny_cfg.d_model, "checkpoint phải kèm model_config"


def test_trainer_tu_resume_dung_step(tmp_path, tiny_cfg):
    torch.manual_seed(1337)
    tcfg = _cfg(tmp_path, steps=4)
    model = CausalLM(tiny_cfg)
    stream = SynthStream(tiny_cfg.vocab_size, 32, tcfg.micro_batch, tcfg.seed, "cpu")
    ev = SynthStream(tiny_cfg.vocab_size, 32, 1, tcfg.seed, "cpu")
    Trainer(model, tcfg, stream, ev, torch.device("cpu"), tcfg.out_dir, "t").train()

    # "phiên mới": dựng lại model + Trainer rồi gọi train() — phải tự tiếp tục từ step 4
    torch.manual_seed(999)  # cố ý seed khác: resume phải nạp lại rng từ checkpoint
    m2 = CausalLM(tiny_cfg)
    tcfg2 = _cfg(tmp_path, steps=8)
    tr2 = Trainer(m2, tcfg2, stream, ev, torch.device("cpu"), tcfg.out_dir, "t")
    s2 = tr2.train()
    print(f"[resume] phase2 steps_ran={s2.steps_ran} (kỳ vọng 4)")
    assert s2.steps_ran == 4, "phase 2 phải chạy đúng 4 bước còn lại, không chạy lại từ 0"
    assert s2.first_loss == s2.first_loss, "không NaN sau resume"

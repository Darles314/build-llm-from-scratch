"""Vòng train chung cho job 1/2/3 + smoke [N4].

Chiến lược precision (ghi chú KE_HOACH §10): **master weight fp32 + autocast bf16**.
Lý do: bf16 chỉ có 8 bit mantissa, nếu để trọng số bf16 thì bước cập nhật AdamW
(~1e-4) bị làm tròn mất -> loss không giảm. Kế hoạch ghi "bf16" là chỉ chế độ tính
toán (activation/matmul), không phải bf16-trọng-số. VRAM vẫn nằm trong dự tính §2.1.
"""

from __future__ import annotations

import json
import math
import time
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F

from src.train.checkpoint import load_checkpoint, save_checkpoint


@dataclass
class TrainSummary:
    steps_ran: int = 0          # số step chạy RIÊNG trong lần này (sau resume)
    final_step: int = 0         # step TOÀN CỤC khi dừng — con số phải dùng trong báo cáo
    first_loss: float = float("nan")
    last_loss: float = float("nan")
    min_loss: float = float("inf")
    max_loss: float = float("nan")
    nan_steps: int = 0
    skipped_steps: int = 0
    best_val_loss: float | None = None
    best_val_ppl: float | None = None
    tokens_per_sec: float = 0.0
    peak_vram_mib: float = 0.0
    router_entropy_first: float | None = None
    router_entropy_last: float | None = None
    expert_load_last: list[float] = field(default_factory=list)
    history: list[dict] = field(default_factory=list)


def build_optimizer(model: torch.nn.Module, lr, beta1, beta2, weight_decay):
    """AdamW β(0.9,0.95), wd 0.1; KHÔNG đặt weight decay lên norm/bias/embedding."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or "embed" in name or "lm_head" in name:
            no_decay.append(p)
        else:
            decay.append(p)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=lr, betas=(beta1, beta2), eps=1e-8,
    )


def lr_at(step: int, cfg) -> float:
    """Cosine từ lr -> lr_min, warmup tuyến tính `warmup_steps` bước."""
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / max(1, cfg.warmup_steps)
    prog = (step - cfg.warmup_steps) / max(1, cfg.max_steps - cfg.warmup_steps)
    prog = min(1.0, prog)
    return cfg.lr_min + 0.5 * (cfg.lr - cfg.lr_min) * (1 + math.cos(math.pi * prog))


def break_router_symmetry(model: torch.nn.Module, seed: int = 1337, std: float = 0.02) -> int:
    """Phá đối xứng router SAU dense_copy (router=0 làm mọi expert giống hệt nhau).

    Không có bước này thì router luôn đồng đều, top-k luôn chọn expert 0,1 và
    expert 2,3 chết vĩnh viễn -> không có ý nghĩa "định tuyến" để báo cáo.
    """
    g = torch.Generator(device="cpu").manual_seed(seed)
    n = 0
    for name, p in model.named_parameters():
        if ".router.gate.weight" in name:
            noise = torch.randn(p.shape, generator=g).to(p.device, p.dtype) * std
            with torch.no_grad():
                p.add_(noise)
            n += 1
    return n


class Trainer:
    def __init__(self, model, tcfg, stream, eval_stream, device, out_dir, job: str,
                 init_from: str | None = None, moe_init: str | None = None) -> None:
        self.model = model
        self.tcfg = tcfg
        self.stream = stream
        self.eval_stream = eval_stream
        self.device = device
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.job = job
        self.init_from = init_from
        self.moe_init = moe_init
        self.model_cfg = model.cfg.to_dict()   # ghi vào checkpoint để job 2/3 đọc lại được
        self.opt = build_optimizer(model, tcfg.lr, tcfg.beta1, tcfg.beta2, tcfg.weight_decay)
        self.log_path = self.out / "train_log.jsonl"

    def _extra(self, **kw) -> dict:
        base = {"job": self.job, "model_config": self.model_cfg,
                "init_from": self.init_from, "moe_init": self.moe_init}
        base.update(kw)
        return base

    # ------------------------------------------------------------------ helpers
    def _autocast(self):
        if self.tcfg.use_bf16 and self.device.type == "cuda":
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        return nullcontext()  # CPU / fp32: không autocast

    def _step_loss(self, x, y):
        with self._autocast():
            logits, aux, metrics = self.model(x)
            ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), y.reshape(-1))
            loss = ce + aux
        return loss, float(ce.detach()), float(aux.detach()), metrics

    # -------------------------------------------------------------------- eval
    @torch.no_grad()
    def evaluate(self, n_batches: int) -> float:
        self.model.eval()
        tot, n = 0.0, 0
        for i in range(n_batches):
            x, y = self.eval_stream.eval_batch(i)
            loss, ce, _, _ = self._step_loss(x, y)
            tot += ce * y.shape[0] * y.shape[1]
            n += y.shape[0] * y.shape[1]
        self.model.train()
        return tot / max(1, n)

    # -------------------------------------------------------------------- train
    def train(self, max_steps: int | None = None, resume: bool = True,
              verbose: bool = True) -> TrainSummary:
        tcfg = self.tcfg
        total_steps = min(max_steps or tcfg.max_steps, tcfg.max_steps)
        latest = self.out / "latest.pt"
        start = 0
        if resume and latest.exists():
            payload = load_checkpoint(latest, self.model, self.opt)
            start = int(payload["step"])
            pos = payload.get("extra", {}).get("data_pos")
            if pos is not None and hasattr(self.stream, "set_position"):
                self.stream.set_position(pos)
            print(f"[resume] {self.job}: tiếp tục từ step {start}", flush=True)

        self.model.train()
        s = TrainSummary()
        if torch.cuda.is_available() and self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        t0 = time.time()
        tokens = 0
        running = 0.0
        last_ce = float("nan")
        for step in range(start, total_steps):
            self.opt.zero_grad(set_to_none=True)
            micro_ce, micro_aux, metrics = 0.0, 0.0, {}
            for _ in range(tcfg.grad_accum):
                x, y = self.stream.next_batch(step)
                loss, ce, aux, metrics = self._step_loss(x, y)
                (loss / tcfg.grad_accum).backward()
                micro_ce += ce / tcfg.grad_accum
                micro_aux += aux / tcfg.grad_accum
                tokens += x.numel()

            if not math.isfinite(micro_ce):
                s.nan_steps += 1
                self.opt.zero_grad(set_to_none=True)
                continue

            if tcfg.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), tcfg.grad_clip)
            for g in self.opt.param_groups:
                g["lr"] = lr_at(step, tcfg)
            self.opt.step()
            last_ce = micro_ce
            running += micro_ce
            s.min_loss = min(s.min_loss, micro_ce)
            s.max_loss = micro_ce
            if math.isnan(s.first_loss):
                s.first_loss = micro_ce

            if step % tcfg.log_interval == 0 or step == total_steps - 1:
                avg = running / max(1, (step - start + 1))
                tps = tokens / max(1e-6, time.time() - t0)
                rec = {"step": step, "t": round(time.time(), 3), "ce": round(micro_ce, 4),
                       "aux": round(micro_aux, 5), "avg_ce": round(avg, 4),
                       "lr": round(self.opt.param_groups[0]["lr"], 8),
                       "tok_per_s": int(tps)}
                if metrics.get("n_moe_layers"):
                    rec["router_entropy"] = round(metrics["router_entropy"], 4)
                    rec["expert_load"] = [round(v, 3) for v in metrics["expert_load"]]
                    if s.router_entropy_first is None:
                        s.router_entropy_first = metrics["router_entropy"]
                    s.router_entropy_last = metrics["router_entropy"]
                    s.expert_load_last = [float(v) for v in metrics["expert_load"]]
                tps_k = tps / 1000
                sec_per_step = tcfg.micro_batch * tcfg.grad_accum * tcfg.block_size / max(tps, 1e-9)
                print(f"[{self.job}] step {step:6d} ce={micro_ce:.4f} aux={micro_aux:.5f} "
                      f"avg={avg:.4f} lr={rec['lr']:.2e} "
                      f"tok/s={int(tps)} ({tps_k:.1f}k) s/step={sec_per_step:.3f}"
                      + (f" ent={rec.get('router_entropy')}" if "router_entropy" in rec else ""),
                      flush=True)
                s.history.append(rec)
                with self.log_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")

            if tcfg.eval_interval and (step + 1) % tcfg.eval_interval == 0:
                val = self.evaluate(tcfg.eval_batches)
                ppl = math.exp(val)
                print(f"[{self.job}]   EVAL step {step + 1} val_ce={val:.4f} ppl={ppl:.2f}",
                      flush=True)
                if s.best_val_loss is None or val < s.best_val_loss:
                    s.best_val_loss, s.best_val_ppl = val, ppl
                    save_checkpoint(self.out / "best.pt", self.model, self.opt, step + 1,
                                    self._extra(val_ce=val, val_ppl=ppl))

            if tcfg.save_interval and (step + 1) % tcfg.save_interval == 0:
                pos = getattr(self.stream, "_pos", None)
                save_checkpoint(latest, self.model, self.opt, step + 1,
                                self._extra(data_pos=pos))
                print(f"[{self.job}]   saved {latest}", flush=True)

        # checkpoint cuối (kể cả khi không tới ngưỡng save_interval) — để resume được
        save_checkpoint(latest, self.model, self.opt, total_steps,
                        self._extra(finished=total_steps >= tcfg.max_steps))
        s.steps_ran = total_steps - start
        s.final_step = total_steps
        s.last_loss = last_ce
        if torch.cuda.is_available() and self.device.type == "cuda":
            s.peak_vram_mib = torch.cuda.max_memory_allocated() / 2**20
        s.tokens_per_sec = tokens / max(1e-6, time.time() - t0)
        return s

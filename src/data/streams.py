"""Các nguồn token cho train/eval.

  * `SynthStream` — token ngẫu nhiên tất định theo (seed, step): đủ cho smoke [N4]
    và test gate G1, không phụ thuộc network.
  * `MemmapStream` — đọc file `.bin` (uint16) do `src/data/lm.py` sinh ra từ TinyStories,
    dùng cho job 1/2/3.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch


class SynthStream:
    """Mỗi step một batch (B, block) id + (B, block) target, tất định theo (seed, step).

    Hai chế độ:
      * mode="repeat" (MẶC ĐỊNH, cho smoke [N4]): phát ra một vòng token ngắn lặp lại
        (dài đúng `block`), mỗi step xoay một vị trí. Dữ liệu này **học được** (mất mát
        phải giảm về gần 0) -> dùng để chứng minh vòng train + backward + optimizer thật
        sự học, đúng yêu cầu §0 "[N4] loss giảm, không NaN bf16".
        Nói rõ: đây KHÔNG phải phép đo chất lượng dữ liệu.
      * mode="uniform": token ngẫu nhiên đều, mất mát tiệm cận ln(vocab) và KHÔNG giảm —
        chỉ dùng để đo throughput/VRAM (cùng hình dạng tensor).
    """

    def __init__(self, vocab_size: int, block: int, micro_batch: int, seed: int = 1337,
                 device: str | torch.device = "cpu", n_eval: int = 20,
                 mode: str = "repeat") -> None:
        if mode not in ("repeat", "uniform"):
            raise ValueError(f"mode={mode} (phải là repeat|uniform)")
        self.vocab_size = vocab_size
        self.block = block
        self.micro_batch = micro_batch
        self.seed = seed
        self.device = torch.device(device)
        self.n_eval = n_eval
        self.mode = mode
        g = torch.Generator().manual_seed(seed)
        self._base = torch.randint(0, vocab_size, (block,), generator=g, dtype=torch.long)

    def _batch(self, step: int, train: bool) -> tuple[torch.Tensor, torch.Tensor]:
        if self.mode == "uniform":
            g = torch.Generator(device="cpu").manual_seed(
                self.seed + (0 if train else 999_983) + step)
            ids = torch.randint(0, self.vocab_size, (self.micro_batch, self.block + 1),
                                generator=g, dtype=torch.long)
        else:
            # KHÔNG xoay theo step: nếu xoay thì ánh xạ vị-trí -> token-thay-đổi đổi mỗi bước,
            # 2 lớp nhỏ không học nổi và "loss giảm" sẽ vô nghĩa. Ở đây dùng một mẫu cyclic
            # cố định (overfit-smoke) để đo đúng thứ cần đo: vòng train có học được không.
            seq = self._base                                     # một vòng token cố định
            ids = seq.unsqueeze(0).repeat(self.micro_batch, 1)
            ids = torch.cat([ids, ids[:, :1]], dim=1)            # target = token kế (cuối vòng)
        x, y = ids[:, :-1], ids[:, 1:]
        return x.to(self.device), y.to(self.device)

    def next_batch(self, step: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self._batch(step, train=True)

    def eval_batch(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self._batch(i, train=False)

    @property
    def total_tokens(self) -> int:
        return self.micro_batch * self.block


class MemmapStream:
    """Đọc `out/data/<name>/train.bin` (uint16) + `meta.json`."""

    def __init__(self, data_dir: str | Path, block: int, micro_batch: int,
                 seed: int = 1337, device: str | torch.device = "cpu", split: str = "train",
                 shuffle_buffer: int = 0) -> None:
        self.data_dir = Path(data_dir)
        meta = json.loads((self.data_dir / "meta.json").read_text(encoding="utf-8"))
        self.meta = meta
        self.block = block
        self.micro_batch = micro_batch
        self.seed = seed
        self.device = torch.device(device)
        self.split = split
        self.arr = np.memmap(self.data_dir / f"{split}.bin", dtype=np.uint16, mode="r")
        self.n_tokens = len(self.arr)
        self.n_chunks = max(1, (self.n_tokens - 1) // block)
        self._order = None
        self._pos = 0

    def set_position(self, pos: int) -> None:
        self._pos = int(pos) % self.n_chunks
        self._order = None

    def _chunk_ids(self, step: int, train: bool) -> np.ndarray:
        if train:
            g = np.random.default_rng(self.seed + step)
            return g.integers(0, self.n_chunks, size=self.micro_batch)
        idx = (np.arange(self.micro_batch) + step * self.micro_batch) % self.n_chunks
        return idx

    def next_batch(self, step: int) -> tuple[torch.Tensor, torch.Tensor]:
        idx = self._chunk_ids(step, train=True)
        return self._gather(idx)

    def eval_batch(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        idx = self._chunk_ids(i, train=False)
        return self._gather(idx)

    def _gather(self, idx: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        starts = idx.astype(np.int64) * self.block
        batch = np.stack([self.arr[s : s + self.block + 1].astype(np.int64) for s in starts])
        x = torch.from_numpy(batch[:, :-1]).to(self.device)
        y = torch.from_numpy(batch[:, 1:]).to(self.device)
        return x, y

    @property
    def total_tokens(self) -> int:
        return self.n_tokens

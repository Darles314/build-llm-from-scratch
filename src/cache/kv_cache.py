"""KV cache tự viết cho decode từng token (kế hoạch §4.2 — bảng profiling KV).

API đã chốt ở KE_HOACH §3:
    KVCache(n_layers, n_kv_head, head_dim, capacity, batch, dtype)
    .append(layer, k, v) ; .keys(layer) ; .values(layer) ; .past

Thiết kế:
  * Cấp phát sẵn theo `capacity` (số vị trí tối đa) -> VRAM của cache ĐO được đúng,
    không có bước nhảy của allocator khi sinh từng token.
  * Mỗi layer một buffer (B, n_kv_head, capacity, head_dim). `append` ghi vào
    [past : past+T]; `keys/values` trả về lát cắt chưa pad.
  * GQA: cache chỉ giữ `n_kv_head` (4) chứ không phải `n_head` (8) -> 12 KB/token,
    đúng cột so sánh GQA vs MHA ở bảng 2.
"""

from __future__ import annotations

import torch


class KVCache:
    def __init__(
        self,
        n_layers: int,
        n_kv_head: int,
        head_dim: int,
        capacity: int,
        batch: int,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
    ) -> None:
        if capacity <= 0 or batch <= 0:
            raise ValueError(f"capacity/batch phải > 0 (nhận {capacity}/{batch})")
        self.n_layers = n_layers
        self.n_kv_head = n_kv_head
        self.head_dim = head_dim
        self.capacity = int(capacity)
        self.batch = int(batch)
        self.dtype = dtype
        self.device = torch.device(device) if device is not None else None
        self._k: dict[int, torch.Tensor] = {}
        self._v: dict[int, torch.Tensor] = {}
        self._length: dict[int, int] = {}

    # ------------------------------------------------------------------ state
    @property
    def past(self) -> int:
        """Số vị trí đã cache (các layer phải bằng nhau — kiểm ở `append`)."""
        if not self._length:
            return 0
        lens = set(self._length.values())
        if len(lens) > 1:
            raise RuntimeError(f"KV cache lệch độ dài giữa các layer: {sorted(lens)}")
        return next(iter(lens))

    @property
    def empty(self) -> bool:
        return self.past == 0

    def reset(self) -> None:
        self._k.clear()
        self._v.clear()
        self._length.clear()

    # --------------------------------------------------------------- allocation
    def _alloc(self, layer: int, k: torch.Tensor) -> None:
        shape = (self.batch, self.n_kv_head, self.capacity, self.head_dim)
        dev = k.device
        self.device = dev
        self.dtype = k.dtype
        self._k[layer] = torch.zeros(shape, dtype=k.dtype, device=dev)
        self._v[layer] = torch.zeros(shape, dtype=k.dtype, device=dev)
        self._length[layer] = 0

    # ------------------------------------------------------------------ append
    def append(self, layer: int, k: torch.Tensor, v: torch.Tensor) -> None:
        """k, v: (B, n_kv_head, T, head_dim) — T là số token vừa tính ở bước này."""
        if k.shape != v.shape:
            raise ValueError(f"k {tuple(k.shape)} != v {tuple(v.shape)}")
        if k.dim() != 4:
            raise ValueError(f"k phải có dạng (B, H, T, D), nhận {tuple(k.shape)}")
        b, h, t, d = k.shape
        if (b, h, d) != (self.batch, self.n_kv_head, self.head_dim):
            raise ValueError(
                f"KV cache hình dạng {self.batch}/{self.n_kv_head}/{self.head_dim}, "
                f"nhận {b}/{h}/{d}"
            )
        if layer not in self._k:
            self._alloc(layer, k)
        start = self._length[layer]
        if start + t > self.capacity:
            raise ValueError(
                f"KV cache tràn: capacity={self.capacity}, đã có {start}, thêm {t} token"
            )
        self._k[layer][:, :, start : start + t].copy_(k)
        self._v[layer][:, :, start : start + t].copy_(v)
        self._length[layer] = start + t

    # -------------------------------------------------------------------- read
    def keys(self, layer: int) -> torch.Tensor:
        """(B, n_kv_head, past, head_dim) — lát cắt thật, không chứa phần pad."""
        if layer not in self._k:
            raise KeyError(f"layer {layer} chưa có KV trong cache")
        return self._k[layer][:, :, : self._length[layer]]

    def values(self, layer: int) -> torch.Tensor:
        if layer not in self._v:
            raise KeyError(f"layer {layer} chưa có KV trong cache")
        return self._v[layer][:, :, : self._length[layer]]

    # -------------------------------------------------------------- đo VRAM/cache
    def memory_bytes(self) -> int:
        """2 (K,V) x batch x n_layer x n_kv_head x capacity x head_dim x dtype_bytes.

        Phải có `batch`: `_alloc` dựng tensor shape (batch, n_kv_head, capacity, head_dim), nên
        bỏ batch sẽ nói dối về VRAM thật. Bug này từng khiến bảng 2 in `kv_mb` của batch 8 bằng
        hệt batch 1 (24 MB thay vì 192 MB @ L=2048) và làm dự đoán "≈201 MB @ L=2048, B=8" ở
        §4 in ra SAI.
        """
        itemsize = torch.empty((), dtype=self.dtype).element_size()
        return (2 * self.batch * self.n_layers * self.n_kv_head * self.capacity
                * self.head_dim * itemsize)

    def __repr__(self) -> str:  # tiện in khi profiling
        return (
            f"KVCache(layers={self.n_layers}, kv_head={self.n_kv_head}, head_dim={self.head_dim}, "
            f"capacity={self.capacity}, batch={self.batch}, past={self.past}, "
            f"MB={self.memory_bytes() / 2**20:.1f})"
        )

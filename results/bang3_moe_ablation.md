# Bảng 3 — Dense vs MoE (4 biến thể), số trích tự động


**Hàng `moe4-densemode` lưu ý:** `moe_mode=dense` chạy cả 4 expert nên active = total và compute-ratio = 3.172 (log cũ in ra 63.2M/1.724 do bug bỏ qua `moe_mode` — đã sửa, xem `tools/make_report_tables.py`).

| biến thể | ghi chú | params tổng | params active | compute-ratio | val PPL @9000 | best PPL | tok/s | VRAM train (MiB) | router entropy | load/expert |
|---|---|---|---|---|---|---|---|---|---|---|
| dense (nền) | job 1 — 1 SwiGLU/token | 38,418,432 | 38,418,432 | 1.000 | 3.73 | 3.20 | 27,800 | 1685 | — | — |
| MoE4 dense-init (chính) | top-2, aux=0.01 | 112,760,832 | 63,215,616 | 1.724 | 3.05 | 3.05 | 26,983 | 3418 | 1.3169 | [0.50, 0.51, 0.49, 0.51] |
| MoE4 random-init | expert khởi tạo ngẫu nhiên | 112,760,832 | 63,215,616 | 1.724 | 3.19 | 3.19 | 26,787 | 3415 | 1.2084 | [0.50, 0.49, 0.50, 0.50] |
| MoE4 aux=0 | bỏ load-balancing loss | 112,760,832 | 63,215,616 | 1.724 | 3.05 | 3.05 | 26,438 | 3413 | 1.0525 | [0.35, 0.51, 0.65, 0.49] |
| MoE4 moe_mode=dense | bật CẢ 4 expert mỗi token | 112,760,832 | 112,760,832 | 3.172 | 3.05 | 3.05 | 23,564 | 4055 | 1.3490 | [0.25, 0.25, 0.25, 0.25] |

Nguồn số: out/*/run.log (dòng EVAL + model: + peak_vram); out/*/train_log.jsonl; out/eval/*/bang4_ppl.md; out/eval/*/bang4_niah_*.jsonl

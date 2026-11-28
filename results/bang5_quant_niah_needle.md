# Bảng 5 (bổ sung) — Độ giữ NIAH sau lượng hóa

Đo trên **`out/needle/latest.pt`** — model duy nhất có NIAH > 0% (các model khác 0/15 nên đo trên chúng vô nghĩa). 5 probe @depth 0.5, block 2048, greedy `max_new=24`, device CPU/fp32 (GPU đang bận; phép so sánh none↔quant là nội bộ cùng một run).

| chế độ | NIAH @2048 (model needle) |
|---|---|
| none | **5/5** |
| int8_dynamic | **5/5** |
| int8_static | **5/5** |
| fp8_static | **5/5** |

⇒ Lượng hóa **không làm mất khả năng truy xuất needle** ở quy mô này (5/5 cho cả 4 chế độ). Nguồn: `tools/quant_niah_needle.py` → `out/quant_niah_needle.json`.

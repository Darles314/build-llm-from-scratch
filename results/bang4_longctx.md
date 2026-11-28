# Bảng 4 — Long-context: PPL theo length + NIAH 300 probe, số trích tự động

| model | PPL@512 | PPL@1024 | PPL@2048 | NIAH 300 probe |
|---|---|---|---|---|
| dense 512 + linear-interp, không FT | 16.34 | 16.95 | 17.28 | 0/300 |
| dense 2048 linear-interp, không FT | 2.99 | 2.83 | 2.81 | 0/300 |
| dense 2048 + needle-FT (trộn 50% LM) | 3.06 | 2.88 | 2.86 | 300/300 |
| dense 2048 + needle-FT thuần | 5.35 | 5.47 | 5.62 | 300/300 |

Nguồn số: out/*/run.log (dòng EVAL + model: + peak_vram); out/*/train_log.jsonl; out/eval/*/bang4_ppl.md; out/eval/*/bang4_niah_*.jsonl

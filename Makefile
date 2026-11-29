# Makefile — tương đương 1-1 các lệnh thô ở KE_HOACH §3.
# Máy nhà chạy Linux ở đây; nếu thiếu `make` trên Windows thì dùng cột phải của §3.
# Trên Windows: PY=.venv/Scripts/python.exe  (truyền qua môi trường hoặc sửa dòng dưới)
PY ?= .venv/bin/python
CLI = $(PY) -m src.cli

# Checkpoint mặc định cho job 5/6 + demo — override được: `make eval CKPT=out/moe4/best.pt`
CKPT      ?= out/longctx-linear/best.pt
CKPT2048  ?= out/longctx-linear/best.pt
NEEDLE_STEPS ?= 15000   # job 5 thật chạy 15,000 mẫu (1100 là giá trị smoke cũ)
DEMO_CKPT ?= out/needle/latest.pt

.PHONY: venv test smoke dataset pretrain moe4 longctx-linear longctx-base needle eval eval-all demo

venv:
	$(PY) -m pip install torch --index-url https://download.pytorch.org/whl/cu128
	$(PY) -m pip install -r requirements.txt

# [N3] test CPU trước khi động vào GPU (AGENTS.md §Quy trình.2)
test:
	$(PY) -m pytest -q

# [N4] smoke 200 step trên GPU
smoke:
	$(CLI) smoke --steps 200

dataset:
	$(CLI) dataset --config configs/base512.yaml

pretrain:            ## job 1 — dense block 512, 300M token
	$(CLI) train --config configs/base512.yaml --job base512

moe4:                ## job 2 — MoE4 dense-init từ out/base512/best.pt
	$(CLI) train --config configs/moe4.yaml --job moe4

longctx-linear:      ## job 3 — tiếp train 512 -> 2048 (Position Interpolation)
	$(CLI) train --config configs/longctx2048.yaml --job longctx-linear

longctx-base:        ## job 4 (ablation, cắt được) — base-frequency scaling
	$(CLI) train --config configs/longctx2048.yaml --job longctx-base --override model.rope_scaling=base

needle:              ## job 5 — Needle-FT từ checkpoint 2048 (job 3)
	$(CLI) needle --ckpt $(CKPT2048) --steps $(NEEDLE_STEPS)

eval:                ## job 6 — profiling + PPL + quant + NIAH trên MỘT checkpoint
	$(CLI) eval --ckpt $(CKPT) --gqa

eval-all:            ## job 6 trên cả 3 checkpoint -> đủ số cho bảng 2/4/5/6 (7 bước)
	./scripts/eval_all.sh

ablate-moe:          ## bảng 3 — 3 biến thể MoE4 còn thiếu (~4.8 h GPU, tự resume)
	./scripts/ablate_moe.sh

cases:               ## bảng 6 — error analysis có nhãn (CPU, đọc log NIAH đã đo)
	$(CLI) cases

demo:                ## demo Gradio: sinh văn bản + NIAH + nút KV cache + panel quant
	$(CLI) demo --ckpt $(DEMO_CKPT)

report-tables:       ## dựng results/bang3_moe_ablation.md + bang4_longctx.md từ log (không chép tay)
	$(PY) tools/make_report_tables.py

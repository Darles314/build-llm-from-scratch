# HƯỚNG DẪN CHẠY — máy nhà RTX 5060 Ti (DeepSeek Harness viết, để bạn tự chạy)

Repo: `/home/locnguyen/Project LLM DUTAI /capstone-moe-longctx`
Mọi lệnh dưới đây giả định bạn đã `cd` vào thư mục đó:

```bash
cd "/home/locnguyen/Project LLM DUTAI /capstone-moe-longctx"
```

**3 luật không được phá (AGENTS.md):** không đổi seed (1337) / LR / YAML `configs/*`; **không xóa
thư mục `out/`**; không chạy 2 job train cùng lúc trên 1 card.

---

## 0. Tình trạng hiện tại (cập nhật 27/11, ca tối)

| bước | trạng thái | số thật |
|---|---|---|
| [N1] venv + torch cu128 | ✅ | |
| [N2] device capability `(12, 0)` | ✅ | |
| [N3] `pytest -q` | ✅ **63/63 pass** (gồm 38 test CPU cho job 5/6 + demo) | |
| [N4] smoke GPU | ✅ | loss 8.98 → 1.51 sau 200 step |
| dataset | ✅ | 820M token train / 4.08M valid, BPE 8192 |
| **job 1 — dense 512** | ✅ **XONG** 18,750/18,750 | **PPL 3.20**, 0.285 s/step, VRAM peak 1,685 MiB |
| **job 2 — MoE4 dense-init** | ✅ **XONG** 9,400/9,400 | **PPL 3.05**, router entropy 1.3169, load ≈0.50/expert |
| **job 3 — longctx 2048** | ✅ **XONG** 4,600/4,600 (`finished=True`) | **PPL 2.85** (val_ce 1.0460), 0.551 s/step, 59.9k tok/s, VRAM peak 2,657 MiB |
| **job 5 — Needle-FT** | ⚠️ **đã chạy nhưng CHƯA ĐẠT** — NIAH sau FT = **0/300 = 0.0%** | `ce=1.08` là số đo sai; digit-CE ≈ 2.30 = may rủi. Chạy lại §6.5 |
| **job 6 — eval suite** | ⚠️ **đã chạy nhưng bảng 2/5 TRỐNG** (lỗi generator CUDA, đã sửa) | chỉ có bảng 4; chạy lại §6.6 |
| demo Gradio | ⛔ **code đã viết xong + đã test khởi động (HTTP 200)** | §6.7 |
| job 4 — base-scaling | ⏭️ đã đồng ý CẮT (27/11) | |

---

## 1. Giải phóng VRAM (bắt buộc, làm đầu tiên)

Tiến trình đang chiếm card: `pid 8321 /home/locnguyen/Strata/engine/strata` (15.2 GB + ~25 GB RAM).
Đây là engine đang chạy model đang trả lời bạn — tắt nó là **mất chat**, nên tắt khi nào bạn sẵn sàng.

```bash
systemctl --user status | grep -i strata || true      # xem nó có phải service không
kill 8321                                             # tắt nhẹ nhàng
sleep 8; nvidia-smi --query-gpu=memory.used,memory.free --format=csv
```
Nếu nó tự sống lại (service), dùng `systemctl --user stop <tên-service>` hoặc `systemctl --user disable --now <tên>`.
**Mục tiêu: `memory.free` ≥ 12000 MiB.**

> Muốn vẫn chat được mà vẫn dành VRAM cho train: khởi động lại strata với `--resident-budget-gib 4
> --max-context 16384` rồi `--vram-reserve-mib 10000`. Nhưng cách sạch nhất là tắt hẳn.

Kiểm tra torch + GPU một lần nữa (in ra để đối chiếu):
```bash
./.venv/bin/python -c "import torch;print(torch.__version__, torch.version.cuda, torch.cuda.get_device_capability(), torch.cuda.get_device_name(0))"
# kỳ vọng: 2.11.0+cu128 12.8 (12, 0) NVIDIA GeForce RTX 5060 Ti
```

## 2. [N4] smoke 200 step trên GPU

```bash
./.venv/bin/python -m src.cli smoke --steps 200 --fresh
```
Ngưỡng §0-[N4] (**CLI tự in PASS/FAIL**): không NaN/inf **và** loss giảm ≥50%.
Dữ liệu smoke là vòng token nhân tạo cố định (overfit-smoke) — nó chứng minh vòng
train/backward/optimizer học được thật, **không** đo chất lượng dữ liệu.

Mở rộng thêm (tùy chọn, đo throughput thật của dense config — xem mục 4.2).

Nếu FAIL: đừng chạy job 1. Dán nguyên đoạn in ra cho tôi khi bật lại chat.

## 3. `make dataset` — học BPE 8192 + tokenize (cần mạng, chạy nền được)

```bash
nohup ./.venv/bin/python -m src.cli dataset --config configs/base512.yaml \
      --corpus tinystories wikitext-2 --bpe-sample-mb 30 \
      > out/dataset.log 2>&1 &
tail -f out/dataset.log
```
Đã đo tốc độ thật trên máy này: `BPE.encode ≈ 1.9 MB/s` → toàn bộ TinyStories + WikiText-2
(~1–4 GB văn bản) **tốn ~30–60 phút**, một lần duy nhất. Tải dataset HF về `~/.cache/huggingface`
(vài GB, đĩa còn 141 GB → đủ).

Xong khi log in `[dataset] XONG: {...}` và có đủ:
```
out/data/base512/{train.bin,valid.bin,meta.json,bpe.json}
```
Mở rộng: `--limit 200000` (giới hạn số tài liệu mỗi corpus) nếu muốn chạy thử nhanh.

## 4. Job 1 — pretrain dense block 512 (26–30h theo §2)

### 4.1 Chạy nền, tự resume, tự khởi động lại (khuyên dùng)

```bash
EXTRA_ARGS="--train-override save_interval=500" \
nohup ./scripts/run_job.sh base512 configs/base512.yaml 50 > out/base512/nohup.out 2>&1 &
echo $! > out/base512/run.pid          # lưu PID để còn tắt
tail -f out/base512/run.log
```
`scripts/run_job.sh` làm gì: chạy `python -m src.cli train`; nếu process chết (OOM lẻ, rớt
mạng, lỗi tạm) thì **tự chạy lại**, và `train` sẽ tự `[resume] ... tiếp tục từ step N` từ
`out/base512/latest.pt`. Nó **dừng hẳn** nếu 2 lần liên tiếp không tiến bộ (tránh lặp vô hạn)
và in 25 dòng log cuối để soi.

`save_interval=500` chỉ là **tần suất ghi đĩa** (không phải hyper-param): mỗi 500 bước ≈ 8M token,
nên nếu chết giữa chừng chỉ mất tối đa ~500 bước. Dùng lệnh mặc định (`make pretrain`) thì mất
tối đa 2000 bước.

### 4.1.1 Chuỗi "một phát" job 1 → 2 → 3 (khuyên dùng khi bạn bận viết báo cáo)

```bash
nvidia-smi --query-gpu=memory.free --format=csv,noheader   # phải ≥ 12000
nohup ./scripts/run_all.sh > out/run_all.log 2>&1 &
tail -f out/base512/run.log
```
`scripts/run_all.sh` tự kiểm tra VRAM (dừng ngay nếu < 12 GB), chạy job 1 → 2 → 3 **theo đúng thứ tự
phụ thuộc** (§2), mỗi job tự resume + tự khởi động lại, dừng chuỗi nếu một job lỗi, và in bảng
tóm tắt step/PPL của cả 3 job khi xong. Thời gian thật đã đo: **~3–4 giờ cho cả chuỗi**.

Dừng giữa chuỗi: `pkill -f run_all.sh ; pkill -f "src.cli train"` — checkpoint còn nguyên, hôm sau
chạy lại đúng lệnh trên là tiếp tục từ chỗ đứt.

### 4.2 (Khuyên chạy trước) Hiệu chuẩn 100 bước để biết chính xác mất bao nhiêu giờ

```bash
./.venv/bin/python -m src.cli train --config configs/base512.yaml --job calib \
    --out-dir out/calib --max-steps 100 \
    --train-override save_interval=100 log_interval=25
```
Đừng tự tính bằng tay — dùng tool (nó đọc log và in cả `ms/step`, `tok/s`, `%MFU`, ETA):
```bash
TOKENS_PER_STEP=16384 ./scripts/eta.sh calib 18750     # 16384 = 4 micro_batch × 8 accum × 512 block
```

⚠️ **Đừng đọc nhầm số:** log in ra `tok/s=56,893` — **dấu phẩy là phân cách hàng nghìn**, tức
56.893 token/giây, **không phải 56**. Con số đúng phải tra cứu bằng `./scripts/eta.sh`.
(Trainer giờ in thêm `tok/s=56893 (56.9k) s/step=0.289` để không thể đọc nhầm nữa.)

Kế hoạch §2 dự tính 26–30h (≈ 5.5 s/step) — **ước lượng đó sai quá xa**; số đo thật trên máy này
là **0.29 s/step ≈ 56,600 tok/s ⇒ job 1 chỉ ~1.5 giờ**. Nếu số đo ra chậm hơn nhiều so với mức đó
thì mới là dấu hiệu có nghẽn — hỏi tôi, đừng tự đổi LR/seed.

### 4.3 Theo dõi tiến độ

```bash
./scripts/status.sh base512          # step + 8 dòng log + VRAM + disk + process
watch -n 10 nvidia-smi               # util phải > 0, VRAM dùng vài GB
tail -f out/base512/train_log.jsonl  # từng dòng JSON: step, ce, aux, lr, tok/s
```

### 4.4 DỪNG GIỮA CHỪNG rồi mai chạy tiếp — ĐƯỢC, đây là thiết kế mặc định

| việc | lệnh |
|---|---|
| Dừng an toàn | `kill -INT $(cat out/base512/run.pid)` (hoặc Ctrl-C nếu foreground) |
| Muốn tắt luôn bộ tự chạy lại | `pkill -f "scripts/run_job.sh"` rồi mới tắt `src.cli train` |
| **Tiếp tục hôm sau** | chạy **đúng lệnh cũ** ở mục 4.1 → log in `[resume] base512: tiếp tục từ step N` |
| Kiểm chứng resume | `./scripts/status.sh base512` xem `step =` có đúng chỗ cũ không |

Chi tiết cơ chế (đã có test `tests/test_trainer.py` + `test_gate_g1.py::test_tai_duoc_checkpoint...`):
- `out/<job>/latest.pt` chứa: trọng số + **optimizer state** + **trạng thái RNG** (python/numpy/
  torch CPU/CUDA) + `step` + `model_config`. Ghi **nguyên tử** (ghi `.tmp` rồi `os.replace`) nên
  mất điện giữa chừng vẫn không có file hỏng.
- Vì RNG được lưu nên chạy lại cho **cùng một đường loss** (test đo: liền 100 bước = `0.198959`,
  50 + load + 50 = `0.198959`).
- `out/<job>/best.pt` = checkpoint có PPL nhỏ nhất (job 2 và job 3 lấy `init_from` từ đây).
- Mất nhiều nhất: số bước kể từ lần `save_interval` gần nhất (≈500 bước nếu dùng lệnh ở 4.1).
- **Không** xóa/đổi tên `out/base512` khi muốn chạy lại. Muốn làm lại từ đầu: `--fresh`
  (giữ checkpoint cũ bằng cách đổi `--out-dir`, hoặc copy ra `out/base512_manual_backup/` trước).
- Nếu máy **reboot** mà bạn muốn job tự sống lại: xem mục 7 (systemd).

### 4.5 Gate G2 (tuần 2) — phải in output thật rồi mới tính là đạt

Sau khi job 1 chạy đủ, in: `best.pt` + PPL val từ log (`[base512]   EVAL ... ppl=`), và demo sinh
văn bản. Bảng "Core sanity" (bảng 1) cần: params · val loss/PPL · mẫu sinh · VRAM khi train.
Các mục `eval`/`demo` của CLI **chưa viết** (job 6 / tuần 4) — đó là việc của tôi, không phải của bạn.

## 5. Job 2 — MoE4 từ dense-init (chỉ sau khi job 1 xong)

```bash
# kiểm tra trước: job 1 phải có best.pt
ls -l out/base512/best.pt
EXTRA_ARGS="--train-override save_interval=500" \
nohup ./scripts/run_job.sh moe4 configs/moe4.yaml 50 > out/moe4/nohup.out 2>&1 &
```
Tự động: đọc `init_from: out/base512/best.pt` + `moe_init: dense_copy` trong `configs/moe4.yaml`
→ copy FFN sang cả 4 expert, router = 0 (logits identity — đã test), rồi **cộng nhiễu std 0.02
vào router** để phá đối xứng (KE_HOACH §10.3) và in ra `đã phá đối xứng router ở 12 layer`.
Log MoE có thêm `router_entropy` + `expert_load` — **đây chính là số của Gate G3**, nhớ giữ log.

## 6. Job 3 — continue-train 512 → 2048 (linear interpolation)

```bash
EXTRA_ARGS="--train-override save_interval=500" \
nohup ./scripts/run_job.sh longctx-linear configs/longctx2048.yaml 50 > out/longctx-linear/nohup.out 2>&1 &
```
VRAM: micro_batch 2 × accum 8, block 2048. Nếu OOM → fallback §6: block 1536 (phải ghi chú
`KE_HOACH.md` + hỏi tôi). Job 4 (base-scaling) là ablation cắt được:
`./scripts/run_job.sh longctx-base configs/longctx2048.yaml` với
`EXTRA_ARGS="--override model.rope_scaling=base --train-override save_interval=500"`.

**Thứ tự:** job 1 → (job 2 ⇄ job 3 luân phiên) → job 5 → job 6. Đừng chạy 2 job song song.

### 6.1 Chạy TIẾP job 3 đang dở (checkpoint mới nhất = step 1500/4600)

Job 3 bị `exit=143` (SIGTERM — tiến trình bị tắt, không phải lỗi code). Checkpoint còn nguyên nên
chỉ cần chạy lại ĐÚNG lệnh cũ, nó sẽ in `[resume] longctx-linear: tiếp tục từ step 1500`:

```bash
nvidia-smi --query-gpu=memory.free --format=csv,noheader          # cần ≥ 12000
EXTRA_ARGS="--train-override save_interval=500" \
nohup ./scripts/run_job.sh longctx-linear configs/longctx2048.yaml 50 > out/longctx-linear/run_resume.log 2>&1 &
tail -f out/longctx-linear/run_resume.log
```
Còn 3,100 step × 0.55 s ≈ **28 phút**. Xong thì `latest.pt` có `finished=True`.

## 6.5 Job 5 — Needle-FT (BẮT BUỘC chạy SAU job 3) — lần 3: **trộn LM để giữ PPL**

Lịch sử 3 lần (số thật):

| lần | dữ liệu | NIAH @2048 | PPL chung @512 |
|---|---|---|---|
| 1 (1,100 mẫu) | needle thuần | 0% (do harness cắt đáp án) | — |
| 2 (15,000 mẫu) | needle thuần | **100%** (27/27 probe) | **6.6381** (so 3.2506 trước FT) |
| 3 (mặc định mới) | **50% needle + 50% LM** | chờ đo lại | kỳ vọng ≈ 3.3 |

Lý do phải chạy lại: needle-FT thuần dạy truy xuất nhưng **phá khả năng LM chung** (+104% PPL).
Code mới (`MixedNeedleStream`) phát xen kẽ mẫu LM thật từ `train.bin` (valid.bin vẫn held-out) và
**in PPL + NIAH ngay trong lúc train** để thấy đánh đổi theo thời gian.

```bash
# checkpoint cũ đã được dời sang out/needle_pure (giữ làm ablation), out/needle/ bắt đầu lại
nohup ./.venv/bin/python -m src.cli needle --ckpt out/longctx-linear/best.pt \
      --out-dir out/needle --steps 15000 --lengths 512 1024 2048 \
      --micro-batch 1 --lm-ratio 0.5 --eval-every 1000 \
      > out/needle.log 2>&1 &
tail -f out/needle.log
```
Log sẽ có dạng:
```
[needle] step    0 needle ce=5.2286 digit_ce=8.1495 (ngẫu nhiên=2.3026) lr=1.00e-06
[needle] step 1000    lm ce=1.1204 mẫu LM (giữ PPL) lr=9.93e-05
[needle] {"step": 1000, "ppl_valid512": 3.2501, "niah_acc": 0.333, "niah_probes": 3}
```
**Đọc số theo mốc:**
* `digit_ce` phải tụt về gần 0 trong ~1,000–2,000 step needle-sample (lần 2 đạt 0.0000 ở step ~800).
* `ppl_valid512` phải **giữ quanh 3.25–3.4**. Nếu nó đi lên > 4.0 → `lm_ratio` quá thấp, giảm xuống
  `--lm-ratio 0.25` và chạy lại.
* `niah_acc` (3 depth × 1 probe = 3 probe, chỉ để nhìn xu hướng) phải tiến về 1.0.
  Sau 3,000 step mà vẫn 0 → `--lm-ratio 0.25`.
* Số chính thức cho báo cáo là NIAH 300 probe của **job 6**, không phải dòng nội tuyến này.

Toàn bộ 3 biến thể để so trong bảng 4: `out/needle_run1/` (thiếu sample) · `out/needle_pure/`
(NIAH 100%, PPL 6.64) · `out/needle/` (trộn LM).

## 6.6 Job 6 — bộ eval (bảng 2/4/5 + NIAH 300 probe) — **phải chạy lại toàn bộ**

Lần chạy 27/11 23:14 **bảng 2/5 của cả 3 checkpoint bị trống** vì `RuntimeError: Expected a 'cuda'
device type for generator` (generator CPU trộn tensor CUDA — bug chỉ nổ trên GPU, test CPU không bắt
được). Đã sửa trong `src/eval/profiling.py` + `src/eval/quant.py`. Ngoài ra `make_probe` trước đây
bỏ qua tham số `length` nên mọi probe đều dài ~full block (cột length của bảng 4 vô nghĩa) — cũng đã
sửa. **Xóa `out/eval/` cũ rồi chạy lại.**

**Một lệnh cho đủ mọi bảng** (chạy lần lượt dense / MoE4 / 2048 / needle):

```bash
nohup ./scripts/eval_all.sh > out/eval_all.log 2>&1 &
tail -f out/eval_all.log
```
Kết quả ra `out/eval/<tag>/*.md` (kèm `.jsonl` để tái dựng) — dán thẳng vào báo cáo.

Chạy lẻ từng phần (khi cần debug):
```bash
# bảng 2 — KV profiling + hàng GQA vs MHA
./.venv/bin/python -m src.cli eval --ckpt out/longctx-linear/best.pt --what profile \
    --lengths 512 1024 2048 --batches 1 8 --gqa
# bảng 5 — fp16 / INT8-dynamic / INT8-static / FP8-static
./.venv/bin/python -m src.cli eval --ckpt out/moe4/best.pt --what quant
# bảng 4 — NIAH 300 probe, so luôn model sau needle-FT
./.venv/bin/python -m src.cli eval --ckpt out/longctx-linear/best.pt --what niah \
    --needle-ckpt out/needle/latest.pt
# baseline "512 + linear interp, KHÔNG fine-tune" (không sửa checkpoint)
./.venv/bin/python -m src.cli eval --ckpt out/base512/best.pt --what ppl niah \
    --rope-scaling linear --rope-factor 4
# PPL WikiText-2 thuần (cần HF cache; máy đã từng tải wikitext nên chạy offline được)
./.venv/bin/python -m src.cli eval --ckpt out/base512/best.pt --what ppl --wiki
```
Muốn **trùng khớp đúng số PPL trainer đã in** thì dùng `--ppl-batches 20 --ppl-micro-batch 20`
(đúng tập 400 chunk mà `eval_interval` của trainer đã chấm).

## 6.7 Demo Gradio (sinh văn bản + NIAH + nút KV cache + panel quant)

```bash
./.venv/bin/python -m src.cli demo --ckpt out/longctx-linear/best.pt --port 7860
# mở http://127.0.0.1:7860 trên máy đó; thêm --share nếu cần link ngoài
```
Ba tab: **Sinh văn bản** (dropdown lượng hóa + checkbox KV cache → in **tokens/s, TTFT, TPOT,
VRAM peak** ngay dưới), **Needle-in-a-Haystack** (chọn độ dài + độ sâu → tạo probe → hỏi model →
✅/❌), **So sánh 4 chế độ lượng hóa** trên cùng một prompt.

## 7. (Tùy chọn) Cho job tự sống qua reboot bằng systemd-user

```bash
mkdir -p ~/.config/systemd/user
cat > ~/.config/systemd/user/capstone-job1.service <<'UNIT'
[Unit]
Description=capstone job 1 pretrain (tu dong resume)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory="/home/locnguyen/Project LLM DUTAI /capstone-moe-longctx"
ExecStart=/bin/bash -lc './scripts/run_job.sh base512 configs/base512.yaml 500'
Restart=always
RestartSec=60

[Install]
WantedBy=default.target
UNIT
systemctl --user daemon-reload
loginctl enable-linger "$USER"                       # để user-service chạy khi chưa đăng nhập
systemctl --user enable --now capstone-job1.service
journalctl --user -u capstone-job1 -f                # theo dõi
systemctl --user stop capstone-job1.service          # dừng
```
Đừng bật đồng thời `nohup` (mục 4.1) **và** service — sẽ có 2 process tranh nhau card.

## 8. Lỗi thường gặp (đã phòng sẵn trong code)

| triệu chứng | nguyên nhân / cách xử lý |
|---|---|
| `Không khởi tạo được CUDA context ... out of memory` | card còn < ~1 GB. `nvidia-smi`, tắt tiến trình chiếm VRAM (thường là strata). CLI **dừng cố ý** để không OOM giữa job 30h. |
| `VRAM trống chỉ ... MiB (< 1024)` | cùng nguyên nhân — guard trong `src/cli.py`. |
| `thiếu dữ liệu out/data/base512/train.bin` | chưa chạy mục 3 (`dataset`). |
| `checkpoint ... thiếu extra.model_config` | `init_from` trỏ vào file `.pt` cũ không do Trainer này viết → train lại job gốc, đừng sửa tay. |
| `CUDA error: out of memory` lúc giữa job | giảm `micro_batch` (job 3: 2→1, tăng `grad_accum` 8→16 để giữ 16k token/step) — **ghi chú `KE_HOACH.md`** rồi hỏi tôi. |
| `no kernel image available` | wheel không đủ sm_120 — nhưng đã kiểm: máy này `get_arch_list()` có `sm_120` và bf16/SDPA chạy được. Nếu thật sự gặp: `pip install torch --index-url .../whl/cu129`. |
| loss = NaN | đã có guard: step NaN bị **bỏ** và đếm vào `nan_steps`; nếu `nan_steps > 0` thì báo tôi, đừng tự hạ LR. |
| log in tiếng Việt bị lỗi | các script đã `sys.stdout.reconfigure(encoding="utf-8")`; log ghi UTF-8. |

## 9. Khi bật lại chat, chạy lệnh này và dán nguyên output cho tôi

```bash
cd "/home/locnguyen/Project LLM DUTAI /capstone-moe-longctx"
echo "=== PYTEST ==="; ./.venv/bin/python -m pytest -q 2>&1 | tail -3
echo "=== SMOKE ==="; tail -20 out/smoke/train_log.jsonl 2>/dev/null || echo "(chưa chạy smoke)"
echo "=== GPU ==="; nvidia-smi --query-gpu=name,memory.used,memory.free,utilization.gpu --format=csv
echo "=== STATUS ==="; ./scripts/status.sh base512
echo "=== DATA ==="; cat out/data/base512/meta.json 2>/dev/null || echo "chưa có dataset"
```
Tôi sẽ đối chiếu với ngưỡng §5 (G1 đã pass; G2 là demo sinh + bảng profiling; G3 là router
entropy/load + loss 2048; G4 là one-click từ clone sạch) và chỉ tiếp tục khi bạn xác nhận PASS.

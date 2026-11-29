# capstone-moe-longctx — LLM từ số 0: MoE · Long-context RoPE scaling · Quantization

Đồ án mô-đun LLM (4 tuần). Decoder-only **tự viết 100% bằng PyTorch thuần**: byte-level BPE
(vocab 8192), RMSNorm, RoPE (+ Linear Interpolation), QK-norm, GQA, SwiGLU, MoE top-2 có
load-balancing aux loss + z-loss, KV cache tự viết, INT8/FP8 fake-quant — tất cả là
`torch.nn.Module` tự viết, **không dùng `transformers.AutoModelForCausalLM`**.

Mọi con số trong báo cáo đều được sinh ra từ lệnh ở file này trên **1× RTX 5060 Ti 16GB**,
seed 1337, bf16. Toàn bộ log thô nằm trong `out/` (không commit).

---

## 1. Môi trường

```bash
python -m venv .venv && . .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128   # BẮT BUỘC cu128 (sm_120)
python -m pip install -r requirements.txt
python -c "import torch;print(torch.cuda.get_device_capability())"                # phải ra (12, 0)
python -m pytest -q                                                                # 72/72 pass, chạy được trên CPU
```

## 2. One-click: tái lập toàn bộ

```bash
make dataset pretrain moe4 longctx-linear needle eval-all  # ~24 giờ GPU trên 5060 Ti
make ablate-moe                                           # +4.8 giờ GPU — 3 biến thể cho bảng 3
make cases                                                # bảng 6 (CPU, đọc log đã đo)
make demo                                                 # mở http://127.0.0.1:7860
```

`make eval` chỉ chạy trên MỘT checkpoint; dùng **`eval-all`** để có đủ số của 6 bảng.

| bước | lệnh | thời gian đo thật | checkpoint |
|---|---|---|---|
| dataset | `make dataset` | ~25 phút (CPU) | `out/data/base512/{train,valid}.bin` + `bpe.json` |
| job 1 dense 512 | `make pretrain` | 1.48 h · 0.285 s/step · 57.5k tok/s · VRAM peak 1,685 MiB | `out/base512/best.pt` |
| job 2 MoE4 | `make moe4` | 1.58 h · 9,400 step | `out/moe4/best.pt` |
| job 3 longctx 2048 | `make longctx-linear` | ~42 phút · 0.551 s/step · 59.9k tok/s · VRAM peak 2,657 MiB | `out/longctx-linear/best.pt` |
| job 5 needle-FT | `make needle` | ~10 phút · 15,000 mẫu (50% LM trộn) | `out/needle/latest.pt` |
| job 6 eval | `make eval-all` | ~8 phút | `out/eval/*/*.md` + `out/cases.md` |

Mọi job train đều **tự resume**: chạy lại đúng lệnh sẽ in `[resume] ... tiếp tục từ step N`
(checkpoint `out/<job>/latest.pt` kèm RNG state). `./scripts/run_job.sh <job> <config>` là bản
watchdog tự khởi động lại + canh phòng VRAM/RAM + heartbeat 60 s.

## 3. Tái lập từng bảng trong báo cáo

| bảng | lệnh | file kết quả |
|---|---|---|
| **1. Core sanity** | `grep 'xong: steps' out/*/run.log` | params/PPL/VRAM peak in từ log train |
| **2. KV profiling** | `python -m src.cli eval --ckpt out/longctx-linear/best.pt --what profile --lengths 512 1024 2048 --batches 1 8 --gqa` | `out/eval/longctx-linear/bang2_kv.md` |
| **3. Dense vs MoE** | `make ablate-moe` rồi `make report-tables` | `results/bang3_moe_ablation.md` (4 biến thể, đủ cột params/active/compute/entropy/load) |
| **4. Long-context** | `python -m src.cli eval --ckpt out/longctx-linear/best.pt --what ppl niah --needle-ckpt out/needle/latest.pt` + `--rope-scaling linear --rope-factor 4` trên `out/base512/best.pt` | `out/eval/*/bang4_*.md` |
| **5. Quantization** | `make eval-all` (ΔPPL WikiText-2 + NIAH sau lượng hóa) + `python tools/quant_niah_needle.py` | `out/eval/*/bang5_quant.md`, `results/bang5_quant_niah_needle.md` |
| **6. Error analysis** | `make cases` (nhãn do heuristic đo được, 14 ca) | `out/cases.md` |

Hoặc tất cả bằng một lệnh: `./scripts/eval_all.sh` (8 bước, có cả ablation needle thuần và
đo NIAH sau lượng hóa trên model needle).
`make report-tables` dựng `results/bang3_moe_ablation.md` + `bang4_longctx.md` **trực tiếp từ
log** — báo cáo không chép số bằng tay.

## 4. Kết quả chính (số thật, ngày 27–28/11)

| mô hình | PPL TinyStories @512 | PPL @2048 | NIAH 300 probe @2048 |
|---|---|---|---|
| dense 512 (job 1) | **3.20** | — | 0% |
| MoE4 dense-init (job 2) | **3.05** | — | — |
| dense 2048 linear-interp (job 3) | 2.99 | **2.81** | **0%** |
| dense 2048 + needle-FT (job 5) | 3.06 | 2.86 | **100%** (27/27 probe độc lập + 300/300) |
| dense 512 + linear-interp, không FT | — | 17.28 | 0% |
| MoE4, INT8-dynamic | ΔPPL **+0.71%** | — | đang đo |

MoE4 vs dense cùng step: **3.05 vs 3.73 (−18.2%)** — nhưng kèm cột bắt buộc
**total 112,760,832 · active 63,215,616 · compute-ratio 1.724**, router entropy 1.3169
(trần ln 4 = 1.3863), expert load `[0.497, 0.506, 0.491, 0.506]`. ⇒ MoE thắng **bằng nhiều
compute hơn**, không phải cùng compute.

## 5. Demo tương tác

```bash
python -m src.cli demo --ckpt out/longctx-linear/best.pt --port 7860        # --share để lấy link ngoài
```
Ba tab: **Sinh văn bản** (dropdown lượng hóa + checkbox **KV cache** → in TTFT/TPOT/tokens·s⁻¹/
**VRAM peak** ngay dưới) · **Needle-in-a-Haystack** (chọn độ dài + độ sâu → dựng probe → hỏi model
→ ✅/❌) · **So 4 chế độ lượng hóa** trên cùng một prompt.

## 6. Cấu trúc repo

```
src/tokenizer/bpe.py     byte-level BPE tự viết (train/encode/decode), vocab 8192
src/model/               config · rope (linear interpolation) · attention (GQA + SDPA) · moe · transformer
src/cache/kv_cache.py    KV cache tự viết (append/keys/values/memory_bytes)
src/generate/decode.py   generate + generate_timed (TTFT/TPOT)
src/train/               trainer (AdamW β(0.9,0.95), cosine, warmup) · checkpoint (resume + RNG)
src/eval/                profiling · ppl · quant (INT8/FP8 module tự viết) · niah · needle_ft
src/demo/app.py          Gradio 3 tab
tests/                   72 test CPU, chạy được không cần GPU
configs/                 base512.yaml · moe4.yaml · longctx2048.yaml (hợp đồng thông số)
scripts/                 run_job.sh (watchdog) · eval_all.sh · status.sh
```

## 7. Tái lập & kiểm chứng

- Seed **1337** cho mọi lần sinh dữ liệu / khởi tạo / probe; `--fresh` để chạy lại từ đầu.
- `pytest -q` (72 test) chạy được trên CPU, không cần GPU — gồm 2 test bắt buộc:
  **cache-off ≡ cache-on từng token** và **`dense_copy` sang MoE4 logits không đổi**.
- Profiling dùng **median-of-5, warmup-2**; VRAM lấy từ `torch.cuda.max_memory_allocated`.
- Bảng in ra `.md` **kèm `.jsonl`** để dựng lại chính xác từng dòng.
- **`results/`** trong repo chứa chính xác các bảng `.md`/`.jsonl` + `cases.md` + log train của 5 job
  mà báo cáo trích dẫn — người chấm đối chiếu từng con số mà không cần GPU (4 MB, commit sẵn).

## 7.5. Báo cáo khoa học

> `HAN_SONG_BAO_CAO.md` (thư mục gốc) rút gọn toàn bộ phương pháp + số liệu + hạn chế
> để một session AI trên máy khác đọc là giúp viết báo cáo được ngay.

`report/bao_cao_ieee.tex` — bản nộp theo **IEEE conference (6--8 trang)**, tiếng Việt.
Biên dịch: `latexmk -xelatex report/bao_cao_ieee.tex`, hoặc mở Overleaf → chọn
template *IEEE Conference* → dán file → **Compiler: XeLaTeX** (bắt buộc, vì tiếng Việt có dấu).
Mọi con số trong báo cáo trích từ `results/`; chạy `make report-tables` để dựng lại.

## 8. Limitations (phải đọc trước khi diễn giải số)

1. **INT8/FP8 là fake-quant** (làm tròn rồi giải lượng hóa, GEMM vẫn fp16) ⇒ ΔPPL/ΔVRAM là số thật,
   **Δtokens/s KHÔNG phản ánh kernel INT8/FP8 thật**.
2. Hàng **GQA vs MHA** ở bảng 2 dùng **trọng số ngẫu nhiên** ⇒ chỉ so được tốc độ/VRAM.
3. **BPE 8192 chỉ huấn luyện trên TinyStories** ⇒ PPL WikiText-2 chỉ có ý nghĩa so sánh tương đối.
4. Needle-FT làm **NIAH 0% → 100%** nhưng bản thuần (+104% PPL); bản trộn 50% LM giữ PPL ở 3.34.
   Trade-off này là một phần kết quả, không phải lỗi.
5. NIAH dùng số 6 chữ số **viết bằng chữ** vì BPE byte-level mã hóa chữ số rất rời rạc.
6. Job 4 (Base-Frequency Scaling) đã thống nhất **cắt** để dành giờ GPU cho bảng khác.

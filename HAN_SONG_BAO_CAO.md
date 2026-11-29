# HƯỚNG DẪN NỐI TIẾP TRÊN LAPTOP — viết & hoàn thiện báo cáo

**File này dành cho session DeepSeek Harness trên laptop.** Đọc file này trước, rồi đọc
`report/bao_cao_ieee.tex`. **Không cần GPU để viết báo cáo** — mọi con số đã nằm trong
`results/` (4,3 MB, đã commit). Chạy `git pull` là có đủ.

- Repo: `https://github.com/Darles314/build-llm-from-scratch`
- Ngày chốt số liệu: 28–29/11/2026. Máy sinh số: bàn RTX 5060 Ti 16 GB.
- 79/79 test pass. 6 bảng thực nghiệm đã đủ. Báo cáo `.tex` đã viết, cần **điền tên + rà câu + chốt trang**.

---

## 0. Repo này có gì / không có gì

| có trong repo | không có (gitignore, 15 GB) |
|---|---|
| `src/` mã nguồn tự viết, `tests/` (79 test), `configs/` | `out/**/*.pt` (trọng số), `*.bin` (dữ liệu memmap) |
| `results/` = **toàn bộ bảng số liệu + log huấn luyện** đã đo | `out/data/` (820M token đã mã hóa) |
| `report/bao_cao_ieee.tex` = bản nộp | `*.docx` (sinh từ .md) |
| `tools/make_report_tables.py` (dựng bảng từ log), `tools/quant_niah_needle.py` | |

⇒ Laptop **không cần chạy lại gì** để có số. Nếu muốn dựng lại bảng từ log:
`make report-tables` (chỉ đọc `out/` — laptop không có `out/` nên sẽ không chạy được;
dùng thẳng `results/bang3_moe_ablation.md`, `results/bang4_longctx.md`).

## 1. Ràng buộc cứng khi viết (đừng phá)

1. **Mọi thứ tự viết bằng PyTorch thuần**, cấm `AutoModelForCausalLM`. Báo cáo phải nói rõ điều này.
2. **Không được tuyên bố "đạt" nếu chưa có output thật.** Mỗi con số trong báo cáo phải trace được về một file trong `results/`.
3. Kết luận về MoE **luôn kèm 3 cột**: tổng tham số · tham số hoạt động · tỉ lệ lượng tính/token.
4. Seed 1337, bf16, AdamW β(0.9, 0.95) — không đổi, không "đẹp hóa" số.
5. Ghi trung thực cả kết quả xấu (đã ghi 8 điểm ở §7 bên dưới — **đừng xóa**).

## 2. Kiến trúc & hợp đồng (số thật)

| | dense 512 (job 1) | MoE4 (job 2) | dense 2048 (job 3) |
|---|---|---|---|
| lớp / d / đầu / đầu KV | 12 / 512 / 8 / **4 (GQA)** | như trên + 4 expert | như dense |
| FFN | SwiGLU 1344 | 4 expert × 1344, top-2 | SwiGLU 1344 |
| tổng tham số | **38.418.432** | **112.760.832** | 38.418.432 |
| tham số hoạt động | 38.418.432 | **63.215.616** | 38.418.432 |
| tỉ lệ tính / dense | 1,000 | **1,724** | 1,000 |
| block | 512 | 512 | **2048** (RoPE linear ×4) |
| token xử lý | 307,2M (18.750 step × 16.384) | 154,0M (9.400 × 16.384) | 150,7M (4.600 × 32.768) |
| LR / warmup | 3e-4 / 2000 | 3e-4 / 2000 | **1,5e-4 / 500** |
| best PPL (thẩm định) | **3,1969** | **3,0456** | **2,85** (val_ce 1,0460) |
| thông lượng ổn định (p50) | 27.800 tok/s | 26.990 tok/s | 59.490 tok/s |
| VRAM train peak | 1.685 MiB | 3.418 MiB | 2.657 MiB |
| giờ GPU (suy từ thông lượng) | 3,07 h | 1,59 h | 0,70 h |

**Tokenizer:** byte-level BPE tự viết, vocab 8192, học trên TinyStories. Dữ liệu:
train **820.018.564** token, valid **4.083.311** token (uint16 memmap). WikiText-2 test:
**647.430** token (dùng riêng cho bảng lượng hóa).

## 3. Chuỗi job (lệnh tái lập — README §2)

```bash
make dataset pretrain moe4 longctx-linear needle eval-all   # ~24 h GPU (tính cả chờ)
make ablate-moe      # bảng 3: 3 biến thể MoE, ~4,8 h
make cases           # bảng 6 (CPU)
make demo            # Gradio 3 tab, HTTP 200 đã xác minh với out/needle/latest.pt
```
Job 4 (base-frequency scaling) **đã thống nhất cắt** phạm vi → bảng 4 chỉ có linear interpolation.

## 4. Kết quả cuối — chép thẳng vào báo cáo

### Bảng 2 — KV profiling (model 2048, median-of-5, warmup-2)
```
L     B  cache  TTFT(ms) TPOT(ms) tok/s  KV(MiB) VRAM(MiB)
512   1  bật    5,70     6,86     145,7   6      101,2
512   1  tắt    5,14     5,13     195,1   0       99,6
512   8  bật    14,27    7,05     141,9   48      228,0
512   8  tắt    13,93    14,71     68,0   0       222,4
1024  1  bật    5,72     6,87     145,5   12      118,4
1024  1  tắt    5,20     5,25     190,3   0       116,6
1024  8  bật    31,39    7,14     140,1   96      372,2
1024  8  tắt    30,86    32,18     31,1   0       358,4
2048  1  bật    8,94     6,92     144,5   24      168,9
2048  1  tắt    8,71     9,08     110,1   0       150,6
2048  8  bật    86,17    10,69     93,6   192     660,5
2048  8  tắt    85,15    87,04     11,5   0       630,6
2048  1  GQA    65,84    5,79     172,6   48      606,2   <- trọng số ngẫu nhiên
2048  1  MHA    29,99    5,30     188,7   96      409,4   <- trọng số ngẫu nhiên
```
3 dự đoán: cache-on phẳng **ĐÚNG** (1,52× @B8) · cache-off O(L²) **ĐÚNG ở B=8 (5,92×)** nhưng
**SAI ở B=1 (1,77×)** · KV **ĐÚNG**: 12.288 B/token, 192 MiB @2048×8 (=201.326.592 B, lớn hơn
trọng số 73 MiB).

### Bảng 3 — Dense vs MoE (PPL tại đúng step 9.000, cùng tập thẩm định)
```
biến thể           params      active      compute  PPL    tok/s    VRAM    entropy  load/expert
dense (nền)        38,42M      38,42M      1,000    3,73   27.800   1.685   —        —
MoE4 dense-init ★  112,76M     63,22M      1,724    3,05   26.980   3.418   1,3169   [.50 .51 .49 .51]
MoE4 random-init   112,76M     63,22M      1,724    3,19   26.790   3.415   1,2084   [.50 .49 .50 .50]
MoE4 aux=0         112,76M     63,22M      1,724    3,05   26.440   3.413   1,0525   [.35 .51 .65 .49]
MoE4 dense-mode    112,76M     112,76M     3,172    3,05   23.560   4.055   1,3490   [.25 .25 .25 .25]
```
4 kết luận **phải viết đủ**:
1. Cùng step: **−18,2%** (3,05 vs 3,73) — vượt ngưỡng ≥5% của kế hoạch.
2. Cùng giờ GPU: dense chạy tới 18.750 step (3,07 h) vẫn **3,20** ⇒ MoE thắng bằng ít giờ GPU hơn.
3. Phải nói MoE trả giá **1,64× active params** và **1,724× compute/token** — không được nói "cùng compute".
4. **dense-mode**: PPL **không đổi** (3,05) nhưng **−13% tok/s** và **+18% VRAM** ⇒ lợi ích của MoE
   nằm ở **chi phí suy luận**, không ở chất lượng thuần. Đây là phát hiện mạnh nhất.
5. `aux=0`: PPL không đổi, chỉ **mất cân bằng định tuyến** (entropy 1,32→1,05, 1 expert gánh 65%).
   Router không sập hẳn. **Không được viết** "aux loss giúp mô hình tốt hơn".

### Bảng 4 — Ngữ cảnh dài + NIAH 300 probe (3 length × 5 depth × 20 mẫu, greedy, max_new=24)
```
model                                       PPL@512  PPL@1024  PPL@2048  NIAH
dense 512 + linear-interp, không FT          16,34    16,95     17,28     0/300
dense 2048 linear-interp, không FT            2,99     2,83      2,81     0/300
dense 2048 + needle-FT (trộn 50% LM)          3,06     2,88      2,86     300/300
dense 2048 + needle-FT thuần                   5,35     5,47      5,62     300/300
```
- Needle-FT trộn đạt **100% ở cả 15 ô L×depth** (kể cả vùng giữa) — mục tiêu §4 ≥70% → ĐẠT.
- PPL cùng giao thức 4.096 token (fp32, CPU): trước FT **3,2506** → sau FT trộn **3,3426** (**+2,8%**);
  bản thuần **6,6381** (+104%). Đường cong `digit_ce` (TB cửa sổ 300): 8,15 → 2,62@300 → 1,45@894
  → 0,15@1489 → 0,04@2080 → 0,0001 từ ~2.700; ngưỡng ngẫu nhiên ln(10)=2,3026.
- Eval nội tuyến: NIAH 0% ở step 1.000 → **100% từ step 2.000** và giữ tới 15.000.

### Bảng 5 — Lượng hóa (giả/KDQ)
```
chế độ        dense-2048                    MoE4
              ΔPPL   ΔPPL-WikiText-2  ΔVRAM  ΔPPL  ΔPPL-WikiText-2  ΔVRAM
INT8 động     +0,58%  +1,04%          −32,4  +0,71%  +0,94%          −102,8 (MB)
INT8 tĩnh     +0,73%  +2,02%          −32,4  +0,74%  +2,50%          −102,8
FP8 E4M3      +0,13%  +0,36%          −32,6  +0,03%  +0,39%          −103,5
```
- **Độ giữ NIAH sau lượng hóa** (đo trên **model needle**, 5 probe @2048, depth 0.5):
  **5/5 cho cả 4 chế độ** (fp16/INT8-động/INT8-tĩnh/FP8).
- PPL WikiText-2 nền: dense-2048 = 39,36; MoE4 = 41,68.
- **Δtokens/s ÂM (−32…−60%)** vì là fake-quant — **không** được dùng để tuyên bố tốc độ INT8/FP8.

### Bảng 6 — Error analysis (14 ca tự động, nhãn do heuristic đo được)
Nhãn: chưa học hành vi truy xuất (6) · lặp-ảo-giác sau đáp án (5) · BPE 8k cắt số/URL (3).
Ví dụ: model chưa FT trả `"The magic word is that the magic word is a magic"` thay vì trích mã số;
model sau FT **đúng mã số rồi lặp** `... four. four. four` (xảy ra cả bản trộn lẫn bản thuần
⇒ do tối ưu trên khoảng đáp án ngắn, không phải do quên dữ liệu).
BPE: `'123456'` → 7 token; `'https://example.com/a_1'` → 15 token.

## 5. Chi tiết phương pháp mà hội đồng hay hỏi

| hỏi | trả lời (đúng như đã làm) |
|---|---|
| Mất mát needle là gì? | CE **che trên đúng token câu trả lời**; mask **loại token khoảng trắng** (mask cả dấu cách làm digit_ce trông đẹp mà chữ số vẫn ngẫu nhiên) |
| Sao tránh quên dữ liệu? | Mỗi bước chọn xác định 1 mẫu needle **hoặc** 1 mẫu LM từ `train.bin`, tỉ lệ 0,5; `valid.bin` giữ nguyên để thẩm định |
| Sao NIAH chạy 1 lần từng ra 0% dù model đã học? | Đáp án 6 chữ số viết bằng chữ ≈ **13 token**, mà `max_new` mặc định 8 → cắt đáp án. Sửa `max_new=24` + chuẩn hóa khoảng trắng khi chấm |
| PPL đo thế nào cho công bằng? | Cùng cửa sổ 20 batch, không chồng lấp; số so sánh forgetting dùng 4 batch × micro 2 = 4.096 token, fp32 |
| Thông lượng lấy từ đâu? | p50 của `train_log.jsonl` ở step >2000, **gồm cả chi phí checkpoint/eval** ⇒ chỉ so được trong cùng nhóm cấu hình |
| KV cache tính sao? | 2·batch·n_layer·n_kv_head·L·head_dim·2 B = 12.288 B/token; 192 MiB @2048×8 |
| Gate G1 là gì? | cache-off ≡ cache-on từng token; `dense_init` sang MoE **logits không đổi** (đã test, nằm trong 79 test) |
| Router có cân bằng không? | entropy 1,3149@step0 → 1,3169@9399 (trần ln4=1,386), load [.50 .51 .49 .51] → không sập |

## 6. Năm lỗi đã gặp → sửa → có test hồi quy (dùng nếu bị hỏi "quá trình")

1. `digit_mask` phủ cả token khoảng trắng → chữ số không học. Sửa mask chỉ chữ số.
2. `max_new=8` cắt đáp án 13 token → NIAH "0%" giả. Sửa mặc định 24.
3. `KVCache.memory_bytes()` **quên nhân batch** → bảng 2 in KV batch 8 bằng batch 1 (24 vs 192 MiB). Test mới chốt 201.326.592 B.
4. `compute_ratio`/`n_params_active` **bỏ qua `moe_mode`** → biến thể `moe_mode=dense` in ra số **hệt sparse**; đúng là 112.760.832 / 3,172. Test mới.
5. Dòng log `xong: steps=` in step **của riêng lần chạy lại sau resume** → base512 trông như chạy 1.250 step dù chạy 18.750. Nay in `step_toàn_cục=`.
(Thêm: bước [4/8] bị **OOM-kill exit 137** do giữ 2 model cùng lúc khi RAM cạn → đã `del`+`gc`+`empty_cache` và thêm `--niah-skip-base`.)

## 7. Limitations chính thức (8 điểm — giữ nguyên trong báo cáo)

1. INT8/FP8 là **fake-quant** ⇒ ΔPPL/ΔVRAM thật, **Δtokens/s không phải kernel thật**.
2. Hàng **GQA vs MHA** dùng trọng số ngẫu nhiên; KV giảm đúng 2× nhưng **TTFT GQA chậm hơn MHA (65,8 vs 30,0 ms)** — chưa giải thích được (nghi nhánh GQA mở rộng K/V trước SDPA). Không dùng để kết luận tốc độ.
3. O(L²) của cache-off **chỉ lộ khi compute-bound** (B=8 đúng, B=1 sai).
4. BPE chỉ học TinyStories ⇒ WikiText-2 PPL chỉ so sánh tương đối.
5. NIAH-sau-lượng-hóa đo trên **CPU/fp32, 15 probe** (GPU bị tiến trình khác chiếm) — kết luận còn hiệu lực nhưng cỡ mẫu nhỏ.
6. Trade-off truy xuất/quên dữ liệu là **một phần kết quả**: thuần +95% PPL, trộn 50% chỉ +2,8%.
7. **Đã cắt** base-frequency scaling ⇒ bảng 4 không so được interpolation vs đổi cơ số.
8. Nhiệm vụ truy xuất **nhân tạo** (mã 6 chữ số viết bằng chữ) — đo cơ chế định tuyến theo vị trí, không thay được đánh giá suy luận dài thật.

## 8. Trạng thái báo cáo

- File: `report/bao_cao_ieee.tex` — lớp `IEEEtran[conference]`, **tiếng Việt**, lượng ước **6–7 trang**
  (3.327 từ văn bản + 6 bảng + 2 hình pgfplots + 22 tham khảo).
- **Compile:** Overleaf → upload → **Compiler = XeLaTeX** (bắt buộc vì tiếng Việt + `fontspec`).
  Máy nhà **chưa cài TeXLive** nên chưa compile thử ở đây; nếu có lỗi biên dịch, copy nguyên log sang laptop sửa hoặc dán cho harness.
- **Còn 4 chỗ trống phải điền:** `[Họ và tên sinh viên]`, `[Khoa / Trường]` (×2), `[email của bạn]`,
  `[Họ và tên giảng viên hướng dẫn]`. Tựa đề đang đặt: *"Xây dựng mô hình ngôn ngữ từ số 0 trên một
  GPU tiêu dùng: so sánh hệ quả của Mixture-of-Experts, mở rộng ngữ cảnh RoPE và lượng hóa nguyên
  số trên RTX 5060 Ti"* — đổi nếu tên đề tài chính thức khác.
- Nếu compile ra **>8 trang**: cắt trước ở §II (Liên quan), bảng 6 (giữ 4 hàng), rút 2 hình xuống 1.
  Nếu **<6 trang**: thêm mục "Quy trình tái lập & kiểm chứng" (dùng §6 file này) và hình PPL theo length.
- 22 tham khảo đã đối chiếu arXiv ID thật, gồm 3 cái từng nhớ sai:
  `2306.15595` = *Extending Context Window of LLMs via Positional Interpolation* (Chen/Wong/Chen/Tian),
  `2401.18079` = KVQuant, `2307.03172` = Lost in the Middle.

## 9. Xác minh nhanh trên laptop (không cần GPU)

```bash
git clone https://github.com/Darles314/build-llm-from-scratch && cd build-llm-from-scratch
python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
python -m pytest -q              # phải ra 79 passed
cat results/bang3_moe_ablation.md results/bang4_longctx.md results/bang5_quant_niah_needle.md
cat results/cases.md             # 14 ca
ls results/eval/*/               # mọi bảng .md + .jsonl
```

## 10. Việc còn lại

1. **Điền 4 chỗ trống** trong `bao_cao_ieee.tex` + đối chiếu tên đề tài với đề cương M1.
2. Compile XeLaTeX, **kiểm tra số trang**, cắt/thêm theo hướng dẫn §8.
3. Rà chính tả tiếng Việt + thống nhất dấu chấm/phẩy thập phân (báo cáo đang dùng phẩy).
4. Xem lại 8 Limitations (§7) — đây là phần dễ bị hỏi nhất, phải trả lời được miệng.
5. Đẩy bản cuối: `git add -A && git commit && git push` (remote `origin` đã cấu hình).
6. Demo: chạy `make demo` trên máy có GPU lúc bảo vệ, chuẩn bị sẵn 1 prompt needle để trình diễn
   bật/tắt KV cache + 4 chế độ lượng hóa ngay trên màn hình.

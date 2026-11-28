# HỆ THỐNG ĐỀ XUẤT (SYSTEM PROPOSAL) — MILESTONE 1
### Hướng A: Tối ưu Hệ thống — MoE, Mở rộng Ngữ cảnh Dài & Lượng hóa
**(Bản nộp chính thức — v3.0; `KE_HOACH.md` là kế hoạch thực thi chi tiết đi kèm)**

Sinh viên: …… — GVHD: …… — Khóa: …… — Ngày nộp: 23/11/2026
Phần cứng duy nhất: **1× NVIDIA RTX 5060 Ti 16GB (Blackwell, sm_120)** · Framework: **PyTorch thuần**

> **Thay đổi ở v3.0:** theo yêu cầu giảng viên, phạm vi chốt đúng **3 kỹ thuật nâng cao**: MoE,
> long-context, quantization. **Bỏ SFT (C4Alpaca) và DPO (hh-rlhf)**; quay về bộ **6 bảng** thực
> nghiệm; mục "Cải tiến 10%" chứng minh bằng 4 mục đo được (mục 3).

---

## 1. Bài toán và đóng góp

Xây dựng **một hệ thống mô hình ngôn ngữ từ số 0** — kiến trúc, attention, KV cache, tokenizer, mã
huấn luyện, mã lượng hóa, bộ đo — tự viết bằng `torch.nn.Module`, rồi dùng hệ thống đó trả lời
**ba câu hỏi định lượng được**:

1. **MoE.** Thay FFN dense bằng **Mixture-of-Experts Top-2 Softmax Gating**, mỗi expert **giữ nguyên
   chiều rộng FFN của dense** (kiểu Mixtral), thì được/mất gì về **throughput, VRAM, PPL và cân bằng
   tải** — phát biểu theo cả **tổng tham số** và **số tham số thực chạy mỗi token** (top-2)?
2. **Ngữ cảnh dài.** Kéo **context 512 → 2048** bằng điều chỉnh tần số RoPE (**Linear Interpolation**
   so với **Base-Frequency Scaling**) thì độ chính xác truy xuất thông tin (**Needle-In-A-Haystack**)
   thay đổi theo **vị trí needle trong văn bản** ra sao?
3. **Lượng hóa.** **INT8 (dynamic/static)** và **FP8 (E4M3)** làm giảm perplexity, VRAM, tốc độ và độ
   truy xuất bao nhiêu %, trong ràng buộc 16GB?

**Đóng góp dự kiến:** (i) repo mã nguồn mở **tự viết 100%** kiến trúc/attention/KV cache/tokenizer/lượng
hóa; (ii) **6 bảng** thực nghiệm định lượng; (iii) phân tích **≥5 ca lỗi** theo nguyên nhân;
(iv) **cải tiến 10%** chứng minh bằng số: **GQA cắt nửa KV cache**, **MoE sparse-dispatch cắt nửa
compute so với tính mọi expert**, **khởi tạo MoE từ dense tiết kiệm ~25h GPU**, và ngưỡng suy hao
lượng hóa đo được.

---

## 2. Sơ đồ hệ thống (mọi khối là `torch.nn.Module` tự viết)

```
corpus TinyStories ─► [BPE tự viết, vocab 8192] ─► token stream packed (uint16)
                                                        │
                                       [Transformer Decoder, 12 lớp]
                                       RMSNorm → Attention (RoPE, QK-norm, GQA 8/4, causal SDPA)
                                       RMSNorm → FFN SwiGLU | MoEBlock (Router Top-2 + 4 experts + aux loss)
                                                        │
       ┌────────────────────────────────────────────────┼─────────────────────────────┐
       ▼                                                ▼                             ▼
[KV Cache tensor động]                  [Huấn luyện tiếp 2048]        [Lượng hóa INT8/FP8]
 cache-on vs cache-off                  Linear-Interp vs Base-Scaling   fake-quant + kernel
       ▼                                                ▼                             ▼
[Profiling: TTFT, TPOT, tokens/s, VRAM]   [NIAH 300 probe theo depth]   [ΔPPL, ΔVRAM, Δtokens/s]
                        │                                   │                       │
                        └────────── Gradio demo (one-click) + báo cáo IEEE 6–8 trang ─┘
```

**Tuân thủ đề bài:** **cấm** `AutoModelForCausalLM` và mọi model class dựng sẵn. **Được dùng:**
`datasets`, `tokenizers` (chỉ để nạp dữ liệu và làm baseline đối chiếu tokenizer), numpy,
`F.scaled_dot_product_attention`, `torch.compile`, `torch._scaled_mm` (FP8).

---

## 3. Cấu hình chốt, kích thước thật, và 4 mục cải tiến đo được

| Biến thể | Tổng tham số | Tham số chạy/token | Compute/token |
|---|---|---|---|
| **Dense** (baseline) | **38.42M** | 38.42M | 1.00× |
| **MoE4** (N=4, expert 1344, top-2) | **112.76M** (2.94×) | **63.21M** | **~1.72×** |

**Kiến trúc:** 12 lớp · `d_model` 512 · 8 heads (head_dim 64) · **GQA 4 KV-head** · SwiGLU hidden 1344 ·
RMSNorm + QK-norm · RoPE θ=10000 · tied embeddings · **byte-level BPE tự viết vocab 8192** · block 512
khi pretrain → 2048 ở giai đoạn dài · bf16 · seed 1337. (Số liệu kiểm bằng script đọc trực tiếp YAML.)

**MoE:** Top-2 softmax renormalize; aux load-balancing α=0.01; z-loss 1e-3; dispatch sparse kèm chế độ
`moe_mode: dense` để ablation; **khởi tạo từ checkpoint dense** (copy trọng số FFN sang cả 4 expert,
router random, warmup 800 step, test logits-identity ở Gate 1).

**4 mục cải tiến chứng minh bằng số (mục "Cải tiến 10%" của rubric):**

| Cải tiến | So với nền đơn giản | Bằng chứng đo được |
|---|---|---|
| **GQA 8/4** thay MHA | KV 24 KB/token (MHA) | bảng 2: **201 MB vs 401 MB** @L=2048,B=8 + PPL gần bằng |
| **MoE sparse-dispatch** | tính cả 4 expert | bảng 3: ~2× tokens/s ở cùng loss |
| **MoE dense-init** | random-init từ đầu | **−~25h GPU** + không sập router + test logits-identity |
| **INT8/FP8** | fp16 gốc | bảng 5: ΔPPL ≤2% (INT8), weights 226MB → 113MB, NIAH-retention |

**KV cache = 12 KB/token** → **201 MB @ L=2048, B=8**, **không đổi giữa dense và MoE** (thuộc attention,
không thuộc FFN).

**Phạm vi đã cắt:** SFT/DPO/RLHF (theo yêu cầu GV); MoE8; block >2048.

| Giai đoạn | Cấu hình chính |
|---|---|
| Pretrain | 300M token, 16k token/step, LR 3e-4 cosine, warmup 2k, AdamW β(0.9, 0.95), wd 0.1 |
| MoE4 | `init_from: out/base512/best.pt` + `moe_init: dense_copy`, LR 1.5e-4, warmup 800, 150M token |
| 2048 | RoPE factor 4 (linear **hoặc** base), LR 1.5e-4, micro_batch 2 × accum 8, 60–80M token |
| Needle-FT | trên nền 2048, dữ liệu nhân tạo 18M token, LR 5e-5 |
| Eval/quant | fp16 / INT8-dyn / INT8-static / FP8-static; median-of-5; warmup 2 |

---

## 4. Ngân sách GPU và phân bổ máy

| # | Job | Lệnh | Tokens | Giờ |
|---|---|---|---|---|
| 1 | Pretrain dense block 512 | `make pretrain` | 300M | 26–30h |
| 2 | **MoE4 từ dense-init** | `make moe4` | 150M | 20–26h |
| 3 | Continue ngữ cảnh 2048 (linear interp) | `make longctx-linear` | 60–80M | 14–16h |
| 4 | Ablation base-scaling — **mồi cắt nếu thiếu giờ** | `make longctx-base` | 60M | 12h |
| 5 | Needle-FT cho NIAH | `make needle` | 18M | 5h |
| 6 | Eval suite + profiling + quant + NIAH | `make eval` | — | 9–11h |

**Core ~74–88 giờ GPU** (job 1–3, 5–6); thêm 12h nếu làm job 4. Thứ tự: job 1 là gốc; job 2 và 3 khởi
động từ `out/base512/best.pt`; job 5 sau job 3. Mọi job có **checkpoint/resume tự động** + seed 1337.

**Phân bổ máy:** laptop (Intel HD, không GPU) chỉ soạn code/YAML/test/báo cáo; **toàn bộ lệnh GPU và
pip cài đặt chạy ở máy bàn 5060 Ti** (môi trường bàn giao + thủ tục ngày đầu: `KE_HOACH.md` §0, §9).
Cài đặt bắt buộc: PyTorch bản **cu128** — wheel cu126/cu121 **không chứa kernel sm_120**.

---

## 5. Dữ liệu và chỉ số

| Dữ liệu | Vai trò |
|---|---|
| `tinystories` (HF) | Pretrain + PPL nội bộ |
| `wikitext-2-raw-v1` | Đo PPL chuẩn để báo cáo (phải có trong corpus BPE; PPL chỉ dùng so sánh tương đối) |
| Dữ liệu nhân tạo tự sinh | Needle-FT + NIAH 300 probe (3 length × 5 depth × 20) |

**Chỉ số:** loss/PPL · **TTFT, TPOT, tokens/s, VRAM peak** (`torch.cuda.max_memory_allocated`, median
5 lần, warmup 2) · **router entropy + fraction token/expert** · NIAH accuracy theo depth ·
ΔPPL/ΔVRAM/Δtokens/s sau lượng hóa · **NIAH-retention sau lượng hóa**.

---

## 6. Thiết kế thực nghiệm — 6 bảng (điểm 20% chuyên sâu)

| Bảng | So sánh | Chỉ số chính |
|---|---|---|
| 1 | Core sanity | params, PPL TinyStories, mẫu sinh, VRAM train |
| 2 | KV cache **bật/tắt** × L∈{128,512,1024,2048} × batch{1,8}; kèm GQA vs MHA | TTFT, TPOT, tokens/s, VRAM peak |
| 3 | Dense vs **MoE4-dense-init** vs MoE4-random-init vs MoE4(aux=0) vs `moe_mode: dense` | **tổng params · params active · compute ratio** · tokens/s · VRAM · PPL · router entropy · fraction/expert |
| 4 | Linear-Interp vs Base-Scaling; 3 baseline NIAH (512+interp / 2048 / 2048+needle-FT) | PPL@{512,1024,2048}; accuracy theo depth 0–100% |
| 5 | fp16 / INT8-dyn / INT8-static / FP8-static trên **cả dense-2048 và MoE4** | ΔPPL (WikiText-2), ΔVRAM, Δtokens/s, **NIAH-retention** |
| 6 | Error analysis ≥5 ca | prompt + đáp án sai + nhãn nguyên nhân |

**Tiêu chí đạt:** cache-off ≡ cache-on **từng token** (test bắt buộc); PPL val TinyStories ~7–10;
**MoE4 hơn dense ≥5% PPL với số giờ GPU không nhiều hơn dense**, không expert nào nhận >70% token;
NIAH ≥70% @2048 sau needle-FT và vùng giữa context ≥60%; INT8 ΔPPL ≤2%, FP8 ≤5%.

---

## 7. Lịch 4 tuần theo cột mốc

| Tuần | Sản phẩm | Gate (Go/No-Go) |
|---|---|---|
| 1 | Đề cương này + BPE + khung model + tests | **G1:** overfit 1 batch (loss ~0.7) · **cache-off == cache-on** · `dense_copy` sang MoE4 giữ nguyên logits |
| 2 | Pretrain dense 300M + harness profiling | **G2 (M2):** demo sinh văn bản + bảng profiling |
| 3 | MoE4 từ dense-init + continue 2048 + sinh dữ liệu NIAH | **G3 (M3):** W&B loss MoE + router entropy/load balance + loss 2048 |
| 4 | Needle-FT + eval + quant + báo cáo + Gradio | **G4 (M4):** clone sạch chạy trọn `make dataset pretrain moe4 longctx-linear needle eval demo` |

---

## 8. Rủi ro chính và phương án đã định sẵn

| Rủi ro | Phương án |
|---|---|
| Wheel torch không có sm_120 | bắt buộc **cu128**; kiểm `get_device_capability() == (12, 0)` ngay ngày đầu; lỗi kernel → thử `cu129` |
| MoE thắng PPL chỉ vì nhiều tham số hơn | bảng 3 bắt buộc cột **tổng params / params active / compute-ratio** + ablation random-init, aux=0, `moe_mode: dense` |
| NIAH chạm sàn mô hình 38M | needle-FT bắt buộc + baseline không FT → đồ thị trước/sau fine-tune (kết luận hợp lệ) |
| VRAM 16GB khi block 2048 | micro_batch 2 × accum 8, bf16; thiếu → block 1536 |
| Mất phiên train 30h | checkpoint/resume + auto-relaunch + seed 1337 |
| `make` không chạy trên Windows | mọi job có lệnh `python -m src.cli ...` tương đương trong `KE_HOACH.md` §3 |
| FP8 thiếu kernel cho sm_120 | chạy nhánh fake-quant fp16, ghi rõ trong Limitations |

---

## 9. Câu hỏi xin giảng viên xác nhận

1. `F.scaled_dot_product_attention` + `torch.compile` được tính là "PyTorch thuần".
2. "Tự xây Tokenizer": được dùng HF `tokenizers` **chỉ làm baseline đối chiếu**.
3. NIAH bằng dữ liệu nhân tạo + needle-FT là hợp lệ (mô hình nhỏ không có corpus 2048 tự nhiên).
4. FP8 trên Blackwell consumer (kernel thật **hoặc** fake-quant) được tính là lượng hóa hợp lệ.
5. Ngưỡng tham số tối thiểu so với dense 38.4M / MoE4 112.8M. **Nếu đề bài bắt buộc MoE phải có tổng
   tham số bằng dense**: đổi `moe_expert_hidden` 1344 → 336 (MoE4 = 38.4M, active 26.1M) — chỉ 1 dòng
   YAML, toàn bộ kế hoạch giữ nguyên.
6. Bảng dữ liệu–benchmark trong đề bài bị lỗi ký tự: xác nhận ánh xạ TinyStories→pretrain,
   WikiText-2→PPL, NIAH→long-context.

---

## 10. Bản đồ điểm (rubric)

| Hạng mục rubric | Sản phẩm tương ứng |
|---|---|
| 7×10% (nền tảng, tokenizer, KV cache, profiling, MoE, long-context, demo/one-click) | Job 1–6 + `make` một lệnh + Gradio |
| **20% chuyên sâu** | 6 bảng thực nghiệm + ≥5 ca lỗi gắn nhãn nguyên nhân (bảng 1–6) |
| **10% đề xuất & cải tiến** | Mục 3: GQA cắt nửa KV cache · MoE sparse-dispatch · dense-init tiết kiệm ~25h · ngưỡng suy hao INT8/FP8 — tất cả có số đo |
| Trình bày/báo cáo | IEEE 6–8 trang, W&B 3 đường cong, README one-click |

**Giới hạn tự nguyện (ghi vào Ethics & Limitations):** quy mô bị giới hạn có chủ đích bởi 16GB (dense
38.4M, MoE4 112.8M); NIAH trên mô hình nhỏ mang tính **minh họa cơ chế**, không khẳng định mô hình an
toàn hay có kiến thức thế giới; **MoE và dense không cùng tổng tham số** nên mọi kết luận về MoE phải
kèm cột tổng params / params active / compute-ratio.

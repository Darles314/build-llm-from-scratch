# AGENTS.md — capstone-moe-longctx (mô-đun LLM capstone, Hướng A)

File này DeepSeek Harness **tự nạp** khi mở session tại thư mục repo. Máy đang chạy file này là
**máy bàn RTX 5060 Ti 16GB ở nhà** — được phép cài pip và chạy GPU tại đây.

## Nhận dạng dự án

Mô-đun môn học LLM (4 tuần): xây + tối ưu một LLM **từ số 0** trên 1× RTX 5060 Ti 16GB.
**3 kỹ thuật nâng cao duy nhất (đã chốt với giảng viên): MoE · Long-context RoPE scaling (NIAH) ·
Quantization (INT8/FP8).** KHÔNG làm SFT/DPO/RLHF — đã cắt khỏi phạm vi.

## Ràng buộc cứng (không được phá, dù bị ép tiến độ)

1. Mọi model/attention/KV cache/tokenizer/quant: **`torch.nn.Module` tự viết**. **CẤM**
   `transformers.AutoModelForCausalLM` và mọi model class dựng sẵn.
2. Được dùng: `datasets`, `tokenizers` (chỉ để nạp dữ liệu + baseline đối chiếu tokenizer), numpy,
   `F.scaled_dot_product_attention`, `torch.compile`, `torch._scaled_mm`.
3. Tokenizer: **byte-level BPE tự viết, vocab 8192** (HF `tokenizers` chỉ để so sánh).
4. Seed 1337; bf16; AdamW β(0.9, 0.95); LR/warmup theo `configs/*.yaml` — **không tự đổi**, nếu buộc
   phải đổi thì ghi chú vào `KE_HOACH.md` kèm lý do.
5. **Không được tuyên bố "đạt gate" nếu chưa in output thật** so với ngưỡng ở §5 `KE_HOACH.md`.
   Kết luận MoE luôn kèm cột tổng params / params active / compute-ratio.
6. Trả lời bằng **tiếng Việt**.

## Môi trường — việc ĐẦU TIÊN khi mở session (chạy tuần tự, in từng kết quả)

```powershell
python -m venv .venv ; .\.venv\Scripts\Activate.ps1
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128   # BẮT BUỘC cu128 (sm_120)
python -m pip install -r requirements.txt
python -c "import torch;print(torch.cuda.get_device_capability())"   # PHẢI ra (12, 0)
pytest -q
```

Wheel cu126/cu121 **không chứa kernel sm_120** → "no kernel image available". Nếu (12,0) mà lỗi
kernel → thử `cu129`. Dừng lại hỏi người dùng nếu bất kỳ bước nào không khớp.

## Tài liệu (đọc theo thứ tự này)

- `KE_HOACH.md` — **master**: §0 thủ tục ngày đầu, §2 job 1–6 + ngân sách giờ, §4 6 bảng thực
  nghiệm, §5 gate G1–G4, §6 fallback.
- `HE_THONG_DE_XUAT_M1.md` — bản nộp giảng viên (giữ đúng phạm vi đã cam kết: 3 kỹ thuật).
- `configs/` — `base512.yaml` / `moe4.yaml` / `longctx2048.yaml` (hợp đồng thông số thật).
- `HAN_SONG_BAO_CAO.md` — **bản rút gọn để nối tiếp trên máy khác**: mọi số liệu đã đo, 6 bảng,
  8 hạn chế, trạng thái báo cáo. Đọc file này nếu nhiệm vụ là **viết/hoàn thiện báo cáo**.

## Quy trình làm việc (bắt buộc)

1. Chạy job **theo đúng thứ tự** job 1→2/3→5→6 ở `KE_HOACH.md` §2; job 4 chỉ khi được hỏi và đồng ý.
   Dùng `make ...` hoặc lệnh thô `python -m src.cli ...` (§3) nếu Windows thiếu `make`.
2. **Test CPU trước, GPU sau:** `pytest` (mô hình 2 lớp tiny) phải xanh trước khi chạy job GPU nào.
   Hai test bắt buộc: **cache-off ≡ cache-on từng token**; `dense_copy` sang MoE4 **logits không đổi**.
3. Mỗi job train: lưu checkpoint resume `out/<job>/latest.pt` (+ rng + step), W&B chế độ offline rồi
   sync; profiling dùng **median-of-5, warmup 2**, VRAM lấy `torch.cuda.max_memory_allocated`.
4. Chạy job dài bằng background/`tmux`-tương-đương, **tự resume** khi mất phiên; không xóa checkpoint cũ.
5. Sau mỗi gate: in bảng kết quả + so ngưỡng + hỏi rõ trước khi đổi bất kỳ hyper-param ngoài kế hoạch.

## Cấm trên máy nhà

- Không chạy train trên CPU; không đổi seed; không đổi LR ngoài khoảng đã ghi.
- Không tải model dựng sẵn nào ngoài dataset từ HF hub.
- Không "ăn gian" số liệu: bảng trong báo cáo phải dán output thật từ lần chạy thật.

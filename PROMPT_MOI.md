# PROMPT_MOI.md — dán nguyên nội dung dưới đây vào tin nhắn ĐẦU TIÊN của DeepSeek Harness ở máy nhà

---

Bạn đang mở thư mục dự án **capstone-moe-longctx** trên máy bàn RTX 5060 Ti 16GB ở nhà.

1. Đọc `AGENTS.md` (repo) rồi đọc `KE_HOACH.md` — đặc biệt §0 (thủ tục ngày đầu), §2 (job và ngân
   sách giờ), §5 (gate G1–G4). Phạm vi đã chốt với giảng viên: **chỉ 3 kỹ thuật — MoE, long-context
   (NIAH), quantization**. Không SFT/DPO. Cấm dùng model dựng sẵn (`AutoModelForCausalLM`).

2. Chạy tuần tự [N1]→[N4] trong §0: tạo venv, cài PyTorch **cu128** + `requirements.txt`, kiểm tra
   `get_device_capability()` phải ra **(12, 0)**, chạy `pytest -q` trên CPU, rồi smoke-train 200 step
   mô hình tiny trên GPU. **In từng kết quả thật và đối chiếu ngưỡng.**

3. DỪNG LẠI ở đây. Báo cáo: phiên bản torch, device capability, kết quả pytest (đặc biệt 2 test
   cache-off==cache-on và dense_copy logits), loss smoke 200 step. Chờ mình xác nhận PASS rồi mới
   chạy job 1 (`make pretrain` hoặc lệnh thô §3).

4. Trong suốt dự án: làm theo đúng `KE_HOACH.md`; job nào cũng có checkpoint resume; qua gate nào
   cũng phải in output thật so với ngưỡng §5; tiếng Việt khi trả lời.

Bắt đầu từ bước 1.

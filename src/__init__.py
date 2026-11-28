"""Capstone Hướng A — Systems: MoE + Long-context RoPE scaling + Quantization (from scratch).

Quy tắc bất biến của đề tài: mọi class mô hình trong repo này là `torch.nn.Module` tự viết.
Cấm dùng `transformers.AutoModelForCausalLM` cho kiến trúc chính; chỉ dùng `datasets` /
`tokenizers` cho việc nạp dữ liệu và đối chiếu baseline tokenizer.
"""

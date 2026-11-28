

def test_moe_mode_dense_tinh_dung_active_va_compute():
    """Hồi quy 28/11: ablation `moe_mode=dense` in ra active/compute HỆT bản sparse.

    Dense-mode chạy cả 4 expert nên active = total và compute-ratio phải lớn hơn hẳn
    (bảng 3 bắt buộc có 2 cột này theo AGENTS §5)."""
    from src.model.config import ModelConfig

    base = dict(vocab_size=8192, n_layer=12, n_head=8, n_kv_head=4, d_model=512,
                ffn_hidden=1344, block_size=512, use_moe=True, n_expert=4,
                moe_expert_hidden=1344, moe_top_k=2)
    sparse = ModelConfig(**{**base, "moe_mode": "sparse"})
    dense = ModelConfig(**{**base, "moe_mode": "dense"})

    assert sparse.n_experts_active == 2 and dense.n_experts_active == 4
    assert sparse.n_params() == dense.n_params() == 112_760_832
    assert sparse.n_params_active() == 63_215_616
    assert dense.n_params_active() == dense.n_params()          # không có expert nằm idle
    assert dense.compute_ratio_vs_dense() > sparse.compute_ratio_vs_dense() * 1.5
    assert abs(sparse.compute_ratio_vs_dense() - 1.724) < 0.01  # số đã công bố không đổi

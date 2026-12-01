"""Demo Gradio (KE_HOACH §8) — 3 panel: sinh văn bản · NIAH · so sánh 4 chế độ lượng hóa.

Yêu cầu §8 đã bám sát: nút **bật/tắt KV cache** in **tokens/s và VRAM trực tiếp**, và panel quant
so sánh 4 chế độ trên CÙNG một prompt.

Chạy:
    ./.venv/bin/python -m src.cli demo --ckpt out/longctx-linear/best.pt --port 7860
Rồi mở http://127.0.0.1:7860 trên máy đó (hoặc `--share` để có link ngoài, cần mạng).
"""

from __future__ import annotations

import random
from pathlib import Path

import torch

from src.eval.common import PeakVRAM, load_model, weight_bytes
from src.eval.niah import QUESTION, is_correct, make_probe, sentence_pool
from src.eval.quant import MODES, calibrate, quant_report, quantize_model
from src.generate.decode import generate_timed
from src.tokenizer.bpe import BPE

_CACHE_NOTE = {True: "KV cache **BẬT** (mỗi bước feed đúng 1 token)",
               False: "KV cache **TẮT** (mỗi bước feed lại cả chuỗi) — chậm hơn rõ, xem bảng 2"}


class DemoEngine:
    """Giữ model đã nạp theo (dtype, chế độ lượng hóa) để không nạp lại mỗi lần bấm nút."""

    def __init__(self, ckpt: str | Path, device: str = "auto",
                 data_dir: str | Path | None = "out/data/base512",
                 bpe_path: str | Path | None = "out/data/base512/bpe.json") -> None:
        self.ckpt = Path(ckpt)
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.data_dir = Path(data_dir) if data_dir else None
        if not bpe_path and self.data_dir:
            bpe_path = self.data_dir / "bpe.json"
        self.bpe = BPE.load(bpe_path)
        self.model, self.cfg, self.meta = load_model(self.ckpt, self.device, torch.float16)
        self._pool: list[str] | None = None
        self._models: dict[str, tuple[torch.nn.Module, dict]] = {}

    # ----------------------------------------------------------------- model
    def get(self, mode: str) -> tuple[torch.nn.Module, dict]:
        if mode not in self._models:
            base = load_model(self.ckpt, self.device, torch.float16)[0]
            if mode == "none":
                got, rep = base, {"weights_mb": weight_bytes(base) / 2**20}
            else:
                scales = self._calibrate(base) if mode == "int8_static" else None
                q = quantize_model(base, mode, scales).eval()
                rep = quant_report(base, q, mode)
                got = q
            self._models[mode] = (got.to(self.device), rep)
        return self._models[mode]

    def _calibrate(self, base: torch.nn.Module) -> dict[str, float]:
        from src.data.streams import MemmapStream

        if not self.data_dir or not (self.data_dir / "valid.bin").exists():
            raise RuntimeError("int8_static cần `--data-dir` có valid.bin để hiệu chuẩn")
        st = MemmapStream(self.data_dir, 512, 1, 1337, "cpu", "valid")
        return calibrate(base, st, n_batches=8, device=self.device)

    # ------------------------------------------------------------ pool câu thật
    def pool(self) -> list[str]:
        if self._pool is None:
            if self.data_dir and (self.data_dir / "valid.bin").exists():
                self._pool = sentence_pool(self.bpe, self.data_dir, n_tokens=150_000,
                                           verbose=False)
            else:
                self._pool = ["The quick brown fox jumps over the lazy dog while the rain "
                              "falls softly down on the old blue house near the field."] * 60
        return self._pool

    # ------------------------------------------------------------- sinh văn bản
    def generate(self, prompt: str, max_new: int, temperature: float, use_cache: bool,
                 mode: str = "none") -> tuple[str, dict]:
        model, rep = self.get(mode)
        ids = self.bpe.encode(prompt)
        room = max(8, int(max_new))
        ids = ids[-(self.cfg.block_size - room - 2):]              # chừa chỗ cho phần sinh
        idx = torch.tensor([ids], dtype=torch.long, device=self.device)
        with PeakVRAM(self.device) as peak:
            out, stats = generate_timed(model, idx, room, temperature, use_cache)
        stats["peak_vram_mb"] = peak.mib
        stats["weights_mb"] = rep.get("weights_mb", 0.0)
        stats["quant"] = mode
        tail = self.bpe.decode([int(v) for v in out[0, len(ids):]])
        return prompt + tail, stats

    # --------------------------------------------------------------------- NIAH
    def make_probe(self, length: int, depth: float, seed: int = 1337) -> dict:
        block = min(self.cfg.block_size, int(length))
        return make_probe(self.pool(), random.Random(f"{seed}|{length}|{depth}"),
                          int(length), float(depth), block, self.bpe)

    def ask_probe(self, probe: dict, mode: str = "none", max_new: int = 24) -> tuple[bool, str, dict]:
        model, rep = self.get(mode)
        idx = torch.tensor([probe["input_ids"]], dtype=torch.long, device=self.device)
        with PeakVRAM(self.device) as peak:
            out, stats = generate_timed(model, idx, max_new, 0.0, True)
        stats["peak_vram_mb"] = peak.mib
        stats["weights_mb"] = rep.get("weights_mb", 0.0)
        ans = self.bpe.decode([int(v) for v in out[0, idx.shape[1]:]]).strip()
        return is_correct(ans, probe), ans, stats


# ---------------------------------------------------------------------- UI
def build_ui(engine: DemoEngine):
    import gradio as gr

    def fmt_stats(stats: dict, use_cache: bool) -> str:
        return (
            f"**{_CACHE_NOTE[use_cache]}**\n\n"
            "| chỉ số | giá trị |\n|---|---|\n"
            f"| lượng hóa | `{stats['quant']}` |\n"
            f"| prompt / sinh | {stats['n_prompt']} / {stats['n_gen']} token |\n"
            f"| **tokens/s (decode)** | **{stats['decode_tokens_per_s']:.1f}** |\n"
            f"| TTFT (prefill) | {stats['ttft_ms']:.1f} ms |\n"
            f"| TPOT (mỗi token) | {stats['tpot_ms']:.2f} ms |\n"
            f"| **VRAM peak** | **{stats['peak_vram_mb']:.1f} MB** |\n"
            f"| KV cache đã cấp phát | {stats['kv_mb']:.1f} MB |\n"
            f"| weights | {stats['weights_mb']:.1f} MB |\n"
        )

    def on_generate(prompt, mode, use_cache, max_new, temperature):
        text, stats = engine.generate(prompt, int(max_new), float(temperature), bool(use_cache), mode)
        return text, fmt_stats(stats, bool(use_cache))

    def on_make_probe(length, depth):
        p = engine.make_probe(int(length), float(depth))
        head = (f"**Needle:** `{p['needle']}`\n\n"
                f"Vị trí: câu thứ **{p['needle_index']}/{p['n_sentence']}** (depth={p['depth']:.1f}) · "
                f"prompt **{p['n_tokens']} token** · đáp án đúng: `{p['answer']}`")
        return head, p["prompt"] + "\n" + QUESTION, p

    def on_ask(probe, mode):
        if not probe:
            return "Bấm **Tạo probe** trước."
        ok, ans, s = engine.ask_probe(probe, mode)
        return (f"{'✅ ĐÚNG' if ok else '❌ SAI'} — model trả lời: `{ans[:120]}`\n\n"
                f"Đáp án đúng: `{probe['answer']}` · {s['decode_tokens_per_s']:.1f} tok/s · "
                f"VRAM peak {s['peak_vram_mb']:.1f} MB · prompt {s['n_prompt']} token")

    def on_compare(prompt, max_new):
        lines = ["| chế độ | tokens/s | TPOT (ms) | VRAM peak (MB) | weights (MB) | đoạn sinh |",
                 "|---|---|---|---|---|---|"]
        for m in MODES:
            try:
                text, s = engine.generate(prompt, int(max_new), 0.0, True, m)
                tail = text[len(prompt):][:60].replace("\n", " ")
                lines.append(f"| `{m}` | {s['decode_tokens_per_s']:.1f} | {s['tpot_ms']:.2f} "
                             f"| {s['peak_vram_mb']:.1f} | {s['weights_mb']:.1f} | {tail} |")
            except Exception as e:
                lines.append(f"| `{m}` | lỗi | — | — | — | {type(e).__name__}: {str(e)[:90]} |")
        return "\n".join(lines)

    with gr.Blocks(title="capstone-moe-longctx") as ui:
        gr.Markdown(
            f"# MoE · Long-context · Quant — demo `{engine.ckpt.name}`\n"
            f"{engine.cfg.n_layer} lớp, d_model={engine.cfg.d_model}, GQA "
            f"{engine.cfg.n_head}/{engine.cfg.n_kv_head}, block={engine.cfg.block_size}, "
            f"MoE={'có' if engine.cfg.use_moe else 'không'} · device=`{engine.device}` · "
            f"weights fp16={weight_bytes(engine.model) / 2**20:.1f} MB")

        with gr.Tab("Sinh văn bản"):
            prompt = gr.Textbox(label="Prompt", value="Once upon a time in a small village,")
            with gr.Row():
                with gr.Column(scale=3):
                    out = gr.Textbox(label="Văn bản sinh ra", lines=12)
                with gr.Column(scale=2):
                    mode = gr.Dropdown(list(MODES), value="none", label="Lượng hóa",
                                       info="int8_static cần --data-dir để hiệu chuẩn")
                    cache = gr.Checkbox(value=True, label="Bật KV cache",
                                        info="tắt để thấy chênh tokens/s (bảng 2)")
                    max_new = gr.Slider(8, min(512, engine.cfg.block_size), value=128, step=8,
                                        label="Số token sinh thêm")
                    temp = gr.Slider(0.0, 1.5, value=0.0, step=0.05, label="Temperature (0 = greedy)")
                    gen_btn = gr.Button("Sinh", variant="primary")
            stats = gr.Markdown()
            gen_btn.click(on_generate, [prompt, mode, cache, max_new, temp], [out, stats])

        with gr.Tab("Needle-in-a-Haystack"):
            with gr.Row():
                length = gr.Slider(64, engine.cfg.block_size, value=min(512, engine.cfg.block_size),
                                   step=64, label="Độ dài ngữ cảnh (token)")
                depth = gr.Slider(0.0, 1.0, value=0.5, step=0.1,
                                  label="Vị trí needle (0 = đầu, 1 = cuối)")
                qmode = gr.Dropdown(list(MODES), value="none", label="Lượng hóa")
                mk_btn = gr.Button("Tạo probe", variant="primary")
            needle_md = gr.Markdown()
            ctx = gr.Textbox(label="Ngữ cảnh đã chèn needle (kèm câu hỏi)", lines=10)
            ask_btn = gr.Button("Hỏi model", variant="primary")
            verdict = gr.Markdown()
            probe_state = gr.State()
            mk_btn.click(on_make_probe, [length, depth], [needle_md, ctx, probe_state])
            ask_btn.click(on_ask, [probe_state, qmode], verdict)

        with gr.Tab("So sánh 4 chế độ lượng hóa"):
            gr.Markdown("Cùng một prompt, chạy lần lượt `none` (fp16) / `int8_dynamic` / "
                        "`int8_static` / `fp8_static`. Số dưới đây là **đo thật** trên card đang chạy. "
                        "Lưu ý: đường tính toán là fake-quant nên tokens/s KHÔNG phản ánh kernel "
                        "INT8/FP8 thật (xem Limitations trong báo cáo).")
            qprompt = gr.Textbox(label="Prompt", value="Once upon a time in a small village,")
            qmax = gr.Slider(8, 128, value=32, step=8, label="Số token sinh thêm")
            cmp_btn = gr.Button("So sánh", variant="primary")
            qout = gr.Markdown()
            cmp_btn.click(on_compare, [qprompt, qmax], qout)

    return ui


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser("demo Gradio (KE_HOACH §8)")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-dir", default="out/data/base512")
    ap.add_argument("--bpe", default=None)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--browser", action="store_true", help="tự mở trình duyệt")
    a = ap.parse_args(argv)

    try:
        import gradio  # noqa: F401
    except ImportError:
        print("Thiếu gradio: ./.venv/bin/pip install gradio", flush=True)
        return 1

    eng = DemoEngine(a.ckpt, a.device, a.data_dir, a.bpe)
    ui = build_ui(eng)
    print(f"[demo] mở http://127.0.0.1:{a.port} (Ctrl+C để thoát)", flush=True)
    ui.launch(server_name="127.0.0.1", server_port=a.port, share=a.share,
              inbrowser=a.browser)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

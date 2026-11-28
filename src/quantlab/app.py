"""QuantLab — Gradio web UI for quantizing local language models."""
from __future__ import annotations

from pathlib import Path

import gradio as gr

from quantlab import __version__, core

B_GGUF = "GGUF (llama.cpp) — CPU/GPU, Ollama & LM Studio"
B_BNB = "BitsAndBytes — NF4 / FP4 / INT8 (NVIDIA GPU)"
B_GPTQ = "GPTQ (gptqmodel) — NVIDIA GPU"
BACKENDS = [B_GGUF, B_BNB, B_GPTQ]


def on_backend(b: str):
    return (gr.update(visible=b == B_GGUF),
            gr.update(visible=b == B_BNB),
            gr.update(visible=b == B_GPTQ))


def on_estimate(source: str, token: str) -> str:
    if not source.strip():
        raise gr.Error("Enter a model first")
    return core.size_table(source, token)


def on_run(source, token, backend, gguf_types, imatrix,
           bnb_mode, bnb_dtype, bnb_dq, trust,
           gptq_bits, gptq_group, gptq_n, calib):
    if not source.strip():
        raise gr.Error("Enter a Hugging Face repo id or a local path")
    if backend == B_GGUF:
        fn, kw = core.quantize_gguf, dict(source=source, qtypes=gguf_types, token=token,
                                          imatrix=imatrix or "")
    elif backend == B_BNB:
        fn, kw = core.quantize_bnb, dict(source=source, mode=bnb_mode, compute_dtype=bnb_dtype,
                                         double_quant=bnb_dq, trust_remote_code=trust, token=token)
    else:
        fn, kw = core.quantize_gptq, dict(source=source, bits=int(gptq_bits), group_size=int(gptq_group),
                                          n_samples=int(gptq_n), calib_file=calib or "", token=token)
    for text, res in core.run_job(fn, **kw):
        if res is None:
            yield text, gr.update(), gr.update()
        else:
            files = "\n".join(f"{p}  ({core.human(core.folder_size(Path(p)))})" for p in res)
            yield text, files, gr.update(choices=core.list_outputs(), value=res[-1])


def on_refresh():
    return gr.update(choices=core.list_outputs())


def on_test(path, prompt, max_tokens):
    if not path:
        raise gr.Error("Select a model")
    yield "⏳ Loading model and generating..."
    try:
        yield core.chat_test(path, prompt, int(max_tokens))
    except Exception as e:  # noqa: BLE001
        yield f"❌ {type(e).__name__}: {e}"


def on_upload(path, repo, token, private):
    if not path or not repo:
        raise gr.Error("Select a model and enter a target repo name")
    for text, _ in core.run_job(core.upload_to_hub, path=path, repo_id=repo, token=token, private=private):
        yield text


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="QuantLab", theme=gr.themes.Soft()) as demo:
        gr.Markdown(f"# 🧪 QuantLab  <small>v{__version__}</small>\n"
                    "Quantize local language models with a graphical interface.")

        with gr.Tab("⚙️ Quantize"):
            with gr.Row():
                source = gr.Textbox(label="Model (Hugging Face repo id, local folder, or .gguf file)",
                                    placeholder="Qwen/Qwen2.5-1.5B-Instruct  or  /path/to/model", scale=3)
                token = gr.Textbox(label="HF token (optional)", type="password", scale=1)
            backend = gr.Radio(BACKENDS, value=B_GGUF, label="Method")

            with gr.Group(visible=True) as g_gguf:
                gguf_types = gr.CheckboxGroup(list(core.GGUF_TYPES), value=["Q4_K_M"],
                                              label="GGUF types (select several to build them all)")
                imatrix = gr.Textbox(label="imatrix file (optional — better quality at low bit-widths)")
            with gr.Group(visible=False) as g_bnb:
                with gr.Row():
                    bnb_mode = gr.Dropdown(["NF4", "FP4", "INT8"], value="NF4", label="Mode")
                    bnb_dtype = gr.Dropdown(["bfloat16", "float16"], value="bfloat16", label="Compute dtype")
                with gr.Row():
                    bnb_dq = gr.Checkbox(True, label="Double quantization")
                    trust = gr.Checkbox(False, label="trust_remote_code")
            with gr.Group(visible=False) as g_gptq:
                with gr.Row():
                    gptq_bits = gr.Dropdown([2, 3, 4, 8], value=4, label="Bits")
                    gptq_group = gr.Dropdown([32, 64, 128], value=128, label="Group size")
                    gptq_n = gr.Slider(64, 2048, value=256, step=64, label="Calibration samples")
                calib = gr.Textbox(label="Calibration text file (optional; default: wikitext-2) — "
                                         "use your own language/domain for better results")

            backend.change(on_backend, backend, [g_gguf, g_bnb, g_gptq])

            with gr.Row():
                btn_est = gr.Button("📏 Estimate sizes")
                btn_run = gr.Button("🚀 Start quantization", variant="primary")
            est = gr.Markdown()
            log = gr.Textbox(label="Log", lines=14, max_lines=14, autoscroll=True, interactive=False)
            result = gr.Textbox(label="Output files", lines=3, interactive=False)

        with gr.Tab("💬 Test model"):
            with gr.Row():
                model_dd = gr.Dropdown(choices=core.list_outputs(), allow_custom_value=True,
                                       label="Quantized model (or any path)", scale=4)
                btn_ref = gr.Button("🔄 Refresh", scale=1)
            prompt = gr.Textbox(label="Prompt", value="Hello! Introduce yourself in two sentences.", lines=3)
            max_tok = gr.Slider(16, 1024, value=200, step=16, label="Max new tokens")
            btn_test = gr.Button("▶️ Generate", variant="primary")
            answer = gr.Textbox(label="Reply", lines=8, interactive=False)

        with gr.Tab("☁️ Upload to Hub"):
            repo = gr.Textbox(label="Target repo", placeholder="username/model-name-GGUF")
            up_token = gr.Textbox(label="HF token (write access)", type="password")
            private = gr.Checkbox(True, label="Private repo")
            btn_up = gr.Button("⬆️ Upload selected model", variant="primary")
            up_log = gr.Textbox(label="Log", lines=6, interactive=False)

        btn_est.click(on_estimate, [source, token], est)
        btn_run.click(on_run,
                      [source, token, backend, gguf_types, imatrix, bnb_mode, bnb_dtype, bnb_dq, trust,
                       gptq_bits, gptq_group, gptq_n, calib],
                      [log, result, model_dd])
        btn_ref.click(on_refresh, None, model_dd)
        btn_test.click(on_test, [model_dd, prompt, max_tok], answer)
        btn_up.click(on_upload, [model_dd, repo, up_token, private], up_log)
    return demo


def main(argv: list[str] | None = None) -> None:
    import argparse

    ap = argparse.ArgumentParser(prog="quantlab", description="QuantLab — LLM quantization GUI")
    ap.add_argument("--host", default="127.0.0.1", help="bind address (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=7860, help="port (default: 7860)")
    ap.add_argument("--share", action="store_true", help="create a public Gradio link")
    ap.add_argument("--no-browser", action="store_true", help="do not open a browser tab")
    ap.add_argument("--version", action="version", version=f"quantlab {__version__}")
    args = ap.parse_args(argv)
    build_ui().queue().launch(server_name=args.host, server_port=args.port,
                              share=args.share, inbrowser=not args.no_browser)


if __name__ == "__main__":
    main()

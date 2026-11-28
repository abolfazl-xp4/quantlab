<p align="center">
  <img src="docs/images/banner.svg" alt="QuantLab — quantize local LLMs with a GUI" width="100%">
</p>

<p align="center">
  <a href="https://github.com/abolfazl-xp4/quantlab/actions/workflows/ci.yml"><img src="https://github.com/abolfazl-xp4/quantlab/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License: MIT"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-3776ab.svg" alt="Python 3.10+">
  <a href="CONTRIBUTING.md"><img src="https://img.shields.io/badge/PRs-welcome-brightgreen.svg" alt="PRs welcome"></a>
</p>

<p align="center">
  <b>English</b> · <a href="README.fa.md">فارسی</a>
</p>

**QuantLab** is a small web app that lets you shrink open-weight language models without touching the command
line. Pick a model (Hugging Face repo, local folder, or `.gguf` file), choose a method, press a button, and get
a quantized model that runs on much less memory.

<p align="center">
  <img src="docs/images/ui-mockup.png" alt="QuantLab UI (illustrative mockup)" width="85%">
</p>

## Features

- **Three quantization backends**
  - **GGUF** via [llama.cpp](https://github.com/ggml-org/llama.cpp) — `Q2_K` … `Q8_0`, several types in one run,
    optional *imatrix*; works with Ollama, LM Studio, llama.cpp, KoboldCpp.
  - **BitsAndBytes** — NF4 / FP4 / INT8 (NVIDIA GPU).
  - **GPTQ** via [GPTQModel](https://github.com/ModelCloud/GPTQModel) — custom calibration text supported, so you
    can calibrate on your own language or domain.
- **Any source**: Hugging Face repo id (gated models via token), local Hugging Face-format folder, or an
  existing `.gguf` file (requantize).
- **Size estimator** — see the expected file size of every format *before* you start.
- **Live logs** streamed to the browser while the job runs.
- **Built-in smoke test** — chat with the quantized model right in the UI.
- **One-click upload** to the Hugging Face Hub.
- **Docker image** and a `quantlab` command.

<p align="center">
  <img src="docs/images/size-comparison.png" alt="Estimated model size by GGUF type" width="75%">
</p>

## Quick start

### Requirements

- Python 3.10+
- For GGUF: `git`, `cmake` and a C/C++ compiler (to build llama.cpp)
- For BitsAndBytes / GPTQ: an NVIDIA GPU with CUDA

### Install

```bash
git clone https://github.com/abolfazl-xp4/quantlab.git
cd quantlab
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate

pip install -e .                  # core + GGUF backend
# pip install -e ".[bnb]"         # + BitsAndBytes
# pip install -e ".[gptq]"        # + GPTQ
# pip install -e ".[all]"         # everything (also llama-cpp-python for the Test tab with GGUF)

bash scripts/setup_llamacpp.sh    # builds llama.cpp (GGUF only). GPU build: CUDA=ON bash scripts/setup_llamacpp.sh
```

### Run

```bash
quantlab                 # opens http://127.0.0.1:7860
quantlab --port 8080 --no-browser
```

### Docker (CPU, GGUF)

```bash
docker build -t quantlab .
docker run --rm -p 7860:7860 -v "$PWD/data:/data" quantlab
```

## Which method should I use?

| I want to…                                        | Use                               |
|---------------------------------------------------|-----------------------------------|
| Run on CPU / Apple Silicon / Ollama / LM Studio   | **GGUF** `Q4_K_M` (default)       |
| Better quality, still small                       | GGUF `Q5_K_M` or `Q6_K`           |
| Fine-tune with QLoRA or load with `transformers`  | **BitsAndBytes** NF4              |
| Fast GPU inference (e.g. with vLLM)               | **GPTQ** 4-bit                    |

## How it works

<p align="center">
  <img src="docs/images/architecture.svg" alt="QuantLab architecture" width="100%">
</p>

`core.py` contains all logic (no UI code), `app.py` is a thin Gradio layer. Long jobs run in a worker thread and
stream their log lines back to the browser.

## Configuration

| Environment variable | Default        | Meaning                                  |
|----------------------|----------------|------------------------------------------|
| `QUANTLAB_HOME`      | `./workspace`  | Where downloaded models and outputs live |
| `LLAMA_CPP_DIR`      | `./llama.cpp`  | Location of the llama.cpp checkout       |

Command-line flags: `--host`, `--port`, `--share`, `--no-browser`, `--version`.

## Development

```bash
pip install -e ".[dev]"
pre-commit install
pytest -q
ruff check .
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for the full guide, including how to add a new backend.

## Roadmap

- [ ] AWQ backend
- [ ] Generate an *imatrix* from the UI
- [ ] Headless CLI (`quantlab run --model … --method gguf --type Q4_K_M`)
- [ ] Persian (and other) UI translations
- [ ] Perplexity comparison between original and quantized models

Ideas welcome — open an issue!

## Notes & limitations

- Quantization needs roughly the memory of the original (16-bit) model; GGUF conversion is the most
  memory-friendly option.
- GGUF conversion only supports architectures that llama.cpp supports.
- Gated models (e.g. Llama) need a Hugging Face token and an accepted license.
- Quantization always costs some quality — test the result on your own prompts.
- The UI image above is an illustrative mockup; size numbers are estimates (`parameters × bits-per-weight ÷ 8`).

## Acknowledgements

[llama.cpp](https://github.com/ggml-org/llama.cpp) · [Hugging Face Transformers & Hub](https://huggingface.co) ·
[bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes) ·
[GPTQModel](https://github.com/ModelCloud/GPTQModel) · [Gradio](https://gradio.app)

## License

[MIT](LICENSE)

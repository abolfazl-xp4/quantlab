# Contributing to QuantLab

Thanks for your interest! Bug reports, ideas, docs fixes and new backends are all welcome.

## Getting started

```bash
git clone https://github.com/abolfazl-xp4/quantlab.git
cd quantlab
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pre-commit install
```

Run the app with `python -m quantlab`. For GGUF work you also need llama.cpp: `bash scripts/setup_llamacpp.sh`.

## Workflow

1. Open an issue (or comment on an existing one) before starting large changes.
2. Create a branch: `git checkout -b feat/my-change`.
3. Make your change with tests.
4. Run the checks:
   ```bash
   ruff check .
   pytest -q
   ```
5. Open a pull request using the template. Keep PRs focused and small when possible.

## Project layout

```
src/quantlab/core.py   quantization backends, download, test, upload (no UI code)
src/quantlab/app.py    Gradio UI + `quantlab` command
tests/                 unit tests (no GPU / network required)
scripts/               helper scripts (llama.cpp setup)
docs/images/           README images
```

## Adding a new quantization backend

1. Add a `quantize_<name>(source, ..., *, log)` function in `core.py`. Import heavy libraries **inside** the
   function so the package stays importable without them. Return a list of output paths.
2. Add its options to `app.py` (a new `gr.Group`, an entry in `BACKENDS`, and a branch in `on_run`).
3. Add an optional dependency group in `pyproject.toml` and document it in the README.
4. Add unit tests for any pure logic.

## Style

- Python 3.10+, formatted/linted with [ruff](https://docs.astral.sh/ruff/) (line length 110).
- Keep UI strings in English.
- Never commit models, tokens or the `workspace/` directory.

By contributing you agree that your contributions are licensed under the MIT License.

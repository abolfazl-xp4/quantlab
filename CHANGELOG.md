# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.1.0] - 2026-11-28

### Added
- Gradio web UI with Quantize, Test model and Upload to Hub tabs.
- GGUF backend (llama.cpp): multiple quant types in one run, imatrix support, requantizing `.gguf` inputs.
- BitsAndBytes backend: NF4, FP4 and INT8.
- GPTQ backend (gptqmodel) with custom calibration text.
- Hugging Face download (with token support for gated models) and local model paths.
- Output size estimator, live log streaming, `quantlab` command-line launcher.
- Docker image, CI (ruff + pytest on Python 3.10–3.12), issue/PR templates.

# CPU image: GGUF quantization works out of the box.
# For BitsAndBytes / GPTQ you need a CUDA base image and `pip install ".[all]"`.
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
        git build-essential cmake curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY scripts ./scripts
RUN pip install --no-cache-dir . 

# Build llama.cpp (convert script + llama-quantize)
RUN bash scripts/setup_llamacpp.sh

ENV LLAMA_CPP_DIR=/app/llama.cpp \
    QUANTLAB_HOME=/data
VOLUME /data
EXPOSE 7860

CMD ["quantlab", "--host", "0.0.0.0", "--no-browser"]

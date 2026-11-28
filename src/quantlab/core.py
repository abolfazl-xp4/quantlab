"""QuantLab core: quantization backends (GGUF / BitsAndBytes / GPTQ), download, test, upload."""
from __future__ import annotations

import os
import queue
import shutil
import subprocess
import sys
import threading
import traceback
from pathlib import Path
from typing import Callable, Iterator, Optional

# Directories can be overridden with environment variables:
#   QUANTLAB_HOME  -> where models/ and outputs/ live (default: ./workspace)
#   LLAMA_CPP_DIR  -> llama.cpp checkout (default: ./llama.cpp)
WORK = Path(os.environ.get("QUANTLAB_HOME", Path.cwd() / "workspace")).resolve()
MODELS_DIR = WORK / "models"
OUT_DIR = WORK / "outputs"
LLAMA_CPP = Path(os.environ.get("LLAMA_CPP_DIR", Path.cwd() / "llama.cpp")).resolve()

Log = Callable[[str], None]

# GGUF quant type -> (approx. bits per weight, description)
GGUF_TYPES: dict[str, tuple[float, str]] = {
    "Q2_K": (2.6, "Smallest, noticeable quality loss"),
    "Q3_K_M": (3.9, "Small, medium quality"),
    "Q4_0": (4.5, "Legacy, fast"),
    "Q4_K_M": (4.85, "Recommended: best size/quality balance"),
    "Q5_K_M": (5.7, "High quality, medium size"),
    "Q6_K": (6.6, "Near-lossless"),
    "Q8_0": (8.5, "Practically identical to the original"),
    "F16": (16.0, "No quantization (GGUF conversion only)"),
}


def ensure_dirs() -> None:
    """Create the workspace directories (called lazily, not at import time)."""
    for d in (MODELS_DIR, OUT_DIR):
        d.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------------ helpers
def run_job(fn: Callable, **kw) -> Iterator[tuple[str, object]]:
    """Run ``fn(log=..., **kw)`` in a thread; yield (log_text, None) while it runs
    and (log_text, result) once at the end (result is None if it failed)."""
    q: "queue.Queue[Optional[str]]" = queue.Queue()
    res: dict = {}

    def log(msg: str) -> None:
        q.put(str(msg))

    def target() -> None:
        try:
            res["v"] = fn(log=log, **kw)
        except BaseException as e:  # noqa: BLE001
            log(f"\n❌ Error: {type(e).__name__}: {e}")
            log(traceback.format_exc())
            res["v"] = None
        finally:
            q.put(None)

    threading.Thread(target=target, daemon=True).start()
    lines: list[str] = []
    while True:
        try:
            item = q.get(timeout=0.5)
        except queue.Empty:
            continue
        if item is None:
            break
        lines.append(item)
        yield "\n".join(lines[-400:]), None
    yield "\n".join(lines[-400:]), res.get("v")


def run_cmd(cmd: list, log: Log, cwd: Optional[Path] = None) -> None:
    """Run a subprocess and stream its output to ``log``."""
    log("$ " + " ".join(str(c) for c in cmd))
    p = subprocess.Popen(
        [str(c) for c in cmd], cwd=cwd, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, bufsize=1,
    )
    assert p.stdout is not None
    for line in p.stdout:
        line = line.rstrip()
        if line:
            log(line)
    if p.wait() != 0:
        raise RuntimeError(f"command exited with code {p.returncode}")


def human(n: float) -> str:
    """Format a byte count, e.g. 1536 -> '1.50 KB'."""
    for u in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024:
            return f"{n:.2f} {u}"
        n /= 1024
    return f"{n:.2f} PB"


def folder_size(p: Path) -> int:
    if p.is_file():
        return p.stat().st_size
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def resolve_model(source: str, token: str, log: Log) -> Path:
    """Local path or Hugging Face repo id -> local folder/file."""
    source = source.strip()
    p = Path(source).expanduser()
    if p.exists():
        log(f"📂 Local model: {p}")
        return p
    log(f"⬇️  Downloading from Hugging Face: {source}")
    ensure_dirs()
    from huggingface_hub import snapshot_download

    local = snapshot_download(
        repo_id=source,
        token=token or None,
        local_dir=MODELS_DIR / source.replace("/", "__"),
        ignore_patterns=["*.msgpack", "*.h5", "*.onnx", "*.gguf", "original/*", "consolidated*"],
    )
    log(f"✅ Downloaded: {local}")
    return Path(local)


# ----------------------------------------------------------- size estimates
def estimate_params(source: str, token: str = "") -> Optional[float]:
    """Best-effort parameter count (None if it cannot be determined)."""
    try:
        p = Path(source.strip()).expanduser()
        if p.exists():
            if p.is_file():
                return None
            total = sum(f.stat().st_size for f in p.glob("*.safetensors"))
            return total / 2 if total else None  # assume 16-bit weights
        from huggingface_hub import HfApi

        info = HfApi().model_info(source.strip(), token=token or None)
        st = getattr(info, "safetensors", None)
        return float(st.total) if st else None
    except Exception:  # noqa: BLE001
        return None


def size_table_for(params: float) -> str:
    rows = [f"**Parameters:** ≈ {params / 1e9:.2f}B\n",
            "| Format | bits/weight | Est. size | Notes |", "|---|---|---|---|"]
    for name, (bpw, desc) in GGUF_TYPES.items():
        rows.append(f"| GGUF {name} | {bpw} | {human(params * bpw / 8)} | {desc} |")
    rows.append(f"| BnB NF4 / GPTQ-4bit | ≈4.5 | {human(params * 4.5 / 8)} | |")
    rows.append(f"| BnB INT8 | 8 | {human(params)} | |")
    return "\n".join(rows)


def size_table(source: str, token: str = "") -> str:
    params = estimate_params(source, token)
    if not params:
        return "⚠️ Could not determine the parameter count (only safetensors models are supported)."
    return size_table_for(params)


# --------------------------------------------------------------------- GGUF
def find_quantize_bin() -> Path:
    cands = [
        LLAMA_CPP / "build" / "bin" / "llama-quantize",
        LLAMA_CPP / "build" / "bin" / "Release" / "llama-quantize.exe",
        LLAMA_CPP / "build" / "bin" / "llama-quantize.exe",
    ]
    for c in cands:
        if c.exists():
            return c
    w = shutil.which("llama-quantize")
    if w:
        return Path(w)
    raise FileNotFoundError(
        "llama-quantize not found. Run `bash scripts/setup_llamacpp.sh` first (or set LLAMA_CPP_DIR)."
    )


def quantize_gguf(source: str, qtypes: list[str], token: str = "",
                  imatrix: str = "", *, log: Log) -> list[str]:
    if not qtypes:
        raise ValueError("Select at least one quantization type")
    model = resolve_model(source, token, log)
    is_gguf = model.is_file() and model.suffix == ".gguf"
    base = model.stem if is_gguf else model.name
    ensure_dirs()
    out_dir = OUT_DIR / f"{base}-GGUF"
    out_dir.mkdir(parents=True, exist_ok=True)

    if is_gguf:
        f16 = model
        log("ℹ️ Input is already GGUF → requantizing (quality may degrade further)")
    else:
        f16 = out_dir / f"{base}-F16.gguf"
        if not f16.exists():
            convert = LLAMA_CPP / "convert_hf_to_gguf.py"
            if not convert.exists():
                raise FileNotFoundError(
                    "convert_hf_to_gguf.py not found. Run `bash scripts/setup_llamacpp.sh`."
                )
            log("🔄 Converting HF → GGUF (F16)...")
            run_cmd([sys.executable, convert, model, "--outfile", f16, "--outtype", "f16"], log)

    outputs: list[str] = []
    qbin = find_quantize_bin() if any(q != "F16" for q in qtypes) else None
    for q in qtypes:
        if q == "F16":
            outputs.append(str(f16))
            continue
        out = out_dir / f"{base}-{q}.gguf"
        log(f"⚙️  Quantizing → {q}")
        cmd: list = [qbin]
        if imatrix:
            cmd += ["--imatrix", imatrix]
        if is_gguf:
            cmd += ["--allow-requantize"]
        cmd += [f16, out, q]
        run_cmd(cmd, log)
        log(f"✅ {out.name}: {human(out.stat().st_size)}")
        outputs.append(str(out))
    return outputs


# ------------------------------------------------------------- BitsAndBytes
def quantize_bnb(source: str, mode: str, compute_dtype: str, double_quant: bool,
                 trust_remote_code: bool, token: str = "", *, log: Log) -> list[str]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise RuntimeError("BitsAndBytes needs an NVIDIA GPU (CUDA). Use GGUF for CPU-only machines.")
    model_dir = resolve_model(source, token, log)
    dt = {"bfloat16": torch.bfloat16, "float16": torch.float16}[compute_dtype]
    if mode == "INT8":
        cfg = BitsAndBytesConfig(load_in_8bit=True)
    else:
        cfg = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type=mode.lower(),
            bnb_4bit_compute_dtype=dt, bnb_4bit_use_double_quant=double_quant,
        )
    log(f"⚙️  Loading with {mode} ...")
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, quantization_config=cfg, device_map="auto",
        trust_remote_code=trust_remote_code, token=token or None,
    )
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=trust_remote_code)
    ensure_dirs()
    out = OUT_DIR / f"{model_dir.name}-bnb-{mode.lower()}"
    log("💾 Saving...")
    model.save_pretrained(out, safe_serialization=True)
    tok.save_pretrained(out)
    log(f"✅ {out.name}: {human(folder_size(out))}")
    return [str(out)]


# --------------------------------------------------------------------- GPTQ
def load_calibration(path: str, n: int) -> list[str]:
    """Calibration texts from a user file (paragraphs) or wikitext-2 by default."""
    if path:
        text = Path(path).read_text(encoding="utf-8")
        chunks = [c.strip() for c in text.split("\n\n") if len(c.strip()) > 100]
        if not chunks:
            raise ValueError("Calibration file has no paragraphs longer than 100 characters")
        return chunks[:n]
    from datasets import load_dataset

    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    return [t for t in ds["text"] if len(t) > 200][:n]


def quantize_gptq(source: str, bits: int, group_size: int, n_samples: int,
                  calib_file: str, token: str = "", *, log: Log) -> list[str]:
    try:
        from gptqmodel import GPTQModel, QuantizeConfig
    except ImportError as e:
        raise RuntimeError("gptqmodel is not installed: pip install gptqmodel") from e

    model_dir = resolve_model(source, token, log)
    log("📚 Preparing calibration data...")
    calib = load_calibration(calib_file, n_samples)
    log(f"   {len(calib)} samples")
    model = GPTQModel.load(str(model_dir), QuantizeConfig(bits=bits, group_size=group_size))
    log("⚙️  Running GPTQ (this can take a while)...")
    model.quantize(calib, batch_size=2)
    ensure_dirs()
    out = OUT_DIR / f"{model_dir.name}-gptq-{bits}bit-g{group_size}"
    model.save(str(out))
    log(f"✅ {out.name}: {human(folder_size(out))}")
    return [str(out)]


# ------------------------------------------------------------ test / upload
def list_outputs() -> list[str]:
    """Quantized artifacts in the workspace: .gguf files and HF-format folders."""
    items: list[str] = []
    if not OUT_DIR.exists():
        return items
    items += [str(p) for p in sorted(OUT_DIR.rglob("*.gguf"))]
    items += [str(p) for p in sorted(OUT_DIR.iterdir()) if p.is_dir() and (p / "config.json").exists()]
    return items


def chat_test(path: str, prompt: str, max_tokens: int = 200) -> str:
    """Generate a short reply from a quantized model to sanity-check it."""
    p = Path(path)
    msgs = [{"role": "user", "content": prompt}]
    if p.suffix == ".gguf":
        try:
            from llama_cpp import Llama
        except ImportError as e:
            raise RuntimeError("To test GGUF models: pip install llama-cpp-python") from e
        llm = Llama(model_path=str(p), n_ctx=2048, n_gpu_layers=-1, verbose=False)
        out = llm.create_chat_completion(messages=msgs, max_tokens=max_tokens)
        return out["choices"][0]["message"]["content"]
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(p)
    model = AutoModelForCausalLM.from_pretrained(p, device_map="auto")
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                  return_tensors="pt", return_dict=True).to(model.device)
    out = model.generate(**ids, max_new_tokens=max_tokens)
    return tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)


def upload_to_hub(path: str, repo_id: str, token: str, private: bool, *, log: Log) -> str:
    from huggingface_hub import HfApi

    if not token:
        raise ValueError("A Hugging Face token with write access is required")
    api = HfApi(token=token)
    api.create_repo(repo_id, private=private, exist_ok=True)
    p = Path(path)
    log(f"⬆️  Uploading to {repo_id} ...")
    if p.is_file():
        api.upload_file(path_or_fileobj=str(p), path_in_repo=p.name, repo_id=repo_id)
    else:
        api.upload_folder(folder_path=str(p), repo_id=repo_id)
    url = f"https://huggingface.co/{repo_id}"
    log(f"✅ Done: {url}")
    return url

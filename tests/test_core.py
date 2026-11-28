import tempfile
from pathlib import Path

import pytest

from quantlab import core


def test_human_formats_bytes():
    assert core.human(512) == "512.00 B"
    assert core.human(1536) == "1.50 KB"
    assert core.human(5 * 1024**3) == "5.00 GB"


def test_gguf_types_are_sane():
    assert "Q4_K_M" in core.GGUF_TYPES
    bpw = [v[0] for v in core.GGUF_TYPES.values()]
    assert bpw == sorted(bpw), "types should be ordered from smallest to largest"


def test_size_table_for_7b():
    table = core.size_table_for(7e9)
    assert "7.00B" in table
    assert "GGUF Q4_K_M" in table
    # 7B * 4.85 bpw / 8 ≈ 3.9 GiB
    assert "3.95 GB" in table or "3.9" in table


def test_estimate_params_from_local_safetensors():
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "model.safetensors").write_bytes(b"\0" * 2000)  # 1000 fp16 params
        assert core.estimate_params(d) == 1000


def test_estimate_params_gguf_file_is_unknown():
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "m.gguf"
        f.write_bytes(b"x")
        assert core.estimate_params(str(f)) is None


def test_run_job_streams_logs_and_returns_result():
    def work(x, *, log):
        log("start")
        log(f"x={x}")
        return [x]

    outputs = list(core.run_job(work, x=3))
    assert "start" in outputs[-1][0] and "x=3" in outputs[-1][0]
    assert outputs[-1][1] == [3]


def test_run_job_reports_errors_without_raising():
    def boom(*, log):
        raise RuntimeError("nope")

    text, result = list(core.run_job(boom))[-1]
    assert result is None
    assert "nope" in text


def test_run_cmd_streams_output_and_fails_on_nonzero():
    lines: list[str] = []
    core.run_cmd(["python3", "-c", "print('hello')"], lines.append)
    assert "hello" in lines
    with pytest.raises(RuntimeError):
        core.run_cmd(["python3", "-c", "import sys; sys.exit(3)"], lambda _: None)


def test_load_calibration_from_file():
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "calib.txt"
        para = "word " * 40
        f.write_text(f"{para}\n\nshort\n\n{para}\n\n{para}", encoding="utf-8")
        assert len(core.load_calibration(str(f), 2)) == 2
        empty = Path(d) / "empty.txt"
        empty.write_text("tiny", encoding="utf-8")
        with pytest.raises(ValueError):
            core.load_calibration(str(empty), 5)


def test_quantize_gguf_requires_a_type():
    with pytest.raises(ValueError):
        core.quantize_gguf("whatever", [], log=lambda _: None)


def test_find_quantize_bin_missing(monkeypatch):
    monkeypatch.setattr(core, "LLAMA_CPP", Path("/nonexistent"))
    monkeypatch.setattr(core.shutil, "which", lambda _: None)
    with pytest.raises(FileNotFoundError):
        core.find_quantize_bin()


def test_list_outputs_handles_missing_workspace(monkeypatch):
    monkeypatch.setattr(core, "OUT_DIR", Path("/nonexistent/outputs"))
    assert core.list_outputs() == []

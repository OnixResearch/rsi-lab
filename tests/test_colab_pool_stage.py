"""Unit tests for the DEV-only `colab_pool_stage.py` Lattice leaf adapter."""

from __future__ import annotations

from pathlib import Path
import sys

_RSI_DIR = Path(__file__).resolve().parents[1] / "tools" / "nemotron-rsi"
if str(_RSI_DIR) not in sys.path:
    sys.path.insert(0, str(_RSI_DIR))

import colab_pool_stage as cps  # noqa: E402


def test_dev_only_guard_blocks_val_and_lockbox() -> None:
    cps.validate_dev_only_external_job(
        entrypoint="dev_sweep.py",
        code_dir=Path("/tmp/dev_sweep"),
        extra_args=("--lr", "2e-4"),
        label="dev_arm_1",
    )
    for bad in ("eval_confirm_manifest.jsonl", "blind_lockbox.py", "run_lockbox"):
        try:
            cps.validate_dev_only_external_job(
                entrypoint=bad,
                code_dir=Path("/tmp/x"),
            )
            raise AssertionError(f"expected E_EXTERNAL_VAL_FORBIDDEN for {bad}")
        except cps.ColabPoolStageError as exc:
            assert exc.code == "E_EXTERNAL_VAL_FORBIDDEN"


def test_parse_gpu_pool_result_line() -> None:
    out = (
        "[gpu-pool] acquired lease 01a2\n"
        '__GPU_POOL_RESULT__:{"exit_code": 0, "duration_secs": 6, "gpu_name": "NVIDIA A100-SXM4-40GB", "outputs": []}\n'
    )
    parsed = cps.parse_gpu_pool_result_line(out)
    assert parsed["exit_code"] == 0
    assert parsed["gpu_name"] == "NVIDIA A100-SXM4-40GB"
    assert cps.parse_gpu_pool_result_line("no marker") == {}
    dev_out = 'log\n__RSI_DEV_RESULT__:{"arm": "l4_uniform", "g0_passed": 8, "g1_passed": 12}\n'
    assert cps.parse_dev_result_line(dev_out) == {"arm": "l4_uniform", "g0_passed": 8, "g1_passed": 12}

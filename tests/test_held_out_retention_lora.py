# SPDX-License-Identifier: MIT OR Apache-2.0
"""Deterministic offline tests for Prereqs #4 & #8 (`held_out_retention.py` and `vllm_hot_lora.py`)."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import sys
import threading
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools" / "nemotron-rsi"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import held_out_retention as hor  # noqa: E402
from phase3c_synthesis_tasks import P3C_UNIFIED_MAX_TOKENS  # noqa: E402
import vllm_hot_lora as vhl  # noqa: E402


def _make_fake_vllm_server(
    served_models: list[str],
    *,
    completion_plan: list[tuple[str, int, str]] | None = None,
) -> tuple[ThreadingHTTPServer, str, list[dict[str, Any]]]:
    """Start a local ephemeral OpenAI-compatible mock vLLM server for offline retention tests."""
    seen_chat_requests: list[dict[str, Any]] = []
    lock = threading.Lock()
    plan_idx = {"i": 0}
    default_answers = {
        "37 * 29 - 143": "930",
        "1000 is divided by 37": "1",
        "1 to 25 inclusive": "325",
        "3x + 17 = 62": "15",
        "2^11 - 2^8": "1792",
        "84 and 126": "42",
    }

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/v1/models":
                body = json.dumps({"data": [{"id": m} for m in served_models]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0") or "0")
            raw = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
            req_json = json.loads(raw)
            if self.path == "/v1/chat/completions":
                with lock:
                    idx = plan_idx["i"]
                    plan_idx["i"] += 1
                    seen_chat_requests.append(req_json)
                user_text = ""
                for msg in req_json.get("messages", []):
                    if msg.get("role") == "user":
                        user_text = str(msg.get("content", ""))
                content = "0"
                for needle, ans in default_answers.items():
                    if needle in user_text:
                        content = ans
                        break
                comp_tokens = 12
                finish_reason = "stop"
                if completion_plan is not None and idx < len(completion_plan):
                    content, comp_tokens, finish_reason = completion_plan[idx]
                resp_obj = {
                    "model": req_json.get("model", served_models[0]),
                    "choices": [
                        {
                            "finish_reason": finish_reason,
                            "message": {"content": content},
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 24,
                        "completion_tokens": comp_tokens,
                    },
                }
                body = json.dumps(resp_obj).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    return server, f"http://127.0.0.1:{port}/v1", seen_chat_requests


def test_held_out_retention_explicit_lora_model_verified_and_sent() -> None:
    """Prereq #8: Explicit LoRA model present in /v1/models is sent on all 24 calls (never data[0])."""
    server, endpoint, seen = _make_fake_vllm_server(
        ["nemotron-base-30b", "B1_lora_adapter", "placebo_B1"]
    )
    try:
        res = hor.eval_held_out_retention_24(endpoint, model="B1_lora_adapter", max_workers=4)
    finally:
        server.shutdown()
        server.server_close()

    assert res["n_tasks"] == 24
    assert res["served_model"] == "B1_lora_adapter"
    assert res["length_stopped_count"] == 0
    assert res["truncation_rate"] == 0.0
    assert len(seen) == 24
    assert all(req["model"] == "B1_lora_adapter" for req in seen)


def test_held_out_retention_missing_model_fails_closed_no_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prereq #8: Missing explicit model or RSI_SERVED_MODEL raises E_MODEL_NOT_SERVED with zero chat calls."""
    server, endpoint, seen = _make_fake_vllm_server(["nemotron-base-30b", "B0_v58_blend"])
    try:
        with pytest.raises(RuntimeError, match="E_MODEL_NOT_SERVED"):
            hor.eval_held_out_retention_24(endpoint, model="B1_not_loaded", max_workers=2)
        assert seen == []

        # RSI_SERVED_MODEL env var is honored when model=None and fails closed if absent
        monkeypatch.setenv("RSI_SERVED_MODEL", "B2_missing_env")
        with pytest.raises(RuntimeError, match="E_MODEL_NOT_SERVED"):
            hor.eval_held_out_retention_24(endpoint, max_workers=2)
        assert seen == []

        # RSI_SERVED_MODEL selects served LoRA when present
        monkeypatch.setenv("RSI_SERVED_MODEL", "B0_v58_blend")
        res = hor.eval_held_out_retention_24(endpoint, max_workers=4)
        assert res["served_model"] == "B0_v58_blend"
        assert len(seen) == 24
        assert all(req["model"] == "B0_v58_blend" for req in seen)
    finally:
        server.shutdown()
        server.server_close()


def test_held_out_retention_raw_token_truncation_accounting() -> None:
    """Prereq #2/#8: Count length-stopped strictly from completion_tokens >= max_tokens OR finish_reason=='length'."""
    cap = int(P3C_UNIFIED_MAX_TOKENS)
    # 0: completion_tokens == cap with finish_reason="stop" -> MUST count as length-stopped!
    # 1: completion_tokens == 10 with finish_reason="length" -> MUST count as length-stopped!
    # 2: completion_tokens == cap + 5 with finish_reason="length" -> counts ONCE (no double count)!
    # 3..23: normal stop with 12 tokens -> not length-stopped.
    plan: list[tuple[str, int, str]] = [
        ("930", cap, "stop"),
        ("1", 10, "length"),
        ("325", cap + 5, "length"),
    ] + [("0", 12, "stop")] * 21

    server, endpoint, _ = _make_fake_vllm_server(["nemotron-base", "B1"], completion_plan=plan)
    try:
        res = hor.eval_held_out_retention_24(endpoint, model="B1", max_workers=1)
    finally:
        server.shutdown()
        server.server_close()

    assert res["served_model"] == "B1"
    assert res["length_stopped_count"] == 3
    assert res["truncation_rate"] == pytest.approx(3 / 24, rel=1e-5)


def test_held_out_retention_cli_model_flag_and_fail_closed(tmp_path: Path) -> None:
    """CLI `--model` flag passes explicit adapter ID and fails non-zero on missing model."""
    server, endpoint, seen = _make_fake_vllm_server(["nemotron-base", "B1_cli"])
    script = TOOLS_DIR / "held_out_retention.py"
    out_file = tmp_path / "ret24_cli.json"
    try:
        p_ok = subprocess.run(
            [sys.executable, str(script), "--endpoint", endpoint, "--model", "B1_cli", "--max-workers", "4", "--out", str(out_file)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert p_ok.returncode == 0, p_ok.stderr
        parsed = json.loads(p_ok.stdout)
        assert parsed["served_model"] == "B1_cli"
        assert parsed["length_stopped_count"] == 0
        assert parsed["truncation_rate"] == 0.0
        assert out_file.is_file()
        assert len(seen) == 24

        p_bad = subprocess.run(
            [sys.executable, str(script), "--endpoint", endpoint, "--model", "B_absent"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert p_bad.returncode != 0
        assert "E_MODEL_NOT_SERVED" in p_bad.stderr
    finally:
        server.shutdown()
        server.server_close()


def test_vllm_hot_lora_reset_prefix_cache_strict_and_require_reset() -> None:
    """Prereq #4 / W3: `require_reset=True` and `reset_prefix_cache_strict` ONLY accept HTTP 200."""
    # 1. HTTP 200 succeeds
    def _http_200(method: str, url: str, payload: Any, timeout_s: float) -> tuple[int, str]:
        assert method == "POST"
        assert url == "http://127.0.0.1:8101/reset_prefix_cache"
        return 200, ""

    assert vhl._try_reset_prefix_cache("http://127.0.0.1:8101/v1", http_fn=_http_200, timeout_s=5.0, require_reset=True) == "ok"
    assert vhl.reset_prefix_cache_strict("http://127.0.0.1:8101/v1", timeout_secs=5.0, http_fn=_http_200) == "ok"

    # 2. HTTP 404 / 405: legacy `require_reset=False` returns dev_endpoint_not_enabled,
    #    while `require_reset=True` & `reset_prefix_cache_strict` raise E_PREFIX_CACHE_RESET_FAILED!
    for bad_status in (404, 405, 500, 503):
        def _http_bad(method: str, url: str, payload: Any, timeout_s: float, st: int = bad_status) -> tuple[int, str]:
            return st, f"status {st}"

        if bad_status in (404, 405):
            assert (
                vhl._try_reset_prefix_cache(
                    "http://127.0.0.1:8101/v1", http_fn=_http_bad, timeout_s=5.0, require_reset=False
                )
                == "dev_endpoint_not_enabled"
            )

        with pytest.raises(vhl.HotLoraError) as exc_info:
            vhl._try_reset_prefix_cache(
                "http://127.0.0.1:8101/v1", http_fn=_http_bad, timeout_s=5.0, require_reset=True
            )
        assert exc_info.value.code == "E_PREFIX_CACHE_RESET_FAILED"

        with pytest.raises(vhl.HotLoraError) as exc_info2:
            vhl.reset_prefix_cache_strict(
                "http://127.0.0.1:8101/v1", timeout_secs=5.0, http_fn=_http_bad
            )
        assert exc_info2.value.code == "E_PREFIX_CACHE_RESET_FAILED"

    # 3. Transport exception under strict mode raises E_PREFIX_CACHE_RESET_FAILED
    def _http_boom(method: str, url: str, payload: Any, timeout_s: float) -> tuple[int, str]:
        raise vhl.HotLoraError("E_VLLM_HOT_LORA_HTTP_FAIL", "connection refused")

    with pytest.raises(vhl.HotLoraError) as exc_boom:
        vhl.reset_prefix_cache_strict("http://127.0.0.1:8101/v1", timeout_secs=5.0, http_fn=_http_boom)
    assert exc_boom.value.code == "E_PREFIX_CACHE_RESET_FAILED"

    # 4. hot_swap_lora_adapters with require_prefix_cache_reset=True fails closed on 404
    def _swap_http_404(method: str, url: str, payload: Any, timeout_s: float) -> tuple[int, str]:
        if method == "GET" and url.endswith("/models"):
            return 200, json.dumps({"data": [{"id": "base"}]})
        if method == "POST" and url.endswith("/reset_prefix_cache"):
            return 404, "Not Found"
        return 200, "ok"

    with pytest.raises(vhl.HotLoraError) as exc_swap:
        vhl.hot_swap_lora_adapters(
            "http://127.0.0.1:8101/v1",
            {},
            base_model_id="base",
            unload_stale=False,
            reset_prefix_cache=True,
            require_prefix_cache_reset=True,
            http_fn=_swap_http_404,
        )
    assert exc_swap.value.code == "E_PREFIX_CACHE_RESET_FAILED"

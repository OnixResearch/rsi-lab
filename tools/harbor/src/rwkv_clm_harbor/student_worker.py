"""Private stdio worker for the optional PyTorch byte actor.

The Harbor process can remain on its lightweight environment. This child uses the explicitly
configured model Python, loads one pinned checkpoint, and accepts only bounded generation requests.
It has no teacher bridge, adapter route, task environment, or command executor.
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import time
from typing import Any

from .student import (
    GENERATION_TIMEOUT_SECONDS,
    GenerationTimeout,
    MAX_CONTEXT_BYTES,
    load_checkpoint,
)


def _emit(value: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(value, separators=(",", ":"), sort_keys=True) + "\n")
    sys.stdout.flush()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("revision")
    args = parser.parse_args()
    try:
        actor, manifest = load_checkpoint(args.checkpoint, args.revision)
        import torch

        torch.set_num_threads(1)
    except Exception as exc:  # noqa: BLE001 - startup is reported as a structured refusal
        _emit({"status": "error", "detail": f"checkpoint load failed: {type(exc).__name__}"})
        return 2
    _emit({
        "status": "ready",
        "revision": manifest["revision"],
        "checkpoint_sha256": manifest["checkpoint_sha256"],
        "decoder_sha256": manifest["decoder_sha256"],
        "parameter_sha256": actor.parameter_sha256(),
    })
    for line in sys.stdin:
        request: Any = None
        try:
            request = json.loads(line)
            if not isinstance(request, dict) or set(request) != {"request_id", "prompt"}:
                raise ValueError("request object has an unsupported schema")
            request_id = request["request_id"]
            prompt = request["prompt"]
            if (not isinstance(request_id, int) or isinstance(request_id, bool)
                    or not isinstance(prompt, str) or len(prompt.encode("utf-8")) > MAX_CONTEXT_BYTES):
                raise ValueError("request schema or context bound is invalid")
            raw, terminated = actor.generate(prompt, time.monotonic() + GENERATION_TIMEOUT_SECONDS)
            _emit({"request_id": request_id, "status": "generated",
                   "raw_base64": base64.b64encode(raw).decode("ascii"), "terminated": terminated})
        except GenerationTimeout as exc:
            _emit({"request_id": request.get("request_id"), "status": "timeout", "detail": str(exc)[:160]})
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            _emit({"request_id": request.get("request_id") if isinstance(request, dict) else None,
                   "status": "error", "detail": f"invalid generation request: {type(exc).__name__}"})
        except Exception as exc:  # noqa: BLE001 - one malformed request must not kill the worker
            _emit({"request_id": request.get("request_id") if isinstance(request, dict) else None,
                   "status": "error", "detail": f"generation failed: {type(exc).__name__}"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

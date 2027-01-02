"""Native vLLM Runtime LoRA Hot-Swapping & Cross-Host SHA-256 Sync (Option 2).

Eliminates the ~12-minute vLLM cold-boot penalty per generation by:
  1. Unloading all stale LoRA adapters on the warm `--enable-lora` parent Spark
     (`gb10-node-1:8101`) FIRST so no loaded adapter file is ever overwritten live;
  2. Cleanly streaming small (~6.5 MB) PEFT LoRA adapter dirs from the trainer
     Spark (`gb10-node-2`) to `gb10-node-1` and verifying byte-exact SHA-256s;
  3. Hot-loading desired adapters via `/v1/load_lora_adapter` (`load_inplace: false`),
     enforcing `--max-loras` capacity fail-closed, verifying `/v1/models` exact match,
     and optionally issuing `POST /reset_prefix_cache`.

Functional Core / Imperative Shell separation:
* Pure planning, path validation, capacity checks, SHA-256 verification, and
  post-load model set checks live at the core and require zero sockets/SSH/GPUs.
* HTTP & SSH transport live at the thin imperative shell behind explicit ports.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import PurePosixPath
import shlex
import subprocess
import time
from typing import Any, Callable, Mapping, Sequence
import urllib.error
import urllib.request


REQUIRED_ADAPTER_FILES: tuple[str, ...] = (
    "adapter_config.json",
    "adapter_model.safetensors",
)
DEFAULT_ALLOWED_ROOT = f"{os.environ.get('RSI_REMOTE_HOME', '/workspace').rstrip('/')}/nemotron-rsi-work"
DEFAULT_MAX_LORAS = 16


class HotLoraError(RuntimeError):
    """Typed fail-closed error for runtime LoRA sync and hot-swap operations."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


@dataclass(frozen=True)
class HotSwapPlan:
    base_model_id: str
    max_loras: int
    to_unload: tuple[str, ...]
    to_load: tuple[tuple[str, str], ...]
    expected_final_models: frozenset[str]


# ---------------------------------------------------------------------------
# Functional Core (Pure, Deterministic, Zero I/O)
# ---------------------------------------------------------------------------

def validate_adapter_path(path_str: str, *, allowed_root: str = DEFAULT_ALLOWED_ROOT) -> str:
    """Validate that an adapter directory path is absolute, normalized, and inside `allowed_root`."""
    if not path_str or not path_str.startswith("/"):
        raise HotLoraError("E_LORA_PATH_INVALID", f"Adapter path must be absolute: {path_str!r}")
    p = PurePosixPath(path_str)
    if ".." in p.parts:
        raise HotLoraError("E_LORA_PATH_INVALID", f"Adapter path must not contain '..': {path_str!r}")
    root = PurePosixPath(allowed_root)
    if not root.is_absolute():
        raise HotLoraError("E_LORA_PATH_INVALID", f"Allowed root must be absolute: {allowed_root!r}")
    try:
        p.relative_to(root)
    except ValueError as exc:
        raise HotLoraError(
            "E_LORA_PATH_INVALID",
            f"Adapter path {path_str!r} is outside allowed root {allowed_root!r}",
        ) from exc
    if p == root:
        raise HotLoraError("E_LORA_PATH_INVALID", f"Adapter path cannot equal root {allowed_root!r}")
    return str(p)


def validate_adapter_map(
    adapter_map: Mapping[str, str],
    *,
    allowed_root: str = DEFAULT_ALLOWED_ROOT,
) -> tuple[tuple[str, str], ...]:
    """Validate and canonically sort `(lora_name, lora_path)` pairs."""
    out: list[tuple[str, str]] = []
    for name, path_str in sorted(adapter_map.items()):
        nm = str(name).strip()
        if not nm or any(ch.isspace() for ch in nm):
            raise HotLoraError("E_LORA_PATH_INVALID", f"Invalid LoRA adapter name: {name!r}")
        norm = validate_adapter_path(str(path_str), allowed_root=allowed_root)
        out.append((nm, norm))
    return tuple(out)


def plan_hot_swap(
    *,
    current_models: Sequence[str],
    desired_adapters: Mapping[str, str],
    base_model_id: str,
    max_loras: int = DEFAULT_MAX_LORAS,
    unload_stale: bool = True,
    allowed_root: str = DEFAULT_ALLOWED_ROOT,
) -> HotSwapPlan:
    """Build a deterministic unload-then-load plan guaranteeing clean LoRA slots and capacity bounds."""
    if max_loras < 1:
        raise HotLoraError("E_VLLM_HOT_LORA_CAPACITY", f"max_loras must be >= 1, got {max_loras}")
    if base_model_id not in current_models:
        raise HotLoraError(
            "E_VLLM_HOT_LORA_VERIFY_FAIL",
            f"Base model {base_model_id!r} not present in live server models {list(current_models)!r}",
        )
    validated = validate_adapter_map(desired_adapters, allowed_root=allowed_root)
    existing_loras = tuple(sorted(m for m in set(current_models) if m != base_model_id))
    to_unload = existing_loras if unload_stale else tuple(
        sorted(m for m in existing_loras if m in {k for k, _ in validated})
    )
    retained = set(existing_loras) - set(to_unload)
    final_loras = retained | {k for k, _ in validated}
    if len(final_loras) > max_loras:
        raise HotLoraError(
            "E_VLLM_HOT_LORA_CAPACITY",
            f"Planned LoRA count {len(final_loras)} exceeds server max_loras={max_loras}: {sorted(final_loras)}",
        )
    expected = frozenset({base_model_id} | final_loras)
    return HotSwapPlan(
        base_model_id=base_model_id,
        max_loras=max_loras,
        to_unload=to_unload,
        to_load=validated,
        expected_final_models=expected,
    )


def verify_sync_manifests(
    adapter_name: str,
    src_hashes: Mapping[str, str],
    dst_hashes: Mapping[str, str],
    *,
    required_files: Sequence[str] = REQUIRED_ADAPTER_FILES,
) -> dict[str, str]:
    """Fail-closed verification that every required adapter file matches byte-for-byte."""
    verified: dict[str, str] = {}
    for fname in required_files:
        s_sha = src_hashes.get(fname, "").strip()
        d_sha = dst_hashes.get(fname, "").strip()
        if len(s_sha) != 64 or len(d_sha) != 64 or s_sha != d_sha:
            raise HotLoraError(
                "E_LORA_SYNC_SHA_MISMATCH",
                f"Adapter {adapter_name!r} file {fname!r} SHA mismatch: src={s_sha!r} dst={d_sha!r}",
            )
        verified[fname] = s_sha
    return verified


def verify_loaded_models(live_models: Sequence[str], plan: HotSwapPlan) -> tuple[str, ...]:
    """Assert that post-swap `/v1/models` matches the exact planned model set."""
    actual = frozenset(str(m) for m in live_models)
    if actual != plan.expected_final_models:
        missing = sorted(plan.expected_final_models - actual)
        extra = sorted(actual - plan.expected_final_models)
        raise HotLoraError(
            "E_VLLM_HOT_LORA_VERIFY_FAIL",
            f"Post-swap /v1/models mismatch: missing={missing} extra={extra}",
        )
    return tuple(sorted(actual))


def parse_sha256sum_output(raw: str) -> dict[str, str]:
    """Parse standard `sha256sum` stdout (`<hex>  <filename>`) into `{basename: hex}`."""
    out: dict[str, str] = {}
    for line in raw.splitlines():
        s = line.strip()
        if not s:
            continue
        parts = s.split(None, 1)
        if len(parts) != 2:
            continue
        digest, path_part = parts[0].strip().lower(), parts[1].strip()
        if path_part.startswith("*"):
            path_part = path_part[1:]
        out[PurePosixPath(path_part).name] = digest
    return out


def _server_root_url(endpoint: str) -> str:
    ep = endpoint.rstrip("/")
    if ep.endswith("/v1"):
        return ep[:-3]
    return ep


# ---------------------------------------------------------------------------
# Imperative Shell (HTTP + SSH Ports)
# ---------------------------------------------------------------------------

HttpJsonFn = Callable[[str, str, Mapping[str, Any] | None, float], tuple[int, str]]
SshRunFn = Callable[[str, str, int], str]
PipeCopyFn = Callable[[str, str, str, Sequence[str], int], None]


def _default_http_json(
    method: str,
    url: str,
    payload: Mapping[str, Any] | None,
    timeout_s: float,
) -> tuple[int, str]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return int(resp.status), resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace") if exc.fp is not None else str(exc)
        return int(exc.code), body
    except Exception as exc:
        raise HotLoraError("E_VLLM_HOT_LORA_HTTP_FAIL", f"{method} {url} transport error: {exc}") from exc


def _ssh_proxy_jump_args() -> list[str]:
    jump = os.environ.get("RSI_SSH_PROXY_JUMP", "").strip()
    return ["-J", jump] if jump else []


def _default_ssh_run(host: str, cmd: str, timeout_s: int) -> str:
    proc = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", *_ssh_proxy_jump_args(), host, cmd],
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )
    if proc.returncode != 0:
        raise HotLoraError(
            "E_LORA_SYNC_FAIL",
            f"SSH on {host} failed (rc={proc.returncode}): {(proc.stderr or proc.stdout).strip()[-400:]}",
        )
    return proc.stdout


def _default_pipe_copy(
    src_host: str,
    dst_host: str,
    adapter_dir: str,
    files: Sequence[str],
    timeout_s: int,
) -> None:
    qdir = shlex.quote(adapter_dir)
    qfiles = " ".join(shlex.quote(f) for f in files)
    src_cmd = f"tar -C {qdir} -cf - {qfiles}"
    # Clean target dir before extracting so retries leave zero stale files.
    dst_cmd = f"rm -rf {qdir} && mkdir -p {qdir} && tar -C {qdir} -xf - && chmod -R a+rX {qdir}"
    jump_args = _ssh_proxy_jump_args()
    p_src = subprocess.Popen(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", *jump_args, src_host, src_cmd],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    p_dst = subprocess.Popen(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", *jump_args, dst_host, dst_cmd],
        stdin=p_src.stdout,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert p_src.stdout is not None
    p_src.stdout.close()
    try:
        _, dst_err = p_dst.communicate(timeout=timeout_s)
        _, src_err = p_src.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired as exc:
        p_src.kill()
        p_dst.kill()
        raise HotLoraError("E_LORA_SYNC_FAIL", f"Timed out piping {adapter_dir} from {src_host} to {dst_host}") from exc
    if p_src.returncode != 0 or p_dst.returncode != 0:
        raise HotLoraError(
            "E_LORA_SYNC_FAIL",
            f"Pipe sync failed for {adapter_dir} (src_rc={p_src.returncode}, dst_rc={p_dst.returncode}): "
            f"src={src_err.decode(errors='replace').strip()[-200:]} dst={dst_err.decode(errors='replace').strip()[-200:]}",
        )


def _remote_sha256_manifest(
    host: str,
    adapter_dir: str,
    files: Sequence[str],
    *,
    ssh_fn: SshRunFn,
    timeout_s: int,
) -> dict[str, str]:
    qdir = shlex.quote(adapter_dir)
    qfiles = " ".join(shlex.quote(f) for f in files)
    raw = ssh_fn(host, f"cd {qdir} && sha256sum {qfiles}", timeout_s)
    return parse_sha256sum_output(raw)


def sync_adapters_between_hosts(
    adapter_map: Mapping[str, str],
    *,
    src_host: str,
    dst_host: str,
    allowed_root: str = DEFAULT_ALLOWED_ROOT,
    timeout_s: int = 120,
    ssh_fn: SshRunFn = _default_ssh_run,
    pipe_fn: PipeCopyFn = _default_pipe_copy,
    skip_if_dst_matches: bool = False,
) -> dict[str, Any]:
    """Stream LoRA adapter dirs from `src_host` to `dst_host` and fail-closed verify SHA-256s."""
    validated = validate_adapter_map(adapter_map, allowed_root=allowed_root)
    t0 = time.perf_counter()
    verified_shas: dict[str, dict[str, str]] = {}
    skipped_matching: list[str] = []
    for name, adir in validated:
        src_shas = _remote_sha256_manifest(src_host, adir, REQUIRED_ADAPTER_FILES, ssh_fn=ssh_fn, timeout_s=timeout_s)
        already_matched = False
        if src_host != dst_host and skip_if_dst_matches:
            try:
                existing_dst = _remote_sha256_manifest(dst_host, adir, REQUIRED_ADAPTER_FILES, ssh_fn=ssh_fn, timeout_s=timeout_s)
                if existing_dst == src_shas:
                    already_matched = True
                    skipped_matching.append(name)
                    verified_shas[name] = verify_sync_manifests(name, src_shas, existing_dst)
            except HotLoraError:
                already_matched = False
        if not already_matched:
            if src_host != dst_host:
                pipe_fn(src_host, dst_host, adir, REQUIRED_ADAPTER_FILES, timeout_s)
            dst_shas = _remote_sha256_manifest(dst_host, adir, REQUIRED_ADAPTER_FILES, ssh_fn=ssh_fn, timeout_s=timeout_s)
            verified_shas[name] = verify_sync_manifests(name, src_shas, dst_shas)
    elapsed = round(time.perf_counter() - t0, 3)
    return {
        "src_host": src_host,
        "dst_host": dst_host,
        "adapter_count": len(validated),
        "sync_secs": elapsed,
        "verified_sha256s": verified_shas,
        "skipped_matching": skipped_matching,
        "sha256_all_verified": len(verified_shas) == len(validated),
    }


def _list_live_models(endpoint: str, *, http_fn: HttpJsonFn, timeout_s: float) -> list[str]:
    ep = endpoint.rstrip("/")
    status, body = http_fn("GET", f"{ep}/models", None, timeout_s)
    if status != 200:
        raise HotLoraError("E_VLLM_HOT_LORA_HTTP_FAIL", f"GET {ep}/models returned {status}: {body[:300]}")
    try:
        parsed = json.loads(body)
        return [str(m["id"]) for m in parsed.get("data", [])]
    except Exception as exc:
        raise HotLoraError("E_VLLM_HOT_LORA_HTTP_FAIL", f"Malformed /models response: {exc}") from exc


def _try_reset_prefix_cache(
    endpoint: str,
    *,
    http_fn: HttpJsonFn,
    timeout_s: float,
    require_reset: bool = False,
) -> str:
    root = _server_root_url(endpoint)
    try:
        st, body = http_fn("POST", f"{root}/reset_prefix_cache", None, timeout_s)
    except HotLoraError as exc:
        if require_reset:
            raise HotLoraError("E_PREFIX_CACHE_RESET_FAILED", f"POST {root}/reset_prefix_cache failed: {exc.message}") from exc
        raise
    except Exception as exc:
        code = "E_PREFIX_CACHE_RESET_FAILED" if require_reset else "E_VLLM_HOT_LORA_HTTP_FAIL"
        raise HotLoraError(code, f"POST {root}/reset_prefix_cache error: {type(exc).__name__}: {exc}") from exc
    if st == 200:
        raw_body = (body or "").strip()
        if raw_body:
            try:
                parsed = json.loads(raw_body)
            except json.JSONDecodeError:
                pass
            else:
                if not (isinstance(parsed, dict) and parsed.get("success") is True):
                    if require_reset:
                        raise HotLoraError("E_PREFIX_CACHE_RESET_FAILED", f"POST {root}/reset_prefix_cache non-success JSON: {raw_body[:300]}")
                    return "reset_failed"
        return "ok"
    if require_reset:
        raise HotLoraError("E_PREFIX_CACHE_RESET_FAILED", f"POST {root}/reset_prefix_cache returned HTTP {st} (strict HTTP 200 required): {body[:300]}")
    if st in (404, 405):
        return "dev_endpoint_not_enabled"
    raise HotLoraError("E_VLLM_HOT_LORA_HTTP_FAIL", f"POST {root}/reset_prefix_cache returned {st}: {body[:300]}")


def reset_prefix_cache_strict(
    endpoint: str,
    timeout_secs: float = 15.0,
    *,
    require_reset: bool = True,
    http_fn: HttpJsonFn = _default_http_json,
) -> str:
    """Issue `POST /reset_prefix_cache` on a vLLM endpoint; fails closed on non-200 when `require_reset=True`."""
    return _try_reset_prefix_cache(
        endpoint,
        http_fn=http_fn,
        timeout_s=timeout_secs,
        require_reset=require_reset,
    )


def hot_swap_lora_adapters(
    endpoint: str,
    adapter_map: Mapping[str, str],
    *,
    base_model_id: str,
    max_loras: int = DEFAULT_MAX_LORAS,
    unload_stale: bool = True,
    reset_prefix_cache: bool = True,
    require_prefix_cache_reset: bool = False,
    allowed_root: str = DEFAULT_ALLOWED_ROOT,
    timeout_s: float = 60.0,
    http_fn: HttpJsonFn = _default_http_json,
) -> dict[str, Any]:
    """Unload stale LoRAs and hot-load `adapter_map` on a warm vLLM `--enable-lora` server."""
    ep = endpoint.rstrip("/")
    t0 = time.perf_counter()
    before_models = _list_live_models(ep, http_fn=http_fn, timeout_s=timeout_s)
    plan = plan_hot_swap(
        current_models=before_models,
        desired_adapters=adapter_map,
        base_model_id=base_model_id,
        max_loras=max_loras,
        unload_stale=unload_stale,
        allowed_root=allowed_root,
    )
    for old_name in plan.to_unload:
        st, body = http_fn("POST", f"{ep}/unload_lora_adapter", {"lora_name": old_name}, timeout_s)
        if st != 200:
            raise HotLoraError(
                "E_VLLM_HOT_LORA_HTTP_FAIL",
                f"POST {ep}/unload_lora_adapter ({old_name}) returned {st}: {body[:300]}",
            )
    for lora_name, lora_path in plan.to_load:
        st, body = http_fn(
            "POST",
            f"{ep}/load_lora_adapter",
            {"lora_name": lora_name, "lora_path": lora_path, "load_inplace": False},
            timeout_s,
        )
        if st != 200:
            raise HotLoraError(
                "E_VLLM_HOT_LORA_HTTP_FAIL",
                f"POST {ep}/load_lora_adapter ({lora_name}={lora_path}) returned {st}: {body[:300]}",
            )
    after_models = _list_live_models(ep, http_fn=http_fn, timeout_s=timeout_s)
    verified_live = verify_loaded_models(after_models, plan)
    pc_status = (
        _try_reset_prefix_cache(
            ep,
            http_fn=http_fn,
            timeout_s=timeout_s,
            require_reset=require_prefix_cache_reset,
        )
        if reset_prefix_cache
        else "skipped"
    )
    elapsed = round(time.perf_counter() - t0, 3)
    return {
        "endpoint": ep,
        "base_model_id": base_model_id,
        "max_loras": max_loras,
        "unloaded": list(plan.to_unload),
        "loaded": [name for name, _ in plan.to_load],
        "live_models": list(verified_live),
        "prefix_cache_reset": pc_status,
        "load_secs": elapsed,
        "cold_boot_secs": 0.0,
    }


def sync_and_hot_swap(
    endpoint: str,
    adapter_map: Mapping[str, str],
    *,
    base_model_id: str,
    src_host: str,
    dst_host: str,
    max_loras: int = DEFAULT_MAX_LORAS,
    unload_stale: bool = True,
    reset_prefix_cache: bool = True,
    require_prefix_cache_reset: bool = False,
    allowed_root: str = DEFAULT_ALLOWED_ROOT,
    ssh_fn: SshRunFn = _default_ssh_run,
    pipe_fn: PipeCopyFn = _default_pipe_copy,
    http_fn: HttpJsonFn = _default_http_json,
    skip_if_dst_matches: bool = False,
) -> dict[str, Any]:
    """End-to-end Option-2 unload-first -> clean SHA-256 sync -> runtime vLLM hot-load."""
    # Pre-validate capacity & paths before touching any live server state!
    validated = validate_adapter_map(adapter_map, allowed_root=allowed_root)
    if len(validated) > max_loras:
        raise HotLoraError(
            "E_VLLM_HOT_LORA_CAPACITY",
            f"Requested {len(validated)} adapters exceeds server max_loras={max_loras}",
        )
    # Step 1 (B1): Unload stale adapters BEFORE overwriting any safetensors on dst_host!
    unload_rcpt = (
        hot_swap_lora_adapters(
            endpoint,
            {},
            base_model_id=base_model_id,
            max_loras=max_loras,
            unload_stale=True,
            reset_prefix_cache=False,
            allowed_root=allowed_root,
            http_fn=http_fn,
        )
        if unload_stale
        else {"unloaded": [], "load_secs": 0.0}
    )
    # Step 2: Clean-copy and fail-closed SHA-256 verify all desired adapters on dst_host.
    sync_rcpt = sync_adapters_between_hosts(
        adapter_map,
        src_host=src_host,
        dst_host=dst_host,
        allowed_root=allowed_root,
        ssh_fn=ssh_fn,
        pipe_fn=pipe_fn,
        skip_if_dst_matches=skip_if_dst_matches,
    )
    # Step 3: Hot-load freshly verified adapters onto warm server and verify /v1/models.
    swap_rcpt = hot_swap_lora_adapters(
        endpoint,
        adapter_map,
        base_model_id=base_model_id,
        max_loras=max_loras,
        unload_stale=False,
        reset_prefix_cache=reset_prefix_cache,
        require_prefix_cache_reset=require_prefix_cache_reset,
        allowed_root=allowed_root,
        http_fn=http_fn,
    )
    return {
        "mode": "vllm_hot_lora_parent",
        "cold_boot_secs": 0.0,
        "sha256_all_verified": bool(sync_rcpt["sha256_all_verified"]),
        "total_swap_secs": round(
            float(unload_rcpt["load_secs"]) + float(sync_rcpt["sync_secs"]) + float(swap_rcpt["load_secs"]),
            3,
        ),
        "pre_unload": unload_rcpt,
        "sync": sync_rcpt,
        "swap": swap_rcpt,
    }

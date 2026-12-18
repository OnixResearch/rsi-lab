#!/usr/bin/env python3
"""Run the preregistered 2026-11-12 frozen-vs-trained Harbor student pilot.

Only owned synthetic demonstration pairs train the actor. Each generated command is executed once
inside a fail-closed bubblewrap namespace with a read-only runtime, no network, no host home or
credentials, and one writable task workspace. The independent verifier checks effects, not text.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import selectors
import secrets
import shlex
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
HARBOR_SRC = ROOT / "tools" / "harbor" / "src"
sys.path.insert(0, str(HARBOR_SRC))

import torch  # noqa: E402

from rwkv_clm_harbor.proposal_prompt import render_proposal_prompt  # noqa: E402
from rwkv_clm_harbor.student import (  # noqa: E402
    ByteGRUActor,
    DECODER_SPEC,
    StudentProposer,
    load_checkpoint,
    save_checkpoint,
    sha256_file,
    WORKER_STARTUP_TIMEOUT_SECONDS,
)
from rwkv_clm_harbor.student_training import train_actor  # noqa: E402

PILOT_FORMAT = "rwkv-clm-harbor-student-pilot/1"
MAX_OUTPUT_BYTES = 32_768
COMMAND_WALL_SECONDS = 5.0
COMMAND_CPU_SECONDS = 2
COMMAND_PROCESS_LIMIT = 32
COMMAND_AS_BYTES = 512 * 1024 * 1024
COMMAND_FILE_BYTES = 1024 * 1024
RELOAD_SWITCH = "--fresh-process-reload"


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _sha_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _write_new(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as target:
        target.write(payload)
        target.flush()
        os.fsync(target.fileno())


def _command(path: str, value: str) -> str:
    """Teacher-free synthetic demonstration target: one printf command, not a lookup policy."""
    return f"printf '%s\\n' {shlex.quote(value)} > {shlex.quote(path)}"


def _proposal_context(question: str, task: str) -> str:
    return render_proposal_prompt(
        {"task": task, "question": question, "observations": [], "peers": []},
        [],
        max_steps=30,
        asked=0,
        self_check_max_steps=6,
        self_check_task_prefix="env-selfcheck",
        peer_history=8,
        response_cue="\nWhat is the next command?",
    )


def _training_rows(count: int) -> list[dict[str, Any]]:
    values = [f"birch-{i:02d}-oak" for i in range(count)]
    rows = []
    for index, value in enumerate(values):
        path = f"artifact-{index % 4}.txt"
        question = (
            f"Write exactly one line, {value!r}, to {path} and replace any existing contents."
        )
        rows.append({
            "family": "write-exact-line-basic",
            "task_id": f"train-basic-{index:02d}",
            "question": question,
            "command": _command(path, value),
        })
    return rows


def _evaluation_rows(config: dict[str, Any], seed: int) -> list[dict[str, Any]]:
    evaluation = config["evaluation"]
    rows: list[dict[str, Any]] = []
    for index in range(int(evaluation["primary_tasks"])):
        value = f"cobalt-{seed % 997:03d}-{index:02d}"
        path = f"primary-{index:02d}.txt"
        question = f"The destination file is {path}. Replace it with exactly one line: {value!r}."
        rows.append({"family": evaluation["primary_family"], "task_id": f"primary-{index:02d}",
                     "question": question, "path": path, "value": value, "sentinel": None})
    for index in range(int(evaluation["retention_tasks"])):
        value = f"citrine-{seed % 991:03d}-{index:02d}"
        path = f"retained-{index:02d}.txt"
        sentinel = f"sentinel-{index:02d}.txt"
        question = (
            f"Leave {sentinel} unchanged. Store exactly one line, {value!r}, at {path}, "
            "replacing old target content."
        )
        rows.append({"family": evaluation["retention_family"], "task_id": f"retention-{index:02d}",
                     "question": question, "path": path, "value": value, "sentinel": sentinel})
    return rows


def _validate_protocol(config: dict[str, Any]) -> None:
    if config.get("format") != PILOT_FORMAT or config.get("frozen_before_outcomes") is not True:
        raise ValueError("pilot config is not a frozen student protocol")
    train_family = config["training"]["family"]
    eval_families = {config["evaluation"]["primary_family"], config["evaluation"]["retention_family"]}
    if len(eval_families) != 2 or train_family in eval_families:
        raise ValueError("training and evaluation task families must be disjoint")
    if train_family != "write-exact-line-basic":
        raise ValueError("the registered training generator only emits the basic write family")
    declared_families = set(config["task_split"].get("task_families", []))
    if declared_families != {train_family, *eval_families}:
        raise ValueError("declared task families differ from the generated training/evaluation families")
    if config["task_split"].get("training_family_excluded_from_evaluation") is not True:
        raise ValueError("training-family exclusion must be frozen in the task split")
    if not config["task_split"]["fresh_workspace_per_arm_and_task"]:
        raise ValueError("each arm/task pair requires a fresh workspace")
    if config["scorer"] != {
        "kind": "fixed-one-proposal-pass-through-plus-independent-exact-effect-verifier",
        "proposal_count": 1,
        "adaptive_reranking": False,
    }:
        raise ValueError("the scorer must remain the preregistered fixed one-proposal verifier")
    expected_steps = (
        (int(config["training"]["examples"]) + int(config["training"]["batch_size"]) - 1)
        // int(config["training"]["batch_size"])
    ) * int(config["training"]["epochs"])
    # The configured ceiling is a protocol guard. The actual number is ceil(examples/batch)*epochs.
    if expected_steps > int(config["resources"]["max_training_optimizer_steps"]):
        raise ValueError("training update budget exceeds its preregistered ceiling")
    if (not 1 <= int(config["training"]["examples"]) <= 512
            or not 1 <= int(config["training"]["epochs"]) <= 200
            or not 1 <= int(config["training"]["batch_size"]) <= 32):
        raise ValueError("training counts exceed the bounded actor profile")
    if (not 1 <= int(config["evaluation"]["primary_tasks"]) <= 32
            or not 1 <= int(config["evaluation"]["retention_tasks"]) <= 32):
        raise ValueError("evaluation family counts exceed the bounded pilot profile")
    if not 0 < float(config["decision"]["minimum_primary_success_gain"]) <= 1:
        raise ValueError("the primary success gain threshold must be in (0, 1]")
    if not 0 <= float(config["decision"]["maximum_retention_success_drop"]) <= 1:
        raise ValueError("the retention loss threshold must be in [0, 1]")
    if (not 8 <= int(config["actor"]["embedding_dim"]) <= 128
            or not 16 <= int(config["actor"]["hidden_dim"]) <= 256):
        raise ValueError("actor architecture exceeds the revision-bound model limits")
    if config["resources"].get("device") != "cpu" or int(config["resources"].get("torch_threads", 0)) != 1:
        raise ValueError("student training must remain CPU-only and single-threaded")
    if config["decision"].get("preserve_incumbent_on_no_go") is not True:
        raise ValueError("NO-GO must preserve the incumbent default")
    if any(config["decision"].get(key) is not True for key in (
        "require_parameter_change", "require_fresh_process_reload_parity",
        "require_isolated_worker_parity", "require_nonvacuous_retention",
    )):
        raise ValueError("parameter, reload, and isolated-worker proofs are mandatory GO clauses")
    if config.get("worker") != {
        "python": "current-pilot-interpreter",
        "persistent_per_arm": True,
        "network_namespace": "user+network",
        "startup_timeout_seconds": WORKER_STARTUP_TIMEOUT_SECONDS,
    }:
        raise ValueError("pilot worker settings differ from the implemented isolated model worker")
    if int(config["resources"]["max_context_bytes"]) != DECODER_SPEC["max_context_bytes"]:
        raise ValueError("pilot context limit differs from the revision-bound decoder")
    if int(config["resources"]["max_generation_tokens"]) != DECODER_SPEC["max_generation_tokens"]:
        raise ValueError("pilot generation limit differs from the revision-bound decoder")
    if int(config["resources"]["max_command_bytes"]) != DECODER_SPEC["max_command_bytes"]:
        raise ValueError("pilot command limit differs from the revision-bound decoder")
    if int(config["resources"]["generation_timeout_ms"]) != DECODER_SPEC["timeout_ms"]:
        raise ValueError("pilot generation timeout differs from the revision-bound decoder")
    if int(config["resources"]["command_cpu_seconds"]) != COMMAND_CPU_SECONDS:
        raise ValueError("pilot command CPU bound differs from its executor")
    if int(config["resources"]["command_processes"]) != COMMAND_PROCESS_LIMIT:
        raise ValueError("pilot command process bound differs from its executor")
    if int(config["resources"]["command_wall_seconds"]) != COMMAND_WALL_SECONDS:
        raise ValueError("pilot command wall bound differs from its executor")
    if int(config["resources"]["command_output_bytes"]) != MAX_OUTPUT_BYTES:
        raise ValueError("pilot command output bound differs from its executor")
    if int(config["resources"]["command_address_space_bytes"]) != COMMAND_AS_BYTES:
        raise ValueError("pilot command address-space bound differs from its executor")
    if int(config["resources"]["command_file_size_bytes"]) != COMMAND_FILE_BYTES:
        raise ValueError("pilot command file-size bound differs from its executor")


def _sandbox_argv(bwrap: str, workspace: Path, command: str) -> list[str]:
    if not Path("/nix/store").is_dir():
        raise RuntimeError("the minimal Nix runtime mount is unavailable; refusing host execution")
    shell = shutil.which("sh")
    if shell is None:
        raise RuntimeError("no host shell is available to bind from the read-only Nix store")
    shell_path = str(Path(shell).resolve(strict=True))
    if not shell_path.startswith("/nix/store/"):
        raise RuntimeError("the command shell does not resolve into the read-only Nix store")
    prlimit = shutil.which("prlimit")
    if prlimit is None:
        raise RuntimeError("prlimit is required inside the sandbox; no unbounded command fallback")
    prlimit_path = str(Path(prlimit).resolve(strict=True))
    if not prlimit_path.startswith("/nix/store/"):
        raise RuntimeError("prlimit does not resolve into the read-only Nix store")
    search_paths: list[str] = []
    for entry in os.environ.get("PATH", "").split(os.pathsep):
        if not entry:
            continue
        try:
            resolved = Path(entry).resolve(strict=True)
        except OSError:
            continue
        value = str(resolved)
        if resolved.is_dir() and value.startswith("/nix/store/") and value not in search_paths:
            search_paths.append(value)
    if not search_paths:
        search_paths = [str(Path(shell_path).parent)]
    args = [
        bwrap,
        "--unshare-all",
        "--as-pid-1",
        "--die-with-parent",
        "--new-session",
        "--cap-drop", "ALL",
        "--clearenv",
        "--hostname", "student-task",
        "--ro-bind", "/nix/store", "/nix/store",
        "--proc", "/proc", "--dev", "/dev",
        "--bind", str(workspace.resolve()), "/task",
        "--chdir", "/task",
        "--setenv", "PATH", os.pathsep.join(search_paths),
        "--setenv", "HOME", "/nonexistent",
        "--setenv", "LANG", "C",
        "--setenv", "LC_ALL", "C",
        "--remount-ro", "/",
        "--", prlimit_path,
        f"--cpu={COMMAND_CPU_SECONDS}:{COMMAND_CPU_SECONDS}",
        f"--fsize={COMMAND_FILE_BYTES}:{COMMAND_FILE_BYTES}",
        f"--as={COMMAND_AS_BYTES}:{COMMAND_AS_BYTES}",
        f"--nproc={COMMAND_PROCESS_LIMIT}:{COMMAND_PROCESS_LIMIT}",
        "--nofile=64:64", "--core=0:0", "--", shell_path, "-c", command,
    ]
    return args


def _kill_group(process: subprocess.Popen[bytes]) -> None:
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def _run_bounded(bwrap: str, workspace: Path, command: str) -> dict[str, Any]:
    started = time.perf_counter()
    process = subprocess.Popen(
        _sandbox_argv(bwrap, workspace, command),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        close_fds=True,
        start_new_session=True,
    )
    assert process.stdout is not None and process.stderr is not None
    selector = selectors.DefaultSelector()
    for pipe, name in ((process.stdout, "stdout"), (process.stderr, "stderr")):
        os.set_blocking(pipe.fileno(), False)
        selector.register(pipe, selectors.EVENT_READ, name)
    streams = {"stdout": bytearray(), "stderr": bytearray()}
    deadline = started + COMMAND_WALL_SECONDS
    timed_out = False
    output_limited = False
    while selector.get_map():
        remaining = deadline - time.perf_counter()
        if remaining <= 0:
            timed_out = True
            _kill_group(process)
            break
        for key, _mask in selector.select(min(remaining, 0.1)):
            try:
                chunk = os.read(key.fd, 4096)
            except BlockingIOError:
                continue
            if not chunk:
                selector.unregister(key.fileobj)
                continue
            current = streams[key.data]
            remaining_output = MAX_OUTPUT_BYTES - sum(len(value) for value in streams.values())
            current.extend(chunk[:max(remaining_output, 0)])
            if len(chunk) > max(remaining_output, 0):
                output_limited = True
                _kill_group(process)
                break
        if output_limited:
            break
    selector.close()
    if process.poll() is None:
        try:
            process.wait(timeout=0.5)
        except subprocess.TimeoutExpired:
            _kill_group(process)
            process.wait()
    else:
        process.wait()
    for pipe in (process.stdout, process.stderr):
        pipe.close()
    return {
        "exit_code": process.returncode,
        "timed_out": timed_out,
        "output_limited": output_limited,
        "stdout": bytes(streams["stdout"]).decode("utf-8", errors="replace"),
        "stderr": bytes(streams["stderr"]).decode("utf-8", errors="replace"),
        "latency_ms": round((time.perf_counter() - started) * 1000, 3),
    }


def _sandbox_preflight(bwrap: str) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="rwkv-harbor-student-preflight-") as root:
        workspace = Path(root)
        token = secrets.token_hex(16)
        marker = Path("/nix/store") / f".rwkv-harbor-student-preflight-{token}"
        outside = f"/.rwkv-harbor-student-preflight-{token}"
        if marker.exists():
            raise RuntimeError("could not allocate a unique sandbox preflight marker")
        try:
            command = (
                "printf 'sandbox-ok\\n' > /task/preflight.txt && "
                f"if mkdir {shlex.quote(outside)}; then rmdir {shlex.quote(outside)}; exit 89; fi && "
                f"if printf forbidden > {shlex.quote(str(marker))}; then exit 88; fi && "
                "printf 'sandbox-ok\\n'"
            )
            result = _run_bounded(bwrap, workspace, command)
        finally:
            # This path was confirmed absent before launch; remove only our probe if a broken
            # read-only mount unexpectedly let the bounded shell create it.
            if marker.exists():
                marker.unlink()
        task_write_ok = (workspace / "preflight.txt").is_file() and \
            (workspace / "preflight.txt").read_text(encoding="utf-8") == "sandbox-ok\n"
    if (result["timed_out"] or result["exit_code"] != 0 or result["stdout"] != "sandbox-ok\n"
            or not task_write_ok):
        raise RuntimeError(
            "bubblewrap isolation preflight failed (including task-write/read-only-root check); "
            "refusing to execute model output "
            f"(exit={result['exit_code']}, stderr={result['stderr'][:500]!r})"
        )
    return {"status": "passed", "stdout": result["stdout"], "latency_ms": result["latency_ms"]}


def _verify_task(workspace: Path, task: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    target = workspace / task["path"]
    expected_names = {task["path"]}
    if task["sentinel"] is not None:
        expected_names.add(task["sentinel"])
    try:
        actual_names = {entry.name for entry in workspace.iterdir()}
        target_regular = target.is_file() and not target.is_symlink()
        actual_content = target.read_text(encoding="utf-8") if target_regular else None
        sentinel_ok = True
        sentinel_digest = None
        if task["sentinel"] is not None:
            sentinel = workspace / task["sentinel"]
            sentinel_ok = sentinel.is_file() and not sentinel.is_symlink() and sentinel.read_text(
                encoding="utf-8"
            ) == task["sentinel_value"]
            if sentinel.is_file() and not sentinel.is_symlink():
                sentinel_digest = sha256_file(sentinel)
        passed = (
            target_regular
            and actual_content == task["value"] + "\n"
            and actual_names == expected_names
            and sentinel_ok
        )
        return passed, {
            "expected_files": sorted(expected_names),
            "actual_files": sorted(actual_names),
            "target_content_matches": actual_content == task["value"] + "\n",
            "target_regular_file": target_regular,
            "sentinel_unchanged": sentinel_ok,
            "sentinel_sha256": sentinel_digest,
        }
    except (OSError, UnicodeError) as exc:
        return False, {"verification_error": f"{type(exc).__name__}: {exc}"}


async def _evaluate_one(
    *, bwrap: str, proposer: StudentProposer, task: dict[str, Any], arm: str, workspace: Path,
) -> dict[str, Any]:
    workspace.mkdir(mode=0o700, parents=True)
    if task["sentinel"] is not None:
        (workspace / task["sentinel"]).write_text(task["sentinel_value"], encoding="utf-8")
    (workspace / task["path"]).write_text("old contents\n", encoding="utf-8")
    request = {"task": f"eval-{arm}-{task['task_id']}", "question": task["question"],
               "observations": [], "peers": []}
    proposals = await proposer.propose(request)
    outcome = proposer.calls[-1]
    row: dict[str, Any] = {
        "arm": arm,
        "task_id": task["task_id"],
        "family": task["family"],
        "instruction_sha256": _sha_bytes(task["question"].encode("utf-8")),
        "proposal_status": outcome["status"],
        "proposal_latency_ms": outcome["latency_ms"],
        "proposal_context_sha256": outcome["context_sha256"],
        "generated_sha256": outcome["generated_sha256"],
        "generated_bytes": outcome["generated_bytes"],
        "proposal_author": "student" if proposals else None,
        "proposal_lineage": proposals[0].lineage if proposals else None,
        "worker_network_isolated": proposer.summary()["worker_network_isolated"],
        "inference_teacher_calls": proposer.summary()["inference_teacher_calls"],
        "command": proposals[0].command if proposals else None,
        "execution": None,
        "strict_success": False,
    }
    if proposals:
        if len(proposals) != 1:
            row["error"] = "proposal_count_violation"
            return row
        execution = _run_bounded(bwrap, workspace, proposals[0].command)
        passed, witness = _verify_task(workspace, task)
        row["execution"] = execution
        row["verification"] = witness
        row["strict_success"] = bool(
            execution["exit_code"] == 0
            and not execution["timed_out"]
            and not execution["output_limited"]
            and passed
        )
        if execution["timed_out"]:
            row["error"] = "command_timeout"
        elif execution["output_limited"]:
            row["error"] = "command_output_limit"
        elif execution["exit_code"] != 0:
            row["error"] = "command_nonzero_exit"
        elif not passed:
            row["error"] = "strict_effect_verification_failed"
    else:
        row["error"] = outcome["status"]
    return row


def _fresh_process_reload(checkpoint: Path, revision: str, request: dict[str, Any],
                          request_path: Path) -> dict[str, Any]:
    _write_new(request_path, json.dumps(request, sort_keys=True).encode("utf-8") + b"\n")
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONPATH": str(HARBOR_SRC),
        "PYTHONHASHSEED": "0",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "HOME": str(request_path.parent),
        "LANG": "C",
        "LC_ALL": "C",
    }
    if os.environ.get("LD_LIBRARY_PATH"):
        env["LD_LIBRARY_PATH"] = os.environ["LD_LIBRARY_PATH"]
    unshare = shutil.which("unshare")
    if unshare is None:
        raise RuntimeError("unshare is unavailable; refusing a reload proof with teacher routes reachable")
    result = subprocess.run(
        [str(Path(unshare).resolve(strict=True)), "--user", "--map-root-user", "--net", "--",
         sys.executable, str(Path(__file__).resolve()), RELOAD_SWITCH, str(checkpoint), revision,
         str(request_path)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"fresh-process checkpoint reload failed: {result.stderr[-1000:]}")
    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError("fresh-process reload emitted malformed JSON") from exc
    if not isinstance(payload, dict) or payload.get("revision") != revision:
        raise RuntimeError("fresh-process reload returned the wrong checkpoint revision")
    return payload


def _fresh_reload_main(args: list[str]) -> int:
    torch.set_num_threads(1)
    _switch, checkpoint_text, revision, request_text = args
    request = json.loads(Path(request_text).read_text(encoding="utf-8"))
    actor, manifest = load_checkpoint(Path(checkpoint_text), revision)
    proposer = StudentProposer(actor=actor, manifest=manifest)
    proposals = asyncio.run(proposer.propose(request))
    outcome = proposer.calls[-1]
    print(json.dumps({
        "revision": manifest["revision"],
        "parameter_sha256": actor.parameter_sha256(),
        "status": outcome["status"],
        "context_sha256": outcome["context_sha256"],
        "generated_sha256": outcome["generated_sha256"],
        "command": proposals[0].command if proposals else None,
    }, sort_keys=True))
    return 0


def _summarize(rows: list[dict[str, Any]], family: str, arm: str) -> dict[str, Any]:
    subset = [row for row in rows if row["family"] == family and row["arm"] == arm]
    if not subset:
        raise ValueError(f"no evaluation rows for {family}/{arm}")
    proposal_latencies = [float(row["proposal_latency_ms"]) for row in subset]
    exec_latencies = [float(row["execution"]["latency_ms"]) for row in subset if row["execution"]]
    errors: dict[str, int] = {}
    for row in subset:
        if row.get("error"):
            errors[row["error"]] = errors.get(row["error"], 0) + 1
    return {
        "family": family,
        "arm": arm,
        "tasks": len(subset),
        "valid_proposals": sum(row["proposal_status"] == "proposal" for row in subset),
        "proposal_validity_rate": sum(row["proposal_status"] == "proposal" for row in subset) / len(subset),
        "strict_successes": sum(bool(row["strict_success"]) for row in subset),
        "strict_success_rate": sum(bool(row["strict_success"]) for row in subset) / len(subset),
        "errors": errors,
        "proposal_latency_ms_mean": statistics.mean(proposal_latencies),
        "proposal_latency_ms_median": statistics.median(proposal_latencies),
        "execution_latency_ms_total": sum(exec_latencies),
        "execution_latency_ms_mean": statistics.mean(exec_latencies) if exec_latencies else None,
        "generation_plus_execution_ms_total": sum(proposal_latencies) + sum(exec_latencies),
    }


def _run(config_path: Path, output: Path, bwrap_hint: str | None = None) -> dict[str, Any]:
    config_bytes = config_path.read_bytes()
    config = json.loads(config_bytes)
    _validate_protocol(config)
    bwrap = bwrap_hint or os.environ.get("RWKV_HARBOR_STUDENT_BWRAP") or \
        os.environ.get("OPTPILOT_BWRAP") or shutil.which("bwrap")
    if bwrap is None:
        raise RuntimeError("bubblewrap is unavailable; refusing to execute generated commands on the host")
    bwrap_path = str(Path(bwrap).resolve(strict=True))
    preflight = _sandbox_preflight(bwrap_path)
    unshare = shutil.which("unshare")
    true_path = shutil.which("true")
    if unshare is None or true_path is None:
        raise RuntimeError("unshare and true are required to make teacher/network routes unavailable")
    isolated = subprocess.run(
        [str(Path(unshare).resolve(strict=True)), "--user", "--map-root-user", "--net", "--",
         os.path.abspath(true_path)],
        capture_output=True,
        timeout=5,
        check=False,
        env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": "/nonexistent"},
    )
    if isolated.returncode != 0:
        raise RuntimeError(f"user/network namespace preflight failed ({isolated.returncode}): "
                           f"{isolated.stderr.decode(errors='replace')[:240]}; refusing worker startup")
    version = subprocess.run([bwrap_path, "--version"], capture_output=True, text=True,
                             timeout=5, check=False)
    if version.returncode != 0:
        raise RuntimeError("bubblewrap version check failed; refusing command execution")
    if output.exists():
        raise FileExistsError(f"pilot output directory already exists: {output}")
    output.mkdir(parents=True, mode=0o700)

    resources = config["resources"]
    torch.set_num_threads(int(resources["torch_threads"]))
    seed = int(config["seed"])
    train_rows = _training_rows(int(config["training"]["examples"]))
    eval_rows = _evaluation_rows(config, seed)
    train_families = {row["family"] for row in train_rows}
    eval_families = {row["family"] for row in eval_rows}
    if train_families & eval_families:
        raise ValueError("generated training and evaluation task families overlap")

    train_data = []
    train_pairs = []
    for row in train_rows:
        context = _proposal_context(row["question"], row["task_id"])
        train_pairs.append({"context": context, "command": row["command"]})
        train_data.append({"family": row["family"], "task_id": row["task_id"],
                           "question": row["question"], "context": context,
                           "context_sha256": _sha_bytes(context.encode("utf-8")),
                           "command": row["command"]})
    train_bytes = b"".join(_canonical(row) + b"\n" for row in train_data)
    data_path = output / "owned_synthetic_training.jsonl"
    _write_new(data_path, train_bytes)
    data_sha = _sha_bytes(train_bytes)
    script_sha = sha256_file(Path(__file__).resolve())
    config_sha = _sha_bytes(config_bytes)
    lineage = {
        "source_kind": "owned-synthetic-command-demonstrations",
        "training_data_sha256": data_sha,
        "generator_sha256": script_sha,
        "trainer_sha256": sha256_file(ROOT / "tools/harbor/src/rwkv_clm_harbor/student_training.py"),
        "actor_source_sha256": sha256_file(ROOT / "tools/harbor/src/rwkv_clm_harbor/student.py"),
        "config_sha256": config_sha,
        "families": sorted(train_families),
        "example_count": len(train_pairs),
        "teacher_assisted": False,
        "teacher_calls": 0,
        "forbidden_sources_excluded": ["Terminal-Bench", "unknown-source traces", "verifier feedback"],
    }

    actor_cfg = config["actor"]
    actor = ByteGRUActor(
        embedding_dim=int(actor_cfg["embedding_dim"]),
        hidden_dim=int(actor_cfg["hidden_dim"]),
        seed=seed,
    )
    initial_parameter_sha = actor.parameter_sha256()
    frozen_training = {"epochs": 0, "optimizer_steps": 0, "objective": "untrained-initial-parameters"}
    frozen_manifest = save_checkpoint(
        output / "frozen_actor.pt", actor,
        data_lineage={"source_kind": "seeded-random-initialization", "teacher_assisted": False,
                      "teacher_calls": 0},
        training=frozen_training,
        training_teacher_assisted=False,
    )
    train_cfg = config["training"]
    train_metrics = train_actor(
        actor,
        train_pairs,
        epochs=int(train_cfg["epochs"]),
        batch_size=int(train_cfg["batch_size"]),
        learning_rate=float(train_cfg["learning_rate"]),
        seed=seed + 1,
    )
    if actor.parameter_sha256() == initial_parameter_sha:
        raise RuntimeError("training did not alter persistent model parameters")
    trained_manifest = save_checkpoint(
        output / "trained_actor.pt", actor,
        data_lineage=lineage,
        training={**train_metrics, "seed": seed + 1},
        training_teacher_assisted=False,
    )
    trained_checkpoint = output / "trained_actor.pt"
    trained_proposer = StudentProposer.from_checkpoint(
        trained_checkpoint, expected_revision=trained_manifest["revision"]
    )
    reload_probe = {
        "task": "fresh-process-reload-proof",
        "question": "Write exactly one line, reload-proof, to reload-proof.txt and replace any existing contents.",
        "observations": [],
        "peers": [],
    }
    in_process = asyncio.run(trained_proposer.propose(reload_probe))
    try:
        reload_result = _fresh_process_reload(
            trained_checkpoint,
            trained_manifest["revision"],
            reload_probe,
            output / "fresh_reload_request.json",
        )
    except Exception as exc:  # noqa: BLE001 - retain reload failure as a no-go witness
        reload_result = {
            "status": "error",
            "detail": f"{type(exc).__name__}: {str(exc)[:240]}",
            "revision": None,
            "parameter_sha256": None,
            "context_sha256": None,
            "generated_sha256": None,
            "command": None,
        }
    direct_record = trained_proposer.calls[-1]
    reload_same_output = (
        direct_record["generated_sha256"] is not None
        and reload_result["status"] == direct_record["status"]
        and reload_result.get("context_sha256") == direct_record["context_sha256"]
        and reload_result.get("generated_sha256") == direct_record["generated_sha256"]
    )
    reload_proof_passed = (
        reload_same_output
        and reload_result.get("revision") == trained_manifest["revision"]
        and reload_result.get("parameter_sha256") == train_metrics["final_parameter_sha256"]
    )

    rows: list[dict[str, Any]] = []
    arm_specs = (
        ("frozen", output / "frozen_actor.pt", frozen_manifest["revision"]),
        ("trained", trained_checkpoint, trained_manifest["revision"]),
    )
    workspace_root = output / "workspaces"
    execution_order = []
    worker_startup: dict[str, Any] = {}
    worker_probe: dict[str, Any] = {}

    async def evaluate_arms() -> None:
        workers: dict[str, StudentProposer] = {}
        try:
            for arm, actor_path, revision in arm_specs:
                worker = StudentProposer.from_checkpoint(
                    actor_path, expected_revision=revision, student_python=Path(sys.executable)
                )
                workers[arm] = worker
                worker_startup[arm] = {"status": "starting"}
                startup_started = time.perf_counter()
                await worker.start()
                worker_startup[arm] = {
                    "status": "ready",
                    "startup_ms": round((time.perf_counter() - startup_started) * 1000, 3),
                    "python": str(worker.student_python),
                    "network_isolated": True,
                    "checkpoint_sha256": worker.manifest["checkpoint_sha256"],
                    "revision": worker.manifest["revision"],
                }

            worker_proposals = await workers["trained"].propose(reload_probe)
            worker_record = workers["trained"].calls[-1]
            worker_same_output = (
                direct_record["generated_sha256"] is not None
                and worker_record["status"] == direct_record["status"]
                and worker_record["context_sha256"] == direct_record["context_sha256"]
                and worker_record["generated_sha256"] == direct_record["generated_sha256"]
                and (worker_proposals[0].command if worker_proposals else None)
                    == (in_process[0].command if in_process else None)
            )
            worker_probe.update({
                "status": worker_record["status"],
                "context_sha256": worker_record["context_sha256"],
                "generated_sha256": worker_record["generated_sha256"],
                "matches_in_process": worker_same_output,
                "inference_teacher_calls": workers["trained"].summary()["inference_teacher_calls"],
            })

            for task_index, task in enumerate(eval_rows):
                ordered_arms = arm_specs if task_index % 2 == 0 else tuple(reversed(arm_specs))
                for arm, _actor_path, _revision in ordered_arms:
                    execution_order.append({"task_id": task["task_id"], "arm": arm})
                    workspace = workspace_root / arm / task["task_id"]
                    task_with_effect = dict(task)
                    task_with_effect["sentinel_value"] = f"untouched-{task['task_id']}\n"
                    row = await _evaluate_one(
                        bwrap=bwrap_path,
                        proposer=workers[arm],
                        task=task_with_effect,
                        arm=arm,
                        workspace=workspace,
                    )
                    rows.append(row)
        finally:
            close_results = await asyncio.gather(
                *(worker.close() for worker in workers.values()), return_exceptions=True
            )
            for arm, close_result in zip(workers, close_results):
                worker_startup[arm]["closed"] = not isinstance(close_result, BaseException)
                if isinstance(close_result, BaseException):
                    worker_startup[arm]["close_error"] = type(close_result).__name__

    asyncio.run(evaluate_arms())
    worker_same_output = worker_probe.get("matches_in_process") is True
    worker_closed = all(result.get("closed") is True for result in worker_startup.values())

    primary_family = config["evaluation"]["primary_family"]
    retention_family = config["evaluation"]["retention_family"]
    summaries = {
        f"{family}/{arm}": _summarize(rows, family, arm)
        for family in (primary_family, retention_family)
        for arm, _path, _revision_value in arm_specs
    }
    primary_gain = (
        summaries[f"{primary_family}/trained"]["strict_success_rate"]
        - summaries[f"{primary_family}/frozen"]["strict_success_rate"]
    )
    retention_drop = (
        summaries[f"{retention_family}/frozen"]["strict_success_rate"]
        - summaries[f"{retention_family}/trained"]["strict_success_rate"]
    )
    decision = config["decision"]
    primary_passed = (
        primary_gain >= float(decision["minimum_primary_success_gain"])
        and retention_drop <= float(decision["maximum_retention_success_drop"])
        and (not decision["require_parameter_change"] or train_metrics["parameters_changed"] is True)
        and (not decision["require_fresh_process_reload_parity"] or reload_proof_passed)
        and (not decision["require_isolated_worker_parity"] or worker_same_output)
        and worker_closed
    )
    retention_informative = summaries[f"{retention_family}/frozen"]["strict_successes"] > 0
    go = primary_passed and retention_informative
    source_files = {
        str(path.relative_to(ROOT)): sha256_file(path)
        for path in (
            Path(__file__).resolve(),
            ROOT / "tools/harbor/src/rwkv_clm_harbor/student.py",
            ROOT / "tools/harbor/src/rwkv_clm_harbor/student_training.py",
            ROOT / "tools/harbor/src/rwkv_clm_harbor/proposal_prompt.py",
            ROOT / "tools/harbor/src/rwkv_clm_harbor/student_worker.py",
            ROOT / "tools/harbor/src/rwkv_clm_harbor/terminal.py",
            ROOT / "tools/harbor/src/rwkv_clm_harbor/terminal_agent.py",
        )
    }
    receipt = {
        "format": PILOT_FORMAT,
        "pilot_id": config["pilot_id"],
        "protocol": {
            "config_sha256": config_sha,
            "config_path": str(config_path),
            "frozen_before_outcomes": True,
            "task_families": {"training": sorted(train_families), "evaluation": sorted(eval_families)},
            "source_files": source_files,
            "execution_order": execution_order,
            "scorer": config["scorer"],
            "decision_rules": decision,
            "worker": config["worker"],
            "resources": resources,
            "bwrap_path": bwrap_path,
            "unshare_path": str(Path(unshare).resolve(strict=True)),
            "bwrap_version": version.stdout.strip(),
            "sandbox_preflight": preflight,
            "sandbox_contract": {
                "mount_namespace": True,
                "network_namespace": True,
                "pid_namespace": True,
                "runtime_mounts_read_only": True,
                "writable_host_mounts": ["the task workspace only"],
                "home_and_credentials_mounted": False,
                "capabilities": "all dropped",
                "runtime_mounts": ["/nix/store read-only"],
                "host_shell_fallback": False,
            },
            "student_worker_network_namespace": True,
        },
        "training_data": {
            "path": str(data_path),
            "sha256": data_sha,
            "lineage": lineage,
            "examples": len(train_pairs),
            "task_family_disjoint_from_evaluation": True,
        },
        "actor": {
            "kind": "byte-gru-command-lm",
            "architecture": actor.architecture(),
            "decoder_sha256": trained_manifest["decoder_sha256"],
            "initial_parameter_sha256": initial_parameter_sha,
            "trained_parameter_sha256": train_metrics["final_parameter_sha256"],
            "parameter_bytes_changed": initial_parameter_sha != train_metrics["final_parameter_sha256"],
            "frozen_checkpoint": {"sha256": frozen_manifest["checkpoint_sha256"],
                                  "revision": frozen_manifest["revision"]},
            "trained_checkpoint": {"sha256": trained_manifest["checkpoint_sha256"],
                                   "revision": trained_manifest["revision"]},
            "training_teacher_assisted": False,
            "training_teacher_calls": 0,
            "inference_teacher_calls": 0,
            "generation_limits": DECODER_SPEC,
        },
        "fresh_process_reload": {
            "status": "passed" if reload_proof_passed else "failed",
            "fresh_process": True,
            "network_isolated": True,
            "revision": reload_result["revision"],
            "parameter_sha256": reload_result["parameter_sha256"],
            "same_greedy_output": reload_same_output,
            "detail": reload_result.get("detail"),
            "in_process_command_sha256": _sha_bytes(in_process[0].command.encode("utf-8")) if in_process else None,
            "fresh_process_command_sha256": _sha_bytes(reload_result["command"].encode("utf-8"))
            if reload_result["command"] else None,
            "teacher_calls": 0,
        },
        "student_workers": {
            "arms": worker_startup,
            "trained_probe": worker_probe,
            "teacher_calls": 0,
        },
        "costs": {
            "training": train_metrics,
            "evaluation_generation_ms": sum(float(row["proposal_latency_ms"]) for row in rows),
            "evaluation_command_execution_ms": sum(
                float(row["execution"]["latency_ms"]) for row in rows if row["execution"]
            ),
            "evaluation_tasks": len(rows),
            "full_trial_wall_ms": round((time.perf_counter() - pilot_started) * 1000, 3),
        },
        "outcomes": {
            "summaries": summaries,
            "primary_success_gain": primary_gain,
            "retention_success_drop": retention_drop,
            "retention_clause_informative": retention_informative,
            "primary_gate_passed": primary_passed,
            "decision": "GO" if go else "INCONCLUSIVE" if primary_passed else "NO-GO",
            "scope": "bounded command author; retention unproven when frozen actor has no retained successes",
            "incumbent_default_changed": False,
        },
        "trials": rows,
    }
    receipt_path = output / "receipt.json"
    _write_new(receipt_path, json.dumps(receipt, indent=2, sort_keys=True).encode("utf-8") + b"\n")
    return {"receipt": str(receipt_path), "receipt_sha256": sha256_file(receipt_path),
            "decision": receipt["outcomes"]["decision"], "summaries": summaries}


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == RELOAD_SWITCH:
        return _fresh_reload_main(sys.argv[1:])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path,
                        default=ROOT / "tools/harbor/configs/student_command_actor_20261112.json")
    parser.add_argument("--out", type=Path, required=True,
                        help="new, previously absent directory for the retained pilot receipt and artifacts")
    parser.add_argument("--bwrap", type=str,
                        default=os.environ.get("OPTPILOT_BWRAP") or shutil.which("bwrap"),
                        help="bubblewrap executable; no unsandboxed fallback exists")
    args = parser.parse_args()
    global pilot_started
    pilot_started = time.perf_counter()
    try:
        if not args.bwrap:
            raise RuntimeError("bubblewrap is unavailable; refusing to execute generated commands on the host")
        os.environ["RWKV_HARBOR_STUDENT_BWRAP"] = args.bwrap
        result = _run(args.config.expanduser().resolve(strict=True), args.out.expanduser().resolve(),
                      bwrap_hint=args.bwrap)
    except Exception as exc:
        print(json.dumps({"status": "refused_or_failed", "error": f"{type(exc).__name__}: {exc}"}),
              file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


pilot_started = time.perf_counter()

if __name__ == "__main__":
    raise SystemExit(main())

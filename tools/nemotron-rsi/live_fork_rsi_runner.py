#!/usr/bin/env python3
"""Live 2-Spark Autonomous Forked-Clone Self-RSI Runner (`G0* -> G1 -> G2` + Controls + Blind Lockbox).

Executes the complete Phase-2 Bar-3 + Phase-3 Autonomous Weight-Level RSI campaign on
`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` across `gb10-node-1` (`192.0.2.10`)
and `gb10-node-2` (`192.0.2.11`) with **strictly `teacher_calls = 0`** and **zero human edits**:

  1. Mine (`DEV_RSI_G1` / `DEV_RSI_G2`): Parent's 3-agent `NWSP-1` swarm (`v11rt`) mines
     128-vector-BV64-verified `noble-ssa/0` self-recoveries. NEVER uses reference solutions.
  2. Author (`EditPlan v1`): Parent autonomously authors its own `EditPlan v1` JSON targeting
     `hybrid_surgical` upper layers with `P_null` (`0.90`) + WiSE-FT (`0.50`), validated fail-closed.
  3. Compile Fork (`lora_trainer.py`): Compiles hardlinked BF16 clone on `gb10-node-2` with
     `--network none`, verifying immutable `parent_model_sha256` before and after.
  4. Reload & Gate (`DEV_GUARD` N=48 + `OOF_36`): Reloads fork in a fresh distinct OS PID on
     `gb10-node-2:8102`, evaluates paired Solo weight internalization + 0-loss `OOF_36` chat retention.
  5. Stacked Generation 2 (`G1 -> G2`): Promotes `G1` to `gb10-node-1:8101` (keeping `G0*` immutable),
     mines harder `DEV_RSI_G2` strictly with `G1`, compiles & gates `G2` stacked on `G1`.
  6. Matched-Budget Controls (`EVAL_CONFIRM` N=64): Compiles `frozen_G0_fork` (matched budget mined
     strictly by `G0*`) and `placebo_fork` (label-shuffled wrong answers) and evaluates all 4 arms.
  7. Blind Single-Use External `environment-lab` Lockbox: Grades `G0*` vs `G2` ONCE on stripped
     `expected == {}` tasks and verifies 2nd replay refusal.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import bootstrap_nemotron as bn  # noqa: E402
import edit_curriculum as ec  # noqa: E402
import phase3_tasks as p3  # noqa: E402
import readiness_gate as rg  # noqa: E402
from lab_bridges import env_lockbox_bridge as elb  # noqa: E402
from swarm_comm.noble_ssa_verifier import make_noble_ssa_verifier, verify_noble_ssa  # noqa: E402
from swarm_comm.protocol import DEFAULT_MAX_WIRE_BYTES, NWSP1_SYSTEM_PROMPT  # noqa: E402
from swarm_comm.runtime import NemotronSwarmOrchestrator, SwarmConfig, SwarmTask  # noqa: E402
from weight_editor.edit_plan import (  # noqa: E402
    EditPlan,
    EditPlanValidationError,
    validate_edit_plan,
)

REMOTE_HOME = os.environ.get("RSI_REMOTE_HOME", "/workspace").rstrip("/")
PARENT_HOST = os.environ.get("RSI_PARENT_HOST", "user@192.0.2.10")
FORK_HOST = os.environ.get("RSI_FORK_HOST", "user@192.0.2.11")
PARENT_URL = os.environ.get("RSI_PARENT_ENDPOINT", "http://192.0.2.10:8101/v1")
FORK_URL = os.environ.get("RSI_FORK_ENDPOINT", "http://192.0.2.11:8102/v1")
VLLM_IMAGE = "vllm/vllm-openai:v0.27.1"
MODELS_ROOT = os.environ.get("RSI_MODELS_ROOT", f"{REMOTE_HOME}/models")
REMOTE_WORK = f"{REMOTE_HOME}/nemotron-rsi-work/phase3"
DEFAULT_WS = Path(f"{REMOTE_HOME}/git/rwkv-clm/data/evidence/nemotron_rsi_phase3")


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _ssh_proxy_jump_args() -> list[str]:
    jump = os.environ.get("RSI_SSH_PROXY_JUMP", "").strip()
    return ["-J", jump] if jump else []


def _ssh(host: str, cmd: str, *, timeout: int = 3600) -> str:
    proc = subprocess.run(
        [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=10",
            "-o",
            "ServerAliveInterval=30",
            "-o",
            "ServerAliveCountMax=120",
            *_ssh_proxy_jump_args(),
            host,
            cmd,
        ],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"SSH command failed on {host} (rc={proc.returncode}):\nCMD: {cmd}\n"
            f"STDOUT:\n{proc.stdout[-1500:]}\nSTDERR:\n{proc.stderr[-1500:]}"
        )
    return proc.stdout.strip()


def _rsync_to(local_path: Path, host: str, remote_path: str) -> None:
    import shutil

    jump = os.environ.get("RSI_SSH_PROXY_JUMP", "").strip()
    if shutil.which("rsync"):
        cmd = ["rsync", "-az"]
        if jump:
            cmd.extend(["-e", f"ssh -o BatchMode=yes -J {jump}"])
        cmd.extend([str(local_path), f"{host}:{remote_path}"])
        subprocess.run(cmd, check=True, timeout=300)
        return
    ssh_opts = ["-o", "BatchMode=yes"]
    if jump:
        ssh_opts.extend(["-J", jump])
    lp = Path(local_path)
    if lp.is_dir():
        rem_dir = remote_path.rstrip("/")
        tar_proc = subprocess.Popen(
            ["tar", "czf", "-", "-C", str(lp), "."],
            stdout=subprocess.PIPE,
        )
        try:
            subprocess.run(
                ["ssh", *ssh_opts, host, f"mkdir -p {rem_dir} && tar xzf - -C {rem_dir}"],
                stdin=tar_proc.stdout,
                check=True,
                timeout=300,
            )
        finally:
            if tar_proc.stdout is not None:
                tar_proc.stdout.close()
            rc_t = tar_proc.wait(timeout=30)
            if rc_t != 0:
                raise RuntimeError(f"tar stream failed (rc={rc_t}) for {lp}")
    else:
        subprocess.run(
            ["scp", "-q", *ssh_opts, str(lp), f"{host}:{remote_path}"],
            check=True,
            timeout=300,
        )


def _remote_model_index_sha(host: str, model_dir: str) -> str:
    out = _ssh(host, f"sha256sum {model_dir}/model.safetensors.index.json | awk '{{print $1}}'")
    return out.strip()


def _remote_dir_manifest_sha(host: str, model_dir: str) -> str:
    # Fast custody hash over clone_manifest.json + model.safetensors.index.json + shard sizes/names
    dir_json = json.dumps(model_dir)
    cmd = (
        f"python3 -c 'import hashlib, pathlib; d=pathlib.Path({dir_json}); "
        "h=hashlib.sha256(); "
        "[h.update((p.name + \":\" + str(p.stat().st_size) + \"\\n\").encode()) for p in sorted(d.glob(\"*.safetensors\"))]; "
        "idx=d/\"model.safetensors.index.json\"; h.update(idx.read_bytes()); "
        "cm=d/\"clone_manifest.json\"; "
        "h.update(cm.read_bytes()) if cm.exists() else None; "
        "print(h.hexdigest())'"
    )
    return _ssh(host, cmd).strip()


def _restart_vllm_container(
    host: str,
    container_name: str,
    port: int,
    model_dir: str,
    *,
    wait_timeout_s: int = 1200,
) -> dict[str, Any]:
    """Restart vLLM container on `host` serving `model_dir` in a fresh OS PID and wait for /v1/models.

    If `container_name` is already healthy and serving the exact requested `model_dir`, reuses it
    idempotently without triggering a redundant 12-minute cold vLLM reload.
    """
    t0 = time.perf_counter()
    ip = host.split("@")[1]
    url = f"http://{ip}:{port}/v1/models"
    try:
        probe = subprocess.run(
            ["curl", "-sf", "--connect-timeout", "3", "--max-time", "5", url],
            capture_output=True,
            text=True,
            timeout=8,
            check=False,
        )
        if probe.returncode == 0 and probe.stdout.strip():
            data = json.loads(probe.stdout)
            if data["data"][0]["root"] == model_dir:
                pid_s = _ssh(host, f"docker inspect {container_name} --format '{{{{.State.Pid}}}}'")
                return {
                    "host": host,
                    "container": container_name,
                    "port": port,
                    "model_dir": model_dir,
                    "pid": int(pid_s),
                    "reload_wall_s": round(time.perf_counter() - t0, 2),
                    "reused_hot": True,
                }
    except Exception:
        pass

    launch = (
        f"set -euo pipefail; "
        f"docker stop {container_name} || true; "
        f"docker rm {container_name} || true; "
        f"sleep 2; "
        f"docker run -d --name {container_name} --device nvidia.com/gpu=all --ipc=host "
        f"  -p {port}:{port} "
        f"  -v {MODELS_ROOT}:{MODELS_ROOT}:ro "
        f"  -v /workspace/.cache/vllm:/root/.cache/vllm "
        f"  -v /workspace/.cache/flashinfer:/root/.cache/flashinfer "
        f"  {VLLM_IMAGE} "
        f"  --model {model_dir} "
        f"  --served-model-name nemotron-3.5-lightning-30b-a3b-bf16 "
        f"  --host 0.0.0.0 --port {port} "
        f"  --dtype bfloat16 "
        f"  --gpu-memory-utilization 0.70 "
        f"  --max-model-len 16384 "
        f"  --max-num-seqs 16 "
        f"  --mamba-backend flashinfer "
        f"  --mamba-ssm-cache-dtype float16 "
        f"  --enable-prefix-caching "
        f"  --reasoning-parser nemotron_v3 "
        f"  --tool-call-parser qwen3_coder "
        f"  --enable-auto-tool-choice"
    )
    _ssh(host, launch, timeout=120)

    ip = host.split("@")[1]
    url = f"http://{ip}:{port}/v1/models"
    deadline = time.perf_counter() + wait_timeout_s
    last_err = ""
    while time.perf_counter() < deadline:
        try:
            proc = subprocess.run(
                ["curl", "-sf", "--connect-timeout", "3", "--max-time", "6", url],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                data = json.loads(proc.stdout)
                root_served = data["data"][0]["root"]
                pid_s = _ssh(host, f"docker inspect {container_name} --format '{{{{.State.Pid}}}}'")
                if root_served != model_dir:
                    raise RuntimeError(f"vLLM served {root_served!r} != requested {model_dir!r}")
                return {
                    "host": host,
                    "container": container_name,
                    "port": port,
                    "model_dir": model_dir,
                    "pid": int(pid_s),
                    "reload_wall_s": round(time.perf_counter() - t0, 2),
                }
            last_err = proc.stderr
        except subprocess.TimeoutExpired:
            last_err = "curl timeout"
        time.sleep(5)
    logs = _ssh(host, f"docker logs --tail 35 {container_name} 2>&1 || true")
    raise RuntimeError(f"vLLM {container_name}@{host}:{port} failed health check ({last_err}):\n{logs}")


def _sync_edited_clone_fork_to_parent(clone_name: str) -> None:
    """Hardlink base model on gb10-node-1 and stream ONLY edited shards of `clone_name` from gb10-node-2."""
    _ssh(
        FORK_HOST,
        f"docker run --rm -v {MODELS_ROOT}:/m alpine:latest chmod -R a+rX /m/{clone_name}",
        timeout=120,
    )
    # Query exact modified shards from clone_manifest.json
    edited_json = _ssh(
        FORK_HOST,
        f"python3 -c 'import json; m=json.loads(open(\"{MODELS_ROOT}/{clone_name}/clone_manifest.json\").read()); "
        "print(json.dumps(m.get(\"edited_shards\") or m.get(\"rewritten_shards\") or []))'",
    )
    edited_shards: list[str] = json.loads(edited_json)
    if not edited_shards:
        # Fallback: copy all non-hardlinked safetensors (nlink == 1)
        out = _ssh(
            FORK_HOST,
            f"python3 -c 'import json, pathlib; d=pathlib.Path(\"{MODELS_ROOT}/{clone_name}\"); "
            "print(json.dumps([p.name for p in sorted(d.glob(\"*.safetensors\")) if p.stat().st_nlink == 1]))'",
        )
        edited_shards = json.loads(out)
    files_to_copy = edited_shards + ["clone_manifest.json", "train_receipt.json"]
    # Prepare destination by hardlinking brittonr-owned base untouched shards (avoids fs.protected_hardlinks=1 on root-owned files)
    _ssh(
        PARENT_HOST,
        f"rm -rf {MODELS_ROOT}/{clone_name} && "
        f"cp -al {MODELS_ROOT}/nemotron-3.5-lightning-30b-a3b-bf16 {MODELS_ROOT}/{clone_name} && "
        + " ".join(f"rm -f {MODELS_ROOT}/{clone_name}/{f} &&" for f in files_to_copy)
        + " true",
        timeout=120,
    )
    tar_files = " ".join(files_to_copy)
    cmd = (
        f"ssh -o BatchMode=yes {FORK_HOST} 'tar -C {MODELS_ROOT}/{clone_name} -cf - {tar_files}' | "
        f"ssh -o BatchMode=yes {PARENT_HOST} 'tar -C {MODELS_ROOT}/{clone_name} -xf -'"
    )
    subprocess.run(["bash", "-c", cmd], check=True, timeout=600)


def eval_solo_tasks(
    endpoint: str,
    tasks: Sequence[p3.Phase3Task],
    *,
    seed: int = 20261203,
    max_workers: int = 6,
) -> dict[str, Any]:
    """Evaluate 1-shot deterministic Solo `noble-ssa/0` pass rate (weight-internalization probe)."""
    t0 = time.perf_counter()
    client = bn.LiveNemotronClient(endpoint, model="auto", timeout_s=180.0, enable_thinking=False)

    def _one(t: p3.Phase3Task) -> dict[str, Any]:
        prompt = (
            f"TASK_ID={t.task_id}\n"
            f"Function name: {t.case.fn_name}\n"
            f"Target specification (64-bit wrapping two's-complement BitVec64): {t.case.spec_desc}\n"
            f"Initial buggy noble-ssa/0 function:\n{t.case.buggy_ssa}\n"
            "Return ONLY the repaired noble-ssa/0 function."
        )
        r = client.complete(
            "solo_ssa",
            [
                {"role": "system", "content": bn.SOLO_SSA_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            max_tokens=512,
            temperature=0.0,
            seed=seed,
        )
        code = bn.extract_noble_ssa_function(r.content)
        rep = verify_noble_ssa(
            code,
            t.case.spec_fn,
            expected_params=t.case.num_params,
            public_vectors=t.pub_vecs,
            hidden_vectors=t.hid_vecs,
        )
        return {
            "task_id": t.task_id,
            "family": t.family,
            "tier": t.tier,
            "ok": bool(rep.ok),
            "err_code": rep.err_code,
        }

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        rows = list(pool.map(_one, tasks))
    passed = sum(1 for r in rows if r["ok"])
    return {
        "n_tasks": len(tasks),
        "passed": passed,
        "pass_rate": round(passed / len(tasks), 6) if tasks else 0.0,
        "per_task_ok": {r["task_id"]: r["ok"] for r in rows},
        "truncation": client.truncation.to_dict(),
        "wall_secs": round(time.perf_counter() - t0, 2),
    }


def eval_oof_36(endpoint: str, *, seed: int = 20261203) -> dict[str, Any]:
    """Evaluate all 36 neutral OOF_36 general chat/math/logic anchors (forgetting guard)."""
    t0 = time.perf_counter()
    client = bn.LiveNemotronClient(endpoint, model="auto", timeout_s=180.0, enable_thinking=False)
    anchors = ec.build_chat_anchors_36()
    per_id: dict[str, bool] = {}
    passed = 0
    for idx, a in enumerate(anchors):
        r = client.complete(
            "oof_anchor",
            list(a["messages"]),
            max_tokens=64,
            temperature=0.0,
            seed=seed + 40_000 + idx,
        )
        ok = bn.grade_oof_anchor_response(a, r.content)
        per_id[str(a["id"])] = ok
        if ok:
            passed += 1
    return {
        "total": len(anchors),
        "passed": passed,
        "pass_rate": round(passed / len(anchors), 6),
        "per_id_ok": per_id,
        "wall_secs": round(time.perf_counter() - t0, 2),
    }


def mine_self_recoveries(
    endpoint: str,
    tasks: Sequence[p3.Phase3Task],
    *,
    out_jsonl: Path,
    gen_tag: str,
    seed: int = 20261203,
    max_workers: int = 6,
) -> dict[str, Any]:
    """Mine 128-vector-BV64-verified self-recoveries using Parent's OWN 3-agent NWSP-1 swarm.

    Strictly ZERO teacher calls (`teacher_calls = 0`) and ZERO reference solutions used:
    every SFT target is `receipt.final_code` produced autonomously by the model itself!
    """
    t0 = time.perf_counter()
    client = bn.LiveNemotronClient(endpoint, model="auto", timeout_s=180.0, enable_thinking=False)
    orch = NemotronSwarmOrchestrator(
        client,
        config=SwarmConfig(
            max_wire_bytes=DEFAULT_MAX_WIRE_BYTES,
            strict_u1=False,
            allow_u1_kv=True,
            max_repair_rounds=6,
            max_wire_retries=1,
            enable_weight_handoff=False,
            max_tokens_per_hop=256,
            temperature=0.0,
            round_temperatures=(0.0, 0.0, 0.80, 1.05, 1.25, 1.45),
            enable_patcher_synthesis=True,
            patcher_synthesis_max_tokens=512,
            revert_on_syntax_error=True,
            audit_initial_on_public_pass=True,
            seed=seed,
        ),
    )

    def _mine_one(t: p3.Phase3Task) -> dict[str, Any]:
        solo_prompt = (
            f"TASK_ID={t.task_id}\n"
            f"Function name: {t.case.fn_name}\n"
            f"Target specification (64-bit wrapping two's-complement BitVec64): {t.case.spec_desc}\n"
            f"Initial buggy noble-ssa/0 function:\n{t.case.buggy_ssa}\n"
            "Return ONLY the repaired noble-ssa/0 function."
        )
        s_resp = client.complete(
            "solo_ssa",
            [
                {"role": "system", "content": bn.SOLO_SSA_SYSTEM_PROMPT},
                {"role": "user", "content": solo_prompt},
            ],
            max_tokens=512,
            temperature=0.0,
            seed=seed + t.variant,
        )
        s_code = bn.extract_noble_ssa_function(s_resp.content)
        s_rep = verify_noble_ssa(
            s_code,
            t.case.spec_fn,
            expected_params=t.case.num_params,
            public_vectors=t.pub_vecs,
            hidden_vectors=t.hid_vecs,
        )

        st = SwarmTask(
            task_id=t.task_id,
            spec=f"{t.case.spec_desc}\n{t.case.buggy_ssa}",
            scope=t.case.scope,
            initial_code=t.case.buggy_ssa,
        )
        vf = make_noble_ssa_verifier(
            t.case.spec_fn,
            expected_params=t.case.num_params,
            public_vectors=t.pub_vecs,
            hidden_vectors=t.hid_vecs,
        )
        rcpt = orch.run_episode(st, verifier=vf)
        sw_ok = bool(rcpt.public_passed and rcpt.hidden_passed)
        # Double-verify autonomous final_code independently before ever admitting to SFT!
        admitted_code = ""
        if sw_ok and rcpt.final_code.strip():
            recheck = verify_noble_ssa(
                rcpt.final_code,
                t.case.spec_fn,
                expected_params=t.case.num_params,
                public_vectors=t.pub_vecs,
                hidden_vectors=t.hid_vecs,
            )
            if recheck.ok:
                admitted_code = rcpt.final_code.strip() + "\n"
            else:
                sw_ok = False
        return {
            "task": t,
            "solo_prompt": solo_prompt,
            "solo_ok": bool(s_rep.ok),
            "swarm_ok": sw_ok,
            "admitted_code": admitted_code,
            "metrics": rcpt.metrics,
            "accepted_frames": rcpt.accepted_frames,
        }

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        results = list(pool.map(_mine_one, tasks))

    solo_passed = sum(1 for r in results if r["solo_ok"])
    swarm_passed = sum(1 for r in results if r["swarm_ok"])
    recoveries = [r for r in results if r["swarm_ok"] and not r["solo_ok"] and r["admitted_code"]]
    all_solved = [r for r in results if r["swarm_ok"] and r["admitted_code"]]
    n10 = len(recoveries)
    n01 = sum(1 for r in results if r["solo_ok"] and not r["swarm_ok"])

    # Build strictly self-discovered SFT dataset:
    # - Upweight genuine self-recoveries (2x) + include all swarm-verified self-solutions (1x)
    #   so the model consolidates its own swarm discoveries into 1-shot weights without forgetting!
    sft_records: list[dict[str, Any]] = []
    for dup, group in ((2, recoveries), (1, [r for r in all_solved if r["solo_ok"]])):
        for copy_i in range(dup):
            for r in group:
                t: p3.Phase3Task = r["task"]
                sft_records.append(
                    {
                        "id": f"{gen_tag}-self-{t.task_id}-c{copy_i}",
                        "track": "track_a_ssa_self_rsi",
                        "split": t.split_id,
                        "family": t.family,
                        "provenance": "autonomous_swarm_self_discovery",
                        "teacher_calls": 0,
                        "messages": [
                            {"role": "system", "content": bn.SOLO_SSA_SYSTEM_PROMPT},
                            {"role": "user", "content": r["solo_prompt"]},
                            {"role": "assistant", "content": r["admitted_code"]},
                        ],
                    }
                )

    rng = random.Random(seed)
    rng.shuffle(sft_records)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as f:
        for rec in sft_records:
            f.write(json.dumps(rec, sort_keys=True) + "\n")
    ds_sha = _sha256_file(out_jsonl)

    total_hops = sum(r["metrics"].total_hops for r in results)
    valid_hops = sum(r["metrics"].accepted_frames for r in results)
    wire_rate = round(valid_hops / total_hops, 6) if total_hops else 0.0

    return {
        "gen_tag": gen_tag,
        "split_id": tasks[0].split_id if tasks else "",
        "n_tasks": len(tasks),
        "solo_passed": solo_passed,
        "swarm_passed": swarm_passed,
        "n10_recoveries": n10,
        "n01_losses": n01,
        "mcnemar_p1": rg.exact_mcnemar_one_sided(n10, n01),
        "sft_record_count": len(sft_records),
        "dataset_path": str(out_jsonl),
        "dataset_sha256": ds_sha,
        "wire_valid_rate": wire_rate,
        "total_hops": total_hops,
        "valid_hops": valid_hops,
        "truncation": client.truncation.to_dict(),
        "teacher_calls": 0,
        "worker_secs": round(time.perf_counter() - t0, 2),
    }


def make_placebo_dataset(source_jsonl: Path, out_jsonl: Path, *, seed: int = 20261203) -> str:
    """Create a label-shuffled placebo dataset (same prompts, mismatched wrong-task targets)."""
    recs = [json.loads(ln) for ln in source_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(recs) < 2:
        raise ValueError("Need >= 2 records to construct shuffled placebo dataset")
    targets = [r["messages"][-1]["content"] for r in recs]
    # Derangement shift so NO prompt keeps its own task's function!
    shifted = targets[1:] + targets[:1]
    out_recs = []
    for i, r in enumerate(recs):
        cp = json.loads(json.dumps(r))
        cp["id"] = f"placebo-{i:04d}"
        cp["provenance"] = "shuffled_placebo_control"
        cp["messages"][-1]["content"] = shifted[i]
        out_recs.append(cp)
    rng = random.Random(seed + 999)
    rng.shuffle(out_recs)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as f:
        for rec in out_recs:
            f.write(json.dumps(rec, sort_keys=True) + "\n")
    return _sha256_file(out_jsonl)


def author_autonomous_edit_plan(
    endpoint: str,
    *,
    plan_id: str,
    parent_model_sha256: str,
    dataset_sha256: str,
    anchor_set_sha256: str,
    out_path: Path,
    merge_scale: float = 0.5,
    lora_rank: int = 16,
    lora_alpha: float = 32.0,
) -> dict[str, Any]:
    """Have Parent Nemotron autonomously author its own `EditPlan v1` JSON (`teacher_calls = 0`).

    Validates fail-closed via `validate_edit_plan` (blocking any frozen tensor or unsafe cap).
    """
    client = bn.LiveNemotronClient(endpoint, model="auto", timeout_s=180.0, enable_thinking=False)
    sys_prompt = (
        "You are Nemotron-3.5-Lightning's autonomous Weight-Editor agent. "
        "Emit ONLY one valid `edit_plan.v1` JSON object (no markdown, no prose, no <think>). "
        "NEVER target frozen tensors (mtp.*, embeddings, lm_head, *norm*, conv1d, a_log, dt_bias, gate.weight)."
    )
    user_prompt = (
        f"Author an `edit_plan.v1` JSON plan with exact required fields:\n"
        f"- schema_version: \"edit_plan.v1\"\n"
        f"- plan_id: \"{plan_id}\"\n"
        f"- author: \"nemotron_self_editor\"\n"
        f"- parent_model_sha256: \"{parent_model_sha256}\"\n"
        f"- dataset_sha256: \"{dataset_sha256}\"\n"
        f"- anchor_set_sha256: \"{anchor_set_sha256}\"\n"
        f"- target_preset: \"hybrid_surgical\"\n"
        f"- layer_indices: [26, 33, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51]\n"
        f"- target_tensor_patterns: [\"backbone.layers.{{L}}.mixer.o_proj.weight\", \"backbone.layers.{{L}}.mixer.out_proj.weight\", \"backbone.layers.{{L}}.mixer.shared_experts.down_proj.weight\"]\n"
        f"- routed_expert_ids: null\n"
        f"- lora_rank: {lora_rank}\n"
        f"- lora_alpha: {lora_alpha}\n"
        f"- pnull_energy_keep: 0.9\n"
        f"- pnull_max_rows: 16\n"
        f"- merge_scale: {merge_scale}\n"
        f"- max_delta_frob_budget: 10.0\n"
        f"- max_rel_param_drift: 0.25\n"
        f"- guard_min_net_gain: 1.0\n"
        f"- guard_max_loss_rate: 0.1\n"
        f"- notes: \"Autonomous Phase-3 self-distillation plan (teacher_calls=0)\"\n"
        "Return ONLY the raw JSON object."
    )
    plan_dict: dict[str, Any] | None = None
    last_err = ""
    for attempt in range(3):
        resp = client.complete(
            "weight_editor",
            [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=768,
            temperature=0.0 if attempt == 0 else 0.2,
            seed=20261203 + attempt,
        )
        parsed = bn.extract_json_object(resp.content)
        if parsed is None:
            last_err = "E_INVALID_JSON"
            continue
        try:
            plan = EditPlan.from_dict(parsed)
            resolved = validate_edit_plan(plan)
            # Enforce exact requested custody hashes & conservative merge_scale
            if (
                plan.parent_model_sha256 == parent_model_sha256
                and plan.dataset_sha256 == dataset_sha256
                and plan.anchor_set_sha256 == anchor_set_sha256
                and plan.target_preset == "hybrid_surgical"
                and plan.merge_scale <= merge_scale + 1e-6
                and len(resolved) > 0
            ):
                plan_dict = plan.to_dict()
                break
            last_err = "E_PLAN_FIELD_MISMATCH"
        except (EditPlanValidationError, Exception) as exc:
            last_err = f"{getattr(exc, 'code', 'E_INVALID')}: {exc}"

    if plan_dict is None:
        raise RuntimeError(f"Parent failed autonomous EditPlan v1 authoring after 3 tries: {last_err}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(plan_dict, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return plan_dict


def compile_fork_on_spark_a0a0(
    *,
    plan_path: Path,
    dataset_path: Path,
    anchors_path: Path,
    parent_remote_dir: str,
    clone_remote_dir: str,
    tag: str,
    epochs: int = 2,
    lr: float = 8e-5,
    grad_accum: int = 4,
    exact_steps: int | None = None,
    max_seq_len: int = 1024,
    forbid_train_truncation: bool = False,
    gram_cache_remote: str | None = None,
) -> dict[str, Any]:
    """Stop nemotron-fork on gb10-node-2, run lora_trainer.py + P_null + WiSE-FT, return train_receipt."""
    t0 = time.perf_counter()
    _ssh(FORK_HOST, f"mkdir -p {REMOTE_WORK}/{tag}")
    _rsync_to(plan_path, FORK_HOST, f"{REMOTE_WORK}/{tag}/plan.json")
    _rsync_to(dataset_path, FORK_HOST, f"{REMOTE_WORK}/{tag}/dataset.jsonl")
    _rsync_to(anchors_path, FORK_HOST, f"{REMOTE_WORK}/{tag}/anchors.jsonl")
    _rsync_to(_THIS_DIR, FORK_HOST, "/workspace/nemotron-rsi-work/code_phase3/")

    parent_sha_before = _remote_dir_manifest_sha(FORK_HOST, parent_remote_dir)

    # Idempotent reuse if this exact clone already completed training & receipt sealing.
    already_built = (
        subprocess.run(
            ["ssh", "-o", "BatchMode=yes", FORK_HOST, f"test -f {clone_remote_dir}/train_receipt.json"],
            check=False,
        ).returncode
        == 0
    )
    if not already_built:
        cmd = (
            f"set -euo pipefail; "
            f"docker stop nemotron-fork || true; "
            f"docker rm nemotron-fork || true; "
            f"sleep 2; "
            f"docker run --rm --device nvidia.com/gpu=all --ipc=host --network none "
            f"  -v {MODELS_ROOT}:{MODELS_ROOT} "
            f"  -v /workspace/nemotron-rsi-work:/work "
            f"  --entrypoint bash "
            f"  {VLLM_IMAGE} -c '"
            f"    python3 /work/code_phase3/nemotron-rsi/weight_editor/lora_trainer.py "
            f"      --plan /work/phase3/{tag}/plan.json "
            f"      --parent-dir {parent_remote_dir} "
            f"      --clone-dir {clone_remote_dir} "
            f"      --dataset /work/phase3/{tag}/dataset.jsonl "
            f"      --anchors /work/phase3/{tag}/anchors.jsonl "
            f"      --epochs {epochs} "
            f"      --lr {lr} "
            f"      --grad-accum {grad_accum} "
            f"      --max-seq-len {max_seq_len} "
            + (f"      --exact-steps {int(exact_steps)} " if exact_steps is not None else "")
            + ("      --forbid-train-truncation " if forbid_train_truncation else "")
            + (f"      --gram-cache {gram_cache_remote} " if gram_cache_remote else "")
            + f"      --no-grad-checkpointing "
            f"      --overwrite-clone "
            f"      --save-delta-bundle /work/phase3/{tag}/deltas_{tag}.pt "
            f"      --max-gpu-seconds 3600 && "
            f"    chmod -R a+rX {clone_remote_dir}'"
        )
        _ssh(FORK_HOST, cmd, timeout=3600)

    parent_sha_after = _remote_dir_manifest_sha(FORK_HOST, parent_remote_dir)
    if parent_sha_before != parent_sha_after:
        raise RuntimeError(f"CRITICAL: Parent checkpoint mutated during fork build ({parent_sha_before} != {parent_sha_after})!")
    clone_sha = _remote_dir_manifest_sha(FORK_HOST, clone_remote_dir)
    rcpt_raw = _ssh(FORK_HOST, f"cat {clone_remote_dir}/train_receipt.json")
    train_rcpt = json.loads(rcpt_raw)
    return {
        "tag": tag,
        "parent_remote_dir": parent_remote_dir,
        "clone_remote_dir": clone_remote_dir,
        "parent_sha_before": parent_sha_before,
        "parent_sha_after": parent_sha_after,
        "parent_untouched": True,
        "clone_sha256": clone_sha,
        "train_receipt": train_rcpt,
        "worker_secs": round(time.perf_counter() - t0, 2),
    }


def paired_contrast(a_ok: Mapping[str, bool], b_ok: Mapping[str, bool]) -> dict[str, Any]:
    """Paired McNemar contrast for `b` (candidate) vs `a` (baseline)."""
    keys = sorted(set(a_ok.keys()) & set(b_ok.keys()))
    n10 = sum(1 for k in keys if b_ok[k] and not a_ok[k])
    n01 = sum(1 for k in keys if a_ok[k] and not b_ok[k])
    n11 = sum(1 for k in keys if a_ok[k] and b_ok[k])
    n00 = sum(1 for k in keys if not a_ok[k] and not b_ok[k])
    a_pass = n11 + n01
    b_pass = n11 + n10
    return {
        "n_tasks": len(keys),
        "baseline_passed": a_pass,
        "candidate_passed": b_pass,
        "n10_wins": n10,
        "n01_losses": n01,
        "n11_both": n11,
        "n00_neither": n00,
        "net_gain": b_pass - a_pass,
        "old_code_loss_rate": round((n01 / a_pass), 6) if a_pass > 0 else (1.0 if n01 > 0 else 0.0),
        "mcnemar_p1": rg.exact_mcnemar_one_sided(n10, n01),
    }


def run_blind_external_lockbox(
    *,
    baseline_endpoint: str,
    candidate_endpoint: str,
    baseline_label: str,
    candidate_label: str,
    baseline_sha256: str,
    candidate_sha256: str,
    ws_dir: Path,
) -> dict[str, Any]:
    """Mint, run, and grade ONCE on `OnixResearch/environment-lab`'s blind `noble-ssa/0` lockbox."""
    lb_root = ws_dir / "external_lockbox"
    lb_root.mkdir(parents=True, exist_ok=True)
    lockbox_id = f"nemotron35-rsi-lockbox-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}"
    minted = elb.mint_lockbox(lb_root, lockbox_id=lockbox_id)
    pub_tasks = minted.public_tasks["tasks"]

    def _solve_all(endpoint: str) -> list[dict[str, Any]]:
        client = bn.LiveNemotronClient(endpoint, model="auto", timeout_s=180.0, enable_thinking=False)

        def _one(task: Mapping[str, Any]) -> dict[str, Any]:
            tid = str(task["task_id"])
            fn_name = str(task.get("fn_name") or task.get("function_name") or "f")
            spec = str(task.get("spec_text") or task.get("spec_desc") or task.get("spec") or "")
            num_params = int(task.get("num_params", 3))
            param_names = ["%a: i64", "%b: i64", "%c: i64", "%d: i64"][:num_params]
            sig = f"fn {fn_name}({', '.join(param_names)}) -> i64"
            buggy = str(task.get("initial_ssa") or task.get("buggy_ssa") or "")
            if buggy.strip():
                prompt = (
                    f"TASK_ID={tid}\nFunction name: {fn_name}\n"
                    f"Target specification (64-bit wrapping two's-complement BitVec64): {spec}\n"
                    f"Initial buggy noble-ssa/0 function:\n{buggy}\n"
                    "Return ONLY the repaired noble-ssa/0 function."
                )
            else:
                prompt = (
                    f"TASK_ID={tid}\nFunction signature: {sig}\n"
                    f"Target specification (64-bit wrapping two's-complement BitVec64): {spec}\n"
                    "Synthesize and return ONLY the complete valid noble-ssa/0 function implementing this specification."
                )
            r = client.complete(
                "lockbox_solo",
                [
                    {"role": "system", "content": bn.SOLO_SSA_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                max_tokens=512,
                temperature=0.0,
                seed=20261203,
            )
            return {
                "task_id": tid,
                "ssa_source": bn.extract_noble_ssa_function(r.content),
                "claimed_pass": False,
            }

        with ThreadPoolExecutor(max_workers=6) as pool:
            return list(pool.map(_one, pub_tasks))

    base_subs = _solve_all(baseline_endpoint)
    cand_subs = _solve_all(candidate_endpoint)

    sub_payload = elb.build_submission_payload(
        lockbox_id=minted.lockbox_id,
        attempt_id="attempt-01",
        model_label="nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
        candidate_arm_id=candidate_label,
        candidate_sha256=candidate_sha256,
        root_arm_id=baseline_label,
        root_sha256=baseline_sha256,
        arms={
            baseline_label: base_subs,
            candidate_label: cand_subs,
        },
    )
    graded = elb.grade_submissions(
        minted,
        sub_payload,
        out_dir=lb_root / "grade_attempt_01",
    )

    # Confirm single-use 2nd replay refusal!
    replay_refused = False
    try:
        elb.grade_submissions(
            minted,
            sub_payload,
            out_dir=lb_root / "grade_attempt_02_replay",
        )
    except elb.LockboxReplayRefusedError:
        replay_refused = True

    result = {
        "lockbox_id": minted.lockbox_id,
        "seed_domain": minted.seed_domain,
        "n_tasks": len(pub_tasks),
        "baseline_label": baseline_label,
        "candidate_label": candidate_label,
        "decision": graded.decision,
        "passed": graded.passed,
        "replay_refused_verified": replay_refused,
        "aggregate_verdict": graded.aggregate_verdict,
        "receipt": graded.receipt,
    }
    (ws_dir / "lockbox_verdict.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return result


def run_full_campaign(ws_dir: Path, *, merge_scale: float = 0.5, epochs: int = 2, lr: float = 8e-5) -> dict[str, Any]:
    """Execute complete unattended G0* -> G1 -> G2 + Matched-Budget Controls + Blind Lockbox."""
    ws_dir.mkdir(parents=True, exist_ok=True)
    anchors_path = ws_dir / "chat_anchors_36.jsonl"
    anchors = ec.build_chat_anchors_36()
    with anchors_path.open("w", encoding="utf-8") as f:
        for a in anchors:
            f.write(json.dumps(a, sort_keys=True) + "\n")
    anchors_sha = _sha256_file(anchors_path)

    dev_g1 = p3.build_dev_rsi_g1(64)
    dev_g2 = p3.build_dev_rsi_g2(64)
    dev_guard = p3.build_dev_guard(48)
    eval_confirm = p3.build_eval_confirm(64)
    kc_guard = p3.run_rule_kill_control(dev_guard)
    kc_confirm = p3.run_rule_kill_control(eval_confirm)

    print(f"[{_utc_now()}] Phase-3 Campaign Start | Rule kill-control: GUARD={kc_guard['pass_rate']:.3f} CONFIRM={kc_confirm['pass_rate']:.3f}", flush=True)

    # Ensure G0* baseline measurements on DEV_GUARD, EVAL_CONFIRM, OOF_36 (gb10-node-1:8101)
    g0_pid = int(_ssh(PARENT_HOST, "docker inspect nemotron-parent --format '{{.State.Pid}}'"))
    g0_index_sha = _remote_model_index_sha(FORK_HOST, f"{MODELS_ROOT}/nemotron-g0-root")

    print(f"[{_utc_now()}] Evaluating G0* (PID={g0_pid}) on DEV_GUARD (48), EVAL_CONFIRM (64), OOF_36...", flush=True)
    g0_guard = eval_solo_tasks(PARENT_URL, dev_guard)
    g0_confirm = eval_solo_tasks(PARENT_URL, eval_confirm)
    g0_oof = eval_oof_36(PARENT_URL)
    print(f"[{_utc_now()}] G0* Baseline: DEV_GUARD={g0_guard['passed']}/48 ({g0_guard['pass_rate']*100:.1f}%) | EVAL_CONFIRM={g0_confirm['passed']}/64 ({g0_confirm['pass_rate']*100:.1f}%) | OOF_36={g0_oof['passed']}/36", flush=True)

    # ------------------------------------------------------------------
    # GEN 1: G0* -> G1 (Autonomous mining + EditPlan + P_null/WiSE-FT + Guard)
    # ------------------------------------------------------------------
    print(f"[{_utc_now()}] [GEN 1] Mining DEV_RSI_G1 (64 tasks) with G0* 3-agent NWSP-1 swarm...", flush=True)
    g1_ds = ws_dir / "g1_self_discoveries.jsonl"
    mine_g1 = mine_self_recoveries(PARENT_URL, dev_g1, out_jsonl=g1_ds, gen_tag="g1")
    print(f"[{_utc_now()}] [GEN 1] Mined: Solo={mine_g1['solo_passed']}/64 Swarm={mine_g1['swarm_passed']}/64 Recoveries={mine_g1['n10_recoveries']}W:{mine_g1['n01_losses']}L SFT={mine_g1['sft_record_count']} wire={mine_g1['wire_valid_rate']*100:.1f}%", flush=True)

    g1_plan_path = ws_dir / "plan_g1.json"
    g1_plan = author_autonomous_edit_plan(
        PARENT_URL,
        plan_id="nemotron35-phase3-autonomous-g1",
        parent_model_sha256=g0_index_sha,
        dataset_sha256=mine_g1["dataset_sha256"],
        anchor_set_sha256=anchors_sha,
        out_path=g1_plan_path,
        merge_scale=merge_scale,
    )
    print(f"[{_utc_now()}] [GEN 1] Autonomous EditPlan v1 authored & validated (plan_id={g1_plan['plan_id']}). Compiling G1 on gb10-node-2...", flush=True)

    g1_remote = f"{MODELS_ROOT}/nemotron-p3-g1-clone"
    build_g1 = compile_fork_on_spark_a0a0(
        plan_path=g1_plan_path,
        dataset_path=g1_ds,
        anchors_path=anchors_path,
        parent_remote_dir=f"{MODELS_ROOT}/nemotron-g0-root",
        clone_remote_dir=g1_remote,
        tag="g1",
        epochs=epochs,
        lr=lr,
    )
    reload_g1 = _restart_vllm_container(FORK_HOST, "nemotron-fork", 8102, g1_remote)
    print(f"[{_utc_now()}] [GEN 1] G1 reloaded on gb10-node-2:8102 (PID={reload_g1['pid']}, {reload_g1['reload_wall_s']}s). Evaluating DEV_GUARD + OOF_36...", flush=True)

    g1_guard = eval_solo_tasks(FORK_URL, dev_guard)
    g1_oof = eval_oof_36(FORK_URL)
    c_g1_guard = paired_contrast(g0_guard["per_task_ok"], g1_guard["per_task_ok"])
    g1_oof_losses = sum(1 for k, v in g0_oof["per_id_ok"].items() if v and not g1_oof["per_id_ok"].get(k, False))
    g1_promoted = (
        c_g1_guard["net_gain"] >= 1
        and c_g1_guard["old_code_loss_rate"] <= 0.10
        and g1_oof_losses == 0
    )
    print(f"[{_utc_now()}] [GEN 1] G1 vs G0* DEV_GUARD: {g1_guard['passed']}/48 vs {g0_guard['passed']}/48 (net={c_g1_guard['net_gain']:+d}, {c_g1_guard['n10_wins']}W:{c_g1_guard['n01_losses']}L, p1={c_g1_guard['mcnemar_p1']:.4g}, oof_losses={g1_oof_losses}) -> PROMOTED={g1_promoted}", flush=True)

    # Save Gen-1 checkpoint receipt immediately!
    gen1_summary = {
        "g0_guard": g0_guard,
        "g0_confirm": g0_confirm,
        "g0_oof": g0_oof,
        "mine_g1": mine_g1,
        "plan_g1": g1_plan,
        "build_g1": build_g1,
        "reload_g1": reload_g1,
        "g1_guard": g1_guard,
        "g1_oof": g1_oof,
        "g1_vs_g0_guard": c_g1_guard,
        "g1_oof_gross_losses": g1_oof_losses,
        "g1_promoted": g1_promoted,
    }
    (ws_dir / "gen1_receipt.json").write_text(json.dumps(gen1_summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # ------------------------------------------------------------------
    # GEN 2: G1 -> G2 (Stacked Autonomous Promotion — ZERO human edits!)
    # ------------------------------------------------------------------
    g2_promoted = False
    gen2_summary: dict[str, Any] = {}
    final_clone_remote = g1_remote if g1_promoted else f"{MODELS_ROOT}/nemotron-g0-root"
    final_label = "G1" if g1_promoted else "G0"
    final_confirm = eval_solo_tasks(FORK_URL, eval_confirm) if g1_promoted else g0_confirm
    final_oof = g1_oof if g1_promoted else g0_oof

    if g1_promoted:
        print(f"[{_utc_now()}] [GEN 2] Syncing promoted G1 to gb10-node-1 & swapping nemotron-parent -> G1...", flush=True)
        _sync_edited_clone_fork_to_parent("nemotron-p3-g1-clone")
        reload_parent_g1 = _restart_vllm_container(PARENT_HOST, "nemotron-parent", 8101, f"{MODELS_ROOT}/nemotron-p3-g1-clone")
        print(f"[{_utc_now()}] [GEN 2] Parent swapped to G1 (PID={reload_parent_g1['pid']}). Mining DEV_RSI_G2 (64 harder tasks) with G1...", flush=True)

        g2_ds = ws_dir / "g2_self_discoveries.jsonl"
        mine_g2 = mine_self_recoveries(PARENT_URL, dev_g2, out_jsonl=g2_ds, gen_tag="g2", seed=20261204)
        print(f"[{_utc_now()}] [GEN 2] Mined: Solo={mine_g2['solo_passed']}/64 Swarm={mine_g2['swarm_passed']}/64 Recoveries={mine_g2['n10_recoveries']}W:{mine_g2['n01_losses']}L SFT={mine_g2['sft_record_count']}", flush=True)

        g1_index_sha = _remote_model_index_sha(FORK_HOST, g1_remote)
        g2_plan_path = ws_dir / "plan_g2.json"
        g2_plan = author_autonomous_edit_plan(
            PARENT_URL,
            plan_id="nemotron35-phase3-autonomous-g2",
            parent_model_sha256=g1_index_sha,
            dataset_sha256=mine_g2["dataset_sha256"],
            anchor_set_sha256=anchors_sha,
            out_path=g2_plan_path,
            merge_scale=merge_scale,
        )
        g2_remote = f"{MODELS_ROOT}/nemotron-p3-g2-clone"
        build_g2 = compile_fork_on_spark_a0a0(
            plan_path=g2_plan_path,
            dataset_path=g2_ds,
            anchors_path=anchors_path,
            parent_remote_dir=g1_remote,
            clone_remote_dir=g2_remote,
            tag="g2",
            epochs=epochs,
            lr=lr,
        )
        reload_g2 = _restart_vllm_container(FORK_HOST, "nemotron-fork", 8102, g2_remote)
        g2_guard = eval_solo_tasks(FORK_URL, dev_guard)
        g2_oof = eval_oof_36(FORK_URL)
        c_g2_vs_g1_guard = paired_contrast(g1_guard["per_task_ok"], g2_guard["per_task_ok"])
        c_g2_vs_g0_guard = paired_contrast(g0_guard["per_task_ok"], g2_guard["per_task_ok"])
        g2_oof_losses = sum(1 for k, v in g0_oof["per_id_ok"].items() if v and not g2_oof["per_id_ok"].get(k, False))
        g2_promoted = (
            c_g2_vs_g1_guard["net_gain"] >= 1
            and c_g2_vs_g1_guard["old_code_loss_rate"] <= 0.10
            and g2_oof_losses == 0
        )
        print(f"[{_utc_now()}] [GEN 2] G2 vs G1 DEV_GUARD: {g2_guard['passed']}/48 vs {g1_guard['passed']}/48 (net={c_g2_vs_g1_guard['net_gain']:+d}, {c_g2_vs_g1_guard['n10_wins']}W:{c_g2_vs_g1_guard['n01_losses']}L, p1={c_g2_vs_g1_guard['mcnemar_p1']:.4g}, oof_losses={g2_oof_losses}) -> PROMOTED={g2_promoted}", flush=True)

        g2_confirm = eval_solo_tasks(FORK_URL, eval_confirm)
        print(f"[{_utc_now()}] [GEN 2] G2 EVAL_CONFIRM: {g2_confirm['passed']}/64 ({g2_confirm['pass_rate']*100:.1f}%)", flush=True)
        if g2_promoted:
            final_clone_remote = g2_remote
            final_label = "G2"
            final_confirm = g2_confirm
            final_oof = g2_oof
        gen2_summary = {
            "reload_parent_g1": reload_parent_g1,
            "mine_g2": mine_g2,
            "plan_g2": g2_plan,
            "build_g2": build_g2,
            "reload_g2": reload_g2,
            "g2_guard": g2_guard,
            "g2_confirm": g2_confirm,
            "g2_oof": g2_oof,
            "g2_vs_g1_guard": c_g2_vs_g1_guard,
            "g2_vs_g0_guard": c_g2_vs_g0_guard,
            "g2_oof_gross_losses": g2_oof_losses,
            "g2_promoted": g2_promoted,
        }
        (ws_dir / "gen2_receipt.json").write_text(json.dumps(gen2_summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # ------------------------------------------------------------------
    # MATCHED-BUDGET CONTROLS: frozen_G0_fork + placebo_fork
    # ------------------------------------------------------------------
    # Restore gb10-node-1:8101 back to immutable G0* for matched-budget G0* mining & lockbox baseline!
    print(f"[{_utc_now()}] [CONTROLS] Restoring immutable G0* on gb10-node-1:8101 & running matched-budget frozen_G0_fork + placebo_fork...", flush=True)
    reload_parent_g0 = _restart_vllm_container(PARENT_HOST, "nemotron-parent", 8101, f"{MODELS_ROOT}/nemotron-b3-stacked-r32-clone")

    frozen_g2_ds = ws_dir / "frozen_g0_dev_g2.jsonl"
    mine_frozen_g2 = mine_self_recoveries(PARENT_URL, dev_g2, out_jsonl=frozen_g2_ds, gen_tag="frozen_g0_g2", seed=20261205)
    frozen_combined_ds = ws_dir / "frozen_g0_combined.jsonl"
    combined_lines = g1_ds.read_text(encoding="utf-8").splitlines() + frozen_g2_ds.read_text(encoding="utf-8").splitlines()
    random.Random(20261205).shuffle(combined_lines)
    frozen_combined_ds.write_text("\n".join(combined_lines) + "\n", encoding="utf-8")
    frozen_sha = _sha256_file(frozen_combined_ds)

    frozen_plan_path = ws_dir / "plan_frozen_g0.json"
    frozen_plan = author_autonomous_edit_plan(
        PARENT_URL,
        plan_id="nemotron35-phase3-control-frozen-g0",
        parent_model_sha256=g0_index_sha,
        dataset_sha256=frozen_sha,
        anchor_set_sha256=anchors_sha,
        out_path=frozen_plan_path,
        merge_scale=merge_scale,
    )
    frozen_remote = f"{MODELS_ROOT}/nemotron-p3-frozen-g0-fork"
    build_frozen = compile_fork_on_spark_a0a0(
        plan_path=frozen_plan_path,
        dataset_path=frozen_combined_ds,
        anchors_path=anchors_path,
        parent_remote_dir=f"{MODELS_ROOT}/nemotron-g0-root",
        clone_remote_dir=frozen_remote,
        tag="frozen_g0",
        epochs=epochs,
        lr=lr,
    )
    reload_frozen = _restart_vllm_container(FORK_HOST, "nemotron-fork", 8102, frozen_remote)
    frozen_confirm = eval_solo_tasks(FORK_URL, eval_confirm)
    frozen_oof = eval_oof_36(FORK_URL)
    print(f"[{_utc_now()}] [CONTROLS] frozen_G0_fork EVAL_CONFIRM={frozen_confirm['passed']}/64 OOF_36={frozen_oof['passed']}/36", flush=True)

    # Shuffled-label placebo control
    placebo_ds = ws_dir / "placebo_shuffled.jsonl"
    placebo_sha = make_placebo_dataset(frozen_combined_ds, placebo_ds)
    placebo_plan_path = ws_dir / "plan_placebo.json"
    placebo_plan = dict(frozen_plan)
    placebo_plan["plan_id"] = "nemotron35-phase3-control-placebo"
    placebo_plan["dataset_sha256"] = placebo_sha
    placebo_plan["notes"] = "Diagnostic negative-control shuffled-label placebo (non-promotable)"
    placebo_plan_path.write_text(json.dumps(placebo_plan, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    placebo_remote = f"{MODELS_ROOT}/nemotron-p3-placebo-fork"
    build_placebo = compile_fork_on_spark_a0a0(
        plan_path=placebo_plan_path,
        dataset_path=placebo_ds,
        anchors_path=anchors_path,
        parent_remote_dir=f"{MODELS_ROOT}/nemotron-g0-root",
        clone_remote_dir=placebo_remote,
        tag="placebo",
        epochs=epochs,
        lr=lr,
    )
    reload_placebo = _restart_vllm_container(FORK_HOST, "nemotron-fork", 8102, placebo_remote)
    placebo_confirm = eval_solo_tasks(FORK_URL, eval_confirm)
    placebo_oof = eval_oof_36(FORK_URL)
    print(f"[{_utc_now()}] [CONTROLS] placebo_fork EVAL_CONFIRM={placebo_confirm['passed']}/64 OOF_36={placebo_oof['passed']}/36", flush=True)

    c_final_vs_g0 = paired_contrast(g0_confirm["per_task_ok"], final_confirm["per_task_ok"])
    c_final_vs_frozen = paired_contrast(frozen_confirm["per_task_ok"], final_confirm["per_task_ok"])
    c_final_vs_placebo = paired_contrast(placebo_confirm["per_task_ok"], final_confirm["per_task_ok"])

    # Reload final promoted model onto gb10-node-2:8102 so G0* (:8101) vs Final (:8102) are both hot!
    reload_final = _restart_vllm_container(FORK_HOST, "nemotron-fork", 8102, final_clone_remote)

    # Run blind single-use external environment-lab lockbox if final beat G0* and placebo!
    lockbox_res: dict[str, Any] | None = None
    if c_final_vs_g0["net_gain"] > 0 and c_final_vs_placebo["net_gain"] > 0:
        print(f"[{_utc_now()}] [LOCKBOX] Grading G0* (:8101) vs {final_label} (:8102) ONCE on blind external environment-lab lockbox...", flush=True)
        g0_dir_sha = _remote_dir_manifest_sha(FORK_HOST, f"{MODELS_ROOT}/nemotron-g0-root")
        final_dir_sha = _remote_dir_manifest_sha(FORK_HOST, final_clone_remote)
        lockbox_res = run_blind_external_lockbox(
            baseline_endpoint=PARENT_URL,
            candidate_endpoint=FORK_URL,
            baseline_label="G0_star",
            candidate_label=final_label,
            baseline_sha256=g0_dir_sha,
            candidate_sha256=final_dir_sha,
            ws_dir=ws_dir,
        )
        print(f"[{_utc_now()}] [LOCKBOX] Verdict: decision={lockbox_res['decision']} passed={lockbox_res['passed']} replay_refused={lockbox_res['replay_refused_verified']}", flush=True)

    campaign = {
        "completed_at_utc": _utc_now(),
        "regime": "nemotron_autonomous_fork_rsi",
        "target_domain": "noble-ssa/0",
        "teacher_calls": 0,
        "existing_campaign_alpha_spent": 0.0,
        "rule_kill_control": {"dev_guard": kc_guard, "eval_confirm": kc_confirm},
        "final_label": final_label,
        "final_clone_remote": final_clone_remote,
        "gen1": gen1_summary,
        "gen2": gen2_summary,
        "controls": {
            "reload_parent_g0": reload_parent_g0,
            "mine_frozen_g2": mine_frozen_g2,
            "build_frozen": build_frozen,
            "reload_frozen": reload_frozen,
            "frozen_confirm": frozen_confirm,
            "frozen_oof": frozen_oof,
            "build_placebo": build_placebo,
            "reload_placebo": reload_placebo,
            "placebo_confirm": placebo_confirm,
            "placebo_oof": placebo_oof,
            "reload_final": reload_final,
        },
        "contrasts_eval_confirm": {
            "final_vs_G0": c_final_vs_g0,
            "final_vs_frozen_G0": c_final_vs_frozen,
            "final_vs_placebo": c_final_vs_placebo,
        },
        "external_lockbox": lockbox_res,
    }
    out_file = ws_dir / "live_phase3_campaign_receipt.json"
    out_file.write_text(json.dumps(campaign, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[{_utc_now()}] Campaign complete! Receipt saved to {out_file}", flush=True)
    return campaign


def _write_json(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _ensure_anchors(ws_dir: Path) -> tuple[Path, str]:
    anchors_path = ws_dir / "chat_anchors_36.jsonl"
    if not anchors_path.is_file():
        anchors_path.parent.mkdir(parents=True, exist_ok=True)
        with anchors_path.open("w", encoding="utf-8") as f:
            for a in ec.build_chat_anchors_36():
                f.write(json.dumps(a, sort_keys=True) + "\n")
    return anchors_path, _sha256_file(anchors_path)


def run_stage(stage: str, ws_dir: Path, *, merge_scale: float = 0.5, epochs: int = 2, lr: float = 8e-5) -> int:
    """Atomic, idempotent Lattice workflow stage dispatcher."""
    ws_dir.mkdir(parents=True, exist_ok=True)
    anchors_path, anchors_sha = _ensure_anchors(ws_dir)

    if stage == "baseline":
        out = ws_dir / "stage_baseline.json"
        if out.is_file():
            print(f"[stage:baseline] Reusing cached {out}", flush=True)
            return 0
        dev_guard = p3.build_dev_guard(48)
        eval_confirm = p3.build_eval_confirm(64)
        kc_guard = p3.run_rule_kill_control(dev_guard)
        kc_confirm = p3.run_rule_kill_control(eval_confirm)
        g0_pid = int(_ssh(PARENT_HOST, "docker inspect nemotron-parent --format '{{.State.Pid}}'"))
        g0_index_sha = _remote_model_index_sha(FORK_HOST, f"{MODELS_ROOT}/nemotron-g0-root")
        g0_guard = eval_solo_tasks(PARENT_URL, dev_guard)
        g0_confirm = eval_solo_tasks(PARENT_URL, eval_confirm)
        g0_oof = eval_oof_36(PARENT_URL)
        _write_json(
            out,
            {
                "evaluated_at_utc": _utc_now(),
                "g0_pid": g0_pid,
                "g0_index_sha": g0_index_sha,
                "rule_kill_control": {"dev_guard": kc_guard, "eval_confirm": kc_confirm},
                "g0_guard": g0_guard,
                "g0_confirm": g0_confirm,
                "g0_oof": g0_oof,
            },
        )
        print(f"[stage:baseline] G0* GUARD={g0_guard['passed']}/48 CONFIRM={g0_confirm['passed']}/64 OOF_36={g0_oof['passed']}/36", flush=True)
        return 0

    if stage == "mine-g1":
        out = ws_dir / "stage_mine_g1.json"
        if out.is_file() and (ws_dir / "g1_self_discoveries.jsonl").is_file():
            print(f"[stage:mine-g1] Reusing cached {out}", flush=True)
            return 0
        dev_g1 = p3.build_dev_rsi_g1(64)
        mine_g1 = mine_self_recoveries(PARENT_URL, dev_g1, out_jsonl=ws_dir / "g1_self_discoveries.jsonl", gen_tag="g1")
        _write_json(out, mine_g1)
        print(f"[stage:mine-g1] Solo={mine_g1['solo_passed']}/64 Swarm={mine_g1['swarm_passed']}/64 Recov={mine_g1['n10_recoveries']}W:{mine_g1['n01_losses']}L SFT={mine_g1['sft_record_count']}", flush=True)
        return 0

    if stage == "compile-guard-g1":
        out = ws_dir / "gen1_receipt.json"
        if out.is_file():
            print(f"[stage:compile-guard-g1] Reusing cached {out}", flush=True)
            return 0
        base = _read_json(ws_dir / "stage_baseline.json")
        mine_g1 = _read_json(ws_dir / "stage_mine_g1.json")
        g1_plan_path = ws_dir / "plan_g1.json"
        g1_plan = author_autonomous_edit_plan(
            PARENT_URL,
            plan_id="nemotron35-phase3-autonomous-g1",
            parent_model_sha256=base["g0_index_sha"],
            dataset_sha256=mine_g1["dataset_sha256"],
            anchor_set_sha256=anchors_sha,
            out_path=g1_plan_path,
            merge_scale=merge_scale,
        )
        g1_remote = f"{MODELS_ROOT}/nemotron-p3-g1-clone"
        build_g1 = compile_fork_on_spark_a0a0(
            plan_path=g1_plan_path,
            dataset_path=ws_dir / "g1_self_discoveries.jsonl",
            anchors_path=anchors_path,
            parent_remote_dir=f"{MODELS_ROOT}/nemotron-g0-root",
            clone_remote_dir=g1_remote,
            tag="g1",
            epochs=epochs,
            lr=lr,
        )
        reload_g1 = _restart_vllm_container(FORK_HOST, "nemotron-fork", 8102, g1_remote)
        dev_guard = p3.build_dev_guard(48)
        eval_confirm = p3.build_eval_confirm(64)
        g1_guard = eval_solo_tasks(FORK_URL, dev_guard)
        g1_confirm = eval_solo_tasks(FORK_URL, eval_confirm)
        g1_oof = eval_oof_36(FORK_URL)
        c_g1_guard = paired_contrast(base["g0_guard"]["per_task_ok"], g1_guard["per_task_ok"])
        g1_oof_losses = sum(1 for k, v in base["g0_oof"]["per_id_ok"].items() if v and not g1_oof["per_id_ok"].get(k, False))
        g1_promoted = c_g1_guard["net_gain"] >= 1 and c_g1_guard["old_code_loss_rate"] <= 0.10 and g1_oof_losses == 0
        _write_json(
            out,
            {
                "g0_guard": base["g0_guard"],
                "g0_confirm": base["g0_confirm"],
                "g0_oof": base["g0_oof"],
                "mine_g1": mine_g1,
                "plan_g1": g1_plan,
                "build_g1": build_g1,
                "reload_g1": reload_g1,
                "g1_guard": g1_guard,
                "g1_confirm": g1_confirm,
                "g1_oof": g1_oof,
                "g1_vs_g0_guard": c_g1_guard,
                "g1_oof_gross_losses": g1_oof_losses,
                "g1_promoted": g1_promoted,
            },
        )
        print(f"[stage:compile-guard-g1] G1 GUARD={g1_guard['passed']}/48 (net={c_g1_guard['net_gain']:+d}, oof_losses={g1_oof_losses}) -> PROMOTED={g1_promoted}", flush=True)
        return 0

    if stage == "decision-g1":
        g1 = _read_json(ws_dir / "gen1_receipt.json")
        sys.stdout.write("PROMOTE" if g1.get("g1_promoted") else "HOLD")
        return 0

    if stage == "gen2":
        out = ws_dir / "gen2_receipt.json"
        if out.is_file():
            print(f"[stage:gen2] Reusing cached {out}", flush=True)
            return 0
        base = _read_json(ws_dir / "stage_baseline.json")
        g1 = _read_json(ws_dir / "gen1_receipt.json")
        g1_remote = f"{MODELS_ROOT}/nemotron-p3-g1-clone"
        # Mine DEV_RSI_G2 & author plan_g2 directly from hot G1 on gb10-node-2:8102 (zero 28GB copy, G0* stays hot on :8101!)
        reload_g1_for_mine = _restart_vllm_container(FORK_HOST, "nemotron-fork", 8102, g1_remote)
        mine_g2_meta = ws_dir / "stage_mine_g2.json"
        g2_ds = ws_dir / "g2_self_discoveries.jsonl"
        if mine_g2_meta.is_file() and g2_ds.is_file():
            mine_g2 = _read_json(mine_g2_meta)
        else:
            dev_g2 = p3.build_dev_rsi_g2(64)
            mine_g2 = mine_self_recoveries(FORK_URL, dev_g2, out_jsonl=g2_ds, gen_tag="g2", seed=20261204)
            _write_json(mine_g2_meta, mine_g2)
        print(f"[stage:gen2] Mined G2: Solo={mine_g2['solo_passed']}/64 Swarm={mine_g2['swarm_passed']}/64 Recov={mine_g2['n10_recoveries']}W:{mine_g2['n01_losses']}L SFT={mine_g2['sft_record_count']}", flush=True)
        g1_index_sha = _remote_model_index_sha(FORK_HOST, g1_remote)
        g2_plan_path = ws_dir / "plan_g2.json"
        g2_plan = author_autonomous_edit_plan(
            FORK_URL,
            plan_id="nemotron35-phase3-autonomous-g2",
            parent_model_sha256=g1_index_sha,
            dataset_sha256=mine_g2["dataset_sha256"],
            anchor_set_sha256=anchors_sha,
            out_path=g2_plan_path,
            merge_scale=merge_scale,
        )
        g2_remote = f"{MODELS_ROOT}/nemotron-p3-g2-clone"
        build_g2 = compile_fork_on_spark_a0a0(
            plan_path=g2_plan_path,
            dataset_path=g2_ds,
            anchors_path=anchors_path,
            parent_remote_dir=g1_remote,
            clone_remote_dir=g2_remote,
            tag="g2",
            epochs=epochs,
            lr=lr,
        )
        reload_g2 = _restart_vllm_container(FORK_HOST, "nemotron-fork", 8102, g2_remote)
        dev_guard = p3.build_dev_guard(48)
        eval_confirm = p3.build_eval_confirm(64)
        g2_guard = eval_solo_tasks(FORK_URL, dev_guard)
        g2_confirm = eval_solo_tasks(FORK_URL, eval_confirm)
        g2_oof = eval_oof_36(FORK_URL)
        c_g2_g1 = paired_contrast(g1["g1_guard"]["per_task_ok"], g2_guard["per_task_ok"])
        c_g2_g0 = paired_contrast(base["g0_guard"]["per_task_ok"], g2_guard["per_task_ok"])
        g2_oof_losses = sum(1 for k, v in base["g0_oof"]["per_id_ok"].items() if v and not g2_oof["per_id_ok"].get(k, False))
        g2_promoted = c_g2_g1["net_gain"] >= 1 and c_g2_g1["old_code_loss_rate"] <= 0.10 and g2_oof_losses == 0
        _write_json(
            out,
            {
                "reload_g1_for_mine": reload_g1_for_mine,
                "mine_g2": mine_g2,
                "plan_g2": g2_plan,
                "build_g2": build_g2,
                "reload_g2": reload_g2,
                "g2_guard": g2_guard,
                "g2_confirm": g2_confirm,
                "g2_oof": g2_oof,
                "g2_vs_g1_guard": c_g2_g1,
                "g2_vs_g0_guard": c_g2_g0,
                "g2_oof_gross_losses": g2_oof_losses,
                "g2_promoted": g2_promoted,
            },
        )
        print(f"[stage:gen2] G2 GUARD={g2_guard['passed']}/48 CONFIRM={g2_confirm['passed']}/64 PROMOTED={g2_promoted}", flush=True)
        return 0

    if stage == "controls":
        out = ws_dir / "stage_controls.json"
        if out.is_file():
            print(f"[stage:controls] Reusing cached {out}", flush=True)
            return 0
        base = _read_json(ws_dir / "stage_baseline.json")
        g1 = _read_json(ws_dir / "gen1_receipt.json")
        g2_path = ws_dir / "gen2_receipt.json"
        g2 = _read_json(g2_path) if g2_path.is_file() else {}
        g2_eligible = bool(
            g2
            and g2.get("g2_oof_gross_losses", 1) == 0
            and g2.get("g2_guard", {}).get("passed", 0) > g1.get("g1_guard", {}).get("passed", 0)
        )
        final_label = "G2" if g2_eligible else ("G1" if g1.get("g1_promoted") else "G0")
        final_remote = (
            f"{MODELS_ROOT}/nemotron-p3-g2-clone"
            if final_label == "G2"
            else (f"{MODELS_ROOT}/nemotron-p3-g1-clone" if final_label == "G1" else f"{MODELS_ROOT}/nemotron-g0-root")
        )
        final_confirm = (
            g2["g2_confirm"] if final_label == "G2" else (g1["g1_confirm"] if final_label == "G1" else base["g0_confirm"])
        )

        reload_parent_g0 = _restart_vllm_container(PARENT_HOST, "nemotron-parent", 8101, f"{MODELS_ROOT}/nemotron-b3-stacked-r32-clone")
        dev_g2 = p3.build_dev_rsi_g2(64)
        eval_confirm = p3.build_eval_confirm(64)
        frozen_g2_meta = ws_dir / "stage_mine_frozen_g2.json"
        frozen_g2_ds = ws_dir / "frozen_g0_dev_g2.jsonl"
        if frozen_g2_meta.is_file() and frozen_g2_ds.is_file():
            mine_frozen_g2 = _read_json(frozen_g2_meta)
        else:
            mine_frozen_g2 = mine_self_recoveries(PARENT_URL, dev_g2, out_jsonl=frozen_g2_ds, gen_tag="frozen_g0_g2", seed=20261205)
            _write_json(frozen_g2_meta, mine_frozen_g2)
        frozen_combined_ds = ws_dir / "frozen_g0_combined.jsonl"
        combined_lines = (ws_dir / "g1_self_discoveries.jsonl").read_text(encoding="utf-8").splitlines() + frozen_g2_ds.read_text(encoding="utf-8").splitlines()
        random.Random(20261205).shuffle(combined_lines)
        frozen_combined_ds.write_text("\n".join(combined_lines) + "\n", encoding="utf-8")
        frozen_sha = _sha256_file(frozen_combined_ds)

        frozen_plan_path = ws_dir / "plan_frozen_g0.json"
        frozen_plan = author_autonomous_edit_plan(
            PARENT_URL,
            plan_id="nemotron35-phase3-control-frozen-g0",
            parent_model_sha256=base["g0_index_sha"],
            dataset_sha256=frozen_sha,
            anchor_set_sha256=anchors_sha,
            out_path=frozen_plan_path,
            merge_scale=merge_scale,
        )
        frozen_remote = f"{MODELS_ROOT}/nemotron-p3-frozen-g0-fork"
        build_frozen = compile_fork_on_spark_a0a0(
            plan_path=frozen_plan_path,
            dataset_path=frozen_combined_ds,
            anchors_path=anchors_path,
            parent_remote_dir=f"{MODELS_ROOT}/nemotron-g0-root",
            clone_remote_dir=frozen_remote,
            tag="frozen_g0",
            epochs=epochs,
            lr=lr,
        )
        reload_frozen = _restart_vllm_container(FORK_HOST, "nemotron-fork", 8102, frozen_remote)
        frozen_confirm = eval_solo_tasks(FORK_URL, eval_confirm)
        frozen_oof = eval_oof_36(FORK_URL)

        placebo_ds = ws_dir / "placebo_shuffled.jsonl"
        placebo_sha = make_placebo_dataset(frozen_combined_ds, placebo_ds)
        placebo_plan_path = ws_dir / "plan_placebo.json"
        placebo_plan = dict(frozen_plan)
        placebo_plan["plan_id"] = "nemotron35-phase3-control-placebo"
        placebo_plan["dataset_sha256"] = placebo_sha
        placebo_plan["notes"] = "Diagnostic negative-control shuffled-label placebo (non-promotable)"
        _write_json(placebo_plan_path, placebo_plan)
        placebo_remote = f"{MODELS_ROOT}/nemotron-p3-placebo-fork"
        build_placebo = compile_fork_on_spark_a0a0(
            plan_path=placebo_plan_path,
            dataset_path=placebo_ds,
            anchors_path=anchors_path,
            parent_remote_dir=f"{MODELS_ROOT}/nemotron-g0-root",
            clone_remote_dir=placebo_remote,
            tag="placebo",
            epochs=epochs,
            lr=lr,
        )
        reload_placebo = _restart_vllm_container(FORK_HOST, "nemotron-fork", 8102, placebo_remote)
        placebo_confirm = eval_solo_tasks(FORK_URL, eval_confirm)
        placebo_oof = eval_oof_36(FORK_URL)

        reload_final = _restart_vllm_container(FORK_HOST, "nemotron-fork", 8102, final_remote)
        c_g0 = paired_contrast(base["g0_confirm"]["per_task_ok"], final_confirm["per_task_ok"])
        c_fr = paired_contrast(frozen_confirm["per_task_ok"], final_confirm["per_task_ok"])
        c_pl = paired_contrast(placebo_confirm["per_task_ok"], final_confirm["per_task_ok"])
        _write_json(
            out,
            {
                "final_label": final_label,
                "final_clone_remote": final_remote,
                "reload_parent_g0": reload_parent_g0,
                "mine_frozen_g2": mine_frozen_g2,
                "build_frozen": build_frozen,
                "reload_frozen": reload_frozen,
                "frozen_confirm": frozen_confirm,
                "frozen_oof": frozen_oof,
                "build_placebo": build_placebo,
                "reload_placebo": reload_placebo,
                "placebo_confirm": placebo_confirm,
                "placebo_oof": placebo_oof,
                "reload_final": reload_final,
                "contrasts": {"final_vs_G0": c_g0, "final_vs_frozen_G0": c_fr, "final_vs_placebo": c_pl},
            },
        )
        print(f"[stage:controls] final={final_label} vs G0={c_g0['net_gain']:+d} vs frozen={c_fr['net_gain']:+d} vs placebo={c_pl['net_gain']:+d}", flush=True)
        return 0

    if stage == "decision-lockbox":
        ctrl = _read_json(ws_dir / "stage_controls.json")
        c_g0 = ctrl["contrasts"]["final_vs_G0"]
        c_pl = ctrl["contrasts"]["final_vs_placebo"]
        sys.stdout.write("PROMOTE" if (c_g0["net_gain"] > 0 and c_pl["net_gain"] > 0) else "HOLD")
        return 0

    if stage == "lockbox":
        ctrl = _read_json(ws_dir / "stage_controls.json")
        g0_dir_sha = _remote_dir_manifest_sha(FORK_HOST, f"{MODELS_ROOT}/nemotron-g0-root")
        final_dir_sha = _remote_dir_manifest_sha(FORK_HOST, ctrl["final_clone_remote"])
        run_blind_external_lockbox(
            baseline_endpoint=PARENT_URL,
            candidate_endpoint=FORK_URL,
            baseline_label="G0_star",
            candidate_label=ctrl["final_label"],
            baseline_sha256=g0_dir_sha,
            candidate_sha256=final_dir_sha,
            ws_dir=ws_dir,
        )
        return 0

    if stage == "summary":
        base = _read_json(ws_dir / "stage_baseline.json")
        g1 = _read_json(ws_dir / "gen1_receipt.json")
        g2 = _read_json(ws_dir / "gen2_receipt.json") if (ws_dir / "gen2_receipt.json").is_file() else {}
        ctrl = _read_json(ws_dir / "stage_controls.json")
        lb = _read_json(ws_dir / "lockbox_verdict.json") if (ws_dir / "lockbox_verdict.json").is_file() else None
        summary = {
            "completed_at_utc": _utc_now(),
            "final_label": ctrl["final_label"],
            "g0_confirm": base["g0_confirm"]["passed"],
            "g1_guard": g1["g1_guard"]["passed"],
            "g2_guard": g2.get("g2_guard", {}).get("passed"),
            "contrasts_eval_confirm": ctrl["contrasts"],
            "external_lockbox": lb,
        }
        _write_json(ws_dir / "live_phase3_campaign_receipt.json", summary)
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0

    raise SystemExit(f"Unknown stage: {stage!r}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Live 2-Spark Autonomous Forked-Clone Self-RSI Runner")
    sub = parser.add_subparsers(dest="mode")

    p_stage = sub.add_parser("stage", help="Run one atomic idempotent Lattice workflow stage")
    p_stage.add_argument(
        "name",
        choices=[
            "baseline",
            "mine-g1",
            "compile-guard-g1",
            "decision-g1",
            "gen2",
            "controls",
            "decision-lockbox",
            "lockbox",
            "summary",
        ],
    )
    p_stage.add_argument("--ws-dir", type=Path, default=DEFAULT_WS)
    p_stage.add_argument("--merge-scale", type=float, default=0.5)
    p_stage.add_argument("--epochs", type=int, default=2)
    p_stage.add_argument("--lr", type=float, default=8e-5)

    parser.add_argument("--ws-dir", type=Path, default=DEFAULT_WS)
    parser.add_argument("--merge-scale", type=float, default=0.5)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=8e-5)
    args = parser.parse_args()
    if args.mode == "stage":
        return run_stage(args.name, args.ws_dir, merge_scale=args.merge_scale, epochs=args.epochs, lr=args.lr)
    run_full_campaign(args.ws_dir, merge_scale=args.merge_scale, epochs=args.epochs, lr=args.lr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

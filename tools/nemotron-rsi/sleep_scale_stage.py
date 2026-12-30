"""Sleep-Scale-v1 Lattice Stage Runner & System-2 Inner Search Engine.

Orchestrates the full `Sleep-Scale-v1` overnight consolidation wave across the
3-Spark DGX GB10 cluster (`gb10-node-2`, `gb10-node-1`, `gb10-node-3`):
  - Pure-Python System-2 Inner Search (`3`-turn verifier-feedback repair +
    verified helper-subroutine reuse, `teacher_calls = 0`)
  - Exact one-sided McNemar paired statistics & binding `g1-dev-gate`
    (`>= +6.0 pp` on `DEV_GUARD_64`, `0` retention loss, zero `EVAL_CONFIRM` peek)
  - Confirmatory 5-arm promotion gate (`G0_raw`, `G1`, `G2`, `frozen_G0`, `placebo`)
  - Fail-closed blind single-use external `environment-lab` lockbox hook
    (`expected == {}` on public tasks, aggregate-only verdict, 2nd replay
    refused with `E_LOCKBOX_REPLAY_REFUSED`).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import urllib.request
from typing import Any, Callable, Mapping, Sequence

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import live_fork_rsi_runner as lfr  # noqa: E402
import sleep_scale_tasks as sst  # noqa: E402
import sleep_scale_trainer as sstr  # noqa: E402


class SleepScaleStageError(RuntimeError):
    """Fail-closed stage error carrying an exact machine-checkable error code."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(f"[{code}] {message}")


# Default on-disk Nemotron-3.5 MoE surgical consolidation & cluster budget caps
DEFAULT_BASE_MODEL_DIR = "/workspace/models/nemotron-3.5-lightning-30b-a3b-bf16"
DEFAULT_MODEL_ID = "nemotron-3.5-lightning-30b-a3b-bf16"
DEFAULT_MODEL_ARCH = "nemotron_moe_surgical"
REMOTE_WORK_SS = "/workspace/nemotron-rsi-work/sleep_scale"
DEV_BUDGET_CAP_SECS = 28800.0
VAL_BUDGET_CAP_SECS = 14400.0
MIN_G1_GUARD_GAIN_PP = 6.0  # >= +4/64 (+6.25 pp)
MAX_G1_GUARD_P1 = 0.15
MAX_CONFIRM_P1 = 0.05
MAX_TRUNC_RATE = 0.05
MIN_DISTINCT_RATIO = 0.90
MAX_PLACEBO_ADV_CORR = 0.15
MIN_FROZEN_IS_ESS = 0.25


# ---------------------------------------------------------------------------
# Pure-Python Statistics & Binding Gates (100% CPU unit-testable)
# ---------------------------------------------------------------------------

def exact_mcnemar_p1(n10: int, n01: int) -> float:
    """Exact one-sided McNemar binomial p-value: P(Bin(n10 + n01, 0.5) >= n10)."""
    n = int(n10) + int(n01)
    if n <= 0:
        return 1.0
    if n10 <= 0:
        return 1.0
    total = 0.0
    denom = float(2**n)
    for k in range(int(n10), n + 1):
        total += math.comb(n, k) / denom
    return min(1.0, total)


def paired_discordant_counts(base_ok: Sequence[bool], cand_ok: Sequence[bool]) -> tuple[int, int, int]:
    """Return `(n10_wins, n01_losses, net)` where win = cand True & base False."""
    if len(base_ok) != len(cand_ok):
        raise SleepScaleStageError("E_PAIRED_LEN_MISMATCH", f"{len(base_ok)} != {len(cand_ok)}")
    n10 = sum(1 for b, c in zip(base_ok, cand_ok) if (not b) and c)
    n01 = sum(1 for b, c in zip(base_ok, cand_ok) if b and (not c))
    return n10, n01, n10 - n01


SUPPORTED_MODEL_ARCHS: frozenset[str] = frozenset({"nemotron_moe_surgical", "qwen3_8b", "qwen4_moe_fp8"})


def think_token_ids_for_arch(model_arch: str) -> frozenset[int]:
    """Return exact forbidden raw `<think>`/`</think>` token IDs for a supported model architecture."""
    if model_arch == "nemotron_moe_surgical":
        return frozenset({sst.NEMOTRON_THINK_OPEN_ID, sst.NEMOTRON_THINK_CLOSE_ID})
    if model_arch == "qwen3_8b":
        return frozenset({sst.QWEN3_THINK_OPEN_ID, sst.QWEN3_THINK_CLOSE_ID})
    if model_arch == "qwen4_moe_fp8":
        return frozenset({sst.QWEN4_THINK_OPEN_ID, sst.QWEN4_THINK_CLOSE_ID})
    raise SleepScaleStageError("E_UNSUPPORTED_MODEL_ARCH", f"Unsupported model_arch={model_arch!r}")


def check_raw_think_token_ids(token_ids: Sequence[int], *, model_arch: str = DEFAULT_MODEL_ARCH) -> int:
    """Count forbidden raw think token IDs (`151667`/`151668` Qwen3, `248068`/`248069` Qwen4, `12`/`13` Nemotron)."""
    forbidden = think_token_ids_for_arch(model_arch)
    return sum(1 for tid in token_ids if int(tid) in forbidden)


def evaluate_g1_dev_gate(
    *,
    g0_guard_ok: Sequence[bool],
    g1_guard_ok: Sequence[bool],
    g0_chat_ok: Sequence[bool],
    g1_chat_ok: Sequence[bool],
    g0_ret_ok: Sequence[bool],
    g1_ret_ok: Sequence[bool],
    g1_trunc_rate: float,
    g1_raw_think_hits: int,
    g1_distinct_ratio: float = 1.0,
    g1_reload_max_diff: float = 0.0,
) -> tuple[str, dict[str, Any]]:
    """Binding fail-fast `g1-dev-gate` (`DEV_GUARD_64` + retention + distinctness, ZERO `EVAL_CONFIRM` peek)."""
    n_guard = len(g0_guard_ok)
    g_w, g_l, g_net = paired_discordant_counts(g0_guard_ok, g1_guard_ok)
    g_p1 = exact_mcnemar_p1(g_w, g_l)
    gain_pp = (100.0 * g_net / n_guard) if n_guard > 0 else 0.0

    chat_w, chat_l, chat_net = paired_discordant_counts(g0_chat_ok, g1_chat_ok)
    ret_w, ret_l, ret_net = paired_discordant_counts(g0_ret_ok, g1_ret_ok)

    retention_ok = (chat_l == 0) and (ret_net >= 0) and (ret_l <= 1)
    instrument_ok = (
        (g1_trunc_rate <= MAX_TRUNC_RATE)
        and (g1_raw_think_hits == 0)
        and (g1_distinct_ratio >= MIN_DISTINCT_RATIO)
        and (g1_reload_max_diff == 0.0)
    )
    guard_ok = (gain_pp >= MIN_G1_GUARD_GAIN_PP) and (g_p1 < MAX_G1_GUARD_P1)
    decision = "CONTINUE" if (guard_ok and retention_ok and instrument_ok) else "STOP_DEV"
    return decision, {
        "decision": decision,
        "guard_n": n_guard,
        "guard_wins": g_w,
        "guard_losses": g_l,
        "guard_net": g_net,
        "guard_gain_pp": round(gain_pp, 3),
        "guard_mcnemar_p1": round(g_p1, 6),
        "guard_ok": guard_ok,
        "chat_gross_losses": chat_l,
        "chat_net": chat_net,
        "ret_gross_losses": ret_l,
        "ret_net": ret_net,
        "retention_ok": retention_ok,
        "trunc_rate": round(g1_trunc_rate, 6),
        "raw_think_hits": g1_raw_think_hits,
        "distinct_ratio": round(g1_distinct_ratio, 6),
        "reload_max_diff": g1_reload_max_diff,
        "instrument_ok": instrument_ok,
    }


def evaluate_confirmatory_promotion(
    *,
    arm_eval_ok: Mapping[str, Sequence[bool]],
    arm_oof_ok: Mapping[str, Sequence[bool]],
    arm_chat_ok: Mapping[str, Sequence[bool]],
    arm_ret_ok: Mapping[str, Sequence[bool]],
    arm_trunc_rates: Mapping[str, float],
    arm_think_hits: Mapping[str, int],
    placebo_adv_corr: float,
    frozen_is_ess_ratio: float,
) -> tuple[str, dict[str, Any]]:
    """Confirmatory 5-arm promotion gate before spending the single-use blind lockbox."""
    required = ("G0_raw", "G1", "G2", "frozen_G0", "placebo")
    for arm in required:
        if arm not in arm_eval_ok:
            raise SleepScaleStageError("E_MISSING_ARM", f"Missing required arm {arm!r}")

    pairwise: dict[str, dict[str, Any]] = {}
    all_contrasts_pass = True
    for ref_arm in ("G0_raw", "G1", "frozen_G0", "placebo"):
        w, l, net = paired_discordant_counts(arm_eval_ok[ref_arm], arm_eval_ok["G2"])
        p1 = exact_mcnemar_p1(w, l)
        ok = (net > 0) and (p1 < MAX_CONFIRM_P1)
        pairwise[f"G2_vs_{ref_arm}"] = {"wins": w, "losses": l, "net": net, "mcnemar_p1": round(p1, 6), "pass": ok}
        if not ok:
            all_contrasts_pass = False

    _ow, _ol, oof_net = paired_discordant_counts(arm_oof_ok["G0_raw"], arm_oof_ok["G2"])
    oof_ok = oof_net >= 0

    ret_checks: dict[str, bool] = {}
    for arm in ("G1", "G2"):
        _cw, cl, _cn = paired_discordant_counts(arm_chat_ok["G0_raw"], arm_chat_ok[arm])
        _rw, rl, rn = paired_discordant_counts(arm_ret_ok["G0_raw"], arm_ret_ok[arm])
        ret_checks[arm] = (cl == 0) and (rn >= 0) and (rl <= 1)
    retention_ok = all(ret_checks.values())

    instrument_ok = (
        all(float(arm_trunc_rates.get(a, 1.0)) <= MAX_TRUNC_RATE for a in required)
        and all(int(arm_think_hits.get(a, 1)) == 0 for a in required)
        and abs(placebo_adv_corr) <= MAX_PLACEBO_ADV_CORR
        and frozen_is_ess_ratio >= MIN_FROZEN_IS_ESS
    )

    decision = "PROMOTE" if (all_contrasts_pass and oof_ok and retention_ok and instrument_ok) else "HOLD"
    return decision, {
        "decision": decision,
        "pairwise": pairwise,
        "oof_net": oof_net,
        "oof_ok": oof_ok,
        "retention_checks": ret_checks,
        "retention_ok": retention_ok,
        "placebo_adv_corr": round(placebo_adv_corr, 6),
        "frozen_is_ess_ratio": round(frozen_is_ess_ratio, 6),
        "instrument_ok": instrument_ok,
    }


# ---------------------------------------------------------------------------
# System-2 Inner Search Engine (3-turn verifier-feedback repair + helper reuse)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GenResponse:
    text: str
    token_ids: tuple[int, ...] = ()
    finish_reason: str = "stop"
    logprobs: tuple[float, ...] = ()


def canonicalize_verified_completion(code: str) -> str:
    """Wrap the model's own verified Python solution in a clean fenced block (zero repair-prose leakage)."""
    return f"```python\n{code.strip()}\n```"


def run_inner_search_loop(
    tasks: Sequence[sst.SleepScaleTask],
    generate_fn: Callable[[str, float, int], GenResponse],
    *,
    max_repair_turns: int = 3,
    max_helpers: int = 2,
    repair_temp: float = 0.7,
    model_arch: str = DEFAULT_MODEL_ARCH,
    seed: int = 20261205,
    canonicalize_completion_code: bool = False,
) -> dict[str, Any]:
    """System-2 Inner Search (`teacher_calls = 0`): pass@1 probe + 3-turn verifier-feedback repair + helper reuse."""
    g0_solved: list[dict[str, Any]] = []
    recovered_misses: list[dict[str, Any]] = []
    helper_bank: dict[str, list[str]] = {}
    all_raw_outputs: list[str] = []
    total_calls = 0
    trunc_count = 0
    think_hits = 0

    for turn in range(0, max_repair_turns + 1):
        pass

    # Parallel turn-0 pass@1 probe across all tasks (10x faster on vLLM!)
    n_tasks = len(tasks)
    workers = 12 if n_tasks >= 16 else 1
    prompts0 = [t.format_prompt() for t in tasks]
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            resps0 = list(pool.map(lambda it: generate_fn(it[1], 0.0, seed + it[0] * 17), enumerate(prompts0)))
    else:
        resps0 = [generate_fn(p0, 0.0, seed + idx * 17) for idx, p0 in enumerate(prompts0)]
    vrs0 = sst.verify_tasks_batch_fast(
        [(r.text, t) for r, t in zip(resps0, tasks)],
        max_workers=8,
    )
    pending: list[tuple[int, sst.SleepScaleTask, str, str, sst.PythonVerifyResult, bool]] = []
    for idx, (task, prompt0, resp0, vr0) in enumerate(zip(tasks, prompts0, resps0, vrs0)):
        total_calls += 1
        all_raw_outputs.append(resp0.text)
        if resp0.finish_reason == "length":
            trunc_count += 1
        think_hits += check_raw_think_token_ids(resp0.token_ids, model_arch=model_arch)
        if vr0.ok:
            code0, canon0 = task.canonicalize_verified_output(resp0.text)
            g0_solved.append(
                {
                    "task_id": task.task_id,
                    "family": task.family,
                    "semantic_fingerprint": task.semantic_fingerprint,
                    "prompt": prompt0,
                    "completion": canon0 if canonicalize_completion_code else resp0.text,
                    "code": code0,
                    "turn": 0,
                    "teacher_calls": 0,
                }
            )
            helper_bank.setdefault(task.family, [])
            if len(helper_bank[task.family]) < 8:
                helper_bank[task.family].append(code0)
        else:
            if task.repo_spec is not None:
                prior_src = resp0.text
            elif task.noble_spec is not None:
                import noble_v3_tasks as nt  # noqa: PLC0415

                prior_src = (nt.extract_noble_rust_solution(resp0.text) or resp0.text)[:4000]
            else:
                prior_src = (sst.extract_python_solution(resp0.text) or resp0.text)[:4000]
            pending.append((idx, task, prompt0, prior_src, vr0, False))

    # Parallel turn-by-turn repair waves (1..max_repair_turns) with exact failing test feedback + verified helper reuse
    for turn in range(1, max_repair_turns + 1):
        if not pending:
            break
        jobs: list[tuple[int, sst.SleepScaleTask, str, str, int, str, float]] = []
        for idx, task, prompt0, prior_code, prior_vr, stuck in pending:
            helpers = tuple(helper_bank.get(task.family, ())[:max_helpers])
            if task.repo_spec is not None and ((task.tier == 1 and turn % 2 == 0) or stuck or turn == 3):
                # Break verbatim copy-anchoring (or alternate on Tier-1 even turns) with a fresh un-anchored re-attempt
                rprompt = prompt0
            elif task.noble_spec is not None and stuck:
                # Break verbatim copy-anchoring on Noble tasks while preserving in-family verified helper_bank patterns
                rprompt = task.format_prompt(helper_snippets=helpers)
            else:
                rprompt = task.format_repair_prompt(
                    prior_code=prior_code,
                    verify_result=prior_vr,
                    turn_idx=turn,
                    helper_snippets=helpers,
                )
            eff_temp = min(1.25, repair_temp + (0.12 if stuck else 0.0))
            jobs.append((idx, task, prompt0, rprompt, len(helpers), prior_code, eff_temp))
        if workers > 1:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                resps_t = list(pool.map(lambda j: generate_fn(j[3], j[6], seed + j[0] * 17 + turn), jobs))
        else:
            resps_t = [generate_fn(j[3], j[6], seed + j[0] * 17 + turn) for j in jobs]
        vrs_t = sst.verify_tasks_batch_fast(
            [(r.text, j[1]) for r, j in zip(resps_t, jobs)],
            max_workers=8,
        )
        next_pending: list[tuple[int, sst.SleepScaleTask, str, str, sst.PythonVerifyResult, bool]] = []
        for (idx, task, prompt0, _rp, n_helpers, prev_code, _et), resp_t, vr_t in zip(jobs, resps_t, vrs_t):
            total_calls += 1
            all_raw_outputs.append(resp_t.text)
            if resp_t.finish_reason == "length":
                trunc_count += 1
            think_hits += check_raw_think_token_ids(resp_t.token_ids, model_arch=model_arch)
            if vr_t.ok:
                code_t, canon_t = task.canonicalize_verified_output(resp_t.text)
                recovered_misses.append(
                    {
                        "task_id": task.task_id,
                        "family": task.family,
                        "semantic_fingerprint": task.semantic_fingerprint,
                        "prompt": prompt0,
                        "completion": canon_t if canonicalize_completion_code else resp_t.text,
                        "code": code_t,
                        "turn0_rejected": prev_code,
                        "turn": turn,
                        "used_helpers": n_helpers,
                        "teacher_calls": 0,
                    }
                )
                helper_bank.setdefault(task.family, [])
                if len(helper_bank[task.family]) < 8:
                    helper_bank[task.family].append(code_t)
            else:
                if task.repo_spec is not None:
                    next_src = resp_t.text
                elif task.noble_spec is not None:
                    import noble_v3_tasks as nt  # noqa: PLC0415

                    next_src = nt.extract_noble_rust_solution(resp_t.text) or resp_t.text
                else:
                    next_src = sst.extract_python_solution(resp_t.text) or resp_t.text
                next_stuck = next_src.strip() == prev_code.strip()
                next_pending.append((idx, task, prompt0, next_src, vr_t, next_stuck))
        pending = next_pending

    distinct_ratio = (len(set(all_raw_outputs)) / len(all_raw_outputs)) if all_raw_outputs else 1.0
    trunc_rate = (trunc_count / total_calls) if total_calls > 0 else 0.0
    return {
        "total_tasks": len(tasks),
        "g0_solved_count": len(g0_solved),
        "recovered_misses_count": len(recovered_misses),
        "total_calls": total_calls,
        "trunc_rate": round(trunc_rate, 6),
        "raw_think_hits": think_hits,
        "distinct_ratio": round(distinct_ratio, 6),
        "teacher_calls": 0,
        "g0_solved": g0_solved,
        "recovered_misses": recovered_misses,
    }


# ---------------------------------------------------------------------------
# Fail-Closed External `environment-lab` Blind Lockbox Hook
# ---------------------------------------------------------------------------

def audit_public_lockbox_zero_leak(public_tasks: Sequence[Mapping[str, Any]]) -> None:
    """Verify every exported blind lockbox task has `expected == {}` and zero leaked reference/family keys."""
    forbidden = {"reference_code", "reference_source", "solution", "hidden_outputs", "sealed_answers", "family"}
    for idx, task in enumerate(public_tasks):
        if task.get("expected", {}) != {}:
            raise SleepScaleStageError("E_LOCKBOX_LEAK", f"Public lockbox task[{idx}] has non-empty expected")
        bad = forbidden.intersection(task.keys())
        if bad:
            raise SleepScaleStageError("E_LOCKBOX_LEAK", f"Public lockbox task[{idx}] leaked keys: {sorted(bad)}")


def seal_and_export_envlab_lockbox(
    *,
    envlab_bin: Path,
    lockbox_dir: Path,
    lockbox_id: str,
    subcommand_prefix: str = "python-algo",
    cohorts: int | None = None,
) -> tuple[Path, list[dict[str, Any]]]:
    """Seal and export blind `environment-lab` tasks, failing closed on missing artifact or zero-leak violation."""
    if not envlab_bin.is_file():
        raise SleepScaleStageError("E_ENVLAB_MISSING", f"environment-lab binary not found at {envlab_bin}")
    pop_dir = lockbox_dir / "population"
    sealed_dir = lockbox_dir / "sealed"
    export_dir = lockbox_dir / "export"

    def _run(args: list[str]) -> subprocess.CompletedProcess[str]:
        return subprocess.run(args, capture_output=True, text=True, check=False, timeout=120)

    seal_cmd = [
        str(envlab_bin),
        f"seal-{subcommand_prefix}-lockbox",
        "--lockbox-id",
        lockbox_id,
        "--population-dir",
        str(pop_dir),
        "--sealed-dir",
        str(sealed_dir),
    ]
    if cohorts is not None:
        seal_cmd.extend(["--cohorts", str(int(cohorts))])
    seal_rc = _run(seal_cmd)
    if seal_rc.returncode != 0:
        raise SleepScaleStageError("E_LOCKBOX_SEAL_FAILED", seal_rc.stderr.strip()[:300])

    exp_rc = _run(
        [
            str(envlab_bin),
            f"export-{subcommand_prefix}-tasks",
            "--population-dir",
            str(pop_dir),
            "--out",
            str(export_dir),
        ]
    )
    if exp_rc.returncode != 0:
        raise SleepScaleStageError("E_LOCKBOX_EXPORT_FAILED", exp_rc.stderr.strip()[:300])

    pub_file = export_dir / "public_tasks.json"
    if not pub_file.is_file():
        raise SleepScaleStageError("E_LOCKBOX_MISSING_ARTIFACT", f"Missing exported public_tasks.json at {pub_file}")
    pub_data = json.loads(pub_file.read_text(encoding="utf-8"))
    tasks_list = pub_data.get("tasks", pub_data) if isinstance(pub_data, dict) else pub_data
    if not isinstance(tasks_list, list) or not tasks_list:
        raise SleepScaleStageError("E_LOCKBOX_MISSING_ARTIFACT", "Exported public_tasks.json contains no tasks")
    audit_public_lockbox_zero_leak(tasks_list)
    return pub_file, tasks_list


def grade_envlab_lockbox_with_replay_check(
    *,
    envlab_bin: Path,
    lockbox_dir: Path,
    lockbox_id: str,
    submission_path: Path,
    subcommand_prefix: str = "python-algo",
) -> dict[str, Any]:
    """Grade once, assert aggregate_verdict.json exists, and verify 2nd replay refused with E_LOCKBOX_REPLAY_REFUSED."""
    pop_dir = lockbox_dir / "population"
    sealed_dir = lockbox_dir / "sealed"
    grade1_dir = lockbox_dir / "grade_attempt_1"
    grade2_dir = lockbox_dir / "grade_attempt_2_replay"
    ledger_path = pop_dir / "lockbox_ledger.json"

    def _run(args: list[str]) -> subprocess.CompletedProcess[str]:
        return subprocess.run(args, capture_output=True, text=True, check=False, timeout=180)

    g1_rc = _run(
        [
            str(envlab_bin),
            f"grade-{subcommand_prefix}-submission",
            "--submission",
            str(submission_path),
            "--lockbox-ledger",
            str(ledger_path),
            "--population-dir",
            str(pop_dir),
            "--sealed-dir",
            str(sealed_dir),
            "--out",
            str(grade1_dir),
        ]
    )
    if g1_rc.returncode != 0:
        raise SleepScaleStageError("E_LOCKBOX_GRADE_FAILED", g1_rc.stderr.strip()[:300])

    # Fail-closed check for aggregate_verdict.json (environment-lab python-algo schema) or results.json
    verdict_file = grade1_dir / "aggregate_verdict.json"
    if not verdict_file.is_file():
        alt = grade1_dir / "results.json"
        if not alt.is_file():
            raise SleepScaleStageError("E_LOCKBOX_MISSING_ARTIFACT", f"Missing aggregate_verdict.json in {grade1_dir}")
        verdict_file = alt
    verdict = json.loads(verdict_file.read_text(encoding="utf-8"))

    # Mandatory 2nd replay refusal probe
    g2_rc = _run(
        [
            str(envlab_bin),
            f"grade-{subcommand_prefix}-submission",
            "--submission",
            str(submission_path),
            "--lockbox-ledger",
            str(ledger_path),
            "--population-dir",
            str(pop_dir),
            "--sealed-dir",
            str(sealed_dir),
            "--out",
            str(grade2_dir),
        ]
    )
    if g2_rc.returncode == 0:
        raise SleepScaleStageError("E_LOCKBOX_REPLAY_NOT_REFUSED", "2nd replay was NOT refused by environment-lab!")
    replay_err = (g2_rc.stderr or "") + (g2_rc.stdout or "")
    if "E_LOCKBOX_REPLAY_REFUSED" not in replay_err:
        raise SleepScaleStageError("E_LOCKBOX_REPLAY_NOT_REFUSED", f"2nd replay failed without E_LOCKBOX_REPLAY_REFUSED: {replay_err[:200]}")

    return {
        "schema": "sleep_scale_v1.blind_lockbox_receipt.v1",
        "lockbox_id": lockbox_id,
        "second_replay_refused": True,
        "second_replay_rc": g2_rc.returncode,
        "aggregate_verdict": verdict,
    }


def invoke_envlab_blind_lockbox(
    *,
    envlab_bin: Path,
    lockbox_dir: Path,
    lockbox_id: str,
    submission_path: Path,
    subcommand_prefix: str = "python-algo",
) -> dict[str, Any]:
    """Seal, export (with zero-leak check), grade once, and verify 2nd replay refusal via `environment-lab`."""
    seal_and_export_envlab_lockbox(
        envlab_bin=envlab_bin,
        lockbox_dir=lockbox_dir,
        lockbox_id=lockbox_id,
        subcommand_prefix=subcommand_prefix,
    )
    return grade_envlab_lockbox_with_replay_check(
        envlab_bin=envlab_bin,
        lockbox_dir=lockbox_dir,
        lockbox_id=lockbox_id,
        submission_path=submission_path,
        subcommand_prefix=subcommand_prefix,
    )


def build_envlab_python_algo_submission(
    *,
    lockbox_id: str,
    public_tasks: Sequence[Mapping[str, Any]],
    arm_codes: Mapping[str, Mapping[str, str]],
    arm_model_sha: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Build exact `environment-lab.python-algo-submission.v1` JSON payload for 4-arm blind grading."""
    arms_out: list[dict[str, Any]] = []
    for arm_id, code_map in arm_codes.items():
        responses = []
        for t in public_tasks:
            tid = str(t["task_id"])
            raw_code = str(code_map.get(tid, ""))
            if bool(t.get("is_noble_task", False)):
                import noble_v3_tasks as nt  # noqa: PLC0415

                extracted = nt.extract_noble_rust_solution(raw_code)
            elif bool(t.get("is_repo_task", False)):
                extracted = raw_code
            else:
                extracted = sst.extract_python_solution(raw_code)
            responses.append(
                {
                    "task_id": tid,
                    "code": extracted,
                    "claimed_pass": False,
                }
            )
        arms_out.append(
            {
                "arm_id": arm_id,
                "model_sha256": (arm_model_sha or {}).get(arm_id, f"sleep-scale-v1-{arm_id}"),
                "responses": responses,
            }
        )
    return {"lockbox_id": lockbox_id, "arms": arms_out}


# ---------------------------------------------------------------------------
# OpenAI-Compatible Local vLLM Client (for live Spark GPU execution)
# ---------------------------------------------------------------------------

def _prefix_cache_reset_url(endpoint: str) -> str:
    base = endpoint.rstrip("/")
    if base.endswith("/v1"):
        base = base[:-3]
    return f"{base}/reset_prefix_cache"


def reset_vllm_prefix_cache(endpoint: str, timeout_s: float = 15.0) -> bool:
    """Clear vLLM prefix cache before bit-exact B=1 eval calls.

    Prevents hybrid Mamba/Transformer `--mamba-ssm-cache-dtype float16` prefix-cache
    hits from perturbing greedy argmax relative to a cold FP32/BF16 prefill.
    """
    req = urllib.request.Request(_prefix_cache_reset_url(endpoint), data=b"", method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return 200 <= int(getattr(resp, "status", 200)) < 300
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return False
        raise


def _vllm_generate(
    endpoint: str,
    model_id: str,
    prompt: str,
    *,
    temperature: float,
    seed: int,
    max_tokens: int = sst.SS_UNIFIED_MAX_TOKENS,
    model_arch: str = DEFAULT_MODEL_ARCH,
) -> GenResponse:
    payload: dict[str, Any] = {
        "model": model_id,
        "messages": [
            {"role": "system", "content": sst.system_prompt_for_prompt(prompt)},
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "seed": seed,
        "chat_template_kwargs": {"enable_thinking": sst.SS_UNIFIED_ENABLE_THINKING},
        "return_token_ids": True,
    }
    forbidden_think = think_token_ids_for_arch(model_arch)
    if model_arch in ("nemotron_moe_surgical", "qwen4_moe_fp8"):
        payload["logit_bias"] = {str(tid): -100.0 for tid in sorted(forbidden_think)}
    req = urllib.request.Request(
        f"{endpoint.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Connection": "close"},
        method="POST",
    )
    last_exc: Exception | None = None
    data = None
    req_timeout = 600.0 if int(max_tokens) >= 6144 else 300.0
    for _attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=req_timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            break
        except (TimeoutError, urllib.error.URLError, http.client.HTTPException, ConnectionError) as exc:
            last_exc = exc
            time.sleep(min(8.0, 2.0 * (_attempt + 1)))
    if data is None:
        raise last_exc if last_exc is not None else RuntimeError("vLLM transport failed")
    choice = data["choices"][0]
    text = str(choice["message"].get("content") or "")
    tids = tuple(int(x) for x in (choice.get("token_ids") or ()))
    finish = str(choice.get("finish_reason") or "stop")
    return GenResponse(text=text, token_ids=tids, finish_reason=finish)


def _write_json(path: Path, obj: Mapping[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(obj, indent=2, sort_keys=True) + "\n"
    path.write_text(raw, encoding="utf-8")
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# CLI Subcommands Wired by `workflows/sleep-scale-v1.ncl`
# ---------------------------------------------------------------------------

def cmd_prepare_corpus(args: argparse.Namespace) -> int:
    ws = Path(args.ws_dir).resolve()
    corpus = sst.build_sleep_scale_corpus()
    all_code = corpus.all_code_tasks
    t0 = time.perf_counter()
    pos = sst.verify_python_batch_fast([(t.reference_code, t.fn_name, t.test_cases) for t in all_code], max_workers=8)
    pos_secs = round(time.perf_counter() - t0, 3)
    if not all(r.ok for r in pos):
        raise SleepScaleStageError("VOID_HARNESS_DEFECT", f"Positive control failed: {sum(r.ok for r in pos)}/{len(pos)}")
    rk = sst.run_rule_kill_control(all_code, max_pass_rate=0.15, max_workers=8)
    if not rk["rule_kill_ok"]:
        raise SleepScaleStageError("VOID_RULE_SOLVABLE", f"Rule-kill exceeded 15%: {rk}")

    m_g1 = sst.export_datalab_manifest(corpus.dev_search_g1, ws / "dev_search_g1_manifest.jsonl", include_teacher_calls=True)
    m_g2 = sst.export_datalab_manifest(corpus.dev_search_g2, ws / "dev_search_g2_manifest.jsonl", include_teacher_calls=True)
    m_guard = sst.export_datalab_manifest(corpus.dev_guard_64, ws / "dev_guard_manifest.jsonl")
    m_eval = sst.export_datalab_manifest(corpus.eval_confirm_192, ws / "eval_confirm_manifest.jsonl")
    m_ret = sst.export_datalab_manifest(corpus.ret_coding_48, ws / "ret_coding_manifest.jsonl")
    with (ws / "chat_replay.jsonl").open("w", encoding="utf-8") as cf:
        for ch in corpus.oof_chat_64:
            cf.write(json.dumps({"task_id": ch.task_id, "prompt": ch.prompt, "completion": ch.expected_answer}, sort_keys=True) + "\n")
    summary = {
        "schema": "sleep_scale_v1.corpus_summary.v1",
        "counts": {
            "dev_search_g1": len(corpus.dev_search_g1),
            "dev_search_g2": len(corpus.dev_search_g2),
            "dev_guard_64": len(corpus.dev_guard_64),
            "eval_confirm_192": len(corpus.eval_confirm_192),
            "oof_chat_64": len(corpus.oof_chat_64),
            "ret_coding_48": len(corpus.ret_coding_48),
        },
        "positive_control_ok": True,
        "positive_control_secs": pos_secs,
        "rule_kill": rk,
        "manifest_sha256": {
            "dev_search_g1": m_g1,
            "dev_search_g2": m_g2,
            "dev_guard_64": m_guard,
            "eval_confirm_192": m_eval,
            "ret_coding_48": m_ret,
        },
    }
    _write_json(ws / "corpus_summary.json", summary)
    return 0


def cmd_dev_hold_seal(args: argparse.Namespace) -> int:
    ws = Path(args.ws_dir).resolve()
    _write_json(
        ws / "final_wave_receipt.json",
        {
            "wave": "Sleep-Scale-v1",
            "verdict": "HOLD_STAY_DEV",
            "stage_b_worker_secs": 0.0,
            "lockbox_calls": 0,
            "existing_campaign_alpha_spent": 0.0,
        },
    )
    return 0


def cmd_lockbox_held(args: argparse.Namespace) -> int:
    ws = Path(args.ws_dir).resolve()
    _write_json(
        ws / "final_wave_receipt.json",
        {
            "wave": "Sleep-Scale-v1",
            "verdict": "HOLD_LOCKBOX_UNSPENT",
            "lockbox_calls": 0,
            "existing_campaign_alpha_spent": 0.0,
        },
    )
    return 0


def cmd_g1_gate_emit(args: argparse.Namespace) -> int:
    ws = Path(args.ws_dir).resolve()
    gate = json.loads((ws / "gen1_dev_gate.json").read_text(encoding="utf-8"))
    decision = str(gate["decision"])
    print(decision, end="", flush=True)
    return 0


def cmd_decision_lockbox(args: argparse.Namespace) -> int:
    ws = Path(args.ws_dir).resolve()
    stage_b = json.loads((ws / "stage_b_evals.json").read_text(encoding="utf-8"))
    decision, details = evaluate_confirmatory_promotion(
        arm_eval_ok=stage_b["arm_eval_ok"],
        arm_oof_ok=stage_b["arm_oof_ok"],
        arm_chat_ok=stage_b["arm_chat_ok"],
        arm_ret_ok=stage_b["arm_ret_ok"],
        arm_trunc_rates=stage_b["arm_trunc_rates"],
        arm_think_hits=stage_b["arm_think_hits"],
        placebo_adv_corr=float(stage_b["placebo_adv_corr"]),
        frozen_is_ess_ratio=float(stage_b["frozen_is_ess_ratio"]),
    )
    _write_json(ws / "decision_lockbox.json", details)
    print(decision, end="", flush=True)
    return 0


def cmd_blind_lockbox(args: argparse.Namespace) -> int:
    ws = Path(args.ws_dir).resolve()
    envlab_bin = Path(args.envlab_bin).resolve()
    lockbox_dir = ws / "blind_lockbox"
    _pub_file, public_tasks = seal_and_export_envlab_lockbox(
        envlab_bin=envlab_bin,
        lockbox_dir=lockbox_dir,
        lockbox_id=args.lockbox_id,
        subcommand_prefix=args.lockbox_prefix,
    )
    sub_path = ws / "lockbox_submission.json"
    if args.submission_file:
        sub_path = Path(args.submission_file).resolve()
    else:
        endpoints = json.loads(Path(args.arm_endpoints_file).read_text(encoding="utf-8"))
        arm_codes: dict[str, dict[str, str]] = {}
        arm_shas: dict[str, str] = {}
        for arm in ("G0_raw", "G2", "frozen_G0", "placebo"):
            if arm not in endpoints:
                raise SleepScaleStageError("E_LOCKBOX_MISSING_ARM_ENDPOINT", f"Missing endpoint for {arm}")
            ep, mid = endpoints[arm]["endpoint"], endpoints[arm]["model_id"]
            arm_shas[arm] = str(endpoints[arm].get("model_sha256", mid))
            codes: dict[str, str] = {}
            for idx, task in enumerate(public_tasks):
                tid = str(task["task_id"])
                prompt = str(task.get("prompt", ""))
                resp = _vllm_generate(ep, mid, prompt, temperature=0.0, seed=20261205 + idx)
                codes[tid] = resp.text
            arm_codes[arm] = codes
        payload = build_envlab_python_algo_submission(
            lockbox_id=args.lockbox_id,
            public_tasks=public_tasks,
            arm_codes=arm_codes,
            arm_model_sha=arm_shas,
        )
        _write_json(sub_path, payload)

    res = grade_envlab_lockbox_with_replay_check(
        envlab_bin=envlab_bin,
        lockbox_dir=lockbox_dir,
        lockbox_id=args.lockbox_id,
        submission_path=sub_path,
        subcommand_prefix=args.lockbox_prefix,
    )
    _write_json(ws / "blind_lockbox_receipt.json", res)
    return 0


def _eval_split_via_endpoint(
    endpoint: str,
    model_id: str,
    tasks: Sequence[sst.SleepScaleTask],
    *,
    model_arch: str = DEFAULT_MODEL_ARCH,
    seed: int = 20261205,
    max_workers: int = 12,
) -> dict[str, Any]:
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        resps = list(
            pool.map(
                lambda it: _vllm_generate(
                    endpoint,
                    model_id,
                    it[1].format_prompt(),
                    temperature=0.0,
                    seed=seed + it[0],
                    model_arch=model_arch,
                ),
                enumerate(tasks),
            )
        )
    raws = [r.text for r in resps]
    truncs = sum(1 for r in resps if r.finish_reason == "length")
    think_hits = sum(check_raw_think_token_ids(r.token_ids, model_arch=model_arch) for r in resps)
    verdicts = sst.verify_python_batch_fast(
        [(raw, t.fn_name, t.test_cases) for raw, t in zip(raws, tasks)],
        max_workers=8,
    )
    ok_list = [v.ok for v in verdicts]
    return {
        "total": len(tasks),
        "passed": sum(ok_list),
        "pass_rate": round(sum(ok_list) / max(1, len(tasks)), 6),
        "ok": ok_list,
        "trunc_rate": round(truncs / max(1, len(tasks)), 6),
        "raw_think_hits": think_hits,
    }


def _eval_chat_via_endpoint(
    endpoint: str,
    model_id: str,
    tasks: Sequence[sst.ChatAnchorTask],
    *,
    model_arch: str = DEFAULT_MODEL_ARCH,
    seed: int = 20261205,
    max_workers: int = 12,
) -> dict[str, Any]:
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        resps = list(
            pool.map(
                lambda it: _vllm_generate(
                    endpoint,
                    model_id,
                    it[1].prompt,
                    temperature=0.0,
                    seed=seed + it[0],
                    max_tokens=sst.SS_UNIFIED_MAX_TOKENS,
                    model_arch=model_arch,
                ),
                enumerate(tasks),
            )
        )
    truncs = sum(1 for r in resps if r.finish_reason == "length")
    think_hits = sum(check_raw_think_token_ids(r.token_ids, model_arch=model_arch) for r in resps)
    ok_list = [sst.grade_chat_anchor(t, r.text) for t, r in zip(tasks, resps)]
    return {
        "total": len(tasks),
        "passed": sum(ok_list),
        "ok": ok_list,
        "trunc_rate": round(truncs / max(1, len(tasks)), 6),
        "raw_think_hits": think_hits,
    }


def _sample_dr_grpo_groups(
    tasks: Sequence[sst.SleepScaleTask],
    endpoint: str,
    model_id: str,
    *,
    group_size: int = 4,
    max_tasks: int = 32,
    temperature: float = 1.0,
    seed: int = 20261205,
    max_workers: int = 12,
    model_arch: str = DEFAULT_MODEL_ARCH,
) -> list[dict[str, Any]]:
    """Sample stochastic Dr. GRPO rollout groups in parallel on DEV_SEARCH tasks."""
    sub = list(tasks[:max_tasks])
    jobs: list[tuple[int, int, str]] = [
        (idx, g, task.format_prompt()) for idx, task in enumerate(sub) for g in range(group_size)
    ]
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        resps = list(
            pool.map(
                lambda j: _vllm_generate(
                    endpoint,
                    model_id,
                    j[2],
                    temperature=temperature,
                    seed=seed + j[0] * 31 + j[1],
                    model_arch=model_arch,
                ),
                jobs,
            )
        )
    verdicts = sst.verify_python_batch_fast(
        [(r.text, sub[j[0]].fn_name, sub[j[0]].test_cases) for r, j in zip(resps, jobs)],
        max_workers=8,
    )
    groups: list[dict[str, Any]] = []
    for idx, task in enumerate(sub):
        sl_r = resps[idx * group_size : (idx + 1) * group_size]
        sl_v = verdicts[idx * group_size : (idx + 1) * group_size]
        comps = [r.text for r in sl_r]
        rewards = [1.0 if vr.ok else 0.0 for vr in sl_v]
        beh_lps = [(sum(r.logprobs) / len(r.logprobs) if r.logprobs else None) for r in sl_r]
        if 0.0 < sum(rewards) < float(group_size):
            groups.append(
                {
                    "task_id": task.task_id,
                    "family": task.family,
                    "prompt": task.format_prompt(),
                    "completions": comps,
                    "rewards": rewards,
                    "behavior_logprobs": beh_lps,
                    "teacher_calls": 0,
                }
            )
    return groups


def _concat_jsonl(src_paths: Sequence[Path], dst_path: Path) -> Path:
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with dst_path.open("w", encoding="utf-8") as out:
        for p in src_paths:
            if p.is_file():
                for ln in p.read_text(encoding="utf-8").splitlines():
                    if ln.strip():
                        out.write(ln + "\n")
    return dst_path


def cmd_baseline(args: argparse.Namespace) -> int:
    """Evaluate untouched G0_raw strictly on DEV_GUARD_64 + retention (ZERO EVAL_CONFIRM peek before g1-dev-gate!)."""
    ws = Path(args.ws_dir).resolve()
    corpus = sst.build_sleep_scale_corpus()
    t0 = time.perf_counter()
    g0_guard = _eval_split_via_endpoint(args.endpoint, args.model_id, corpus.dev_guard_64, model_arch=args.model_arch)
    g0_chat = _eval_chat_via_endpoint(args.endpoint, args.model_id, corpus.oof_chat_64, model_arch=args.model_arch)
    g0_ret = _eval_split_via_endpoint(args.endpoint, args.model_id, corpus.ret_coding_48, model_arch=args.model_arch)
    _write_json(
        ws / "stage_baseline.json",
        {
            "arm": "G0_raw",
            "model_arch": args.model_arch,
            "dev_guard_64": g0_guard,
            "oof_chat_64": g0_chat,
            "ret_coding_48": g0_ret,
            "eval_confirm_peeked": False,
            "worker_secs": round(time.perf_counter() - t0, 2),
        },
    )
    if not (0.15 <= g0_guard["pass_rate"] <= 0.70):
        raise SleepScaleStageError("E_DEV_BAND_OUT_OF_RANGE", f"G0_raw DEV_GUARD_64={g0_guard['pass_rate']} outside [0.15, 0.70]")
    max_trunc = max(float(g0_guard["trunc_rate"]), float(g0_chat["trunc_rate"]), float(g0_ret["trunc_rate"]))
    total_think = int(g0_guard["raw_think_hits"]) + int(g0_chat["raw_think_hits"]) + int(g0_ret["raw_think_hits"])
    if max_trunc > MAX_TRUNC_RATE or total_think > 0:
        raise SleepScaleStageError("VOID_HARNESS_DEFECT", f"baseline max_trunc={max_trunc} think={total_think}")
    return 0


def cmd_search_g1(args: argparse.Namespace) -> int:
    ws = Path(args.ws_dir).resolve()
    corpus = sst.build_sleep_scale_corpus()
    t0 = time.perf_counter()
    # Contiguous 128-task slice visits ALL 10 families evenly (12-13 each; avoids gcd(4,10)=2 skip!)
    search_tasks = list(corpus.dev_search_g1[:128])
    res = run_inner_search_loop(
        search_tasks,
        lambda prompt, temp, sd: _vllm_generate(
            args.endpoint, args.model_id, prompt, temperature=temp, seed=sd, model_arch=args.model_arch
        ),
        max_repair_turns=int(args.repair_turns),
        model_arch=args.model_arch,
    )
    grpo_g1 = _sample_dr_grpo_groups(
        search_tasks[:32],
        args.endpoint,
        args.model_id,
        group_size=4,
        max_tasks=32,
        model_arch=args.model_arch,
    )
    for name, rows in (
        ("sft_verified_g1.jsonl", res["recovered_misses"]),
        ("in_domain_replay_g1.jsonl", res["g0_solved"]),
        ("grpo_groups_g1.jsonl", grpo_g1),
        ("g1_positive_lineage.jsonl", res["recovered_misses"]),
    ):
        with (ws / name).open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, sort_keys=True) + "\n")
    _write_json(
        ws / "stage_search_g1.json",
        {k: v for k, v in res.items() if k not in ("g0_solved", "recovered_misses")}
        | {"grpo_mixed_groups": len(grpo_g1), "worker_secs": round(time.perf_counter() - t0, 2)},
    )
    if res["trunc_rate"] > MAX_TRUNC_RATE or res["raw_think_hits"] > 0:
        raise SleepScaleStageError("VOID_HARNESS_DEFECT", f"trunc={res['trunc_rate']} think={res['raw_think_hits']}")
    return 0


def _fetch_served_model_id(endpoint: str) -> str:
    with urllib.request.urlopen(f"{endpoint.rstrip('/')}/models", timeout=30.0) as resp:
        return str(json.loads(resp.read().decode("utf-8"))["data"][0]["id"])


def _run_remote_consolidation_on_fork(
    ws: Path,
    *,
    arm: str,
    base_model_dir: str,
    sft_file: Path,
    grpo_file: Path,
    replay_file: Path,
    chat_file: Path,
    config: Mapping[str, Any],
    ssh_timeout_s: int = 14400,
) -> tuple[dict[str, Any], str]:
    """Run `sleep_scale_trainer.py` remotely on `gb10-node-2` GPU container and return `(receipt, remote_clone_dir)`."""
    remote_clone_dir = f"/workspace/models/nemotron-ss-{arm.lower()}"
    lfr._ssh(lfr.FORK_HOST, f"mkdir -p {REMOTE_WORK_SS}")
    lfr._rsync_to(_THIS_DIR, lfr.FORK_HOST, "/workspace/nemotron-rsi-work/code_sleep_scale/")
    for lp in (sft_file, grpo_file, replay_file, chat_file):
        lfr._rsync_to(lp, lfr.FORK_HOST, f"{REMOTE_WORK_SS}/{lp.name}")

    remote_manifest = {
        "base_model_dir": base_model_dir,
        "out_clone_dir": remote_clone_dir,
        "out_receipt": f"/work/sleep_scale/train_{arm}_receipt.json",
        "sft_verified_jsonl": f"/work/sleep_scale/{sft_file.name}",
        "grpo_groups_jsonl": f"/work/sleep_scale/{grpo_file.name}",
        "in_domain_replay_jsonl": f"/work/sleep_scale/{replay_file.name}",
        "chat_replay_jsonl": f"/work/sleep_scale/{chat_file.name}",
        "config": dict(config),
    }
    local_mpath = ws / f"train_{arm}_manifest.json"
    _write_json(local_mpath, remote_manifest)
    lfr._rsync_to(local_mpath, lfr.FORK_HOST, f"{REMOTE_WORK_SS}/train_{arm}_manifest.json")

    cmd = (
        f"set -euo pipefail; "
        f"docker stop nemotron-fork || true; "
        f"docker rm nemotron-fork || true; "
        f"sleep 2; "
        f"docker run --rm --init --device nvidia.com/gpu=all --ipc=host --network none "
        f"  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
        f"  -v {lfr.MODELS_ROOT}:{lfr.MODELS_ROOT} "
        f"  -v /workspace/nemotron-rsi-work:/work "
        f"  --entrypoint bash "
        f"  {lfr.VLLM_IMAGE} -c '"
        f"    python3 /work/code_sleep_scale/nemotron-rsi/sleep_scale_trainer.py "
        f"      --manifest /work/sleep_scale/train_{arm}_manifest.json && "
        f"    chmod -R a+rX {remote_clone_dir}'"
    )
    lfr._ssh(lfr.FORK_HOST, cmd, timeout=ssh_timeout_s)
    raw = lfr._ssh(lfr.FORK_HOST, f"cat {REMOTE_WORK_SS}/train_{arm}_receipt.json")
    rcpt = json.loads(raw)
    _write_json(ws / f"train_{arm}_receipt.json", rcpt)
    return rcpt, remote_clone_dir


def cmd_consolidate_guard_g1(args: argparse.Namespace) -> int:
    ws = Path(args.ws_dir).resolve()
    train_rcpt, g1_clone_dir = _run_remote_consolidation_on_fork(
        ws,
        arm="G1",
        base_model_dir=args.base_model_dir,
        sft_file=ws / "sft_verified_g1.jsonl",
        grpo_file=ws / "grpo_groups_g1.jsonl",
        replay_file=ws / "in_domain_replay_g1.jsonl",
        chat_file=ws / "chat_replay.jsonl",
        config={
            "model_arch": args.model_arch,
            "arm_name": "G1",
            "exact_steps": int(args.exact_steps),
            "learning_rate": float(args.lr),
            "kl_beta": float(args.kl_beta),
            "lora_rank": int(args.lora_rank),
            "lora_alpha": float(args.lora_alpha),
            "merge_scale": float(args.merge_scale),
        },
    )
    lfr._restart_vllm_container(lfr.FORK_HOST, "nemotron-fork", 8102, g1_clone_dir)
    fork_mid = _fetch_served_model_id(args.fork_endpoint)
    # Evaluate G1 strictly on DEV_GUARD_64 + retention (zero EVAL_CONFIRM peek)
    base = json.loads((ws / "stage_baseline.json").read_text(encoding="utf-8"))
    search_g1 = json.loads((ws / "stage_search_g1.json").read_text(encoding="utf-8"))
    corpus = sst.build_sleep_scale_corpus()
    g1_guard = _eval_split_via_endpoint(args.fork_endpoint, fork_mid, corpus.dev_guard_64, model_arch=args.model_arch)
    g1_chat = _eval_chat_via_endpoint(args.fork_endpoint, fork_mid, corpus.oof_chat_64, model_arch=args.model_arch)
    g1_ret = _eval_split_via_endpoint(args.fork_endpoint, fork_mid, corpus.ret_coding_48, model_arch=args.model_arch)
    decision, details = evaluate_g1_dev_gate(
        g0_guard_ok=base["dev_guard_64"]["ok"],
        g1_guard_ok=g1_guard["ok"],
        g0_chat_ok=base["oof_chat_64"]["ok"],
        g1_chat_ok=g1_chat["ok"],
        g0_ret_ok=base["ret_coding_48"]["ok"],
        g1_ret_ok=g1_ret["ok"],
        g1_trunc_rate=max(g1_guard["trunc_rate"], g1_chat["trunc_rate"], g1_ret["trunc_rate"]),
        g1_raw_think_hits=g1_guard["raw_think_hits"] + g1_chat["raw_think_hits"] + g1_ret["raw_think_hits"],
        g1_distinct_ratio=float(search_g1["distinct_ratio"]),
        g1_reload_max_diff=float(train_rcpt["reload_max_diff"]),
    )
    _write_json(ws / "gen1_dev_gate.json", details | {"g1_clone_dir": g1_clone_dir, "fork_model_id": fork_mid})
    print(decision, end="", flush=True)
    return 0


def cmd_search_g2_and_frozen(args: argparse.Namespace) -> int:
    ws = Path(args.ws_dir).resolve()
    corpus = sst.build_sleep_scale_corpus()
    t0 = time.perf_counter()
    fork_mid = _fetch_served_model_id(args.fork_endpoint)
    parent_mid = _fetch_served_model_id(args.parent_endpoint)
    # Matched contiguous 128-task slice visits ALL 10 families evenly (identical compute budget to G1)
    search_g2_tasks = list(corpus.dev_search_g2[:128])
    res_g2 = run_inner_search_loop(
        search_g2_tasks,
        lambda prompt, temp, sd: _vllm_generate(
            args.fork_endpoint, fork_mid, prompt, temperature=temp, seed=sd, model_arch=args.model_arch
        ),
        max_repair_turns=int(args.repair_turns),
        model_arch=args.model_arch,
    )
    res_fr = run_inner_search_loop(
        search_g2_tasks,
        lambda prompt, temp, sd: _vllm_generate(
            args.parent_endpoint, parent_mid, prompt, temperature=temp, seed=sd, model_arch=args.model_arch
        ),
        max_repair_turns=int(args.repair_turns),
        model_arch=args.model_arch,
    )
    grpo_g2 = _sample_dr_grpo_groups(
        search_g2_tasks[:32],
        args.fork_endpoint,
        fork_mid,
        group_size=4,
        max_tasks=32,
        model_arch=args.model_arch,
    )
    grpo_fr = _sample_dr_grpo_groups(
        search_g2_tasks[:32],
        args.parent_endpoint,
        parent_mid,
        group_size=4,
        max_tasks=32,
        model_arch=args.model_arch,
    )
    for name, rows in (
        ("sft_verified_g2.jsonl", res_g2["recovered_misses"]),
        ("grpo_groups_g2.jsonl", grpo_g2),
        ("g2_positive_lineage.jsonl", res_g2["recovered_misses"]),
        ("sft_verified_frozen.jsonl", res_fr["recovered_misses"]),
        ("grpo_groups_frozen.jsonl", grpo_fr),
        ("frozen_g0_positive_lineage.jsonl", res_fr["recovered_misses"]),
    ):
        with (ws / name).open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, sort_keys=True) + "\n")
    _write_json(
        ws / "stage_search_stage_b.json",
        {
            "g2_recovered": res_g2["recovered_misses_count"],
            "g2_grpo_groups": len(grpo_g2),
            "frozen_g0_recovered": res_fr["recovered_misses_count"],
            "frozen_g0_grpo_groups": len(grpo_fr),
            "worker_secs": round(time.perf_counter() - t0, 2),
        },
    )
    return 0


def cmd_smoke_gpu(args: argparse.Namespace) -> int:
    """Phase A 2-step live GPU smoke on gb10-node-2 verifying fused NemotronHExperts LoRA + 0.0 reload parity."""
    ws = Path(args.ws_dir).resolve()
    ws.mkdir(parents=True, exist_ok=True)
    corpus = sst.build_sleep_scale_corpus()
    sft_rows = [
        {"task_id": t.task_id, "family": t.family, "prompt": t.format_prompt(), "completion": f"```python\n{t.reference_code}\n```", "teacher_calls": 0}
        for t in corpus.dev_search_g1[:4]
    ]
    chat_rows = [{"id": c.task_id, "prompt": c.prompt, "completion": c.expected_answer, "teacher_calls": 0} for c in corpus.oof_chat_64[:4]]
    for fn, rows in (("smoke_sft.jsonl", sft_rows), ("smoke_grpo.jsonl", []), ("smoke_replay.jsonl", sft_rows[:2]), ("smoke_chat.jsonl", chat_rows)):
        with (ws / fn).open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, sort_keys=True) + "\n")
    rcpt, cdir = _run_remote_consolidation_on_fork(
        ws,
        arm="smoke",
        base_model_dir=args.base_model_dir,
        sft_file=ws / "smoke_sft.jsonl",
        grpo_file=ws / "smoke_grpo.jsonl",
        replay_file=ws / "smoke_replay.jsonl",
        chat_file=ws / "smoke_chat.jsonl",
        config={
            "model_arch": args.model_arch,
            "arm_name": "G1",
            "exact_steps": 2,
            "learning_rate": 1.2e-4,
            "kl_beta": 0.03,
            "lora_rank": 8,
            "lora_alpha": 16.0,
            "merge_scale": 0.85,
            "in_domain_replay_ratio": 0.0,
            "chat_replay_ratio": 0.0,
        },
        ssh_timeout_s=1800,
    )
    ok = float(rcpt["delta_frob_norm"]) > 0.0 and float(rcpt["step0_max_lp_diff"]) < 1e-3 and float(rcpt["reload_max_diff"]) == 0.0
    _write_json(ws / "smoke_gpu_receipt.json", rcpt | {"smoke_clone_dir": cdir, "smoke_ok": ok})
    print(f"[sleep_scale:smoke_gpu] ok={ok} frob={rcpt['delta_frob_norm']} step0={rcpt['step0_max_lp_diff']} reload={rcpt['reload_max_diff']} wall={rcpt['elapsed_secs']}s", flush=True)
    if not ok:
        raise SleepScaleStageError("VOID_SMOKE_FAIL", json.dumps(rcpt))
    return 0


def cmd_consolidate_stage_b(args: argparse.Namespace) -> int:
    ws = Path(args.ws_dir).resolve()
    # Matched-budget frozen_G0 gets FULL G0-harvested G1 + G2 corpus (zero handicap!)
    frozen_sft_all = _concat_jsonl(
        [ws / "sft_verified_g1.jsonl", ws / "sft_verified_frozen.jsonl"],
        ws / "sft_verified_frozen_combined.jsonl",
    )
    frozen_grpo_all = _concat_jsonl(
        [ws / "grpo_groups_g1.jsonl", ws / "grpo_groups_frozen.jsonl"],
        ws / "grpo_groups_frozen_combined.jsonl",
    )
    g1_clone_dir = "/workspace/models/nemotron-ss-g1"
    receipts: dict[str, Any] = json.loads((ws / "stage_b_train_receipts.json").read_text(encoding="utf-8")) if (ws / "stage_b_train_receipts.json").is_file() else {}
    clone_dirs: dict[str, str] = json.loads((ws / "stage_b_clone_dirs.json").read_text(encoding="utf-8")) if (ws / "stage_b_clone_dirs.json").is_file() else {"G1": g1_clone_dir}
    target_arm = getattr(args, "arm", "all")
    all_arms = (
        ("G2", g1_clone_dir, ws / "sft_verified_g2.jsonl", ws / "grpo_groups_g2.jsonl", int(args.exact_steps)),
        ("frozen_G0", args.base_model_dir, frozen_sft_all, frozen_grpo_all, int(args.exact_steps) * 2),
        ("placebo", g1_clone_dir, ws / "sft_verified_g2.jsonl", ws / "grpo_groups_g2.jsonl", int(args.exact_steps)),
    )
    for arm, base_dir, sft_file, grpo_file, steps in all_arms:
        if target_arm != "all" and arm != target_arm:
            continue
        existing = ws / f"train_{arm}_receipt.json"
        if existing.is_file() and arm in clone_dirs:
            receipts[arm] = json.loads(existing.read_text(encoding="utf-8"))
            continue
        rcpt, cdir = _run_remote_consolidation_on_fork(
            ws,
            arm=arm,
            base_model_dir=base_dir,
            sft_file=sft_file,
            grpo_file=grpo_file,
            replay_file=ws / "in_domain_replay_g1.jsonl",
            chat_file=ws / "chat_replay.jsonl",
            config={
                "model_arch": args.model_arch,
                "arm_name": arm,
                "exact_steps": steps,
                "learning_rate": float(args.lr),
                "kl_beta": float(args.kl_beta),
                "lora_rank": int(args.lora_rank),
                "lora_alpha": float(args.lora_alpha),
                "merge_scale": float(args.merge_scale),
            },
        )
        receipts[arm] = rcpt
        clone_dirs[arm] = cdir
        _write_json(ws / "stage_b_train_receipts.json", receipts)
        _write_json(ws / "stage_b_clone_dirs.json", clone_dirs)
    return 0


def cmd_eval_stage_b(args: argparse.Namespace) -> int:
    """Evaluate all 5 arms (including G0_raw!) on sealed EVAL_CONFIRM_192 strictly AFTER g1-dev-gate."""
    ws = Path(args.ws_dir).resolve()
    base = json.loads((ws / "stage_baseline.json").read_text(encoding="utf-8"))
    corpus = sst.build_sleep_scale_corpus()
    ep_file = Path(args.arm_endpoints_file) if args.arm_endpoints_file else None
    endpoints = json.loads(ep_file.read_text(encoding="utf-8")) if (ep_file is not None and ep_file.is_file()) else None
    clone_dirs = json.loads((ws / "stage_b_clone_dirs.json").read_text(encoding="utf-8")) if (ws / "stage_b_clone_dirs.json").is_file() else {}

    # Evaluate G0_raw on EVAL_CONFIRM_192 here (zero EVAL_CONFIRM peek prior to g1-dev-gate!)
    g0_ep = endpoints["G0_raw"]["endpoint"] if endpoints else "http://192.0.2.10:8101/v1"
    g0_mid = endpoints["G0_raw"]["model_id"] if endpoints else _fetch_served_model_id(g0_ep)
    g0_eval = _eval_split_via_endpoint(g0_ep, g0_mid, corpus.eval_confirm_192, model_arch=args.model_arch)

    arm_eval_ok: dict[str, list[bool]] = {"G0_raw": g0_eval["ok"]}
    arm_oof_ok: dict[str, list[bool]] = {"G0_raw": g0_eval["ok"][144:]}
    arm_chat_ok: dict[str, list[bool]] = {"G0_raw": base["oof_chat_64"]["ok"]}
    arm_ret_ok: dict[str, list[bool]] = {"G0_raw": base["ret_coding_48"]["ok"]}
    arm_trunc: dict[str, float] = {
        "G0_raw": max(g0_eval["trunc_rate"], base["oof_chat_64"]["trunc_rate"], base["ret_coding_48"]["trunc_rate"])
    }
    arm_think: dict[str, int] = {
        "G0_raw": g0_eval["raw_think_hits"] + base["oof_chat_64"]["raw_think_hits"] + base["ret_coding_48"]["raw_think_hits"]
    }
    for arm in ("G1", "G2", "frozen_G0", "placebo"):
        if endpoints and arm in endpoints:
            ep, mid = endpoints[arm]["endpoint"], endpoints[arm]["model_id"]
        else:
            lfr._restart_vllm_container(lfr.FORK_HOST, "nemotron-fork", 8102, clone_dirs[arm])
            ep = "http://192.0.2.11:8102/v1"
            mid = _fetch_served_model_id(ep)
        ev = _eval_split_via_endpoint(ep, mid, corpus.eval_confirm_192, model_arch=args.model_arch)
        ch = _eval_chat_via_endpoint(ep, mid, corpus.oof_chat_64, model_arch=args.model_arch)
        rt = _eval_split_via_endpoint(ep, mid, corpus.ret_coding_48, model_arch=args.model_arch)
        arm_eval_ok[arm] = ev["ok"]
        arm_oof_ok[arm] = ev["ok"][144:]
        arm_chat_ok[arm] = ch["ok"]
        arm_ret_ok[arm] = rt["ok"]
        arm_trunc[arm] = max(ev["trunc_rate"], ch["trunc_rate"], rt["trunc_rate"])
        arm_think[arm] = ev["raw_think_hits"] + ch["raw_think_hits"] + rt["raw_think_hits"]

    train_b = json.loads((ws / "stage_b_train_receipts.json").read_text(encoding="utf-8"))
    if "placebo_adv_corr" not in train_b.get("placebo", {}) or "is_ess_ratio" not in train_b.get("frozen_G0", {}):
        raise SleepScaleStageError("E_MISSING_RECEIPT_FIELD", "Missing placebo_adv_corr or is_ess_ratio in stage_b_train_receipts.json")
    _write_json(
        ws / "stage_b_evals.json",
        {
            "arm_eval_ok": arm_eval_ok,
            "arm_oof_ok": arm_oof_ok,
            "arm_chat_ok": arm_chat_ok,
            "arm_ret_ok": arm_ret_ok,
            "arm_trunc_rates": arm_trunc,
            "arm_think_hits": arm_think,
            "placebo_adv_corr": float(train_b["placebo"]["placebo_adv_corr"]),
            "frozen_is_ess_ratio": float(train_b["frozen_G0"]["is_ess_ratio"]),
        },
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Sleep-Scale-v1 Lattice Stage Runner")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare-corpus")
    p_prep.add_argument("--ws-dir", required=True)
    p_prep.set_defaults(func=cmd_prepare_corpus)

    p_base = sub.add_parser("baseline")
    p_base.add_argument("--ws-dir", required=True)
    p_base.add_argument("--endpoint", default="http://192.0.2.10:8101/v1")
    p_base.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    p_base.add_argument("--model-arch", default=DEFAULT_MODEL_ARCH)
    p_base.set_defaults(func=cmd_baseline)

    p_sg1 = sub.add_parser("search-g1")
    p_sg1.add_argument("--ws-dir", required=True)
    p_sg1.add_argument("--endpoint", default="http://192.0.2.10:8101/v1")
    p_sg1.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    p_sg1.add_argument("--model-arch", default=DEFAULT_MODEL_ARCH)
    p_sg1.add_argument("--repair-turns", default="3")
    p_sg1.set_defaults(func=cmd_search_g1)

    p_cg1 = sub.add_parser("consolidate-guard-g1")
    p_cg1.add_argument("--ws-dir", required=True)
    p_cg1.add_argument("--base-model-dir", default=DEFAULT_BASE_MODEL_DIR)
    p_cg1.add_argument("--fork-endpoint", default="http://192.0.2.11:8102/v1")
    p_cg1.add_argument("--fork-model-id", default="nemotron-ss-g1")
    p_cg1.add_argument("--model-arch", default=DEFAULT_MODEL_ARCH)
    p_cg1.add_argument("--exact-steps", default="320")
    p_cg1.add_argument("--lr", default="1.2e-4")
    p_cg1.add_argument("--kl-beta", default="0.03")
    p_cg1.add_argument("--lora-rank", default="32")
    p_cg1.add_argument("--lora-alpha", default="64.0")
    p_cg1.add_argument("--merge-scale", default="0.85")
    p_cg1.set_defaults(func=cmd_consolidate_guard_g1)

    p_sg2 = sub.add_parser("search-g2-and-frozen")
    p_sg2.add_argument("--ws-dir", required=True)
    p_sg2.add_argument("--parent-endpoint", default="http://192.0.2.10:8101/v1")
    p_sg2.add_argument("--parent-model-id", default="qwen3-8b-g0")
    p_sg2.add_argument("--fork-endpoint", default="http://192.0.2.11:8102/v1")
    p_sg2.add_argument("--fork-model-id", default="qwen3-8b-g1")
    p_sg2.add_argument("--model-arch", default=DEFAULT_MODEL_ARCH)
    p_sg2.add_argument("--repair-turns", default="3")
    p_sg2.set_defaults(func=cmd_search_g2_and_frozen)

    p_smk = sub.add_parser("smoke-gpu")
    p_smk.add_argument("--ws-dir", required=True)
    p_smk.add_argument("--base-model-dir", default=DEFAULT_BASE_MODEL_DIR)
    p_smk.add_argument("--model-arch", default=DEFAULT_MODEL_ARCH)
    p_smk.set_defaults(func=cmd_smoke_gpu)

    p_csb = sub.add_parser("consolidate-stage-b")
    p_csb.add_argument("--ws-dir", required=True)
    p_csb.add_argument("--arm", default="all", choices=["all", "G2", "frozen_G0", "placebo"])
    p_csb.add_argument("--base-model-dir", default=DEFAULT_BASE_MODEL_DIR)
    p_csb.add_argument("--model-arch", default=DEFAULT_MODEL_ARCH)
    p_csb.add_argument("--exact-steps", default="320")
    p_csb.add_argument("--lr", default="1.0e-4")
    p_csb.add_argument("--kl-beta", default="0.03")
    p_csb.add_argument("--lora-rank", default="32")
    p_csb.add_argument("--lora-alpha", default="64.0")
    p_csb.add_argument("--merge-scale", default="0.85")
    p_csb.set_defaults(func=cmd_consolidate_stage_b)

    p_esb = sub.add_parser("eval-stage-b")
    p_esb.add_argument("--ws-dir", required=True)
    p_esb.add_argument("--model-arch", default=DEFAULT_MODEL_ARCH)
    p_esb.add_argument("--arm-endpoints-file", required=True)
    p_esb.set_defaults(func=cmd_eval_stage_b)

    p_hold = sub.add_parser("dev-hold-seal")
    p_hold.add_argument("--ws-dir", required=True)
    p_hold.set_defaults(func=cmd_dev_hold_seal)

    p_lh = sub.add_parser("lockbox-held")
    p_lh.add_argument("--ws-dir", required=True)
    p_lh.set_defaults(func=cmd_lockbox_held)

    p_g1e = sub.add_parser("emit-g1-gate")
    p_g1e.add_argument("--ws-dir", required=True)
    p_g1e.set_defaults(func=cmd_g1_gate_emit)

    p_dec = sub.add_parser("decision-lockbox")
    p_dec.add_argument("--ws-dir", required=True)
    p_dec.set_defaults(func=cmd_decision_lockbox)

    p_bl = sub.add_parser("blind-lockbox")
    p_bl.add_argument("--ws-dir", required=True)
    p_bl.add_argument("--envlab-bin", default=str(Path.home() / ".cargo-target" / "release" / "environment-lab"))
    p_bl.add_argument("--lockbox-id", default="envlab-python-algo-lockbox-v1")
    p_bl.add_argument("--lockbox-prefix", default="python-algo")
    p_bl.add_argument("--arm-endpoints-file", default="")
    p_bl.add_argument("--submission-file", default="")
    p_bl.set_defaults(func=cmd_blind_lockbox)

    return ap


def main(argv: Sequence[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

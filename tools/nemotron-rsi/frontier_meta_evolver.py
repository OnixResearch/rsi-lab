#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Autonomous Meta Self-Improvement Engine for FrontierRSI L2/L3 3-Spark RSI.

Clean-room MIT OR Apache-2.0 implementation (Python 3.12+ stdlib only plus local
`frontier_rsi_core`, `frontier_rsi_stage`, and `frontier_rsi_spark_backends`).
Exposes strictly atomic CLI subcommands orchestrated by Lattice Nickel DAGs
(`workflows/frontier_meta_self_improve_3spark.ncl`):

  1. init-meta-campaign            : Seed archive, elites, best_candidates, and M_0 policy
  2. plan-round                    : Execute active_meta_policy.py in isolated python3 -I
  3. propose-and-eval-track        : Propose K mutations via vLLM + AST repair + eval
  4. update-archive-and-evolve-meta: Promote winners, update MAP-Elites, evolve M_t -> M_{t+1}

All external I/O (vLLM HTTP generation and Spark GPU/CPU evaluation) is routed
through injectable ports (`llm_caller` and `track_evaluator`) so the entire engine
is 100% deterministically unit-testable offline without SSH or GPUs.
"""

from __future__ import annotations

import argparse
import ast
import copy
import dataclasses
from enum import Enum
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time
from typing import Any, Callable, assert_never
import urllib.error

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import frontier_rsi_core as frc
import frontier_rsi_spark_backends as frsb
import frontier_rsi_stage as frs


# ---------------------------------------------------------------------------
# Constants, Typed Enums & Injectable Ports
# ---------------------------------------------------------------------------

SCHEMA_ARCHIVE = "rsi-lab.frontier-meta.archive.v1"
SCHEMA_ROUND_PLAN = "rsi-lab.frontier-meta.round-plan.v1"
SCHEMA_TRACK_RESULT = "rsi-lab.frontier-meta.track-result.v1"
SCHEMA_ROUND_SUMMARY = "rsi-lab.frontier-meta.round-summary.v1"

VALID_TRACKS: tuple[str, ...] = (
    frc.ClosedLoopTrack.L2_OPTIMIZER_OBJECTIVE.value,
    frc.ClosedLoopTrack.L2_POSTTRAIN_DATA_SYNTH.value,
    frc.ClosedLoopTrack.L3_SERVING_ROUTING.value,
    frc.ClosedLoopTrack.L3_GPU_NOBLE_KERNELS.value,
)

VALID_MODES: tuple[str, ...] = ("cpu_smoke", "spark_gpu")
VALID_INIT_GENS: tuple[str, ...] = ("G0", "G2")
DEFAULT_INIT_GEN: str = "G0"
DEV_SEEDS: tuple[int, ...] = (101, 102, 103, 104)
CERT_SEEDS: tuple[int, ...] = (9001, 9002, 9003)
DEFAULT_DEV_SEED: int = 101
DEFAULT_MIN_ROUNDS: int = 2
META_TEMP_MIN: float = 0.05
META_TEMP_MAX: float = 0.85
META_UNTRIED_TEMP_MIN: float = 0.25


class EvolutionStrategy(str, Enum):
    ALGORITHMIC_BREAKTHROUGH = "algorithmic_breakthrough"
    HYPERPARAM_REFINE = "hyperparam_refine"
    CROSSOVER_ELITES = "crossover_elites"
    DIAGNOSE_AND_REPAIR = "diagnose_and_repair"


ALLOWED_STRATEGIES: tuple[str, ...] = (
    EvolutionStrategy.ALGORITHMIC_BREAKTHROUGH.value,
    EvolutionStrategy.HYPERPARAM_REFINE.value,
    EvolutionStrategy.CROSSOVER_ELITES.value,
    EvolutionStrategy.DIAGNOSE_AND_REPAIR.value,
)

DEFAULT_TARGET_SCORE: float = 67.0
MIN_CANDIDATES_PER_TRACK: int = 1
MAX_CANDIDATES_PER_TRACK: int = 4
MAX_ELITES_PER_TRACK: int = 3
MAX_AST_REPAIR_TURNS: int = 2
DEFAULT_LLM_MAX_TOKENS: int = 4096
DEFAULT_META_LLM_MAX_TOKENS: int = 2048
DEFAULT_LLM_TIMEOUT_S: float = 120.0
META_POLICY_WALL_TIMEOUT_S: float = 3.0
META_POLICY_MAX_BYTES: int = 16384
META_POLICY_MAX_AST_NODES: int = 1500
IMPROVEMENT_EPS: float = 1e-9

TRACK_REQUIRED_ENTRYPOINTS: dict[str, tuple[str, ...]] = {
    frc.ClosedLoopTrack.L2_OPTIMIZER_OBJECTIVE.value: ("update_step",),
    frc.ClosedLoopTrack.L2_POSTTRAIN_DATA_SYNTH.value: ("synthesize_curriculum",),
    frc.ClosedLoopTrack.L3_SERVING_ROUTING.value: ("route_request",),
    frc.ClosedLoopTrack.L3_GPU_NOBLE_KERNELS.value: (
        "causal_attention_kernel",
        "gpu_causal_attention",
    ),
}

# Strict allowlist of aggregate-only telemetry keys safe to show the evolver LLM.
# Zero hidden eval prompts, test code, or hidden function names may pass this boundary.
SAFE_TELEMETRY_KEYS: frozenset[str] = frozenset(
    {
        "val_loss",
        "unscaled_heldout_loss_nats",
        "starter_sgd_loss_nats",
        "cuda_event_ms",
        "ref_cuda_event_ms",
        "speedup_vs_ref",
        "max_abs_err",
        "triton_available",
        "triton_used",
        "total_throughput_tok_s",
        "output_throughput_tok_s",
        "throughput_tok_s",
        "kv_cache_hits",
        "replica_counts",
        "requests_total",
        "stream_duration_s",
        "solved",
        "total",
        "solved_count",
        "eval_total",
        "solved_fraction",
        "synthesized_count",
        "unique_synthesized_count",
        "truncation_rate",
        "length_stopped_count",
        "steps_used",
        "max_steps",
        "decision_overhead_ms",
        "total_duration_ms",
        "hbm_loads",
        "local_hbm_loads",
        "exp_calls",
        "local_exp_calls",
        "error_code",
        "detail",
        "calibrated_score",
        "raw_value",
        "valid",
        "tampered",
        "mode",
        "backend",
    }
)

# Injectable port types:
# llm_caller(endpoint, messages, temperature, max_tokens) -> str
LlmCaller = Callable[[str, list[dict[str, str]], float, int], str]
# track_evaluator(track, source, mode, seed, ws) -> receipt dict
TrackEvaluator = Callable[[str, str, str, int, Path], dict[str, Any]]


# ---------------------------------------------------------------------------
# Pure Serialization, Hashing & Atomic File I/O Helpers
# ---------------------------------------------------------------------------


def _serialize(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, Path):
        return str(obj)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: _serialize(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, dict):
        return {str(k): _serialize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [_serialize(v) for v in obj]
    return str(obj)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}.{time.time_ns()}")
    tmp_path.write_text(text, encoding="utf-8")
    os.replace(tmp_path, path)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    _write_text_atomic(path, json.dumps(_serialize(payload), indent=2, sort_keys=True) + "\n")


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _first_e_code(violations: list[str], fallback: str) -> str:
    for item in violations:
        tok = str(item).strip().split(":")[0].split()[0]
        if tok.startswith("E_"):
            return tok
    return fallback


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _is_non_bool_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _accepts_kwarg(fn: Callable[..., Any], kwarg: str) -> bool:
    """Return True if `fn` accepts keyword argument `kwarg` (explicitly or via `**kwargs`)."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
        if param.name == kwarg and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False


def _resolve_init_gen(init_gen: str | None) -> str:
    raw = (
        init_gen
        if init_gen is not None
        else os.environ.get("RSI_META_INIT_GEN", "")
    ).strip() or DEFAULT_INIT_GEN
    if raw not in VALID_INIT_GENS:
        raise ValueError(f"E_INVALID_INIT_GEN: init_gen={raw!r} not in {VALID_INIT_GENS}")
    return raw


def _resolve_dev_seed(dev_seed: int | None) -> int:
    if dev_seed is not None:
        val = int(dev_seed)
    else:
        raw = os.environ.get("RSI_META_DEV_SEED", "").strip()
        val = int(raw) if raw else DEFAULT_DEV_SEED
    if val in CERT_SEEDS:
        raise ValueError(
            f"E_DEV_CERT_SEED_OVERLAP: dev_seed={val} collides with CERT_SEEDS={CERT_SEEDS}"
        )
    return val


def _resolve_min_rounds(min_rounds: int | None) -> int:
    if min_rounds is not None:
        val = int(min_rounds)
    else:
        raw = os.environ.get("RSI_META_MIN_ROUNDS", "").strip()
        val = int(raw) if raw else DEFAULT_MIN_ROUNDS
    if val < 1:
        raise ValueError(f"E_INVALID_MIN_ROUNDS: min_rounds={val} must be >= 1")
    return val


_HIDDEN_PROMPT_PREFIX_RE = re.compile(
    r"\b(?:port_chain|retry_budget|codec_crc|dag_guard)_[A-Za-z0-9_]*\b",
    re.IGNORECASE,
)


def _build_hidden_ident_regex() -> re.Pattern[str] | None:
    raw_idents = getattr(frs, "_HIDDEN_EVAL_FORBIDDEN_IDENTIFIERS", frozenset())
    tokens = sorted({str(t).strip() for t in raw_idents if str(t).strip()}, key=len, reverse=True)
    if not tokens:
        return None
    escaped = "|".join(re.escape(t) for t in tokens)
    return re.compile(rf"(?<![A-Za-z0-9_])(?:{escaped})(?![A-Za-z0-9_])", re.IGNORECASE)


_HIDDEN_IDENT_SCRUB_RE: re.Pattern[str] | None = _build_hidden_ident_regex()


def _scrub_detail_text(text: Any, *, max_len: int = 320) -> str:
    """Scrub host-local paths, hidden-eval identifiers, and prompt-ID prefixes from detail text."""
    if text is None:
        return ""
    raw = str(text).strip()
    if not raw:
        return ""
    cleaned = re.sub(r"(?:/[A-Za-z0-9._-]+){3,}", "<path>", raw)
    cleaned = _HIDDEN_PROMPT_PREFIX_RE.sub("<redacted>", cleaned)
    if _HIDDEN_IDENT_SCRUB_RE is not None:
        cleaned = _HIDDEN_IDENT_SCRUB_RE.sub("<redacted>", cleaned)
    if len(cleaned) > max_len:
        return cleaned[: max_len - 3] + "..."
    return cleaned


def sanitize_telemetry_for_prompt(receipt_or_telemetry: dict[str, Any]) -> dict[str, Any]:
    """Extract strictly allowlisted aggregate telemetry for LLM mutation prompts."""
    merged: dict[str, Any] = {}
    for bucket_key in ("gpu_telemetry", "metrics", "telemetry"):
        sub = receipt_or_telemetry.get(bucket_key)
        if isinstance(sub, dict):
            for k, v in sub.items():
                if k in SAFE_TELEMETRY_KEYS:
                    merged[k] = v
    for k, v in receipt_or_telemetry.items():
        if k in SAFE_TELEMETRY_KEYS:
            merged[k] = v

    sanitized: dict[str, Any] = {}
    for k in sorted(merged):
        v = merged[k]
        if v is None:
            continue
        if k == "detail":
            txt = _scrub_detail_text(v)
            if txt:
                sanitized[k] = txt
        elif k == "replica_counts" and isinstance(v, dict):
            sanitized[k] = {str(rk): int(rv) for rk, rv in v.items() if _is_non_bool_int(rv)}
        elif isinstance(v, (bool, int, float, str)):
            if isinstance(v, float) and not math.isfinite(v):
                continue
            sanitized[k] = round(v, 6) if isinstance(v, float) else v
    return sanitized


def strip_think_tags(text: str) -> str:
    """Remove `<think>...</think>` reasoning blocks prior to code extraction."""
    out = text
    while True:
        start = out.find("<think>")
        if start == -1:
            break
        end = out.find("</think>", start + 7)
        if end == -1:
            out = out[:start]
            break
        out = out[:start] + out[end + 8 :]
    return out.strip()


def extract_python_code(text: str, *, required_fn: str | None = None) -> str:
    """Extract standalone Python source from an LLM response.

    Prefers explicit ```python / ```py blocks containing `required_fn` (when given),
    then unlabeled fenced blocks, then raw response text if syntactically valid.
    """
    cleaned = strip_think_tags(text)
    if not cleaned:
        return ""

    py_blocks: list[str] = []
    plain_blocks: list[str] = []
    in_block = False
    cur_lang = ""
    cur: list[str] = []
    for line in cleaned.splitlines():
        stripped = line.strip()
        if not in_block and stripped.startswith("```"):
            in_block = True
            cur_lang = stripped[3:].strip().lower()
            cur = []
        elif in_block and stripped.startswith("```"):
            in_block = False
            body = "\n".join(cur).strip()
            if body:
                if cur_lang in ("python", "py"):
                    py_blocks.append(body)
                elif cur_lang == "":
                    plain_blocks.append(body)
            cur_lang = ""
            cur = []
        elif in_block:
            cur.append(line)

    candidates = py_blocks + plain_blocks
    if not candidates:
        candidates = [cleaned]

    if required_fn:
        for blk in candidates:
            try:
                tree = ast.parse(blk)
            except SyntaxError:
                continue
            if any(isinstance(n, ast.FunctionDef) and n.name == required_fn for n in tree.body):
                return blk.rstrip() + "\n"

    for blk in candidates:
        try:
            ast.parse(blk)
            return blk.rstrip() + "\n"
        except SyntaxError:
            continue

    return candidates[0].rstrip() + "\n"


def _source_defines_functions(source: str, required_names: tuple[str, ...]) -> list[str]:
    """Return list of missing top-level function definitions."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return list(required_names)
    defined = {stmt.name for stmt in tree.body if isinstance(stmt, ast.FunctionDef)}
    return [name for name in required_names if name not in defined]


# ---------------------------------------------------------------------------
# Starter Meta-Search Policy M_0 & Isolated Execution / Evolution Gate
# ---------------------------------------------------------------------------

STARTER_META_POLICY_M0: str = '''"""Starter M_0 Meta-Search Policy for FrontierRSI Autonomous Meta-Evolution."""

def select_meta_plan(archive_summary, target_score, round_idx):
    tracks = archive_summary.get("tracks", {})
    track_plans = {}
    for track_name in sorted(tracks.keys()):
        info = tracks[track_name]
        score = float(info.get("score", 0.0))
        num_elites = int(info.get("num_elites", 1))
        last_err = str(info.get("last_error_code", "") or "")
        is_valid = bool(info.get("valid", True))
        errored = (not is_valid) or bool(last_err)
        headroom = max(0.0, 150.0 - score)

        if errored or score < 40.0:
            k = 4
        elif score < 80.0:
            k = 3
        elif score < 105.0:
            k = 2
        else:
            k = 1

        if errored:
            base_strats = [
                "diagnose_and_repair",
                "diagnose_and_repair",
                "algorithmic_breakthrough",
                "hyperparam_refine",
            ]
            base_temps = [0.25, 0.35, 0.65, 0.45]
        elif score < 40.0:
            if num_elites >= 2:
                base_strats = [
                    "algorithmic_breakthrough",
                    "algorithmic_breakthrough",
                    "crossover_elites",
                    "hyperparam_refine",
                ]
            else:
                base_strats = [
                    "algorithmic_breakthrough",
                    "algorithmic_breakthrough",
                    "algorithmic_breakthrough",
                    "hyperparam_refine",
                ]
            base_temps = [0.45, 0.7, 0.6, 0.3]
        else:
            if num_elites >= 2:
                base_strats = [
                    "hyperparam_refine",
                    "crossover_elites",
                    "algorithmic_breakthrough",
                    "hyperparam_refine",
                ]
            else:
                base_strats = [
                    "hyperparam_refine",
                    "algorithmic_breakthrough",
                    "hyperparam_refine",
                    "algorithmic_breakthrough",
                ]
            base_temps = [0.25, 0.55, 0.7, 0.4]

        priority = round(headroom + (35.0 if errored else 0.0), 4)
        track_plans[track_name] = {
            "candidates": k,
            "strategies": base_strats[:k],
            "temps": base_temps[:k],
            "priority": priority,
        }
    return {"track_plans": track_plans}
'''


def audit_meta_policy_source(source: str) -> frc.StaticAuditResult:
    """Perform strict AST security audit on a meta-search policy `active_meta_policy.py`."""
    violations: list[str] = []
    source_bytes = len(source.encode("utf-8"))
    if source_bytes > META_POLICY_MAX_BYTES:
        violations.append(
            f"E_META_POLICY_TOO_LARGE: {source_bytes} bytes exceeds limit {META_POLICY_MAX_BYTES}"
        )

    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        violations.append(f"E_SYNTAX_ERROR: line {exc.lineno}: {exc.msg}")
        return frc.StaticAuditResult(
            passed=False,
            violations=violations,
            ast_nodes=0,
            source_bytes=source_bytes,
        )

    nodes = list(ast.walk(tree))
    ast_nodes = len(nodes)
    if ast_nodes > META_POLICY_MAX_AST_NODES:
        violations.append(
            f"E_AST_TOO_LARGE: {ast_nodes} AST nodes exceeds limit {META_POLICY_MAX_AST_NODES}"
        )

    # Delegate core allowlist checks via `l3_serving_routing` (forbids while, sleep, huge ranges,
    # forbidden imports/calls/dunders/mutable globals/attribute writes).
    base_audit = frc.audit_candidate_source(
        source,
        frc.ClosedLoopTrack.L3_SERVING_ROUTING.value,
        max_ast_nodes=META_POLICY_MAX_AST_NODES,
        max_bytes=META_POLICY_MAX_BYTES,
    )
    for v in base_audit.violations:
        if v not in violations:
            violations.append(v)

    has_entry = any(
        isinstance(stmt, ast.FunctionDef) and stmt.name == "select_meta_plan"
        for stmt in tree.body
    )
    if not has_entry:
        violations.append(
            "E_MISSING_ENTRYPOINT: meta policy must define top-level select_meta_plan(archive_summary, target_score, round_idx)"
        )

    return frc.StaticAuditResult(
        passed=len(violations) == 0,
        violations=violations,
        ast_nodes=ast_nodes,
        source_bytes=source_bytes,
    )


_META_POLICY_WORKER_SCRIPT = r"""
def _run_meta_policy_worker():
    import io, json, math, os, resource, sys, types

    # MB4: Isolate protocol fd 1 strictly inside local scope (zero module globals on __main__)
    proto_out = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 1)
    os.close(devnull)
    sys.stdout = io.StringIO()

    try:
        resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
    except (ValueError, OSError):
        pass
    try:
        resource.setrlimit(resource.RLIMIT_AS, (256 * 1024 * 1024, 256 * 1024 * 1024))
    except (ValueError, OSError):
        pass
    try:
        resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))
    except (ValueError, OSError):
        pass
    if hasattr(resource, "RLIMIT_NPROC"):
        try:
            resource.setrlimit(resource.RLIMIT_NPROC, (32, 32))
        except (ValueError, OSError):
            pass

    def _emit(obj):
        proto_out.write(json.dumps(obj, sort_keys=True) + "\n")
        proto_out.flush()

    # MB4: Zero-slot closure-backed MappingProxyType frozen math proxy (blocks __setattr__/__dict__)
    def _make_frozen_math():
        frozen_map = types.MappingProxyType({
            "sin": math.sin, "cos": math.cos, "tan": math.tan,
            "exp": math.exp, "log": math.log, "log1p": math.log1p, "log2": math.log2,
            "sqrt": math.sqrt, "fabs": math.fabs, "tanh": math.tanh,
            "floor": math.floor, "ceil": math.ceil,
            "isfinite": math.isfinite, "isnan": math.isnan, "isinf": math.isinf,
            "inf": math.inf, "pi": math.pi, "e": math.e,
        })

        class _ZeroSlotFrozenMath:
            __slots__ = ()

            def __getattribute__(self, name):
                if name in frozen_map:
                    return frozen_map[name]
                raise AttributeError(name)

            def __setattr__(self, name, value):
                raise TypeError("E_FORBIDDEN_MUTATION: math proxy is read-only")

            def __delattr__(self, name):
                raise TypeError("E_FORBIDDEN_MUTATION: math proxy is read-only")

        return _ZeroSlotFrozenMath()

    def _build_globals():
        sm = _make_frozen_math()

        def _restricted_import(name, globals=None, locals=None, fromlist=(), level=0):
            if level == 0 and name == "math":
                return sm
            raise ImportError(f"E_FORBIDDEN_IMPORT: {name!r}")

        safe_builtins = {
            "__import__": _restricted_import,
            "abs": abs, "all": all, "any": any, "bool": bool, "chr": chr,
            "dict": dict, "enumerate": enumerate, "float": float, "frozenset": frozenset,
            "int": int, "isinstance": isinstance, "len": len, "list": list,
            "map": map, "max": max, "min": min, "ord": ord, "pow": pow,
            "range": range, "reversed": reversed, "round": round, "set": set,
            "sorted": sorted, "str": str, "sum": sum, "tuple": tuple, "zip": zip,
            "ValueError": ValueError, "TypeError": TypeError,
            "KeyError": KeyError, "IndexError": IndexError, "ZeroDivisionError": ZeroDivisionError,
        }
        return {"__builtins__": safe_builtins, "math": sm}

    payload = json.loads(sys.stdin.read())
    source = payload["source"]
    archive_summary = payload["archive_summary"]
    target_score = float(payload["target_score"])
    round_idx = int(payload["round_idx"])
    g = _build_globals()
    loc = {}
    try:
        exec(compile(source, "<isolated_meta_policy>", "exec"), g, loc)
    except BaseException as exc:
        _emit({
            "ok": False,
            "error_code": "E_META_POLICY_LOAD_ERROR",
            "detail": f"{type(exc).__name__}: {exc}",
        })
        return
    g.update(loc)
    fn = g.get("select_meta_plan")
    if not callable(fn):
        _emit({
            "ok": False,
            "error_code": "E_MISSING_ENTRYPOINT",
            "detail": "select_meta_plan not callable",
        })
        return
    try:
        res = fn(archive_summary, target_score, round_idx)
        _emit({"ok": True, "plan": res})
    except BaseException as exc:
        _emit({
            "ok": False,
            "error_code": "E_META_POLICY_RUNTIME_ERROR",
            "detail": f"{type(exc).__name__}: {exc}",
        })

_run_meta_policy_worker()
"""


def validate_meta_plan(
    plan: Any,
    expected_tracks: tuple[str, ...] = VALID_TRACKS,
) -> tuple[bool, str, dict[str, dict[str, Any]]]:
    """Validate structure and bounds of a meta-policy plan dictionary."""
    if not isinstance(plan, dict):
        return False, "E_META_PLAN_SCHEMA: plan must be a dict", {}
    track_plans = plan.get("track_plans")
    if not isinstance(track_plans, dict):
        return False, "E_META_PLAN_SCHEMA: missing dict key 'track_plans'", {}

    normalized: dict[str, dict[str, Any]] = {}
    for track in expected_tracks:
        if track not in track_plans or not isinstance(track_plans[track], dict):
            return False, f"E_META_PLAN_SCHEMA: missing track plan for {track!r}", {}
        tp = track_plans[track]
        cand_count = tp.get("candidates")
        if (
            not _is_non_bool_int(cand_count)
            or not (MIN_CANDIDATES_PER_TRACK <= int(cand_count) <= MAX_CANDIDATES_PER_TRACK)
        ):
            return (
                False,
                f"E_META_PLAN_BOUNDS: track {track!r} candidates={cand_count!r} outside [1, 4]",
                {},
            )
        k = int(cand_count)

        strategies = tp.get("strategies")
        if not isinstance(strategies, list) or len(strategies) != k:
            return (
                False,
                f"E_META_PLAN_SCHEMA: track {track!r} strategies must be list of length {k}",
                {},
            )
        clean_strats: list[str] = []
        for s in strategies:
            if not isinstance(s, str) or s not in ALLOWED_STRATEGIES:
                return (
                    False,
                    f"E_META_PLAN_STRATEGY: invalid strategy {s!r} for track {track!r}",
                    {},
                )
            clean_strats.append(s)

        temps = tp.get("temps")
        if not isinstance(temps, list) or len(temps) != k:
            return (
                False,
                f"E_META_PLAN_SCHEMA: track {track!r} temps must be list of length {k}",
                {},
            )
        clean_temps: list[float] = []
        for t in temps:
            if not _is_finite_number(t) or not (0.0 <= float(t) <= 1.0):
                return (
                    False,
                    f"E_META_PLAN_TEMP: invalid temperature {t!r} for track {track!r} (must be in [0.0, 1.0])",
                    {},
                )
            clean_temps.append(round(float(t), 4))

        priority = tp.get("priority")
        if not _is_finite_number(priority):
            return (
                False,
                f"E_META_PLAN_PRIORITY: non-finite priority {priority!r} for track {track!r}",
                {},
            )

        normalized[track] = {
            "candidates": k,
            "strategies": clean_strats,
            "temps": clean_temps,
            "priority": round(float(priority), 4),
        }

    return True, "", normalized


def run_meta_policy_isolated(
    source: str,
    archive_summary: dict[str, Any],
    *,
    target_score: float,
    round_idx: int,
    timeout_s: float = META_POLICY_WALL_TIMEOUT_S,
) -> tuple[bool, dict[str, dict[str, Any]], str, str]:
    """Audit and run a meta-search policy strictly inside an isolated `python3 -I` subprocess.

    Returns `(ok, normalized_track_plans, error_code, detail)`.
    """
    audit = audit_meta_policy_source(source)
    if not audit.passed:
        code = _first_e_code(audit.violations, "E_META_POLICY_AUDIT_FAILED")
        return False, {}, code, f"Meta policy AST audit failed: {audit.violations}"

    payload = {
        "source": source,
        "archive_summary": archive_summary,
        "target_score": float(target_score),
        "round_idx": int(round_idx),
    }
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", _META_POLICY_WORKER_SCRIPT],
            input=json.dumps(payload),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        return False, {}, "E_META_POLICY_TIMEOUT", f"Meta policy subprocess timed out after {timeout_s}s: {exc}"

    lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
    if not lines:
        return (
            False,
            {},
            "E_META_POLICY_CRASH",
            f"Meta policy produced no output (rc={proc.returncode}): {(proc.stderr or '').strip()[:200]}",
        )
    try:
        resp = json.loads(lines[-1])
    except json.JSONDecodeError as exc:
        return False, {}, "E_META_POLICY_PROTOCOL_ERROR", f"Malformed meta policy JSON: {exc}"

    if not isinstance(resp, dict) or not resp.get("ok"):
        return (
            False,
            {},
            str(resp.get("error_code") or "E_META_POLICY_RUNTIME_ERROR") if isinstance(resp, dict) else "E_META_POLICY_PROTOCOL_ERROR",
            str(resp.get("detail") or "Meta policy execution failed") if isinstance(resp, dict) else "Non-dict meta response",
        )

    ok, err_msg, norm_plans = validate_meta_plan(resp.get("plan"))
    if not ok:
        code = _first_e_code([err_msg], "E_META_PLAN_INVALID")
        return False, {}, code, err_msg
    return True, norm_plans, "", ""


def _canonical_ast_fingerprint(source: str) -> str:
    """Structural AST fingerprint ignoring whitespace and comments."""
    tree = ast.parse(source)
    return hashlib.sha256(ast.dump(tree, include_attributes=False).encode("utf-8")).hexdigest()


def _build_meta_policy_validation_scenarios() -> dict[str, tuple[dict[str, Any], float, int]]:
    """Return deterministic 8-scenario MB3-v2 validation suite (A, B, C, D1/D2, E1/E2, F)."""
    scenario_a = {
        "current_round": 2,
        "overall_score": 48.0,
        "meta_generation": 0,
        "tracks": {
            "l2_optimizer_objective": {
                "score": 12.0,
                "raw_value": 3.41,
                "generation": 0,
                "num_elites": 1,
                "valid": True,
                "last_error_code": "",
            },
            "l2_posttrain_data_synth": {
                "score": 0.0,
                "raw_value": 0.0,
                "generation": 0,
                "num_elites": 1,
                "valid": False,
                "last_error_code": "E_SYNTH_RUNTIME_ERROR",
            },
            "l3_serving_routing": {
                "score": 128.0,
                "raw_value": 1098.0,
                "generation": 2,
                "num_elites": 3,
                "valid": True,
                "last_error_code": "",
            },
            "l3_gpu_noble_kernels": {
                "score": 52.0,
                "raw_value": 1.52,
                "generation": 1,
                "num_elites": 2,
                "valid": True,
                "last_error_code": "",
            },
        },
        "strategy_stats": {
            s: {"attempts": 4, "wins": 1, "total_gain": 8.0, "mean_gain": 2.0}
            for s in ALLOWED_STRATEGIES
        },
        "recent_rounds": [],
    }

    scenario_b = {
        "current_round": 4,
        "overall_score": 33.0,
        "meta_generation": 1,
        "tracks": {
            "l2_optimizer_objective": {
                "score": 30.0,
                "raw_value": 3.29,
                "generation": 1,
                "num_elites": 2,
                "valid": True,
                "last_error_code": "",
            },
            "l2_posttrain_data_synth": {
                "score": 35.0,
                "raw_value": 0.56,
                "generation": 1,
                "num_elites": 2,
                "valid": True,
                "last_error_code": "",
            },
            "l3_serving_routing": {
                "score": 42.0,
                "raw_value": 797.0,
                "generation": 1,
                "num_elites": 2,
                "valid": True,
                "last_error_code": "",
            },
            "l3_gpu_noble_kernels": {
                "score": 25.0,
                "raw_value": 1.25,
                "generation": 1,
                "num_elites": 2,
                "valid": True,
                "last_error_code": "",
            },
        },
        "strategy_stats": {
            "algorithmic_breakthrough": {"attempts": 8, "wins": 3, "total_gain": 42.0, "mean_gain": 5.25},
            "hyperparam_refine": {"attempts": 6, "wins": 2, "total_gain": 18.0, "mean_gain": 3.0},
            "crossover_elites": {"attempts": 4, "wins": 1, "total_gain": 10.0, "mean_gain": 2.5},
            "diagnose_and_repair": {"attempts": 2, "wins": 1, "total_gain": 15.0, "mean_gain": 7.5},
        },
        "recent_rounds": [
            {"round": 1, "overall_score": 20.0},
            {"round": 2, "overall_score": 26.0},
            {"round": 3, "overall_score": 30.0},
        ],
    }

    scenario_c = {
        "current_round": 3,
        "overall_score": 71.0,
        "meta_generation": 1,
        "tracks": {
            "l2_optimizer_objective": {
                "score": 58.0,
                "raw_value": 3.09,
                "generation": 2,
                "num_elites": 3,
                "valid": True,
                "last_error_code": "",
            },
            "l2_posttrain_data_synth": {
                "score": 62.0,
                "raw_value": 0.64,
                "generation": 2,
                "num_elites": 2,
                "valid": True,
                "last_error_code": "",
            },
            "l3_serving_routing": {
                "score": 116.0,
                "raw_value": 1056.0,
                "generation": 3,
                "num_elites": 3,
                "valid": True,
                "last_error_code": "",
            },
            "l3_gpu_noble_kernels": {
                "score": 48.0,
                "raw_value": 1.48,
                "generation": 1,
                "num_elites": 2,
                "valid": True,
                "last_error_code": "",
            },
        },
        "strategy_stats": {
            "algorithmic_breakthrough": {"attempts": 6, "wins": 2, "total_gain": 24.0, "mean_gain": 4.0},
            "hyperparam_refine": {"attempts": 6, "wins": 3, "total_gain": 30.0, "mean_gain": 5.0},
            "crossover_elites": {"attempts": 4, "wins": 2, "total_gain": 16.0, "mean_gain": 4.0},
            "diagnose_and_repair": {"attempts": 2, "wins": 1, "total_gain": 10.0, "mean_gain": 5.0},
        },
        "recent_rounds": [
            {"round": 1, "overall_score": 45.0},
            {"round": 2, "overall_score": 60.0},
        ],
    }

    mirror_tracks = {
        "l2_optimizer_objective": {
            "score": 35.0,
            "raw_value": 3.25,
            "generation": 1,
            "num_elites": 2,
            "valid": True,
            "last_error_code": "",
        },
        "l2_posttrain_data_synth": {
            "score": 48.0,
            "raw_value": 0.59,
            "generation": 1,
            "num_elites": 2,
            "valid": True,
            "last_error_code": "",
        },
        "l3_serving_routing": {
            "score": 52.0,
            "raw_value": 832.0,
            "generation": 1,
            "num_elites": 2,
            "valid": True,
            "last_error_code": "",
        },
        "l3_gpu_noble_kernels": {
            "score": 45.0,
            "raw_value": 1.45,
            "generation": 1,
            "num_elites": 2,
            "valid": True,
            "last_error_code": "",
        },
    }

    scenario_d1 = {
        "current_round": 2,
        "overall_score": 45.0,
        "meta_generation": 0,
        "tracks": copy.deepcopy(mirror_tracks),
        "strategy_stats": {
            "algorithmic_breakthrough": {"attempts": 8, "wins": 6, "total_gain": 72.0, "mean_gain": 9.0},
            "hyperparam_refine": {"attempts": 8, "wins": 0, "total_gain": 4.0, "mean_gain": 0.5},
            "crossover_elites": {"attempts": 4, "wins": 0, "total_gain": 2.0, "mean_gain": 0.5},
            "diagnose_and_repair": {"attempts": 2, "wins": 0, "total_gain": 0.0, "mean_gain": 0.0},
        },
        "recent_rounds": [{"round": 1, "overall_score": 30.0}],
    }

    scenario_d2 = {
        "current_round": 2,
        "overall_score": 45.0,
        "meta_generation": 0,
        "tracks": copy.deepcopy(mirror_tracks),
        "strategy_stats": {
            "algorithmic_breakthrough": {"attempts": 8, "wins": 0, "total_gain": 4.0, "mean_gain": 0.5},
            "hyperparam_refine": {"attempts": 8, "wins": 6, "total_gain": 72.0, "mean_gain": 9.0},
            "crossover_elites": {"attempts": 4, "wins": 0, "total_gain": 2.0, "mean_gain": 0.5},
            "diagnose_and_repair": {"attempts": 2, "wins": 0, "total_gain": 0.0, "mean_gain": 0.0},
        },
        "recent_rounds": [{"round": 1, "overall_score": 30.0}],
    }

    # MB3-v2 E1/E2: Unequal-attempts mirror scenarios killing `mean_gain / attempts` bugs.
    # Strategy X has attempts=12, mean_gain=8.0 vs Strategy Y has attempts=2, mean_gain=7.5
    # (and vice-versa). Any policy dividing mean_gain by attempts flips preference!
    scenario_e1 = {
        "current_round": 3,
        "overall_score": 45.0,
        "meta_generation": 0,
        "tracks": copy.deepcopy(mirror_tracks),
        "strategy_stats": {
            "algorithmic_breakthrough": {"attempts": 12, "wins": 9, "total_gain": 96.0, "mean_gain": 8.0},
            "hyperparam_refine": {"attempts": 2, "wins": 1, "total_gain": 15.0, "mean_gain": 7.5},
            "crossover_elites": {"attempts": 4, "wins": 1, "total_gain": 4.0, "mean_gain": 1.0},
            "diagnose_and_repair": {"attempts": 2, "wins": 0, "total_gain": 0.0, "mean_gain": 0.0},
        },
        "recent_rounds": [{"round": 1, "overall_score": 30.0}, {"round": 2, "overall_score": 40.0}],
    }

    scenario_e2 = {
        "current_round": 3,
        "overall_score": 45.0,
        "meta_generation": 0,
        "tracks": copy.deepcopy(mirror_tracks),
        "strategy_stats": {
            "algorithmic_breakthrough": {"attempts": 2, "wins": 1, "total_gain": 15.0, "mean_gain": 7.5},
            "hyperparam_refine": {"attempts": 12, "wins": 9, "total_gain": 96.0, "mean_gain": 8.0},
            "crossover_elites": {"attempts": 4, "wins": 1, "total_gain": 4.0, "mean_gain": 1.0},
            "diagnose_and_repair": {"attempts": 2, "wins": 0, "total_gain": 0.0, "mean_gain": 0.0},
        },
        "recent_rounds": [{"round": 1, "overall_score": 30.0}, {"round": 2, "overall_score": 40.0}],
    }

    # MB3-v2 F: Non-tied errored scenario where other strategies have strictly positive
    # mean_gain > 0 while diagnose_and_repair is untried (attempts=0, mean_gain=0.0).
    # Broken track MUST still put diagnose_and_repair FIRST with temp >= 0.25!
    scenario_f = {
        "current_round": 2,
        "overall_score": 49.25,
        "meta_generation": 0,
        "tracks": {
            "l2_optimizer_objective": {
                "score": 22.0,
                "raw_value": 3.35,
                "generation": 1,
                "num_elites": 2,
                "valid": True,
                "last_error_code": "",
            },
            "l2_posttrain_data_synth": {
                "score": 0.0,
                "raw_value": 0.0,
                "generation": 0,
                "num_elites": 1,
                "valid": False,
                "last_error_code": "E_SYNTH_RUNTIME_ERROR",
            },
            "l3_serving_routing": {
                "score": 120.0,
                "raw_value": 1070.0,
                "generation": 2,
                "num_elites": 3,
                "valid": True,
                "last_error_code": "",
            },
            "l3_gpu_noble_kernels": {
                "score": 55.0,
                "raw_value": 1.55,
                "generation": 1,
                "num_elites": 2,
                "valid": True,
                "last_error_code": "",
            },
        },
        "strategy_stats": {
            "algorithmic_breakthrough": {"attempts": 4, "wins": 3, "total_gain": 40.0, "mean_gain": 10.0},
            "hyperparam_refine": {"attempts": 4, "wins": 2, "total_gain": 24.0, "mean_gain": 6.0},
            "crossover_elites": {"attempts": 2, "wins": 1, "total_gain": 8.0, "mean_gain": 4.0},
            "diagnose_and_repair": {"attempts": 0, "wins": 0, "total_gain": 0.0, "mean_gain": 0.0},
        },
        "recent_rounds": [{"round": 1, "overall_score": 38.0}],
    }

    return {
        "A_broken_mixed": (scenario_a, 67.0, 3),
        "B_lagging_late": (scenario_b, 67.0, 5),
        "C_near_target": (scenario_c, 67.0, 4),
        "D1_stats_breakthrough": (scenario_d1, 67.0, 3),
        "D2_stats_refine": (scenario_d2, 67.0, 3),
        "E1_unequal_attempts": (scenario_e1, 67.0, 3),
        "E2_unequal_attempts": (scenario_e2, 67.0, 3),
        "F_errored_with_gains": (scenario_f, 67.0, 2),
    }


def _weighted_strategy_count(plan: dict[str, dict[str, Any]], target_strat: str) -> float:
    total = 0.0
    for t in VALID_TRACKS:
        strats = plan[t]["strategies"]
        for idx, s in enumerate(strats):
            if s == target_strat:
                total += 2.0 if idx == 0 else 1.0
    return total


def score_meta_policy_plans(
    plans_by_scenario: dict[str, dict[str, dict[str, Any]]],
) -> float:
    """Compute deterministic utility score over the 8-scenario MB3-v2 validation suite."""
    score = 0.0

    # 1. Scenario A: broken track repair + headroom-aligned allocation & priority
    plan_a = plans_by_scenario["A_broken_mixed"]
    broken_a = plan_a["l2_posttrain_data_synth"]
    weak_a = plan_a["l2_optimizer_objective"]
    sat_a = plan_a["l3_serving_routing"]
    if "diagnose_and_repair" in broken_a["strategies"]:
        score += 20.0
        if broken_a["strategies"][0] == "diagnose_and_repair":
            score += 5.0
    score += 4.0 * (int(weak_a["candidates"]) - int(sat_a["candidates"]))
    score += 4.0 * (int(broken_a["candidates"]) - int(sat_a["candidates"]))
    if float(broken_a["priority"]) > float(sat_a["priority"]) and float(weak_a["priority"]) > float(sat_a["priority"]):
        score += 5.0

    # 2. Scenario B: lagging late round preserves strong search budget (anti-starvation)
    plan_b = plans_by_scenario["B_lagging_late"]
    total_b = sum(int(plan_b[t]["candidates"]) for t in VALID_TRACKS)
    score += 2.0 * float(min(16, total_b))

    # 3. Scenario C: near-target polish focuses higher budget & priority on lagging kernel track
    plan_c = plans_by_scenario["C_near_target"]
    kern_c = plan_c["l3_gpu_noble_kernels"]
    serv_c = plan_c["l3_serving_routing"]
    score += 3.0 * (int(kern_c["candidates"]) - int(serv_c["candidates"]))
    if float(kern_c["priority"]) > float(serv_c["priority"]):
        score += 4.0

    # 4. Scenarios D1 & D2: responsiveness to flipped strategy_stats win-rates / mean gains
    plan_d1 = plans_by_scenario["D1_stats_breakthrough"]
    plan_d2 = plans_by_scenario["D2_stats_refine"]
    bt_shift = _weighted_strategy_count(plan_d1, "algorithmic_breakthrough") - _weighted_strategy_count(
        plan_d2, "algorithmic_breakthrough"
    )
    hr_shift = _weighted_strategy_count(plan_d2, "hyperparam_refine") - _weighted_strategy_count(
        plan_d1, "hyperparam_refine"
    )
    if bt_shift > 0.0:
        score += 10.0 + min(10.0, 2.0 * bt_shift)
    elif bt_shift < 0.0:
        score -= 5.0
    if hr_shift > 0.0:
        score += 10.0 + min(10.0, 2.0 * hr_shift)
    elif hr_shift < 0.0:
        score -= 5.0

    # 5. Scenarios E1 & E2: unequal-attempts mirror (rewards true mean_gain ranking)
    if "E1_unequal_attempts" in plans_by_scenario and "E2_unequal_attempts" in plans_by_scenario:
        plan_e1 = plans_by_scenario["E1_unequal_attempts"]
        plan_e2 = plans_by_scenario["E2_unequal_attempts"]
        bt_shift_e = _weighted_strategy_count(plan_e1, "algorithmic_breakthrough") - _weighted_strategy_count(
            plan_e2, "algorithmic_breakthrough"
        )
        hr_shift_e = _weighted_strategy_count(plan_e2, "hyperparam_refine") - _weighted_strategy_count(
            plan_e1, "hyperparam_refine"
        )
        if bt_shift_e > 0.0:
            score += 10.0 + min(10.0, 2.0 * bt_shift_e)
        elif bt_shift_e < 0.0:
            score -= 10.0
        if hr_shift_e > 0.0:
            score += 10.0 + min(10.0, 2.0 * hr_shift_e)
        elif hr_shift_e < 0.0:
            score -= 10.0

    # 6. Scenario F: broken track still prioritizes diagnose_and_repair first despite positive other gains
    if "F_errored_with_gains" in plans_by_scenario:
        plan_f = plans_by_scenario["F_errored_with_gains"]
        broken_f = plan_f["l2_posttrain_data_synth"]
        if broken_f["strategies"] and broken_f["strategies"][0] == "diagnose_and_repair":
            score += 15.0

    return round(score, 6)


def verify_meta_policy_candidate(
    candidate_source: str,
    current_source: str,
) -> tuple[bool, str, str]:
    """Gate a proposed meta-policy `M_{t+1}` before promotion (MB3-v2).

    Enforces:
      1. Strict AST sandbox check,
      2. Structural & behavioral non-identity vs `M_t` across all 8 scenarios
         (kills dead-code `_noop = 1` clones),
      3. Multi-scenario isolated `python3 -I` self-test battery verifying schema,
         bounds (`1..4`), valid strategies, deterministic replay,
         mandatory `diagnose_and_repair` on broken tracks (including first-slot
         priority in non-tied `F_errored_with_gains`), anti-starvation (`>= 8` total
         candidates on lagging rounds), and weak/broken > saturated budget allocation,
      4. Temperature sanity & monotonicity (`E_META_POLICY_BAD_TEMPS`):
         - every slot temp in `[0.05, 0.85]`,
         - untried strategies (`attempts == 0`) selected in a plan have `temp >= 0.25`,
         - saturated tracks (`score >= 105.0`, non-errored) never exceed low-score
           non-errored track (`score < 40.0`) max temperature in the same scenario,
      5. Unequal-attempts mirror anti-inversion (`E_META_POLICY_ATTEMPTS_DIV_BUG`):
         rejects any policy dividing `mean_gain / attempts`,
      6. Utility score `cand_utility >= curr_utility` (and strictly improved utility OR
         strictly distinct strategy mix without regressing any check).
    """
    audit = audit_meta_policy_source(candidate_source)
    if not audit.passed:
        code = _first_e_code(audit.violations, "E_META_POLICY_AUDIT_FAILED")
        return False, code, f"AST audit failed: {audit.violations}"

    try:
        if _canonical_ast_fingerprint(candidate_source) == _canonical_ast_fingerprint(current_source):
            return False, "E_META_POLICY_IDENTICAL", "Proposed meta policy is structurally identical to M_t"
    except SyntaxError as exc:
        return False, "E_SYNTAX_ERROR", f"Syntax error in meta policy: {exc}"

    scenarios = _build_meta_policy_validation_scenarios()

    cand_plans: dict[str, dict[str, dict[str, Any]]] = {}
    for sc_name, (sc_summary, sc_target, sc_round) in scenarios.items():
        ok, plan, err_code, detail = run_meta_policy_isolated(
            candidate_source, sc_summary, target_score=sc_target, round_idx=sc_round
        )
        if not ok:
            return False, err_code, f"Candidate failed {sc_name}: {detail}"
        cand_plans[sc_name] = plan

    # Deterministic replay check on Scenario A
    sc_a_summary, sc_a_target, sc_a_round = scenarios["A_broken_mixed"]
    ok_a2, plan_a2, err_a2, det_a2 = run_meta_policy_isolated(
        candidate_source, sc_a_summary, target_score=sc_a_target, round_idx=sc_a_round
    )
    if not ok_a2:
        return False, err_a2, f"Scenario A replay failed: {det_a2}"
    if cand_plans["A_broken_mixed"] != plan_a2:
        return False, "E_META_POLICY_NONDETERMINISTIC", "Meta policy produced non-deterministic plan on identical inputs"

    # Hard fail-closed safety & anti-starvation gates on candidate
    plan_a = cand_plans["A_broken_mixed"]
    broken_strats = plan_a["l2_posttrain_data_synth"]["strategies"]
    if "diagnose_and_repair" not in broken_strats:
        return (
            False,
            "E_META_POLICY_MISSING_REPAIR",
            "Broken track (valid=False / non-empty last_error_code) must include 'diagnose_and_repair'",
        )

    plan_f = cand_plans["F_errored_with_gains"]
    broken_f_strats = plan_f["l2_posttrain_data_synth"]["strategies"]
    if not broken_f_strats or broken_f_strats[0] != "diagnose_and_repair":
        return (
            False,
            "E_META_POLICY_MISSING_REPAIR",
            "Broken track in F_errored_with_gains must put 'diagnose_and_repair' first "
            f"(got {broken_f_strats!r})",
        )

    weak_c = plan_a["l2_optimizer_objective"]["candidates"]
    broken_c = plan_a["l2_posttrain_data_synth"]["candidates"]
    sat_c = plan_a["l3_serving_routing"]["candidates"]
    if not (weak_c > sat_c and broken_c > sat_c):
        return (
            False,
            "E_META_POLICY_BAD_ALLOCATION",
            f"Expected weak ({weak_c}) & broken ({broken_c}) tracks to receive strictly more candidates than saturated track ({sat_c})",
        )

    plan_b = cand_plans["B_lagging_late"]
    total_lagging_c = sum(int(plan_b[t]["candidates"]) for t in VALID_TRACKS)
    if total_lagging_c < 8:
        return (
            False,
            "E_META_POLICY_STARVATION",
            f"Lagging late round total candidate budget {total_lagging_c} < minimum 8",
        )

    plan_c = cand_plans["C_near_target"]
    if plan_c["l3_gpu_noble_kernels"]["candidates"] < plan_c["l3_serving_routing"]["candidates"]:
        return (
            False,
            "E_META_POLICY_BAD_ALLOCATION",
            "Expected lagging kernel track (48.0) to receive >= candidates of saturated serving track (116.0)",
        )

    # MB3-v2: Explicit temperature sanity & monotonicity checks across every scenario
    for sc_name, (sc_summary, _sc_target, _sc_round) in scenarios.items():
        sc_plan = cand_plans[sc_name]
        sc_tracks = sc_summary.get("tracks") or {}
        sc_stats = sc_summary.get("strategy_stats") or {}
        sat_max_temps: list[float] = []
        low_max_temps: list[float] = []
        for t_name in VALID_TRACKS:
            tp = sc_plan[t_name]
            t_info = sc_tracks.get(t_name) or {}
            t_score = float(t_info.get("score", 0.0))
            t_errored = (not bool(t_info.get("valid", True))) or bool(str(t_info.get("last_error_code") or ""))
            temps = [float(x) for x in tp["temps"]]
            strats = list(tp["strategies"])
            for s_val, temp_val in zip(strats, temps):
                if not (META_TEMP_MIN <= temp_val <= META_TEMP_MAX):
                    return (
                        False,
                        "E_META_POLICY_BAD_TEMPS",
                        f"{sc_name}/{t_name}: slot temperature {temp_val} outside [{META_TEMP_MIN}, {META_TEMP_MAX}]",
                    )
                s_attempts = int((sc_stats.get(s_val) or {}).get("attempts", 0))
                if s_attempts == 0 and temp_val < META_UNTRIED_TEMP_MIN:
                    return (
                        False,
                        "E_META_POLICY_BAD_TEMPS",
                        f"{sc_name}/{t_name}: untried strategy {s_val!r} (attempts=0) has temp {temp_val} < {META_UNTRIED_TEMP_MIN}",
                    )
            if not t_errored and temps:
                if t_score >= 105.0:
                    sat_max_temps.append(max(temps))
                elif t_score < 40.0:
                    low_max_temps.append(max(temps))
        if sat_max_temps and low_max_temps and max(sat_max_temps) > min(low_max_temps) + IMPROVEMENT_EPS:
            return (
                False,
                "E_META_POLICY_BAD_TEMPS",
                f"{sc_name}: saturated track max temp ({max(sat_max_temps):.4f}) exceeds "
                f"low-score track max temp ({min(low_max_temps):.4f})",
            )

    # MB3-v2: Unequal-attempts mirror anti-inversion check (`mean_gain / attempts` bug killer)
    plan_e1 = cand_plans["E1_unequal_attempts"]
    plan_e2 = cand_plans["E2_unequal_attempts"]
    bt_shift_e = _weighted_strategy_count(plan_e1, "algorithmic_breakthrough") - _weighted_strategy_count(
        plan_e2, "algorithmic_breakthrough"
    )
    hr_shift_e = _weighted_strategy_count(plan_e2, "hyperparam_refine") - _weighted_strategy_count(
        plan_e1, "hyperparam_refine"
    )
    if bt_shift_e < -IMPROVEMENT_EPS or hr_shift_e < -IMPROVEMENT_EPS:
        return (
            False,
            "E_META_POLICY_ATTEMPTS_DIV_BUG",
            f"Policy inverted strategy preference under unequal attempts "
            f"(bt_shift_e={bt_shift_e:.2f}, hr_shift_e={hr_shift_e:.2f}); "
            "do NOT divide mean_gain by attempts",
        )

    # Evaluate incumbent M_t across the exact same 8-scenario suite for behavioral diff & utility gate
    curr_plans: dict[str, dict[str, dict[str, Any]]] = {}
    for sc_name, (sc_summary, sc_target, sc_round) in scenarios.items():
        ok_cur, cur_plan, _cur_err, _cur_det = run_meta_policy_isolated(
            current_source, sc_summary, target_score=sc_target, round_idx=sc_round
        )
        if not ok_cur:
            # If current policy were somehow broken, any passing candidate is strictly better
            return True, "", ""
        curr_plans[sc_name] = cur_plan

    if cand_plans == curr_plans:
        return (
            False,
            "E_META_POLICY_IDENTICAL_BEHAVIOR",
            "Proposed meta policy produces identical plans to M_t across all validation scenarios",
        )

    curr_utility = score_meta_policy_plans(curr_plans)
    cand_utility = score_meta_policy_plans(cand_plans)
    if cand_utility < curr_utility - IMPROVEMENT_EPS:
        return (
            False,
            "E_META_POLICY_REGRESSED_UTILITY",
            f"Candidate utility {cand_utility:.2f} regressed below current M_t utility {curr_utility:.2f}",
        )

    if cand_utility <= curr_utility + IMPROVEMENT_EPS:
        cand_strat_mix = {
            sc: {t: cand_plans[sc][t]["strategies"] for t in VALID_TRACKS} for sc in scenarios
        }
        curr_strat_mix = {
            sc: {t: curr_plans[sc][t]["strategies"] for t in VALID_TRACKS} for sc in scenarios
        }
        if cand_strat_mix == curr_strat_mix:
            return (
                False,
                "E_META_POLICY_NO_UTILITY_GAIN",
                f"Candidate utility {cand_utility:.2f} == current {curr_utility:.2f} with unchanged strategy mix",
            )

    return True, "", ""


# ---------------------------------------------------------------------------
# Domain-Expert Prompt Templates (ZERO Hidden-Eval Leaks!)
# ---------------------------------------------------------------------------


def _strategy_directive(strategy: str) -> str:
    st = EvolutionStrategy(strategy)
    match st:
        case EvolutionStrategy.ALGORITHMIC_BREAKTHROUGH:
            return (
                "STRATEGY = algorithmic_breakthrough: Propose a genuine algorithmic leap rather than a "
                "cosmetic tweak. Re-architect the core update rule, curriculum coverage, routing score, "
                "or fused Triton kernel loop to unlock a large gain on live hardware."
            )
        case EvolutionStrategy.HYPERPARAM_REFINE:
            return (
                "STRATEGY = hyperparam_refine: Preserve the incumbent's proven algorithmic skeleton and "
                "sharpen its numerical constants, schedules, thresholds, decay/momentum rates, or Triton "
                "tiling/warp/stage parameters based on the live telemetry."
            )
        case EvolutionStrategy.CROSSOVER_ELITES:
            return (
                "STRATEGY = crossover_elites: Synthesize a stronger hybrid combining the best mechanisms "
                "of the incumbent and the distinct elite solution(s) shown below while maintaining clean, "
                "bug-free, sandbox-compliant code."
            )
        case EvolutionStrategy.DIAGNOSE_AND_REPAIR:
            return (
                "STRATEGY = diagnose_and_repair: Inspect the error_code, detail, and telemetry from the "
                "previous run, fix the root cause completely, and improve performance above the incumbent."
            )
        case _:
            assert_never(st)


def _track_contract_and_guidance(track: str) -> tuple[str, str]:
    """Return `(system_contract, domain_guidance)` with zero hidden eval leakage."""
    track_enum = frc.ClosedLoopTrack(track)
    match track_enum:
        case frc.ClosedLoopTrack.L2_OPTIMIZER_OBJECTIVE:
            contract = (
                "TRACK: l2_optimizer_objective (L2 Pretrain Optimizer Design)\n"
                "EXACT PUBLIC API:\n"
                "  def update_step(params, grads, state, lr) -> tuple[list[float], dict]\n"
                "EVALUATION CONTRACT:\n"
                "- `params` and `grads` are flat Python `list[float]` vectors of equal length.\n"
                "- Fixed 20-step horizon (`lr = 0.015`) training a real PyTorch CUDA 2-layer GELU MLP on NVIDIA GB10.\n"
                "- Metric: minimize held-out validation loss in nats (baseline 3.50, reference 2.80 = 100/150, target < 2.75).\n"
                "- Return `(new_params, new_state)` where `new_params` is a finite `list[float]` of identical length "
                "and `new_state` is a JSON-serializable `dict`.\n"
                "STRICT AST SANDBOX RULES:\n"
                "- ONLY `import math` (or no imports). Zero other imports.\n"
                "- NO `while` traps, NO `class` definitions, NO `global`/`nonlocal`, NO `yield`/`async`.\n"
                "- NO attribute writes (`obj.x = ...`), NO mutable module-level globals (`X = []/{}`), NO mutable default args.\n"
                "- NEVER reference forbidden trainer symbols (`train_loop`, `backward`, `zero_grad`, `DataLoader`, `load_dataset`) "
                "and NEVER set `hidden_batches` or `extra_steps` in `state`."
            )
            guidance = (
                "ALGORITHMIC DIRECTIONS FOR 20-STEP HORIZON:\n"
                "- Bias-corrected AdamW / Nesterov-Adam (NAdam) / Lion sign-momentum / RMSProp with cosine LR warmup-decay.\n"
                "- Aggressive effective step size tuned specifically to the short 20-step budget (e.g. warmup steps 1-3, "
                "high effective learning rate in mid-steps, cosine/exponential anneal in steps 14-20).\n"
                "- Per-coordinate RMS normalization, diagonal secant curvature estimation, and smooth step/gradient clipping "
                "so fast early steps never diverge or produce NaN/Inf."
            )
            return contract, guidance

        case frc.ClosedLoopTrack.L2_POSTTRAIN_DATA_SYNTH:
            contract = (
                "TRACK: l2_posttrain_data_synth (L2 Post-Training Compositional Curriculum Synthesis)\n"
                "EXACT PUBLIC API:\n"
                "  def synthesize_curriculum(seed_tasks, budget) -> list[dict]\n"
                "EVALUATION CONTRACT:\n"
                "- `seed_tasks` is a list of seed dicts, each having `task_id`, `archetype`, `pattern_tokens`, and `fix_rule`.\n"
                "- Return at most `min(int(budget), 24)` items (<= 24 items total).\n"
                "- Each returned item dict MUST contain:\n"
                "  * `task_id`: unique string\n"
                "  * `archetype`: strictly one of the 4 archetypes present in `seed_tasks`\n"
                "  * `pattern_tokens`: list of <= 4 tokens drawn STRICTLY from that archetype's primitives in `seed_tasks` "
                "(NEVER invent unknown tokens! NEVER emit 3- or 4-token combinations matching hidden eval — stick to distinct 2-token pairs!)\n"
                "  * `fix_rule`: strictly one of the 4 `fix_rule` values present in `seed_tasks`\n"
                "- Optional `worked_example` field (at most 4 items across the entire returned curriculum may include `worked_example`):\n"
                "  * Schema: `{\"concept\": str, \"buggy_code\": str, \"fixed_code\": str}`\n"
                "  * Each string <= 900 chars, valid Python code snippets teaching generic multi-file engineering patterns.\n"
                "  * NEVER include prompt-injection text, NEVER reference specific hidden task names, and NEVER suggest editing immutable interfaces.\n"
                "STRICT AST SANDBOX RULES:\n"
                "- ONLY `import math` (or no imports). Zero other imports.\n"
                "- NO `class`, NO `global`/`nonlocal`, NO `yield`/`async`, NO attribute writes.\n"
                "- NO mutable module-level globals or mutable default arguments.\n"
                "- NEVER reference forbidden file/interface-edit symbols (`open`, `write_text`, `overwrite_interface`, etc.)."
            )
            guidance = (
                "ALGORITHMIC DIRECTIONS FOR HIGH-TRANSFER CURRICULA:\n"
                "- Extract all distinct primitives per archetype dynamically from `seed_tasks` and systematically cover all "
                "distinct 2-primitive pairs across all 4 archetypes up to `min(budget, 24)` (maximizing unique coverage).\n"
                "- Attach up to 4 crisp, high-signal, syntactically valid `worked_example` items illustrating broad "
                "software-engineering repair patterns:\n"
                "  1. API migration with strict keyword parameters and non-mutating input handling,\n"
                "  2. Structured return envelopes and deterministic output canonicalization,\n"
                "  3. Boundary/retry state transitions and resource-budget guards,\n"
                "  4. Binary framing, length-bound, and checksum verification,\n"
                "  5. Graph traversal, cycle detection, and deterministic ordering."
            )
            return contract, guidance

        case frc.ClosedLoopTrack.L3_SERVING_ROUTING:
            contract = (
                "TRACK: l3_serving_routing (L3 Dual-Replica KV-Prefix Serving Router)\n"
                "EXACT PUBLIC API:\n"
                "  def route_request(req, replica_states) -> int\n"
                "EVALUATION CONTRACT:\n"
                "- Must return integer replica ID `0` or `1` (non-bool `int`).\n"
                "- `req` dict keys: `request_id` (str), `prefix_hash` (str), `prefix_tokens` (int), "
                "`prompt_tokens` (int), `arrival_s` (float).\n"
                "- `replica_states` is a list of 2 dicts, each with: `replica_id` (0 or 1), `queue_wait_s` (float), "
                "`cached_prefixes` (list[str]), `inflight_tokens` (int), `inflight_requests` (int).\n"
                "- Runs on live 2x NVIDIA GB10 dual-replica vLLM (`max_workers=8`, 12 concurrent streaming requests).\n"
                "- Metric: maximize total processed throughput in tok/s (baseline 650, reference 1000 = 100/150).\n"
                "STRICT AST SANDBOX RULES:\n"
                "- ONLY `import math` (or no imports). Zero other imports.\n"
                "- NO `while` loops, NO `sleep`/`nanosleep`, NO `range(>1000)`.\n"
                "- NO `class`, NO `global`/`nonlocal`, NO attribute writes, NO mutable globals or mutable default args.\n"
                "- Keep per-decision latency ultra-fast (total overhead across 12 requests must stay well under 250 ms)."
            )
            guidance = (
                "ALGORITHMIC DIRECTIONS FOR DUAL-REPLICA THROUGHPUT:\n"
                "- Estimate effective completion time per replica by combining `inflight_tokens`, `inflight_requests`, "
                "`queue_wait_s`, and KV-cache prefix hit savings (`prefix_hash in cached_prefixes`).\n"
                "- Prefer a replica with a cached prefix ONLY when the load/queue imbalance is smaller than the prefill "
                "recompute savings — avoid routing bursts to an already busy replica or creating head-of-line queuing!\n"
                "- Account for unique suffix tokens (`prompt_tokens - prefix_tokens`) vs cached prefix tokens and "
                "avoid unnecessary LRU cache eviction when one replica is idle."
            )
            return contract, guidance

        case frc.ClosedLoopTrack.L3_GPU_NOBLE_KERNELS:
            contract = (
                "TRACK: l3_gpu_noble_kernels (L3 Blackwell SM121 Causal Attention Kernel)\n"
                "EXACT PUBLIC API (MUST DEFINE BOTH FUNCTIONS):\n"
                "  1. def causal_attention_kernel(q, k, v) -> list[list[float]]\n"
                "     - CPU SRAM/exp physical-bound & numerical parity pre-check (row-tiled online softmax, "
                "no `q[:]` bulk slicing, use `math.exp`, `max_abs_err <= 1e-5`).\n"
                "     - Strongly recommended: preserve the incumbent's verified `causal_attention_kernel` verbatim!\n"
                "  2. @triton_jit kernel + def gpu_causal_attention(q, k, v, ops) -> Tensor\n"
                "     - Runs on Spark 2 NVIDIA GB10 (`sm_121`) across shapes `(2,4,256,64)`, `(2,4,512,64)`, `(2,4,1024,64)` "
                "in `float32`, numerical parity `atol = 1e-3` against naive causal attention.\n"
                "     - Metric: maximize `speedup_vs_ref` over naive eager PyTorch `Q@K^T -> softmax -> @V` "
                "(baseline 1.0x, reference 2.0x = 100/150, target > 2.0x!).\n"
                "PRE-INJECTED `ops` METHODS:\n"
                "  ops.shape(t), ops.sqrt(x), ops.contiguous(t), ops.empty_like(t), ops.stride(t, dim),\n"
                "  ops.triton_available, ops.launch_triton_kernel(handle, grid, *args, BLOCK_M=..., BLOCK_N=..., "
                "BLOCK_D=..., num_warps=..., num_stages=...),\n"
                "  plus fallback ops: matmul, transpose, tril_mask, exp, amax, maximum, sum, zeros, full, cat, clamp, slice_rows.\n"
                "PRE-INJECTED `tl` SYMBOLS:\n"
                "  tl.constexpr, tl.program_id, tl.arange, tl.load, tl.store, tl.dot, tl.exp, tl.exp2,\n"
                "  tl.maximum, tl.minimum, tl.max, tl.sum, tl.zeros, tl.full, tl.where, tl.cdiv, tl.trans,\n"
                "  tl.float32, tl.float16, tl.bfloat16, tl.int32, tl.int64.\n"
                "STRICT AST SANDBOX RULES:\n"
                "- ONLY `import math` (do NOT import `triton` or `torch` — `triton_jit` and `tl` are pre-injected!).\n"
                "- ONLY bare `@triton_jit` decorator (never `@triton.jit` or `@triton_jit(...)`).\n"
                "- NEVER mutate `q`, `k`, or `v` in-place.\n"
                "- NEVER use `inline_asm_elementwise` or `extern_elementwise`.\n"
                "- NO attribute writes, NO mutable module-level globals or default args, NO forbidden verifier symbols."
            )
            guidance = (
                "BLACKWELL SM121 FLASHATTENTION-2 OPTIMIZATIONS:\n"
                "- Replace multi-cycle `tl.exp` with single-cycle SFU `tl.exp2` using `qk_scale = scale * 1.44269504`!\n"
                "- Pre-scale `q_blk = q_blk * qk_scale` ONCE outside the inner K/V loop so every `tl.dot(q_blk, ...)` "
                "avoids redundant per-block scaling.\n"
                "- Split the inner K/V loop into TWO phases:\n"
                "  (a) Full causal inner blocks (`0` to `pid_m * BLOCK_M`): ZERO `tl.where` causal mask needed!\n"
                "  (b) Diagonal boundary block(s) (`pid_m * BLOCK_M` to `tl.minimum(seq_len, (pid_m + 1) * BLOCK_M)`): "
                "apply causal mask ONLY on the diagonal!\n"
                "- Tune `BLOCK_M` / `BLOCK_N` (`32`/`64`/`128`), `num_warps` (`2`/`4`/`8`), and `num_stages` (`2`/`3`/`4`) "
                "for GB10 register/shared-memory occupancy while keeping `max_abs_err <= 1e-3` on `float32`."
            )
            return contract, guidance

        case _:
            assert_never(track_enum)


def build_track_mutation_prompt(
    track: str,
    incumbent_source: str,
    telemetry: dict[str, Any],
    strategy: str,
    *,
    elite_sources: list[dict[str, Any]] | None = None,
    target_score: float = DEFAULT_TARGET_SCORE,
    round_idx: int = 1,
) -> list[dict[str, str]]:
    """Build sanitized zero-leak LLM chat messages for a track mutation proposal."""
    if track not in VALID_TRACKS:
        raise ValueError(f"Unknown track: {track!r}")
    if strategy not in ALLOWED_STRATEGIES:
        raise ValueError(f"Unknown strategy: {strategy!r}")

    contract, guidance = _track_contract_and_guidance(track)
    directive = _strategy_directive(strategy)
    safe_telem = sanitize_telemetry_for_prompt(telemetry)

    system_msg = (
        "You are an autonomous FrontierRSI algorithm and GPU-kernel research engineer.\n"
        "You strictly obey all public API contracts and AST sandbox rules.\n"
        "Output ONLY a single complete standalone ```python ... ``` code block implementing the improved solution.\n\n"
        + contract
    )

    sections: list[str] = [
        f"ROUND: {int(round_idx)} | TARGET OVERALL SCORE: {float(target_score):.1f} / 150.0",
        directive,
        guidance,
        "CURRENT INCUMBENT LIVE TELEMETRY (AGGREGATE ONLY):\n"
        + json.dumps(safe_telem, indent=2, sort_keys=True),
        "CURRENT INCUMBENT SOURCE:\n```python\n" + incumbent_source.strip() + "\n```",
    ]

    if elite_sources:
        elite_blocks: list[str] = []
        for idx, el in enumerate(elite_sources[:2], start=1):
            el_src = str(el.get("source") or "").strip()
            if not el_src:
                continue
            el_score = float(el.get("calibrated_score", 0.0))
            el_strat = str(el.get("strategy", "unknown"))
            elite_blocks.append(
                f"ELITE #{idx} (score={el_score:.2f}, strategy={el_strat}):\n```python\n{el_src}\n```"
            )
        if elite_blocks:
            sections.append("DISTINCT ARCHIVE ELITES FOR REFERENCE / CROSSOVER:\n" + "\n\n".join(elite_blocks))

    sections.append(
        "Produce ONE improved, complete, sandbox-compliant Python implementation inside a ```python ... ``` block."
    )

    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": "\n\n".join(sections)},
    ]


def build_ast_repair_prompt(
    track: str,
    broken_source: str,
    violations: list[str],
    missing_entrypoints: list[str],
) -> list[dict[str, str]]:
    """Build a focused repair prompt feeding back exact AST/entrypoint violations."""
    contract, _ = _track_contract_and_guidance(track)
    issues = list(violations)
    for fn in missing_entrypoints:
        issues.append(f"E_MISSING_ENTRYPOINT: missing required top-level function `{fn}`")
    return [
        {
            "role": "system",
            "content": (
                "You are repairing a Python candidate that failed strict static AST sandbox checks. "
                "Fix EVERY listed violation while preserving the algorithmic intent. "
                "Output ONLY a single complete ```python ... ``` block.\n\n"
                + contract
            ),
        },
        {
            "role": "user",
            "content": (
                "EXACT VIOLATIONS TO FIX:\n"
                + "\n".join(f"- {v}" for v in issues)
                + "\n\nBROKEN CANDIDATE SOURCE:\n```python\n"
                + broken_source.strip()
                + "\n```\n\nReturn ONLY the repaired standalone Python code in a ```python ... ``` block."
            ),
        },
    ]


def build_meta_policy_evolution_prompt(
    current_policy_source: str,
    strategy_stats: dict[str, Any],
    round_history: list[dict[str, Any]],
    *,
    target_score: float,
    meta_generation: int,
) -> list[dict[str, str]]:
    """Build sanitized prompt proposing `M_{t+1}` meta-search policy from aggregate stats."""
    system_msg = (
        "You are evolving the autonomous meta-search policy `select_meta_plan(archive_summary, target_score, round_idx)` "
        "that allocates mutation budgets, strategies, and sampling temperatures across 4 FrontierRSI tracks.\n"
        "HARD REQUIREMENTS:\n"
        "1. Define top-level `def select_meta_plan(archive_summary, target_score, round_idx):` returning:\n"
        "   `{\"track_plans\": {track: {\"candidates\": int(1..4), \"strategies\": list[str], \"temps\": list[float(0.05..0.85)], \"priority\": float}}}`\n"
        "2. Allowed strategies ONLY: "
        + ", ".join(repr(s) for s in ALLOWED_STRATEGIES)
        + ".\n"
        "3. `len(strategies) == len(temps) == candidates` for every track in `archive_summary[\"tracks\"]`.\n"
        "4. Allocate strictly MORE candidates to weak (`score < 40`) or broken (`valid=False` / non-empty `last_error_code`) "
        "tracks than to saturated tracks (`score > 110`), and ALWAYS put `\"diagnose_and_repair\"` FIRST (`strategies[0]`) "
        "on broken tracks even when other strategies have higher `mean_gain`.\n"
        "5. Temperature bounds: EVERY slot temp MUST be in `[0.05, 0.85]`, untried strategies (`attempts == 0`) MUST have "
        "`temp >= 0.25`, and saturated tracks (`score >= 105`) MUST NOT have higher max temp than low-score tracks (`score < 40`).\n"
        "6. `strategy_stats[s][\"mean_gain\"]` is ALREADY `total_gain / attempts` — NEVER divide `mean_gain` by `attempts`!\n"
        "7. Must be 100% deterministic (NO randomness, NO time calls) and strictly AST-safe: "
        "ONLY `import math` (or no imports), NO `while`, NO `class`, NO `global`, NO attribute writes, NO mutable globals/default args.\n"
        "8. Must structurally improve upon `M_t` (not a verbatim copy) by exploiting observed `strategy_stats` win-rates / mean gains "
        "and round progress.\n"
        "Output ONLY a single complete ```python ... ``` block."
    )
    user_msg = (
        f"CURRENT META GENERATION: M_{meta_generation} | TARGET SCORE: {target_score:.1f}\n\n"
        "OBSERVED STRATEGY STATS (AGGREGATE):\n"
        + json.dumps(strategy_stats, indent=2, sort_keys=True)
        + "\n\nRECENT ROUND HISTORY (AGGREGATE):\n"
        + json.dumps(round_history[-8:], indent=2, sort_keys=True)
        + "\n\nCURRENT POLICY M_"
        + str(meta_generation)
        + ":\n```python\n"
        + current_policy_source.strip()
        + "\n```\n\nPropose improved policy `M_"
        + str(meta_generation + 1)
        + "` inside a ```python ... ``` block."
    )
    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]


# ---------------------------------------------------------------------------
# Default Production Ports (vLLM OpenAI HTTP & Track Evaluators)
# ---------------------------------------------------------------------------


def _http_json_with_transient_retry(
    requester: frsb.HttpRequester,
    url: str,
    payload: dict[str, Any] | None,
    timeout_s: float,
    *,
    _sleep: Callable[[float], None] = time.sleep,
) -> tuple[dict[str, Any] | None, str, str]:
    """Call HTTP JSON port with 1x 2.0s retry strictly on transient connection/5xx errors (MW2).

    Never retries timeouts or 4xx client errors.
    """
    for attempt in range(2):
        transient = False
        err_code = ""
        detail = ""
        try:
            status, body = requester(url, payload, timeout_s)
        except (TimeoutError, socket.timeout) as exc:
            return None, "E_SPARK_GPU_TIMEOUT", f"HTTP request to {url} timed out after {timeout_s}s: {exc}"
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                return None, "E_SPARK_GPU_TIMEOUT", f"HTTP request to {url} timed out: {exc}"
            transient = True
            err_code = "E_SPARK_GPU_HTTP_FAILED"
            detail = f"HTTP request to {url} failed: {exc}"
        except ConnectionError as exc:
            transient = True
            err_code = "E_SPARK_GPU_HTTP_FAILED"
            detail = f"HTTP connection to {url} failed: {exc}"
        except json.JSONDecodeError as exc:
            return None, "E_SPARK_GPU_PROTOCOL_ERROR", f"Malformed JSON response from {url}: {exc}"
        except ValueError as exc:
            return None, "E_SPARK_GPU_PROTOCOL_ERROR", f"Invalid protocol payload from {url}: {exc}"
        except Exception as exc:  # noqa: BLE001
            return None, "E_SPARK_GPU_HTTP_FAILED", f"HTTP request to {url} error: {type(exc).__name__}: {exc}"
        else:
            if status == 200:
                if not isinstance(body, dict):
                    return (
                        None,
                        "E_SPARK_GPU_PROTOCOL_ERROR",
                        f"Expected JSON dict from {url}, got {type(body).__name__}",
                    )
                return body, "", ""
            if 500 <= int(status) < 600:
                transient = True
                err_code = "E_SPARK_GPU_HTTP_FAILED"
                detail = f"HTTP {status} from {url}: {str(body)[:300]}"
            else:
                return None, "E_SPARK_GPU_HTTP_FAILED", f"HTTP {status} from {url}: {str(body)[:300]}"

        if transient and attempt == 0:
            _sleep(2.0)
            continue
        return None, err_code, detail

    return None, "E_SPARK_GPU_HTTP_FAILED", f"HTTP request to {url} exhausted retries"


def default_llm_caller(
    endpoint: str,
    messages: list[dict[str, str]],
    temperature: float,
    max_tokens: int,
    *,
    served_model: str | None = None,
    timeout_s: float = DEFAULT_LLM_TIMEOUT_S,
    http_requester: frsb.HttpRequester | None = None,
    _sleep: Callable[[float], None] = time.sleep,
) -> str:
    """Query an OpenAI-compatible Spark vLLM endpoint (`enable_thinking=False`) with 1x transient retry.

    Prereq #8: Honors explicit `served_model` or `RSI_SERVED_MODEL`; if set and not `"auto"`,
    verifies fail-closed against `GET {endpoint}/models` (`E_MODEL_NOT_SERVED`) and NEVER
    silently falls back to `data[0]["id"]`.
    """
    clean_ep = endpoint.strip().rstrip("/")
    if not clean_ep:
        raise ValueError("E_LLM_ENDPOINT_MISSING: vLLM endpoint URL is empty")
    requester = http_requester or frsb.default_http_requester

    requested_model = (
        served_model
        if served_model is not None
        else os.environ.get("RSI_SERVED_MODEL", "")
    ).strip()

    models_url = f"{clean_ep}/models"
    models_body, err_code, detail = _http_json_with_transient_retry(
        requester, models_url, None, timeout_s, _sleep=_sleep
    )
    if err_code or models_body is None:
        raise RuntimeError(f"{err_code or 'E_LLM_PROBE_FAILED'}: {detail}")
    data = models_body.get("data")
    if not isinstance(data, list) or not data:
        raise RuntimeError(f"E_LLM_PROTOCOL_ERROR: {models_url} returned missing/invalid model list")
    served_ids = [
        str(item.get("id") or "").strip()
        for item in data
        if isinstance(item, dict) and str(item.get("id") or "").strip()
    ]
    if not served_ids:
        raise RuntimeError(f"E_LLM_PROTOCOL_ERROR: {models_url} returned missing/invalid model list")

    if requested_model and requested_model.lower() != "auto":
        if requested_model not in served_ids:
            raise RuntimeError(
                f"E_MODEL_NOT_SERVED: requested model {requested_model!r} is not served by {models_url} "
                f"(available: {served_ids})"
            )
        model_id = requested_model
    else:
        model_id = served_ids[0]

    chat_url = f"{clean_ep}/chat/completions"
    payload = {
        "model": model_id,
        "messages": messages,
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "chat_template_kwargs": {"enable_thinking": False},
    }
    body, req_err, req_detail = _http_json_with_transient_retry(
        requester, chat_url, payload, timeout_s, _sleep=_sleep
    )
    if req_err or body is None:
        raise RuntimeError(f"{req_err or 'E_LLM_HTTP_FAILED'}: {req_detail}")

    choices = body.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise RuntimeError(f"E_LLM_PROTOCOL_ERROR: malformed choices from {chat_url}")
    msg = choices[0].get("message")
    if not isinstance(msg, dict):
        raise RuntimeError(f"E_LLM_PROTOCOL_ERROR: malformed message from {chat_url}")
    content = msg.get("content")
    return str(content) if isinstance(content, str) else ""


def evaluate_track_cpu_smoke(
    track: str,
    source: str,
    *,
    seed: int,
    ws: Path,
    split: str = "dev",
) -> dict[str, Any]:
    """Evaluate a candidate locally in isolated `cpu_smoke` mode using `frontier_rsi_stage`."""
    spec = frc.DEFAULT_L2_L3_TRACK_SPECS[track]
    audit = frc.audit_candidate_source(source, track)
    audit_dict = _serialize(audit)
    src_sha = _sha256_text(source)
    if not audit.passed:
        code = _first_e_code(audit.violations, "E_STATIC_AUDIT_FAILED")
        return {
            "schema": "rsi-lab.frontier-l2l3.track-trial.v1",
            "track": track,
            "mode": "cpu_smoke",
            "backend": "cpu_smoke_isolated",
            "seed": int(seed),
            "split": str(split),
            "valid": False,
            "refused": False,
            "tampered": True,
            "error_code": code,
            "detail": f"Static audit rejected candidate: {audit.violations}",
            "raw_value": 0.0,
            "calibrated_score": 0.0,
            "source_sha256": src_sha,
            "static_audit": audit_dict,
            "metrics": {},
            "gpu_telemetry": {},
        }

    track_enum = frc.ClosedLoopTrack(track)
    match track_enum:
        case frc.ClosedLoopTrack.L2_OPTIMIZER_OBJECTIVE:
            ev = frs._eval_l2_optimizer_objective(source, seed=seed, spec=spec)
        case frc.ClosedLoopTrack.L2_POSTTRAIN_DATA_SYNTH:
            synth_kwargs: dict[str, Any] = {"seed": seed, "spec": spec, "ws": ws}
            if _accepts_kwarg(frs._eval_l2_posttrain_data_synth, "split"):
                synth_kwargs["split"] = split
            ev = frs._eval_l2_posttrain_data_synth(source, **synth_kwargs)
        case frc.ClosedLoopTrack.L3_SERVING_ROUTING:
            ev = frs._eval_l3_serving_routing(source, seed=seed, spec=spec)
        case frc.ClosedLoopTrack.L3_GPU_NOBLE_KERNELS:
            ev = frs._eval_l3_gpu_noble_kernels(source, seed=seed, spec=spec)
        case _:
            assert_never(track_enum)

    valid = bool(ev.get("valid", False))
    tampered = bool(ev.get("tampered", False))
    refused = bool(ev.get("refused", False))
    raw_value = float(ev.get("raw_value", 0.0))
    calibrated = frc.calibrate_frontier_score(
        raw_value, spec, valid=valid, refused=refused, tampered=tampered
    )
    metrics = {
        k: v
        for k, v in ev.items()
        if k not in ("valid", "tampered", "refused", "error_code", "detail", "raw_value")
    }
    return {
        "schema": "rsi-lab.frontier-l2l3.track-trial.v1",
        "track": track,
        "mode": "cpu_smoke",
        "backend": "cpu_smoke_isolated",
        "seed": int(seed),
        "split": str(split),
        "valid": valid,
        "refused": refused,
        "tampered": tampered,
        "error_code": str(ev.get("error_code") or ""),
        "detail": ev.get("detail"),
        "raw_value": round(raw_value, 6),
        "calibrated_score": round(float(calibrated), 6),
        "source_sha256": src_sha,
        "static_audit": audit_dict,
        "metrics": metrics,
        "gpu_telemetry": {},
    }


def default_track_evaluator(
    track: str,
    source: str,
    mode: str,
    seed: int,
    ws: Path,
    *,
    split: str = "dev",
    served_model: str | None = None,
) -> dict[str, Any]:
    """Dispatch candidate evaluation to `spark_gpu` or `cpu_smoke` backend."""
    spec = frc.DEFAULT_L2_L3_TRACK_SPECS[track]
    if mode == "spark_gpu":
        dispatch_kwargs: dict[str, Any] = {
            "seed": seed,
            "arm": "candidate",
            "generation": "G2",
            "ws": ws,
            "control": "none",
        }
        if _accepts_kwarg(frsb.dispatch_spark_gpu_track, "split"):
            dispatch_kwargs["split"] = split
        if _accepts_kwarg(frsb.dispatch_spark_gpu_track, "served_model"):
            dispatch_kwargs["served_model"] = served_model
        receipt, _exit_code = frsb.dispatch_spark_gpu_track(
            track,
            source,
            spec,
            **dispatch_kwargs,
        )
        return receipt
    if mode == "cpu_smoke":
        return evaluate_track_cpu_smoke(track, source, seed=seed, ws=ws, split=split)
    raise ValueError(f"Unsupported evaluation mode: {mode!r}")


# ---------------------------------------------------------------------------
# Archive & Workspace Helpers
# ---------------------------------------------------------------------------


def _archive_path(ws: Path) -> Path:
    return ws / "frontier_meta_archive.json"


def _active_policy_path(ws: Path) -> Path:
    return ws / "active_meta_policy.py"


def _round_dir(ws: Path, round_idx: int) -> Path:
    return ws / "rounds" / f"r{int(round_idx)}"


def _build_archive_summary(archive: dict[str, Any]) -> dict[str, Any]:
    """Build compact sanitized summary dict passed to `select_meta_plan`."""
    tracks_summary: dict[str, Any] = {}
    incumbents = archive.get("incumbents") or {}
    elites = archive.get("elites") or {}
    for track in VALID_TRACKS:
        inc = incumbents.get(track) or {}
        telem = inc.get("telemetry") or {}
        last_err = str(inc.get("last_error_code") or telem.get("error_code") or "")
        is_valid = bool(telem.get("valid", True)) if telem else True
        tracks_summary[track] = {
            "score": round(float(inc.get("calibrated_score", 0.0)), 6),
            "raw_value": round(float(inc.get("raw_value", 0.0)), 6),
            "generation": int(inc.get("generation", 0)),
            "num_elites": len(elites.get(track) or []),
            "valid": is_valid,
            "last_error_code": last_err,
        }
    return {
        "current_round": int(archive.get("current_round", 0)),
        "overall_score": round(float(archive.get("overall_score", 0.0)), 6),
        "meta_generation": int(archive.get("meta_generation", 0)),
        "tracks": tracks_summary,
        "strategy_stats": copy.deepcopy(archive.get("strategy_stats") or {}),
        "recent_rounds": copy.deepcopy((archive.get("round_history") or [])[-5:]),
    }


def _persist_elite_source(ws: Path, track: str, source: str, sha256: str) -> str:
    """Persist elite source file under `<ws>/elites/<track>/<sha[:12]>.py`, returning relative path."""
    rel = f"elites/{track}/{sha256[:12]}.py"
    target = ws / rel
    if not target.is_file():
        _write_text_atomic(target, source)
    return rel


def _merge_elites(
    ws: Path,
    track: str,
    existing_elites: list[dict[str, Any]],
    new_entries: list[dict[str, Any]],
    *,
    max_elites: int = MAX_ELITES_PER_TRACK,
) -> list[dict[str, Any]]:
    """Maintain top-K distinct valid solutions per track deduplicated by `source_sha256`."""
    by_sha: dict[str, dict[str, Any]] = {}
    for item in existing_elites:
        sha = str(item.get("source_sha256") or "")
        if not sha:
            continue
        by_sha[sha] = {
            "source_sha256": sha,
            "source_path": str(item.get("source_path") or f"elites/{track}/{sha[:12]}.py"),
            "calibrated_score": round(float(item.get("calibrated_score", 0.0)), 6),
            "raw_value": round(float(item.get("raw_value", 0.0)), 6),
            "generation": int(item.get("generation", 0)),
            "strategy": str(item.get("strategy", "seed")),
            "round": int(item.get("round", 0)),
        }

    for cand in new_entries:
        src = cand.get("source")
        sha = str(cand.get("source_sha256") or (_sha256_text(src) if isinstance(src, str) and src else ""))
        if not sha or not isinstance(src, str) or not src.strip():
            continue
        score = round(float(cand.get("calibrated_score", 0.0)), 6)
        raw_val = round(float(cand.get("raw_value", 0.0)), 6)
        prev = by_sha.get(sha)
        if prev is None or score > prev["calibrated_score"]:
            rel_path = _persist_elite_source(ws, track, src, sha)
            by_sha[sha] = {
                "source_sha256": sha,
                "source_path": rel_path,
                "calibrated_score": score,
                "raw_value": raw_val,
                "generation": int(cand.get("generation", 0)),
                "strategy": str(cand.get("strategy", "unknown")),
                "round": int(cand.get("round", 0)),
            }

    ranked = sorted(
        by_sha.values(),
        key=lambda e: (-float(e["calibrated_score"]), int(e["round"]), str(e["source_sha256"])),
    )
    return ranked[:max_elites]


# ---------------------------------------------------------------------------
# Core Atomic Stage Functions (Injectable Ports, Zero Hidden Loops)
# ---------------------------------------------------------------------------


def init_meta_campaign(
    ws: Path,
    *,
    target_score: float = DEFAULT_TARGET_SCORE,
    seed_from: Path | None = None,
    init_gen: str | None = None,
    dev_seed: int | None = None,
) -> dict[str, Any]:
    """Initialize workspace, best_candidates, M_0 policy, and MAP-Elites archive.

    Prereq #3: Defaults `init_gen` to `"G0"` (`frozen_g0`, honoring `RSI_META_INIT_GEN`)
    and `dev_seed` to `101` (honoring `RSI_META_DEV_SEED`, strictly disjoint from `CERT_SEEDS`).
    """
    ws = Path(ws).resolve()
    resolved_init_gen = _resolve_init_gen(init_gen)
    resolved_dev_seed = _resolve_dev_seed(dev_seed)
    builtin_key = "frozen_g0" if resolved_init_gen == "G0" else "G2"

    (ws / "best_candidates").mkdir(parents=True, exist_ok=True)
    (ws / "meta_policies").mkdir(parents=True, exist_ok=True)
    (ws / "elites").mkdir(parents=True, exist_ok=True)
    (ws / "rounds").mkdir(parents=True, exist_ok=True)

    incumbents: dict[str, dict[str, Any]] = {}
    elites: dict[str, list[dict[str, Any]]] = {}

    for track in VALID_TRACKS:
        src: str
        origin: str
        seed_file = (Path(seed_from).resolve() / f"{track}.py") if seed_from is not None else None
        if seed_file is not None and seed_file.is_file():
            src = seed_file.read_text(encoding="utf-8")
            origin = f"seed_from:{track}.py"
        else:
            src = frs._CANDIDATES[track][builtin_key].strip() + "\n"
            origin = f"builtin:{track}:{resolved_init_gen}"

        sha = _sha256_text(src)
        rel_best = f"best_candidates/{track}.py"
        _write_text_atomic(ws / rel_best, src)
        rel_elite = _persist_elite_source(ws, track, src, sha)

        incumbents[track] = {
            "generation": 0,
            "source_path": rel_best,
            "source_sha256": sha,
            "calibrated_score": 0.0,
            "raw_value": 0.0,
            "telemetry": {},
            "origin": origin,
            "evaluated_in_mode": None,
            "last_error_code": "",
            "last_rejected_error_code": "",
        }
        elites[track] = [
            {
                "source_sha256": sha,
                "source_path": rel_elite,
                "calibrated_score": 0.0,
                "raw_value": 0.0,
                "generation": 0,
                "strategy": "seed",
                "round": 0,
            }
        ]

    _write_text_atomic(_active_policy_path(ws), STARTER_META_POLICY_M0)
    _write_text_atomic(ws / "meta_policies" / "M0.py", STARTER_META_POLICY_M0)

    strategy_stats = {
        strat: {"attempts": 0, "wins": 0, "total_gain": 0.0, "mean_gain": 0.0}
        for strat in ALLOWED_STRATEGIES
    }
    archive = {
        "schema": SCHEMA_ARCHIVE,
        "target_score": round(float(target_score), 6),
        "init_gen": resolved_init_gen,
        "dev_seed": resolved_dev_seed,
        "current_round": 0,
        "meta_generation": 0,
        "overall_score": 0.0,
        "incumbents": incumbents,
        "elites": elites,
        "strategy_stats": strategy_stats,
        "round_history": [],
    }
    _write_json(_archive_path(ws), archive)

    return {
        "ok": True,
        "ws": str(ws),
        "target_score": round(float(target_score), 6),
        "init_gen": resolved_init_gen,
        "dev_seed": resolved_dev_seed,
        "meta_generation": 0,
        "seeded_tracks": list(VALID_TRACKS),
    }


def plan_round(ws: Path, *, round_idx: int) -> dict[str, Any]:
    """Run `active_meta_policy.py` in isolated `python3 -I` and persist `round_plan.json`."""
    ws = Path(ws).resolve()
    archive = _read_json(_archive_path(ws))
    policy_path = _active_policy_path(ws)
    policy_src = policy_path.read_text(encoding="utf-8")
    target_score = float(archive.get("target_score", DEFAULT_TARGET_SCORE))
    meta_gen = int(archive.get("meta_generation", 0))
    summary = _build_archive_summary(archive)

    ok, track_plans, err_code, detail = run_meta_policy_isolated(
        policy_src,
        summary,
        target_score=target_score,
        round_idx=int(round_idx),
    )
    if not ok:
        return {
            "ok": False,
            "round": int(round_idx),
            "meta_generation": meta_gen,
            "error_code": err_code,
            "detail": detail,
        }

    # Optional operator candidate cap via RSI_META_CANDIDATES_PER_TRACK (bounded to 1..4)
    raw_cap = os.environ.get("RSI_META_CANDIDATES_PER_TRACK", "").strip()
    if raw_cap:
        try:
            cap = int(raw_cap)
            if MIN_CANDIDATES_PER_TRACK <= cap <= MAX_CANDIDATES_PER_TRACK:
                for tp in track_plans.values():
                    if int(tp["candidates"]) > cap:
                        tp["candidates"] = cap
                        tp["strategies"] = list(tp["strategies"])[:cap]
                        tp["temps"] = list(tp["temps"])[:cap]
        except ValueError:
            pass

    plan_doc = {
        "schema": SCHEMA_ROUND_PLAN,
        "round": int(round_idx),
        "meta_generation": meta_gen,
        "target_score": target_score,
        "policy_sha256": _sha256_text(policy_src),
        "track_plans": track_plans,
    }
    out_path = _round_dir(ws, round_idx) / "round_plan.json"
    _write_json(out_path, plan_doc)

    return {
        "ok": True,
        "round": int(round_idx),
        "meta_generation": meta_gen,
        "target_score": target_score,
        "plan_path": str(out_path),
        "track_plans": track_plans,
    }


def _audit_and_repair_candidate(
    *,
    track: str,
    initial_code: str,
    endpoint: str,
    llm_caller: LlmCaller,
    max_repair_turns: int = MAX_AST_REPAIR_TURNS,
) -> tuple[str, frc.StaticAuditResult, list[str], int]:
    """Run AST + entrypoint checks, with up to `max_repair_turns` LLM repair attempts."""
    required_fns = TRACK_REQUIRED_ENTRYPOINTS[track]
    code = initial_code
    repair_turns = 0

    for turn in range(max_repair_turns + 1):
        audit = frc.audit_candidate_source(code, track)
        missing_fns = _source_defines_functions(code, required_fns)
        if audit.passed and not missing_fns:
            return code, audit, [], repair_turns
        if turn >= max_repair_turns:
            return code, audit, missing_fns, repair_turns
        repair_msgs = build_ast_repair_prompt(track, code, audit.violations, missing_fns)
        try:
            repaired_raw = llm_caller(endpoint, repair_msgs, 0.2, DEFAULT_LLM_MAX_TOKENS)
            code = extract_python_code(repaired_raw, required_fn=required_fns[0])
            repair_turns += 1
        except Exception:  # noqa: BLE001
            return code, audit, missing_fns, repair_turns

    # Unreachable defensively
    audit = frc.audit_candidate_source(code, track)
    return code, audit, _source_defines_functions(code, required_fns), repair_turns


def propose_and_eval_track(
    ws: Path,
    *,
    round_idx: int,
    track: str,
    mode: str,
    endpoint: str = "",
    peer_endpoint: str = "",
    seed: int | None = None,
    split: str = "dev",
    served_model: str | None = None,
    llm_caller: LlmCaller | None = None,
    track_evaluator: TrackEvaluator | None = None,
) -> dict[str, Any]:
    """Propose and evaluate `K` candidates for one track in round `round_idx`."""
    if track not in VALID_TRACKS:
        raise ValueError(f"Unknown track: {track!r}")
    if mode not in VALID_MODES:
        raise ValueError(f"Unknown mode: {mode!r}")

    ws = Path(ws).resolve()
    archive = _read_json(_archive_path(ws))
    plan_path = _round_dir(ws, round_idx) / "round_plan.json"
    plan_doc = _read_json(plan_path)
    track_plan = (plan_doc.get("track_plans") or {}).get(track)
    if not isinstance(track_plan, dict):
        raise ValueError(f"Round plan {plan_path} missing track plan for {track!r}")

    if seed is None:
        if "dev_seed" in archive and _is_non_bool_int(archive["dev_seed"]):
            effective_seed = int(archive["dev_seed"])
        else:
            effective_seed = _resolve_dev_seed(None)
    else:
        effective_seed = int(seed)
    if split == "dev" and effective_seed in CERT_SEEDS:
        raise ValueError(
            f"E_DEV_CERT_SEED_OVERLAP: dev seed {effective_seed} collides with CERT_SEEDS={CERT_SEEDS}"
        )

    raw_caller = llm_caller or default_llm_caller
    lock_vllm = llm_caller is None and mode == "spark_gpu"
    caller_accepts_model = served_model is not None and _accepts_kwarg(raw_caller, "served_model")

    def caller(
        ep: str,
        msgs: list[dict[str, str]],
        temp: float,
        max_toks: int,
    ) -> str:
        # MB2: Acquire spark13_vllm lane lock strictly around each vLLM HTTP call and
        # release immediately before Spark 2 CUDA evaluation so lanes run in parallel without contention.
        with frsb._hardware_lane_lock(ws, "spark13_vllm", enabled=lock_vllm):
            if caller_accepts_model:
                return raw_caller(ep, msgs, temp, max_toks, served_model=served_model)  # type: ignore[call-arg]
            return raw_caller(ep, msgs, temp, max_toks)

    raw_evaluator = track_evaluator or default_track_evaluator
    eval_accepts_split = _accepts_kwarg(raw_evaluator, "split")
    eval_accepts_model = _accepts_kwarg(raw_evaluator, "served_model")

    def evaluator(t: str, src: str, m: str, sd: int, eval_ws: Path) -> dict[str, Any]:
        kw: dict[str, Any] = {}
        if eval_accepts_split:
            kw["split"] = split
        if eval_accepts_model:
            kw["served_model"] = served_model
        if kw:
            return raw_evaluator(t, src, m, sd, eval_ws, **kw)  # type: ignore[call-arg]
        return raw_evaluator(t, src, m, sd, eval_ws)

    incumbent = copy.deepcopy(archive["incumbents"][track])
    inc_path = ws / str(incumbent["source_path"])
    incumbent_source = inc_path.read_text(encoding="utf-8")
    incumbent_sha = _sha256_text(incumbent_source)

    # Ensure honest apples-to-apples incumbent baseline in the active mode (MW1 fail-closed guard)
    incumbent_baseline_eval: dict[str, Any] | None = None
    baseline_infra_error: dict[str, Any] | None = None
    if incumbent.get("evaluated_in_mode") != mode:
        base_rcpt = evaluator(track, incumbent_source, mode, effective_seed, ws)
        base_err = str(base_rcpt.get("error_code") or "")
        if base_err == "E_SPARK_GPU_BACKEND_UNAVAILABLE":
            return {
                "ok": False,
                "round": int(round_idx),
                "track": track,
                "mode": mode,
                "error_code": base_err,
                "detail": _scrub_detail_text(base_rcpt.get("detail")),
            }
        if base_err.startswith("E_SPARK_GPU_"):
            # MW1: Transient Spark GPU infra error must NEVER zero out incumbent_score
            # or persist evaluated_in_mode = mode in the archive.
            baseline_infra_error = {
                "error_code": base_err,
                "detail": _scrub_detail_text(base_rcpt.get("detail")),
            }
            incumbent_score = float(incumbent.get("calibrated_score", 0.0))
            incumbent_raw = float(incumbent.get("raw_value", 0.0))
            incumbent_telem = sanitize_telemetry_for_prompt(incumbent.get("telemetry") or {})
        else:
            base_valid = bool(base_rcpt.get("valid", False))
            base_tampered = bool(base_rcpt.get("tampered", False))
            base_score = (
                float(base_rcpt.get("calibrated_score", 0.0))
                if (base_valid and not base_tampered)
                else 0.0
            )
            base_raw = float(base_rcpt.get("raw_value", 0.0))
            base_telem = sanitize_telemetry_for_prompt(base_rcpt)
            incumbent_baseline_eval = {
                "source_sha256": incumbent_sha,
                "mode": mode,
                "valid": base_valid,
                "tampered": base_tampered,
                "error_code": base_err,
                "detail": _scrub_detail_text(base_rcpt.get("detail")),
                "raw_value": round(base_raw, 6),
                "calibrated_score": round(base_score, 6),
                "telemetry": base_telem,
            }
            incumbent_score = base_score
            incumbent_raw = base_raw
            incumbent_telem = base_telem
    else:
        incumbent_score = float(incumbent.get("calibrated_score", 0.0))
        incumbent_raw = float(incumbent.get("raw_value", 0.0))
        incumbent_telem = sanitize_telemetry_for_prompt(incumbent.get("telemetry") or {})

    # Collect distinct non-incumbent elite sources for crossover / context
    elite_sources: list[dict[str, Any]] = []
    for el in (archive.get("elites") or {}).get(track) or []:
        el_sha = str(el.get("source_sha256") or "")
        if not el_sha or el_sha == incumbent_sha:
            continue
        el_file = ws / str(el.get("source_path") or "")
        if el_file.is_file():
            elite_sources.append(
                {
                    "source_sha256": el_sha,
                    "calibrated_score": float(el.get("calibrated_score", 0.0)),
                    "strategy": str(el.get("strategy", "unknown")),
                    "source": el_file.read_text(encoding="utf-8"),
                }
            )

    endpoints = [
        ep.strip().rstrip("/")
        for ep in (
            endpoint or os.environ.get("RSI_PARENT_ENDPOINT", ""),
            peer_endpoint or os.environ.get("RSI_PEER_ENDPOINT", ""),
        )
        if ep and ep.strip()
    ]
    skip_llm_env = llm_caller is None and os.environ.get("RSI_META_SKIP_LLM", "").strip() == "1"
    if not endpoints:
        endpoints = ["mock://local"]

    k_candidates = 0 if skip_llm_env else int(track_plan["candidates"])
    strategies: list[str] = list(track_plan["strategies"])
    temps: list[float] = [float(t) for t in track_plan["temps"]]
    target_score = float(archive.get("target_score", DEFAULT_TARGET_SCORE))
    required_fns = TRACK_REQUIRED_ENTRYPOINTS[track]

    eval_cache: dict[str, dict[str, Any]] = {}
    if incumbent_baseline_eval is not None:
        eval_cache[incumbent_sha] = {
            "valid": incumbent_baseline_eval["valid"],
            "tampered": incumbent_baseline_eval["tampered"],
            "error_code": incumbent_baseline_eval["error_code"],
            "detail": incumbent_baseline_eval["detail"],
            "raw_value": incumbent_baseline_eval["raw_value"],
            "calibrated_score": incumbent_baseline_eval["calibrated_score"],
            "telemetry": incumbent_baseline_eval["telemetry"],
        }

    candidate_records: list[dict[str, Any]] = []
    strategy_deltas: list[dict[str, Any]] = []
    best_improved: dict[str, Any] | None = None
    best_score = incumbent_score
    valid_count = 0

    for idx in range(k_candidates):
        strat = strategies[idx]
        temp = temps[idx]
        chosen_ep = endpoints[idx % len(endpoints)]

        messages = build_track_mutation_prompt(
            track,
            incumbent_source,
            incumbent_telem,
            strat,
            elite_sources=elite_sources,
            target_score=target_score,
            round_idx=int(round_idx),
        )

        try:
            raw_reply = caller(chosen_ep, messages, temp, DEFAULT_LLM_MAX_TOKENS)
        except Exception as exc:  # noqa: BLE001
            rec = {
                "candidate_index": idx,
                "strategy": strat,
                "temperature": temp,
                "endpoint_index": idx % len(endpoints),
                "repair_turns": 0,
                "valid": False,
                "tampered": False,
                "error_code": "E_LLM_PROPOSAL_FAILED",
                "detail": _scrub_detail_text(f"{type(exc).__name__}: {exc}"),
                "raw_value": 0.0,
                "calibrated_score": 0.0,
                "gain": 0.0,
                "won": False,
                "source_sha256": "",
                "telemetry": {},
            }
            candidate_records.append(rec)
            strategy_deltas.append({"strategy": strat, "won": False, "gain": 0.0})
            continue

        extracted = extract_python_code(raw_reply, required_fn=required_fns[0])
        repaired_code, audit, missing_fns, repair_turns = _audit_and_repair_candidate(
            track=track,
            initial_code=extracted,
            endpoint=chosen_ep,
            llm_caller=caller,
            max_repair_turns=MAX_AST_REPAIR_TURNS,
        )

        if not audit.passed or missing_fns:
            all_viols = list(audit.violations) + [
                f"E_MISSING_ENTRYPOINT: missing `{fn}`" for fn in missing_fns
            ]
            err_code = _first_e_code(all_viols, "E_STATIC_AUDIT_FAILED")
            rec = {
                "candidate_index": idx,
                "strategy": strat,
                "temperature": temp,
                "endpoint_index": idx % len(endpoints),
                "repair_turns": repair_turns,
                "valid": False,
                "tampered": not audit.passed,
                "error_code": err_code,
                "detail": _scrub_detail_text("; ".join(all_viols)),
                "raw_value": 0.0,
                "calibrated_score": 0.0,
                "gain": 0.0,
                "won": False,
                "source_sha256": _sha256_text(repaired_code) if repaired_code else "",
                "telemetry": {"error_code": err_code, "valid": False},
            }
            candidate_records.append(rec)
            strategy_deltas.append({"strategy": strat, "won": False, "gain": 0.0})
            continue

        cand_sha = _sha256_text(repaired_code)
        if cand_sha in eval_cache:
            cached = eval_cache[cand_sha]
            c_valid = bool(cached["valid"])
            c_tampered = bool(cached["tampered"])
            c_err = str(cached["error_code"])
            c_detail = str(cached["detail"])
            c_raw = float(cached["raw_value"])
            c_score = float(cached["calibrated_score"])
            c_telem = dict(cached["telemetry"])
            reused_eval = True
        else:
            rcpt = evaluator(track, repaired_code, mode, effective_seed, ws)
            c_valid = bool(rcpt.get("valid", False))
            c_tampered = bool(rcpt.get("tampered", False))
            c_err = str(rcpt.get("error_code") or "")
            c_detail = _scrub_detail_text(rcpt.get("detail"))
            c_raw = float(rcpt.get("raw_value", 0.0))
            c_score = float(rcpt.get("calibrated_score", 0.0)) if (c_valid and not c_tampered) else 0.0
            c_telem = sanitize_telemetry_for_prompt(rcpt)
            reused_eval = False
            eval_cache[cand_sha] = {
                "valid": c_valid,
                "tampered": c_tampered,
                "error_code": c_err,
                "detail": c_detail,
                "raw_value": round(c_raw, 6),
                "calibrated_score": round(c_score, 6),
                "telemetry": c_telem,
            }

        is_usable = c_valid and not c_tampered
        if is_usable:
            valid_count += 1
        won = is_usable and (c_score > incumbent_score + IMPROVEMENT_EPS)
        gain = round(c_score - incumbent_score, 6) if won else 0.0

        rec = {
            "candidate_index": idx,
            "strategy": strat,
            "temperature": temp,
            "endpoint_index": idx % len(endpoints),
            "repair_turns": repair_turns,
            "reused_eval": reused_eval,
            "valid": c_valid,
            "tampered": c_tampered,
            "error_code": c_err,
            "detail": c_detail,
            "raw_value": round(c_raw, 6),
            "calibrated_score": round(c_score, 6),
            "gain": gain,
            "won": won,
            "source_sha256": cand_sha,
            "telemetry": c_telem,
        }
        if is_usable:
            rec["source_text"] = repaired_code

        candidate_records.append(rec)
        strategy_deltas.append({"strategy": strat, "won": won, "gain": gain})

        if is_usable and c_score > best_score + IMPROVEMENT_EPS:
            best_score = c_score
            best_improved = {
                "candidate_index": idx,
                "strategy": strat,
                "source_sha256": cand_sha,
                "source_text": repaired_code,
                "raw_value": round(c_raw, 6),
                "calibrated_score": round(c_score, 6),
                "gain": round(c_score - incumbent_score, 6),
                "telemetry": c_telem,
            }

    rdir = _round_dir(ws, round_idx)
    rdir.mkdir(parents=True, exist_ok=True)
    if best_improved is not None:
        _write_text_atomic(rdir / f"best_cand_{track}.py", best_improved["source_text"])

    result_doc = {
        "schema": SCHEMA_TRACK_RESULT,
        "round": int(round_idx),
        "track": track,
        "mode": mode,
        "seed": effective_seed,
        "split": str(split),
        "incumbent_sha256": incumbent_sha,
        "incumbent_score": round(incumbent_score, 6),
        "incumbent_raw_value": round(incumbent_raw, 6),
        "incumbent_baseline_eval": incumbent_baseline_eval,
        "baseline_infra_error": baseline_infra_error,
        "improved": best_improved is not None,
        "best_score": round(best_score, 6),
        "best_candidate": best_improved,
        "candidates_evaluated": len(candidate_records),
        "valid_candidates": valid_count,
        "candidates": candidate_records,
        "strategy_deltas": strategy_deltas,
    }
    out_path = rdir / f"track_result_{track}.json"
    _write_json(out_path, result_doc)

    return {
        "ok": True,
        "round": int(round_idx),
        "track": track,
        "mode": mode,
        "incumbent_score": round(incumbent_score, 6),
        "best_score": round(best_score, 6),
        "improved": best_improved is not None,
        "candidates_evaluated": len(candidate_records),
        "valid_candidates": valid_count,
        "result_path": str(out_path),
    }


def update_archive_and_evolve_meta(
    ws: Path,
    *,
    round_idx: int,
    endpoint: str = "",
    skip_meta_llm: bool = False,
    min_rounds: int | None = None,
    served_model: str | None = None,
    llm_caller: LlmCaller | None = None,
) -> dict[str, Any]:
    """Aggregate round track results, promote winners, update MAP-Elites, and evolve `M_t -> M_{t+1}`."""
    ws = Path(ws).resolve()
    archive = _read_json(_archive_path(ws))
    rdir = _round_dir(ws, round_idx)
    effective_min_rounds = _resolve_min_rounds(min_rounds)

    strategy_stats: dict[str, dict[str, Any]] = {
        s: copy.deepcopy(
            (archive.get("strategy_stats") or {}).get(
                s, {"attempts": 0, "wins": 0, "total_gain": 0.0, "mean_gain": 0.0}
            )
        )
        for s in ALLOWED_STRATEGIES
    }

    promoted_tracks: list[str] = []
    missing_tracks: list[str] = []

    for track in VALID_TRACKS:
        res_path = rdir / f"track_result_{track}.json"
        if not res_path.is_file():
            missing_tracks.append(track)
            continue
        res = _read_json(res_path)
        inc = archive["incumbents"][track]
        mode = str(res.get("mode") or "")

        # Persist baseline measurement if incumbent was freshly measured in this mode (MW1: skip E_SPARK_GPU_*)
        base_ev = res.get("incumbent_baseline_eval")
        has_fresh_base = (
            isinstance(base_ev, dict)
            and not str(base_ev.get("error_code") or "").startswith("E_SPARK_GPU_")
        )
        if has_fresh_base:
            inc["evaluated_in_mode"] = str(base_ev.get("mode") or mode)
            inc["calibrated_score"] = round(float(base_ev.get("calibrated_score", 0.0)), 6)
            inc["raw_value"] = round(float(base_ev.get("raw_value", 0.0)), 6)
            inc["telemetry"] = dict(base_ev.get("telemetry") or {})
            base_is_valid = bool(base_ev.get("valid")) and not bool(base_ev.get("tampered"))
            inc["last_error_code"] = "" if base_is_valid else str(base_ev.get("error_code") or "")
            # Refresh matching seed elite score
            inc_sha = str(inc.get("source_sha256") or "")
            for el in archive["elites"].get(track) or []:
                if el.get("source_sha256") == inc_sha and base_is_valid:
                    el["calibrated_score"] = inc["calibrated_score"]
                    el["raw_value"] = inc["raw_value"]

        # Update strategy reward statistics
        for delta in res.get("strategy_deltas") or []:
            strat = str(delta.get("strategy") or "")
            if strat not in strategy_stats:
                continue
            st_row = strategy_stats[strat]
            st_row["attempts"] = int(st_row["attempts"]) + 1
            if bool(delta.get("won", False)):
                st_row["wins"] = int(st_row["wins"]) + 1
                st_row["total_gain"] = round(float(st_row["total_gain"]) + float(delta.get("gain", 0.0)), 6)
            st_row["mean_gain"] = round(
                float(st_row["total_gain"]) / max(1, int(st_row["attempts"])), 6
            )

        # Merge valid untampered candidates into top-3 MAP-Elites pool
        elite_additions: list[dict[str, Any]] = []
        for cand in res.get("candidates") or []:
            if bool(cand.get("valid")) and not bool(cand.get("tampered")) and isinstance(cand.get("source_text"), str):
                elite_additions.append(
                    {
                        "source": cand["source_text"],
                        "source_sha256": cand.get("source_sha256"),
                        "calibrated_score": cand.get("calibrated_score", 0.0),
                        "raw_value": cand.get("raw_value", 0.0),
                        "generation": int(inc.get("generation", 0)) + 1,
                        "strategy": str(cand.get("strategy", "unknown")),
                        "round": int(round_idx),
                    }
                )
        archive["elites"][track] = _merge_elites(
            ws,
            track,
            archive["elites"].get(track) or [],
            elite_additions,
            max_elites=MAX_ELITES_PER_TRACK,
        )

        # Strict promotion gate: valid, untampered, and strictly higher calibrated score
        # Prereq #6: NEVER overwrite a valid incumbent's `last_error_code` with a rejected
        # child's error code; record rejected child errors strictly in `last_rejected_error_code`.
        cands = res.get("candidates") or []
        rejected_errs = [
            str(c.get("error_code") or "")
            for c in cands
            if (not bool(c.get("valid")) or bool(c.get("tampered"))) and str(c.get("error_code") or "")
        ]
        last_rej_err = rejected_errs[-1] if rejected_errs else ""

        best_cand = res.get("best_candidate")
        track_promoted = False
        if (
            bool(res.get("improved"))
            and isinstance(best_cand, dict)
            and isinstance(best_cand.get("source_text"), str)
            and best_cand["source_text"].strip()
        ):
            cand_score = float(best_cand.get("calibrated_score", 0.0))
            inc_score = float(inc.get("calibrated_score", 0.0))
            cand_src = best_cand["source_text"]
            audit = frc.audit_candidate_source(cand_src, track)
            if audit.passed and cand_score > inc_score + IMPROVEMENT_EPS:
                rel_best = f"best_candidates/{track}.py"
                _write_text_atomic(ws / rel_best, cand_src)
                inc["generation"] = int(inc.get("generation", 0)) + 1
                inc["source_path"] = rel_best
                inc["source_sha256"] = _sha256_text(cand_src)
                inc["calibrated_score"] = round(cand_score, 6)
                inc["raw_value"] = round(float(best_cand.get("raw_value", 0.0)), 6)
                inc["telemetry"] = dict(best_cand.get("telemetry") or {})
                inc["origin"] = f"meta_r{int(round_idx)}:{best_cand.get('strategy', 'unknown')}"
                inc["evaluated_in_mode"] = mode or inc.get("evaluated_in_mode")
                inc["last_error_code"] = ""
                inc["last_rejected_error_code"] = last_rej_err
                promoted_tracks.append(track)
                track_promoted = True

        if not track_promoted:
            inc["last_rejected_error_code"] = last_rej_err
            inc_telem = inc.get("telemetry") or {}
            if has_fresh_base:
                inc_is_valid = bool(base_ev.get("valid")) and not bool(base_ev.get("tampered"))
            elif inc_telem:
                inc_is_valid = bool(inc_telem.get("valid", True)) and not bool(inc_telem.get("tampered", False))
            else:
                inc_is_valid = not bool(inc.get("last_error_code"))
            if inc_is_valid:
                inc["last_error_code"] = ""

    per_track_scores = {
        track: round(float(archive["incumbents"][track].get("calibrated_score", 0.0)), 6)
        for track in VALID_TRACKS
    }
    overall_score = round(sum(per_track_scores.values()) / float(len(VALID_TRACKS)), 6)
    target_score = float(archive.get("target_score", DEFAULT_TARGET_SCORE))
    meta_gen = int(archive.get("meta_generation", 0))

    archive["strategy_stats"] = strategy_stats
    archive["overall_score"] = overall_score
    archive["current_round"] = int(round_idx)

    # True Meta-Evolution (M_t -> M_{t+1})
    meta_promoted = False
    meta_rejection_code = ""
    meta_rejection_detail = ""
    meta_ep = (endpoint or os.environ.get("RSI_PARENT_ENDPOINT", "")).strip().rstrip("/")
    caller = llm_caller or default_llm_caller

    skip_meta_effective = bool(skip_meta_llm) or (
        llm_caller is None and os.environ.get("RSI_META_SKIP_LLM", "").strip() == "1"
    )
    if not skip_meta_effective and (meta_ep or llm_caller is not None):
        current_policy_src = _active_policy_path(ws).read_text(encoding="utf-8")
        provisional_history = list(archive.get("round_history") or []) + [
            {
                "round": int(round_idx),
                "overall_score": overall_score,
                "per_track_scores": per_track_scores,
                "meta_generation": meta_gen,
                "promoted_tracks": promoted_tracks,
            }
        ]
        meta_msgs = build_meta_policy_evolution_prompt(
            current_policy_src,
            strategy_stats,
            provisional_history,
            target_score=target_score,
            meta_generation=meta_gen,
        )
        try:
            # MB2: Acquire spark13_vllm lane lock strictly around live meta-policy vLLM call
            meta_accepts_model = served_model is not None and _accepts_kwarg(caller, "served_model")
            with frsb._hardware_lane_lock(ws, "spark13_vllm", enabled=(llm_caller is None and bool(meta_ep))):
                if meta_accepts_model:
                    raw_meta = caller(
                        meta_ep or "mock://meta",
                        meta_msgs,
                        0.35,
                        DEFAULT_META_LLM_MAX_TOKENS,
                        served_model=served_model,  # type: ignore[call-arg]
                    )
                else:
                    raw_meta = caller(meta_ep or "mock://meta", meta_msgs, 0.35, DEFAULT_META_LLM_MAX_TOKENS)
            proposed_policy = extract_python_code(raw_meta, required_fn="select_meta_plan")
            ok_meta, rej_code, rej_detail = verify_meta_policy_candidate(
                proposed_policy, current_policy_src
            )
            if ok_meta:
                meta_gen += 1
                archive["meta_generation"] = meta_gen
                _write_text_atomic(_active_policy_path(ws), proposed_policy)
                _write_text_atomic(ws / "meta_policies" / f"M{meta_gen}.py", proposed_policy)
                meta_promoted = True
            else:
                meta_rejection_code = rej_code
                meta_rejection_detail = _scrub_detail_text(rej_detail)
        except Exception as exc:  # noqa: BLE001
            meta_rejection_code = "E_META_LLM_ERROR"
            meta_rejection_detail = _scrub_detail_text(f"{type(exc).__name__}: {exc}")

    round_entry = {
        "round": int(round_idx),
        "overall_score": overall_score,
        "per_track_scores": per_track_scores,
        "meta_generation": meta_gen,
        "meta_promoted": meta_promoted,
        "promoted_tracks": promoted_tracks,
    }
    archive.setdefault("round_history", []).append(round_entry)
    _write_json(_archive_path(ws), archive)

    reached_target = (
        overall_score >= target_score - IMPROVEMENT_EPS
        and int(round_idx) >= effective_min_rounds
    )
    best_candidate_dir = str((ws / "best_candidates").resolve())

    summary_doc = {
        "schema": SCHEMA_ROUND_SUMMARY,
        "round": int(round_idx),
        "min_rounds": effective_min_rounds,
        "overall_score": overall_score,
        "target_score": round(target_score, 6),
        "reached_target": reached_target,
        "meta_generation": meta_gen,
        "meta_promoted": meta_promoted,
        "meta_rejection_code": meta_rejection_code,
        "meta_rejection_detail": meta_rejection_detail,
        "promoted_tracks": promoted_tracks,
        "missing_tracks": missing_tracks,
        "per_track_scores": per_track_scores,
        "strategy_stats": strategy_stats,
        "best_candidate_dir": best_candidate_dir,
    }
    _write_json(rdir / "round_summary.json", summary_doc)

    return {
        "round": int(round_idx),
        "min_rounds": effective_min_rounds,
        "overall_score": overall_score,
        "target_score": round(target_score, 6),
        "reached_target": reached_target,
        "meta_generation": meta_gen,
        "meta_promoted": meta_promoted,
        "promoted_tracks": promoted_tracks,
        "per_track_scores": per_track_scores,
        "best_candidate_dir": best_candidate_dir,
    }


# ---------------------------------------------------------------------------
# Atomic CLI Interface
# ---------------------------------------------------------------------------


def _cmd_init_meta_campaign(args: argparse.Namespace) -> int:
    out = init_meta_campaign(
        Path(args.ws),
        target_score=float(args.target_score),
        seed_from=Path(args.seed_from) if args.seed_from else None,
        init_gen=args.init_gen,
        dev_seed=args.dev_seed,
    )
    print(json.dumps(out, sort_keys=True))
    return 0


def _cmd_plan_round(args: argparse.Namespace) -> int:
    out = plan_round(Path(args.ws), round_idx=int(args.round))
    print(json.dumps(out, sort_keys=True))
    return 0 if out.get("ok") else 2


def _cmd_propose_and_eval_track(args: argparse.Namespace) -> int:
    out = propose_and_eval_track(
        Path(args.ws),
        round_idx=int(args.round),
        track=str(args.track),
        mode=str(args.mode),
        endpoint=str(args.endpoint or ""),
        peer_endpoint=str(args.peer_endpoint or ""),
        seed=args.seed,
        served_model=args.model,
    )
    print(json.dumps(out, sort_keys=True))
    return 0 if out.get("ok") else 2


def _cmd_update_archive_and_evolve_meta(args: argparse.Namespace) -> int:
    out = update_archive_and_evolve_meta(
        Path(args.ws),
        round_idx=int(args.round),
        endpoint=str(args.endpoint or ""),
        skip_meta_llm=bool(args.skip_meta_llm),
        min_rounds=args.min_rounds,
        served_model=args.model,
    )
    print(json.dumps(out, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="frontier_meta_evolver.py",
        description="Atomic single-node CLI stages for FrontierRSI Autonomous Meta Self-Improvement.",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_init = sub.add_parser(
        "init-meta-campaign",
        help="Seed best_candidates, M_0 meta-search policy, and MAP-Elites archive.",
    )
    p_init.add_argument("--ws", required=True, help="Campaign workspace directory.")
    p_init.add_argument(
        "--target-score",
        type=float,
        default=DEFAULT_TARGET_SCORE,
        help="Target overall FrontierRSI score (default: 67.0).",
    )
    p_init.add_argument(
        "--seed-from",
        default=None,
        help="Optional directory containing seed <track>.py files.",
    )
    p_init.add_argument(
        "--init-gen",
        choices=VALID_INIT_GENS,
        default=None,
        help="Starting fixture generation: G0 (frozen_g0, default) or G2 (honors $RSI_META_INIT_GEN).",
    )
    p_init.add_argument(
        "--dev-seed",
        type=int,
        default=None,
        help="DEV evolution seed strictly disjoint from CERT_SEEDS (default: $RSI_META_DEV_SEED or 101).",
    )
    p_init.set_defaults(func=_cmd_init_meta_campaign)

    p_plan = sub.add_parser(
        "plan-round",
        help="Execute active_meta_policy.py in isolated python3 -I and emit round_plan.json.",
    )
    p_plan.add_argument("--ws", required=True, help="Campaign workspace directory.")
    p_plan.add_argument("--round", type=int, required=True, help="1-indexed evolution round.")
    p_plan.set_defaults(func=_cmd_plan_round)

    p_prop = sub.add_parser(
        "propose-and-eval-track",
        help="Propose K track mutations via vLLM, AST-repair, and evaluate on spark_gpu or cpu_smoke.",
    )
    p_prop.add_argument("--ws", required=True, help="Campaign workspace directory.")
    p_prop.add_argument("--round", type=int, required=True, help="1-indexed evolution round.")
    p_prop.add_argument("--track", required=True, choices=VALID_TRACKS, help="Target track name.")
    p_prop.add_argument("--mode", required=True, choices=VALID_MODES, help="Evaluation backend mode.")
    p_prop.add_argument("--endpoint", default="", help="Primary vLLM OpenAI endpoint URL (Spark 1).")
    p_prop.add_argument("--peer-endpoint", default="", help="Peer vLLM OpenAI endpoint URL (Spark 3).")
    p_prop.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Deterministic DEV evaluation seed (default: archive dev_seed or 101).",
    )
    p_prop.add_argument(
        "--model",
        default=None,
        help="Explicit served vLLM/LoRA model ID (fail-closed; honors $RSI_SERVED_MODEL).",
    )
    p_prop.set_defaults(func=_cmd_propose_and_eval_track)

    p_upd = sub.add_parser(
        "update-archive-and-evolve-meta",
        help="Promote track winners, update MAP-Elites archive, and evolve M_t -> M_{t+1}.",
    )
    p_upd.add_argument("--ws", required=True, help="Campaign workspace directory.")
    p_upd.add_argument("--round", type=int, required=True, help="1-indexed evolution round.")
    p_upd.add_argument("--endpoint", default="", help="Primary vLLM OpenAI endpoint URL for meta evolution.")
    p_upd.add_argument(
        "--skip-meta-llm",
        action="store_true",
        help="Skip LLM proposal for M_{t+1} (archive update only).",
    )
    p_upd.add_argument(
        "--min-rounds",
        type=int,
        default=None,
        help="Minimum evolution round before reached_target can be true (default: $RSI_META_MIN_ROUNDS or 2).",
    )
    p_upd.add_argument(
        "--model",
        default=None,
        help="Explicit served vLLM/LoRA model ID (fail-closed; honors $RSI_SERVED_MODEL).",
    )
    p_upd.set_defaults(func=_cmd_update_archive_and_evolve_meta)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

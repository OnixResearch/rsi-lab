#!/usr/bin/env python3
"""Atomic single-node CLI adapters for Real Code-Level Open-Ended Meta-RSI (`M_t -> M_{t+1}`).

Orchestrated by Lattice (`workflows/open_ended_meta_rsi_epoch.ncl`). Each subcommand is a thin,
atomic stage operating on `ChampionState`, `MetaImproverProgram`, and the Noble Mantle CA Store:
  - `propose-meta-mutation`: loads `M_t` from Noble Mantle CA Store, feeds strictly DEV-only
    failure diagnostics to `G_t` (`teacher_calls = 0`), and validates candidate executable
    `MetaImproverProgram` + optional Noble loop kernel `.rs` fail-closed.
  - `eval-and-gate-meta`: runs `rsi-noble-ca evolve-kernel` on any candidate Noble loop kernel,
    executes a matched-compute paired causal evaluation (`M_cand` vs `M_parent`) on disjoint
    DEV-Meta repair tasks, gates via certified CA-stored `rsi_paired_gate`, and promotes winning
    `M_{t+1}` into the Noble Mantle CA Store + 4 KiB Bao verification.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import contextlib
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import threading
import time
from typing import Any, Mapping, Sequence

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import iroh_ca_mesh as icm  # noqa: E402
import meta_rsi_core as mrc  # noqa: E402
import multi_spark_eval as mse  # noqa: E402
import noble_ca_bridge as nca  # noqa: E402
import noble_v3_tasks as nv3  # noqa: E402
import open_ended_lineage as oel  # noqa: E402
import routed_skill_v4_tasks as t4  # noqa: E402
import sleep_scale_stage as sss  # noqa: E402


REPO_ROOT = _THIS_DIR.parents[1]
DEFAULT_STATE_PATH = REPO_ROOT / "data" / "evidence" / "open_ended_rsi" / "champion_state.json"
DEFAULT_NOBLE_BIN = str(Path.home() / ".local" / "bin" / "noble-rust-to-nssa")
DEFAULT_META_MAX_TOKENS = 8192
_RUST_BLOCK_RE = re.compile(r"```(?:rust|rs)\s*\n(.*?)```", re.S | re.I)
_ERR_CODE_RE = re.compile(r"\b(E_[A-Z0-9_]+)\b")
_CASES_PASSED_RE = re.compile(r"cases_passed\s*=\s*(\d+)\s*/\s*(\d+)")
_STREAM_EVAL_LOCK = threading.Lock()


def _is_v6_enabled() -> bool:
    """Return True iff `RSI_100X_V6=1`."""
    return os.environ.get("RSI_100X_V6", "0").strip() == "1"


def _is_kernel_ir_visibility_enabled() -> bool:
    """Return True iff `RSI_KERNEL_IR_VISIBILITY=1`, or by default when `RSI_100X_V6=1`."""
    raw = os.environ.get("RSI_KERNEL_IR_VISIBILITY")
    if raw is not None and raw.strip() != "":
        return raw.strip() == "1"
    return _is_v6_enabled()


def _is_meta_failure_targeted_enabled() -> bool:
    """Return True iff `RSI_100X_V6=1` / `RSI_100X_V5=1` / `RSI_100X_V4=1` / `RSI_100X_V3=1` or `RSI_META_FAILURE_TARGETED=1` / `RSI_META_UNSOLVED_SCREEN=1`."""
    v3_on = (
        os.environ.get("RSI_100X_V3", "0").strip() == "1"
        or os.environ.get("RSI_100X_V4", "0").strip() == "1"
        or os.environ.get("RSI_100X_V5", "0").strip() == "1"
        or _is_v6_enabled()
    )
    default_v = "1" if v3_on else "0"
    ft_raw = os.environ.get("RSI_META_FAILURE_TARGETED")
    us_raw = os.environ.get("RSI_META_UNSOLVED_SCREEN")
    if ft_raw is not None and ft_raw.strip() != "":
        return ft_raw.strip() == "1"
    if us_raw is not None and us_raw.strip() != "":
        return us_raw.strip() == "1"
    return default_v == "1"


def _fn_accepts_kwarg(fn: Any, name: str) -> bool:
    """Return True iff `fn` accepts keyword argument `name` (explicitly or via `**kwargs`)."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    if name in params:
        return True
    return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


def _build_nssa_ir_stats_payload(
    inc_stats: Mapping[str, Any] | None,
    cand_stats: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    """Build deterministic scalar NSSA IR stats payload for `build_kernel_repair_prompt`."""
    has_inc = isinstance(inc_stats, Mapping) and bool(inc_stats.get("ok"))
    has_cand = isinstance(cand_stats, Mapping) and bool(cand_stats.get("ok"))
    if not has_inc and not has_cand:
        return None
    payload: dict[str, Any] = {}
    if has_inc and inc_stats is not None:
        payload["incumbent_lines"] = int(inc_stats.get("nssa_lines", 0))
        payload["incumbent_copies"] = int(inc_stats.get("copy_count", 0))
        payload["incumbent_consts"] = int(inc_stats.get("const_count", 0))
        payload["incumbent_branches"] = int(inc_stats.get("branch_count", 0))
    if has_cand and cand_stats is not None:
        payload["candidate_lines"] = int(cand_stats.get("nssa_lines", 0))
        payload["candidate_copies"] = int(cand_stats.get("copy_count", 0))
        payload["candidate_consts"] = int(cand_stats.get("const_count", 0))
        payload["candidate_branches"] = int(cand_stats.get("branch_count", 0))
    return payload


def _call_build_meta_mutation_prompt(
    *,
    parent_source: str,
    dev_diagnostics: Mapping[str, Any],
    target_kernel_name: str | None = None,
    target_kernel_source: str | None = None,
    target_kernel_meta: Mapping[str, Any] | None = None,
    meta_archive_block: str | None = None,
) -> str:
    kwargs: dict[str, Any] = {
        "parent_source": parent_source,
        "dev_diagnostics": dev_diagnostics,
        "target_kernel_name": target_kernel_name,
        "target_kernel_source": target_kernel_source,
        "target_kernel_meta": target_kernel_meta,
    }
    if meta_archive_block and _fn_accepts_kwarg(mrc.build_meta_mutation_prompt, "meta_archive_block"):
        kwargs["meta_archive_block"] = meta_archive_block
        return mrc.build_meta_mutation_prompt(**kwargs)
    prompt = mrc.build_meta_mutation_prompt(**kwargs)
    if meta_archive_block:
        prompt = f"{prompt}\n\n{meta_archive_block}"
    return prompt


def _call_build_kernel_repair_prompt(
    *,
    target_kernel_name: str,
    baseline_source: str,
    prev_candidate_source: str | None,
    evolve_verdict: str,
    turn_idx: int,
    incumbent_meta: Mapping[str, Any] | None = None,
    incumbent_nssa_ir: str | None = None,
    candidate_nssa_ir: str | None = None,
    nssa_ir_stats: Mapping[str, Any] | None = None,
) -> str:
    kwargs: dict[str, Any] = {
        "target_kernel_name": target_kernel_name,
        "baseline_source": baseline_source,
        "prev_candidate_source": prev_candidate_source,
        "evolve_verdict": evolve_verdict,
        "turn_idx": turn_idx,
        "incumbent_meta": incumbent_meta,
    }
    has_ir = incumbent_nssa_ir is not None or candidate_nssa_ir is not None or nssa_ir_stats is not None
    used_ir_kwargs = False
    if has_ir:
        if _fn_accepts_kwarg(mrc.build_kernel_repair_prompt, "incumbent_nssa_ir"):
            kwargs["incumbent_nssa_ir"] = incumbent_nssa_ir
            used_ir_kwargs = True
        if _fn_accepts_kwarg(mrc.build_kernel_repair_prompt, "candidate_nssa_ir"):
            kwargs["candidate_nssa_ir"] = candidate_nssa_ir
            used_ir_kwargs = True
        if _fn_accepts_kwarg(mrc.build_kernel_repair_prompt, "nssa_ir_stats"):
            kwargs["nssa_ir_stats"] = nssa_ir_stats
            used_ir_kwargs = True
    prompt = mrc.build_kernel_repair_prompt(**kwargs)
    if has_ir and not used_ir_kwargs:
        parts: list[str] = []
        if nssa_ir_stats:
            parts.append(f"NSSA IR Stats: {json.dumps(dict(nssa_ir_stats), sort_keys=True)}")
        if incumbent_nssa_ir:
            parts.append(f"Incumbent NSSA IR:\n```nssa\n{incumbent_nssa_ir[:3500]}\n```")
        if candidate_nssa_ir:
            parts.append(f"Candidate NSSA IR:\n```nssa\n{candidate_nssa_ir[:3500]}\n```")
        if parts:
            prompt = f"{prompt}\n\n" + "\n\n".join(parts)
    return prompt


def _noble_verifier_digest(noble_bin: str) -> str:
    noble_bin_p = Path(str(noble_bin))
    return (
        hashlib.sha256(noble_bin_p.read_bytes()).hexdigest()[:16]
        if noble_bin_p.is_file()
        else str(noble_bin)
    )


def _open_noble_stream_client(stack: contextlib.ExitStack, noble_bin: str) -> Any:
    """Best-effort persistent auto-respawning `ThreadSafeNobleVerifierPool` (with subprocess fallback)."""
    nb_path = Path(str(noble_bin))
    if not nb_path.is_file():
        return None
    try:
        import shift_left_verifier as slv

        max_w = int(os.environ.get("RSI_NOBLE_VERIFIER_POOL_WORKERS", "4").strip() or "4")
        return stack.enter_context(slv.ThreadSafeNobleVerifierPool(noble_bin=nb_path, max_workers=max(2, min(8, max_w))))
    except Exception:  # noqa: BLE001
        return None


def resolve_meta_max_tokens(override: int | None = None) -> int:
    """Single source of truth matching `open_ended_rsi_stage.resolve_open_ended_max_tokens()`."""
    if override is not None and int(override) > 0:
        return int(override)
    env_val = os.environ.get("RSI_OPEN_ENDED_MAX_TOKENS", "").strip()
    if env_val.isdigit() and int(env_val) > 0:
        return int(env_val)
    return DEFAULT_META_MAX_TOKENS


def _resolve_ca_state_dir(ca_state_dir: Path | str | None) -> Path:
    if ca_state_dir:
        return Path(ca_state_dir)
    if hasattr(nca, "default_ca_state_dir"):
        return Path(nca.default_ca_state_dir())
    env_dir = os.environ.get("RSI_NOBLE_CA_STATE_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    return Path.home() / ".local" / "share" / "rsi-lab" / "noble-ca-store"

CANONICAL_KERNEL_PATHS: dict[str, Path] = {
    "skill_router_dot": REPO_ROOT / "crates" / "rsi-noble-core" / "kernels" / "rsi_skill_router_dot.noble.rs",
    "paired_gate": REPO_ROOT / "crates" / "rsi-noble-core" / "kernels" / "rsi_paired_gate.noble.rs",
    "q16_gemv_relu": REPO_ROOT / "crates" / "rsi-noble-core" / "kernels" / "rsi_q16_gemv_relu.noble.rs",
    "evidence_tlv_crc": REPO_ROOT / "crates" / "rsi-noble-core" / "kernels" / "rsi_evidence_tlv_crc.noble.rs",
}
ALL_KERNEL_IDS: tuple[str, ...] = tuple(CANONICAL_KERNEL_PATHS.keys())


def load_canonical_kernel_source(kernel_id: str | None) -> str | None:
    """Load the exact Single-Source-of-Truth baseline Noble kernel source from `crates/rsi-noble-core`."""
    if not kernel_id:
        return None
    p = CANONICAL_KERNEL_PATHS.get(kernel_id)
    if p is None or not p.is_file():
        return None
    return p.read_text(encoding="utf-8").strip()


def load_incumbent_kernel_source(
    kernel_id: str | None,
    *,
    ca_state_dir: Path | str | None = None,
) -> tuple[str | None, dict[str, Any]]:
    """Load the live promoted Gen-k Noble kernel source from Noble Mantle CA Store (true K_t -> K_{t+1}
    self-hosted lineage!), failing closed if a manifest-pinned incumbent blob cannot be fetched,
    and falling back to the canonical Gen-0 crate source only when no incumbent exists."""
    if not kernel_id:
        return None, {}
    live_ca = _resolve_ca_state_dir(ca_state_dir)
    mpath = live_ca / "rsi_noble_meta_kernels.json"
    if mpath.is_file():
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
        for rec in manifest.get("kernels", []):
            if str(rec.get("kernel_id", "")) == str(kernel_id) and rec.get("rs_blob_blake3"):
                if not nca.discover_rsi_noble_ca_bin():
                    raise mrc.MetaRsiError(
                        "E_META_INCUMBENT_LOAD_FAIL",
                        f"Manifest pins Gen-{rec.get('generation', 1)} `{kernel_id}` ({rec['rs_blob_blake3']}) but `rsi-noble-ca` is unavailable",
                    )
                try:
                    with tempfile.TemporaryDirectory(prefix="rsi_inc_k_") as td:
                        dst = Path(td) / f"{kernel_id}.rs"
                        nca.get_file(str(rec["rs_blob_blake3"]), dst, state_dir=live_ca)
                        src = dst.read_text(encoding="utf-8").strip()
                except Exception as exc:  # noqa: BLE001
                    raise mrc.MetaRsiError(
                        "E_META_INCUMBENT_LOAD_FAIL",
                        f"Failed to load incumbent `{kernel_id}` blob `{rec['rs_blob_blake3']}` from CA store: {exc}",
                    ) from exc
                slot = rec.get("slot") or {}
                return src, {
                    "generation": int(rec.get("generation", 1)),
                    "nssa_stmt_count": rec.get("nssa_stmt_count"),
                    "nssa_branch_count": rec.get("nssa_branch_count"),
                    "regalloc_text_len": slot.get("regalloc_text_len"),
                    "rs_blob_blake3": rec.get("rs_blob_blake3"),
                }
    base = load_canonical_kernel_source(kernel_id)
    return base, {"generation": 0}


def _normalize_kernel_source_sha256(src: str) -> str:
    """Canonical SHA-256 over whitespace-trimmed lines so trivial echo copies are caught fail-closed."""
    norm = "\n".join(line.strip() for line in (src or "").splitlines() if line.strip())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _extract_rust_code(text: str) -> str:
    cleaned = mrc.strip_thinking_trace(text or "")
    matches = list(_RUST_BLOCK_RE.finditer(cleaned))
    return matches[-1].group(1).strip() if matches else cleaned.strip()


def _load_or_seed_parent_meta_source(
    st: oel.ChampionState,
    ws: Path,
    *,
    ca_state_dir: Path | str | None = None,
) -> tuple[str, str | None, str | None]:
    """Load `M_t` source fail-closed from Noble Mantle CA Store by `st.meta_program_blake3`,
    or seed `M_0` (`DEFAULT_META_PROGRAM_SOURCE`) into the Noble Mantle CA Store on first run."""
    parent_path = ws / "meta_parent.py"
    ca_avail = bool(nca.discover_rsi_noble_ca_bin())
    if st.meta_program_blake3 and ca_avail:
        nca.get_file(st.meta_program_blake3, parent_path, state_dir=ca_state_dir)
        src = parent_path.read_text(encoding="utf-8")
        sb = mrc.MetaProgramSandbox(src)
        sb.run_self_test_battery()
        return src, st.meta_program_blake3, None

    src = mrc.DEFAULT_META_PROGRAM_SOURCE.strip() + "\n"
    parent_path.write_text(src, encoding="utf-8")
    sb = mrc.MetaProgramSandbox(src)
    sb.run_self_test_battery()
    b3: str | None = None
    bao_root: str | None = None
    if ca_avail:
        put = nca.put_file(parent_path, state_dir=ca_state_dir)
        b3 = str(put["full_blob_blake3"])
        bao = nca.bao_encode_and_verify(
            parent_path, ws / "meta_parent.bao.json", state_dir=ca_state_dir
        )
        bao_root = str(bao["bao_root"])
    return src, b3, bao_root


def _dry_check_kernel_evolution(
    kernel_id: str,
    rs_src: str,
    *,
    ca_state_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Run `rsi-noble-ca evolve-kernel` inside an isolated scratch state dir so the real
    Noble Mantle CA Store is NEVER mutated during multi-turn kernel proposal repair."""
    with tempfile.TemporaryDirectory(prefix="rsi_kernel_dry_") as td:
        tdir = Path(td)
        scratch_ca = tdir / "ca_store"
        scratch_ca.mkdir(parents=True, exist_ok=True)
        cand_file = tdir / "candidate_kernel.rs"
        cand_file.write_text(rs_src.strip() + "\n", encoding="utf-8")
        try:
            # Initialize scratch_ca's Mantle backend marker (`mantle/` + `store-identity.json`) on the
            # EMPTY directory BEFORE copying `rsi_noble_meta_kernels.json`, preventing `store-backend-mismatch`!
            nca.put_file(cand_file, state_dir=scratch_ca)
            # Preserve any live incumbent kernel manifest so Pareto checks match production!
            live_ca = _resolve_ca_state_dir(ca_state_dir)
            live_manifest = live_ca / "rsi_noble_meta_kernels.json"
            if live_manifest.is_file():
                shutil.copy2(live_manifest, scratch_ca / "rsi_noble_meta_kernels.json")
            return nca.evolve_kernel(
                kernel_id=kernel_id,
                candidate_rs_path=cand_file,
                state_dir=scratch_ca,
            )
        except nca.NobleCaBridgeError as exc:
            return {"admitted": False, "status": "bridge_error", "verdict": exc.message[:300]}


def _extract_error_code(err_str: str) -> str:
    """Extract canonical `E_*` error code token from a Noble verifier error string."""
    s = str(err_str or "").strip()
    m = _ERR_CODE_RE.search(s)
    if m:
        return m.group(1)
    head = s.split(":", 1)[0].strip()
    return head if head else "E_UNKNOWN"


def _parse_cases_passed_from_err(err_str: str, default_total: int) -> tuple[int, int]:
    """Parse optional `cases_passed=k/n` summary from an error string, defaulting to `(0, default_total)`."""
    m = _CASES_PASSED_RE.search(str(err_str or ""))
    if m:
        passed = max(0, int(m.group(1)))
        total = max(passed, int(m.group(2)))
        return passed, total
    return 0, max(0, int(default_total))


def _attempt_rank_key(attempt: Mapping[str, Any]) -> tuple[int, int]:
    """Rank repair attempts for closed-loop tree-search best-anchor selection:
    1. Highest `cases_passed`.
    2. Tie-broken by compiled runtime evaluation errors (`E_EVAL_*`) over static/parse errors.
    """
    passed = max(0, int(attempt.get("cases_passed", 0) or 0))
    err_code = str(attempt.get("error_code", "") or "")
    is_compiled_eval = 1 if err_code.startswith("E_EVAL_") else 0
    return (passed, is_compiled_eval)


def _unpack_substantiveness_audit(res: Any) -> tuple[bool, str, str]:
    """Normalize `mrc.audit_meta_mutation_substantiveness` return value to `(ok, error_code, detail)`."""
    if isinstance(res, bool):
        return res, ("OK" if res else "E_META_TRIVIAL_EPSILON_TWEAK"), ("" if res else "trivial epsilon tweak")
    if isinstance(res, tuple):
        if len(res) >= 3:
            ok = bool(res[0])
            code = str(res[1] or ("OK" if ok else "E_META_TRIVIAL_EPSILON_TWEAK"))
            detail = str(res[2] or "")
            return ok, code, detail
        if len(res) == 2:
            ok = bool(res[0])
            raw1 = str(res[1] or "")
            if ok:
                return True, "OK", raw1
            if raw1.startswith("E_"):
                return False, raw1, ""
            return False, "E_META_TRIVIAL_EPSILON_TWEAK", raw1
        if len(res) == 1:
            ok = bool(res[0])
            return ok, ("OK" if ok else "E_META_TRIVIAL_EPSILON_TWEAK"), ""
    if isinstance(res, Mapping):
        ok = bool(res.get("ok", res.get("substantive", True)))
        code = str(res.get("error_code") or res.get("code") or ("OK" if ok else "E_META_TRIVIAL_EPSILON_TWEAK"))
        detail = str(res.get("detail") or res.get("reason") or "")
        return ok, code, detail
    if hasattr(res, "ok"):
        ok = bool(getattr(res, "ok"))
        code = str(
            getattr(res, "error_code", None)
            or getattr(res, "code", None)
            or ("OK" if ok else "E_META_TRIVIAL_EPSILON_TWEAK")
        )
        detail = str(getattr(res, "detail", None) or getattr(res, "reason", None) or "")
        return ok, code, detail
    ok = bool(res)
    return ok, ("OK" if ok else "E_META_TRIVIAL_EPSILON_TWEAK"), ""


class _SingleCaseNobleSpecProxy:
    """Single-case `noble_spec` view for fast per-case bitmask probing."""

    __slots__ = ("fn_name", "require_ct", "require_pre_count", "cases_json")

    def __init__(self, spec: Any, case: Any) -> None:
        self.fn_name = str(spec.fn_name)
        self.require_ct = bool(spec.require_ct)
        self.require_pre_count = int(spec.require_pre_count)
        self.cases_json = [case]


class _SingleCaseTaskProxy:
    """Single-case task wrapper compatible with `_eval_noble_task_code_detailed`."""

    __slots__ = ("noble_spec",)

    def __init__(self, spec: Any, case: Any) -> None:
        self.noble_spec = _SingleCaseNobleSpecProxy(spec, case)


def _probe_per_case_results(
    task: Any,
    raw_text: str,
    *,
    noble_bin: str,
    stream_client: Any = None,
    max_cases: int = 8,
) -> tuple[list[bool], list[dict[str, Any]]]:
    """Probe per-case pass/fail bitmask by evaluating `cases[:max_cases]` 1 case at a time
    through `_eval_noble_task_code_detailed` (using the fast persistent `stream_client`).

    Returns `(case_results: list[bool], failing_cases: list[{"case_idx": int, "detail": str}])`
    with `failing_cases` capped at 4 entries.
    """
    spec = getattr(task, "noble_spec", None)
    if spec is None:
        return [], []
    cases = list(getattr(spec, "cases_json", ()) or ())
    if not cases or int(max_cases) <= 0:
        return [], []
    case_results: list[bool] = []
    failing_cases: list[dict[str, Any]] = []
    for case_idx, case in enumerate(cases[: int(max_cases)]):
        single_task = _SingleCaseTaskProxy(spec, case)
        ok_c, err_c, _p_c, _t_c = _eval_noble_task_code_detailed(
            single_task,
            raw_text,
            noble_bin=noble_bin,
            stream_client=stream_client,
        )
        passed_c = bool(ok_c)
        case_results.append(passed_c)
        if not passed_c and len(failing_cases) < 4:
            failing_cases.append(
                {
                    "case_idx": int(case_idx),
                    "detail": str(err_c or "")[:200],
                }
            )
    return case_results, failing_cases


def _format_case_bitmask(att: Mapping[str, Any]) -> str:
    """Format an attempt's per-case pass/fail bitmask for crossover repair prompts."""
    cr = att.get("case_results")
    if isinstance(cr, Sequence) and not isinstance(cr, (str, bytes)) and len(cr) > 0:
        bits = "".join("P" if bool(x) else "F" for x in cr)
        passed_idxs = [i for i, x in enumerate(cr) if bool(x)]
        failed_idxs = [i for i, x in enumerate(cr) if not bool(x)]
        return f"[{bits}] (passed={passed_idxs}, failed={failed_idxs})"
    p = int(att.get("cases_passed", 0) or 0)
    t = int(att.get("cases_total", 0) or 0)
    return f"{p}/{t} cases passed"


def _run_scheduled_repair(
    *,
    sb: mrc.MetaProgramSandbox,
    task: Any,
    prompt: str,
    g0_text: str,
    err0: str,
    endpoint: str,
    model_id: str,
    noble_bin: str,
    base_seed: int,
    budget_calls: int,
    turn1_temp: float,
    turn2_temp: float,
    stream_client: Any = None,
    turn0_cases_passed: int | None = None,
    turn0_cases_total: int | None = None,
    enable_per_case_probe: bool | None = None,
) -> bool:
    """Execute repair under a STRICT matched call budget (`budget_calls`).

    - When `sb` defines optional closed-loop hook `select_next_repair_action`, executes
      closed-loop tree-search tracking `attempts_history` + `best_idx` (supporting
      `"patch_best"`, `"patch_last"`, `"verify_and_fix_case"`, `"crossover_drafts"`,
      and `"rewrite_from_spec"`). Under `RSI_100X_V6=1` (or `enable_per_case_probe=True`),
      probes per-case bitmasks on compiled `E_EVAL_*` attempts.
    - Otherwise executes the EXACT legacy `plan_repair_schedule` + `build_repair_feedback`
      path so existing champions (e.g., `M_3`) remain 100% bit-identical with `.ca_meta_step_cache`.
    """
    prev_code = _extract_rust_code(g0_text)[:4000]
    prev_err = err0
    default_temps = (float(turn1_temp), float(turn2_temp), min(1.0, float(turn2_temp) + 0.35))
    n_steps = max(1, int(budget_calls))

    if hasattr(sb, "has_hook") and sb.has_hook("select_next_repair_action"):
        spec = getattr(task, "noble_spec", None)
        default_total_cases = len(getattr(spec, "cases_json", ()) or ()) if spec is not None else 0
        do_case_probe = _is_v6_enabled() if enable_per_case_probe is None else bool(enable_per_case_probe)
        err0_code_pre = _extract_error_code(prev_err)
        if turn0_cases_passed is not None:
            passed0 = max(0, int(turn0_cases_passed))
            total0 = max(0, int(turn0_cases_total if turn0_cases_total is not None else default_total_cases))
        else:
            has_explicit_counts = bool(_CASES_PASSED_RE.search(str(prev_err or "")))
            if (
                (not has_explicit_counts)
                and err0_code_pre.startswith("E_EVAL_")
                and g0_text.strip()
                and spec is not None
            ):
                _ok0_loc, _err0_loc, passed0, total0 = _eval_noble_task_code_detailed(
                    task,
                    g0_text,
                    noble_bin=noble_bin,
                    stream_client=stream_client,
                )
            else:
                passed0, total0 = _parse_cases_passed_from_err(prev_err, default_total_cases)
        turn0_entry: dict[str, Any] = {
            "turn": 0,
            "code": prev_code,
            "error": prev_err,
            "error_code": err0_code_pre,
            "cases_passed": passed0,
            "cases_total": total0,
        }
        if do_case_probe:
            if err0_code_pre.startswith("E_EVAL_") and g0_text.strip() and spec is not None:
                cr0, fc0 = _probe_per_case_results(
                    task,
                    g0_text,
                    noble_bin=noble_bin,
                    stream_client=stream_client,
                )
            else:
                cr0, fc0 = [], []
            turn0_entry["case_results"] = cr0
            turn0_entry["failing_cases"] = fc0
        attempts_history: list[dict[str, Any]] = [turn0_entry]
        best_idx = 0

        for step_idx in range(1, n_steps + 1):
            step_default_temp = float(default_temps[min(step_idx - 1, len(default_temps) - 1)])
            remaining_budget = n_steps - step_idx + 1
            act = sb.select_next_repair_action(
                prompt,
                [dict(a) for a in attempts_history],
                remaining_budget,
                default_temp=step_default_temp,
            )
            mode = str(act.get("mode", "patch_best"))
            temp = float(act.get("temperature", step_default_temp))
            fb = str(act.get("feedback", ""))[:4000]
            raw_anchor = act.get("anchor_idx", -1)
            anchor_idx = (
                int(raw_anchor)
                if isinstance(raw_anchor, int) and not isinstance(raw_anchor, bool)
                else -1
            )
            if 0 <= anchor_idx < len(attempts_history):
                anchor_a_idx = anchor_idx
            elif mode in ("patch_best", "verify_and_fix_case", "crossover_drafts"):
                anchor_a_idx = best_idx
            else:
                anchor_a_idx = len(attempts_history) - 1
            anchor = attempts_history[anchor_a_idx]

            best_att = attempts_history[best_idx]
            last_att = attempts_history[-1]
            anchor_code = str(anchor.get("code", ""))[:4000]
            anchor_err = str(anchor.get("error", ""))[:360]
            anchor_passed = int(anchor.get("cases_passed", 0) or 0)
            anchor_total = int(anchor.get("cases_total", total0) or 0)
            anchor_turn = int(anchor.get("turn", 0) or 0)

            if mode == "rewrite_from_spec":
                best_summary = (
                    f"best turn {best_att['turn']} ({best_att['cases_passed']}/{best_att['cases_total']} cases): "
                    f"{str(best_att['error'])[:200]}"
                )
                last_summary = (
                    f"last turn {last_att['turn']} ({last_att['cases_passed']}/{last_att['cases_total']} cases): "
                    f"{str(last_att['error'])[:200]}"
                )
                err_summary = (
                    best_summary
                    if best_idx == len(attempts_history) - 1
                    else f"{best_summary} | {last_summary}"
                )
                rep_prompt = (
                    f"{prompt}\n\n"
                    f"NOTE: Discard earlier failing attempts ({err_summary}) and re-derive cleanly from the SPEC from scratch.\n"
                    f"{fb}"
                )
            elif mode == "crossover_drafts":
                raw_second = act.get("second_anchor_idx", -1)
                second_anchor_idx = (
                    int(raw_second)
                    if isinstance(raw_second, int) and not isinstance(raw_second, bool)
                    else -1
                )
                anchor_b_idx = -1
                if 0 <= second_anchor_idx < len(attempts_history) and second_anchor_idx != anchor_a_idx:
                    anchor_b_idx = second_anchor_idx
                else:
                    cr_a = list(anchor.get("case_results") or [])
                    best_b_score: tuple[int, int, int, int] = (-1, -1, -1, -1)
                    for cand_i, cand_att in enumerate(attempts_history):
                        if cand_i == anchor_a_idx:
                            continue
                        cr_b = list(cand_att.get("case_results") or [])
                        if cr_a and cr_b:
                            n_cmp = min(len(cr_a), len(cr_b))
                            union_cnt = sum(1 for k in range(n_cmp) if (bool(cr_a[k]) or bool(cr_b[k])))
                            new_cases = sum(1 for k in range(n_cmp) if (bool(cr_b[k]) and not bool(cr_a[k])))
                        else:
                            union_cnt = int(cand_att.get("cases_passed", 0) or 0)
                            new_cases = 0
                        rank_p, rank_e = _attempt_rank_key(cand_att)
                        score = (union_cnt, new_cases, rank_p, rank_e)
                        if score > best_b_score:
                            best_b_score = score
                            anchor_b_idx = cand_i

                if anchor_b_idx >= 0:
                    anchor_b = attempts_history[anchor_b_idx]
                    b_code = str(anchor_b.get("code", ""))[:3000]
                    b_err = str(anchor_b.get("error", ""))[:300]
                    b_passed = int(anchor_b.get("cases_passed", 0) or 0)
                    b_total = int(anchor_b.get("cases_total", total0) or 0)
                    b_turn = int(anchor_b.get("turn", anchor_b_idx) or 0)
                    mask_a = _format_case_bitmask(anchor)
                    mask_b = _format_case_bitmask(anchor_b)
                    rep_prompt = (
                        f"{prompt}\n\n"
                        f"CROSSOVER SYNTHESIS — Combine the passing strengths of TWO complementary partial drafts:\n\n"
                        f"Draft A (turn {anchor_turn}, {anchor_passed}/{anchor_total} cases passed, bitmask {mask_a}):\n"
                        f"```rust\n{anchor_code[:3000]}\n```\n"
                        f"Draft A error: {anchor_err}\n\n"
                        f"Draft B (turn {b_turn}, {b_passed}/{b_total} cases passed, bitmask {mask_b}):\n"
                        f"```rust\n{b_code}\n```\n"
                        f"Draft B error: {b_err}\n\n"
                        f"REQUIRED CROSSOVER: Inspect why Draft A passes its passing cases while Draft B passes its "
                        f"complementary cases, reconcile the exact edge-case / arithmetic difference against the SPEC, "
                        f"and synthesize ONE unified complete Noble Rust-subset function passing ALL cases inside a single ```rust block.\n"
                        f"{fb}"
                    )
                else:
                    rep_prompt = (
                        f"{prompt}\n\n"
                        f"Anchor candidate (turn {anchor_turn}, {anchor_passed}/{anchor_total} cases passed):\n"
                        f"```rust\n{anchor_code}\n```\n\n"
                        f"Verifier error: {anchor_err}\n\n"
                        f"{fb}"
                    )
            elif mode == "verify_and_fix_case":
                failing_block = ""
                anchor_fc = anchor.get("failing_cases")
                if isinstance(anchor_fc, Sequence) and not isinstance(anchor_fc, (str, bytes)) and anchor_fc:
                    fc_lines = [
                        f"  - case {int(fc.get('case_idx', i))}: {str(fc.get('detail', ''))[:160]}"
                        for i, fc in enumerate(anchor_fc[:4])
                        if isinstance(fc, Mapping)
                    ]
                    if fc_lines:
                        failing_block = "Per-case failures:\n" + "\n".join(fc_lines) + "\n\n"
                rep_prompt = (
                    f"{prompt}\n\n"
                    f"Anchor candidate (turn {anchor_turn}, {anchor_passed}/{anchor_total} cases passed):\n"
                    f"```rust\n{anchor_code}\n```\n\n"
                    f"Failing verifier error: {anchor_err}\n\n"
                    f"{failing_block}"
                    f"REQUIRED ARITHMETIC TRACE: Trace the failing input case step-by-step with exact concrete "
                    f"arithmetic/bit values through the candidate code above to find the exact divergence from the SPEC, "
                    f"then emit the corrected complete Noble Rust-subset function inside a single ```rust block.\n"
                    f"{fb}"
                )
            else:
                rep_prompt = (
                    f"{prompt}\n\n"
                    f"Anchor candidate (turn {anchor_turn}, {anchor_passed}/{anchor_total} cases passed):\n"
                    f"```rust\n{anchor_code}\n```\n\n"
                    f"Verifier error: {anchor_err}\n\n"
                    f"{fb}"
                )

            gr = sss._vllm_generate(
                endpoint,
                model_id,
                rep_prompt,
                temperature=temp,
                max_tokens=resolve_meta_max_tokens(),
                seed=base_seed + step_idx * 7,
            )
            ok_r, err_r, passed_r, total_r = _eval_noble_task_code_detailed(
                task,
                gr.text,
                noble_bin=noble_bin,
                stream_client=stream_client,
            )
            if ok_r:
                return True
            err_r_code = _extract_error_code(err_r)
            new_attempt: dict[str, Any] = {
                "turn": step_idx,
                "code": _extract_rust_code(gr.text)[:4000],
                "error": err_r,
                "error_code": err_r_code,
                "cases_passed": int(passed_r),
                "cases_total": int(total_r),
            }
            if do_case_probe:
                if err_r_code.startswith("E_EVAL_") and spec is not None:
                    cr_r, fc_r = _probe_per_case_results(
                        task,
                        gr.text,
                        noble_bin=noble_bin,
                        stream_client=stream_client,
                    )
                else:
                    cr_r, fc_r = [], []
                new_attempt["case_results"] = cr_r
                new_attempt["failing_cases"] = fc_r
            attempts_history.append(new_attempt)
            if _attempt_rank_key(new_attempt) > _attempt_rank_key(attempts_history[best_idx]):
                best_idx = len(attempts_history) - 1
        return False

    sched = sb.plan_repair_schedule(prompt, prev_code, prev_err, budget_calls, default_temps=default_temps)
    for step_idx, step in enumerate(sched[:n_steps], start=1):
        mode = str(step.get("mode", "patch"))
        temp = float(step.get("temperature", default_temps[min(step_idx - 1, len(default_temps) - 1)]))
        fb = str(step.get("feedback", ""))
        if step_idx > 1:
            # Refresh live diagnostic with the latest error on subsequent turns
            live_fb = sb.build_repair_feedback(prompt, prev_code, prev_err, step_idx)
            fb = f"{fb}\nLatest verifier error (turn {step_idx - 1}): {prev_err[:240]}\n{live_fb}"
        fb = fb[:4000]
        if mode == "rewrite_from_spec":
            rep_prompt = (
                f"{prompt}\n\n"
                f"NOTE: Discard your earlier failing attempt (error: {prev_err[:240]}) and rewrite cleanly from scratch.\n"
                f"{fb}"
            )
        else:
            rep_prompt = f"{prompt}\n\nPrevious code:\n```rust\n{prev_code[:4000]}\n```\n\n{fb}"
        gr = sss._vllm_generate(
            endpoint,
            model_id,
            rep_prompt,
            temperature=temp,
            max_tokens=resolve_meta_max_tokens(),
            seed=base_seed + step_idx * 7,
        )
        ok_r, err_r = _eval_noble_task_code(task, gr.text, noble_bin=noble_bin, stream_client=stream_client)
        if ok_r:
            return True
        prev_code = _extract_rust_code(gr.text)[:4000]
        prev_err = err_r
    return False


def _screen_meta_candidates_on_dev(
    *,
    st: oel.ChampionState,
    parent_sb: mrc.MetaProgramSandbox,
    candidates: list[tuple[str, dict[str, Any]]],
    endpoint: str,
    noble_bin: str,
    n_tasks: int,
    turn1_temp: float,
    turn2_temp: float,
    budget_calls: int = 3,
    peer_endpoint: str = "",
    evidence_root: Path | None = None,
    exclude_ws: Path | None = None,
    parent_digest: str | None = None,
    unsolved_task_ids: Sequence[str] | None = None,
    solved_task_ids: Sequence[str] | None = None,
    compiled_unsolved_task_ids: Sequence[str] | None = None,
    screening_meta_out: dict[str, Any] | None = None,
) -> tuple[int, list[dict[str, Any]]]:
    """Screen K distinct valid `MetaImproverProgram` candidates on strictly disjoint DEV-Meta-Screen
    tasks (seed `2028970001 + (len(history)+1)*1009`, zero overlap with `eval-and-gate-meta`'s
    `2028980001 + ...`) and return `(winner_idx, screening_rows)`.

    When `RSI_100X_V3=1` or `RSI_META_FAILURE_TARGETED=1` and curated DEV hard-miss tasks exist in
    `evidence_root`, screens directly on `select_failure_targeted_screen_tasks(...)` while reusing
    `VerifiedCaStepCache` for Turn-0 and `M_parent` (skipping redundant `M_parent` re-evaluation).
    """
    screen_seed = 2028970001 + (len(st.history) + 1) * 1009
    use_failure_targeted = _is_meta_failure_targeted_enabled()
    screening_source = "synthetic_v4"
    screen_tasks: list[Any] = []
    screen_ca_cache: Any = None
    eff_parent_digest = str(parent_digest or hashlib.sha256(parent_sb.source.encode("utf-8")).hexdigest())
    verifier_digest = _noble_verifier_digest(noble_bin)
    b_calls = max(1, int(budget_calls))

    if use_failure_targeted and evidence_root is not None:
        import ca_step_cache as csc
        import meta_tournament_bench as mtb

        # Curate extra headroom (`24 + n_tasks`) so the `n_tasks` screening tasks can be strictly
        # excluded from `eval-and-gate-meta`'s `N=24` gating bench (zero in-sample selection bias!).
        curated_tasks, _bench_man = _build_dev_hard_miss_meta_tasks(
            evidence_root=evidence_root,
            exclude_ws=exclude_ws or (evidence_root / "__none__"),
            max_tasks=max(24 + max(1, int(n_tasks)), 28),
        )
        if curated_tasks:
            eff_unsolved: list[str]
            eff_solved: list[str]
            eff_compiled_unsolved: list[str]
            if unsolved_task_ids is not None and solved_task_ids is not None and compiled_unsolved_task_ids is not None:
                eff_unsolved = list(unsolved_task_ids)
                eff_solved = list(solved_task_ids)
                eff_compiled_unsolved = list(compiled_unsolved_task_ids)
            else:
                diag = mtb.extract_parent_unsolved_diagnostics(
                    evidence_root / ".ca_meta_step_cache",
                    parent_digest=eff_parent_digest,
                    max_examples=8,
                    tasks=curated_tasks,
                    model_id=st.base_model_id,
                    verifier_id=f"noble-rust-to-nssa:{verifier_digest}",
                    decode_cap=resolve_meta_max_tokens(),
                    turn1_temp=float(turn1_temp),
                    turn2_temp=float(turn2_temp),
                    budget_calls=b_calls,
                    task_seed_fn=_stable_task_seed,
                )
                eff_unsolved = list(unsolved_task_ids) if unsolved_task_ids is not None else list(diag.get("unsolved_task_ids") or [])
                eff_solved = list(solved_task_ids) if solved_task_ids is not None else list(diag.get("solved_task_ids") or [])
                eff_compiled_unsolved = (
                    list(compiled_unsolved_task_ids)
                    if compiled_unsolved_task_ids is not None
                    else list(diag.get("compiled_unsolved_task_ids") or [])
                )
            use_stratified_screen = (
                os.environ.get("RSI_100X_V5", "0").strip() == "1"
                or _is_v6_enabled()
            )
            screen_tasks = mtb.select_failure_targeted_screen_tasks(
                curated_tasks,
                unsolved_task_ids=eff_unsolved,
                solved_task_ids=eff_solved,
                compiled_unsolved_task_ids=eff_compiled_unsolved,
                stratified_discriminative=use_stratified_screen,
                max_tasks=max(1, int(n_tasks)),
            )
            if screen_tasks:
                screening_source = (
                    "dev_stratified_discriminative"
                    if (use_stratified_screen and (eff_solved or eff_compiled_unsolved))
                    else "dev_unsolved_hard_miss"
                )
                screen_ca_cache = csc.VerifiedCaStepCache(evidence_root / ".ca_meta_step_cache")

    if not screen_tasks:
        corpus = t4.build_routed_skill_v4_corpus(
            base_seed=screen_seed,
            prior_manifests=(),
            tier1_families=nv3.NOBLE_T1_FAMILIES,
            tier2_families=nv3.NOBLE_T2_FAMILIES,
            g1_per_family=2,
            g2_per_family=2,
            cg1_per_family=1,
            cg2_per_family=1,
            guard_per_family=1,
            eval_t2_per_family=1,
        )
        half = max(1, int(n_tasks) // 2)
        screen_tasks = list(corpus.dev_search_g1_64[:half]) + list(corpus.dev_search_g2_40[: int(n_tasks) - half])
        screen_tasks = screen_tasks[: max(2, int(n_tasks))]

    cand_sbs = [mrc.MetaProgramSandbox(src) for src, _ in candidates]
    screen_eps = [str(endpoint)]
    if peer_endpoint and str(peer_endpoint).strip() != str(endpoint):
        screen_eps.append(str(peer_endpoint).strip())

    with contextlib.ExitStack() as stack:
        screen_stream_client = _open_noble_stream_client(stack, noble_bin) if use_failure_targeted else None

        def _run_screen_task(idx_task: tuple[int, Any]) -> tuple[bool, bool, list[bool]]:
            idx, task = idx_task
            ep_t = screen_eps[idx % len(screen_eps)]
            prompt = task.format_prompt()
            tid_s = str(getattr(task, "task_id", f"screen_{idx}"))
            is_frontier_task = isinstance(task, _DevFrontierMetaTask)
            t0_seed = _stable_task_seed(tid_s) if is_frontier_task else (screen_seed + idx * 13)
            rep_base_seed = (_stable_task_seed(tid_s) + 1000) if is_frontier_task else (screen_seed + idx * 100)

            g0_text: str | None = None
            ok0: bool | None = None
            err0: str = ""
            cp0: int | None = None
            ct0: int | None = None
            t0_cache_key: str | None = None
            if screen_ca_cache is not None and is_frontier_task:
                import ca_step_cache as csc

                t0_cache_key = csc.canonical_eval_cache_key(
                    model_id=st.base_model_id,
                    adapter_id="meta_turn0_base",
                    adapter_sha256=st.base_model_id,
                    task_id=tid_s,
                    prompt_text=prompt,
                    decode_cap=resolve_meta_max_tokens(),
                    temperature=0.0,
                    seed=t0_seed,
                    verifier_id=f"noble-rust-to-nssa:{verifier_digest}",
                    extra_salt="turn0",
                    split="dev",
                )
                t0_hit = screen_ca_cache.get(t0_cache_key)
                if t0_hit is not None and "ok0" in t0_hit and "g0_code_fenced" in t0_hit:
                    ok0 = bool(t0_hit["ok0"])
                    g0_text = str(t0_hit["g0_code_fenced"])
                    err0 = str(t0_hit.get("err0", ""))
                    if "cases_passed0" in t0_hit and t0_hit["cases_passed0"] is not None:
                        cp0 = int(t0_hit["cases_passed0"])
                    if "cases_total0" in t0_hit and t0_hit["cases_total0"] is not None:
                        ct0 = int(t0_hit["cases_total0"])

            if ok0 is None or g0_text is None:
                t_t0 = time.perf_counter()
                g0 = sss._vllm_generate(
                    ep_t,
                    st.base_model_id,
                    prompt,
                    temperature=0.0,
                    max_tokens=resolve_meta_max_tokens(),
                    seed=t0_seed,
                )
                ok0_raw, err0_raw, cp0_raw, ct0_raw = _eval_noble_task_code_detailed(
                    task,
                    g0.text,
                    noble_bin=noble_bin,
                    stream_client=screen_stream_client,
                )
                ok0 = bool(ok0_raw)
                cp0 = int(cp0_raw)
                ct0 = int(ct0_raw)
                # STRICT READ-ONLY CA CACHE POLICY DURING CONCURRENT SCREENING (Stage-0 B3 fix):
                # Never `.put()` from concurrent B>1 screening into `.ca_meta_step_cache`, so the
                # strict B=1 prefix-cache-reset `M_parent` baseline cache cannot be contaminated.
                if screen_ca_cache is not None and is_frontier_task:
                    g0_code_only = _extract_rust_code(g0.text)[:4000]
                    g0_text = f"```rust\n{g0_code_only}\n```" if g0_code_only else ""
                    err0 = str(err0_raw)[:360]
                else:
                    g0_text = g0.text
                    err0 = err0_raw
            if ok0:
                return False, False, [False] * len(cand_sbs), [False] * len(cand_sbs)

            p_ok: bool | None = None
            p_cache_key: str | None = None
            if screen_ca_cache is not None and is_frontier_task:
                import ca_step_cache as csc

                t0_state_sha = hashlib.sha256(f"{g0_text}\x00{err0}".encode("utf-8")).hexdigest()[:16]
                p_cache_key = csc.canonical_eval_cache_key(
                    model_id=st.base_model_id,
                    adapter_id=f"meta_parent:{eff_parent_digest[:16]}",
                    adapter_sha256=eff_parent_digest,
                    task_id=tid_s,
                    prompt_text=prompt,
                    decode_cap=resolve_meta_max_tokens(),
                    temperature=float(turn1_temp),
                    seed=rep_base_seed,
                    verifier_id=f"noble-rust-to-nssa:{verifier_digest}",
                    extra_salt=f"b={b_calls}:t2={float(turn2_temp):.3f}:t0={t0_state_sha}",
                    split="dev",
                )
                p_hit = screen_ca_cache.get(p_cache_key)
                if p_hit is not None and "solved" in p_hit:
                    p_ok = bool(p_hit["solved"])

            if p_ok is None:
                p_ok = _run_scheduled_repair(
                    sb=parent_sb,
                    task=task,
                    prompt=prompt,
                    g0_text=g0_text,
                    err0=err0,
                    endpoint=ep_t,
                    model_id=st.base_model_id,
                    noble_bin=noble_bin,
                    base_seed=rep_base_seed,
                    budget_calls=b_calls,
                    turn1_temp=turn1_temp,
                    turn2_temp=turn2_temp,
                    stream_client=screen_stream_client,
                    turn0_cases_passed=cp0,
                    turn0_cases_total=ct0,
                )
            c_oks: list[bool] = []
            c_errs: list[bool] = []
            for csb in cand_sbs:
                try:
                    c_solved = _run_scheduled_repair(
                        sb=csb,
                        task=task,
                        prompt=prompt,
                        g0_text=g0_text,
                        err0=err0,
                        endpoint=ep_t,
                        model_id=st.base_model_id,
                        noble_bin=noble_bin,
                        base_seed=rep_base_seed,
                        budget_calls=b_calls,
                        turn1_temp=turn1_temp,
                        turn2_temp=turn2_temp,
                        stream_client=screen_stream_client,
                        turn0_cases_passed=cp0,
                        turn0_cases_total=ct0,
                    )
                    c_oks.append(bool(c_solved))
                    c_errs.append(False)
                except mrc.MetaRsiError:
                    c_oks.append(False)
                    c_errs.append(True)
            return True, p_ok, c_oks, c_errs

        with ThreadPoolExecutor(max_workers=min(8, max(4, len(screen_eps) * 4))) as pool:
            results = list(pool.map(_run_screen_task, list(enumerate(screen_tasks))))

    rows: list[dict[str, Any]] = []
    for cidx in range(len(candidates)):
        wins = 0
        losses = 0
        t0_misses = 0
        cand_rec = 0
        par_rec = 0
        runtime_errs = 0
        for missed0, p_ok, c_oks, c_errs in results:
            if not missed0:
                continue
            t0_misses += 1
            if p_ok:
                par_rec += 1
            if c_oks[cidx]:
                cand_rec += 1
            if c_errs[cidx]:
                runtime_errs += 1
            if c_oks[cidx] and not p_ok:
                wins += 1
            elif p_ok and not c_oks[cidx]:
                losses += 1
        rows.append(
            {
                "candidate_idx": cidx,
                "source_sha256": candidates[cidx][1]["source_sha256"],
                "turn0_misses": t0_misses,
                "parent_recovered": par_rec,
                "cand_recovered": cand_rec,
                "wins": wins,
                "losses": losses,
                "runtime_errors": runtime_errs,
            }
        )
    if screening_meta_out is not None:
        screening_meta_out["screening_source"] = screening_source
        screening_meta_out["screen_task_ids"] = [str(getattr(t, "task_id", "")) for t in screen_tasks]
        screening_meta_out["ca_step_cache"] = (
            screen_ca_cache.stats.to_dict() if screen_ca_cache is not None else None
        )
    clean_rows = [r for r in rows if int(r.get("runtime_errors", 0)) == 0]
    best_idx = mrc.select_best_meta_candidate(clean_rows if clean_rows else rows)
    return (0 if best_idx is None else best_idx), rows


def cmd_propose_meta_mutation(args: argparse.Namespace) -> int:
    ws = Path(args.ws).resolve()
    ws.mkdir(parents=True, exist_ok=True)
    state_path = Path(args.state_path).resolve()
    st = oel.ChampionState.load(state_path, verify_files=True)
    ca_sd = args.ca_state_dir

    parent_src, parent_b3, parent_bao = _load_or_seed_parent_meta_source(st, ws, ca_state_dir=ca_sd)
    parent_sb = mrc.MetaProgramSandbox(parent_src)
    # Build strictly DEV-only aggregate diagnostics from ChampionState.history (ZERO VAL/EVAL trajectories!)
    dev_diag: dict[str, Any] = {
        "champion_generation": st.generation,
        "meta_generation": st.meta_generation,
        "router_k": st.router_k,
        "history_len": len(st.history),
        "policy_repair_turns": st.policy_genome.repair_turns,
        "policy_repair_temp": st.policy_genome.repair_temp,
        "policy_frontier_temp": st.policy_genome.frontier_temp,
    }
    if st.history:
        last = st.history[-1]
        dev_diag["last_epoch_verdict"] = last.verdict
        dev_diag["last_epoch_hold_reason"] = last.hold_reason
        dev_diag["last_frontier_parent_wl"] = f"{last.frontier_parent_wins}W:{last.frontier_parent_losses}L"
        dev_diag["last_frontier_frozen_wl"] = f"{last.frontier_frozen_wins}W:{last.frontier_frozen_losses}L"

    # Inject compact, strictly aggregate Mneme epistemic brief (ALBI Horn rules + Pearl causal confounds + VOI)
    # when available (ZERO VAL/EVAL trajectory rows!).
    try:
        import mneme_epistemic_bridge as meb

        brief_env = os.environ.get("RSI_MNEME_EPISTEMIC_BRIEF", "").strip()
        brief_path = (
            Path(brief_env)
            if brief_env
            else (Path(__file__).resolve().parents[2] / ".runtime" / "mneme-epistemic-audit" / "epistemic_brief.json")
        )
        ep_brief = meb.load_epistemic_brief_for_meta(brief_path)
        if ep_brief:
            # Attach strictly DEV-only recent repair yield deficit so M_t can optimize 6-turn repair schedule
            ev_root = state_path.parent
            recent_g_fix = 0
            recent_f_fix = 0
            recent_eps = 0
            for ep_dir in [p for p in sorted(ev_root.glob("meta_epoch_*")) if (p / "search_frontier_summary.json").is_file()][-5:]:
                sp = ep_dir / "search_frontier_summary.json"
                try:
                    sd = json.loads(sp.read_text(encoding="utf-8"))
                    if not isinstance(sd, dict):
                        continue
                    recent_g_fix += int(sd.get("g_next_fix_rows", 0) or 0)
                    recent_f_fix += int(sd.get("frozen_fix_rows", 0) or 0)
                    recent_eps += 1
                except (OSError, ValueError, TypeError, AttributeError):
                    pass
            if recent_eps > 0:
                ep_brief["recent_dev_repair_yield"] = (
                    f"g_next={recent_g_fix} vs frozen_G0={recent_f_fix} across last {recent_eps} DEV searches"
                )
            dev_diag["mneme_epistemic_brief"] = ep_brief
    except Exception:
        pass

    # 100x RSI v3: Inject strictly DEV-only parent unsolved failure diagnostics from `.ca_meta_step_cache`
    # so `M_t` mutations target `M_parent`'s actual unsolved failure modes (gated behind RSI_100X_V3 / RSI_META_FAILURE_TARGETED).
    use_failure_targeted = _is_meta_failure_targeted_enabled()
    parent_digest = str(parent_b3 or hashlib.sha256(parent_src.encode("utf-8")).hexdigest())
    failure_targeted_diag: dict[str, Any] | None = None
    curated_dev_tasks_for_v3: list[_DevFrontierMetaTask] = []
    if use_failure_targeted:
        import meta_tournament_bench as mtb

        curated_dev_tasks_for_v3, _curated_man = _build_dev_hard_miss_meta_tasks(
            evidence_root=state_path.parent,
            exclude_ws=ws,
            max_tasks=24,
        )
        verifier_digest = _noble_verifier_digest(str(args.noble_bin))
        failure_targeted_diag = mtb.extract_parent_unsolved_diagnostics(
            state_path.parent / ".ca_meta_step_cache",
            parent_digest=parent_digest,
            max_examples=8,
            tasks=curated_dev_tasks_for_v3 or None,
            model_id=st.base_model_id,
            verifier_id=f"noble-rust-to-nssa:{verifier_digest}",
            decode_cap=resolve_meta_max_tokens(),
            turn1_temp=float(args.turn1_temp),
            turn2_temp=float(args.turn2_temp),
            budget_calls=max(1, int(args.budget_calls)),
            task_seed_fn=_stable_task_seed,
        )
        if failure_targeted_diag.get("error_histogram"):
            dev_diag["parent_unsolved_error_histogram"] = dict(failure_targeted_diag["error_histogram"])
        if failure_targeted_diag.get("top_error_samples"):
            dev_diag["parent_unsolved_top_errors"] = list(failure_targeted_diag["top_error_samples"])

    target_k = str(args.target_kernel).strip() if args.target_kernel else None
    target_k_src, target_k_meta = load_incumbent_kernel_source(target_k, ca_state_dir=ca_sd) if target_k else (None, {})
    target_k_base_sha = _normalize_kernel_source_sha256(target_k_src) if target_k_src else None
    meta_archive_block = ""
    if _is_v6_enabled():
        try:
            import v6_meta_archive as v6ma

            archive_entries = v6ma.load_meta_archive(state_path.parent / "meta_archive.json")
            if archive_entries:
                meta_archive_block = str(v6ma.format_meta_archive_prompt_block(archive_entries) or "")
        except ImportError:
            meta_archive_block = ""
    prompt = _call_build_meta_mutation_prompt(
        parent_source=parent_src,
        dev_diagnostics=dev_diag,
        target_kernel_name=target_k,
        target_kernel_source=target_k_src,
        target_kernel_meta=target_k_meta,
        meta_archive_block=meta_archive_block or None,
    )

    valid_cands: list[tuple[str, dict[str, Any]]] = []
    seen_shas: set[str] = {hashlib.sha256((parent_src.strip() + "\n").encode("utf-8")).hexdigest()}
    cand_kernel_rs: str | None = None
    kernel_repair_trace: list[dict[str, Any]] = []
    kernel_dry_admitted = False
    reject_reasons: list[str] = []
    t0 = time.perf_counter()

    if not args.dry_run:
        n_att = max(1, int(args.attempts))
        want_cands = max(1, int(args.meta_candidates))
        _mode_100x_meta = os.environ.get("RSI_100X_MODE", "0").strip() == "1"
        _mode_100x_v2_meta = os.environ.get("RSI_100X_V2", "0").strip() == "1"
        _mode_100x_v6_meta = _is_v6_enabled()
        _mode_100x_v5_meta = os.environ.get("RSI_100X_V5", "0").strip() == "1" or _mode_100x_v6_meta
        _mode_100x_v3_meta = (
            os.environ.get("RSI_100X_V3", "0").strip() == "1"
            or os.environ.get("RSI_100X_V4", "0").strip() == "1"
            or _mode_100x_v5_meta
        )
        _req_sub_raw = os.environ.get("RSI_META_REQUIRE_SUBSTANTIVE")
        if _req_sub_raw is not None and _req_sub_raw.strip() != "":
            _require_substantive = _req_sub_raw.strip() == "1"
        else:
            _require_substantive = _mode_100x_v5_meta
        _use_multi_axis = (
            os.environ.get(
                "RSI_META_MULTI_AXIS",
                "1" if (_mode_100x_meta or _mode_100x_v2_meta or _mode_100x_v3_meta) else "0",
            ).strip()
            == "1"
        )
        prop_peer_ep = str(getattr(args, "peer_endpoint", "") or "").strip()
        if not prop_peer_ep and (_mode_100x_v2_meta or _mode_100x_v3_meta):
            prop_peer_ep = os.environ.get("RSI_PEER_ENDPOINT", "").strip()
        prop_eps = [str(args.endpoint)]
        if prop_peer_ep and prop_peer_ep != str(args.endpoint):
            prop_eps.append(prop_peer_ep)
        axis_directives: list[Any] = []
        if _use_multi_axis:
            import meta_tournament_bench as mtb

            axis_directives = mtb.build_multi_axis_meta_directives(
                k=max(want_cands, n_att),
                mneme_brief=dev_diag.get("mneme_epistemic_brief"),
                epoch_idx=len(st.history),
            )

        def _gen_one_meta_attempt(
            idx: int,
            prior_rejections: Sequence[str] = (),
        ) -> tuple[int, str | None, str | None, str | None]:
            att_prompt = prompt
            if axis_directives:
                ax = axis_directives[idx % len(axis_directives)]
                att_prompt = (
                    f"{prompt}\n\n"
                    f"EVOLUTIONARY TOURNAMENT AXIS [{ax.axis_id} — {ax.title}]:\n"
                    f"{ax.directive}\n"
                    f"Live Mneme Context: {ax.mneme_context}\n"
                )
            if prior_rejections:
                recent_rejs = "; ".join(prior_rejections[-4:])
                triv_hint = (
                    " Prior proposal was rejected with `E_META_TRIVIAL_EPSILON_TWEAK` (only trivial constant/string tweaks). "
                    "You MUST make a genuine structural/algorithmic upgrade (e.g., implementing closed-loop "
                    "`select_next_repair_action(task_prompt, attempts_history, budget_left)` with `patch_best` / "
                    "`verify_and_fix_case` / `rewrite_from_spec` or new diagnostic control flow)."
                    if any("E_META_TRIVIAL_EPSILON_TWEAK" in r for r in prior_rejections)
                    else ""
                )
                att_prompt = (
                    f"{att_prompt}\n\n"
                    f"PRIOR CANDIDATE REJECTION FEEDBACK (DO NOT REPEAT): {recent_rejs}.{triv_hint}\n"
                )
            ep_att = prop_eps[idx % len(prop_eps)]
            try:
                gen = sss._vllm_generate(
                    ep_att,
                    st.base_model_id,
                    att_prompt,
                    temperature=min(1.15, 0.72 + 0.08 * idx),
                    max_tokens=resolve_meta_max_tokens(),
                    seed=20289900 + st.meta_generation * 100 + len(st.history) * 31 + idx * 17,
                )
                py_src_i, rs_src_i = mrc.parse_meta_mutation_proposal(gen.text)
                return idx, py_src_i, rs_src_i, None
            except Exception as exc:  # noqa: BLE001
                return idx, None, None, f"E_VLLM:{type(exc).__name__}"

        def _process_meta_attempt(py_src: str | None, rs_src: str | None, g_err: str | None) -> None:
            nonlocal cand_kernel_rs
            if g_err is not None:
                reject_reasons.append(g_err)
                return
            if rs_src and not cand_kernel_rs:
                if not re.search(r"\b(while\s+|loop\s*\{)", rs_src):
                    cand_kernel_rs = rs_src
                else:
                    reject_reasons.append("E_META_KERNEL_FORBIDDEN_LOOP")
            if len(valid_cands) >= want_cands:
                return
            if not py_src:
                reject_reasons.append("E_META_NO_PY_BLOCK")
                return
            audit = mrc.validate_meta_program_ast(py_src)
            if not audit.ok:
                reject_reasons.append(f"{audit.error_code}:{audit.detail[:120]}")
                return
            norm_py = py_src.strip() + "\n"
            py_sha = hashlib.sha256(norm_py.encode("utf-8")).hexdigest()
            if py_sha in seen_shas:
                reject_reasons.append("E_META_IDENTICAL_OR_DUPLICATE")
                return
            if _require_substantive and hasattr(mrc, "audit_meta_mutation_substantiveness"):
                sub_ok, sub_code, sub_detail = _unpack_substantiveness_audit(
                    mrc.audit_meta_mutation_substantiveness(parent_src, norm_py)
                )
                if not sub_ok:
                    eff_code = (
                        sub_code
                        if "E_META_TRIVIAL_EPSILON_TWEAK" in sub_code
                        else "E_META_TRIVIAL_EPSILON_TWEAK"
                    )
                    reject_reasons.append(f"{eff_code}:{sub_detail[:120]}" if sub_detail else eff_code)
                    return
            try:
                sb = mrc.MetaProgramSandbox(norm_py)
                smoke = sb.run_self_test_battery()
            except Exception as exc:  # noqa: BLE001
                reject_reasons.append(f"E_META_SMOKE:{str(exc)[:80]}")
                return
            seen_shas.add(py_sha)
            valid_cands.append((norm_py, smoke))

        if len(prop_eps) >= 2 or _mode_100x_v2_meta or _mode_100x_v3_meta:
            # Dual-Spark parallel proposal generation in deterministic index-ordered batches!
            batch_n = min(n_att, max(len(prop_eps), want_cands))
            for start_i in range(0, n_att, batch_n):
                if len(valid_cands) >= want_cands and (not target_k or cand_kernel_rs is not None):
                    break
                idxs = list(range(start_i, min(n_att, start_i + batch_n)))
                prior_rejs_snap = tuple(reject_reasons)
                if len(idxs) == 1:
                    batch_res = [_gen_one_meta_attempt(idxs[0], prior_rejs_snap)]
                else:
                    with ThreadPoolExecutor(max_workers=min(len(idxs), 4)) as pool:
                        batch_res = sorted(
                            pool.map(lambda i: _gen_one_meta_attempt(i, prior_rejs_snap), idxs),
                            key=lambda r: r[0],
                        )
                for _i, py_src, rs_src, g_err in batch_res:
                    _process_meta_attempt(py_src, rs_src, g_err)
        else:
            for idx in range(n_att):
                if len(valid_cands) >= want_cands and (not target_k or cand_kernel_rs is not None):
                    break
                _i, py_src, rs_src, g_err = _gen_one_meta_attempt(idx, tuple(reject_reasons))
                _process_meta_attempt(py_src, rs_src, g_err)

        # Verifier-guided multi-turn repair loop for self-hosted Noble loop kernel evolution!
        k_turns = max(0, int(args.kernel_repair_turns))
        if target_k and target_k_src and k_turns > 0 and nca.discover_rsi_noble_ca_bin():
            use_ir_vis = _is_kernel_ir_visibility_enabled()
            incumbent_nssa_ir: str | None = None
            inc_ir_stats: dict[str, Any] = {}
            if use_ir_vis:
                incumbent_nssa_ir, inc_ir_stats = nca.transpile_rust_to_nssa_text(
                    target_k_src,
                    noble_bin=str(args.noble_bin),
                )
            cur_rs = cand_kernel_rs
            prev_verdict_sig: str | None = None
            for k_turn in range(k_turns + 1):
                dry_rcpt: dict[str, Any] | None = None
                if cur_rs and target_k_base_sha and _normalize_kernel_source_sha256(cur_rs) == target_k_base_sha:
                    kernel_repair_trace.append(
                        {
                            "turn": k_turn,
                            "admitted": False,
                            "status": "rejected",
                            "verdict": "E_META_KERNEL_IDENTICAL_TO_BASELINE: candidate is identical to reference baseline",
                        }
                    )
                    last_verdict = (
                        "E_META_KERNEL_IDENTICAL_TO_BASELINE: you echoed the baseline verbatim. "
                        "You MUST genuinely simplify the code (e.g., eliminate redundant temporary `let` bindings `qv`, `cv`, `base`) "
                        "to reduce NSSA statements strictly below 39 while passing 16/16 parity and `@post ret >= -1`."
                    )
                elif cur_rs:
                    dry_rcpt = _dry_check_kernel_evolution(target_k, cur_rs, ca_state_dir=ca_sd)
                    kernel_repair_trace.append(
                        {
                            "turn": k_turn,
                            "admitted": bool(dry_rcpt.get("admitted")),
                            "status": dry_rcpt.get("status"),
                            "verdict": str(dry_rcpt.get("verdict") or "")[:240],
                        }
                    )
                    if dry_rcpt.get("admitted"):
                        cand_kernel_rs = cur_rs
                        kernel_dry_admitted = True
                        break
                    last_verdict = str(dry_rcpt.get("verdict") or dry_rcpt.get("status") or "REJECTED")
                else:
                    last_verdict = "No valid Noble Rust candidate kernel block was emitted in initial proposal."
                if k_turn >= k_turns:
                    break
                # Error-loop escape: if the exact same rejection repeats, abandon the broken draft
                # and restart cleanly from the canonical baseline!
                verdict_sig = last_verdict[:120]
                is_complexity_or_equiv = (
                    "RejectComplexityRegression" in last_verdict
                    or "RetainEquivalent" in last_verdict
                    or (isinstance(dry_rcpt, dict) and dry_rcpt.get("status") == "retained_incumbent")
                )
                cand_nssa_ir: str | None = None
                cand_ir_stats: dict[str, Any] | None = None
                if "RejectComplexityRegression" in last_verdict:
                    prompt_prev_rs = cur_rs
                    last_verdict = (
                        f"{last_verdict[:220]} — GREAT NEWS: your candidate ALREADY PASSED 16/16 behavioral parity! "
                        "Keep your EXACT working control flow, bounds checks, and wrapping arithmetic, and ONLY remove "
                        "redundant single-use `let` temporaries (e.g. inline `qv`, `cv`, and `base` directly into the "
                        "`dot = dot.wrapping_add(...)` expression) so `nssa_stmt_count` drops STRICTLY below baseline (<= 38)."
                    )
                elif prev_verdict_sig is not None and verdict_sig == prev_verdict_sig:
                    prompt_prev_rs = None
                    last_verdict = (
                        f"REPEATED FAILURE ({last_verdict[:220]}). Abandon your previous broken draft completely! "
                        "Start fresh from the reference baseline below, keep the exact control flow (`if dot >= threshold` / "
                        "`if best_cluster < 0i64` / `else if dot > best_score`) and exact types, and ONLY inline redundant "
                        "single-use `let` temporaries (such as `qv`, `cv`, or `base`) so NSSA statements drop strictly below 39."
                    )
                else:
                    prompt_prev_rs = cur_rs
                if use_ir_vis and prompt_prev_rs and is_complexity_or_equiv:
                    cand_nssa_ir, cand_ir_stats = nca.transpile_rust_to_nssa_text(
                        prompt_prev_rs,
                        noble_bin=str(args.noble_bin),
                    )
                prev_verdict_sig = verdict_sig
                k_prompt = _call_build_kernel_repair_prompt(
                    target_kernel_name=target_k,
                    baseline_source=target_k_src,
                    prev_candidate_source=prompt_prev_rs,
                    evolve_verdict=last_verdict,
                    turn_idx=k_turn + 1,
                    incumbent_meta=target_k_meta,
                    incumbent_nssa_ir=incumbent_nssa_ir if use_ir_vis else None,
                    candidate_nssa_ir=cand_nssa_ir if use_ir_vis else None,
                    nssa_ir_stats=(
                        _build_nssa_ir_stats_payload(inc_ir_stats, cand_ir_stats)
                        if use_ir_vis
                        else None
                    ),
                )
                try:
                    k_gen = sss._vllm_generate(
                        str(args.endpoint),
                        st.base_model_id,
                        k_prompt,
                        temperature=0.25 if k_turn == 0 else min(0.85, 0.35 + 0.15 * k_turn),
                        max_tokens=resolve_meta_max_tokens(),
                        seed=20289950 + len(st.history) * 37 + k_turn * 19,
                    )
                    _, next_rs = mrc.parse_meta_mutation_proposal(k_gen.text)
                    if next_rs:
                        cur_rs = next_rs
                        cand_kernel_rs = next_rs
                except Exception as exc:  # noqa: BLE001
                    kernel_repair_trace.append({"turn": k_turn + 1, "error": f"E_VLLM:{type(exc).__name__}"})

    best_cand_src: str | None = None
    best_cand_smoke: dict[str, Any] | None = None
    screening_rows: list[dict[str, Any]] = []
    selected_idx: int | None = None
    screening_meta_out: dict[str, Any] = {}
    screening_source = (
        "dev_unsolved_hard_miss" if (use_failure_targeted and bool(curated_dev_tasks_for_v3)) else "synthetic_v4"
    )
    if len(valid_cands) == 1:
        selected_idx = 0
        best_cand_src, best_cand_smoke = valid_cands[0]
    elif len(valid_cands) > 1:
        if not args.dry_run and int(args.meta_screen_tasks) > 0:
            screen_peer_ep = str(getattr(args, "peer_endpoint", "") or "").strip()
            if not screen_peer_ep and (
                os.environ.get("RSI_100X_V2", "0").strip() == "1"
                or os.environ.get("RSI_100X_V3", "0").strip() == "1"
                or os.environ.get("RSI_100X_V4", "0").strip() == "1"
                or os.environ.get("RSI_100X_V5", "0").strip() == "1"
                or _is_v6_enabled()
            ):
                screen_peer_ep = os.environ.get("RSI_PEER_ENDPOINT", "").strip()
            selected_idx, screening_rows = _screen_meta_candidates_on_dev(
                st=st,
                parent_sb=parent_sb,
                candidates=valid_cands,
                endpoint=str(args.endpoint),
                noble_bin=str(args.noble_bin),
                n_tasks=int(args.meta_screen_tasks),
                turn1_temp=float(args.turn1_temp),
                turn2_temp=float(args.turn2_temp),
                budget_calls=int(args.budget_calls),
                peer_endpoint=screen_peer_ep,
                evidence_root=state_path.parent if use_failure_targeted else None,
                exclude_ws=ws if use_failure_targeted else None,
                parent_digest=parent_digest if use_failure_targeted else None,
                unsolved_task_ids=(
                    list(failure_targeted_diag.get("unsolved_task_ids") or [])
                    if isinstance(failure_targeted_diag, dict)
                    else None
                ),
                solved_task_ids=(
                    list(failure_targeted_diag.get("solved_task_ids") or [])
                    if isinstance(failure_targeted_diag, dict)
                    else None
                ),
                compiled_unsolved_task_ids=(
                    list(failure_targeted_diag.get("compiled_unsolved_task_ids") or [])
                    if isinstance(failure_targeted_diag, dict)
                    else None
                ),
                screening_meta_out=screening_meta_out,
            )
            if screening_meta_out.get("screening_source"):
                screening_source = str(screening_meta_out["screening_source"])
            best_cand_src, best_cand_smoke = valid_cands[selected_idx]
        else:
            selected_idx = 0
            best_cand_src, best_cand_smoke = valid_cands[0]

    cand_b3: str | None = None
    if best_cand_src:
        cpath = ws / "meta_candidate.py"
        cpath.write_text(best_cand_src, encoding="utf-8")
        if nca.discover_rsi_noble_ca_bin():
            cand_b3 = str(nca.put_file(cpath, state_dir=ca_sd)["full_blob_blake3"])
    if cand_kernel_rs:
        (ws / "meta_candidate_kernel.rs").write_text(cand_kernel_rs.strip() + "\n", encoding="utf-8")

    proposal = {
        "parent_meta_generation": st.meta_generation,
        "parent_meta_blake3": parent_b3,
        "parent_meta_bao_root": parent_bao,
        "candidate_valid": best_cand_src is not None,
        "candidates_generated": len(valid_cands),
        "selected_candidate_idx": selected_idx,
        "candidate_screening": screening_rows,
        "screening_source": screening_source,
        "screen_task_ids": list(screening_meta_out.get("screen_task_ids") or []),
        "failure_targeted_diag": failure_targeted_diag,
        "candidate_meta_blake3": cand_b3,
        "candidate_smoke": best_cand_smoke,
        "candidate_kernel_present": cand_kernel_rs is not None,
        "kernel_dry_admitted": kernel_dry_admitted,
        "kernel_repair_trace": kernel_repair_trace,
        "target_kernel": target_k,
        "reject_reasons": reject_reasons,
        "elapsed_secs": round(time.perf_counter() - t0, 2),
    }
    _write_json(ws / "meta_mutation_proposal.json", proposal)
    print(json.dumps(proposal))
    return 0


def _eval_noble_task_code_detailed(
    task: Any,
    raw_text: str,
    *,
    noble_bin: str,
    stream_client: Any = None,
) -> tuple[bool, str, int, int]:
    """Evaluate candidate Noble Rust-subset code and return `(ok, err_str, cases_passed, cases_total)`."""
    code = _extract_rust_code(raw_text)
    spec = task.noble_spec
    default_total = len(spec.cases_json)
    req = {
        "source": code,
        "fn_name": spec.fn_name,
        "require_ct": bool(spec.require_ct),
        "require_pre_count": int(spec.require_pre_count),
        "require_post_count": 0,
        "max_nssa_stmts": 512,
        "cases": list(spec.cases_json),
    }
    if spec.require_ct:
        req["max_nssa_branches"] = 0

    res: dict[str, Any] | None = None
    if stream_client is not None:
        try:
            # `ThreadSafeNobleVerifierPool` uses `(source, fn_name, ...)` -> `(ok, err, meta)` with its own
            # bounded worker queue; legacy `NobleEvalStreamClient` uses `.eval_one(req)` behind `_STREAM_EVAL_LOCK`.
            if hasattr(stream_client, "stats") and hasattr(stream_client, "max_workers"):
                ok_p, err_p, meta_p = stream_client.eval_one(
                    code,
                    spec.fn_name,
                    require_ct=bool(spec.require_ct),
                    require_pre_count=int(spec.require_pre_count),
                    cases=list(spec.cases_json),
                )
                resp_p = meta_p.get("response") if isinstance(meta_p, dict) else None
                if isinstance(resp_p, dict):
                    res = resp_p
                else:
                    ok_b = bool(ok_p)
                    return ok_b, str(err_p), (default_total if ok_b else 0), default_total
            else:
                with _STREAM_EVAL_LOCK:
                    res = stream_client.eval_one(req)
        except Exception:  # noqa: BLE001
            res = None

    if res is None:
        import subprocess

        try:
            cp = subprocess.run(
                [noble_bin, "eval-json"],
                input=json.dumps(req),
                capture_output=True,
                text=True,
                timeout=12,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return False, f"E_COMPILER:{exc}", 0, default_total
        out = (cp.stdout or "").strip()
        if not out.startswith("{"):
            return False, f"E_NON_JSON:{(cp.stderr or out)[:140]}", 0, default_total
        try:
            res = json.loads(out)
        except json.JSONDecodeError:
            return False, "E_BAD_JSON", 0, default_total
    if not isinstance(res, dict):
        return False, "E_BAD_JSON", 0, default_total
    passed = max(0, int(res.get("cases_passed", 0) or 0))
    raw_total = res.get("cases_total")
    total = max(0, int(raw_total)) if raw_total is not None else default_total
    if bool(res.get("ok", False)) and passed == int(res.get("cases_total", -1)):
        return True, "OK", total, total
    return (
        False,
        f"{res.get('error_code', 'E_FAIL')}: {str(res.get('first_failure') or res.get('error_message') or '')[:180]}",
        passed,
        total,
    )


def _eval_noble_task_code(
    task: Any,
    raw_text: str,
    *,
    noble_bin: str,
    stream_client: Any = None,
) -> tuple[bool, str]:
    ok, err, _passed, _total = _eval_noble_task_code_detailed(
        task,
        raw_text,
        noble_bin=noble_bin,
        stream_client=stream_client,
    )
    return ok, err


def cmd_evolve_single_kernel(args: argparse.Namespace) -> int:
    """Atomic parallel-safe self-hosted Noble loop kernel evolution worker for ONE kernel_id.

    Runs strictly against an isolated scratch CA store (ZERO live manifest writes, 100% safe for
    concurrent Lattice `Merge("all")` execution across all 4 kernels and multiple Sparks!) and
    writes `ws/kernel_proposals/<kernel_id>.rs` + `<kernel_id>_proposal.json`.
    """
    ws = Path(args.ws).resolve()
    kdir = ws / "kernel_proposals"
    kdir.mkdir(parents=True, exist_ok=True)
    state_path = Path(args.state_path).resolve()
    st = oel.ChampionState.load(state_path, verify_files=True)
    ca_sd = args.ca_state_dir
    target_k = str(args.target_kernel).strip()
    if target_k not in CANONICAL_KERNEL_PATHS:
        raise mrc.MetaRsiError("E_META_UNKNOWN_KERNEL", f"Unknown target kernel `{target_k}`")

    inc_src, inc_meta = load_incumbent_kernel_source(target_k, ca_state_dir=ca_sd)
    if not inc_src:
        raise mrc.MetaRsiError("E_META_MISSING_KERNEL", f"Missing canonical source for `{target_k}`")
    inc_sha = _normalize_kernel_source_sha256(inc_src)

    t0 = time.perf_counter()
    trace: list[dict[str, Any]] = []
    best_rs: str | None = None
    dry_admitted = False
    dry_rcpt_best: dict[str, Any] | None = None

    if not args.dry_run and nca.discover_rsi_noble_ca_bin():
        use_ir_vis = _is_kernel_ir_visibility_enabled()
        noble_bin_arg = str(getattr(args, "noble_bin", "") or "").strip() or None
        incumbent_nssa_ir: str | None = None
        inc_ir_stats: dict[str, Any] = {}
        if use_ir_vis:
            incumbent_nssa_ir, inc_ir_stats = nca.transpile_rust_to_nssa_text(
                inc_src,
                noble_bin=noble_bin_arg,
            )
        k_turns = max(1, int(args.kernel_repair_turns))
        cur_rs: str | None = None
        cand_nssa_ir: str | None = None
        cand_ir_stats: dict[str, Any] | None = None
        prev_verdict_sig: str | None = None
        last_verdict = (
            f"Initial optimization pass for `{target_k}` (current incumbent gen={inc_meta.get('generation', 0)}, "
            f"stmts={inc_meta.get('nssa_stmt_count', 'baseline')}, text={inc_meta.get('regalloc_text_len', 'baseline')}). "
            "Produce a genuinely simpler, strictly Pareto-better Noble Rust implementation."
        )
        for k_turn in range(k_turns):
            prompt_prev = None if (prev_verdict_sig and prev_verdict_sig == last_verdict[:120]) else (cur_rs[:4000] if cur_rs else None)
            prev_verdict_sig = last_verdict[:120]
            eff_cand_ir = cand_nssa_ir if (use_ir_vis and prompt_prev is not None) else None
            eff_cand_stats = cand_ir_stats if (use_ir_vis and prompt_prev is not None) else None
            k_prompt = _call_build_kernel_repair_prompt(
                target_kernel_name=target_k,
                baseline_source=inc_src,
                prev_candidate_source=prompt_prev,
                evolve_verdict=last_verdict,
                turn_idx=k_turn + 1,
                incumbent_meta=inc_meta,
                incumbent_nssa_ir=incumbent_nssa_ir if use_ir_vis else None,
                candidate_nssa_ir=eff_cand_ir,
                nssa_ir_stats=(
                    _build_nssa_ir_stats_payload(inc_ir_stats, eff_cand_stats)
                    if use_ir_vis
                    else None
                ),
            )
            try:
                k_gen = sss._vllm_generate(
                    str(args.endpoint),
                    st.base_model_id,
                    k_prompt,
                    temperature=0.25 if k_turn == 0 else min(0.95, 0.35 + 0.10 * k_turn),
                    max_tokens=resolve_meta_max_tokens(),
                    seed=20291000 + ALL_KERNEL_IDS.index(target_k) * 500 + len(st.history) * 37 + k_turn * 19,
                )
                _, next_rs = mrc.parse_meta_mutation_proposal(k_gen.text)
                if not next_rs:
                    next_rs = _extract_rust_code(k_gen.text)
            except Exception as exc:  # noqa: BLE001
                trace.append({"turn": k_turn + 1, "admitted": False, "error": f"E_VLLM:{type(exc).__name__}"})
                cand_nssa_ir, cand_ir_stats = None, None
                continue
            if not next_rs or not next_rs.strip():
                last_verdict = "No ```rust code block was emitted. Emit the complete Noble Rust function."
                trace.append({"turn": k_turn + 1, "admitted": False, "verdict": last_verdict})
                cand_nssa_ir, cand_ir_stats = None, None
                continue
            if re.search(r"\b(while\s+|loop\s*\{)", next_rs):
                last_verdict = "E_R2N_UNBOUNDED_LOOP_FORBIDDEN: remove while/loop; use bounded `for` loops only."
                trace.append({"turn": k_turn + 1, "admitted": False, "verdict": last_verdict})
                cur_rs = next_rs
                cand_nssa_ir, cand_ir_stats = None, None
                continue
            if _normalize_kernel_source_sha256(next_rs) == inc_sha:
                last_verdict = (
                    "E_META_KERNEL_IDENTICAL_TO_BASELINE: candidate echoed the incumbent verbatim. "
                    "You MUST inline single-use `let` temporaries or simplify expressions to reduce NSSA statements or ELF text bytes!"
                )
                trace.append({"turn": k_turn + 1, "admitted": False, "verdict": last_verdict[:180]})
                cur_rs = None
                cand_nssa_ir, cand_ir_stats = None, None
                continue
            cur_rs = next_rs
            dry_rcpt = _dry_check_kernel_evolution(target_k, cur_rs, ca_state_dir=ca_sd)
            v_str = str(dry_rcpt.get("verdict") or dry_rcpt.get("status") or "REJECTED")
            trace.append(
                {
                    "turn": k_turn + 1,
                    "admitted": bool(dry_rcpt.get("admitted")),
                    "status": dry_rcpt.get("status"),
                    "verdict": v_str[:240],
                }
            )
            if dry_rcpt.get("admitted"):
                best_rs = cur_rs
                dry_admitted = True
                dry_rcpt_best = dry_rcpt
                break
            is_complexity_or_equiv = (
                "RejectComplexityRegression" in v_str
                or "RetainEquivalent" in v_str
                or dry_rcpt.get("status") == "retained_incumbent"
            )
            if is_complexity_or_equiv:
                if use_ir_vis:
                    cand_nssa_ir, cand_ir_stats = nca.transpile_rust_to_nssa_text(
                        cur_rs,
                        noble_bin=noble_bin_arg,
                    )
                last_verdict = (
                    f"{v_str[:240]} (stmts={dry_rcpt.get('candidate_stmts')}, text={dry_rcpt.get('candidate_text_len')}) — "
                    "GREAT NEWS: your candidate PASSED full 100% CPU differential parity and contracts! "
                    "Keep your exact working logic and inline MORE single-use `let` temporaries so `nssa_stmt_count` or `regalloc_text_len` strictly drops!"
                )
            else:
                cand_nssa_ir, cand_ir_stats = None, None
                last_verdict = v_str

    rs_path = kdir / f"{target_k}.rs"
    if best_rs:
        rs_path.write_text(best_rs.strip() + "\n", encoding="utf-8")
    elif rs_path.exists():
        rs_path.unlink()
    out = {
        "kernel_id": target_k,
        "incumbent_meta": inc_meta,
        "dry_admitted": dry_admitted,
        "candidate_rs_path": str(rs_path) if best_rs else None,
        "dry_receipt": dry_rcpt_best,
        "repair_trace": trace,
        "elapsed_secs": round(time.perf_counter() - t0, 2),
    }
    _write_json(kdir / f"{target_k}_proposal.json", out)
    print(json.dumps(out))
    return 0


def commit_workspace_kernel_proposals(
    ws: Path,
    *,
    ca_state_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Sequentially commit all dry-admitted `ws/kernel_proposals/<id>.rs` into the live Noble Mantle CA Store
    (zero manifest write races) and return the aggregate commit receipt."""
    kdir = ws / "kernel_proposals"
    results: dict[str, Any] = {}
    latest_manifest_b3: str | None = None
    promoted_ids: list[str] = []
    if kdir.is_dir() and nca.discover_rsi_noble_ca_bin():
        for kid in ALL_KERNEL_IDS:
            cand_rs = kdir / f"{kid}.rs"
            if not cand_rs.is_file():
                continue
            try:
                rcpt = nca.evolve_kernel(
                    kernel_id=kid,
                    candidate_rs_path=cand_rs,
                    state_dir=ca_state_dir,
                )
            except nca.NobleCaBridgeError as exc:
                rcpt = {"admitted": False, "kernel_id": kid, "error": exc.message[:240]}
            results[kid] = rcpt
            if rcpt.get("admitted"):
                promoted_ids.append(kid)
                if rcpt.get("manifest_blob_blake3"):
                    latest_manifest_b3 = str(rcpt["manifest_blob_blake3"])
    receipt = {
        "promoted_kernels": promoted_ids,
        "promoted_count": len(promoted_ids),
        "meta_kernel_slots_blake3": latest_manifest_b3,
        "results": results,
    }
    _write_json(ws / "kernel_commit_receipt.json", receipt)
    return receipt


def cmd_commit_evolved_kernels(args: argparse.Namespace) -> int:
    ws = Path(args.ws).resolve()
    rcpt = commit_workspace_kernel_proposals(ws, ca_state_dir=args.ca_state_dir)
    print(json.dumps(rcpt))
    return 0


class _DevFrontierNobleSpec:
    """Lightweight typed adapter exposing `frontier_dev.jsonl` rows to `_eval_noble_task_code`."""

    __slots__ = ("fn_name", "require_ct", "require_pre_count", "cases_json")

    def __init__(self, row: Mapping[str, Any]) -> None:
        self.fn_name = str(row["fn_name"])
        self.require_ct = bool(row.get("require_ct", False))
        self.require_pre_count = int(row.get("require_pre_count", 1))
        self.cases_json = list(row.get("hidden_cases") or row.get("cases_json") or [])


class _DevFrontierMetaTask:
    """Strictly DEV-only historical frontier task adapter for `N=24` cached meta-evaluation."""

    __slots__ = ("task_id", "prompt_raw", "noble_spec")

    def __init__(self, row: Mapping[str, Any]) -> None:
        self.task_id = str(row["task_id"])
        self.prompt_raw = str(row["prompt"])
        self.noble_spec = _DevFrontierNobleSpec(row)

    def format_prompt(self) -> str:
        prefix = (
            "You are an expert Noble v3 systems-kernel engineer. "
            "Emit ONLY the complete Noble Rust-subset function inside a single ```rust code block.\n\n"
        )
        return self.prompt_raw if self.prompt_raw.startswith(prefix) else (prefix + self.prompt_raw)


def _stable_task_seed(task_id: str) -> int:
    """Deterministic seed derived strictly from `task_id` so `VerifiedCaStepCache` hits ~100% across epochs."""
    return 2029000000 + int(hashlib.sha256(task_id.encode("utf-8")).hexdigest()[:6], 16)


def _build_dev_hard_miss_meta_tasks(
    *,
    evidence_root: Path,
    exclude_ws: Path,
    max_tasks: int,
) -> tuple[list[_DevFrontierMetaTask], dict[str, Any]]:
    import meta_tournament_bench as mtb

    ep_dirs = sorted(
        p for p in evidence_root.glob("meta_epoch_*") if p.is_dir() and p.resolve() != exclude_ws.resolve()
    )
    rows, manifest = mtb.curate_dev_hard_miss_bench(
        ep_dirs,
        max_tasks=max_tasks,
        max_per_epoch=4,
    )
    tasks: list[_DevFrontierMetaTask] = []
    for r in rows:
        if r.get("fn_name") and r.get("prompt") and (r.get("hidden_cases") or r.get("cases_json")):
            tasks.append(_DevFrontierMetaTask(r))
    manifest["adapted_task_count"] = len(tasks)
    return tasks, manifest


def _verify_peer_b1_parity_or_none(
    *,
    primary_endpoint: str,
    peer_endpoint: str,
    base_model_id: str,
    probe_prompts: Sequence[str],
    seed_base: int,
    generate_fn: Any = None,
) -> str | None:
    """Return `peer_endpoint` ONLY if it passes fail-closed B=1 token-ID parity with `primary_endpoint`."""
    peer = str(peer_endpoint or "").strip()
    if not peer or peer == str(primary_endpoint):
        return None
    if generate_fn is None:
        def _gen(e: str, m: str, p: str, s: int) -> Any:
            sss.reset_vllm_prefix_cache(e)
            return sss._vllm_generate(e, m, p, temperature=0.0, max_tokens=resolve_meta_max_tokens(), seed=s)
        generate_fn = _gen
    try:
        mse.verify_fleet_b1_parity(
            endpoints=[str(primary_endpoint), peer],
            base_model_id=base_model_id,
            probe_prompts=list(probe_prompts),
            generate_fn=generate_fn,
            seed_base=seed_base,
        )
        return peer
    except mse.MultiSparkError:
        return None


def cmd_eval_and_gate_meta(args: argparse.Namespace) -> int:
    """Causally evaluate `M_cand` vs `M_parent` on disjoint DEV-Meta Noble v3 repair tasks
    + commit any evolved Noble loop kernels through `rsi-noble-ca evolve-kernel`."""
    ws = Path(args.ws).resolve()
    state_path = Path(args.state_path).resolve()
    st = oel.ChampionState.load(state_path, verify_files=True)
    ca_sd = args.ca_state_dir
    prop = json.loads((ws / "meta_mutation_proposal.json").read_text(encoding="utf-8"))

    parent_src = (ws / "meta_parent.py").read_text(encoding="utf-8")
    parent_sb = mrc.MetaProgramSandbox(parent_src)

    # 1. Self-hosted Noble loop kernel evolution: commit parallel `kernel_proposals/` (4 kernels)
    #    AND/OR legacy single `meta_candidate_kernel.rs` into the live Noble Mantle CA Store.
    kernel_evolve_rcpt: dict[str, Any] | None = None
    next_kernel_slots_b3 = st.meta_kernel_slots_blake3
    multi_kernel_rcpt: dict[str, Any] | None = None
    if (ws / "kernel_proposals").is_dir() and any((ws / "kernel_proposals").glob("*.rs")):
        multi_kernel_rcpt = commit_workspace_kernel_proposals(ws, ca_state_dir=ca_sd)
        if multi_kernel_rcpt.get("meta_kernel_slots_blake3"):
            next_kernel_slots_b3 = str(multi_kernel_rcpt["meta_kernel_slots_blake3"])
        kernel_evolve_rcpt = multi_kernel_rcpt
    else:
        k_path = ws / "meta_candidate_kernel.rs"
        if k_path.is_file() and prop.get("target_kernel") and nca.discover_rsi_noble_ca_bin():
            tk_name = str(prop["target_kernel"])
            base_rs, _ = load_incumbent_kernel_source(tk_name, ca_state_dir=ca_sd)
            cand_rs_text = k_path.read_text(encoding="utf-8")
            if base_rs and _normalize_kernel_source_sha256(cand_rs_text) == _normalize_kernel_source_sha256(base_rs):
                kernel_evolve_rcpt = {
                    "admitted": False,
                    "kernel_id": tk_name,
                    "status": "rejected",
                    "verdict": "E_META_KERNEL_IDENTICAL_TO_BASELINE",
                }
            else:
                try:
                    kernel_evolve_rcpt = nca.evolve_kernel(
                        kernel_id=tk_name,
                        candidate_rs_path=k_path,
                        state_dir=ca_sd,
                    )
                    if kernel_evolve_rcpt.get("admitted") and kernel_evolve_rcpt.get("manifest_blob_blake3"):
                        next_kernel_slots_b3 = str(kernel_evolve_rcpt["manifest_blob_blake3"])
                except nca.NobleCaBridgeError as exc:
                    kernel_evolve_rcpt = {"admitted": False, "error": exc.message[:200]}

    # 2. Causal paired evaluation of `M_cand` vs `M_parent` on disjoint DEV-Meta repair benchmark
    t0 = time.perf_counter()
    meta_wins = 0
    meta_losses = 0
    parent_recovered = 0
    cand_recovered = 0
    turn0_misses = 0
    ca_paired_rcpt: dict[str, Any] | None = None
    cand_path = ws / "meta_candidate.py"
    has_cand = bool(prop.get("candidate_valid")) and cand_path.is_file()

    meta_ca_cache: Any = None
    meta_bench_source = "synthetic_v4"
    meta_bench_manifest: dict[str, Any] | None = None
    cand_runtime_errors: list[str] = []
    cand_src: str | None = None
    cand_sb: mrc.MetaProgramSandbox | None = None
    if has_cand and not args.dry_run:
        cand_src = cand_path.read_text(encoding="utf-8")
        cand_sb = mrc.MetaProgramSandbox(cand_src)
        epoch_seed = 2028980001 + (len(st.history) + 1) * 1009
        _mode_100x_v2_ev = os.environ.get("RSI_100X_V2", "0").strip() == "1"
        _mode_100x_v3_ev = (
            os.environ.get("RSI_100X_V3", "0").strip() == "1"
            or os.environ.get("RSI_100X_V4", "0").strip() == "1"
            or os.environ.get("RSI_100X_V5", "0").strip() == "1"
            or _is_v6_enabled()
        )
        _use_hard_miss_bench = (
            os.environ.get("RSI_META_HARD_MISS_BENCH", "1" if (_mode_100x_v2_ev or _mode_100x_v3_ev) else "0").strip() == "1"
        )
        want_n = max(2, int(args.meta_val_tasks))
        # Stage-0 B3 fix: strictly exclude any DEV tasks used during candidate screening from the
        # paired `M_cand vs M_parent` gating tally to eliminate winner's-curse selection bias.
        excluded_screen_ids = {str(x) for x in (prop.get("screen_task_ids") or []) if str(x).strip()}
        meta_tasks: list[Any] = []
        if _use_hard_miss_bench:
            curated_tasks, bench_man = _build_dev_hard_miss_meta_tasks(
                evidence_root=state_path.parent,
                exclude_ws=ws,
                max_tasks=want_n + len(excluded_screen_ids),
            )
            if curated_tasks:
                if excluded_screen_ids:
                    curated_tasks = [
                        t for t in curated_tasks if str(getattr(t, "task_id", "")) not in excluded_screen_ids
                    ]
                curated_tasks = curated_tasks[:want_n]
                if curated_tasks:
                    meta_tasks.extend(curated_tasks)
                    meta_bench_source = "dev_hard_miss_bench"
                    meta_bench_manifest = dict(bench_man)
                    meta_bench_manifest["excluded_screen_task_ids"] = sorted(excluded_screen_ids)
                    meta_bench_manifest["task_count"] = len(curated_tasks)
        if len(meta_tasks) < want_n:
            rem_n = want_n - len(meta_tasks)
            corpus = t4.build_routed_skill_v4_corpus(
                base_seed=epoch_seed,
                prior_manifests=(),
                tier1_families=nv3.NOBLE_T1_FAMILIES,
                tier2_families=nv3.NOBLE_T2_FAMILIES,
                g1_per_family=max(4, (rem_n + 7) // 8),
                g2_per_family=max(4, (rem_n + 7) // 8),
                cg1_per_family=1,
                cg2_per_family=1,
                guard_per_family=1,
                eval_t2_per_family=1,
            )
            half = max(1, rem_n // 2)
            fill_tasks = list(corpus.dev_search_g1_64[:half]) + list(corpus.dev_search_g2_40[: rem_n - half])
            meta_tasks.extend(fill_tasks[:rem_n])
        meta_tasks = meta_tasks[:want_n]
        pair_codes: list[int] = []

        endpoints = [str(args.endpoint)]
        peer_ep = str(getattr(args, "peer_endpoint", "") or "").strip()
        verified_peer = _verify_peer_b1_parity_or_none(
            primary_endpoint=str(args.endpoint),
            peer_endpoint=peer_ep,
            base_model_id=st.base_model_id,
            probe_prompts=[t.format_prompt() for t in meta_tasks[:2]],
            seed_base=epoch_seed + 777,
        )
        if verified_peer:
            endpoints.append(verified_peer)

        # Run 1 worker per endpoint (`B=1`) with explicit prefix-cache reset & alternating arm order
        # to eliminate both FP16 Mamba batch variance and warm-cache advantage for `M_cand`.
        ep_locks: dict[str, Any] = {}
        import threading

        for e_url in endpoints:
            ep_locks[e_url] = threading.Lock()

        _mode_100x_eval = os.environ.get("RSI_100X_MODE", "0").strip() == "1"
        _use_ca_cache = (
            os.environ.get(
                "RSI_META_CA_CACHE",
                "1" if (_mode_100x_eval or _mode_100x_v2_ev or _mode_100x_v3_ev) else "0",
            ).strip()
            == "1"
        )
        parent_digest = str(
            prop.get("parent_meta_blake3")
            or hashlib.sha256(parent_src.encode("utf-8")).hexdigest()
        )
        verifier_digest = _noble_verifier_digest(str(args.noble_bin))
        meta_ca_cache = None
        if _use_ca_cache:
            import ca_step_cache as csc

            meta_ca_cache = csc.VerifiedCaStepCache(state_path.parent / ".ca_meta_step_cache")

        use_stream_eval = _is_meta_failure_targeted_enabled()
        with contextlib.ExitStack() as eval_stack:
            eval_stream_client = (
                _open_noble_stream_client(eval_stack, str(args.noble_bin)) if use_stream_eval else None
            )

            def _eval_one_meta_task(idx_task: tuple[int, Any]) -> tuple[int, bool, bool, bool, int, str | None]:
                idx, task = idx_task
                ep_task = endpoints[idx % len(endpoints)]
                prompt = task.format_prompt()
                tid_s = str(getattr(task, "task_id", f"meta_{idx}"))
                # Stable per-task seed on DEV hard-miss bench unlocks ~100% cross-epoch Turn-0 & M_parent CA cache hits!
                is_frontier_task = isinstance(task, _DevFrontierMetaTask)
                t0_seed = _stable_task_seed(tid_s) if is_frontier_task else (epoch_seed + idx * 13)
                rep_base_seed = (_stable_task_seed(tid_s) + 1000) if is_frontier_task else (epoch_seed + idx * 100)
                with ep_locks[ep_task]:
                    g0_text: str | None = None
                    ok0: bool | None = None
                    err0: str = ""
                    cp0: int | None = None
                    ct0: int | None = None
                    t0_cache_key: str | None = None
                    if meta_ca_cache is not None and is_frontier_task:
                        import ca_step_cache as csc

                        t0_cache_key = csc.canonical_eval_cache_key(
                            model_id=st.base_model_id,
                            adapter_id="meta_turn0_base",
                            adapter_sha256=st.base_model_id,
                            task_id=tid_s,
                            prompt_text=prompt,
                            decode_cap=resolve_meta_max_tokens(),
                            temperature=0.0,
                            seed=t0_seed,
                            verifier_id=f"noble-rust-to-nssa:{verifier_digest}",
                            extra_salt="turn0",
                            split="dev",
                        )
                        t0_hit = meta_ca_cache.get(t0_cache_key)
                        if t0_hit is not None and "ok0" in t0_hit and "g0_code_fenced" in t0_hit:
                            ok0 = bool(t0_hit["ok0"])
                            g0_text = str(t0_hit["g0_code_fenced"])
                            err0 = str(t0_hit.get("err0", ""))
                            if "cases_passed0" in t0_hit and t0_hit["cases_passed0"] is not None:
                                cp0 = int(t0_hit["cases_passed0"])
                            if "cases_total0" in t0_hit and t0_hit["cases_total0"] is not None:
                                ct0 = int(t0_hit["cases_total0"])
                    if ok0 is None or g0_text is None:
                        t_t0 = time.perf_counter()
                        sss.reset_vllm_prefix_cache(ep_task)
                        g0 = sss._vllm_generate(
                            ep_task,
                            st.base_model_id,
                            prompt,
                            temperature=0.0,
                            max_tokens=resolve_meta_max_tokens(),
                            seed=t0_seed,
                        )
                        ok0, err0_raw, cp0_raw, ct0_raw = _eval_noble_task_code_detailed(
                            task,
                            g0.text,
                            noble_bin=str(args.noble_bin),
                            stream_client=eval_stream_client,
                        )
                        cp0 = int(cp0_raw)
                        ct0 = int(ct0_raw)
                        # Normalize extracted Rust code & error BEFORE both cache put and `t0_state_sha` so
                        # miss and hit paths produce byte-identical `(g0_text, err0, t0_state_sha)` without
                        # ever chopping a ```rust block behind long `<think>` traces!
                        g0_code_only = _extract_rust_code(g0.text)[:4000]
                        g0_text = f"```rust\n{g0_code_only}\n```" if g0_code_only else ""
                        err0 = str(err0_raw)[:360]
                        if meta_ca_cache is not None and t0_cache_key is not None:
                            meta_ca_cache.put(
                                t0_cache_key,
                                {
                                    "ok0": bool(ok0),
                                    "g0_code_fenced": g0_text,
                                    "err0": err0,
                                    "cases_passed0": cp0,
                                    "cases_total0": ct0,
                                    "adapter_id": "meta_turn0_base",
                                    "task_id": tid_s,
                                    "split": "dev",
                                    "elapsed_secs": round(time.perf_counter() - t_t0, 3),
                                },
                            )
                    if ok0:
                        return idx, False, False, False, 3, None

                    # Matched-budget algorithmic repair race: alternate arm order + reset prefix cache!
                    arm_solved: dict[str, bool] = {}
                    cand_rt_err: str | None = None
                    t1_temp = float(args.turn1_temp)
                    t2_temp = float(args.turn2_temp)
                    b_calls = max(1, int(args.budget_calls))
                    t0_state_sha = hashlib.sha256(f"{g0_text}\x00{err0}".encode("utf-8")).hexdigest()[:16]
                    arms_order = (
                        (("parent", parent_sb), ("cand", cand_sb))
                        if (idx % 2 == 0)
                        else (("cand", cand_sb), ("parent", parent_sb))
                    )
                    for arm_name, sb in arms_order:
                        cache_key = None
                        if meta_ca_cache is not None and arm_name == "parent":
                            import ca_step_cache as csc

                            cache_key = csc.canonical_eval_cache_key(
                                model_id=st.base_model_id,
                                adapter_id=f"meta_parent:{parent_digest[:16]}",
                                adapter_sha256=parent_digest,
                                task_id=tid_s,
                                prompt_text=prompt,
                                decode_cap=resolve_meta_max_tokens(),
                                temperature=t1_temp,
                                seed=rep_base_seed,
                                verifier_id=f"noble-rust-to-nssa:{verifier_digest}",
                                extra_salt=f"b={b_calls}:t2={t2_temp:.3f}:t0={t0_state_sha}",
                                split="dev",
                            )
                            hit = meta_ca_cache.get(cache_key)
                            if hit is not None and "solved" in hit:
                                arm_solved[arm_name] = bool(hit["solved"])
                                continue
                        sss.reset_vllm_prefix_cache(ep_task)
                        t_arm = time.perf_counter()
                        try:
                            solved = _run_scheduled_repair(
                                sb=sb,
                                task=task,
                                prompt=prompt,
                                g0_text=g0_text,
                                err0=err0,
                                endpoint=ep_task,
                                model_id=st.base_model_id,
                                noble_bin=str(args.noble_bin),
                                base_seed=rep_base_seed,
                                budget_calls=b_calls,
                                turn1_temp=t1_temp,
                                turn2_temp=t2_temp,
                                stream_client=eval_stream_client,
                                turn0_cases_passed=cp0,
                                turn0_cases_total=ct0,
                            )
                        except mrc.MetaRsiError as exc:
                            if arm_name != "cand":
                                raise
                            solved = False
                            cand_rt_err = f"{tid_s}:{exc.code}:{exc.message[:120]}"
                        arm_solved[arm_name] = solved
                        if meta_ca_cache is not None and cache_key is not None:
                            meta_ca_cache.put(
                                cache_key,
                                {
                                    "solved": bool(solved),
                                    "adapter_id": f"meta_parent:{parent_digest[:16]}",
                                    "adapter_sha256": parent_digest,
                                    "task_id": tid_s,
                                    "split": "dev",
                                    "err0": err0,
                                    "elapsed_secs": round(time.perf_counter() - t_arm, 3),
                                },
                            )

                p_ok = arm_solved["parent"]
                c_ok = arm_solved["cand"]
                pcode = (1 if p_ok else 0) | ((1 if c_ok else 0) << 1)
                return idx, True, p_ok, c_ok, pcode, cand_rt_err

            with ThreadPoolExecutor(max_workers=len(endpoints)) as pool:
                task_results = sorted(
                    pool.map(_eval_one_meta_task, list(enumerate(meta_tasks))),
                    key=lambda r: r[0],
                )
        for _idx, missed0, p_ok, c_ok, pcode, rt_err in task_results:
            if rt_err:
                cand_runtime_errors.append(rt_err)
            pair_codes.append(pcode)
            if not missed0:
                continue
            turn0_misses += 1
            if p_ok:
                parent_recovered += 1
            if c_ok:
                cand_recovered += 1
            if c_ok and not p_ok:
                meta_wins += 1
            elif p_ok and not c_ok:
                meta_losses += 1

        if pair_codes and nca.discover_rsi_noble_ca_bin():
            try:
                ca_paired_rcpt = nca.paired_gate_ca(pair_codes, ceiling_pct=100, state_dir=ca_sd)
            except nca.NobleCaBridgeError as exc:
                ca_paired_rcpt = {"error": exc.message[:200]}

    decision = mrc.evaluate_meta_promotion_gate(
        meta_wins=meta_wins,
        meta_losses=meta_losses,
        anchor_regressions=0,
        ast_ok=has_cand,
        sandbox_ok=(has_cand and not cand_runtime_errors),
        min_net_gain=int(args.min_net_gain),
    )

    active_path = ws / "active_meta_program.py"
    if decision.promote and has_cand:
        active_src = cand_path.read_text(encoding="utf-8")
        next_meta_gen = st.meta_generation + 1
    else:
        active_src = parent_src
        next_meta_gen = st.meta_generation
    active_tmp = ws / "active_meta_program.py.tmp"
    active_tmp.write_text(active_src, encoding="utf-8")
    os.replace(active_tmp, active_path)

    active_b3 = prop.get("parent_meta_blake3")
    active_bao_root = prop.get("parent_meta_bao_root")
    if nca.discover_rsi_noble_ca_bin():
        put = nca.put_file(active_path, state_dir=ca_sd)
        active_b3 = str(put["full_blob_blake3"])
        bao = nca.bao_encode_and_verify(
            active_path, ws / "active_meta_program.bao.json", state_dir=ca_sd
        )
        active_bao_root = str(bao["bao_root"])

    # Phase 4 (Iroh CA Store Monotonic Spec-Handle Hot-Swap): publish promoted `M_{t+1}` immediately!
    hotswap_slot: dict[str, Any] | None = None
    if decision.promote and has_cand:
        try:
            hs = icm.CaMetaHotSwapRegistry(state_dir=ca_sd)
            hotswap_slot = hs.publish_meta_promotion(
                meta_generation=next_meta_gen,
                program_source=active_src,
                ca_paired_gate_receipt_blake3=(
                    str(ca_paired_rcpt.get("receipt_blake3"))
                    if isinstance(ca_paired_rcpt, dict) and ca_paired_rcpt.get("receipt_blake3")
                    else None
                ),
                kernel_slots_blake3=next_kernel_slots_b3,
                promoted_from_epoch=str(ws.name),
            )
        except Exception:  # noqa: BLE001
            hotswap_slot = None

    # 100x RSI v6 (F4): Cross-Epoch MAP-Elites Meta Archive (`meta_archive.json`)
    meta_archive_entries_count: int | None = None
    if _is_v6_enabled() and not args.dry_run and has_cand and cand_src is not None and cand_sb is not None:
        try:
            import v6_meta_archive as v6ma

            archive_path = state_path.parent / "meta_archive.json"
            entry = v6ma.MetaArchiveEntry(
                epoch_id=str(ws.name),
                candidate_sha256=hashlib.sha256(cand_src.encode("utf-8")).hexdigest(),
                parent_meta_gen=int(st.meta_generation),
                has_select_next=bool(cand_sb.has_hook("select_next_repair_action")),
                meta_wins=int(meta_wins),
                meta_losses=int(meta_losses),
                cand_recovered=int(cand_recovered),
                parent_recovered=int(parent_recovered),
                turn0_misses=int(turn0_misses),
                verdict=str(decision.verdict),
                runtime_errors=len(cand_runtime_errors),
                hook_summary=str(v6ma.extract_hook_summary(cand_src)),
            )
            updated_archive = v6ma.record_meta_archive_entry(archive_path, entry)
            meta_archive_entries_count = len(updated_archive)
        except ImportError:
            meta_archive_entries_count = None

    rcpt = {
        "verdict": decision.verdict,
        "promote": decision.promote,
        "reason": decision.reason,
        "meta_generation_before": st.meta_generation,
        "meta_generation_after": next_meta_gen,
        "active_meta_program_path": str(active_path),
        "active_meta_program_blake3": active_b3,
        "active_meta_program_bao_root": active_bao_root,
        "meta_kernel_slots_blake3": next_kernel_slots_b3,
        "iroh_hotswap_slot": hotswap_slot,
        "kernel_evolution": kernel_evolve_rcpt,
        "turn0_misses": turn0_misses,
        "parent_recovered": parent_recovered,
        "cand_recovered": cand_recovered,
        "meta_wins": meta_wins,
        "meta_losses": meta_losses,
        "meta_p_one_sided": decision.p_one_sided,
        "ca_paired_gate_receipt": ca_paired_rcpt,
        "ca_step_cache": meta_ca_cache.stats.to_dict() if meta_ca_cache is not None else None,
        "meta_bench_source": meta_bench_source,
        "meta_bench_manifest": meta_bench_manifest,
        "cand_runtime_errors": cand_runtime_errors,
        "elapsed_secs": round(time.perf_counter() - t0, 2),
    }
    if meta_archive_entries_count is not None:
        rcpt["meta_archive_entries_count"] = int(meta_archive_entries_count)
    rcpt_path = ws / "meta_eval_receipt.json"
    _write_json(rcpt_path, rcpt)
    if nca.discover_rsi_noble_ca_bin():
        r_put = nca.put_file(rcpt_path, state_dir=ca_sd)
        rcpt["ca_meta_eval_receipt_blake3"] = str(r_put["full_blob_blake3"])
        _write_json(rcpt_path, rcpt)
    print(json.dumps(rcpt))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Real Code-Level Open-Ended Meta-RSI atomic stage CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    pm = sub.add_parser("propose-meta-mutation", help="Have G_t propose candidate M_{t+1} code + Noble kernel opt")
    pm.add_argument("--state-path", default=str(DEFAULT_STATE_PATH))
    pm.add_argument("--ws", required=True)
    pm.add_argument("--endpoint", required=True)
    pm.add_argument("--peer-endpoint", default="")
    pm.add_argument("--attempts", type=int, default=6)
    pm.add_argument("--meta-candidates", type=int, default=3)
    pm.add_argument("--meta-screen-tasks", type=int, default=0)
    pm.add_argument("--kernel-repair-turns", type=int, default=4)
    pm.add_argument("--turn1-temp", type=float, default=0.0)
    pm.add_argument("--turn2-temp", type=float, default=0.35)
    pm.add_argument("--budget-calls", type=int, default=3)
    pm.add_argument("--noble-bin", default=DEFAULT_NOBLE_BIN)
    pm.add_argument("--target-kernel", default="skill_router_dot")
    pm.add_argument("--ca-state-dir", default=None)
    pm.add_argument("--dry-run", action="store_true")

    ek = sub.add_parser("evolve-single-kernel", help="Parallel-safe scratch-CA Pareto repair loop for one Noble kernel")
    ek.add_argument("--state-path", default=str(DEFAULT_STATE_PATH))
    ek.add_argument("--ws", required=True)
    ek.add_argument("--endpoint", required=True)
    ek.add_argument("--target-kernel", required=True)
    ek.add_argument("--kernel-repair-turns", type=int, default=8)
    ek.add_argument("--noble-bin", default=DEFAULT_NOBLE_BIN)
    ek.add_argument("--ca-state-dir", default=None)
    ek.add_argument("--dry-run", action="store_true")

    ck = sub.add_parser("commit-evolved-kernels", help="Sequentially commit ws/kernel_proposals/*.rs into live Mantle CA Store")
    ck.add_argument("--ws", required=True)
    ck.add_argument("--ca-state-dir", default=None)

    em = sub.add_parser("eval-and-gate-meta", help="Causally evaluate M_cand vs M_parent and hot-swap CA store")
    em.add_argument("--state-path", default=str(DEFAULT_STATE_PATH))
    em.add_argument("--ws", required=True)
    em.add_argument("--endpoint", required=True)
    em.add_argument("--peer-endpoint", default="")
    em.add_argument("--noble-bin", default=DEFAULT_NOBLE_BIN)
    em.add_argument("--meta-val-tasks", type=int, default=8)
    em.add_argument("--min-net-gain", type=int, default=2)
    em.add_argument("--turn1-temp", type=float, default=0.0)
    em.add_argument("--turn2-temp", type=float, default=0.35)
    em.add_argument("--budget-calls", type=int, default=3)
    em.add_argument("--ca-state-dir", default=None)
    em.add_argument("--dry-run", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "propose-meta-mutation":
        return cmd_propose_meta_mutation(args)
    if args.cmd == "evolve-single-kernel":
        return cmd_evolve_single_kernel(args)
    if args.cmd == "commit-evolved-kernels":
        return cmd_commit_evolved_kernels(args)
    if args.cmd == "eval-and-gate-meta":
        return cmd_eval_and_gate_meta(args)
    raise mrc.MetaRsiError("E_META_UNKNOWN_CMD", f"Unknown cmd `{args.cmd}`")


if __name__ == "__main__":
    raise SystemExit(main())

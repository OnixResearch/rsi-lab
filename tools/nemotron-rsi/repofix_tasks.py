"""Multi-File Stateful Python Repository Bug-Fix Benchmark (`Sprint 75: Nemotron-RepoFix-RSI-v1`).

Four real-world stateful multi-module Python systems packages (`K = 4` zero-label router clusters):
  Cluster 0 (`ledger_pkg`): Transactional Double-Entry Ledger
    - Tier-1 (`repo_t1_ledger_holds`): single-file repair in `ledger_pkg/ops.py`
    - Tier-2 (`repo_t2_ledger_savepoints`): cross-module repair in `ledger_pkg/policy.py` + `ledger_pkg/ops.py`
  Cluster 1 (`dag_pkg`): Incremental DAG Build Scheduler
    - Tier-1 (`repo_t1_dag_invalidation`): single-file repair in `dag_pkg/scheduler.py`
    - Tier-2 (`repo_t2_dag_cancellation`): cross-module repair in `dag_pkg/cache.py` + `dag_pkg/scheduler.py`
  Cluster 2 (`quota_pkg`): Hierarchical Sliding-Window & Lease Quota Limiter
    - Tier-1 (`repo_t1_quota_window`): single-file repair in `quota_pkg/limiter.py`
    - Tier-2 (`repo_t2_quota_leases`): cross-module repair in `quota_pkg/rules.py` + `quota_pkg/limiter.py`
  Cluster 3 (`mvcc_pkg`): Versioned MVCC Key-Value Store
    - Tier-1 (`repo_t1_mvcc_snapshot`): single-file repair in `mvcc_pkg/store.py`
    - Tier-2 (`repo_t2_mvcc_compaction`): cross-module repair in `mvcc_pkg/wal.py` + `mvcc_pkg/store.py`

Every candidate emits `<<<FILE: relpath>>> ... <<<END_FILE>>>` blocks, is AST-audited for safety
(no `os`/`sys`/`subprocess`/`open`/`eval`/`exec`), overlaid onto a fresh isolated temporary package
directory, and verified in a resource-limited `python3 -I` subprocess against stateful multi-step
API traces with real cross-module Python imports.
"""

from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile
from typing import Any, Callable, Mapping, Sequence

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import sleep_scale_tasks as sst  # noqa: E402

REPO_T1_FAMILIES: tuple[str, ...] = (
    "repo_t1_ledger_holds",
    "repo_t1_dag_invalidation",
    "repo_t1_quota_window",
    "repo_t1_mvcc_snapshot",
)

REPO_T2_FAMILIES: tuple[str, ...] = (
    "repo_t2_ledger_savepoints",
    "repo_t2_dag_cancellation",
    "repo_t2_quota_leases",
    "repo_t2_mvcc_compaction",
)

REPO_OOD_FAMILIES: tuple[str, ...] = (
    "ss_oof_py_minmax_partition_k",
    "ss_oof_bv64_gray_window_opt",
)

REPOFIX_SYSTEM_PROMPT = (
    "You are an expert Python 3 software engineer repairing stateful multi-file Python packages.\n"
    "Response format (be concise — NO prose, NO markdown fences, ZERO `#` comments):\n"
    "Emit ONLY the repaired editable file(s) using exact `<<<FILE: relpath>>>` and `<<<END_FILE>>>` blocks, then stop immediately.\n"
    "Rules:\n"
    "- Keep all class/method signatures and relative cross-module imports intact.\n"
    "- Standard library imports allowed ONLY from: dataclasses, math, collections, heapq, bisect, itertools, functools, typing.\n"
    "- Do NOT use eval, exec, open, os, sys, subprocess, or print."
)

ALLOWED_REPO_STDLIB = frozenset(
    {"math", "collections", "heapq", "bisect", "itertools", "functools", "typing", "dataclasses", "hashlib"}
)
FORBIDDEN_REPO_CALLS = sst.FORBIDDEN_CALLS

_RE_FILE_HEADER = re.compile(r"^<{1,}FILE:\s*([A-Za-z0-9_./-]+)\s*>+\s*$", flags=re.MULTILINE)
_RE_END_MARKER = re.compile(r"^<{1,}END_FILE>+\s*$", flags=re.MULTILINE)


@dataclass(frozen=True)
class RepoFixSpec:
    """Typed specification for a multi-file stateful Python repository bug-fix task."""

    package_name: str
    base_files: tuple[tuple[str, str], ...]
    editable_files: tuple[str, ...]
    entry_module: str
    entry_fn: str


def format_repo_patch(files: Mapping[str, str], editable_order: Sequence[str]) -> str:
    """Serialize edited repository files into canonical `<<<FILE: ...>>>` blocks."""
    parts: list[str] = []
    for rel in editable_order:
        body = files[rel].rstrip()
        parts.append(f"<<<FILE: {rel}>>>\n{body}\n<<<END_FILE>>>")
    return "\n\n".join(parts) + "\n"


def _strip_outer_code_fences(body: str) -> str:
    lines = body.strip().splitlines()
    if lines and lines[0].lstrip().startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines).strip()


def parse_repo_patch(
    raw: str,
    editable_files: Sequence[str],
    *,
    base_file_names: Sequence[str] = (),
) -> tuple[dict[str, str] | None, str]:
    """Extract and validate `<<<FILE: relpath>>> ... <<<END_FILE>>>` patches (fail-closed)."""
    allowed = set(editable_files)
    readonly_known = set(base_file_names) - allowed
    headers = list(_RE_FILE_HEADER.finditer(raw))
    if not headers:
        if len(editable_files) == 1:
            code = sst.extract_python_solution(raw)
            if code.strip():
                return {editable_files[0]: code.strip() + "\n"}, "E_NONE"
        return None, "E_REPO_PATCH_EXTRACT"

    parsed: dict[str, str] = {}
    for idx, m in enumerate(headers):
        raw_rel = m.group(1).strip()
        if ".." in raw_rel.split("/") or raw_rel.startswith("/"):
            return None, "E_REPO_PATH_TRAVERSAL"
        rel = raw_rel[2:] if raw_rel.startswith("./") else raw_rel
        if rel in readonly_known:
            continue
        if rel not in allowed:
            return None, f"E_REPO_UNKNOWN_FILE:{rel}"
        body_start = m.end()
        body_end = headers[idx + 1].start() if idx + 1 < len(headers) else len(raw)
        chunk = raw[body_start:body_end]
        end_m = _RE_END_MARKER.search(chunk)
        if end_m is not None:
            chunk = chunk[: end_m.start()]
        cleaned = _strip_outer_code_fences(chunk)
        parsed[rel] = cleaned + "\n"

    missing = [f for f in editable_files if f not in parsed]
    if missing:
        return None, f"E_REPO_MISSING_FILE:{','.join(missing)}"
    return parsed, "E_NONE"


def audit_repo_patch_ast(files: Mapping[str, str], package_name: str) -> tuple[bool, str, str]:
    """Static AST safety check across all edited files in a candidate repo patch."""
    allowed_roots = ALLOWED_REPO_STDLIB | {package_name}
    for rel, code in files.items():
        if not code.strip():
            return False, f"E_PY_EXTRACT:{rel}", f"Empty file body for {rel}"
        try:
            tree = ast.parse(code, filename=rel)
        except SyntaxError as exc:
            return False, f"E_PY_SYNTAX:{rel}", f"{rel}:{exc.lineno}: {exc.msg}"
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    if root not in allowed_roots:
                        return False, f"E_PY_FORBIDDEN_IMPORT:{root}", f"Forbidden import {root} in {rel}"
            elif isinstance(node, ast.ImportFrom):
                if node.level > 0:
                    continue
                mod = (node.module or "").split(".")[0]
                if mod not in allowed_roots:
                    return False, f"E_PY_FORBIDDEN_IMPORT:{mod}", f"Forbidden import {mod} in {rel}"
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_REPO_CALLS:
                    return False, f"E_PY_FORBIDDEN_CALL:{node.func.id}", f"Forbidden call {node.func.id} in {rel}"
    return True, "E_NONE", ""


_REPO_WORKER_SCRIPT = r"""
import importlib, json, resource, signal, sys

def _alarm(_s, _f):
    raise TimeoutError("repo_task_timeout")

resource.setrlimit(resource.RLIMIT_CPU, (3, 3))
try:
    resource.setrlimit(resource.RLIMIT_AS, (512 * 1024 * 1024, 512 * 1024 * 1024))
except Exception:
    pass

payload = json.loads(sys.stdin.read())
sys.path.insert(0, payload["repo_dir"])
entry_mod = payload["entry_module"]
entry_fn = payload["entry_fn"]
cases = payload["cases"]

try:
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(2)
    mod = importlib.import_module(entry_mod)
    fn = getattr(mod, entry_fn, None)
    if not callable(fn):
        print(json.dumps({"ok": False, "err": "E_PY_MISSING_FN", "passed": 0, "fb": f"Missing callable {entry_mod}.{entry_fn}"}))
        sys.exit(0)
    passed = 0
    for idx, (args, expected) in enumerate(cases):
        got = fn(*args)
        if got != expected:
            fb = f"Scenario {idx} failed: expected={expected!r} got={got!r}"
            if isinstance(got, list) and isinstance(expected, list):
                ops = args[0] if args and isinstance(args[0], list) else []
                for step_i in range(max(len(got), len(expected))):
                    g_i = got[step_i] if step_i < len(got) else "<MISSING>"
                    e_i = expected[step_i] if step_i < len(expected) else "<EXTRA>"
                    if g_i != e_i:
                        op_raw = ops[step_i] if step_i < len(ops) else f"step_{step_i}"
                        if isinstance(op_raw, dict) and "build_id" in op_raw:
                            op_desc = f"build_id={op_raw.get('build_id')} failing={op_raw.get('failing')} inv={op_raw.get('invalidate_prefix', '')!r}"
                        else:
                            op_desc = repr(op_raw)[:90]
                        fb = f"Scenario {idx} diverged at step {step_i} ({op_desc}): expected={e_i!r} got={g_i!r}"
                        break
            print(json.dumps({"ok": False, "err": "E_PY_WRONG_ANSWER", "passed": passed, "fb": fb}))
            sys.exit(0)
        passed += 1
    signal.alarm(0)
    print(json.dumps({"ok": True, "err": "E_NONE", "passed": passed, "fb": ""}))
except TimeoutError:
    print(json.dumps({"ok": False, "err": "E_PY_TIMEOUT", "passed": 0, "fb": "Repo verification exceeded timeout"}))
except Exception as exc:
    print(json.dumps({"ok": False, "err": "E_PY_RUNTIME", "passed": 0, "fb": f"{type(exc).__name__}: {exc}"}))
"""


def verify_repo_solution(
    raw_output: str,
    *,
    repo_spec: RepoFixSpec,
    test_cases: Sequence[tuple[tuple[Any, ...], Any]],
    timeout_secs: float = 4.0,
) -> sst.PyVerifyResult:
    """Apply candidate multi-file patch to an isolated temp repo and verify all scenarios."""
    total = len(test_cases)
    parsed, p_err = parse_repo_patch(
        raw_output,
        repo_spec.editable_files,
        base_file_names=[rel for rel, _ in repo_spec.base_files],
    )
    if parsed is None:
        return sst.PyVerifyResult(
            ok=False,
            err_code=p_err,
            passed_cases=0,
            total_cases=total,
            first_failure_feedback=f"Patch extraction failed: {p_err}. Emit exact `<<<FILE: relpath>>>` ... `<<<END_FILE>>>` blocks for {list(repo_spec.editable_files)}.",
        )
    safe, ast_err, ast_detail = audit_repo_patch_ast(parsed, repo_spec.package_name)
    if not safe:
        return sst.PyVerifyResult(
            ok=False,
            err_code=ast_err,
            passed_cases=0,
            total_cases=total,
            first_failure_feedback=f"AST safety check failed ({ast_err}): {ast_detail}",
        )

    merged = dict(repo_spec.base_files)
    merged.update(parsed)
    with tempfile.TemporaryDirectory(prefix="rsi_repo_") as tmp:
        root = Path(tmp)
        for rel, content in merged.items():
            dst = root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(content, encoding="utf-8")
        payload = json.dumps(
            {
                "repo_dir": str(root),
                "entry_module": repo_spec.entry_module,
                "entry_fn": repo_spec.entry_fn,
                "cases": [[list(args), exp] for args, exp in test_cases],
            }
        )
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", _REPO_WORKER_SCRIPT],
                input=payload,
                capture_output=True,
                text=True,
                timeout=timeout_secs,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return sst.PyVerifyResult(
                ok=False,
                err_code="E_PY_TIMEOUT",
                passed_cases=0,
                total_cases=total,
                first_failure_feedback="Subprocess verification timed out.",
            )
        if proc.returncode != 0 or not proc.stdout.strip():
            return sst.PyVerifyResult(
                ok=False,
                err_code="E_PY_RUNTIME",
                passed_cases=0,
                total_cases=total,
                first_failure_feedback=(proc.stderr or "Empty verifier output").strip()[:400],
            )
        try:
            res = json.loads(proc.stdout.strip().splitlines()[-1])
        except json.JSONDecodeError:
            return sst.PyVerifyResult(
                ok=False,
                err_code="E_PY_RUNTIME",
                passed_cases=0,
                total_cases=total,
                first_failure_feedback="Malformed verifier JSON output.",
            )
        return sst.PyVerifyResult(
            ok=bool(res.get("ok", False)),
            err_code=str(res.get("err", "E_PY_RUNTIME")),
            passed_cases=int(res.get("passed", 0)),
            total_cases=total,
            first_failure_feedback=str(res.get("fb", ""))[:600],
        )


def verify_repo_batch_fast(
    jobs: Sequence[tuple[str, RepoFixSpec, Sequence[tuple[tuple[Any, ...], Any]]]],
    *,
    max_workers: int = 8,
) -> list[sst.PyVerifyResult]:
    """Verify a batch of multi-file repo candidates in parallel isolated subprocesses."""
    if not jobs:
        return []
    with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(jobs)))) as pool:
        return list(
            pool.map(
                lambda item: verify_repo_solution(item[0], repo_spec=item[1], test_cases=item[2]),
                jobs,
            )
        )


def _eval_reference_scenarios(
    repo_spec: RepoFixSpec,
    fixed_files: Mapping[str, str],
    scenario_inputs: Sequence[tuple[Any, ...]],
) -> tuple[tuple[tuple[Any, ...], Any], ...]:
    merged = dict(repo_spec.base_files)
    merged.update(fixed_files)
    script = r"""
import importlib, json, sys
p = json.loads(sys.stdin.read())
sys.path.insert(0, p["repo_dir"])
fn = getattr(importlib.import_module(p["entry_module"]), p["entry_fn"])
print(json.dumps([fn(*args) for args in p["inputs"]]))
"""
    with tempfile.TemporaryDirectory(prefix="rsi_ref_") as tmp:
        root = Path(tmp)
        for rel, content in merged.items():
            dst = root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(content, encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, "-I", "-c", script],
            input=json.dumps(
                {
                    "repo_dir": str(root),
                    "entry_module": repo_spec.entry_module,
                    "entry_fn": repo_spec.entry_fn,
                    "inputs": [list(args) for args in scenario_inputs],
                }
            ),
            capture_output=True,
            text=True,
            timeout=5.0,
            check=True,
        )
        outputs = json.loads(proc.stdout.strip())
    return tuple((args, out) for args, out in zip(scenario_inputs, outputs))


def _format_repo_problem_statement(
    *,
    title: str,
    spec_bullets: Sequence[str],
    base_files: Sequence[tuple[str, str]],
    editable_files: Sequence[str],
    public_examples: Sequence[tuple[tuple[Any, ...], Any]],
) -> str:
    lines: list[str] = [
        f"Repository Bug-Fix Task: {title}",
        "",
        "Required Stateful Invariants:",
    ]
    for b in spec_bullets:
        lines.append(f"- {b}")
    lines.append("")
    lines.append(f"Editable file(s) to repair: {', '.join(editable_files)}")
    lines.append("Current repository files (READ-ONLY files stay unchanged; EDITABLE file(s) contain bugs):")
    for rel, content in base_files:
        if rel.endswith("__init__.py") and not content.strip():
            continue
        tag = "EDITABLE" if rel in editable_files else "READ-ONLY"
        lines.append(f"\n[{tag}] <<<FILE: {rel}>>>\n{content.rstrip()}\n<<<END_FILE>>>")
    lines.append("\nPublic verification scenarios (expected traces from the fixed repository):")
    for i, (args, exp) in enumerate(public_examples):
        lines.append(f"Scenario {i}: ops={args[0]!r}\nExpected={exp!r}")
    lines.append(
        "\nEmit ONLY the repaired editable file(s) using exact `<<<FILE: relpath>>>` and `<<<END_FILE>>>` blocks "
        "(no prose outside blocks). Keep all signatures and relative imports intact."
    )
    return "\n".join(lines)


# ===========================================================================
# Cluster 0: Transactional Double-Entry Ledger (`ledger_pkg`)
# ===========================================================================

def _gen_repo_t1_ledger_holds(rng: random.Random, task_id: str, split_id: str, tier: int) -> sst.SleepScaleTask:
    fee_bps = rng.randint(50, 350)
    min_fee = rng.randint(2, 19)
    overdraft = rng.randint(20, 220)
    hold_ttl = rng.randint(3, 15)

    models_py = """from dataclasses import dataclass

@dataclass
class Account:
    balance: int = 0
    held: int = 0

@dataclass
class Hold:
    hold_id: str
    acct: str
    amount: int
    created_ts: int
    status: str = "OPEN"

class LedgerState:
    def __init__(self) -> None:
        self.accounts: dict[str, Account] = {}
        self.holds: dict[str, Hold] = {}
        self.seen_keys: dict[str, tuple[str, int]] = {}
        self.fee_revenue: int = 0

    def acct(self, name: str) -> Account:
        if name not in self.accounts:
            self.accounts[name] = Account()
        return self.accounts[name]

    def snap_dict(self) -> dict[str, int]:
        out = {f"{k}:bal": v.balance for k, v in sorted(self.accounts.items())}
        for k, v in sorted(self.accounts.items()):
            out[f"{k}:held"] = v.held
        out["fees"] = self.fee_revenue
        return out
"""
    policy_py = """def compute_fee(amount: int, fee_bps: int, min_fee: int) -> int:
    if amount <= 0:
        return 0
    raw = (amount * fee_bps + 9999) // 10000
    return raw if raw >= min_fee else min_fee

def available_funds(balance: int, held: int, overdraft_limit: int) -> int:
    return balance - held + overdraft_limit
"""
    buggy_ops_py = f"""from .models import Hold, LedgerState
from .policy import available_funds, compute_fee

FEE_BPS = {fee_bps}
MIN_FEE = {min_fee}
OVERDRAFT_LIMIT = {overdraft}
HOLD_TTL = {hold_ttl}

def expire_holds(st: LedgerState, now_ts: int) -> None:
    for h in st.holds.values():
        if h.status == "OPEN" and (now_ts - h.created_ts) > HOLD_TTL:
            h.status = "EXPIRED"

def place_hold(st: LedgerState, key: str, hold_id: str, acct: str, amount: int, ts: int) -> tuple[str, int]:
    expire_holds(st, ts)
    if key in st.seen_keys:
        return st.seen_keys[key]
    a = st.acct(acct)
    if a.balance < amount:
        return ("ERR_FUNDS", a.balance)
    a.held += amount
    st.holds[hold_id] = Hold(hold_id, acct, amount, ts)
    res = ("OK", a.held)
    st.seen_keys[key] = res
    return res

def capture_hold(st: LedgerState, key: str, hold_id: str, dst: str, capture_amt: int, ts: int) -> tuple[str, int]:
    expire_holds(st, ts)
    if key in st.seen_keys:
        return st.seen_keys[key]
    h = st.holds.get(hold_id)
    if h is None or h.status != "OPEN" or capture_amt > h.amount or capture_amt <= 0:
        return ("ERR_HOLD", 0)
    src_a, dst_a = st.acct(h.acct), st.acct(dst)
    fee = compute_fee(capture_amt, FEE_BPS, MIN_FEE)
    src_a.held -= capture_amt
    src_a.balance -= capture_amt + fee
    dst_a.balance += capture_amt
    st.fee_revenue += fee
    h.status = "CAPTURED"
    res = ("OK", src_a.balance)
    st.seen_keys[key] = res
    return res
"""
    fixed_ops_py = f"""from .models import Hold, LedgerState
from .policy import available_funds, compute_fee

FEE_BPS = {fee_bps}
MIN_FEE = {min_fee}
OVERDRAFT_LIMIT = {overdraft}
HOLD_TTL = {hold_ttl}

def expire_holds(st: LedgerState, now_ts: int) -> None:
    for h in st.holds.values():
        if h.status == "OPEN" and (now_ts - h.created_ts) >= HOLD_TTL:
            h.status = "EXPIRED"
            st.acct(h.acct).held -= h.amount

def place_hold(st: LedgerState, key: str, hold_id: str, acct: str, amount: int, ts: int) -> tuple[str, int]:
    expire_holds(st, ts)
    if key in st.seen_keys:
        return st.seen_keys[key]
    a = st.acct(acct)
    if hold_id in st.holds:
        return ("ERR_HOLD", a.held)
    avail = available_funds(a.balance, a.held, OVERDRAFT_LIMIT)
    if avail < amount:
        return ("ERR_FUNDS", avail)
    a.held += amount
    st.holds[hold_id] = Hold(hold_id, acct, amount, ts)
    res = ("OK", a.held)
    st.seen_keys[key] = res
    return res

def capture_hold(st: LedgerState, key: str, hold_id: str, dst: str, capture_amt: int, ts: int) -> tuple[str, int]:
    expire_holds(st, ts)
    if key in st.seen_keys:
        return st.seen_keys[key]
    h = st.holds.get(hold_id)
    if h is None or h.status != "OPEN" or capture_amt > h.amount or capture_amt <= 0:
        return ("ERR_HOLD", 0)
    src_a, dst_a = st.acct(h.acct), st.acct(dst)
    fee = compute_fee(capture_amt, FEE_BPS, MIN_FEE)
    avail = available_funds(src_a.balance, src_a.held - h.amount, OVERDRAFT_LIMIT)
    if avail < capture_amt + fee:
        return ("ERR_FUNDS", avail)
    src_a.held -= h.amount
    src_a.balance -= capture_amt + fee
    dst_a.balance += capture_amt
    st.fee_revenue += fee
    h.status = "CAPTURED"
    res = ("OK", src_a.balance)
    st.seen_keys[key] = res
    return res
"""
    runner_py = """from .models import LedgerState
from .ops import capture_hold, expire_holds, place_hold
from .policy import available_funds, compute_fee

def run_ledger_ops(ops: list[list]) -> list:
    st = LedgerState()
    trace = []
    for op in ops:
        k = op[0]
        if k == "dep":
            expire_holds(st, op[4])
            a = st.acct(op[2])
            a.balance += op[3]
            trace.append(["OK", a.balance])
        elif k == "hold":
            trace.append(list(place_hold(st, op[1], op[2], op[3], op[4], op[5])))
        elif k == "cap":
            trace.append(list(capture_hold(st, op[1], op[2], op[3], op[4], op[5])))
        elif k == "snap":
            expire_holds(st, op[1])
            trace.append(st.snap_dict())
    return trace
"""
    base_files = (
        ("ledger_pkg/__init__.py", ""),
        ("ledger_pkg/models.py", models_py),
        ("ledger_pkg/policy.py", policy_py),
        ("ledger_pkg/ops.py", buggy_ops_py),
        ("ledger_pkg/runner.py", runner_py),
    )
    spec = RepoFixSpec(
        package_name="ledger_pkg",
        base_files=base_files,
        editable_files=("ledger_pkg/ops.py",),
        entry_module="ledger_pkg.runner",
        entry_fn="run_ledger_ops",
    )

    def _rand_ops() -> list[list[Any]]:
        d1 = rng.randint(80, 220)
        h1 = rng.randint(40, 110)
        cap1 = rng.randint(15, h1 - 5)
        h2 = rng.randint(25, 70)
        return [
            ["dep", "k1", "alice", d1, 1],
            ["hold", "k2", "h1", "alice", h1, 2],
            ["hold", "k2b", "h1", "alice", 10, 2],
            ["cap", "k3", "h1", "bob", cap1, 3],
            ["cap", "k3", "h1", "bob", cap1, 3],
            ["snap", 3],
            ["hold", "k5", "h2", "alice", h2, 5],
            ["snap", 5 + hold_ttl],
            ["hold", "k6", "h3", "alice", d1 + overdraft + 50, 5 + hold_ttl + 1],
            ["snap", 5 + hold_ttl + 2],
        ]

    scenario_inputs = [(_rand_ops(),) for _ in range(8)]
    cases = _eval_reference_scenarios(spec, {"ledger_pkg/ops.py": fixed_ops_py}, scenario_inputs)
    bullets = [
        f"`expire_holds`: expire OPEN holds when `(now_ts - h.created_ts) >= HOLD_TTL` (`{hold_ttl}`) AND subtract `h.amount` from `st.acct(h.acct).held`.",
        "`place_hold`: reject duplicate `hold_id in st.holds` with `('ERR_HOLD', a.held)`, and check `avail = available_funds(a.balance, a.held, OVERDRAFT_LIMIT); if avail < amount: return ('ERR_FUNDS', avail)`.",
        "`capture_hold`: check `avail = available_funds(src_a.balance, src_a.held - h.amount, OVERDRAFT_LIMIT); if avail < capture_amt + fee: return ('ERR_FUNDS', avail)`, and subtract the FULL `h.amount` from `src_a.held` (not `capture_amt`).",
    ]
    prompt_body = _format_repo_problem_statement(
        title="Transactional Double-Entry Ledger (`ledger_pkg`)",
        spec_bullets=bullets,
        base_files=base_files,
        editable_files=spec.editable_files,
        public_examples=cases[:1],
    )
    return sst.SleepScaleTask(
        task_id=task_id,
        split_id=split_id,
        family="repo_t1_ledger_holds",
        domain="repo_python",
        tier=tier,
        fn_name="run_ledger_ops",
        signature="<<<FILE: ledger_pkg/ops.py>>>",
        problem_statement=prompt_body,
        public_examples=cases[:1],
        test_cases=cases,
        reference_code=format_repo_patch({"ledger_pkg/ops.py": fixed_ops_py}, spec.editable_files),
        stub_code=format_repo_patch({"ledger_pkg/ops.py": buggy_ops_py}, spec.editable_files),
        semantic_fingerprint=sst._fingerprint(
            "repo_t1_ledger_holds",
            {"fee_bps": fee_bps, "min_fee": min_fee, "overdraft": overdraft, "hold_ttl": hold_ttl},
        ),
        repo_spec=spec,
    )


def _gen_repo_t2_ledger_savepoints(rng: random.Random, task_id: str, split_id: str, tier: int) -> sst.SleepScaleTask:
    base_bps = rng.choice([80, 100, 120, 150])
    high_bps = base_bps + rng.choice([100, 150, 200])
    tier_cut = rng.randint(60, 140)
    min_fee = rng.randint(3, 10)
    overdraft = rng.randint(25, 85)
    hold_ttl = rng.randint(4, 8)
    refund_pct = rng.choice([50, 75, 100])

    models_py = """from dataclasses import dataclass

@dataclass
class Account:
    balance: int = 0
    held: int = 0

@dataclass
class Hold:
    hold_id: str
    acct: str
    amount: int
    created_ts: int
    status: str = "OPEN"

@dataclass
class TxRecord:
    tx_id: str
    src: str
    dst: str
    amount: int
    fee: int
    reversed: bool = False

class LedgerState:
    def __init__(self) -> None:
        self.accounts: dict[str, Account] = {}
        self.holds: dict[str, Hold] = {}
        self.txs: dict[str, TxRecord] = {}
        self.seen_keys: dict[str, tuple[str, int]] = {}
        self.fee_revenue: int = 0
        self.savepoints: list[tuple[str, dict]] = []

    def acct(self, name: str) -> Account:
        if name not in self.accounts:
            self.accounts[name] = Account()
        return self.accounts[name]

    def snap_dict(self) -> dict[str, int]:
        out = {f"{k}:bal": v.balance for k, v in sorted(self.accounts.items())}
        for k, v in sorted(self.accounts.items()):
            out[f"{k}:held"] = v.held
        out["fees"] = self.fee_revenue
        out["open_holds"] = sum(1 for h in self.holds.values() if h.status == "OPEN")
        return out

    def expire_holds(self, now_ts: int, hold_ttl: int) -> None:
        for h in self.holds.values():
            if h.status == "OPEN" and (now_ts - h.created_ts) >= hold_ttl:
                h.status = "EXPIRED"
                self.acct(h.acct).held -= h.amount
"""
    buggy_policy_py = f"""BASE_BPS = {base_bps}
HIGH_BPS = {high_bps}
TIER_CUTOFF = {tier_cut}
MIN_FEE = {min_fee}
OVERDRAFT_LIMIT = {overdraft}
HOLD_TTL = {hold_ttl}
REFUND_FEE_PCT = {refund_pct}

def compute_tiered_fee(amount: int) -> int:
    if amount <= 0:
        return 0
    raw = (amount * BASE_BPS + 9999) // 10000
    return raw if raw >= MIN_FEE else MIN_FEE

def compute_reversal_fee_refund(fee: int) -> int:
    return 0

def available_funds(balance: int, held: int) -> int:
    return balance - held + OVERDRAFT_LIMIT
"""
    fixed_policy_py = f"""BASE_BPS = {base_bps}
HIGH_BPS = {high_bps}
TIER_CUTOFF = {tier_cut}
MIN_FEE = {min_fee}
OVERDRAFT_LIMIT = {overdraft}
HOLD_TTL = {hold_ttl}
REFUND_FEE_PCT = {refund_pct}

def compute_tiered_fee(amount: int) -> int:
    if amount <= 0:
        return 0
    lo = min(amount, TIER_CUTOFF)
    hi = max(0, amount - TIER_CUTOFF)
    raw = (lo * BASE_BPS + hi * HIGH_BPS + 9999) // 10000
    return raw if raw >= MIN_FEE else MIN_FEE

def compute_reversal_fee_refund(fee: int) -> int:
    return (fee * REFUND_FEE_PCT) // 100

def available_funds(balance: int, held: int) -> int:
    return balance - held + OVERDRAFT_LIMIT
"""
    buggy_ops_py = """from .models import Account, Hold, LedgerState, TxRecord
from .policy import HOLD_TTL, available_funds, compute_reversal_fee_refund

def savepoint(st: LedgerState, name: str, ts: int) -> tuple[str, int]:
    st.expire_holds(ts, HOLD_TTL)
    snap = {
        "accounts": {k: (v.balance, v.held) for k, v in st.accounts.items()},
        "holds": {k: (h.hold_id, h.acct, h.amount, h.created_ts, h.status) for k, h in st.holds.items()},
        "txs": {k: (t.tx_id, t.src, t.dst, t.amount, t.fee, t.reversed) for k, t in st.txs.items()},
        "seen_keys": dict(st.seen_keys),
        "fee_revenue": st.fee_revenue,
    }
    st.savepoints.append((name, snap))
    return ("OK", len(st.savepoints))

def rollback_to(st: LedgerState, name: str, ts: int) -> tuple[str, int]:
    for idx in range(len(st.savepoints) - 1, -1, -1):
        if st.savepoints[idx][0] == name:
            _, snap = st.savepoints[idx]
            st.accounts = {k: Account(b, h) for k, (b, h) in snap["accounts"].items()}
            st.holds = {k: Hold(*vals) for k, vals in snap["holds"].items()}
            st.txs = dict(st.txs)
            st.seen_keys = dict(st.seen_keys)
            st.fee_revenue = snap["fee_revenue"]
            st.savepoints = st.savepoints[:idx]
            return ("OK", len(st.savepoints))
    return ("ERR_SP", len(st.savepoints))

def reverse_tx(st: LedgerState, key: str, tx_id: str, ts: int) -> tuple[str, int]:
    st.expire_holds(ts, HOLD_TTL)
    if key in st.seen_keys:
        return st.seen_keys[key]
    tx = st.txs.get(tx_id)
    if tx is None or tx.reversed:
        return ("ERR_TX", 0)
    src_a, dst_a = st.acct(tx.src), st.acct(tx.dst)
    avail = available_funds(dst_a.balance, dst_a.held)
    if avail < tx.amount:
        return ("ERR_FUNDS", avail)
    refund = compute_reversal_fee_refund(tx.fee)
    dst_a.balance -= tx.amount
    src_a.balance += tx.amount + refund
    st.fee_revenue -= refund
    tx.reversed = True
    res = ("OK", src_a.balance)
    st.seen_keys[key] = res
    return res
"""
    fixed_ops_py = """from .models import Account, Hold, LedgerState, TxRecord
from .policy import HOLD_TTL, available_funds, compute_reversal_fee_refund

def savepoint(st: LedgerState, name: str, ts: int) -> tuple[str, int]:
    st.expire_holds(ts, HOLD_TTL)
    snap = {
        "accounts": {k: (v.balance, v.held) for k, v in st.accounts.items()},
        "holds": {k: (h.hold_id, h.acct, h.amount, h.created_ts, h.status) for k, h in st.holds.items()},
        "txs": {k: (t.tx_id, t.src, t.dst, t.amount, t.fee, t.reversed) for k, t in st.txs.items()},
        "seen_keys": dict(st.seen_keys),
        "fee_revenue": st.fee_revenue,
    }
    st.savepoints.append((name, snap))
    return ("OK", len(st.savepoints))

def rollback_to(st: LedgerState, name: str, ts: int) -> tuple[str, int]:
    for idx in range(len(st.savepoints) - 1, -1, -1):
        if st.savepoints[idx][0] == name:
            _, snap = st.savepoints[idx]
            st.accounts = {k: Account(b, h) for k, (b, h) in snap["accounts"].items()}
            st.holds = {k: Hold(*vals) for k, vals in snap["holds"].items()}
            st.txs = {k: TxRecord(*vals) for k, vals in snap["txs"].items()}
            st.seen_keys = dict(snap["seen_keys"])
            st.fee_revenue = snap["fee_revenue"]
            st.savepoints = st.savepoints[:idx]
            st.expire_holds(ts, HOLD_TTL)
            return ("OK", len(st.savepoints))
    return ("ERR_SP", len(st.savepoints))

def reverse_tx(st: LedgerState, key: str, tx_id: str, ts: int) -> tuple[str, int]:
    st.expire_holds(ts, HOLD_TTL)
    if key in st.seen_keys:
        return st.seen_keys[key]
    tx = st.txs.get(tx_id)
    if tx is None or tx.reversed:
        return ("ERR_TX", 0)
    src_a, dst_a = st.acct(tx.src), st.acct(tx.dst)
    avail = available_funds(dst_a.balance, dst_a.held)
    if avail < tx.amount:
        return ("ERR_FUNDS", avail)
    refund = compute_reversal_fee_refund(tx.fee)
    dst_a.balance -= tx.amount
    src_a.balance += tx.amount + refund
    st.fee_revenue -= refund
    tx.reversed = True
    res = ("OK", src_a.balance)
    st.seen_keys[key] = res
    return res
"""
    runner_py = """from .models import Hold, LedgerState, TxRecord
from .ops import reverse_tx, rollback_to, savepoint
from .policy import HOLD_TTL, available_funds, compute_tiered_fee

def run_ledger_t2_ops(ops: list[list]) -> list:
    st = LedgerState()
    trace = []
    for op in ops:
        k = op[0]
        if k == "dep":
            st.expire_holds(op[4], HOLD_TTL)
            a = st.acct(op[2])
            a.balance += op[3]
            trace.append(["OK", a.balance])
        elif k == "hold":
            st.expire_holds(op[5], HOLD_TTL)
            a = st.acct(op[3])
            avail = available_funds(a.balance, a.held)
            if op[2] in st.holds:
                trace.append(["ERR_HOLD", a.held])
            elif avail < op[4]:
                trace.append(["ERR_FUNDS", avail])
            else:
                a.held += op[4]
                st.holds[op[2]] = Hold(op[2], op[3], op[4], op[5])
                trace.append(["OK", a.held])
        elif k == "cap":
            st.expire_holds(op[6], HOLD_TTL)
            if op[1] in st.seen_keys:
                trace.append(list(st.seen_keys[op[1]]))
            else:
                h = st.holds.get(op[3])
                if h is None or h.status != "OPEN" or op[5] > h.amount or op[5] <= 0:
                    trace.append(["ERR_HOLD", 0])
                else:
                    src_a, dst_a = st.acct(h.acct), st.acct(op[4])
                    fee = compute_tiered_fee(op[5])
                    avail = available_funds(src_a.balance, src_a.held - h.amount)
                    if avail < op[5] + fee:
                        trace.append(["ERR_FUNDS", avail])
                    else:
                        src_a.held -= h.amount
                        src_a.balance -= op[5] + fee
                        dst_a.balance += op[5]
                        st.fee_revenue += fee
                        h.status = "CAPTURED"
                        st.txs[op[2]] = TxRecord(op[2], h.acct, op[4], op[5], fee)
                        res = ("OK", src_a.balance)
                        st.seen_keys[op[1]] = res
                        trace.append(list(res))
        elif k == "rev":
            trace.append(list(reverse_tx(st, op[1], op[2], op[3])))
        elif k == "sp":
            trace.append(list(savepoint(st, op[1], op[2])))
        elif k == "rb":
            trace.append(list(rollback_to(st, op[1], op[2])))
        elif k == "snap":
            st.expire_holds(op[1], HOLD_TTL)
            trace.append(st.snap_dict())
    return trace
"""
    base_files = (
        ("ledger_pkg/__init__.py", ""),
        ("ledger_pkg/models.py", models_py),
        ("ledger_pkg/policy.py", buggy_policy_py),
        ("ledger_pkg/ops.py", buggy_ops_py),
        ("ledger_pkg/runner.py", runner_py),
    )
    spec = RepoFixSpec(
        package_name="ledger_pkg",
        base_files=base_files,
        editable_files=("ledger_pkg/policy.py", "ledger_pkg/ops.py"),
        entry_module="ledger_pkg.runner",
        entry_fn="run_ledger_t2_ops",
    )

    def _rand_ops() -> list[list[Any]]:
        d1 = rng.randint(160, 320)
        h1 = rng.randint(tier_cut + 20, tier_cut + 110)
        cap1 = rng.randint(tier_cut + 10, h1 - 5)
        h2 = rng.randint(30, 80)
        return [
            ["dep", "k1", "alice", d1, 1],
            ["hold", "k2", "h1", "alice", h1, 2],
            ["sp", "s1", 2],
            ["cap", "k3", "tx1", "h1", "bob", cap1, 3],
            ["hold", "k4", "h2", "bob", h2, 3],
            ["rev", "k5", "tx1", 4],
            ["rb", "s1", 4],
            ["cap", "k3", "tx1", "h1", "bob", cap1, 5],
            ["rev", "k6", "tx1", 5],
            ["rev", "k6", "tx1", 5],
            ["snap", 5 + hold_ttl],
        ]

    scenario_inputs = [(_rand_ops(),) for _ in range(8)]
    cases = _eval_reference_scenarios(
        spec,
        {"ledger_pkg/policy.py": fixed_policy_py, "ledger_pkg/ops.py": fixed_ops_py},
        scenario_inputs,
    )
    bullets = [
        f"In `ledger_pkg/policy.py` -> `compute_tiered_fee(amount)`: charge `BASE_BPS={base_bps}` on `lo = min(amount, TIER_CUTOFF={tier_cut})` and `HIGH_BPS={high_bps}` on `hi = max(0, amount - TIER_CUTOFF)`: `raw = (lo * BASE_BPS + hi * HIGH_BPS + 9999) // 10000`, floored at `MIN_FEE={min_fee}`.",
        f"In `ledger_pkg/policy.py` -> `compute_reversal_fee_refund(fee)`: return `(fee * REFUND_FEE_PCT) // 100` (`REFUND_FEE_PCT={refund_pct}`).",
        "In `ledger_pkg/ops.py` -> `savepoint` & `rollback_to`: snapshot and restore ALL 5 fields (`accounts`, `holds`, `txs` as `TxRecord(*vals)`, `seen_keys` as `dict(...)`, `fee_revenue`), truncate `st.savepoints = st.savepoints[:idx]`, and call `st.expire_holds(ts, HOLD_TTL)` after restoring.",
        "In `ledger_pkg/ops.py` -> `reverse_tx`: check `if key in st.seen_keys: return st.seen_keys[key]` IMMEDIATELY after `expire_holds` (before checking `tx.reversed`).",
    ]
    prompt_body = _format_repo_problem_statement(
        title="Cross-Module Transactional Ledger with Savepoints & Tiered Fees (`ledger_pkg`)",
        spec_bullets=bullets,
        base_files=base_files,
        editable_files=spec.editable_files,
        public_examples=cases[:1],
    )
    return sst.SleepScaleTask(
        task_id=task_id,
        split_id=split_id,
        family="repo_t2_ledger_savepoints",
        domain="repo_python",
        tier=tier,
        fn_name="run_ledger_t2_ops",
        signature="<<<FILE: ledger_pkg/policy.py>>> + <<<FILE: ledger_pkg/ops.py>>>",
        problem_statement=prompt_body,
        public_examples=cases[:1],
        test_cases=cases,
        reference_code=format_repo_patch(
            {"ledger_pkg/policy.py": fixed_policy_py, "ledger_pkg/ops.py": fixed_ops_py},
            spec.editable_files,
        ),
        stub_code=format_repo_patch(
            {"ledger_pkg/policy.py": buggy_policy_py, "ledger_pkg/ops.py": buggy_ops_py},
            spec.editable_files,
        ),
        semantic_fingerprint=sst._fingerprint(
            "repo_t2_ledger_savepoints",
            {
                "base_bps": base_bps,
                "high_bps": high_bps,
                "tier_cut": tier_cut,
                "min_fee": min_fee,
                "overdraft": overdraft,
                "hold_ttl": hold_ttl,
                "refund_pct": refund_pct,
            },
        ),
        repo_spec=spec,
    )


# ===========================================================================
# Cluster 1: Incremental DAG Build Scheduler (`dag_pkg`)
# ===========================================================================

def _gen_repo_t1_dag_invalidation(rng: random.Random, task_id: str, split_id: str, tier: int) -> sst.SleepScaleTask:
    max_par = rng.randint(2, 4)
    cache_ttl = rng.randint(2, 5)
    salt = rng.randint(101, 9997)
    dig_mult = rng.randrange(11, 200, 2)
    dig_bias = rng.randint(7, 997)

    graph_py = """from dataclasses import dataclass

@dataclass(frozen=True)
class BuildNode:
    name: str
    deps: tuple[str, ...]
    priority: int
    src_hash: int

class BuildGraph:
    def __init__(self, nodes: list[BuildNode]) -> None:
        self.nodes: dict[str, BuildNode] = {n.name: n for n in nodes}
        self.children: dict[str, list[str]] = {n.name: [] for n in nodes}
        for n in nodes:
            for d in n.deps:
                self.children[d].append(n.name)

    def descendants(self, start: str) -> set[str]:
        seen: set[str] = set()
        stack = list(self.children[start])
        while stack:
            cur = stack.pop()
            if cur not in seen:
                seen.add(cur)
                stack.extend(self.children[cur])
        return seen
"""
    cache_py = f"""CACHE_TTL = {cache_ttl}

def artifact_key(name: str, src_hash: int, dep_digests: dict[str, int], build_salt: int) -> int:
    acc = (src_hash * 131 + build_salt + sum(ord(c) for c in name)) & 0xFFFFFFFF
    for d in sorted(dep_digests):
        acc = (acc * 37 + dep_digests[d] + sum(ord(c) for c in d)) & 0xFFFFFFFF
    return acc

class ArtifactCache:
    def __init__(self) -> None:
        self.entries: dict[str, tuple[int, int, int]] = {{}}

    def lookup(self, name: str, key: int, build_id: int) -> int | None:
        ent = self.entries.get(name)
        if ent is not None and ent[0] == key and (build_id - ent[2]) < CACHE_TTL:
            return ent[1]
        return None

    def store(self, name: str, key: int, digest: int, build_id: int) -> None:
        self.entries[name] = (key, digest, build_id)
"""
    buggy_sched_py = f"""from .cache import ArtifactCache, artifact_key
from .graph import BuildGraph

MAX_PARALLEL = {max_par}
BUILD_SALT = {salt}
DIGEST_MULT = {dig_mult}
DIGEST_BIAS = {dig_bias}

def execute_build(cache: ArtifactCache, graph: BuildGraph, failing: set[str], build_id: int) -> dict:
    indeg = {{name: len(n.deps) for name, n in graph.nodes.items()}}
    ready = [name for name, d in indeg.items() if d == 0]
    waves, built, cached, failed, cancelled = [], [], [], [], set()
    digests: dict[str, int] = {{}}
    while ready:
        ready.sort()
        wave, ready = ready[:MAX_PARALLEL], ready[MAX_PARALLEL:]
        waves.append(wave)
        for name in wave:
            node = graph.nodes[name]
            if name in failing:
                failed.append(name)
                continue
            key = artifact_key(name, node.src_hash, {{}}, BUILD_SALT)
            hit = cache.lookup(name, key, build_id)
            if hit is not None:
                cached.append(name)
                digests[name] = hit
            else:
                dig = (key ^ (node.priority * DIGEST_MULT + DIGEST_BIAS)) & 0xFFFFFFFF
                cache.store(name, key, dig, build_id)
                built.append(name)
                digests[name] = dig
            for ch in graph.children[name]:
                ready.append(ch)
    return {{"waves": waves, "built": built, "cached": cached, "failed": failed, "cancelled": sorted(cancelled)}}
"""
    fixed_sched_py = f"""from .cache import ArtifactCache, artifact_key
from .graph import BuildGraph

MAX_PARALLEL = {max_par}
BUILD_SALT = {salt}
DIGEST_MULT = {dig_mult}
DIGEST_BIAS = {dig_bias}

def execute_build(cache: ArtifactCache, graph: BuildGraph, failing: set[str], build_id: int) -> dict:
    indeg = {{name: len(n.deps) for name, n in graph.nodes.items()}}
    ready = [name for name, d in indeg.items() if d == 0]
    waves, built, cached, failed, cancelled = [], [], [], [], set()
    digests: dict[str, int] = {{}}
    while ready:
        ready = [x for x in ready if x not in cancelled]
        if not ready:
            break
        ready.sort(key=lambda nm: (-graph.nodes[nm].priority, nm))
        wave, ready = ready[:MAX_PARALLEL], ready[MAX_PARALLEL:]
        waves.append(wave)
        for name in wave:
            node = graph.nodes[name]
            if name in failing:
                failed.append(name)
                cancelled.update(graph.descendants(name))
                continue
            key = artifact_key(name, node.src_hash, {{d: digests[d] for d in node.deps}}, BUILD_SALT)
            hit = cache.lookup(name, key, build_id)
            if hit is not None:
                cached.append(name)
                digests[name] = hit
            else:
                dig = (key ^ (node.priority * DIGEST_MULT + DIGEST_BIAS)) & 0xFFFFFFFF
                cache.store(name, key, dig, build_id)
                built.append(name)
                digests[name] = dig
            for ch in graph.children[name]:
                if ch not in cancelled:
                    indeg[ch] -= 1
                    if indeg[ch] == 0:
                        ready.append(ch)
    return {{"waves": waves, "built": built, "cached": cached, "failed": failed, "cancelled": sorted(cancelled)}}
"""
    runner_py = """from .cache import ArtifactCache
from .graph import BuildGraph, BuildNode
from .scheduler import execute_build

def run_dag_builds(builds: list[dict]) -> list[dict]:
    cache = ArtifactCache()
    out = []
    for b in builds:
        nodes = [BuildNode(n["name"], tuple(n["deps"]), n["priority"], n["src_hash"]) for n in b["nodes"]]
        out.append(execute_build(cache, BuildGraph(nodes), set(b["failing"]), b["build_id"]))
    return out
"""
    base_files = (
        ("dag_pkg/__init__.py", ""),
        ("dag_pkg/graph.py", graph_py),
        ("dag_pkg/cache.py", cache_py),
        ("dag_pkg/scheduler.py", buggy_sched_py),
        ("dag_pkg/runner.py", runner_py),
    )
    spec = RepoFixSpec(
        package_name="dag_pkg",
        base_files=base_files,
        editable_files=("dag_pkg/scheduler.py",),
        entry_module="dag_pkg.runner",
        entry_fn="run_dag_builds",
    )

    def _rand_builds() -> list[dict[str, Any]]:
        h = [rng.randint(10, 999) for _ in range(6)]
        p = [rng.randint(1, 9) for _ in range(6)]
        nodes1 = [
            {"name": "a", "deps": [], "priority": p[0], "src_hash": h[0]},
            {"name": "b", "deps": ["a"], "priority": p[1], "src_hash": h[1]},
            {"name": "c", "deps": ["a"], "priority": p[2], "src_hash": h[2]},
            {"name": "d", "deps": ["b", "c"], "priority": p[3], "src_hash": h[3]},
            {"name": "e", "deps": [], "priority": p[4], "src_hash": h[4]},
            {"name": "f", "deps": ["d", "e"], "priority": p[5], "src_hash": h[5]},
        ]
        nodes2 = [dict(n) for n in nodes1]
        nodes2[0]["src_hash"] = h[0] + 7
        nodes3 = [dict(n) for n in nodes2]
        return [
            {"build_id": 1, "nodes": nodes1, "failing": []},
            {"build_id": 2, "nodes": nodes2, "failing": []},
            {"build_id": 2 + cache_ttl, "nodes": nodes3, "failing": ["b"]},
        ]

    scenario_inputs = [(_rand_builds(),) for _ in range(8)]
    cases = _eval_reference_scenarios(spec, {"dag_pkg/scheduler.py": fixed_sched_py}, scenario_inputs)
    bullets = [
        f"At the start of each wave, filter out `cancelled` nodes from `ready` (break if empty), sort by `(-graph.nodes[nm].priority, nm)`, and slice up to `MAX_PARALLEL = {max_par}`.",
        "When `name in failing`, append `name` to `failed`, call `cancelled.update(graph.descendants(name))`, and `continue` (do NOT decrement child indegrees).",
        "Otherwise compute `artifact_key(name, node.src_hash, {d: digests[d] for d in node.deps}, BUILD_SALT)` (transitively folding upstream digests), and for each non-cancelled child `ch` decrement `indeg[ch]` and append to `ready` ONLY when `indeg[ch] == 0`.",
    ]
    prompt_body = _format_repo_problem_statement(
        title="Incremental DAG Build Scheduler (`dag_pkg`)",
        spec_bullets=bullets,
        base_files=base_files,
        editable_files=spec.editable_files,
        public_examples=cases[:1],
    )
    return sst.SleepScaleTask(
        task_id=task_id,
        split_id=split_id,
        family="repo_t1_dag_invalidation",
        domain="repo_python",
        tier=tier,
        fn_name="run_dag_builds",
        signature="<<<FILE: dag_pkg/scheduler.py>>>",
        problem_statement=prompt_body,
        public_examples=cases[:1],
        test_cases=cases,
        reference_code=format_repo_patch({"dag_pkg/scheduler.py": fixed_sched_py}, spec.editable_files),
        stub_code=format_repo_patch({"dag_pkg/scheduler.py": buggy_sched_py}, spec.editable_files),
        semantic_fingerprint=sst._fingerprint(
            "repo_t1_dag_invalidation",
            {"max_par": max_par, "cache_ttl": cache_ttl, "salt": salt, "dig_mult": dig_mult, "dig_bias": dig_bias},
        ),
        repo_spec=spec,
    )


def _gen_repo_t2_dag_cancellation(rng: random.Random, task_id: str, split_id: str, tier: int) -> sst.SleepScaleTask:
    max_par = rng.randint(2, 4)
    gpu_cap = rng.randint(1, 2)
    cache_ttl = rng.randint(2, 5)
    salt = rng.randint(101, 9997)

    graph_py = """from dataclasses import dataclass

@dataclass(frozen=True)
class BuildNode:
    name: str
    deps: tuple[str, ...]
    priority: int
    src_hash: int
    pool: str = "cpu"
    allow_fail: bool = False

class BuildGraph:
    def __init__(self, nodes: list[BuildNode]) -> None:
        self.nodes: dict[str, BuildNode] = {n.name: n for n in nodes}
        self.children: dict[str, list[str]] = {n.name: [] for n in nodes}
        for n in nodes:
            for d in n.deps:
                self.children[d].append(n.name)

    def descendants(self, start: str) -> set[str]:
        seen: set[str] = set()
        stack = list(self.children[start])
        while stack:
            cur = stack.pop()
            if cur not in seen:
                seen.add(cur)
                stack.extend(self.children[cur])
        return seen
"""
    buggy_cache_py = f"""CACHE_TTL = {cache_ttl}
BUILD_SALT = {salt}

def artifact_key(name: str, src_hash: int, dep_digests: dict[str, int], pool: str) -> int:
    return (src_hash * 131 + BUILD_SALT) & 0xFFFFFFFF

class ArtifactCache:
    def __init__(self) -> None:
        self.entries: dict[str, tuple[int, int, int]] = {{}}

    def lookup(self, name: str, key: int, build_id: int) -> int | None:
        ent = self.entries.get(name)
        if ent is not None and ent[0] == key and (build_id - ent[2]) <= CACHE_TTL:
            return ent[1]
        return None

    def store(self, name: str, key: int, digest: int, build_id: int) -> None:
        self.entries[name] = (key, digest, build_id)

    def invalidate_prefix(self, prefix: str) -> int:
        return 0
"""
    fixed_cache_py = f"""CACHE_TTL = {cache_ttl}
BUILD_SALT = {salt}

def artifact_key(name: str, src_hash: int, dep_digests: dict[str, int], pool: str) -> int:
    acc = (src_hash * 131 + BUILD_SALT + sum(ord(c) for c in name) + sum(ord(c) for c in pool) * 7) & 0xFFFFFFFF
    for d in sorted(dep_digests):
        acc = (acc * 37 + dep_digests[d] + sum(ord(c) for c in d)) & 0xFFFFFFFF
    return acc

class ArtifactCache:
    def __init__(self) -> None:
        self.entries: dict[str, tuple[int, int, int]] = {{}}

    def lookup(self, name: str, key: int, build_id: int) -> int | None:
        ent = self.entries.get(name)
        if ent is not None and ent[0] == key and (build_id - ent[2]) < CACHE_TTL:
            return ent[1]
        return None

    def store(self, name: str, key: int, digest: int, build_id: int) -> None:
        self.entries[name] = (key, digest, build_id)

    def invalidate_prefix(self, prefix: str) -> int:
        victims = [k for k in self.entries if k.startswith(prefix)]
        for k in victims:
            del self.entries[k]
        return len(victims)
"""
    buggy_sched_py = f"""from .graph import BuildGraph, BuildNode

MAX_PARALLEL = {max_par}
GPU_CAP = {gpu_cap}

def pick_wave(ready: list[str], graph: BuildGraph) -> tuple[list[str], list[str]]:
    ready.sort(key=lambda nm: (-graph.nodes[nm].priority, nm))
    return ready[:MAX_PARALLEL], ready[MAX_PARALLEL:]

def handle_failure(node: BuildNode, key: int, graph: BuildGraph, digests: dict[str, int], failed: list[str], soft_failed: list[str], cancelled: set[str]) -> bool:
    failed.append(node.name)
    cancelled.update(graph.descendants(node.name))
    return False
"""
    fixed_sched_py = f"""from .graph import BuildGraph, BuildNode

MAX_PARALLEL = {max_par}
GPU_CAP = {gpu_cap}

def pick_wave(ready: list[str], graph: BuildGraph) -> tuple[list[str], list[str]]:
    ready.sort(key=lambda nm: (-graph.nodes[nm].priority, nm))
    wave, rem, gpu_used = [], [], 0
    for nm in ready:
        if len(wave) >= MAX_PARALLEL or (graph.nodes[nm].pool == "gpu" and gpu_used >= GPU_CAP):
            rem.append(nm)
            continue
        if graph.nodes[nm].pool == "gpu":
            gpu_used += 1
        wave.append(nm)
    return wave, rem

def handle_failure(node: BuildNode, key: int, graph: BuildGraph, digests: dict[str, int], failed: list[str], soft_failed: list[str], cancelled: set[str]) -> bool:
    if node.allow_fail:
        soft_failed.append(node.name)
        digests[node.name] = (key ^ 0x5A5A5A5A) & 0xFFFFFFFF
        return True
    failed.append(node.name)
    cancelled.update(graph.descendants(node.name))
    return False
"""
    runner_py = """from .cache import ArtifactCache, artifact_key
from .graph import BuildGraph, BuildNode
from .scheduler import handle_failure, pick_wave

def execute_build(cache: ArtifactCache, graph: BuildGraph, failing: set[str], build_id: int, invalidate_prefix: str = "") -> dict:
    if invalidate_prefix:
        cache.invalidate_prefix(invalidate_prefix)
    indeg = {name: len(n.deps) for name, n in graph.nodes.items()}
    ready = [name for name, d in indeg.items() if d == 0]
    waves, built, cached, failed, soft_failed, cancelled = [], [], [], [], [], set()
    digests: dict[str, int] = {}
    while ready:
        ready = [x for x in ready if x not in cancelled]
        if not ready:
            break
        wave, ready = pick_wave(ready, graph)
        waves.append(wave)
        for name in wave:
            node = graph.nodes[name]
            key = artifact_key(name, node.src_hash, {d: digests[d] for d in node.deps}, node.pool)
            if name in failing:
                if not handle_failure(node, key, graph, digests, failed, soft_failed, cancelled):
                    continue
            else:
                hit = cache.lookup(name, key, build_id)
                if hit is not None:
                    cached.append(name)
                    digests[name] = hit
                else:
                    dig = (key ^ (node.priority * 17 + 19)) & 0xFFFFFFFF
                    cache.store(name, key, dig, build_id)
                    built.append(name)
                    digests[name] = dig
            for ch in graph.children[name]:
                if ch not in cancelled:
                    indeg[ch] -= 1
                    if indeg[ch] == 0:
                        ready.append(ch)
    return {"waves": waves, "built": built, "cached": cached, "failed": failed, "soft_failed": soft_failed, "cancelled": sorted(cancelled)}

def run_dag_t2_builds(builds: list[dict]) -> list[dict]:
    cache = ArtifactCache()
    out = []
    for b in builds:
        nodes = [
            BuildNode(n["name"], tuple(n["deps"]), n["priority"], n["src_hash"], n.get("pool", "cpu"), n.get("allow_fail", False))
            for n in b["nodes"]
        ]
        out.append(execute_build(cache, BuildGraph(nodes), set(b["failing"]), b["build_id"], b.get("invalidate_prefix", "")))
    return out
"""
    base_files = (
        ("dag_pkg/__init__.py", ""),
        ("dag_pkg/graph.py", graph_py),
        ("dag_pkg/cache.py", buggy_cache_py),
        ("dag_pkg/scheduler.py", buggy_sched_py),
        ("dag_pkg/runner.py", runner_py),
    )
    spec = RepoFixSpec(
        package_name="dag_pkg",
        base_files=base_files,
        editable_files=("dag_pkg/cache.py", "dag_pkg/scheduler.py"),
        entry_module="dag_pkg.runner",
        entry_fn="run_dag_t2_builds",
    )

    def _rand_builds() -> list[dict[str, Any]]:
        h = [rng.randint(10, 999) for _ in range(7)]
        p = [rng.randint(1, 9) for _ in range(7)]
        nodes = [
            {"name": "core_a", "deps": [], "priority": p[0], "src_hash": h[0], "pool": "gpu", "allow_fail": False},
            {"name": "core_b", "deps": [], "priority": p[1], "src_hash": h[1], "pool": "gpu", "allow_fail": True},
            {"name": "core_c", "deps": [], "priority": p[2], "src_hash": h[2], "pool": "gpu", "allow_fail": False},
            {"name": "mid_d", "deps": ["core_a", "core_b"], "priority": p[3], "src_hash": h[3], "pool": "cpu", "allow_fail": False},
            {"name": "mid_e", "deps": ["core_c"], "priority": p[4], "src_hash": h[4], "pool": "cpu", "allow_fail": False},
            {"name": "app_f", "deps": ["mid_d", "mid_e"], "priority": p[5], "src_hash": h[5], "pool": "cpu", "allow_fail": False},
            {"name": "app_g", "deps": ["mid_d"], "priority": p[6], "src_hash": h[6], "pool": "gpu", "allow_fail": False},
        ]
        nodes2 = [dict(n) for n in nodes]
        nodes2[0]["src_hash"] = h[0] + 13
        return [
            {"build_id": 1, "nodes": nodes, "failing": ["core_b"], "invalidate_prefix": ""},
            {"build_id": 2, "nodes": nodes2, "failing": [], "invalidate_prefix": "mid_"},
            {"build_id": 2 + cache_ttl, "nodes": nodes2, "failing": ["core_c"], "invalidate_prefix": ""},
        ]

    scenario_inputs = [(_rand_builds(),) for _ in range(8)]
    cases = _eval_reference_scenarios(
        spec,
        {"dag_pkg/cache.py": fixed_cache_py, "dag_pkg/scheduler.py": fixed_sched_py},
        scenario_inputs,
    )
    bullets = [
        f"In `dag_pkg/cache.py`: `artifact_key(name, src_hash, dep_digests, pool)` computes `acc = (src_hash * 131 + BUILD_SALT + sum(ord(c) for c in name) + sum(ord(c) for c in pool) * 7) & 0xFFFFFFFF`, then for `d` in `sorted(dep_digests)`: `acc = (acc * 37 + dep_digests[d] + sum(ord(c) for c in d)) & 0xFFFFFFFF`; `lookup` uses strict `(build_id - ent[2]) < CACHE_TTL ({cache_ttl})`; `invalidate_prefix` deletes matching entries and returns the count.",
        f"In `dag_pkg/scheduler.py`: `pick_wave` sorts by `(-priority, name)` and picks up to `MAX_PARALLEL ({max_par})` nodes with at most `GPU_CAP ({gpu_cap})` having `pool == 'gpu'`, returning `(wave, rem)` (overflow gpu nodes deferred to `rem` while still filling cpu slots).",
        "In `dag_pkg/scheduler.py`: `handle_failure` checks `node.allow_fail`: if True, append `node.name` to `soft_failed`, set `digests[node.name] = (key ^ 0x5A5A5A5A) & 0xFFFFFFFF`, and return `True`; else append to `failed`, cancel `graph.descendants(node.name)`, and return `False`.",
    ]
    prompt_body = _format_repo_problem_statement(
        title="Cross-Module Incremental DAG Scheduler with GPU Pool Caps & Soft-Fail (`dag_pkg`)",
        spec_bullets=bullets,
        base_files=base_files,
        editable_files=spec.editable_files,
        public_examples=cases[:1],
    )
    return sst.SleepScaleTask(
        task_id=task_id,
        split_id=split_id,
        family="repo_t2_dag_cancellation",
        domain="repo_python",
        tier=tier,
        fn_name="run_dag_t2_builds",
        signature="<<<FILE: dag_pkg/cache.py>>> + <<<FILE: dag_pkg/scheduler.py>>>",
        problem_statement=prompt_body,
        public_examples=cases[:1],
        test_cases=cases,
        reference_code=format_repo_patch(
            {"dag_pkg/cache.py": fixed_cache_py, "dag_pkg/scheduler.py": fixed_sched_py},
            spec.editable_files,
        ),
        stub_code=format_repo_patch(
            {"dag_pkg/cache.py": buggy_cache_py, "dag_pkg/scheduler.py": buggy_sched_py},
            spec.editable_files,
        ),
        semantic_fingerprint=sst._fingerprint(
            "repo_t2_dag_cancellation",
            {"max_par": max_par, "gpu_cap": gpu_cap, "cache_ttl": cache_ttl, "salt": salt},
        ),
        repo_spec=spec,
    )


# ===========================================================================
# Cluster 2: Hierarchical Sliding-Window & Lease Quota Limiter (`quota_pkg`)
# ===========================================================================

def _gen_repo_t1_quota_window(rng: random.Random, task_id: str, split_id: str, tier: int) -> sst.SleepScaleTask:
    win = rng.randint(5, 50)
    cap = rng.randint(12, 300)
    lease_ttl = rng.randint(3, 30)

    clock_py = """class MonotonicClock:
    def __init__(self) -> None:
        self.last_ts: int = 0

    def check_advance(self, ts: int) -> bool:
        if ts < self.last_ts:
            return False
        self.last_ts = ts
        return True

class QuotaBase:
    def __init__(self) -> None:
        self.clock = MonotonicClock()
        self.events: dict[str, list[tuple[int, int]]] = {}
        self.leases: dict[str, tuple[str, int, int]] = {}  # lease_id -> (tenant, cost, created_ts)
"""
    rules_py = """def in_window(ev_ts: int, now_ts: int, window_size: int) -> bool:
    return (now_ts - ev_ts) < window_size
"""
    buggy_limiter_py = f"""from .clock import QuotaBase
from .rules import in_window

WINDOW_SIZE = {win}
WINDOW_CAP = {cap}
LEASE_TTL = {lease_ttl}

class QuotaLimiter(QuotaBase):
    def sweep(self, now_ts: int) -> None:
        pass

    def active_usage(self, tenant: str, now_ts: int) -> int:
        return sum(c for ts, c in self.events.get(tenant, []) if ts >= now_ts - 100)

    def reserve(self, lease_id: str, tenant: str, cost: int, ts: int) -> tuple[str, int]:
        used = self.active_usage(tenant, ts)
        if used + cost > WINDOW_CAP:
            return ("DENY", WINDOW_CAP - used)
        self.leases[lease_id] = (tenant, cost, ts)
        return ("OK", WINDOW_CAP - used - cost)
"""
    fixed_limiter_py = f"""from .clock import QuotaBase
from .rules import in_window

WINDOW_SIZE = {win}
WINDOW_CAP = {cap}
LEASE_TTL = {lease_ttl}

class QuotaLimiter(QuotaBase):
    def sweep(self, now_ts: int) -> None:
        for ten in list(self.events):
            self.events[ten] = [(t, c) for t, c in self.events[ten] if in_window(t, now_ts, WINDOW_SIZE)]
        for lid in [k for k, (_, _, cts) in self.leases.items() if (now_ts - cts) >= LEASE_TTL]:
            del self.leases[lid]

    def active_usage(self, tenant: str, now_ts: int) -> int:
        ev = sum(c for t, c in self.events.get(tenant, []) if in_window(t, now_ts, WINDOW_SIZE))
        ls = sum(c for ten, c, _ in self.leases.values() if ten == tenant)
        return ev + ls

    def reserve(self, lease_id: str, tenant: str, cost: int, ts: int) -> tuple[str, int]:
        if not self.clock.check_advance(ts):
            return ("ERR_CLOCK", self.clock.last_ts)
        self.sweep(ts)
        if lease_id in self.leases or cost <= 0:
            return ("ERR_LEASE", 0)
        used = self.active_usage(tenant, ts)
        if used + cost > WINDOW_CAP:
            return ("DENY", WINDOW_CAP - used)
        self.leases[lease_id] = (tenant, cost, ts)
        return ("OK", WINDOW_CAP - used - cost)
"""
    runner_py = """from .limiter import WINDOW_CAP, QuotaLimiter

def run_quota_ops(ops: list[list]) -> list:
    lim = QuotaLimiter()
    out = []
    for op in ops:
        k = op[0]
        if k == "res":
            out.append(list(lim.reserve(op[1], op[2], op[3], op[4])))
        elif k == "com":
            if not lim.clock.check_advance(op[2]):
                out.append(["ERR_CLOCK", lim.clock.last_ts])
            else:
                lim.sweep(op[2])
                if op[1] not in lim.leases:
                    out.append(["ERR_LEASE", 0])
                else:
                    ten, cost, _ = lim.leases.pop(op[1])
                    lim.events.setdefault(ten, []).append((op[2], cost))
                    out.append(["OK", WINDOW_CAP - lim.active_usage(ten, op[2])])
        elif k == "rel":
            if not lim.clock.check_advance(op[2]):
                out.append(["ERR_CLOCK", lim.clock.last_ts])
            else:
                lim.sweep(op[2])
                if op[1] not in lim.leases:
                    out.append(["ERR_LEASE", 0])
                else:
                    ten, _, _ = lim.leases.pop(op[1])
                    out.append(["OK", WINDOW_CAP - lim.active_usage(ten, op[2])])
    return out
"""
    base_files = (
        ("quota_pkg/__init__.py", ""),
        ("quota_pkg/clock.py", clock_py),
        ("quota_pkg/rules.py", rules_py),
        ("quota_pkg/limiter.py", buggy_limiter_py),
        ("quota_pkg/runner.py", runner_py),
    )
    spec = RepoFixSpec(
        package_name="quota_pkg",
        base_files=base_files,
        editable_files=("quota_pkg/limiter.py",),
        entry_module="quota_pkg.runner",
        entry_fn="run_quota_ops",
    )

    def _rand_ops() -> list[list[Any]]:
        c1 = rng.randint(3, max(4, cap // 2))
        c2 = rng.randint(3, max(4, cap // 2))
        c3 = rng.randint(4, cap)
        return [
            ["res", "l1", "t1", c1, 1],
            ["res", "l2", "t1", c2, 2],
            ["com", "l1", 3],
            ["rel", "l2", 3],
            ["res", "l3", "t1", c3, 2],
            ["res", "l4", "t1", c2, 4],
            ["com", "l4", 4 + lease_ttl],
            ["res", "l5", "t1", c3, 3 + win],
            ["com", "l5", 3 + win + 1],
        ]

    scenario_inputs = [(_rand_ops(),) for _ in range(8)]
    cases = _eval_reference_scenarios(spec, {"quota_pkg/limiter.py": fixed_limiter_py}, scenario_inputs)
    bullets = [
        f"`sweep(now_ts)` prunes `self.events[ten]` keeping only `in_window(t, now_ts, WINDOW_SIZE)` and deletes open leases in `self.leases` where `(now_ts - created_ts) >= LEASE_TTL ({lease_ttl})`.",
        "`active_usage(tenant, now_ts)` sums BOTH in-window committed events (`in_window(t, now_ts, WINDOW_SIZE)`) AND open leases for `tenant`.",
        f"`reserve` MUST check `if not self.clock.check_advance(ts): return ('ERR_CLOCK', self.clock.last_ts)`, call `self.sweep(ts)`, reject duplicate `lease_id` or `cost <= 0` (`('ERR_LEASE', 0)`), and enforce `used + cost <= WINDOW_CAP ({cap})`.",
    ]
    prompt_body = _format_repo_problem_statement(
        title="Sliding-Window Lease Quota Limiter (`quota_pkg`)",
        spec_bullets=bullets,
        base_files=base_files,
        editable_files=spec.editable_files,
        public_examples=cases[:1],
    )
    return sst.SleepScaleTask(
        task_id=task_id,
        split_id=split_id,
        family="repo_t1_quota_window",
        domain="repo_python",
        tier=tier,
        fn_name="run_quota_ops",
        signature="<<<FILE: quota_pkg/limiter.py>>>",
        problem_statement=prompt_body,
        public_examples=cases[:1],
        test_cases=cases,
        reference_code=format_repo_patch({"quota_pkg/limiter.py": fixed_limiter_py}, spec.editable_files),
        stub_code=format_repo_patch({"quota_pkg/limiter.py": buggy_limiter_py}, spec.editable_files),
        semantic_fingerprint=sst._fingerprint(
            "repo_t1_quota_window",
            {"win": win, "cap": cap, "lease_ttl": lease_ttl},
        ),
        repo_spec=spec,
    )


def _gen_repo_t2_quota_leases(rng: random.Random, task_id: str, split_id: str, tier: int) -> sst.SleepScaleTask:
    win = rng.randint(5, 24)
    child_cap = rng.randint(8, 60)
    parent_cap = child_cap + rng.randint(4, 50)
    lease_ttl = rng.randint(3, 14)
    hi_weight = rng.choice([2, 3, 4])

    clock_py = """class MonotonicClock:
    def __init__(self) -> None:
        self.last_ts: int = 0

    def check_advance(self, ts: int) -> bool:
        if ts < self.last_ts:
            return False
        self.last_ts = ts
        return True

class QuotaBase:
    def __init__(self) -> None:
        self.clock = MonotonicClock()
        self.child_events: dict[str, list[tuple[int, int]]] = {}
        self.parent_events: dict[str, list[tuple[int, int]]] = {}
        self.leases: dict[str, tuple[str, str, int, int]] = {}  # lease_id -> (tenant, parent, eff_cost, created_ts)
"""
    buggy_rules_py = f"""WINDOW_SIZE = {win}
CHILD_CAP = {child_cap}
PARENT_CAP = {parent_cap}
LEASE_TTL = {lease_ttl}
HIGH_PRI_WEIGHT = {hi_weight}

def in_window(ev_ts: int, now_ts: int) -> bool:
    return (now_ts - ev_ts) <= WINDOW_SIZE

def effective_cost(cost: int, priority: str) -> int:
    return cost

def parent_of(tenant: str) -> str:
    return tenant
"""
    fixed_rules_py = f"""WINDOW_SIZE = {win}
CHILD_CAP = {child_cap}
PARENT_CAP = {parent_cap}
LEASE_TTL = {lease_ttl}
HIGH_PRI_WEIGHT = {hi_weight}

def in_window(ev_ts: int, now_ts: int) -> bool:
    return (now_ts - ev_ts) < WINDOW_SIZE

def effective_cost(cost: int, priority: str) -> int:
    return cost * HIGH_PRI_WEIGHT if priority == "high" else cost

def parent_of(tenant: str) -> str:
    return tenant.split("/", 1)[0]
"""
    buggy_limiter_py = """from .clock import QuotaBase
from .rules import CHILD_CAP, LEASE_TTL, PARENT_CAP, effective_cost, in_window, parent_of

class HierarchicalQuotaLimiter(QuotaBase):
    def _sweep(self, now_ts: int) -> None:
        for k in list(self.child_events):
            self.child_events[k] = [(t, c) for t, c in self.child_events[k] if in_window(t, now_ts)]
        for k in list(self.parent_events):
            self.parent_events[k] = [(t, c) for t, c in self.parent_events[k] if in_window(t, now_ts)]

    def _used(self, tenant: str, parent: str) -> tuple[int, int]:
        c_ev = sum(c for _, c in self.child_events.get(tenant, []))
        c_ls = sum(eff for ten, _, eff, _ in self.leases.values() if ten == tenant)
        p_ev = sum(c for _, c in self.parent_events.get(parent, []))
        p_ls = 0
        return c_ev + c_ls, p_ev + p_ls

    def reserve(self, lease_id: str, tenant: str, cost: int, priority: str, ts: int) -> tuple[str, int]:
        if not self.clock.check_advance(ts):
            return ("ERR_CLOCK", self.clock.last_ts)
        self._sweep(ts)
        if lease_id in self.leases or cost <= 0:
            return ("ERR_LEASE", 0)
        eff = effective_cost(cost, priority)
        par = parent_of(tenant)
        c_used, p_used = self._used(tenant, par)
        if c_used + eff > CHILD_CAP:
            return ("DENY_CHILD", CHILD_CAP - c_used)
        if p_used + eff > PARENT_CAP:
            return ("DENY_PARENT", PARENT_CAP - p_used)
        self.leases[lease_id] = (tenant, par, eff, ts)
        return ("OK", min(CHILD_CAP - c_used - eff, PARENT_CAP - p_used - eff))
"""
    fixed_limiter_py = """from .clock import QuotaBase
from .rules import CHILD_CAP, LEASE_TTL, PARENT_CAP, effective_cost, in_window, parent_of

class HierarchicalQuotaLimiter(QuotaBase):
    def _sweep(self, now_ts: int) -> None:
        for k in list(self.child_events):
            self.child_events[k] = [(t, c) for t, c in self.child_events[k] if in_window(t, now_ts)]
        for k in list(self.parent_events):
            self.parent_events[k] = [(t, c) for t, c in self.parent_events[k] if in_window(t, now_ts)]
        for lid in [k for k, (_, _, _, cts) in self.leases.items() if (now_ts - cts) >= LEASE_TTL]:
            del self.leases[lid]

    def _used(self, tenant: str, parent: str) -> tuple[int, int]:
        c_ev = sum(c for _, c in self.child_events.get(tenant, []))
        c_ls = sum(eff for ten, _, eff, _ in self.leases.values() if ten == tenant)
        p_ev = sum(c for _, c in self.parent_events.get(parent, []))
        p_ls = sum(eff for _, par, eff, _ in self.leases.values() if par == parent)
        return c_ev + c_ls, p_ev + p_ls

    def reserve(self, lease_id: str, tenant: str, cost: int, priority: str, ts: int) -> tuple[str, int]:
        if not self.clock.check_advance(ts):
            return ("ERR_CLOCK", self.clock.last_ts)
        self._sweep(ts)
        if lease_id in self.leases or cost <= 0:
            return ("ERR_LEASE", 0)
        eff = effective_cost(cost, priority)
        par = parent_of(tenant)
        c_used, p_used = self._used(tenant, par)
        if c_used + eff > CHILD_CAP:
            return ("DENY_CHILD", CHILD_CAP - c_used)
        if p_used + eff > PARENT_CAP:
            return ("DENY_PARENT", PARENT_CAP - p_used)
        self.leases[lease_id] = (tenant, par, eff, ts)
        return ("OK", min(CHILD_CAP - c_used - eff, PARENT_CAP - p_used - eff))
"""
    runner_py = """from .limiter import HierarchicalQuotaLimiter
from .rules import CHILD_CAP, PARENT_CAP

def run_quota_t2_ops(ops: list[list]) -> list:
    lim = HierarchicalQuotaLimiter()
    out = []
    for op in ops:
        k = op[0]
        if k == "res":
            out.append(list(lim.reserve(op[1], op[2], op[3], op[4], op[5])))
        elif k == "com":
            if not lim.clock.check_advance(op[2]):
                out.append(["ERR_CLOCK", lim.clock.last_ts])
            else:
                lim._sweep(op[2])
                if op[1] not in lim.leases:
                    out.append(["ERR_LEASE", 0])
                else:
                    ten, par, eff, _ = lim.leases.pop(op[1])
                    lim.child_events.setdefault(ten, []).append((op[2], eff))
                    lim.parent_events.setdefault(par, []).append((op[2], eff))
                    cu, pu = lim._used(ten, par)
                    out.append(["OK", min(CHILD_CAP - cu, PARENT_CAP - pu)])
        elif k == "rel":
            if not lim.clock.check_advance(op[2]):
                out.append(["ERR_CLOCK", lim.clock.last_ts])
            else:
                lim._sweep(op[2])
                if op[1] not in lim.leases:
                    out.append(["ERR_LEASE", 0])
                else:
                    ten, par, _, _ = lim.leases.pop(op[1])
                    cu, pu = lim._used(ten, par)
                    out.append(["OK", min(CHILD_CAP - cu, PARENT_CAP - pu)])
    return out
"""
    base_files = (
        ("quota_pkg/__init__.py", ""),
        ("quota_pkg/clock.py", clock_py),
        ("quota_pkg/rules.py", buggy_rules_py),
        ("quota_pkg/limiter.py", buggy_limiter_py),
        ("quota_pkg/runner.py", runner_py),
    )
    spec = RepoFixSpec(
        package_name="quota_pkg",
        base_files=base_files,
        editable_files=("quota_pkg/rules.py", "quota_pkg/limiter.py"),
        entry_module="quota_pkg.runner",
        entry_fn="run_quota_t2_ops",
    )

    def _rand_ops() -> list[list[Any]]:
        c1 = rng.randint(2, max(3, child_cap // (hi_weight + 1)))
        c2 = rng.randint(3, max(4, child_cap - 2))
        c3 = rng.randint(3, max(4, child_cap - 2))
        return [
            ["res", "l1", "orgA/svc1", c1, "high", 1],
            ["com", "l1", 2],
            ["res", "l2", "orgA/svc2", c2, "normal", 2],
            ["res", "l3", "orgA/svc3", c3, "normal", 3],
            ["res", "l4", "orgA/svc3", 2, "normal", 3],
            ["com", "l2", 3 + lease_ttl],
            ["res", "l5", "orgA/svc1", c2, "normal", 2 + win],
            ["com", "l5", 2 + win + 1],
        ]

    scenario_inputs = [(_rand_ops(),) for _ in range(8)]
    cases = _eval_reference_scenarios(
        spec,
        {"quota_pkg/rules.py": fixed_rules_py, "quota_pkg/limiter.py": fixed_limiter_py},
        scenario_inputs,
    )
    bullets = [
        f"In `quota_pkg/rules.py`: `in_window` uses strict `< WINDOW_SIZE ({win})`; `effective_cost` returns `cost * HIGH_PRI_WEIGHT` (`{hi_weight}`) when `priority == 'high'`; `parent_of(tenant)` returns `tenant.split('/', 1)[0]`.",
        f"In `quota_pkg/limiter.py` -> `_sweep(now_ts)`: also delete expired open leases from `self.leases` where `(now_ts - cts) >= LEASE_TTL ({lease_ttl})`.",
        "In `quota_pkg/limiter.py` -> `_used(tenant, parent)`: also add open parent leases `p_ls = sum(eff for _, par, eff, _ in self.leases.values() if par == parent)` to `p_ev`.",
        f"In `quota_pkg/limiter.py` -> `reserve`: reject duplicate `lease_id in self.leases` or `cost <= 0` with `('ERR_LEASE', 0)`, and check BOTH `CHILD_CAP={child_cap}` AND `PARENT_CAP={parent_cap}` BEFORE inserting into `self.leases`.",
    ]
    prompt_body = _format_repo_problem_statement(
        title="Cross-Module Hierarchical Quota Limiter with Priority Weights (`quota_pkg`)",
        spec_bullets=bullets,
        base_files=base_files,
        editable_files=spec.editable_files,
        public_examples=cases[:1],
    )
    return sst.SleepScaleTask(
        task_id=task_id,
        split_id=split_id,
        family="repo_t2_quota_leases",
        domain="repo_python",
        tier=tier,
        fn_name="run_quota_t2_ops",
        signature="<<<FILE: quota_pkg/rules.py>>> + <<<FILE: quota_pkg/limiter.py>>>",
        problem_statement=prompt_body,
        public_examples=cases[:1],
        test_cases=cases,
        reference_code=format_repo_patch(
            {"quota_pkg/rules.py": fixed_rules_py, "quota_pkg/limiter.py": fixed_limiter_py},
            spec.editable_files,
        ),
        stub_code=format_repo_patch(
            {"quota_pkg/rules.py": buggy_rules_py, "quota_pkg/limiter.py": buggy_limiter_py},
            spec.editable_files,
        ),
        semantic_fingerprint=sst._fingerprint(
            "repo_t2_quota_leases",
            {"win": win, "child_cap": child_cap, "parent_cap": parent_cap, "lease_ttl": lease_ttl, "hi_weight": hi_weight},
        ),
        repo_spec=spec,
    )


# ===========================================================================
# Cluster 3: Versioned MVCC Key-Value Store (`mvcc_pkg`)
# ===========================================================================

def _gen_repo_t1_mvcc_snapshot(rng: random.Random, task_id: str, split_id: str, tier: int) -> sst.SleepScaleTask:
    max_writes = rng.randint(2, 7)
    ns = rng.choice([
        "cfg", "usr", "job", "mem", "app", "db", "net", "svc",
        "env", "ops", "sys", "key", "log", "api", "run", "idx",
    ])
    prefix = f"{ns}{rng.randint(100, 999)}:"
    clock_step = rng.randint(1, 5)

    wal_py = """from dataclasses import dataclass

@dataclass(frozen=True)
class WalEntry:
    commit_ts: int
    key: str
    value: int | None
"""
    snapshot_py = """class TxState:
    def __init__(self, tx_id: int, start_ts: int) -> None:
        self.tx_id = tx_id
        self.start_ts = start_ts
        self.writes: dict[str, int | None] = {}
        self.active: bool = True

class MVCCBase:
    def __init__(self) -> None:
        self.clock: int = 0
        self.next_tx_id: int = 1
        self.versions: dict[str, list[tuple[int, int | None]]] = {}
        self.active_txs: dict[int, TxState] = {}
        self.wal: list = []

    def begin(self) -> int:
        tx_id = self.next_tx_id
        self.next_tx_id += 1
        self.active_txs[tx_id] = TxState(tx_id, self.clock)
        return tx_id

    def abort(self, tx_id: int) -> str:
        tx = self.active_txs.pop(tx_id, None)
        if tx is None:
            return "ERR_TX"
        tx.active = False
        return "OK"
"""
    buggy_store_py = f"""from .snapshot import MVCCBase
from .wal import WalEntry

MAX_WRITES_PER_TX = {max_writes}
KEY_PREFIX = {prefix!r}
CLOCK_STEP = {clock_step}

class MVCCStore(MVCCBase):
    def stage(self, tx_id: int, key: str, val: int | None) -> str:
        tx = self.active_txs.get(tx_id)
        if tx is None or not tx.active:
            return "ERR_TX"
        tx.writes[key] = val
        return "OK"

    def get(self, tx_id: int, key: str) -> int | None:
        tx = self.active_txs.get(tx_id)
        if tx is None or not tx.active:
            return None
        if key in tx.writes:
            return tx.writes[key]
        vers = self.versions.get(key, [])
        return vers[-1][1] if vers else None

    def commit(self, tx_id: int) -> tuple[str, int]:
        tx = self.active_txs.get(tx_id)
        if tx is None or not tx.active:
            return ("ERR_TX", 0)
        self.clock += CLOCK_STEP
        cts = self.clock
        for k, v in sorted(tx.writes.items()):
            self.versions.setdefault(k, []).append((cts, v))
            self.wal.append(WalEntry(cts, k, v))
        tx.active = False
        del self.active_txs[tx_id]
        return ("OK", cts)
"""
    fixed_store_py = f"""from .snapshot import MVCCBase
from .wal import WalEntry

MAX_WRITES_PER_TX = {max_writes}
KEY_PREFIX = {prefix!r}
CLOCK_STEP = {clock_step}

class MVCCStore(MVCCBase):
    def stage(self, tx_id: int, key: str, val: int | None) -> str:
        tx = self.active_txs.get(tx_id)
        if tx is None or not tx.active:
            return "ERR_TX"
        if not key.startswith(KEY_PREFIX):
            return "ERR_KEY"
        if key not in tx.writes and len(tx.writes) >= MAX_WRITES_PER_TX:
            return "ERR_LIMIT"
        tx.writes[key] = val
        return "OK"

    def get(self, tx_id: int, key: str) -> int | None:
        tx = self.active_txs.get(tx_id)
        if tx is None or not tx.active:
            return None
        if key in tx.writes:
            return tx.writes[key]
        for cts, val in reversed(self.versions.get(key, [])):
            if cts <= tx.start_ts:
                return val
        return None

    def commit(self, tx_id: int) -> tuple[str, int]:
        tx = self.active_txs.get(tx_id)
        if tx is None or not tx.active:
            return ("ERR_TX", 0)
        for k in sorted(tx.writes):
            vers = self.versions.get(k, [])
            if vers and vers[-1][0] > tx.start_ts:
                tx.active = False
                del self.active_txs[tx_id]
                return ("ERR_CONFLICT", vers[-1][0])
        if not tx.writes:
            tx.active = False
            del self.active_txs[tx_id]
            return ("OK", self.clock)
        self.clock += CLOCK_STEP
        cts = self.clock
        for k, v in sorted(tx.writes.items()):
            self.versions.setdefault(k, []).append((cts, v))
            self.wal.append(WalEntry(cts, k, v))
        tx.active = False
        del self.active_txs[tx_id]
        return ("OK", cts)
"""
    runner_py = """from .store import MVCCStore

def run_mvcc_ops(ops: list[list]) -> list:
    st = MVCCStore()
    out = []
    for op in ops:
        k = op[0]
        if k == "beg":
            out.append(st.begin())
        elif k == "put":
            out.append(st.stage(op[1], op[2], op[3]))
        elif k == "del":
            out.append(st.stage(op[1], op[2], None))
        elif k == "get":
            out.append(st.get(op[1], op[2]))
        elif k == "scan":
            tx = st.active_txs.get(op[1])
            if tx is None or not tx.active:
                out.append([])
            else:
                keys = sorted(set(st.versions) | set(tx.writes))
                out.append([[kk, v] for kk in keys if kk.startswith(op[2]) and (v := st.get(op[1], kk)) is not None])
        elif k == "com":
            out.append(list(st.commit(op[1])))
        elif k == "abt":
            out.append(st.abort(op[1]))
    return out
"""
    base_files = (
        ("mvcc_pkg/__init__.py", ""),
        ("mvcc_pkg/wal.py", wal_py),
        ("mvcc_pkg/snapshot.py", snapshot_py),
        ("mvcc_pkg/store.py", buggy_store_py),
        ("mvcc_pkg/runner.py", runner_py),
    )
    spec = RepoFixSpec(
        package_name="mvcc_pkg",
        base_files=base_files,
        editable_files=("mvcc_pkg/store.py",),
        entry_module="mvcc_pkg.runner",
        entry_fn="run_mvcc_ops",
    )

    def _rand_ops() -> list[list[Any]]:
        v1, v2, v3, v4 = [rng.randint(10, 99) for _ in range(4)]
        ka, kb, kc = f"{prefix}a", f"{prefix}b", f"{prefix}c"
        return [
            ["beg"],
            ["put", 1, ka, v1],
            ["put", 1, kb, v2],
            ["com", 1],
            ["beg"],
            ["beg"],
            ["beg"],
            ["com", 4],
            ["del", 2, kb],
            ["put", 2, kc, v3],
            ["com", 2],
            ["scan", 3, prefix],
            ["put", 3, kb, v4],
            ["com", 3],
            ["beg"],
            ["put", 5, "bad_key", 1],
            ["scan", 5, prefix],
        ]

    scenario_inputs = [(_rand_ops(),) for _ in range(8)]
    cases = _eval_reference_scenarios(spec, {"mvcc_pkg/store.py": fixed_store_py}, scenario_inputs)
    bullets = [
        f"`stage`: reject keys not starting with `KEY_PREFIX={prefix!r}` (`'ERR_KEY'`) and > `MAX_WRITES_PER_TX={max_writes}` distinct keys per tx (`'ERR_LIMIT'`).",
        "`get`: Snapshot Isolation — check `tx.writes` first, else return the latest version with `cts <= tx.start_ts` (tombstone `None` stops the search).",
        f"`commit`: First-Committer-Wins across `sorted(tx.writes)` (`vers[-1][0] > tx.start_ts` -> deactivate & remove `tx`, return `('ERR_CONFLICT', vers[-1][0])`). Read-only tx (`not tx.writes`) commits `('OK', self.clock)` without incrementing `self.clock`; write tx increments `self.clock += CLOCK_STEP` (`{clock_step}`).",
    ]
    prompt_body = _format_repo_problem_statement(
        title="Versioned MVCC Key-Value Store (`mvcc_pkg`)",
        spec_bullets=bullets,
        base_files=base_files,
        editable_files=spec.editable_files,
        public_examples=cases[:1],
    )
    return sst.SleepScaleTask(
        task_id=task_id,
        split_id=split_id,
        family="repo_t1_mvcc_snapshot",
        domain="repo_python",
        tier=tier,
        fn_name="run_mvcc_ops",
        signature="<<<FILE: mvcc_pkg/store.py>>>",
        problem_statement=prompt_body,
        public_examples=cases[:1],
        test_cases=cases,
        reference_code=format_repo_patch({"mvcc_pkg/store.py": fixed_store_py}, spec.editable_files),
        stub_code=format_repo_patch({"mvcc_pkg/store.py": buggy_store_py}, spec.editable_files),
        semantic_fingerprint=sst._fingerprint(
            "repo_t1_mvcc_snapshot",
            {"max_writes": max_writes, "prefix": prefix, "clock_step": clock_step},
        ),
        repo_spec=spec,
    )


def _gen_repo_t2_mvcc_compaction(rng: random.Random, task_id: str, split_id: str, tier: int) -> sst.SleepScaleTask:
    max_writes = rng.randint(2, 6)
    ns = rng.choice([
        "cfg", "usr", "job", "mem", "app", "db", "net", "svc",
        "env", "ops", "sys", "key", "log", "api", "run", "idx",
    ])
    prefix = f"{ns}{rng.randint(100, 999)}:"
    keep_min = rng.randint(1, 2)

    snapshot_py = """class TxState:
    def __init__(self, tx_id: int, start_ts: int) -> None:
        self.tx_id = tx_id
        self.start_ts = start_ts
        self.writes: dict[str, int | None] = {}
        self.active: bool = True

class MVCCBase:
    def __init__(self) -> None:
        self.clock: int = 0
        self.next_tx_id: int = 1
        self.versions: dict[str, list[tuple[int, int | None]]] = {}
        self.active_txs: dict[int, TxState] = {}
        self.wal: list = []

    def begin(self) -> int:
        tx_id = self.next_tx_id
        self.next_tx_id += 1
        self.active_txs[tx_id] = TxState(tx_id, self.clock)
        return tx_id

    def get(self, tx_id: int, key: str) -> int | None:
        tx = self.active_txs.get(tx_id)
        if tx is None or not tx.active:
            return None
        if key in tx.writes:
            return tx.writes[key]
        for cts, val in reversed(self.versions.get(key, [])):
            if cts <= tx.start_ts:
                return val
        return None
"""
    buggy_wal_py = """from dataclasses import dataclass

@dataclass(frozen=True)
class WalRecord:
    kind: str  # "PUT" | "DEL" | "COMMIT" | "ABORT"
    tx_id: int
    ts: int
    key: str = ""
    value: int | None = None

def replay_wal(records: list[WalRecord]) -> tuple[int, dict[str, list[tuple[int, int | None]]]]:
    staged: dict[int, dict[str, int | None]] = {}
    versions: dict[str, list[tuple[int, int | None]]] = {}
    max_ts = 0
    for r in records:
        if r.kind == "PUT":
            staged.setdefault(r.tx_id, {})[r.key] = r.value
            if r.ts > max_ts:
                max_ts = r.ts
        elif r.kind == "DEL":
            staged.setdefault(r.tx_id, {})[r.key] = None
        elif r.kind == "COMMIT":
            writes = staged.pop(r.tx_id, {})
            for k, v in sorted(writes.items()):
                versions.setdefault(k, []).append((r.ts, v))
    return max_ts, versions
"""
    fixed_wal_py = """from dataclasses import dataclass

@dataclass(frozen=True)
class WalRecord:
    kind: str  # "PUT" | "DEL" | "COMMIT" | "ABORT"
    tx_id: int
    ts: int
    key: str = ""
    value: int | None = None

def replay_wal(records: list[WalRecord]) -> tuple[int, dict[str, list[tuple[int, int | None]]]]:
    staged: dict[int, dict[str, int | None]] = {}
    versions: dict[str, list[tuple[int, int | None]]] = {}
    max_ts = 0
    for r in records:
        if r.kind == "PUT":
            staged.setdefault(r.tx_id, {})[r.key] = r.value
        elif r.kind == "DEL":
            staged.setdefault(r.tx_id, {})[r.key] = None
        elif r.kind == "ABORT":
            staged.pop(r.tx_id, None)
        elif r.kind == "COMMIT":
            writes = staged.pop(r.tx_id, {})
            for k, v in sorted(writes.items()):
                versions.setdefault(k, []).append((r.ts, v))
            if r.ts > max_ts:
                max_ts = r.ts
    return max_ts, versions
"""
    buggy_store_py = f"""from .snapshot import MVCCBase
from .wal import WalRecord, replay_wal

MAX_WRITES_PER_TX = {max_writes}
KEY_PREFIX = {prefix!r}
MIN_RETAIN_VERSIONS = {keep_min}

class MVCCStore(MVCCBase):
    def commit(self, tx_id: int) -> tuple[str, int]:
        tx = self.active_txs.get(tx_id)
        if tx is None or not tx.active:
            return ("ERR_TX", 0)
        for k in sorted(tx.writes):
            vers = self.versions.get(k, [])
            if vers and vers[-1][0] > tx.start_ts:
                tx.active = False
                del self.active_txs[tx_id]
                return ("ERR_CONFLICT", vers[-1][0])
        self.clock += 1
        cts = self.clock
        for k, v in sorted(tx.writes.items()):
            self.versions.setdefault(k, []).append((cts, v))
        self.wal.append(WalRecord("COMMIT", tx_id, cts))
        tx.active = False
        del self.active_txs[tx_id]
        return ("OK", cts)

    def abort(self, tx_id: int) -> str:
        tx = self.active_txs.pop(tx_id, None)
        if tx is None:
            return "ERR_TX"
        tx.active = False
        return "OK"

    def compact(self) -> int:
        watermark = self.clock
        pruned = 0
        for k in list(self.versions):
            vers = self.versions[k]
            below = [v for v in vers if v[0] <= watermark]
            above = [v for v in vers if v[0] > watermark]
            kept = (below[-1:] if below else []) + above
            if not above and len(kept) == 1 and kept[0][1] is None:
                pruned += len(vers)
                del self.versions[k]
            else:
                pruned += len(vers) - len(kept)
                self.versions[k] = kept
        return pruned
"""
    fixed_store_py = f"""from .snapshot import MVCCBase
from .wal import WalRecord, replay_wal

MAX_WRITES_PER_TX = {max_writes}
KEY_PREFIX = {prefix!r}
MIN_RETAIN_VERSIONS = {keep_min}

class MVCCStore(MVCCBase):
    def commit(self, tx_id: int) -> tuple[str, int]:
        tx = self.active_txs.get(tx_id)
        if tx is None or not tx.active:
            return ("ERR_TX", 0)
        for k in sorted(tx.writes):
            vers = self.versions.get(k, [])
            if vers and vers[-1][0] > tx.start_ts:
                tx.active = False
                del self.active_txs[tx_id]
                self.wal.append(WalRecord("ABORT", tx_id, self.clock))
                return ("ERR_CONFLICT", vers[-1][0])
        self.clock += 1
        cts = self.clock
        for k, v in sorted(tx.writes.items()):
            self.versions.setdefault(k, []).append((cts, v))
        self.wal.append(WalRecord("COMMIT", tx_id, cts))
        tx.active = False
        del self.active_txs[tx_id]
        return ("OK", cts)

    def abort(self, tx_id: int) -> str:
        tx = self.active_txs.pop(tx_id, None)
        if tx is None:
            return "ERR_TX"
        tx.active = False
        self.wal.append(WalRecord("ABORT", tx_id, self.clock))
        return "OK"

    def compact(self) -> int:
        watermark = min((tx.start_ts for tx in self.active_txs.values()), default=self.clock)
        pruned = 0
        for k in list(self.versions):
            vers = self.versions[k]
            below = [v for v in vers if v[0] <= watermark]
            above = [v for v in vers if v[0] > watermark]
            kept = (below[-MIN_RETAIN_VERSIONS:] if below else []) + above
            if not above and len(kept) == 1 and kept[0][1] is None:
                pruned += len(vers)
                del self.versions[k]
            else:
                pruned += len(vers) - len(kept)
                self.versions[k] = kept
        return pruned
"""
    runner_py = """from .store import KEY_PREFIX, MAX_WRITES_PER_TX, MVCCStore
from .wal import WalRecord, replay_wal

def run_mvcc_t2_ops(ops: list[list]) -> list:
    st = MVCCStore()
    out = []
    for op in ops:
        k = op[0]
        if k == "beg":
            out.append(st.begin())
        elif k in ("put", "del"):
            tx = st.active_txs.get(op[1])
            val = op[3] if k == "put" else None
            if tx is None or not tx.active:
                out.append("ERR_TX")
            elif not op[2].startswith(KEY_PREFIX):
                out.append("ERR_KEY")
            elif op[2] not in tx.writes and len(tx.writes) >= MAX_WRITES_PER_TX:
                out.append("ERR_LIMIT")
            else:
                tx.writes[op[2]] = val
                st.wal.append(WalRecord("DEL" if val is None else "PUT", op[1], 0, op[2], val))
                out.append("OK")
        elif k == "get":
            out.append(st.get(op[1], op[2]))
        elif k == "scan":
            tx = st.active_txs.get(op[1])
            if tx is None or not tx.active:
                out.append([])
            else:
                keys = sorted(set(st.versions) | set(tx.writes))
                out.append([[kk, v] for kk in keys if kk.startswith(op[2]) and (v := st.get(op[1], kk)) is not None])
        elif k == "com":
            out.append(list(st.commit(op[1])))
        elif k == "abt":
            out.append(st.abort(op[1]))
        elif k == "gc":
            out.append(st.compact())
        elif k == "rec":
            st.active_txs.clear()
            st.clock, st.versions = replay_wal(st.wal)
            out.append(st.clock)
    return out
"""
    base_files = (
        ("mvcc_pkg/__init__.py", ""),
        ("mvcc_pkg/snapshot.py", snapshot_py),
        ("mvcc_pkg/wal.py", buggy_wal_py),
        ("mvcc_pkg/store.py", buggy_store_py),
        ("mvcc_pkg/runner.py", runner_py),
    )
    spec = RepoFixSpec(
        package_name="mvcc_pkg",
        base_files=base_files,
        editable_files=("mvcc_pkg/wal.py", "mvcc_pkg/store.py"),
        entry_module="mvcc_pkg.runner",
        entry_fn="run_mvcc_t2_ops",
    )

    def _rand_ops() -> list[list[Any]]:
        v1, v2, v3, v4 = [rng.randint(10, 99) for _ in range(4)]
        ka, kb = f"{prefix}a", f"{prefix}b"
        return [
            ["beg"],
            ["put", 1, ka, v1],
            ["put", 1, kb, v2],
            ["com", 1],
            ["beg"],
            ["beg"],
            ["put", 3, ka, v3],
            ["del", 3, kb],
            ["com", 3],
            ["beg"],
            ["put", 4, ka, v4],
            ["abt", 4],
            ["gc"],
            ["scan", 2, prefix],
            ["abt", 2],
            ["gc"],
            ["rec"],
            ["beg"],
            ["scan", 5, prefix],
        ]

    scenario_inputs = [(_rand_ops(),) for _ in range(8)]
    cases = _eval_reference_scenarios(
        spec,
        {"mvcc_pkg/wal.py": fixed_wal_py, "mvcc_pkg/store.py": fixed_store_py},
        scenario_inputs,
    )
    bullets = [
        "In `mvcc_pkg/wal.py` -> `replay_wal(records)`: on `DEL` set `staged.setdefault(r.tx_id, {})[r.key] = None`; on `ABORT` call `staged.pop(r.tx_id, None)`; on `COMMIT` update `if r.ts > max_ts: max_ts = r.ts`.",
        "In `mvcc_pkg/store.py` -> `commit` & `abort`: append `WalRecord('ABORT', tx_id, self.clock)` to `self.wal` on conflict-aborted `commit` and on `abort`.",
        f"In `mvcc_pkg/store.py` -> `compact()`: set `watermark = min((tx.start_ts for tx in self.active_txs.values()), default=self.clock)`, keep `below[-MIN_RETAIN_VERSIONS:]` (`MIN_RETAIN_VERSIONS={keep_min}`) + `above`, and if `not above and len(kept) == 1 and kept[0][1] is None` delete the key (`del self.versions[k]`, `pruned += len(vers)`).",
    ]
    prompt_body = _format_repo_problem_statement(
        title="Cross-Module MVCC Store with Watermark GC & WAL Crash Recovery (`mvcc_pkg`)",
        spec_bullets=bullets,
        base_files=base_files,
        editable_files=spec.editable_files,
        public_examples=cases[:1],
    )
    return sst.SleepScaleTask(
        task_id=task_id,
        split_id=split_id,
        family="repo_t2_mvcc_compaction",
        domain="repo_python",
        tier=tier,
        fn_name="run_mvcc_t2_ops",
        signature="<<<FILE: mvcc_pkg/wal.py>>> + <<<FILE: mvcc_pkg/store.py>>>",
        problem_statement=prompt_body,
        public_examples=cases[:1],
        test_cases=cases,
        reference_code=format_repo_patch(
            {"mvcc_pkg/wal.py": fixed_wal_py, "mvcc_pkg/store.py": fixed_store_py},
            spec.editable_files,
        ),
        stub_code=format_repo_patch(
            {"mvcc_pkg/wal.py": buggy_wal_py, "mvcc_pkg/store.py": buggy_store_py},
            spec.editable_files,
        ),
        semantic_fingerprint=sst._fingerprint(
            "repo_t2_mvcc_compaction",
            {"max_writes": max_writes, "prefix": prefix, "keep_min": keep_min, "ops0": scenario_inputs[0][0]},
        ),
        repo_spec=spec,
    )


REPO_T1_BUILDERS: dict[str, Callable[[random.Random, str, str, int], sst.SleepScaleTask]] = {
    "repo_t1_ledger_holds": _gen_repo_t1_ledger_holds,
    "repo_t1_dag_invalidation": _gen_repo_t1_dag_invalidation,
    "repo_t1_quota_window": _gen_repo_t1_quota_window,
    "repo_t1_mvcc_snapshot": _gen_repo_t1_mvcc_snapshot,
}

REPO_T2_BUILDERS: dict[str, Callable[[random.Random, str, str, int], sst.SleepScaleTask]] = {
    "repo_t2_ledger_savepoints": _gen_repo_t2_ledger_savepoints,
    "repo_t2_dag_cancellation": _gen_repo_t2_dag_cancellation,
    "repo_t2_quota_leases": _gen_repo_t2_quota_leases,
    "repo_t2_mvcc_compaction": _gen_repo_t2_mvcc_compaction,
}

REPO_ALL_BUILDERS = {**REPO_T1_BUILDERS, **REPO_T2_BUILDERS}


__all__ = [
    "RepoFixSpec",
    "REPOFIX_SYSTEM_PROMPT",
    "REPO_T1_FAMILIES",
    "REPO_T2_FAMILIES",
    "REPO_OOD_FAMILIES",
    "REPO_T1_BUILDERS",
    "REPO_T2_BUILDERS",
    "REPO_ALL_BUILDERS",
    "format_repo_patch",
    "parse_repo_patch",
    "audit_repo_patch_ast",
    "verify_repo_solution",
    "verify_repo_batch_fast",
]

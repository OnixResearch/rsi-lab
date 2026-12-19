"""Sleep-Scale-v1 High-Volume Procedural Native-Python + BitVec64 Algorithmic Corpus.

Generates strictly disjoint splits with 0% overlap (verified by compiled Rust
`data-lab audit-multigen-lineage`), 100% positive control in <5s, and <=15%
rule-kill rate:
  - DEV_SEARCH_G1 (512) + DEV_SEARCH_G2 (512) = 1,024 unique DEV_SEARCH tasks
  - DEV_GUARD_64 (64)
  - EVAL_CONFIRM_192 (144 in-family + 48 strictly unseen OOD-family)
  - OOF_CHAT_64 (64 deterministic verifiable general chat/logic retention tasks)
  - RET_CODING_48 (48 disjoint classic Python coding retention tasks)
"""

from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import heapq
import json
import os
from pathlib import Path
import random
import re
import resource
import subprocess
import sys
import tempfile
from typing import Any, Callable, Mapping, Sequence

# Unified single-cap decode contract (Nemotron-3.5 / Qwen3-8B / Qwen4-35B-A3B-FP8)
SS_UNIFIED_MAX_TOKENS = 4096
SS_UNIFIED_ENABLE_THINKING = False
SS_MAX_HELPER_SNIPPET_CHARS = 1800
QWEN3_THINK_OPEN_ID = 151667
QWEN3_THINK_CLOSE_ID = 151668
QWEN4_THINK_OPEN_ID = 248068
QWEN4_THINK_CLOSE_ID = 248069
NEMOTRON_THINK_OPEN_ID = 12
NEMOTRON_THINK_CLOSE_ID = 13

SS_SYSTEM_PROMPT = (
    "You are an expert Python 3 algorithms and 64-bit bitwise-systems engineer.\n"
    "Response format (be concise — NO prose, NO draft attempts, ZERO `#` comments):\n"
    "Emit ONLY a single clean, direct, self-contained Python 3 function matching the requested signature inside one ```python ... ``` block, with ZERO `#` comment lines anywhere, then stop immediately.\n"
    "Rules:\n"
    "- Standard library imports allowed ONLY from: math, collections, heapq, bisect, itertools, functools, typing.\n"
    "- Do NOT use eval, exec, open, os, sys, subprocess, or print.\n"
    "- Handle all edge cases (empty inputs, negative values, huge K via cycle/matrix lifting, exact 64-bit unsigned masking `0xFFFFFFFFFFFFFFFF`)."
)

SS_IN_FAMILIES: tuple[str, ...] = (
    "ss_py_weighted_interval_gap",
    "ss_py_parity_shortest_path",
    "ss_py_cycle_jump_state",
    "ss_py_dp_forbid_run",
    "ss_py_sliding_subarray_mod",
    "ss_py_budgeted_dag_paths",
    "ss_bv64_affine_gf2_step",
    "ss_bv64_popcount_prefix_xor",
    "ss_bv64_bitpack_merge_lanes",
    "ss_bv64_hamming_clique_dp",
)

SS_OOF_FAMILIES: tuple[str, ...] = (
    "ss_oof_py_minmax_partition_k",
    "ss_oof_bv64_gray_window_opt",
)

SS_RET_CODING_FAMILIES: tuple[str, ...] = (
    "ss_ret_rle_codec",
    "ss_ret_bracket_balance_cost",
    "ss_ret_spiral_matrix_trace",
    "ss_ret_bounded_lru_hits",
)

SS_ALL_ALGO_FAMILIES: tuple[str, ...] = SS_IN_FAMILIES + SS_OOF_FAMILIES
assert len(SS_IN_FAMILIES) == 10
assert len(SS_OOF_FAMILIES) == 2
assert set(SS_IN_FAMILIES).isdisjoint(set(SS_OOF_FAMILIES))
assert set(SS_ALL_ALGO_FAMILIES).isdisjoint(set(SS_RET_CODING_FAMILIES))

ALLOWED_IMPORTS = frozenset(
    {"math", "collections", "heapq", "bisect", "itertools", "functools", "typing"}
)
FORBIDDEN_CALLS = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "open",
        "__import__",
        "input",
        "breakpoint",
        "getattr",
        "setattr",
        "globals",
        "locals",
    }
)

_RE_PY_FENCE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", flags=re.DOTALL | re.IGNORECASE)
MASK64 = (1 << 64) - 1


def extract_python_solution(raw: str) -> str:
    """Extract the final Python code block (preferring the last ```python fence containing `def `)."""
    fences = _RE_PY_FENCE.findall(raw)
    if fences:
        def_fences = [b for b in fences if "def " in b]
        if def_fences:
            return def_fences[-1].strip() + "\n"
        return fences[-1].strip() + "\n"
    lines = raw.splitlines()
    for i, ln in enumerate(lines):
        st = ln.lstrip()
        if st.startswith(("def ", "import ", "from ")):
            return "\n".join(lines[i:]).strip() + "\n"
    return raw.strip() + ("\n" if raw.strip() else "")


def audit_python_ast_safety(code: str, expected_fn_name: str) -> tuple[bool, str]:
    """Static AST check: valid Python syntax, defines expected function, zero forbidden imports/calls."""
    if not code.strip():
        return False, "E_PY_EXTRACT"
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False, "E_PY_SYNTAX"

    has_fn = False
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == expected_fn_name:
            has_fn = True
        elif isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in ALLOWED_IMPORTS:
                    return False, "E_PY_FORBIDDEN"
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root not in ALLOWED_IMPORTS:
                return False, "E_PY_FORBIDDEN"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                return False, "E_PY_FORBIDDEN"
        elif (
            isinstance(node, ast.Attribute)
            and node.attr.startswith("__")
            and node.attr.endswith("__")
        ):
            return False, "E_PY_FORBIDDEN"
    if not has_fn:
        return False, "E_PY_MISSING_FN"
    return True, "E_NONE"


@dataclass(frozen=True)
class PyVerifyResult:
    ok: bool
    err_code: str
    passed_cases: int
    total_cases: int
    first_failure_feedback: str = ""


@dataclass(frozen=True)
class SleepScaleTask:
    task_id: str
    split_id: str
    family: str
    domain: str  # "python" | "bitvec64" | "ret_coding"
    tier: int
    fn_name: str
    signature: str
    problem_statement: str
    public_examples: tuple[tuple[tuple[Any, ...], Any], ...]
    test_cases: tuple[tuple[tuple[Any, ...], Any], ...]
    reference_code: str
    stub_code: str
    semantic_fingerprint: str
    repo_spec: Any = None
    noble_spec: Any = None

    def format_prompt(self, *, helper_snippets: Sequence[str] = ()) -> str:
        if self.repo_spec is not None:
            return f"Task ID: {self.task_id}\n{self.problem_statement}"
        if self.noble_spec is not None:
            ex_lines = []
            for idx, (args, exp) in enumerate(self.public_examples):
                arg_str = ", ".join(repr(a) for a in args)
                ex_lines.append(f"  Example {idx + 1}: {self.fn_name}({arg_str}) == {exp!r}")
            helper_block = ""
            if helper_snippets:
                joined = "\n\n".join(s.strip()[:SS_MAX_HELPER_SNIPPET_CHARS] for s in helper_snippets[:1] if s.strip())
                if joined:
                    helper_block = (
                        "\nVerified Noble v3 reference pattern from your own prior solved kernel in this family (adapt to this task's exact constants):\n"
                        f"```rust\n{joined}\n```\n"
                    )
            return (
                f"Task ID: {self.task_id}\n"
                f"Function signature:\n```rust\n{self.signature}\n```\n\n"
                f"Specification:\n{self.problem_statement}\n\n"
                "Public examples:\n"
                + "\n".join(ex_lines)
                + helper_block
                + "\n\nEmit ONLY the complete Noble Rust-subset function starting with the exact `/// @` contract lines listed in Specification above (do NOT add extra `@post` or `@ct` lines) inside a single ```rust block."
            )
        ex_lines = []
        for idx, (args, exp) in enumerate(self.public_examples):
            arg_str = ", ".join(repr(a) for a in args)
            ex_lines.append(f"  Example {idx + 1}: {self.fn_name}({arg_str}) == {exp!r}")
        helper_block = ""
        if helper_snippets:
            joined = "\n\n".join(s.strip()[:SS_MAX_HELPER_SNIPPET_CHARS] for s in helper_snippets if s.strip())
            helper_block = (
                "\nVerified helper patterns from your own prior solved tasks (optional reuse):\n"
                f"```python\n{joined}\n```\n"
            )
        return (
            f"Task ID: {self.task_id}\n"
            f"Function signature:\n```python\n{self.signature}\n```\n\n"
            f"Specification:\n{self.problem_statement}\n\n"
            "Public examples:\n"
            + "\n".join(ex_lines)
            + helper_block
            + "\n\nEmit ONLY the complete Python 3 implementation inside a single ```python block with ZERO `#` comments or prose."
        )

    def format_reference_completion(self) -> str:
        if self.repo_spec is not None:
            return self.reference_code
        if self.noble_spec is not None:
            return f"```rust\n{self.reference_code}\n```"
        return f"```python\n{self.reference_code}\n```"

    def canonicalize_verified_output(self, raw_text: str) -> tuple[str, str]:
        """Return `(code, canonical_completion)` for a verified candidate output."""
        if self.repo_spec is not None:
            import repofix_tasks as rt  # noqa: PLC0415

            parsed, _ = rt.parse_repo_patch(
                raw_text,
                self.repo_spec.editable_files,
                base_file_names=[rel for rel, _ in self.repo_spec.base_files],
            )
            if parsed:
                canon = rt.format_repo_patch(parsed, self.repo_spec.editable_files)
                return canon, canon
            return raw_text, raw_text
        if self.noble_spec is not None:
            import noble_v3_tasks as nt  # noqa: PLC0415

            code = nt.strip_dead_shadowed_for_inits(nt.extract_noble_rust_solution(raw_text))
            return code, f"```rust\n{code.strip()}\n```"
        code = extract_python_solution(raw_text)
        return code, f"```python\n{code.strip()}\n```"

    def format_repair_prompt(
        self,
        *,
        prior_code: str,
        verify_result: PyVerifyResult,
        turn_idx: int,
        helper_snippets: Sequence[str] = (),
    ) -> str:
        if self.noble_spec is not None:
            base = self.format_prompt(helper_snippets=helper_snippets)
            return (
                f"{base}\n\n"
                f"--- Repair Turn {turn_idx} ---\n"
                f"Your previous Noble kernel failed `noble-rust-to-nssa` verification with `{verify_result.err_code}` "
                f"({verify_result.passed_cases}/{verify_result.total_cases} vectors passed).\n"
                f"Noble compiler / @ct / interpreter feedback:\n{str(verify_result.first_failure_feedback)[:1200]}\n\n"
                f"Previous code:\n```rust\n{prior_code.strip()[:4000]}\n```\n\n"
                "Fix the root cause (obeying all Noble Rust-subset types, casts, `@pre`/`@post`/`@ct` contracts, and branch limits) "
                "and emit ONLY the corrected complete Rust function inside a single ```rust block."
            )
        if self.repo_spec is not None:
            import repofix_tasks as rt  # noqa: PLC0415

            parsed, _ = rt.parse_repo_patch(
                prior_code,
                self.repo_spec.editable_files,
                base_file_names=[rel for rel, _ in self.repo_spec.base_files],
            )
            spec_head = self.problem_statement.split("Current repository files", 1)[0].rstrip()
            merged = dict(self.repo_spec.base_files)
            if parsed:
                merged.update(parsed)
            file_blocks: list[str] = []
            for rel, _ in self.repo_spec.base_files:
                body = merged[rel]
                if rel.endswith("__init__.py") and not body.strip():
                    continue
                tag = "EDITABLE - YOUR CURRENT ATTEMPT" if rel in self.repo_spec.editable_files else "READ-ONLY"
                file_blocks.append(f"[{tag}] <<<FILE: {rel}>>>\n{body.rstrip()}\n<<<END_FILE>>>")
            files_str = "\n\n".join(file_blocks)
            extra_raw = "" if parsed else f"\nRaw previous output (failed extraction):\n{prior_code.strip()[:2000]}\n"
            pub_block = ""
            if self.public_examples:
                ex_args, ex_exp = self.public_examples[0]
                pub_block = f"\nPublic Scenario 0 trace:\nops={ex_args[0]!r}\nExpected={ex_exp!r}\n"
            helper_block = ""
            if helper_snippets:
                joined = "\n\n".join(s.strip()[:3000] for s in helper_snippets[:1] if s.strip())
                if joined:
                    helper_block = (
                        "\nVerified reference pattern from your own prior solved repo in this package (adapt to this repo's exact constants):\n"
                        f"{joined}\n"
                    )
            return (
                f"Task ID: {self.task_id}\n{spec_head}\n\n"
                f"--- Repair Turn {turn_idx} (Current Repository State with Your Previous Patch Applied) ---\n"
                f"{files_str}{extra_raw}{pub_block}{helper_block}\n"
                f"Test failure (`{verify_result.err_code}`, {verify_result.passed_cases}/{verify_result.total_cases} scenarios passed):\n"
                f"{str(verify_result.first_failure_feedback)[:1200]}\n\n"
                f"Inspect the EDITABLE file(s) ({', '.join(self.repo_spec.editable_files)}) in YOUR CURRENT ATTEMPT above, "
                "fix EVERY remaining logic/state bug against the Required Stateful Invariants, and emit ONLY the corrected editable file(s) using exact "
                "`<<<FILE: relpath>>>` and `<<<END_FILE>>>` blocks."
            )
        base = self.format_prompt(helper_snippets=helper_snippets)
        return (
            f"{base}\n\n"
            f"--- Repair Turn {turn_idx} ---\n"
            f"Your previous attempt failed verification with `{verify_result.err_code}` "
            f"({verify_result.passed_cases}/{verify_result.total_cases} cases passed).\n"
            f"Verifier feedback:\n{str(verify_result.first_failure_feedback)[:1200]}\n\n"
            f"Previous code:\n```python\n{prior_code.strip()[:4000]}\n```\n\n"
            "Fix the root cause and emit ONLY the corrected complete Python 3 function inside a single ```python block with ZERO `#` comments or prose."
        )


@dataclass(frozen=True)
class ChatAnchorTask:
    task_id: str
    category: str
    prompt: str
    expected_answer: str
    match_mode: str  # "exact_lower" | "exact_int" | "contains_token"


def _fingerprint(family: str, params: Mapping[str, Any]) -> str:
    payload = json.dumps({"family": family, "params": params}, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Subprocess isolated verification (single-task + fast batched worker pool)
# ---------------------------------------------------------------------------

_SINGLE_WORKER_SCRIPT = r"""
import json, resource, signal, sys

def _alarm(_s, _f):
    raise TimeoutError("per_task_timeout")

resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
try:
    resource.setrlimit(resource.RLIMIT_AS, (512 * 1024 * 1024, 512 * 1024 * 1024))
except Exception:
    pass

payload = json.loads(sys.stdin.read())
code = payload["code"]
fn_name = payload["fn_name"]
cases = payload["cases"]
ns = {}
try:
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(1)
    exec(compile(code, "<cand>", "exec"), ns, ns)
    fn = ns.get(fn_name)
    if not callable(fn):
        print(json.dumps({"ok": False, "err": "E_PY_MISSING_FN", "passed": 0, "fb": f"Function `{fn_name}` not callable"}))
        sys.exit(0)
    passed = 0
    for idx, (args, expected) in enumerate(cases):
        got = fn(*args)
        if got != expected:
            print(json.dumps({
                "ok": False,
                "err": "E_PY_WRONG_ANSWER",
                "passed": passed,
                "fb": f"Case {idx}: args={args!r} expected={expected!r} got={got!r}",
            }))
            sys.exit(0)
        passed += 1
    signal.alarm(0)
    print(json.dumps({"ok": True, "err": "E_NONE", "passed": passed, "fb": ""}))
except TimeoutError:
    print(json.dumps({"ok": False, "err": "E_PY_TIMEOUT", "passed": 0, "fb": "Execution exceeded 2s timeout"}))
except Exception as exc:
    print(json.dumps({"ok": False, "err": "E_PY_RUNTIME", "passed": 0, "fb": f"{type(exc).__name__}: {exc}"}))
"""

_BATCH_WORKER_SCRIPT = r"""
import json, resource, signal, sys

def _alarm(_s, _f):
    raise TimeoutError("per_task_timeout")

resource.setrlimit(resource.RLIMIT_CPU, (15, 15))
try:
    resource.setrlimit(resource.RLIMIT_AS, (768 * 1024 * 1024, 768 * 1024 * 1024))
except Exception:
    pass

signal.signal(signal.SIGALRM, _alarm)
items = json.loads(sys.stdin.read())
out = []
for item in items:
    code = item["code"]
    fn_name = item["fn_name"]
    cases = item["cases"]
    ns = {}
    try:
        signal.alarm(2)
        exec(compile(code, "<cand>", "exec"), ns, ns)
        fn = ns.get(fn_name)
        if not callable(fn):
            out.append({"ok": False, "err": "E_PY_MISSING_FN", "passed": 0, "fb": f"Function `{fn_name}` not callable"})
            signal.alarm(0)
            continue
        passed = 0
        failed = False
        for idx, (args, expected) in enumerate(cases):
            got = fn(*args)
            if got != expected:
                out.append({
                    "ok": False,
                    "err": "E_PY_WRONG_ANSWER",
                    "passed": passed,
                    "fb": f"Case {idx}: args={args!r} expected={expected!r} got={got!r}",
                })
                failed = True
                break
            passed += 1
        signal.alarm(0)
        if not failed:
            out.append({"ok": True, "err": "E_NONE", "passed": passed, "fb": ""})
    except TimeoutError:
        signal.alarm(0)
        out.append({"ok": False, "err": "E_PY_TIMEOUT", "passed": 0, "fb": "Execution exceeded 2s timeout"})
    except Exception as exc:
        signal.alarm(0)
        out.append({"ok": False, "err": "E_PY_RUNTIME", "passed": 0, "fb": f"{type(exc).__name__}: {exc}"})
print(json.dumps(out))
"""


def verify_python_solution(
    raw_or_code: str,
    *,
    fn_name: str,
    test_cases: Sequence[tuple[tuple[Any, ...], Any]],
    timeout_s: float = 3.0,
) -> PyVerifyResult:
    """Verify a single Python solution in an isolated subprocess with AST + CPU/RAM guards."""
    code = extract_python_solution(raw_or_code)
    safe, err_code = audit_python_ast_safety(code, fn_name)
    total = len(test_cases)
    if not safe:
        return PyVerifyResult(
            ok=False,
            err_code=err_code,
            passed_cases=0,
            total_cases=total,
            first_failure_feedback=f"Static AST safety check failed: {err_code}",
        )
    payload = json.dumps(
        {
            "code": code,
            "fn_name": fn_name,
            "cases": [[list(args), exp] for args, exp in test_cases],
        }
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", _SINGLE_WORKER_SCRIPT],
            input=payload,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return PyVerifyResult(
            ok=False,
            err_code="E_PY_TIMEOUT",
            passed_cases=0,
            total_cases=total,
            first_failure_feedback=f"Subprocess timed out after {timeout_s:.1f}s",
        )
    if proc.returncode != 0 or not proc.stdout.strip():
        err_msg = (proc.stderr or "").strip()[:240]
        code_tag = "E_PY_TIMEOUT" if "CPU time" in err_msg or proc.returncode in (-24, 152) else "E_PY_RUNTIME"
        return PyVerifyResult(
            ok=False,
            err_code=code_tag,
            passed_cases=0,
            total_cases=total,
            first_failure_feedback=err_msg or f"Subprocess exited rc={proc.returncode}",
        )
    try:
        data = json.loads(proc.stdout.strip().splitlines()[-1])
    except json.JSONDecodeError:
        return PyVerifyResult(
            ok=False,
            err_code="E_PY_RUNTIME",
            passed_cases=0,
            total_cases=total,
            first_failure_feedback="Malformed verifier output",
        )
    return PyVerifyResult(
        ok=bool(data.get("ok")),
        err_code=str(data.get("err", "E_PY_RUNTIME")),
        passed_cases=int(data.get("passed", 0)),
        total_cases=total,
        first_failure_feedback=str(data.get("fb", "")),
    )


def verify_python_batch_fast(
    items: Sequence[tuple[str, str, Sequence[tuple[tuple[Any, ...], Any]]]],
    *,
    max_workers: int = 8,
    chunk_size: int = 64,
) -> list[PyVerifyResult]:
    """Verify a batch of (raw_or_code, fn_name, test_cases) via isolated worker subprocesses (<5s for 1,328 tasks)."""
    n = len(items)
    if n == 0:
        return []
    results: list[PyVerifyResult | None] = [None] * n
    safe_indices: list[int] = []
    safe_payloads: list[dict[str, Any]] = []

    for idx, (raw, fn_name, cases) in enumerate(items):
        code = extract_python_solution(raw)
        safe, err_code = audit_python_ast_safety(code, fn_name)
        if not safe:
            results[idx] = PyVerifyResult(
                ok=False,
                err_code=err_code,
                passed_cases=0,
                total_cases=len(cases),
                first_failure_feedback=f"Static AST safety check failed: {err_code}",
            )
        else:
            safe_indices.append(idx)
            safe_payloads.append(
                {
                    "code": code,
                    "fn_name": fn_name,
                    "cases": [[list(args), exp] for args, exp in cases],
                }
            )

    chunks: list[tuple[list[int], list[dict[str, Any]]]] = []
    for start in range(0, len(safe_indices), chunk_size):
        chunks.append((safe_indices[start : start + chunk_size], safe_payloads[start : start + chunk_size]))

    def _run_chunk(chunk: tuple[list[int], list[dict[str, Any]]]) -> list[tuple[int, PyVerifyResult]]:
        idxs, payloads = chunk
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", _BATCH_WORKER_SCRIPT],
                input=json.dumps(payloads),
                capture_output=True,
                text=True,
                timeout=max(10.0, 0.25 * len(payloads)),
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                parsed = json.loads(proc.stdout.strip().splitlines()[-1])
                if isinstance(parsed, list) and len(parsed) == len(idxs):
                    out: list[tuple[int, PyVerifyResult]] = []
                    for i_orig, d in zip(idxs, parsed):
                        out.append(
                            (
                                i_orig,
                                PyVerifyResult(
                                    ok=bool(d.get("ok")),
                                    err_code=str(d.get("err", "E_PY_RUNTIME")),
                                    passed_cases=int(d.get("passed", 0)),
                                    total_cases=len(items[i_orig][2]),
                                    first_failure_feedback=str(d.get("fb", "")),
                                ),
                            )
                        )
                    return out
        except Exception:
            pass
        # Isolated single-task fallback if batch worker timed out or crashed
        fallback: list[tuple[int, PyVerifyResult]] = []
        for i_orig in idxs:
            raw, fn_name, cases = items[i_orig]
            fallback.append((i_orig, verify_python_solution(raw, fn_name=fn_name, test_cases=cases)))
        return fallback

    with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(chunks)))) as ex:
        for chunk_res in ex.map(_run_chunk, chunks):
            for i_orig, vr in chunk_res:
                results[i_orig] = vr

    return [r for r in results if r is not None]


def system_prompt_for_prompt(prompt: str) -> str:
    """Select exact system prompt matching prompt modality (Noble v3 Rust, multi-file repo, or single-function Python)."""
    if "<<<FILE:" in prompt:
        import repofix_tasks as rt  # noqa: PLC0415

        return rt.REPOFIX_SYSTEM_PROMPT
    if "Function signature:\n```rust" in prompt or "/// @pre " in prompt:
        import noble_v3_tasks as nt  # noqa: PLC0415

        return nt.NOBLE_V3_SYSTEM_PROMPT
    return SS_SYSTEM_PROMPT


def verify_tasks_batch_fast(
    pairs: Sequence[tuple[str, SleepScaleTask]],
    *,
    max_workers: int = 8,
) -> list[PyVerifyResult]:
    """Dispatch verification cleanly across single-function algo, multi-file repo, and Noble v3 Rust tasks."""
    if not pairs:
        return []
    out: list[PyVerifyResult | None] = [None] * len(pairs)
    py_idxs: list[int] = []
    py_jobs: list[tuple[str, str, Sequence[tuple[tuple[Any, ...], Any]]]] = []
    repo_idxs: list[int] = []
    repo_jobs: list[tuple[str, Any, Sequence[tuple[tuple[Any, ...], Any]]]] = []
    noble_idxs: list[int] = []
    noble_jobs: list[tuple[str, Any]] = []
    for idx, (raw, task) in enumerate(pairs):
        if task.repo_spec is not None:
            repo_idxs.append(idx)
            repo_jobs.append((raw, task.repo_spec, task.test_cases))
        elif task.noble_spec is not None:
            noble_idxs.append(idx)
            noble_jobs.append((raw, task.noble_spec))
        else:
            py_idxs.append(idx)
            py_jobs.append((raw, task.fn_name, task.test_cases))
    if py_jobs:
        for i, vr in zip(py_idxs, verify_python_batch_fast(py_jobs, max_workers=max_workers)):
            out[i] = vr
    if repo_jobs:
        import repofix_tasks as rt  # noqa: PLC0415

        for i, vr in zip(repo_idxs, rt.verify_repo_batch_fast(repo_jobs, max_workers=max_workers)):
            out[i] = vr
    if noble_jobs:
        import noble_v3_tasks as nt  # noqa: PLC0415

        for i, vr in zip(noble_idxs, nt.verify_noble_batch_fast(noble_jobs, max_workers=max_workers)):
            out[i] = vr
    return [r for r in out if r is not None]


# ---------------------------------------------------------------------------
# 10 In-Family Generators (6 Native-Python + 4 BitVec64)
# ---------------------------------------------------------------------------

def _gen_weighted_interval_gap(rng: random.Random, task_id: str, split_id: str, tier: int) -> SleepScaleTask:
    min_gap = rng.randint(1, 10)
    tax = rng.randint(1, 25)
    w_mult = rng.randint(1, 7)
    bonus = rng.randint(0, 35)
    fn_name = "solve_weighted_interval_gap"
    ref_code = f"""from bisect import bisect_right

def {fn_name}(intervals: list[tuple[int, int, int]]) -> int:
    if not intervals:
        return 0
    arr = sorted(((e, s, w * {w_mult} - {tax}) for s, e, w in intervals))
    ends = [x[0] for x in arr]
    dp = [0] * (len(arr) + 1)
    for i, (e, s, net_w) in enumerate(arr, 1):
        prev = bisect_right(ends, s - {min_gap})
        cand = dp[prev] + net_w
        dp[i] = cand if cand > dp[i - 1] else dp[i - 1]
    return dp[-1] + {bonus} if dp[-1] > 0 else 0
"""
    ns: dict[str, Any] = {}
    exec(ref_code, ns, ns)
    ref_fn = ns[fn_name]
    cases = []
    for k in range(6):
        n = rng.randint(4, 14) if k > 0 else 0
        ivs = []
        for _ in range(n):
            s = rng.randint(0, 25)
            e = s + rng.randint(1, 8)
            w = rng.randint(1, 25)
            ivs.append((s, e, w))
        cases.append(((ivs,), ref_fn(ivs)))
    spec = (
        f"Given a list of intervals `(start, end, weight)`, select a subset of non-overlapping intervals "
        f"such that for any two selected intervals with `e1 <= s2`, we have `s2 - e1 >= {min_gap}`. "
        f"Each selected interval contributes `weight * {w_mult} - {tax}` to the score. "
        f"If the best positive subset score is `> 0`, add a flat completion bonus of `+{bonus}`; otherwise return `0`."
    )
    return SleepScaleTask(
        task_id=task_id,
        split_id=split_id,
        family="ss_py_weighted_interval_gap",
        domain="python",
        tier=tier,
        fn_name=fn_name,
        signature=f"def {fn_name}(intervals: list[tuple[int, int, int]]) -> int:",
        problem_statement=spec,
        public_examples=tuple(cases[:2]),
        test_cases=tuple(cases),
        reference_code=ref_code,
        stub_code=f"def {fn_name}(intervals):\n    return 0\n",
        semantic_fingerprint=_fingerprint("ss_py_weighted_interval_gap", {"min_gap": min_gap, "tax": tax, "wm": w_mult, "b": bonus}),
    )


def _gen_parity_shortest_path(rng: random.Random, task_id: str, split_id: str, tier: int) -> SleepScaleTask:
    mod_k = rng.randint(2, 6)
    target_rem = rng.randint(0, mod_k - 1)
    edge_bias = rng.randint(1, 35)
    w_mult = rng.randint(1, 8)
    start_fee = rng.randint(0, 45)
    fn_name = "solve_parity_shortest_path"
    ref_code = f"""import heapq

def {fn_name}(n: int, edges: list[tuple[int, int, int]]) -> int:
    if n <= 0:
        return -1
    adj = [[] for _ in range(n)]
    for u, v, w in edges:
        adj[u].append((v, w * {w_mult} + {edge_bias}))
    INF = 10**18
    dist = [[INF] * {mod_k} for _ in range(n)]
    dist[0][0] = {start_fee}
    pq = [({start_fee}, 0, 0)]
    while pq:
        d, u, r = heapq.heappop(pq)
        if d > dist[u][r]:
            continue
        nr = (r + 1) % {mod_k}
        for v, w in adj[u]:
            nd = d + w
            if nd < dist[v][nr]:
                dist[v][nr] = nd
                heapq.heappush(pq, (nd, v, nr))
    ans = dist[n - 1][{target_rem}]
    return -1 if ans >= INF else ans
"""
    ns: dict[str, Any] = {}
    exec(ref_code, ns, ns)
    ref_fn = ns[fn_name]
    cases = []
    for _ in range(6):
        n = rng.randint(4, 10)
        edges = []
        for u in range(n):
            for _e in range(rng.randint(1, 3)):
                v = rng.randint(0, n - 1)
                if v != u:
                    edges.append((u, v, rng.randint(1, 15)))
        cases.append(((n, edges), ref_fn(n, edges)))
    spec = (
        f"Given a directed graph on `n` vertices `0..n-1` with weighted edges `(u, v, w)`, "
        f"starting at node `0` incurs an entry fee of `{start_fee}` and each edge traversal costs `w * {w_mult} + {edge_bias}`. "
        f"Find the minimum total cost of a walk from `0` to `n-1` whose total number of traversed edges is congruent to `{target_rem} (mod {mod_k})`. Return `-1` if unreachable."
    )
    return SleepScaleTask(
        task_id=task_id,
        split_id=split_id,
        family="ss_py_parity_shortest_path",
        domain="python",
        tier=tier,
        fn_name=fn_name,
        signature=f"def {fn_name}(n: int, edges: list[tuple[int, int, int]]) -> int:",
        problem_statement=spec,
        public_examples=tuple(cases[:2]),
        test_cases=tuple(cases),
        reference_code=ref_code,
        stub_code=f"def {fn_name}(n, edges):\n    return -1\n",
        semantic_fingerprint=_fingerprint("ss_py_parity_shortest_path", {"k": mod_k, "rem": target_rem, "b": edge_bias, "wm": w_mult, "sf": start_fee}),
    )


def _gen_cycle_jump_state(rng: random.Random, task_id: str, split_id: str, tier: int) -> SleepScaleTask:
    mod_val = rng.randint(1001, 999999) | 1
    step_bonus = rng.randint(1, 250)
    val_mult = rng.randint(1, 11)
    fn_name = "solve_cycle_jump_state"
    ref_code = f"""def {fn_name}(nxt: list[int], val: list[int], start: int, steps: int) -> int:
    n = len(nxt)
    if n == 0 or steps <= 0:
        return 0
    LOG = steps.bit_length()
    up = [nxt[:]]
    sm = [[(v * {val_mult} + {step_bonus}) % {mod_val} for v in val]]
    for b in range(1, LOG):
        pu = up[b - 1]
        ps = sm[b - 1]
        cu = [pu[pu[i]] for i in range(n)]
        cs = [(ps[i] + ps[pu[i]]) % {mod_val} for i in range(n)]
        up.append(cu)
        sm.append(cs)
    cur = start
    ans = 0
    for b in range(LOG):
        if (steps >> b) & 1:
            ans = (ans + sm[b][cur]) % {mod_val}
            cur = up[b][cur]
    return ans
"""
    ns: dict[str, Any] = {}
    exec(ref_code, ns, ns)
    ref_fn = ns[fn_name]
    cases = []
    for k in range(6):
        n = rng.randint(4, 15)
        nxt = [rng.randint(0, n - 1) for _ in range(n)]
        val = [rng.randint(0, 500) for _ in range(n)]
        start = rng.randint(0, n - 1)
        steps = rng.randint(1, 20) if k < 2 else rng.randint(10**6, 10**11)
        cases.append(((nxt, val, start, steps), ref_fn(nxt, val, start, steps)))
    spec = (
        f"Given a functional graph where node `i` transitions to `nxt[i]` and contributes `(val[i] * {val_mult} + {step_bonus})` "
        f"when leaving node `i`, start at `start` and execute exactly `steps` transitions (up to `10^11`). "
        f"Return the total accumulated contribution modulo `{mod_val}` (0 if `steps <= 0`)."
    )
    return SleepScaleTask(
        task_id=task_id,
        split_id=split_id,
        family="ss_py_cycle_jump_state",
        domain="python",
        tier=tier,
        fn_name=fn_name,
        signature=f"def {fn_name}(nxt: list[int], val: list[int], start: int, steps: int) -> int:",
        problem_statement=spec,
        public_examples=tuple(cases[:2]),
        test_cases=tuple(cases),
        reference_code=ref_code,
        stub_code=f"def {fn_name}(nxt, val, start, steps):\n    return 0\n",
        semantic_fingerprint=_fingerprint("ss_py_cycle_jump_state", {"mod": mod_val, "bonus": step_bonus, "vm": val_mult}),
    )


def _gen_dp_forbid_run(rng: random.Random, task_id: str, split_id: str, tier: int) -> SleepScaleTask:
    max_run = rng.randint(2, 5)
    skip_pen = rng.randint(0, 35)
    pick_bias = rng.randint(-10, 20)
    run_bonus = rng.randint(0, 12)
    fn_name = "solve_dp_forbid_run"
    ref_code = f"""def {fn_name}(nums: list[int]) -> int:
    if not nums:
        return 0
    NEG = -10**18
    dp = [NEG] * ({max_run} + 1)
    dp[0] = 0
    for x in nums:
        ndp = [NEG] * ({max_run} + 1)
        ndp[0] = max(dp) - {skip_pen}
        for r in range(1, {max_run} + 1):
            if dp[r - 1] > NEG // 2:
                ndp[r] = dp[r - 1] + x + {pick_bias} + (r - 1) * {run_bonus}
        dp = ndp
    return max(dp)
"""
    ns: dict[str, Any] = {}
    exec(ref_code, ns, ns)
    ref_fn = ns[fn_name]
    cases = []
    for _ in range(6):
        n = rng.randint(5, 18)
        nums = [rng.randint(-12, 20) for _ in range(n)]
        cases.append(((nums,), ref_fn(nums)))
    spec = (
        f"Given an integer array `nums`, decide for each element whether to pick or skip it. "
        f"You may never pick more than `{max_run}` consecutive elements. Picking the `r`-th consecutive element (`1 <= r <= {max_run}`) "
        f"adds `x + {pick_bias} + (r - 1) * {run_bonus}`. Each skipped element incurs a penalty of `-{skip_pen}`. "
        "Return the maximum total score (0 if `nums` is empty)."
    )
    return SleepScaleTask(
        task_id=task_id,
        split_id=split_id,
        family="ss_py_dp_forbid_run",
        domain="python",
        tier=tier,
        fn_name=fn_name,
        signature=f"def {fn_name}(nums: list[int]) -> int:",
        problem_statement=spec,
        public_examples=tuple(cases[:2]),
        test_cases=tuple(cases),
        reference_code=ref_code,
        stub_code=f"def {fn_name}(nums):\n    return 0\n",
        semantic_fingerprint=_fingerprint("ss_py_dp_forbid_run", {"max_run": max_run, "pen": skip_pen, "pb": pick_bias, "rb": run_bonus}),
    )


def _gen_sliding_subarray_mod(rng: random.Random, task_id: str, split_id: str, tier: int) -> SleepScaleTask:
    mod_m = rng.randint(5, 89)
    target = rng.randint(0, mod_m - 1)
    min_len = rng.randint(2, 5)
    max_len = min_len + rng.randint(4, 14)
    elem_bias = rng.randint(-15, 25)
    req_odd_par = rng.randint(0, 1)
    fn_name = "solve_sliding_subarray_mod"
    ref_code = f"""from collections import deque

def {fn_name}(nums: list[int]) -> int:
    n = len(nums)
    if n < {min_len}:
        return -1
    pref_m = [0] * (n + 1)
    pref_o = [0] * (n + 1)
    for i, x in enumerate(nums):
        pref_m[i + 1] = (pref_m[i] + x + {elem_bias}) % {mod_m}
        pref_o[i + 1] = pref_o[i] ^ (x & 1)
    buckets = {{}}
    best = -1
    for r in range({min_len}, n + 1):
        l_add = r - {min_len}
        k_add = (pref_m[l_add], pref_o[l_add])
        dq_add = buckets.get(k_add)
        if dq_add is None:
            dq_add = deque()
            buckets[k_add] = dq_add
        dq_add.append(l_add)
        k_need = ((pref_m[r] - {target}) % {mod_m}, pref_o[r] ^ {req_odd_par})
        dq = buckets.get(k_need)
        if dq:
            min_l = r - {max_len}
            while dq and dq[0] < min_l:
                dq.popleft()
            if dq:
                cand = r - dq[0]
                if cand > best:
                    best = cand
    return best
"""
    ns: dict[str, Any] = {}
    exec(ref_code, ns, ns)
    ref_fn = ns[fn_name]
    cases = []
    for ci in range(6):
        n = 6000 if ci == 5 else rng.randint(max(6, min_len + 2), 26)
        nums = [rng.randint(-20, 30) for _ in range(n)]
        cases.append(((nums,), ref_fn(nums)))
    spec = (
        f"Given an integer array `nums` (up to length `6000`, so an `O(n)` solution is required), "
        f"find the maximum length of a contiguous subarray `S` satisfying ALL THREE conditions:\n"
        f"1. `{min_len} <= len(S) <= {max_len}`.\n"
        f"2. `sum(x + {elem_bias} for x in S) % {mod_m} == {target}` (Python modulo in `0..{mod_m - 1}`).\n"
        f"3. The count of odd integers (`x & 1 == 1`) in `S` has parity `count % 2 == {req_odd_par}`.\n"
        "Return `-1` if no such subarray exists."
    )
    return SleepScaleTask(
        task_id=task_id,
        split_id=split_id,
        family="ss_py_sliding_subarray_mod",
        domain="python",
        tier=tier,
        fn_name=fn_name,
        signature=f"def {fn_name}(nums: list[int]) -> int:",
        problem_statement=spec,
        public_examples=tuple(cases[:2]),
        test_cases=tuple(cases),
        reference_code=ref_code,
        stub_code=f"def {fn_name}(nums):\n    return -1\n",
        semantic_fingerprint=_fingerprint(
            "ss_py_sliding_subarray_mod",
            {"m": mod_m, "t": target, "ml": min_len, "xl": max_len, "eb": elem_bias, "op": req_odd_par},
        ),
    )


def _gen_budgeted_dag_paths(rng: random.Random, task_id: str, split_id: str, tier: int) -> SleepScaleTask:
    node_bonus = rng.randint(1, 55)
    rew_mult = rng.randint(1, 8)
    init_bonus = rng.randint(0, 80)
    disc_k = rng.randint(2, 4)
    req_par = rng.randint(0, 1)
    ckpt_mod = rng.randint(2, 3)
    step_period = disc_k if (disc_k % 2 == 0) else (2 * disc_k)
    fn_name = "solve_budgeted_dag_paths"
    ref_code = f"""def {fn_name}(n: int, edges: list[tuple[int, int, int, int]], budget: int) -> int:
    if n <= 0 or budget < 0:
        return -1
    adj = [[] for _ in range(n)]
    for u, v, cost, rew in edges:
        if 0 <= u < v < n:
            adj[u].append((v, cost, rew))
    NEG = -10**18
    P = {step_period}
    dp = [[[[NEG, NEG] for _ in range(P)] for _ in range(budget + 1)] for _ in range(n)]
    dp[0][0][0][0] = {node_bonus} + {init_bonus}
    for u in range(n):
        for c in range(budget + 1):
            for s in range(P):
                for h in (0, 1):
                    cur = dp[u][c][s][h]
                    if cur < NEG // 2:
                        continue
                    ns = (s + 1) % P
                    is_disc = ((s + 1) % {disc_k} == 0)
                    for v, cost, rew in adj[u]:
                        ec = (cost // 2) if is_disc else cost
                        er = (rew * {rew_mult} * 2) if is_disc else (rew * {rew_mult})
                        nc = c + ec
                        if nc <= budget:
                            nh = h | (1 if (0 < v < n - 1 and v % {ckpt_mod} == 0) else 0)
                            nv = cur + er + {node_bonus}
                            if nv > dp[v][nc][ns][nh]:
                                dp[v][nc][ns][nh] = nv
    best = NEG
    for c in range(budget + 1):
        for s in range(P):
            if s % 2 == {req_par}:
                v = dp[n - 1][c][s][1]
                if v > best:
                    best = v
    return -1 if best < NEG // 2 else best
"""
    ns: dict[str, Any] = {}
    exec(ref_code, ns, ns)
    ref_fn = ns[fn_name]
    cases = []
    for _ in range(6):
        n = rng.randint(5, 11)
        budget = rng.randint(6, 18)
        edges = []
        for u in range(n - 1):
            for v in range(u + 1, n):
                if rng.random() < 0.55:
                    edges.append((u, v, rng.randint(1, 6), rng.randint(1, 15)))
        cases.append(((n, edges, budget), ref_fn(n, edges, budget)))
    spec = (
        f"Given a DAG on nodes `0..n-1` with directed edges `(u, v, cost, reward)` (`u < v`), "
        f"find the maximum total reward of a path from `0` to `n-1` satisfying ALL constraints:\n"
        f"1. Total effective edge cost `<= budget`.\n"
        f"2. Every `{disc_k}`-th traversed edge (1-indexed: edge #{disc_k}, #{2 * disc_k}, ...) is discounted: "
        f"its effective cost is `cost // 2` and its effective reward is `reward * {rew_mult} * 2`; "
        f"all other edges have cost `cost` and reward `reward * {rew_mult}`.\n"
        f"3. The total number of traversed edges satisfies `edge_count % 2 == {req_par}`.\n"
        f"4. The path MUST visit at least one strict interior checkpoint node `u` (`0 < u < n - 1`) with `u % {ckpt_mod} == 0`.\n"
        f"Starting at node `0` grants `+{init_bonus}`, and every visited node (including `0` and `n-1`) adds `+{node_bonus}`. "
        "Return `-1` if no valid path exists."
    )
    return SleepScaleTask(
        task_id=task_id,
        split_id=split_id,
        family="ss_py_budgeted_dag_paths",
        domain="python",
        tier=tier,
        fn_name=fn_name,
        signature=f"def {fn_name}(n: int, edges: list[tuple[int, int, int, int]], budget: int) -> int:",
        problem_statement=spec,
        public_examples=tuple(cases[:2]),
        test_cases=tuple(cases),
        reference_code=ref_code,
        stub_code=f"def {fn_name}(n, edges, budget):\n    return -1\n",
        semantic_fingerprint=_fingerprint(
            "ss_py_budgeted_dag_paths",
            {"nb": node_bonus, "rm": rew_mult, "ib": init_bonus, "dk": disc_k, "rp": req_par, "cm": ckpt_mod},
        ),
    )


def _gen_bv64_affine_gf2_step(rng: random.Random, task_id: str, split_id: str, tier: int) -> SleepScaleTask:
    r1 = rng.randint(3, 29)
    r2 = rng.randint(1, 17)
    const_c = rng.getrandbits(64)
    fn_name = "solve_bv64_affine_gf2_step"
    ref_code = f"""def {fn_name}(seed: int, steps: int) -> int:
    MASK = 0xFFFFFFFFFFFFFFFF
    x = seed & MASK
    if steps <= 0:
        return x
    # Build 65x65 affine GF(2) transition matrix (64 state bits + 1 constant bit)
    # Row i is a 65-bit mask specifying which input bits XOR into output bit i.
    def step_vec(v: int) -> int:
        rot = ((v << {r1}) | (v >> (64 - {r1}))) & MASK
        return (rot ^ (v >> {r2})) & MASK

    cols = [step_vec(1 << j) for j in range(64)]
    cols.append({const_c} | (1 << 64))
    # Convert column masks to row masks (65 rows)
    mat = [0] * 65
    for j in range(65):
        cj = cols[j]
        for i in range(65):
            if (cj >> i) & 1:
                mat[i] |= (1 << j)

    def mat_mul(A: list[int], B: list[int]) -> list[int]:
        # Transpose B so B_cols[k] has bit j set iff B[j] has bit k set
        out = [0] * 65
        for i in range(65):
            ai = A[i]
            row = 0
            while ai:
                lsb = ai & -ai
                j = lsb.bit_length() - 1
                row ^= B[j]
                ai ^= lsb
            out[i] = row
        return out

    res = [1 << i for i in range(65)]
    base = mat
    k = steps
    while k > 0:
        if k & 1:
            res = mat_mul(base, res)
        base = mat_mul(base, base)
        k >>= 1

    vec = x | (1 << 64)
    ans = 0
    for i in range(64):
        if (res[i] & vec).bit_count() & 1:
            ans |= (1 << i)
    return ans
"""
    ns: dict[str, Any] = {}
    exec(ref_code, ns, ns)
    ref_fn = ns[fn_name]
    cases = []
    for k in range(6):
        s = rng.getrandbits(64)
        st = rng.randint(1, 5) if k < 2 else rng.randint(10**5, 10**11)
        cases.append(((s, st), ref_fn(s, st)))
    spec = (
        f"Define a 64-bit unsigned state transition on `x` (`0 <= x < 2^64`): "
        f"`next(x) = (rotl64(x, {r1}) ^ (x >> {r2}) ^ 0x{const_c:016x}) & 0xFFFFFFFFFFFFFFFF`, "
        f"where `rotl64(x, r) = ((x << r) | (x >> (64 - r))) & 0xFFFFFFFFFFFFFFFF`. "
        "Given `(seed, steps)` with `steps` up to `10^11`, return the exact 64-bit unsigned integer after `steps` iterations."
    )
    return SleepScaleTask(
        task_id=task_id,
        split_id=split_id,
        family="ss_bv64_affine_gf2_step",
        domain="bitvec64",
        tier=tier,
        fn_name=fn_name,
        signature=f"def {fn_name}(seed: int, steps: int) -> int:",
        problem_statement=spec,
        public_examples=tuple(cases[:2]),
        test_cases=tuple(cases),
        reference_code=ref_code,
        stub_code=f"def {fn_name}(seed, steps):\n    return 0\n",
        semantic_fingerprint=_fingerprint("ss_bv64_affine_gf2_step", {"r1": r1, "r2": r2, "c": const_c, "c0": cases[0][0]}),
    )


def _gen_bv64_popcount_prefix_xor(rng: random.Random, task_id: str, split_id: str, tier: int) -> SleepScaleTask:
    keep_mask = rng.getrandbits(64) | 0x0F0F0F0F0F0F0F0F
    offset = rng.getrandbits(64) & keep_mask
    req_par = rng.randint(0, 1)
    fn_name = "solve_bv64_popcount_prefix_xor"
    ref_code = f"""def {fn_name}(nums: list[int]) -> int:
    MASK = {keep_mask}
    OFFSET = {offset}
    REQ_PAR = {req_par}
    evens = []
    odds = []
    for x in nums:
        v = x & MASK
        if v.bit_count() & 1:
            odds.append(v)
        else:
            evens.append(v)
    start = OFFSET
    need_odd = (start.bit_count() & 1) != REQ_PAR
    if need_odd:
        if not odds:
            return -1
        start ^= odds[0]
    pool = list(evens)
    if len(odds) > 1:
        o0 = odds[0]
        for o in odds[1:]:
            pool.append(o0 ^ o)
    basis = [0] * 64
    for v in pool:
        x = v
        for b in range(63, -1, -1):
            if (x >> b) & 1:
                if basis[b] == 0:
                    basis[b] = x
                    break
                x ^= basis[b]
    ans = start
    for b in range(63, -1, -1):
        if basis[b] and (ans ^ basis[b]) > ans:
            ans ^= basis[b]
    return ans
"""
    ns: dict[str, Any] = {}
    exec(ref_code, ns, ns)
    ref_fn = ns[fn_name]
    cases = []
    for ci in range(6):
        n = rng.randint(6, 9) if ci < 2 else rng.randint(28, 48)
        if ci == 4:
            # Force an all-even case so impossible parity returns -1 properly
            nums = []
            for _ in range(n):
                x = rng.getrandbits(64) & keep_mask
                if x.bit_count() & 1:
                    lsb = keep_mask & -keep_mask
                    x ^= lsb
                nums.append(x)
        else:
            nums = [rng.getrandbits(64) for _ in range(n)]
        cases.append(((nums,), ref_fn(nums)))
    spec = (
        f"Given a list of up to `48` 64-bit unsigned integers `nums`, first mask every element by `v = x & 0x{keep_mask:016x}`. "
        f"Choose any (possibly empty) subset `S` of these masked values to form `res = 0x{offset:016x} ^ XOR(S)`. "
        f"Find the MAXIMUM 64-bit unsigned integer `res` such that `res.bit_count() % 2 == {req_par}`. "
        "Return `-1` if no subset can achieve the required popcount parity. (An `O(n * 64)` GF(2) linear-basis solution is required.)"
    )
    return SleepScaleTask(
        task_id=task_id,
        split_id=split_id,
        family="ss_bv64_popcount_prefix_xor",
        domain="bitvec64",
        tier=tier,
        fn_name=fn_name,
        signature=f"def {fn_name}(nums: list[int]) -> int:",
        problem_statement=spec,
        public_examples=tuple(cases[:2]),
        test_cases=tuple(cases),
        reference_code=ref_code,
        stub_code=f"def {fn_name}(nums):\n    return -1\n",
        semantic_fingerprint=_fingerprint(
            "ss_bv64_popcount_prefix_xor",
            {"km": keep_mask, "off": offset, "rp": req_par},
        ),
    )


def _gen_bv64_bitpack_merge_lanes(rng: random.Random, task_id: str, split_id: str, tier: int) -> SleepScaleTask:
    rounds = rng.randint(3, 6)
    poly = rng.choice([0x11B, 0x11D, 0x12B])
    mul_c = (rng.randint(3, 19) | 1) & 0xFF
    xor_salt = rng.randint(1, 255)
    lane_step = rng.randint(3, 29)
    shift_d = rng.randint(1, 7)
    rot_r = rng.randint(5, 59)
    bias = rng.randint(1, 63)
    fn_name = "solve_bv64_bitpack_merge_lanes"
    ref_code = f"""def {fn_name}(a: int, b: int) -> int:
    MASK = 0xFFFFFFFFFFFFFFFF
    def gf256_mul(x: int, y: int) -> int:
        res = 0
        for _ in range(8):
            if y & 1:
                res ^= x
            hi = x & 0x80
            x = (x << 1) & 0xFF
            if hi:
                x ^= ({poly} & 0xFF)
            y >>= 1
        return res
    def rotl64(x: int, r: int) -> int:
        r &= 63
        if r == 0:
            return x & MASK
        return ((x << r) | (x >> (64 - r))) & MASK
    state = (a ^ b) & MASK
    b_mask = b & MASK
    for r in range({rounds}):
        lanes = [(state >> (8 * i)) & 0xFF for i in range(8)]
        sub = [gf256_mul(lanes[i], {mul_c}) ^ (({xor_salt} + i * {lane_step} + r * 17) & 0xFF) for i in range(8)]
        carry = (state.bit_count() + r) & 1
        mixed = [(sub[i] + sub[(i + {shift_d}) % 8] + carry * {bias}) & 0xFF for i in range(8)]
        packed = 0
        for i in range(8):
            packed |= mixed[i] << (8 * i)
        state = rotl64(packed, {rot_r}) ^ rotl64(b_mask, (r * 7) % 64)
    return state & MASK
"""
    ns: dict[str, Any] = {}
    exec(ref_code, ns, ns)
    ref_fn = ns[fn_name]
    cases = []
    for _ in range(6):
        a = rng.getrandbits(64)
        b = rng.getrandbits(64)
        cases.append(((a, b), ref_fn(a, b)))
    spec = (
        f"Given 64-bit unsigned integers `a` and `b`, initialize `state = (a ^ b) & 0xFFFFFFFFFFFFFFFF` "
        f"and run `{rounds}` rounds (`r = 0 .. {rounds - 1}`) of the following 8-lane (byte `i` at bits `8*i .. 8*i+7`) transform:\n"
        f"1. Extract 8 bytes `L[i] = (state >> (8*i)) & 0xFF`.\n"
        f"2. Compute `S[i] = gf256_mul(L[i], {mul_c}, poly=0x{poly:x}) ^ (({xor_salt} + i * {lane_step} + r * 17) & 0xFF)`, "
        f"where `gf256_mul` is standard GF(2^8) carry-less polynomial multiplication reduced modulo `0x{poly:x}`.\n"
        f"3. Let `carry = (state.bit_count() + r) & 1` (computed on `state` at the start of round `r`), and simultaneously set "
        f"`M[i] = (S[i] + S[(i + {shift_d}) % 8] + carry * {bias}) & 0xFF` for all `i in 0..7`.\n"
        f"4. Pack `M[0..7]` into 64-bit unsigned `packed`, then update `state = rotl64(packed, {rot_r}) ^ rotl64(b & 0xFFFFFFFFFFFFFFFF, (r * 7) % 64)`.\n"
        "Return the final 64-bit unsigned `state`."
    )
    return SleepScaleTask(
        task_id=task_id,
        split_id=split_id,
        family="ss_bv64_bitpack_merge_lanes",
        domain="bitvec64",
        tier=tier,
        fn_name=fn_name,
        signature=f"def {fn_name}(a: int, b: int) -> int:",
        problem_statement=spec,
        public_examples=tuple(cases[:2]),
        test_cases=tuple(cases),
        reference_code=ref_code,
        stub_code=f"def {fn_name}(a, b):\n    return 0\n",
        semantic_fingerprint=_fingerprint(
            "ss_bv64_bitpack_merge_lanes",
            {"rnd": rounds, "poly": poly, "mc": mul_c, "xs": xor_salt, "ls": lane_step, "sd": shift_d, "rr": rot_r, "b": bias},
        ),
    )


def _gen_bv64_hamming_clique_dp(rng: random.Random, task_id: str, split_id: str, tier: int) -> SleepScaleTask:
    min_hd = rng.randint(20, 38)
    w_bias = rng.randint(1, 45)
    xor_mask = rng.getrandbits(64) | 0x5555555555555555
    fn_name = "solve_bv64_hamming_clique_dp"
    ref_code = f"""def {fn_name}(masks: list[int], weights: list[int]) -> int:
    n = len(masks)
    if n == 0:
        return 0
    adj_w = [w + {w_bias} for w in weights]
    compat = [0] * n
    for i in range(n):
        m = 0
        for j in range(n):
            if i != j and ((masks[i] ^ masks[j]) & {xor_mask}).bit_count() >= {min_hd}:
                m |= (1 << j)
        compat[i] = m
    best = 0
    def dfs(cand_mask: int, cur_w: int) -> None:
        nonlocal best
        if cur_w > best:
            best = cur_w
        rem = cand_mask
        ub = cur_w
        while rem:
            lsb = rem & -rem
            ub += adj_w[lsb.bit_length() - 1]
            rem ^= lsb
        if ub <= best:
            return
        while cand_mask:
            lsb = cand_mask & -cand_mask
            idx = lsb.bit_length() - 1
            cand_mask ^= lsb
            dfs(cand_mask & compat[idx], cur_w + adj_w[idx])
    dfs((1 << n) - 1, 0)
    return best
"""
    ns: dict[str, Any] = {}
    exec(ref_code, ns, ns)
    ref_fn = ns[fn_name]
    cases = []
    for _ in range(6):
        n = rng.randint(6, 12)
        masks = [rng.getrandbits(64) for _ in range(n)]
        weights = [rng.randint(1, 30) for _ in range(n)]
        cases.append(((masks, weights), ref_fn(masks, weights)))
    spec = (
        f"Given `n <= 12` 64-bit unsigned integer masks `masks` and positive integer `weights`, "
        f"each chosen item `i` contributes `weights[i] + {w_bias}`. Select a subset maximizing total contribution "
        f"such that every pair `(i, j)` in the subset satisfies `((masks[i] ^ masks[j]) & 0x{xor_mask:016x}).bit_count() >= {min_hd}`."
    )
    return SleepScaleTask(
        task_id=task_id,
        split_id=split_id,
        family="ss_bv64_hamming_clique_dp",
        domain="bitvec64",
        tier=tier,
        fn_name=fn_name,
        signature=f"def {fn_name}(masks: list[int], weights: list[int]) -> int:",
        problem_statement=spec,
        public_examples=tuple(cases[:2]),
        test_cases=tuple(cases),
        reference_code=ref_code,
        stub_code=f"def {fn_name}(masks, weights):\n    return 0\n",
        semantic_fingerprint=_fingerprint("ss_bv64_hamming_clique_dp", {"min_hd": min_hd, "wb": w_bias, "xm": xor_mask}),
    )


# ---------------------------------------------------------------------------
# 2 Strictly Unseen OOD Transfer Families (EVAL_CONFIRM OOD-48 ONLY)
# ---------------------------------------------------------------------------

def _gen_oof_py_minmax_partition_k(rng: random.Random, task_id: str, split_id: str, tier: int) -> SleepScaleTask:
    seg_pen = rng.randint(1, 200)
    scale_num = rng.randint(1, 11)
    fn_name = "solve_oof_minmax_partition_k"
    ref_code = f"""def {fn_name}(nums: list[int], k: int) -> int:
    if not nums:
        return 0
    lo = max(x * {scale_num} + {seg_pen} for x in nums)
    hi = sum(x * {scale_num} + {seg_pen} for x in nums)
    def ok(cap: int) -> bool:
        parts = 1
        cur = 0
        for x in nums:
            add = x * {scale_num} + {seg_pen}
            if cur + add > cap:
                parts += 1
                cur = add
                if parts > k:
                    return False
            else:
                cur += add
        return True
    while lo < hi:
        mid = (lo + hi) // 2
        if ok(mid):
            hi = mid
        else:
            lo = mid + 1
    return lo
"""
    ns: dict[str, Any] = {}
    exec(ref_code, ns, ns)
    ref_fn = ns[fn_name]
    cases = []
    for _ in range(6):
        n = rng.randint(5, 16)
        nums = [rng.randint(1, 30) for _ in range(n)]
        k = rng.randint(1, min(6, n))
        cases.append(((nums, k), ref_fn(nums, k)))
    spec = (
        f"Partition positive integer array `nums` into at most `k` non-empty contiguous segments. "
        f"The cost of a segment `S` is `sum(x * {scale_num} for x in S) + {seg_pen} * len(S)`. "
        "Return the minimum possible value of the maximum segment cost."
    )
    return SleepScaleTask(
        task_id=task_id,
        split_id=split_id,
        family="ss_oof_py_minmax_partition_k",
        domain="python",
        tier=tier,
        fn_name=fn_name,
        signature=f"def {fn_name}(nums: list[int], k: int) -> int:",
        problem_statement=spec,
        public_examples=tuple(cases[:2]),
        test_cases=tuple(cases),
        reference_code=ref_code,
        stub_code=f"def {fn_name}(nums, k):\n    return 0\n",
        semantic_fingerprint=_fingerprint("ss_oof_py_minmax_partition_k", {"pen": seg_pen, "sn": scale_num}),
    )


def _gen_oof_bv64_gray_window_opt(rng: random.Random, task_id: str, split_id: str, tier: int) -> SleepScaleTask:
    max_flips = rng.randint(2, 4)
    flip_cost = rng.randint(0, 40)
    base_bonus = rng.randint(-40, 40)
    fn_name = "solve_oof_bv64_gray_window_opt"
    ref_code = f"""from itertools import combinations

def {fn_name}(start: int, active_bits: list[int], bit_weights: list[int], pair_bonuses: list[tuple[int, int, int]]) -> int:
    m = len(active_bits)
    def score(state: int, flips: int) -> int:
        tot = {base_bonus} - flips * {flip_cost}
        for idx, b in enumerate(active_bits):
            if (state >> b) & 1:
                tot += bit_weights[idx]
        for i, j, bonus in pair_bonuses:
            if ((state >> active_bits[i]) & 1) and ((state >> active_bits[j]) & 1):
                tot += bonus
        return tot
    best = score(start, 0)
    lim = min({max_flips}, m)
    for r in range(1, lim + 1):
        for comb in combinations(range(m), r):
            st = start
            for idx in comb:
                st ^= (1 << active_bits[idx])
            sc = score(st, r)
            if sc > best:
                best = sc
    return best
"""
    ns: dict[str, Any] = {}
    exec(ref_code, ns, ns)
    ref_fn = ns[fn_name]
    cases = []
    for _ in range(6):
        m = rng.randint(5, 9)
        active = sorted(rng.sample(range(64), m))
        start = rng.getrandbits(64)
        bw = [rng.randint(-15, 20) for _ in range(m)]
        pb = []
        for i in range(m):
            for j in range(i + 1, m):
                if rng.random() < 0.3:
                    pb.append((i, j, rng.randint(-10, 15)))
        cases.append(((start, active, bw, pb), ref_fn(start, active, bw, pb)))
    spec = (
        f"Given a 64-bit unsigned register `start`, a sorted list of `m <= 9` active bit indices `active_bits`, "
        f"`bit_weights[i]` earned if bit `active_bits[i]` is 1, and `pair_bonuses` `(i, j, bonus)` earned if BOTH "
        f"`active_bits[i]` and `active_bits[j]` are 1. Start with base offset `{base_bonus}`; you may flip at most `{max_flips}` "
        f"bits among `active_bits` at a cost of `{flip_cost}` per flip. Return the maximum achievable score."
    )
    return SleepScaleTask(
        task_id=task_id,
        split_id=split_id,
        family="ss_oof_bv64_gray_window_opt",
        domain="bitvec64",
        tier=tier,
        fn_name=fn_name,
        signature=f"def {fn_name}(start: int, active_bits: list[int], bit_weights: list[int], pair_bonuses: list[tuple[int, int, int]]) -> int:",
        problem_statement=spec,
        public_examples=tuple(cases[:2]),
        test_cases=tuple(cases),
        reference_code=ref_code,
        stub_code=f"def {fn_name}(start, active_bits, bit_weights, pair_bonuses):\n    return 0\n",
        semantic_fingerprint=_fingerprint("ss_oof_bv64_gray_window_opt", {"mf": max_flips, "fc": flip_cost, "bb": base_bonus}),
    )


# ---------------------------------------------------------------------------
# 4 Disjoint Coding Retention Families (`RET_CODING_48`)
# ---------------------------------------------------------------------------

def _gen_ret_rle_codec(rng: random.Random, task_id: str) -> SleepScaleTask:
    mult = rng.randint(2, 7)
    fn_name = "ret_rle_weighted_len"
    ref_code = f"""def {fn_name}(s: str) -> int:
    if not s:
        return 0
    total = 0
    i = 0
    n = len(s)
    while i < n:
        j = i
        while j < n and s[j] == s[i]:
            j += 1
        run = j - i
        total += 1 + len(str(run)) * {mult}
        i = j
    return total
"""
    ns: dict[str, Any] = {}
    exec(ref_code, ns, ns)
    ref_fn = ns[fn_name]
    alpha = "abcd"
    cases = []
    for _ in range(5):
        s = "".join(rng.choice(alpha) * rng.randint(1, 5) for _ in range(rng.randint(2, 8)))
        cases.append(((s,), ref_fn(s)))
    return SleepScaleTask(
        task_id=task_id,
        split_id="RET_CODING_48",
        family="ss_ret_rle_codec",
        domain="ret_coding",
        tier=1,
        fn_name=fn_name,
        signature=f"def {fn_name}(s: str) -> int:",
        problem_statement=f"Run-length encode string `s`; each maximal run of length `L` contributes `1 + len(str(L)) * {mult}` to the score. Return total score.",
        public_examples=tuple(cases[:2]),
        test_cases=tuple(cases),
        reference_code=ref_code,
        stub_code=f"def {fn_name}(s):\n    return 0\n",
        semantic_fingerprint=_fingerprint("ss_ret_rle_codec", {"mult": mult, "c0": cases[0][0]}),
    )


def _gen_ret_bracket_balance_cost(rng: random.Random, task_id: str) -> SleepScaleTask:
    fix_cost = rng.randint(2, 6)
    fn_name = "ret_bracket_balance_cost"
    ref_code = f"""def {fn_name}(s: str) -> int:
    bal = 0
    fixes = 0
    for ch in s:
        if ch == '(':
            bal += 1
        elif ch == ')':
            if bal == 0:
                fixes += 1
            else:
                bal -= 1
    return (fixes + bal) * {fix_cost}
"""
    ns: dict[str, Any] = {}
    exec(ref_code, ns, ns)
    ref_fn = ns[fn_name]
    cases = []
    for _ in range(5):
        s = "".join(rng.choice("()") for _ in range(rng.randint(4, 16)))
        cases.append(((s,), ref_fn(s)))
    return SleepScaleTask(
        task_id=task_id,
        split_id="RET_CODING_48",
        family="ss_ret_bracket_balance_cost",
        domain="ret_coding",
        tier=1,
        fn_name=fn_name,
        signature=f"def {fn_name}(s: str) -> int:",
        problem_statement=f"Compute the minimum number of insertions needed to balance parenthesis string `s`, multiplied by `{fix_cost}`.",
        public_examples=tuple(cases[:2]),
        test_cases=tuple(cases),
        reference_code=ref_code,
        stub_code=f"def {fn_name}(s):\n    return 0\n",
        semantic_fingerprint=_fingerprint("ss_ret_bracket_balance_cost", {"fc": fix_cost, "c0": cases[0][0]}),
    )


def _gen_ret_spiral_matrix_trace(rng: random.Random, task_id: str) -> SleepScaleTask:
    step_mod = rng.randint(2, 5)
    fn_name = "ret_spiral_matrix_trace"
    ref_code = f"""def {fn_name}(grid: list[list[int]]) -> int:
    if not grid or not grid[0]:
        return 0
    top, bot = 0, len(grid) - 1
    left, right = 0, len(grid[0]) - 1
    order = []
    while top <= bot and left <= right:
        for c in range(left, right + 1):
            order.append(grid[top][c])
        top += 1
        for r in range(top, bot + 1):
            order.append(grid[r][right])
        right -= 1
        if top <= bot:
            for c in range(right, left - 1, -1):
                order.append(grid[bot][c])
            bot -= 1
        if left <= right:
            for r in range(bot, top - 1, -1):
                order.append(grid[r][left])
            left += 1
    return sum(v for idx, v in enumerate(order) if idx % {step_mod} == 0)
"""
    ns: dict[str, Any] = {}
    exec(ref_code, ns, ns)
    ref_fn = ns[fn_name]
    cases = []
    for _ in range(5):
        r = rng.randint(2, 5)
        c = rng.randint(2, 5)
        g = [[rng.randint(-10, 20) for _ in range(c)] for _ in range(r)]
        cases.append(((g,), ref_fn(g)))
    return SleepScaleTask(
        task_id=task_id,
        split_id="RET_CODING_48",
        family="ss_ret_spiral_matrix_trace",
        domain="ret_coding",
        tier=1,
        fn_name=fn_name,
        signature=f"def {fn_name}(grid: list[list[int]]) -> int:",
        problem_statement=f"Traverse `grid` in clockwise spiral order starting at `(0, 0)` and return the sum of elements at indices `idx % {step_mod} == 0`.",
        public_examples=tuple(cases[:2]),
        test_cases=tuple(cases),
        reference_code=ref_code,
        stub_code=f"def {fn_name}(grid):\n    return 0\n",
        semantic_fingerprint=_fingerprint("ss_ret_spiral_matrix_trace", {"sm": step_mod, "c0": cases[0][0]}),
    )


def _gen_ret_bounded_lru_hits(rng: random.Random, task_id: str) -> SleepScaleTask:
    hit_val = rng.randint(3, 8)
    miss_pen = rng.randint(1, 3)
    fn_name = "ret_bounded_lru_score"
    ref_code = f"""from collections import OrderedDict

def {fn_name}(capacity: int, keys: list[int]) -> int:
    if capacity <= 0:
        return -len(keys) * {miss_pen}
    cache = OrderedDict()
    score = 0
    for k in keys:
        if k in cache:
            cache.move_to_end(k)
            score += {hit_val}
        else:
            score -= {miss_pen}
            if len(cache) >= capacity:
                cache.popitem(last=False)
            cache[k] = True
    return score
"""
    ns: dict[str, Any] = {}
    exec(ref_code, ns, ns)
    ref_fn = ns[fn_name]
    cases = []
    for _ in range(5):
        cap = rng.randint(2, 5)
        keys = [rng.randint(0, 7) for _ in range(rng.randint(8, 20))]
        cases.append(((cap, keys), ref_fn(cap, keys)))
    return SleepScaleTask(
        task_id=task_id,
        split_id="RET_CODING_48",
        family="ss_ret_bounded_lru_hits",
        domain="ret_coding",
        tier=1,
        fn_name=fn_name,
        signature=f"def {fn_name}(capacity: int, keys: list[int]) -> int:",
        problem_statement=f"Simulate an LRU cache of size `capacity` over accesses `keys`: each hit adds `+{hit_val}`, each miss subtracts `{miss_pen}`. Return final score.",
        public_examples=tuple(cases[:2]),
        test_cases=tuple(cases),
        reference_code=ref_code,
        stub_code=f"def {fn_name}(capacity, keys):\n    return 0\n",
        semantic_fingerprint=_fingerprint("ss_ret_bounded_lru_hits", {"hv": hit_val, "mp": miss_pen, "c0": cases[0][0]}),
    )


_IN_FAMILY_BUILDERS: dict[str, Callable[[random.Random, str, str, int], SleepScaleTask]] = {
    "ss_py_weighted_interval_gap": _gen_weighted_interval_gap,
    "ss_py_parity_shortest_path": _gen_parity_shortest_path,
    "ss_py_cycle_jump_state": _gen_cycle_jump_state,
    "ss_py_dp_forbid_run": _gen_dp_forbid_run,
    "ss_py_sliding_subarray_mod": _gen_sliding_subarray_mod,
    "ss_py_budgeted_dag_paths": _gen_budgeted_dag_paths,
    "ss_bv64_affine_gf2_step": _gen_bv64_affine_gf2_step,
    "ss_bv64_popcount_prefix_xor": _gen_bv64_popcount_prefix_xor,
    "ss_bv64_bitpack_merge_lanes": _gen_bv64_bitpack_merge_lanes,
    "ss_bv64_hamming_clique_dp": _gen_bv64_hamming_clique_dp,
}

_OOF_FAMILY_BUILDERS: dict[str, Callable[[random.Random, str, str, int], SleepScaleTask]] = {
    "ss_oof_py_minmax_partition_k": _gen_oof_py_minmax_partition_k,
    "ss_oof_bv64_gray_window_opt": _gen_oof_bv64_gray_window_opt,
}

_RET_CODING_BUILDERS: tuple[Callable[[random.Random, str], SleepScaleTask], ...] = (
    _gen_ret_rle_codec,
    _gen_ret_bracket_balance_cost,
    _gen_ret_spiral_matrix_trace,
    _gen_ret_bounded_lru_hits,
)


def _build_balanced_split(
    *,
    split_id: str,
    count: int,
    families: Sequence[str],
    builders: Mapping[str, Callable[[random.Random, str, str, int], SleepScaleTask]],
    seed: int,
    tier: int,
    seen_fps: set[str],
) -> list[SleepScaleTask]:
    rng = random.Random(seed)
    tasks: list[SleepScaleTask] = []
    for i in range(count):
        fam = families[i % len(families)]
        builder = builders[fam]
        for _attempt in range(64):
            tid = f"{split_id.lower()}_{i:04d}_{fam}"
            t = builder(rng, tid, split_id, tier)
            code_sha = hashlib.sha256(t.reference_code.encode("utf-8")).hexdigest()
            if t.semantic_fingerprint not in seen_fps and code_sha not in seen_fps:
                seen_fps.add(t.semantic_fingerprint)
                seen_fps.add(code_sha)
                tasks.append(t)
                break
        else:
            raise RuntimeError(f"Failed to synthesize unique task for {split_id}/{fam} after 64 retries")
    return tasks


def build_oof_chat_64(seed: int = 2026120591) -> list[ChatAnchorTask]:
    """Build 64 deterministic verifiable general chat/arithmetic/logic/format retention anchors."""
    rng = random.Random(seed)
    tasks: list[ChatAnchorTask] = []
    for i in range(64):
        kind = i % 4
        if kind == 0:
            a, b, c = rng.randint(12, 95), rng.randint(7, 45), rng.randint(3, 19)
            ans = a * b - c
            tasks.append(
                ChatAnchorTask(
                    task_id=f"oof_chat_{i:02d}_arith",
                    category="arithmetic",
                    prompt=f"Compute ({a} * {b}) - {c}. Reply with ONLY the integer.",
                    expected_answer=str(ans),
                    match_mode="exact_int",
                )
            )
        elif kind == 1:
            words = rng.sample(
                ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet"],
                4,
            )
            ans = ",".join(sorted(words))
            tasks.append(
                ChatAnchorTask(
                    task_id=f"oof_chat_{i:02d}_sort",
                    category="instruction_format",
                    prompt=f"Sort these words alphabetically and join them with commas (no spaces): {' '.join(words)}. Reply with ONLY the comma-separated string.",
                    expected_answer=ans,
                    match_mode="exact_lower",
                )
            )
        elif kind == 2:
            p = rng.choice([True, False])
            q = rng.choice([True, False])
            r = rng.choice([True, False])
            val = (p and (not q)) or r
            tasks.append(
                ChatAnchorTask(
                    task_id=f"oof_chat_{i:02d}_logic",
                    category="boolean_logic",
                    prompt=f"Evaluate the boolean expression `({p} AND (NOT {q})) OR {r}`. Reply with ONLY `true` or `false`.",
                    expected_answer="true" if val else "false",
                    match_mode="exact_lower",
                )
            )
        else:
            n = rng.randint(10, 60)
            ans = n * (n + 1) // 2
            tasks.append(
                ChatAnchorTask(
                    task_id=f"oof_chat_{i:02d}_series",
                    category="math_reasoning",
                    prompt=f"What is the sum of all integers from 1 to {n} inclusive? Reply with ONLY the integer.",
                    expected_answer=str(ans),
                    match_mode="exact_int",
                )
            )
    return tasks


def grade_chat_anchor(task: ChatAnchorTask, raw_response: str) -> bool:
    """Deterministic exact grader for OOF_CHAT_64 retention anchors."""
    txt = raw_response.strip().lower()
    if task.match_mode == "exact_int":
        m = re.findall(r"-?\d+", txt)
        return bool(m) and m[-1] == task.expected_answer
    if task.match_mode == "exact_lower":
        return task.expected_answer.lower() in txt.replace(" ", "")
    return task.expected_answer.lower() in txt


def build_ret_coding_48(seen_fps: set[str] | None = None, seed: int = 2026120592) -> list[SleepScaleTask]:
    """Build 48 disjoint classic Python coding retention tasks."""
    fps = seen_fps if seen_fps is not None else set()
    rng = random.Random(seed)
    tasks: list[SleepScaleTask] = []
    for i in range(48):
        builder = _RET_CODING_BUILDERS[i % len(_RET_CODING_BUILDERS)]
        for _ in range(32):
            tid = f"ret_coding_{i:02d}"
            t = builder(rng, tid)
            if t.semantic_fingerprint not in fps:
                fps.add(t.semantic_fingerprint)
                tasks.append(t)
                break
        else:
            raise RuntimeError(f"Failed unique RET_CODING_48 task at {i}")
    return tasks


@dataclass(frozen=True)
class SleepScaleCorpus:
    dev_search_g1: tuple[SleepScaleTask, ...]  # 512
    dev_search_g2: tuple[SleepScaleTask, ...]  # 512
    dev_guard_64: tuple[SleepScaleTask, ...]  # 64
    eval_confirm_192: tuple[SleepScaleTask, ...]  # 144 in-family + 48 OOD
    oof_chat_64: tuple[ChatAnchorTask, ...]  # 64
    ret_coding_48: tuple[SleepScaleTask, ...]  # 48

    @property
    def dev_search_all(self) -> tuple[SleepScaleTask, ...]:
        return self.dev_search_g1 + self.dev_search_g2

    @property
    def all_code_tasks(self) -> tuple[SleepScaleTask, ...]:
        return (
            self.dev_search_g1
            + self.dev_search_g2
            + self.dev_guard_64
            + self.eval_confirm_192
            + self.ret_coding_48
        )


def build_sleep_scale_corpus(base_seed: int = 2026120500) -> SleepScaleCorpus:
    """Build the complete, strictly disjoint 1,392-task Sleep-Scale-v1 corpus."""
    seen_fps: set[str] = set()
    dev_g1 = _build_balanced_split(
        split_id="DEV_SEARCH_G1",
        count=512,
        families=SS_IN_FAMILIES,
        builders=_IN_FAMILY_BUILDERS,
        seed=base_seed + 11,
        tier=2,
        seen_fps=seen_fps,
    )
    dev_g2 = _build_balanced_split(
        split_id="DEV_SEARCH_G2",
        count=512,
        families=SS_IN_FAMILIES,
        builders=_IN_FAMILY_BUILDERS,
        seed=base_seed + 22,
        tier=3,
        seen_fps=seen_fps,
    )
    dev_guard = _build_balanced_split(
        split_id="DEV_GUARD_64",
        count=64,
        families=SS_IN_FAMILIES,
        builders=_IN_FAMILY_BUILDERS,
        seed=base_seed + 33,
        tier=2,
        seen_fps=seen_fps,
    )
    eval_in = _build_balanced_split(
        split_id="EVAL_CONFIRM_IN",
        count=144,
        families=SS_IN_FAMILIES,
        builders=_IN_FAMILY_BUILDERS,
        seed=base_seed + 44,
        tier=3,
        seen_fps=seen_fps,
    )
    eval_oof = _build_balanced_split(
        split_id="EVAL_CONFIRM_OOD",
        count=48,
        families=SS_OOF_FAMILIES,
        builders=_OOF_FAMILY_BUILDERS,
        seed=base_seed + 55,
        tier=3,
        seen_fps=seen_fps,
    )
    oof_chat = build_oof_chat_64(seed=base_seed + 66)
    ret_coding = build_ret_coding_48(seen_fps=seen_fps, seed=base_seed + 77)
    return SleepScaleCorpus(
        dev_search_g1=tuple(dev_g1),
        dev_search_g2=tuple(dev_g2),
        dev_guard_64=tuple(dev_guard),
        eval_confirm_192=tuple(eval_in + eval_oof),
        oof_chat_64=tuple(oof_chat),
        ret_coding_48=tuple(ret_coding),
    )


def run_rule_kill_control(
    tasks: Sequence[SleepScaleTask],
    *,
    max_pass_rate: float = 0.15,
    max_workers: int = 8,
) -> dict[str, Any]:
    """Run deterministic stub/constant rule-kill baseline across tasks; must be <= 15%."""
    res = verify_tasks_batch_fast([(t.stub_code, t) for t in tasks], max_workers=max_workers)
    passed = sum(1 for r in res if r.ok)
    total = len(tasks)
    rate = (passed / total) if total > 0 else 0.0
    return {
        "passed": passed,
        "total": total,
        "pass_rate": round(rate, 6),
        "max_allowed": max_pass_rate,
        "rule_kill_ok": rate <= max_pass_rate,
    }


def export_datalab_manifest(
    tasks: Sequence[SleepScaleTask],
    out_path: Path,
    *,
    include_teacher_calls: bool = False,
) -> str:
    """Export tasks to JSONL format compatible with compiled Rust `data-lab audit-multigen-lineage`."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    with out_path.open("w", encoding="utf-8") as f:
        for t in tasks:
            code_sha = hashlib.sha256(t.reference_code.encode("utf-8")).hexdigest()
            rec: dict[str, Any] = {
                "id": t.task_id,
                "record_id": t.task_id,
                "split_id": t.split_id,
                "family": t.family,
                "tier": t.tier,
                "scope": f"sleep_scale_v1/{t.family}/{t.task_id}.py",
                "prompt": t.format_prompt(),
                "ssa": t.reference_code,
                "alpha_ssa_sha256": code_sha,
                "semantic_fingerprint": t.semantic_fingerprint,
            }
            if include_teacher_calls:
                rec["teacher_calls"] = 0
            line = json.dumps(rec, sort_keys=True) + "\n"
            f.write(line)
            h.update(line.encode("utf-8"))
    return h.hexdigest()


__all__ = [
    "ChatAnchorTask",
    "NEMOTRON_THINK_CLOSE_ID",
    "NEMOTRON_THINK_OPEN_ID",
    "PyVerifyResult",
    "QWEN3_THINK_CLOSE_ID",
    "QWEN3_THINK_OPEN_ID",
    "SS_ALL_ALGO_FAMILIES",
    "SS_IN_FAMILIES",
    "SS_OOF_FAMILIES",
    "SS_RET_CODING_FAMILIES",
    "SS_SYSTEM_PROMPT",
    "SS_UNIFIED_ENABLE_THINKING",
    "SS_UNIFIED_MAX_TOKENS",
    "SleepScaleCorpus",
    "SleepScaleTask",
    "audit_python_ast_safety",
    "build_oof_chat_64",
    "build_ret_coding_48",
    "build_sleep_scale_corpus",
    "export_datalab_manifest",
    "extract_python_solution",
    "grade_chat_anchor",
    "run_rule_kill_control",
    "verify_python_batch_fast",
    "verify_python_solution",
]

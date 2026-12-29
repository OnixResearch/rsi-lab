"""Multi-Domain Parameterized Skill-Family Core for Full Open-Ended Meta-RSI.

Pure-core + isolated-sandbox verifier enabling `G_t` (`teacher_calls = 0`) to:
  1. Invent **parameterized skill families** (not just unrelated 1-off functions) so every
     invented family deterministically expands into coherent disjoint splits:
       - `3` DEV instances (for multi-turn self-discovery & LoRA consolidation)
       - `2` held-out EVAL instances (testing genuine structural generalization)
       - `1` ANCHOR instance (for future continual non-forgetting checks)
  2. Operate across **TWO orthogonal verified domains** inside one unified `ChampionState`:
       - Domain 1: Formal Constant-Time Noble v3 Rust-Subset Systems Kernels (`noble_v3`)
       - Domain 2: Sandboxed Verified Algorithmic Python (`python_algo_verified`:
         graph/DP/sweep-line/codec/scheduling)
  3. Compute strictly DEV-only prior-disjoint per-slot router margins so expanding the
     SkillBank (`K_t -> K_t + K_new`) never poaches previously mastered anchor slots.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
import re
import subprocess
import sys
from typing import Any, Mapping, Sequence


PY_ALGO_DOMAINS: tuple[str, ...] = (
    "py_graph_shortest_path",
    "py_dynamic_programming",
    "py_bitvec_codec",
    "py_interval_sched",
)

ALLOWED_PY_IMPORTS: frozenset[str] = frozenset(
    {
        "bisect",
        "collections",
        "functools",
        "heapq",
        "itertools",
        "math",
    }
)

FORBIDDEN_PY_CALLS: frozenset[str] = frozenset(
    {
        "__import__",
        "breakpoint",
        "compile",
        "delattr",
        "dir",
        "eval",
        "exec",
        "getattr",
        "globals",
        "hasattr",
        "help",
        "input",
        "locals",
        "memoryview",
        "open",
        "setattr",
        "type",
        "vars",
    }
)

MAX_PY_SOURCE_BYTES = 16_384
MAX_PY_AST_NODES = 1_500

_PY_FENCE_RE = re.compile(r"^[ \t]*```(?:python|py)[ \t]*\r?\n(.*?)^[ \t]*```[ \t]*$", re.S | re.M | re.I)
_PY_FENCE_FALLBACK_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.S | re.I)
_SPEC_RE = re.compile(r"SPEC:\s*(.*?)(?=```|\Z)", re.S | re.I)
_PARAM_LINE_RE = re.compile(r"^\s*PARAMS:\s*(\[.*?\])\s*$", re.M)
_NOBLE_PARAM_RE = re.compile(
    r"(let\s+(P_A|P_B)\s*:\s*u64\s*=\s*)(\d+)u64(\s*;)"
)


def strip_thinking_trace(raw: str) -> str:
    text = raw or ""
    idx = text.rfind("</think>")
    return text[idx + len("</think>") :].strip() if idx >= 0 else text


def validate_python_algo_ast(source: str) -> tuple[bool, str]:
    """Fail-closed AST security validator for AI-authored verified Python algorithms."""
    raw = (source or "").encode("utf-8")
    if not source.strip():
        return False, "E_PY_EMPTY"
    if len(raw) > MAX_PY_SOURCE_BYTES:
        return False, f"E_PY_TOO_LARGE:{len(raw)}"
    try:
        tree = ast.parse(source, mode="exec")
    except SyntaxError as exc:
        return False, f"E_PY_SYNTAX:{exc.msg}"

    nodes = list(ast.walk(tree))
    if len(nodes) > MAX_PY_AST_NODES:
        return False, f"E_PY_AST_LIMIT:{len(nodes)}"

    fn_names: set[str] = set()
    for node in nodes:
        if isinstance(node, ast.FunctionDef):
            fn_names.add(node.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod not in ALLOWED_PY_IMPORTS:
                    return False, f"E_PY_FORBIDDEN_IMPORT:{alias.name}"
        elif isinstance(node, ast.ImportFrom):
            root_mod = (node.module or "").split(".")[0]
            if root_mod not in ALLOWED_PY_IMPORTS:
                return False, f"E_PY_FORBIDDEN_IMPORT:{node.module}"
        elif isinstance(node, ast.Attribute) and str(node.attr).startswith("__"):
            return False, f"E_PY_DUNDER_ATTR:.{node.attr}"
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in FORBIDDEN_PY_CALLS:
                return False, f"E_PY_FORBIDDEN_CALL:{node.func.id}"
        elif isinstance(node, (ast.AsyncFunctionDef, ast.AsyncFor, ast.AsyncWith, ast.With, ast.Global, ast.Nonlocal)):
            return False, f"E_PY_FORBIDDEN_NODE:{type(node).__name__}"

    if "solve" not in fn_names:
        return False, "E_PY_MISSING_SOLVE_FN"
    return True, "OK"


@dataclass(frozen=True)
class PythonAlgoTask:
    task_id: str
    family_id: str
    domain: str
    spec: str
    prompt: str
    reference_code: str
    param_a: int
    param_b: int
    cases_json: tuple[dict[str, Any], ...]
    source_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "family_id": self.family_id,
            "domain": self.domain,
            "modality": "python_algo_verified",
            "spec": self.spec,
            "prompt": self.prompt,
            "reference_code": self.reference_code,
            "param_a": self.param_a,
            "param_b": self.param_b,
            "cases_json": list(self.cases_json),
            "source_sha256": self.source_sha256,
        }


_SANDBOX_RUNNER_SCRIPT = r"""
import json, resource, sys

# Hard fail-closed CPU (3s) & address-space (512 MiB) resource caps
try:
    resource.setrlimit(resource.RLIMIT_CPU, (3, 3))
    resource.setrlimit(resource.RLIMIT_AS, (512 * 1024 * 1024, 512 * 1024 * 1024))
except Exception:
    pass

req = json.loads(sys.stdin.read())
src = req["source"]
cases = req["cases"]
param_a = int(req["param_a"])
param_b = int(req["param_b"])

ns = {}
exec(compile(src, "<cand>", "exec"), ns, ns)
fn = ns.get("solve")
if not callable(fn):
    print(json.dumps({"ok": False, "error_code": "E_PY_NO_SOLVE", "outputs": []}))
    raise SystemExit(0)

outputs = []
passed = 0
first_fail = None
for idx, c in enumerate(cases):
    inp = c["input"] if "input" in c else c["data"]
    pa_c = int(c["param_a"]) if "param_a" in c else param_a
    pb_c = int(c["param_b"]) if "param_b" in c else param_b
    got = fn(inp, pa_c, pb_c)
    if not isinstance(got, (int, bool, str, list)):
        print(json.dumps({"ok": False, "error_code": "E_PY_BAD_RETURN_TYPE", "outputs": []}))
        raise SystemExit(0)
    if isinstance(got, bool):
        got = int(got)
    outputs.append(got)
    if "expected" in c:
        if got == c["expected"]:
            passed += 1
        elif first_fail is None:
            first_fail = f"case {idx}: expected={c['expected']!r}, got={got!r}"

ok = (first_fail is None) if (cases and "expected" in cases[0]) else True
print(json.dumps({
    "ok": ok,
    "error_code": "OK" if ok else "E_PY_WRONG_OUTPUT",
    "first_failure": first_fail,
    "cases_passed": passed,
    "cases_total": len(cases),
    "outputs": outputs,
}))
"""


def run_python_algo_in_sandbox(
    *,
    source: str,
    cases: Sequence[Mapping[str, Any]],
    param_a: int,
    param_b: int,
    timeout_secs: float = 4.0,
) -> dict[str, Any]:
    """Execute AST-validated Python `solve(data, param_a, param_b)` inside an isolated subprocess."""
    ok_ast, err_ast = validate_python_algo_ast(source)
    if not ok_ast:
        return {"ok": False, "error_code": err_ast, "first_failure": err_ast, "cases_passed": 0, "cases_total": len(cases)}
    payload = {
        "source": source,
        "cases": list(cases),
        "param_a": int(param_a),
        "param_b": int(param_b),
    }
    try:
        cp = subprocess.run(
            [sys.executable, "-I", "-c", _SANDBOX_RUNNER_SCRIPT],
            input=json.dumps(payload),
            capture_output=True,
            text=True,
            timeout=timeout_secs,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "error_code": "E_PY_TIMEOUT", "first_failure": "Execution timed out", "cases_passed": 0, "cases_total": len(cases)}
    except OSError as exc:
        return {"ok": False, "error_code": f"E_PY_OS:{exc}", "first_failure": str(exc), "cases_passed": 0, "cases_total": len(cases)}

    out = (cp.stdout or "").strip()
    if not out.startswith("{"):
        msg = (cp.stderr or out or "runtime crash").strip()[:220]
        return {"ok": False, "error_code": "E_PY_RUNTIME", "first_failure": msg, "cases_passed": 0, "cases_total": len(cases)}
    try:
        return json.loads(out)
    except json.JSONDecodeError:
        return {"ok": False, "error_code": "E_PY_BAD_JSON", "first_failure": out[:180], "cases_passed": 0, "cases_total": len(cases)}


def synthesize_python_algo_inputs(domain: str, *, seed: int, n_cases: int = 12) -> list[list[int]]:
    """Deterministic diverse integer-list test inputs tailored to each Python algorithmic domain."""
    rng = random.Random(int(seed))
    inputs: list[list[int]] = []
    for i in range(n_cases):
        if i == 0:
            inputs.append([0, 1, 2, 3, 4, 5])
        elif i == 1:
            inputs.append([7, 7, 7, 7])
        elif i == 2:
            inputs.append([15, 3, 9, 1, 12, 6, 8, 2])
        elif domain == "py_interval_sched":
            # Even-length flattened [start, end, ...] pairs with start < end
            n_pairs = rng.randint(3, 8)
            arr: list[int] = []
            for _ in range(n_pairs):
                s = rng.randint(0, 20)
                e = s + rng.randint(1, 10)
                arr.extend([s, e])
            inputs.append(arr)
        elif domain == "py_graph_shortest_path":
            # Flattened directed edge triples [u, v, w, ...] on nodes 0..7
            n_edges = rng.randint(4, 12)
            arr = []
            for _ in range(n_edges):
                u = rng.randint(0, 6)
                v = rng.randint(u + 1, 7) if rng.random() < 0.75 else rng.randint(0, 7)
                w = rng.randint(1, 25)
                arr.extend([u, v, w])
            inputs.append(arr)
        else:
            ln = rng.randint(4, 18)
            inputs.append([rng.randint(0, 64) for _ in range(ln)])
    return inputs


def build_python_family_proposal_prompt(
    *,
    domain: str,
    epoch_index: int,
    attempt_idx: int,
) -> str:
    """Prompt `G_t` (`teacher_calls = 0`) to invent a brand-new parameterized Python algorithmic skill family."""
    domain_hints = {
        "py_graph_shortest_path": "Input `data` is a flat list of integers representing directed edges `[u0, v0, w0, u1, v1, w1, ...]` (ignore trailing incomplete triple). Compute a non-trivial shortest-path / DAG DP / constrained-reachability score parameterized by `param_a` (target/budget) and `param_b` (penalty/modulus).",
        "py_dynamic_programming": "Input `data` is a list of non-negative integers. Compute a non-trivial dynamic programming value (e.g., constrained subsequence/knapsack/partition/state-machine DP) parameterized by `param_a` (capacity/window) and `param_b` (step/penalty).",
        "py_bitvec_codec": "Input `data` is a list of non-negative integers. Compute a non-trivial bitwise/prefix/stateful codec checksum or compressed digest parameterized by `param_a` (bitmask/shift) and `param_b` (mix constant/modulus).",
        "py_interval_sched": "Input `data` is a flat list of integer pairs `[s0, e0, s1, e1, ...]` representing intervals `[s, e)` (ignore trailing odd element). Compute a non-trivial sweep-line / greedy scheduling / overlap-weighted score parameterized by `param_a` (gap/capacity) and `param_b` (weight/bonus).",
    }
    return (
        f"You are inventing a BRAND-NEW PARAMETERIZED ALGORITHMIC SKILL FAMILY (epoch {int(epoch_index)}, "
        f"attempt {int(attempt_idx)}) in domain `{domain}`.\n"
        f"{domain_hints.get(domain, 'Input `data` is a list of integers; compute a deterministic integer result using `param_a` and `param_b`.')}\n\n"
        "Strict Requirements:\n"
        "1. Emit a `SPEC:` paragraph stating the EXACT unambiguous mathematical algorithm so any independent solver can reproduce every output identically for ANY `(param_a, param_b)`.\n"
        "2. Emit ONE ```python block defining `def solve(data, param_a, param_b):` returning an `int`.\n"
        "3. Pure Python ONLY (optional imports strictly from `math`, `collections`, `heapq`, `bisect`, `itertools`, `functools`). NO file/OS/network/eval/dunder calls.\n"
        "4. The function MUST genuinely depend on `data`, `param_a`, AND `param_b` (non-trivial distinct outputs across inputs and parameterizations) and run fast (<100ms).\n\n"
        "Output format:\n"
        "SPEC: <exact unambiguous algorithm description>\n"
        "```python\n"
        "def solve(data, param_a, param_b):\n"
        "    ...\n"
        "```"
    )


def parse_and_expand_python_family(
    raw_text: str,
    *,
    domain: str,
    family_id: str,
    seed: int = 20285001,
    n_variants: int = 6,
) -> tuple[list[PythonAlgoTask], str]:
    """Parse an AI-invented Python skill family and expand into `n_variants` verified tasks
    (default 6: 3 DEV + 2 held-out EVAL + 1 Anchor) with anti-triviality & parameter-sensitivity gates."""
    cleaned = strip_thinking_trace(raw_text)
    m_spec = _SPEC_RE.search(cleaned)
    spec = re.sub(r"\s+", " ", (m_spec.group(1) if m_spec else "").strip())
    if len(spec) < 40:
        return [], "E_PY_SPEC_TOO_SHORT"

    matches = list(_PY_FENCE_RE.finditer(cleaned)) or list(_PY_FENCE_FALLBACK_RE.finditer(cleaned))
    if not matches:
        return [], "E_PY_NO_CODE_BLOCK"
    ref_code = matches[-1].group(1).strip() + "\n"
    ok_ast, err_ast = validate_python_algo_ast(ref_code)
    if not ok_ast:
        return [], err_ast

    rng = random.Random(int(seed))
    param_pairs: list[tuple[int, int]] = []
    seen_p: set[tuple[int, int]] = set()
    while len(param_pairs) < max(6, int(n_variants)):
        pa = rng.randint(2, 19)
        pb = rng.randint(3, 31)
        if (pa, pb) not in seen_p:
            seen_p.add((pa, pb))
            param_pairs.append((pa, pb))

    base_inputs = synthesize_python_algo_inputs(domain, seed=seed + 17, n_cases=12)
    raw_cases = [{"input": arr} for arr in base_inputs]

    variants: list[PythonAlgoTask] = []
    all_variant_sigs: set[str] = set()
    for v_idx, (pa, pb) in enumerate(param_pairs):
        res = run_python_algo_in_sandbox(source=ref_code, cases=raw_cases, param_a=pa, param_b=pb)
        if not res.get("ok"):
            return [], f"E_PY_REF_FAIL:{res.get('error_code')}"
        outs = res.get("outputs") or []
        if len(outs) != len(base_inputs):
            return [], "E_PY_SHORT_OUTPUTS"
        distinct_vals = {json.dumps(v, sort_keys=True) for v in outs}
        if len(distinct_vals) < 4:
            return [], "E_PY_TRIVIAL_CONST_OUTPUT"
        sig = hashlib.sha256(json.dumps(outs, sort_keys=True).encode("utf-8")).hexdigest()
        all_variant_sigs.add(sig)

        labeled_cases = tuple({"input": arr, "expected": out} for arr, out in zip(base_inputs, outs))
        pub_examples = "\n".join(
            f"  - `solve({c['input']}, {pa}, {pb}) == {c['expected']}`"
            for c in labeled_cases[:3]
        )
        prompt = (
            f"Implement the verified Python algorithmic function `solve(data, param_a, param_b)` for domain `{domain}` "
            f"(family `{family_id}`, variant {v_idx}, fixed parameters `param_a = {pa}`, `param_b = {pb}`).\n\n"
            f"SPEC:\n{spec}\n\n"
            f"Public verification examples (for `param_a={pa}, param_b={pb}`):\n{pub_examples}\n\n"
            "Constraints: Pure Python only (optional imports strictly from `math`, `collections`, `heapq`, `bisect`, `itertools`, `functools`). "
            "Emit ONLY the complete Python function inside ONE ```python block."
        )
        variants.append(
            PythonAlgoTask(
                task_id=f"{family_id}_v{v_idx:02d}",
                family_id=family_id,
                domain=domain,
                spec=f"{spec} [param_a={pa}, param_b={pb}]",
                prompt=prompt,
                reference_code=ref_code,
                param_a=pa,
                param_b=pb,
                cases_json=labeled_cases,
                source_sha256=hashlib.sha256(ref_code.encode("utf-8")).hexdigest(),
            )
        )

    # Require genuine parameter sensitivity (>= 3 distinct output vectors across the 6 parameter pairs!)
    if len(all_variant_sigs) < min(3, len(variants)):
        return [], "E_PY_PARAM_INSENSITIVE"
    return variants, "OK"


_NOBLE_SPEC_PA_RE = re.compile(r"\bP_A\s*=\s*\d+(?:u64)?\b")
_NOBLE_SPEC_PB_RE = re.compile(r"\bP_B\s*=\s*\d+(?:u64)?\b")


def expand_noble_family_variants(
    *,
    base_spec: str,
    base_source: str,
    base_fn_name: str,
    param_pairs: Sequence[tuple[int, int]],
) -> list[dict[str, Any]]:
    """Expand a parameterized Noble v3 kernel containing `let P_A: u64 = ...u64;` / `let P_B: u64 = ...u64;`
    into structurally coherent family variants with distinct `(P_A, P_B)` constants.

    Updates any literal `P_A=...` / `P_B=...` inside `base_spec` so the variant prompt NEVER
    contradicts its own parameterized constants!
    """
    matches = list(_NOBLE_PARAM_RE.finditer(base_source))
    found_names = {m.group(2) for m in matches}
    if not ({"P_A", "P_B"} <= found_names):
        return []
    out: list[dict[str, Any]] = []
    for idx, (pa, pb) in enumerate(param_pairs):
        def _sub(m: re.Match[str]) -> str:
            val = int(pa) if m.group(2) == "P_A" else int(pb)
            return f"{m.group(1)}{val}u64{m.group(4)}"

        v_src = _NOBLE_PARAM_RE.sub(_sub, base_source)
        spec_clean = _NOBLE_SPEC_PA_RE.sub(f"P_A={int(pa)}u64", base_spec.strip())
        spec_clean = _NOBLE_SPEC_PB_RE.sub(f"P_B={int(pb)}u64", spec_clean)
        v_spec = f"{spec_clean} (Variant parameters: P_A={int(pa)}u64, P_B={int(pb)}u64.)"
        out.append(
            {
                "variant_idx": idx,
                "fn_name": base_fn_name,
                "param_a": int(pa),
                "param_b": int(pb),
                "spec": v_spec,
                "source": v_src,
            }
        )
    return out


def split_family_variants_disjoint(
    families: Sequence[Sequence[Mapping[str, Any]]],
    *,
    dev_per_family: int = 3,
    eval_per_family: int = 2,
    anchor_per_family: int = 1,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically split coherent parameterized skill families into strictly disjoint
    `(DEV, EVAL, ANCHOR)` pools where EVERY family is represented across all 3 splits."""
    dev_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    anc_rows: list[dict[str, Any]] = []
    for fam in families:
        rows = [dict(r) for r in fam]
        d_end = min(len(rows), int(dev_per_family))
        e_end = min(len(rows), d_end + int(eval_per_family))
        a_end = min(len(rows), e_end + int(anchor_per_family))
        dev_rows.extend(rows[:d_end])
        eval_rows.extend(rows[d_end:e_end])
        anc_rows.extend(rows[e_end:a_end])
    return dev_rows, eval_rows, anc_rows


def _row_family_key(row: Mapping[str, Any]) -> str:
    fam = str(row.get("family_id") or "").strip()
    if fam:
        return fam
    tid = str(row.get("task_id") or "")
    return re.sub(r"_v\d+$", "", tid)


def build_cross_family_deranged_placebo(
    rows: Sequence[Mapping[str, Any]],
    *,
    fallback_donors: Sequence[Mapping[str, Any]] = (),
) -> list[dict[str, Any]]:
    """Build strictly cross-family deranged `placebo_shuffled` SFT rows.

    When parameterized families produce adjacent variants (`fam_A_v00`, `fam_A_v01`, ...),
    naive `(i + 1) % n` rotation pairs same-family algorithms together (leaking valid solutions
    into the placebo control). This helper guarantees `donor_family != row_family` whenever
    `>= 2` distinct families exist (or via strictly-DEV `fallback_donors` when only 1 family
    solved on DEV), cycles across distinct cross-family donors, and sets `placebo_deranged=True`
    so `routed_skill_trainer.build_cluster_schedule` NEVER double-shifts rows back onto their
    own family!
    """
    n = len(rows)
    if n < 2:
        return []
    fams = [_row_family_key(r) for r in rows]
    mods = [str(r.get("modality", "noble_v3")) for r in rows]
    doms = [str(r.get("domain", "")) for r in rows]
    fb_pool = [
        {
            "family_id": _row_family_key(d),
            "domain": str(d.get("domain", "")),
            "modality": str(d.get("modality", "noble_v3")),
            "completion": str(d.get("completion") or ""),
        }
        for d in fallback_donors
        if str(d.get("completion") or "").strip()
    ]
    out: list[dict[str, Any]] = []
    for i, row in enumerate(rows):
        cand_order = [(i + off) % n for off in range(1, n)]
        p1 = [j for j in cand_order if fams[j] != fams[i] and mods[j] != mods[i]]
        p2 = [j for j in cand_order if fams[j] != fams[i] and doms[j] != doms[i]]
        p3 = [j for j in cand_order if fams[j] != fams[i]]
        donor_comp: str | None = None
        donor_fam: str | None = None
        pool_idxs = p1 or p2 or p3
        if pool_idxs:
            j = pool_idxs[i % len(pool_idxs)]
            donor_comp = str(rows[j]["completion"])
            donor_fam = fams[j]
        elif fb_pool:
            fb_diff_dom = [d for d in fb_pool if d["family_id"] != fams[i] and d["domain"] != doms[i]]
            fb_diff_fam = [d for d in fb_pool if d["family_id"] != fams[i]]
            fb_cands = fb_diff_dom or fb_diff_fam
            if fb_cands:
                chosen_fb = fb_cands[i % len(fb_cands)]
                donor_comp = chosen_fb["completion"]
                donor_fam = chosen_fb["family_id"]
        if donor_comp is None:
            j = (i + 1) % n
            donor_comp = str(rows[j]["completion"])
            donor_fam = fams[j]
        out.append(
            {
                "record_id": f"placebo_{row['task_id']}",
                "task_id": row["task_id"],
                "modality": row.get("modality", "noble_v3"),
                "family_id": fams[i],
                "donor_family_id": donor_fam,
                "placebo_deranged": True,
                "prompt": row["prompt"],
                "code": donor_comp,
                "completion": donor_comp,
                "is_fix": False,
            }
        )
    return out


def compute_prior_safe_slot_thresholds(
    *,
    prior_score_rows: Sequence[Sequence[float]],
    k_before: int,
    k_after: int,
    base_tau: float,
    margin: float = 0.03,
) -> dict[int, float]:
    """Compute strictly DEV-only per-slot thresholds for newly added slots `k_before..k_after-1`
    so prior-distribution prompts NEVER get poached by newly added centroids (`0` anchor drift)."""
    out: dict[int, float] = {}
    for cid in range(int(k_before), int(k_after)):
        max_prior = 0.0
        for row in prior_score_rows:
            if cid < len(row):
                v = float(row[cid])
                if v > max_prior:
                    max_prior = v
        out[cid] = round(min(0.98, max(float(base_tau), max_prior + float(margin))), 6)
    return out


def select_admitted_slots_from_dev_preflight(
    slot_stats: Mapping[int, Mapping[str, int]],
) -> list[int]:
    """Select newly trained specialist slots to mount strictly from DEV-only paired preflight
    counts (`wins`, `losses`, `n`), applied symmetrically to BOTH `G_next` and `frozen_G0`:
      1. Prefer strong winners: strict zero-loss winners (`wins > 0 and losses == 0`) OR
         high-ratio net winners (`wins >= 3 and wins >= 3 * losses`, e.g. `+5W:1L` on deep 8-row clusters).
      2. Otherwise admit net-positive slots (`wins > losses`).
      3. Otherwise admit only zero-loss non-empty slots (`losses == 0 and n > 0`).
      Slots with `losses > 0` and `wins <= losses` are ALWAYS rejected before EVAL.
    """
    ordered = sorted(int(s) for s in slot_stats.keys())
    strong_winners = [
        s
        for s in ordered
        if (
            int(slot_stats[s].get("wins", 0)) > 0
            and int(slot_stats[s].get("losses", 0)) == 0
        )
        or (
            int(slot_stats[s].get("wins", 0)) >= 3
            and int(slot_stats[s].get("wins", 0)) >= 3 * int(slot_stats[s].get("losses", 0))
        )
    ]
    if strong_winners:
        return strong_winners
    net_positive = [
        s
        for s in ordered
        if int(slot_stats[s].get("wins", 0)) > int(slot_stats[s].get("losses", 0))
    ]
    if net_positive:
        return net_positive
    return [
        s
        for s in ordered
        if int(slot_stats[s].get("losses", 0)) == 0 and int(slot_stats[s].get("n", 0)) > 0
    ]

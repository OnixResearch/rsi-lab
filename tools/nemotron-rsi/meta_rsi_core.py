"""Real Code-Level Open-Ended Meta-RSI Core (`M_0 -> M_1 -> M_2 -> ... -> M_t`).

Pure functional core (zero GPU/network/file-I/O dependencies) implementing:
  - AI-authored, AST-sandboxed executable `MetaImproverProgram` defining 4 required hooks
    plus 3 optional algorithmic hooks that directly govern how the RSI loop discovers,
    repairs, curates, consolidates, and transfers skills:
      1. `propose_frontier_strategy(epoch_ctx)`
      2. `build_repair_feedback(task_prompt, prev_code, compiler_error, turn_idx)`
      3. `select_and_weight_sft(solved_rows, turn0_rows, policy_ctx)`
      4. `select_warmstart_parent(cluster_id, lineage_ctx)`
      5. (optional) `plan_repair_schedule(task_prompt, prev_code, compiler_error, budget_calls)`
      6. (optional) `plan_training_recipe(train_ctx)`
      7. (optional) `select_next_repair_action(task_prompt, attempts_history, budget_left)`
  - Fail-closed AST security validator (zero imports, zero `while` loops, zero dunder access,
    zero I/O or reflection builtins, bounded AST size, anti-fabrication output invariants).
  - Structural mutation diversity gate (`audit_meta_mutation_substantiveness`) rejecting
    trivial epsilon/temperature-only tweaks (`E_META_TRIVIAL_EPSILON_TWEAK`).
  - Causal Meta-Promotion Gate (`M_candidate` vs `M_parent` on matched-compute disjoint DEV-Meta
    tasks with exact paired sign testing and zero anchor regression).
  - Autonomous prompt builder & parser letting `G_t` mutate its own `MetaImproverProgram`
    AND optimize its own native Noble loop kernels (`rsi-noble-ca evolve-kernel`).
"""

from __future__ import annotations

import ast
import copy
from dataclasses import dataclass
import difflib
import hashlib
import math
import re
from typing import Any, Mapping, Sequence


META_PROGRAM_SCHEMA = "rsi-lab.meta-improver-program.v1"
MAX_META_SOURCE_BYTES = 24_576
MAX_META_AST_NODES = 2_400
MAX_FEEDBACK_CHARS = 4_000
REQUIRED_META_HOOKS: Mapping[str, int] = {
    "propose_frontier_strategy": 1,
    "build_repair_feedback": 4,
    "select_and_weight_sft": 3,
    "select_warmstart_parent": 2,
}
OPTIONAL_META_HOOKS: Mapping[str, int] = {
    "plan_repair_schedule": 4,
    "plan_training_recipe": 1,
    "select_next_repair_action": 3,
}
REPAIR_META_HOOKS: tuple[str, ...] = (
    "build_repair_feedback",
    "plan_repair_schedule",
    "select_next_repair_action",
)
ALLOWED_REPAIR_ACTION_MODES: frozenset[str] = frozenset(
    {
        "patch_last",
        "patch_best",
        "rewrite_from_spec",
        "verify_and_fix_case",
        "crossover_drafts",
    }
)

FORBIDDEN_CALL_NAMES: frozenset[str] = frozenset(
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
        "object",
        "open",
        "setattr",
        "super",
        "type",
        "vars",
    }
)

FORBIDDEN_AST_TYPES: tuple[type[ast.AST], ...] = (
    ast.Import,
    ast.ImportFrom,
    ast.While,
    ast.ClassDef,
    ast.AsyncFunctionDef,
    ast.AsyncFor,
    ast.AsyncWith,
    ast.With,
    ast.Try,
    ast.Raise,
    ast.Delete,
    ast.Global,
    ast.Nonlocal,
    ast.Await,
    ast.Yield,
    ast.YieldFrom,
)

ALLOWED_DOMAINS: frozenset[str] = frozenset(
    {
        "ct_crypto_fold",
        "wire_frame_codec",
        "fixed_point_dsp",
        "atomic_wal_state",
        "bitvec_index_scan",
        "graph_queue_sched",
    }
)

_SAFE_BUILTINS: Mapping[str, Any] = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "float": float,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "max": max,
    "min": min,
    "range": range,
    "reversed": reversed,
    "round": round,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
    "True": True,
    "False": False,
    "None": None,
}

_SAFE_MATH: Mapping[str, Any] = {
    "floor": math.floor,
    "ceil": math.ceil,
    "sqrt": math.sqrt,
    "log": math.log,
    "exp": math.exp,
    "clamp": lambda x, lo, hi: max(lo, min(hi, float(x))),
}


class MetaRsiError(RuntimeError):
    """Typed fail-closed error carrying an explicit `E_META_*` code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message


def exact_one_sided_sign_p(wins: int, losses: int) -> float:
    n = int(wins) + int(losses)
    if n <= 0 or wins <= 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(int(wins), n + 1))
    return min(1.0, float(tail) / float(1 << n))


@dataclass(frozen=True)
class MetaAstAudit:
    ok: bool
    error_code: str
    detail: str
    node_count: int
    source_sha256: str
    hooks_found: tuple[str, ...]


@dataclass(frozen=True)
class MetaImproverProgram:
    meta_generation: int
    parent_meta_blake3: str | None
    source_code: str
    source_sha256: str
    ca_blob_blake3: str | None = None
    ca_bao_root: str | None = None
    notes: str = ""

    def to_metadata_dict(self) -> dict[str, Any]:
        return {
            "schema": META_PROGRAM_SCHEMA,
            "meta_generation": int(self.meta_generation),
            "parent_meta_blake3": self.parent_meta_blake3,
            "source_sha256": self.source_sha256,
            "ca_blob_blake3": self.ca_blob_blake3,
            "ca_bao_root": self.ca_bao_root,
            "notes": self.notes,
        }


DEFAULT_META_PROGRAM_SOURCE = '''
def propose_frontier_strategy(epoch_ctx):
    """Build per-attempt frontier domain + guidance schedule from DEV epoch diagnostics."""
    domains = list(epoch_ctx.get("domains", [
        "ct_crypto_fold",
        "wire_frame_codec",
        "fixed_point_dsp",
        "atomic_wal_state",
        "bitvec_index_scan",
        "graph_queue_sched",
    ]))
    weights = dict(epoch_ctx.get("domain_weights", {}))
    attempts = int(epoch_ctx.get("attempts", 16))
    base_temp = float(epoch_ctx.get("frontier_temp", 0.90))
    ranked = sorted(domains, key=lambda d: (-float(weights.get(d, 1.0)), str(d)))
    plan = []
    for idx in range(max(1, attempts)):
        dom = ranked[idx % len(ranked)]
        temp = clamp(base_temp + (0.04 if (idx % 3 == 2) else 0.0), 0.72, 1.22)
        addendum = (
            "State exact bitmasks, loop bounds, initial accumulator constants, and exact "
            "arithmetic formula in SPEC so a solver can reproduce every output bit-for-bit."
        )
        plan.append({"domain": dom, "addendum": addendum, "temperature": round(temp, 4)})
    return plan


def build_repair_feedback(task_prompt, prev_code, compiler_error, turn_idx):
    """Convert raw Noble v3 verifier/compiler diagnostics into targeted repair guidance."""
    err = str(compiler_error or "")
    hints = []
    if ".len()" in str(prev_code or "") or "len" in err.lower():
        hints.append("Remove all `.len()` calls; use explicit `u64` length arguments and bitmasks (`& 31u64`, `& 63u64`).")
    if "while" in str(prev_code or "") or "loop" in err.lower():
        hints.append("Replace `while`/`loop` with bounded `for i in 0u64..n` loops only.")
    if "shift" in err.lower() or ">>" in err or "<<" in err:
        hints.append("Ensure every shift count is typed `u64` (e.g., `>> 8u64`, `<< 4u64`).")
    if "ct" in err.lower() or "branch" in err.lower():
        hints.append("For `@ct` kernels, eliminate ALL secret-dependent `if` branches using branchless arithmetic/bitmasks (`0u64.wrapping_sub(cond)`).")
    if "mismatch" in err.lower() or "expected" in err.lower():
        hints.append("Re-check accumulator init, loop range (`0u64..len`), byte masking order, and final cast (`as i64`) against every public example.")
    if not hints:
        hints.append("Check exact `/// @pre` contract lines, `u64` literal suffixes, and exact wrapping arithmetic.")
    hint_block = " ".join(hints)
    return (
        "Previous attempt (turn " + str(int(turn_idx)) + ") failed Noble v3 verification: "
        + err[:280]
        + "\\nTargeted fix: "
        + hint_block
        + "\\nEmit ONLY the corrected complete Noble Rust-subset function inside one fenced rust code block."
    )


def select_and_weight_sft(solved_rows, turn0_rows, policy_ctx):
    """Curate and weight verified SFT rows (strictly preserving input task_ids & verified code)."""
    out = []
    seen = set()
    repair_w = clamp(float(policy_ctx.get("repair_diff_weight", 2.0)), 0.5, 4.0)
    turn0_w = clamp(float(policy_ctx.get("turn0_weight", 1.0)), 0.25, 2.5)
    # Prioritize recovered misses (highest information gain) first, then Turn-0 anchors
    for row in solved_rows:
        tid = str(row.get("task_id", ""))
        if not tid or tid in seen:
            continue
        seen.add(tid)
        turns = int(row.get("repair_turns_used", 1))
        w = clamp(repair_w * (1.0 + 0.15 * min(3, max(0, turns - 1))), 0.25, 4.0)
        out.append({"task_id": tid, "sample_weight": round(w, 4), "priority": 2})
    for row in turn0_rows:
        tid = str(row.get("task_id", ""))
        if not tid or tid in seen:
            continue
        seen.add(tid)
        out.append({"task_id": tid, "sample_weight": round(turn0_w, 4), "priority": 1})
    return out


def select_warmstart_parent(cluster_id, lineage_ctx):
    """Choose best prior-generation adapter to warm-start `cluster_id` (cross-skill transfer enabled)."""
    avail = list(lineage_ctx.get("available_adapters", []))
    if not avail:
        return None
    by_slot = dict(lineage_ctx.get("slot_to_adapter", {}))
    exact = by_slot.get(str(cluster_id))
    if exact in avail:
        return exact
    gains = dict(lineage_ctx.get("adapter_dev_gains", {}))
    best = sorted(avail, key=lambda a: (-float(gains.get(a, 0.0)), str(a)))[0]
    return best
'''


def validate_meta_program_ast(source: str) -> MetaAstAudit:
    """Fail-closed static AST security & contract validator for AI-authored `MetaImproverProgram`."""
    raw = source.encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()
    if not source.strip():
        return MetaAstAudit(False, "E_META_EMPTY", "Meta program source is empty", 0, digest, ())
    if len(raw) > MAX_META_SOURCE_BYTES:
        return MetaAstAudit(
            False,
            "E_META_TOO_LARGE",
            f"Meta program exceeds {MAX_META_SOURCE_BYTES} bytes ({len(raw)})",
            0,
            digest,
            (),
        )
    try:
        tree = ast.parse(source, mode="exec")
    except SyntaxError as exc:
        return MetaAstAudit(False, "E_META_SYNTAX", f"SyntaxError: {exc}", 0, digest, ())

    nodes = list(ast.walk(tree))
    if len(nodes) > MAX_META_AST_NODES:
        return MetaAstAudit(
            False,
            "E_META_AST_LIMIT",
            f"AST node count {len(nodes)} exceeds cap {MAX_META_AST_NODES}",
            len(nodes),
            digest,
            (),
        )

    for node in nodes:
        if isinstance(node, FORBIDDEN_AST_TYPES):
            return MetaAstAudit(
                False,
                "E_META_FORBIDDEN_NODE",
                f"Forbidden AST construct `{type(node).__name__}`",
                len(nodes),
                digest,
                (),
            )
        if isinstance(node, ast.Attribute) and str(node.attr).startswith("__"):
            return MetaAstAudit(
                False,
                "E_META_DUNDER_ATTR",
                f"Forbidden dunder attribute access `.{node.attr}`",
                len(nodes),
                digest,
                (),
            )
        if isinstance(node, ast.Name) and str(node.id) in FORBIDDEN_CALL_NAMES:
            return MetaAstAudit(
                False,
                "E_META_FORBIDDEN_BUILTIN",
                f"Forbidden builtin identifier `{node.id}`",
                len(nodes),
                digest,
                (),
            )
        if isinstance(node, ast.Name) and str(node.id).startswith("__"):
            return MetaAstAudit(
                False,
                "E_META_DUNDER_NAME",
                f"Forbidden dunder name `{node.id}`",
                len(nodes),
                digest,
                (),
            )

    hooks_found: dict[str, int] = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.FunctionDef):
            if stmt.args.vararg is not None or stmt.args.kwarg is not None:
                return MetaAstAudit(
                    False,
                    "E_META_VARARGS",
                    f"Hook `{stmt.name}` must use fixed positional args (no *args/**kwargs)",
                    len(nodes),
                    digest,
                    tuple(sorted(hooks_found.keys())),
                )
            hooks_found[stmt.name] = len(stmt.args.args)
        elif isinstance(stmt, (ast.Assign, ast.AnnAssign, ast.Expr)):
            # Allow module constants / docstrings only
            if isinstance(stmt, ast.Expr) and not isinstance(stmt.value, ast.Constant):
                return MetaAstAudit(
                    False,
                    "E_META_TOPLEVEL_SIDE_EFFECT",
                    "Top-level expressions other than docstrings are forbidden",
                    len(nodes),
                    digest,
                    tuple(sorted(hooks_found.keys())),
                )
        else:
            return MetaAstAudit(
                False,
                "E_META_TOPLEVEL_STMT",
                f"Forbidden top-level statement `{type(stmt).__name__}`",
                len(nodes),
                digest,
                tuple(sorted(hooks_found.keys())),
            )

    for hname, expected_arity in REQUIRED_META_HOOKS.items():
        if hname not in hooks_found:
            return MetaAstAudit(
                False,
                "E_META_MISSING_HOOK",
                f"Missing required meta hook `{hname}`",
                len(nodes),
                digest,
                tuple(sorted(hooks_found.keys())),
            )
        if hooks_found[hname] != expected_arity:
            return MetaAstAudit(
                False,
                "E_META_HOOK_ARITY",
                f"Hook `{hname}` expected {expected_arity} args, got {hooks_found[hname]}",
                len(nodes),
                digest,
                tuple(sorted(hooks_found.keys())),
            )

    for hname, expected_arity in OPTIONAL_META_HOOKS.items():
        if hname in hooks_found and hooks_found[hname] != expected_arity:
            return MetaAstAudit(
                False,
                "E_META_HOOK_ARITY",
                f"Optional hook `{hname}` expected {expected_arity} args, got {hooks_found[hname]}",
                len(nodes),
                digest,
                tuple(sorted(hooks_found.keys())),
            )

    return MetaAstAudit(True, "OK", "AST validated", len(nodes), digest, tuple(sorted(hooks_found.keys())))


class _AstSkeletonCollector(ast.NodeTransformer):
    """Replace numeric constants with `NUM` and string constants with `STR`, recording values."""

    def __init__(self) -> None:
        self.numbers: list[float] = []
        self.strings: list[str] = []

    def visit_Constant(self, node: ast.Constant) -> ast.AST:
        val = node.value
        if not isinstance(val, bool) and isinstance(val, (int, float)):
            self.numbers.append(float(val))
            return ast.copy_location(ast.Name(id="NUM", ctx=ast.Load()), node)
        if isinstance(val, str):
            self.strings.append(val)
            return ast.copy_location(ast.Name(id="STR", ctx=ast.Load()), node)
        return node


def _extract_repair_hook_signature(fn_node: ast.FunctionDef) -> tuple[str, list[float], list[str]]:
    fn_copy = copy.deepcopy(fn_node)
    if (
        fn_copy.body
        and isinstance(fn_copy.body[0], ast.Expr)
        and isinstance(fn_copy.body[0].value, ast.Constant)
        and isinstance(fn_copy.body[0].value.value, str)
    ):
        fn_copy.body = fn_copy.body[1:]
    collector = _AstSkeletonCollector()
    transformed = collector.visit(fn_copy)
    return ast.dump(transformed, include_attributes=False), collector.numbers, collector.strings


def _numeric_delta(a: float, b: float) -> float:
    if a == b:
        return 0.0
    if not (math.isfinite(a) and math.isfinite(b)):
        return float("inf")
    return round(abs(a - b), 12)


def _string_symmetric_diff_chars(a: str, b: str) -> int:
    if a == b:
        return 0
    matched = sum(
        block.size
        for block in difflib.SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks()
    )
    return (len(a) - matched) + (len(b) - matched)


def audit_meta_mutation_substantiveness(
    parent_source: str,
    candidate_source: str,
    *,
    min_numeric_delta: float = 0.08,
) -> tuple[bool, str]:
    """Structural mutation diversity gate rejecting trivial epsilon tweaks (e.g. `0.95 -> 0.97`).

    - Immediately accepts (`OK_NEW_HOOK_ADDED`) if candidate adds an optional hook
      (`select_next_repair_action`, `plan_repair_schedule`, `plan_training_recipe`) absent in parent.
    - Otherwise compares structural AST skeletons (normalizing numeric constants -> `NUM`,
      string constants -> `STR`) of the repair hooks (`build_repair_feedback`,
      `plan_repair_schedule`, `select_next_repair_action`).
    - Rejects (`E_META_TRIVIAL_EPSILON_TWEAK`) if all repair hook skeletons match AND every
      numeric constant change is `<= min_numeric_delta` AND total string symmetric diff is `< 40` chars.
    """
    try:
        parent_tree = ast.parse(parent_source, mode="exec")
        cand_tree = ast.parse(candidate_source, mode="exec")
    except SyntaxError:
        return False, "E_META_SYNTAX"

    parent_funcs: dict[str, ast.FunctionDef] = {
        stmt.name: stmt for stmt in parent_tree.body if isinstance(stmt, ast.FunctionDef)
    }
    cand_funcs: dict[str, ast.FunctionDef] = {
        stmt.name: stmt for stmt in cand_tree.body if isinstance(stmt, ast.FunctionDef)
    }

    for opt_hook in OPTIONAL_META_HOOKS:
        if opt_hook in cand_funcs and opt_hook not in parent_funcs:
            return True, "OK_NEW_HOOK_ADDED"

    max_num_delta = 0.0
    total_str_sym_diff = 0
    for hook_name in REPAIR_META_HOOKS:
        p_fn = parent_funcs.get(hook_name)
        c_fn = cand_funcs.get(hook_name)
        if (p_fn is None) != (c_fn is None):
            return True, "OK_SUBSTANTIVE_MUTATION"
        if p_fn is None or c_fn is None:
            continue
        p_skel, p_nums, p_strs = _extract_repair_hook_signature(p_fn)
        c_skel, c_nums, c_strs = _extract_repair_hook_signature(c_fn)
        if p_skel != c_skel or len(p_nums) != len(c_nums) or len(p_strs) != len(c_strs):
            return True, "OK_SUBSTANTIVE_MUTATION"
        for pn, cn in zip(p_nums, c_nums):
            delta = _numeric_delta(pn, cn)
            if delta > max_num_delta:
                max_num_delta = delta
        for ps, cs in zip(p_strs, c_strs):
            total_str_sym_diff += _string_symmetric_diff_chars(ps, cs)

    if max_num_delta <= float(min_numeric_delta) and total_str_sym_diff < 40:
        return False, "E_META_TRIVIAL_EPSILON_TWEAK"
    return True, "OK_SUBSTANTIVE_MUTATION"


class MetaProgramSandbox:
    """Deterministic locked-down executor for an AST-validated `MetaImproverProgram`."""

    def __init__(self, source: str) -> None:
        audit = validate_meta_program_ast(source)
        if not audit.ok:
            raise MetaRsiError(audit.error_code, audit.detail)
        self.audit = audit
        self.source = source
        ns: dict[str, Any] = {"__builtins__": dict(_SAFE_BUILTINS)}
        ns.update(_SAFE_MATH)
        code = compile(ast.parse(source, mode="exec"), "<meta_improver_program>", "exec")
        exec(code, ns, ns)  # noqa: S102 — strictly AST-validated zero-import zero-dunder pure sandbox
        self._ns = ns

    def has_hook(self, name: str) -> bool:
        """Return True iff the sandboxed `MetaImproverProgram` defines top-level hook `name`."""
        key = str(name)
        return key in self.audit.hooks_found and callable(self._ns.get(key))

    def propose_frontier_strategy(self, epoch_ctx: Mapping[str, Any]) -> list[dict[str, Any]]:
        res = self._ns["propose_frontier_strategy"](copy.deepcopy(dict(epoch_ctx)))
        if not isinstance(res, list) or not res:
            raise MetaRsiError("E_META_CONTRACT", "propose_frontier_strategy must return a non-empty list")
        cleaned: list[dict[str, Any]] = []
        for item in res[:128]:
            if not isinstance(item, Mapping):
                raise MetaRsiError("E_META_CONTRACT", "frontier strategy item must be a dict")
            dom = str(item.get("domain", ""))
            if dom not in ALLOWED_DOMAINS:
                raise MetaRsiError("E_META_CONTRACT", f"unknown domain `{dom}`")
            temp = float(item.get("temperature", 0.90))
            if not (0.70 <= temp <= 1.25):
                raise MetaRsiError("E_META_CONTRACT", f"temperature {temp} out of [0.70, 1.25]")
            addendum = str(item.get("addendum", ""))[:800]
            cleaned.append({"domain": dom, "addendum": addendum, "temperature": round(temp, 4)})
        return cleaned

    def build_repair_feedback(
        self, task_prompt: str, prev_code: str, compiler_error: str, turn_idx: int
    ) -> str:
        res = self._ns["build_repair_feedback"](
            str(task_prompt), str(prev_code), str(compiler_error), int(turn_idx)
        )
        if not isinstance(res, str) or not res.strip():
            raise MetaRsiError("E_META_CONTRACT", "build_repair_feedback must return a non-empty string")
        return res[:MAX_FEEDBACK_CHARS]

    def select_and_weight_sft(
        self,
        solved_rows: Sequence[Mapping[str, Any]],
        turn0_rows: Sequence[Mapping[str, Any]],
        policy_ctx: Mapping[str, Any],
    ) -> list[dict[str, Any]]:
        allowed_ids = {
            str(r.get("task_id", ""))
            for r in list(solved_rows) + list(turn0_rows)
            if r.get("task_id")
        }
        res = self._ns["select_and_weight_sft"](
            copy.deepcopy([dict(r) for r in solved_rows]),
            copy.deepcopy([dict(r) for r in turn0_rows]),
            copy.deepcopy(dict(policy_ctx)),
        )
        if not isinstance(res, list):
            raise MetaRsiError("E_META_CONTRACT", "select_and_weight_sft must return a list")
        cleaned: list[dict[str, Any]] = []
        seen: set[str] = set()
        for item in res:
            if not isinstance(item, Mapping):
                raise MetaRsiError("E_META_CONTRACT", "sft selection item must be a dict")
            tid = str(item.get("task_id", ""))
            if tid not in allowed_ids:
                raise MetaRsiError(
                    "E_META_FABRICATION",
                    f"select_and_weight_sft emitted unknown/fabricated task_id `{tid}`",
                )
            if tid in seen:
                continue
            seen.add(tid)
            w = float(item.get("sample_weight", 1.0))
            if not (0.25 <= w <= 4.0):
                raise MetaRsiError("E_META_CONTRACT", f"sample_weight {w} out of [0.25, 4.0]")
            cleaned.append(
                {
                    "task_id": tid,
                    "sample_weight": round(w, 4),
                    "priority": int(item.get("priority", 1)),
                }
            )
        return cleaned

    def select_warmstart_parent(
        self, cluster_id: int | str, lineage_ctx: Mapping[str, Any]
    ) -> str | None:
        avail = set(str(a) for a in lineage_ctx.get("available_adapters", []))
        res = self._ns["select_warmstart_parent"](cluster_id, copy.deepcopy(dict(lineage_ctx)))
        if res is None:
            return None
        s = str(res)
        if s not in avail:
            raise MetaRsiError(
                "E_META_UNKNOWN_ADAPTER",
                f"select_warmstart_parent returned unknown adapter `{s}`",
            )
        return s

    def plan_repair_schedule(
        self,
        task_prompt: str,
        prev_code: str,
        compiler_error: str,
        budget_calls: int,
        *,
        default_temps: Sequence[float] = (0.0, 0.35, 0.70),
    ) -> list[dict[str, Any]]:
        """Algorithmic repair search schedule strictly bounded by `budget_calls`.

        If the `MetaImproverProgram` defines optional 5th hook
        `plan_repair_schedule(task_prompt, prev_code, compiler_error, budget_calls)`, execute
        and validate it fail-closed (`mode in {"patch", "rewrite_from_spec"}`, `temperature`
        clamped to `[0.0, 1.15]`, length `<= budget_calls`). Otherwise synthesize the default
        incremental `"patch"` schedule calling `build_repair_feedback`.
        """
        cap = max(1, min(6, int(budget_calls)))
        fn = self._ns.get("plan_repair_schedule")
        if callable(fn):
            raw = fn(str(task_prompt), str(prev_code), str(compiler_error), cap)
            if not isinstance(raw, list) or not raw:
                raise MetaRsiError("E_META_CONTRACT", "plan_repair_schedule must return non-empty list")
            out: list[dict[str, Any]] = []
            for idx, item in enumerate(raw[:cap]):
                if not isinstance(item, dict):
                    raise MetaRsiError("E_META_CONTRACT", "plan_repair_schedule items must be dicts")
                mode = str(item.get("mode", "patch"))
                if mode not in ("patch", "rewrite_from_spec"):
                    raise MetaRsiError("E_META_CONTRACT", f"invalid repair mode `{mode}`")
                temp = float(item.get("temperature", default_temps[min(idx, len(default_temps) - 1)]))
                if not (0.0 <= temp <= 1.15):
                    raise MetaRsiError("E_META_CONTRACT", f"repair temperature {temp} out of [0.0, 1.15]")
                fb = str(item.get("feedback", "")).strip()
                if not fb:
                    fb = self.build_repair_feedback(task_prompt, prev_code, compiler_error, idx + 1)
                if len(fb) > MAX_FEEDBACK_CHARS:
                    fb = fb[:MAX_FEEDBACK_CHARS]
                out.append({"mode": mode, "temperature": round(temp, 4), "feedback": fb})
            return out

        out_def: list[dict[str, Any]] = []
        for idx in range(cap):
            t = float(default_temps[min(idx, len(default_temps) - 1)])
            fb = self.build_repair_feedback(task_prompt, prev_code, compiler_error, idx + 1)
            out_def.append({"mode": "patch", "temperature": round(t, 4), "feedback": fb})
        return out_def

    def plan_training_recipe(
        self,
        train_ctx: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Self-hosted gradient consolidation hyperparameter hook strictly bounded fail-closed.

        If `MetaImproverProgram` defines optional 6th hook `plan_training_recipe(train_ctx)`,
        execute and validate it fail-closed:
          - `learning_rate` in `[5e-5, 3e-4]`
          - `max_steps` in `[4, 16]`
          - `kl_beta` in `[0.01, 0.15]`
          - `lora_rank` pinned to `16` (`lora_alpha = 32.0`, matching rank-16 parent warm-start & daemon)
          - `grad_accum` in `{1, 2, 4}`
          - `max_epochs` in `[1.0, 4.0]`
        Otherwise fall back deterministically to the validated `train_ctx` defaults.
        """
        def _checked_int(val: Any, name: str) -> int:
            if isinstance(val, bool) or not isinstance(val, int):
                raise MetaRsiError("E_META_CONTRACT", f"{name} must be an int (not bool/float), got {val!r}")
            return val

        def _checked_num(val: Any, name: str) -> float:
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise MetaRsiError("E_META_CONTRACT", f"{name} must be numeric (not bool), got {val!r}")
            out = float(val)
            if not math.isfinite(out):
                raise MetaRsiError("E_META_CONTRACT", f"{name} must be finite, got {val!r}")
            return out

        def_lr = float(train_ctx.get("default_lr", 1.8e-4))
        def_steps = int(train_ctx.get("default_steps", 6))
        def_kl = float(train_ctx.get("default_kl_beta", 0.03))
        def_ga = int(train_ctx.get("default_grad_accum", 2))
        def_ep = float(train_ctx.get("default_max_epochs", 3.0))

        fn = self._ns.get("plan_training_recipe")
        if callable(fn):
            raw = fn(copy.deepcopy(dict(train_ctx)))
            if not isinstance(raw, Mapping):
                raise MetaRsiError("E_META_CONTRACT", "plan_training_recipe must return a dict")
            lr = _checked_num(raw.get("learning_rate", def_lr), "learning_rate")
            steps = _checked_int(raw.get("max_steps", def_steps), "max_steps")
            kl = _checked_num(raw.get("kl_beta", def_kl), "kl_beta")
            rank = _checked_int(raw.get("lora_rank", 16), "lora_rank")
            ga = _checked_int(raw.get("grad_accum", def_ga), "grad_accum")
            ep = _checked_num(raw.get("max_epochs", def_ep), "max_epochs")
            if not (5e-5 <= lr <= 3.0e-4):
                raise MetaRsiError("E_META_CONTRACT", f"learning_rate {lr} out of [5e-5, 3e-4]")
            if not (4 <= steps <= 16):
                raise MetaRsiError("E_META_CONTRACT", f"max_steps {steps} out of [4, 16]")
            if not (0.01 <= kl <= 0.15):
                raise MetaRsiError("E_META_CONTRACT", f"kl_beta {kl} out of [0.01, 0.15]")
            if rank != 16:
                raise MetaRsiError("E_META_CONTRACT", f"lora_rank {rank} must be pinned to 16 for rank-16 warm-start parity")
            if ga not in (1, 2, 4):
                raise MetaRsiError("E_META_CONTRACT", f"grad_accum {ga} not in {{1, 2, 4}}")
            if not (1.0 <= ep <= 4.0):
                raise MetaRsiError("E_META_CONTRACT", f"max_epochs {ep} out of [1.0, 4.0]")
            return {
                "learning_rate": round(lr, 8),
                "max_steps": steps,
                "kl_beta": round(kl, 6),
                "lora_rank": 16,
                "lora_alpha": 32.0,
                "grad_accum": ga,
                "max_epochs": round(ep, 4),
                "custom_recipe": True,
            }

        return {
            "learning_rate": round(max(5e-5, min(3.0e-4, def_lr)), 8),
            "max_steps": max(4, min(16, def_steps)),
            "kl_beta": round(max(0.01, min(0.15, def_kl)), 6),
            "lora_rank": 16,
            "lora_alpha": 32.0,
            "grad_accum": def_ga if def_ga in (1, 2, 4) else 2,
            "max_epochs": round(max(1.0, min(4.0, def_ep)), 4),
            "custom_recipe": False,
        }

    def select_next_repair_action(
        self,
        task_prompt: str,
        attempts_history: Sequence[Mapping[str, Any]],
        budget_left: int,
        *,
        default_temp: float = 0.65,
    ) -> dict[str, Any]:
        """Optional 7th algorithmic hook: closed-loop tree-search repair action selector.

        Passes a deep-copied sanitized `attempts_history` (each entry containing
        `turn`, `code`, `error`, `error_code`, `cases_passed`, `cases_total`, plus optional
        per-case diagnostics `case_results: list[bool]` and `failing_cases: list[{case_idx, detail}]`)
        to `select_next_repair_action(task_prompt, attempts_history, budget_left)` if defined,
        and validates the returned dict fail-closed:
          - `mode` in `ALLOWED_REPAIR_ACTION_MODES` (`E_META_INVALID_ACTION_MODE` otherwise)
          - `temperature` finite float in `[0.0, 1.15]`
          - `anchor_idx` optional int (default `-1`), validated `0 <= anchor_idx < len(attempts_history)` when `>= 0`
          - `second_anchor_idx` optional int (default `-1`), validated `0 <= second_anchor_idx < len(attempts_history)` when `>= 0`
          - `feedback` non-empty `str` (`<= MAX_FEEDBACK_CHARS`)
        Falls back deterministically to `patch_last` via `build_repair_feedback` when absent.
        """
        sanitized: list[dict[str, Any]] = []
        for idx, entry in enumerate(attempts_history):
            if not isinstance(entry, Mapping):
                raise MetaRsiError("E_META_CONTRACT", f"attempts_history[{idx}] must be a mapping")
            raw_case_results = entry.get("case_results")
            if isinstance(raw_case_results, (list, tuple)):
                sanitized_case_results = [bool(x) for x in raw_case_results[:32]]
            else:
                sanitized_case_results = []
            raw_failing_cases = entry.get("failing_cases")
            sanitized_failing_cases: list[dict[str, Any]] = []
            if isinstance(raw_failing_cases, (list, tuple)):
                for fc in raw_failing_cases:
                    if len(sanitized_failing_cases) >= 4:
                        break
                    if isinstance(fc, Mapping):
                        raw_cidx = fc.get("case_idx", 0)
                        if isinstance(raw_cidx, bool) or not isinstance(raw_cidx, int):
                            try:
                                cidx = int(raw_cidx) if not isinstance(raw_cidx, bool) else 0
                            except (TypeError, ValueError):
                                cidx = 0
                        else:
                            cidx = int(raw_cidx)
                        sanitized_failing_cases.append(
                            {
                                "case_idx": cidx,
                                "detail": str(fc.get("detail", ""))[:160],
                            }
                        )
            sanitized.append(
                {
                    "turn": int(entry.get("turn", idx)),
                    "code": str(entry.get("code", "")),
                    "error": str(entry.get("error", "")),
                    "error_code": str(entry.get("error_code", "")),
                    "cases_passed": int(entry.get("cases_passed", 0)),
                    "cases_total": int(entry.get("cases_total", 0)),
                    "case_results": sanitized_case_results,
                    "failing_cases": sanitized_failing_cases,
                }
            )
        rem_budget = max(0, int(budget_left))
        if isinstance(default_temp, bool) or not isinstance(default_temp, (int, float)):
            raise MetaRsiError("E_META_CONTRACT", f"default_temp must be numeric, got {default_temp!r}")
        def_temp_f = float(default_temp)
        if not math.isfinite(def_temp_f):
            raise MetaRsiError("E_META_CONTRACT", f"default_temp must be finite, got {default_temp!r}")

        if self.has_hook("select_next_repair_action"):
            fn = self._ns["select_next_repair_action"]
            try:
                raw = fn(str(task_prompt), copy.deepcopy(sanitized), rem_budget)
            except MetaRsiError:
                raise
            except Exception as exc:
                raise MetaRsiError(
                    "E_META_RUNTIME",
                    f"select_next_repair_action raised {type(exc).__name__}: {exc}",
                ) from exc
            if not isinstance(raw, Mapping):
                raise MetaRsiError("E_META_CONTRACT", "select_next_repair_action must return a dict")

            raw_mode = raw.get("mode")
            if not isinstance(raw_mode, str) or raw_mode not in ALLOWED_REPAIR_ACTION_MODES:
                raise MetaRsiError(
                    "E_META_INVALID_ACTION_MODE",
                    f"invalid repair action mode `{raw_mode!r}` (allowed: {sorted(ALLOWED_REPAIR_ACTION_MODES)})",
                )

            raw_temp = raw.get("temperature", def_temp_f)
            if isinstance(raw_temp, bool) or not isinstance(raw_temp, (int, float)):
                raise MetaRsiError(
                    "E_META_CONTRACT",
                    f"select_next_repair_action temperature must be numeric (not bool), got {raw_temp!r}",
                )
            temp = float(raw_temp)
            if not math.isfinite(temp) or not (0.0 <= temp <= 1.15):
                raise MetaRsiError(
                    "E_META_CONTRACT",
                    f"select_next_repair_action temperature {temp} out of [0.0, 1.15]",
                )

            raw_anchor = raw.get("anchor_idx", -1)
            if raw_anchor is None:
                anchor_idx = -1
            elif isinstance(raw_anchor, bool) or not isinstance(raw_anchor, int):
                raise MetaRsiError(
                    "E_META_CONTRACT",
                    f"select_next_repair_action anchor_idx must be an int (not bool/float), got {raw_anchor!r}",
                )
            else:
                anchor_idx = int(raw_anchor)
            if anchor_idx < -1:
                raise MetaRsiError(
                    "E_META_CONTRACT",
                    f"select_next_repair_action anchor_idx {anchor_idx} must be -1 or in [0, {len(sanitized) - 1}]",
                )
            if anchor_idx >= 0 and anchor_idx >= len(sanitized):
                raise MetaRsiError(
                    "E_META_CONTRACT",
                    f"select_next_repair_action anchor_idx {anchor_idx} out of bounds for attempts_history len {len(sanitized)}",
                )

            raw_second_anchor = raw.get("second_anchor_idx", -1)
            if raw_second_anchor is None:
                second_anchor_idx = -1
            elif isinstance(raw_second_anchor, bool) or not isinstance(raw_second_anchor, int):
                raise MetaRsiError(
                    "E_META_CONTRACT",
                    f"select_next_repair_action second_anchor_idx must be an int (not bool/float), got {raw_second_anchor!r}",
                )
            else:
                second_anchor_idx = int(raw_second_anchor)
            if second_anchor_idx < -1:
                raise MetaRsiError(
                    "E_META_CONTRACT",
                    f"select_next_repair_action second_anchor_idx {second_anchor_idx} must be -1 or in [0, {len(sanitized) - 1}]",
                )
            if second_anchor_idx >= 0 and second_anchor_idx >= len(sanitized):
                raise MetaRsiError(
                    "E_META_CONTRACT",
                    f"select_next_repair_action second_anchor_idx {second_anchor_idx} out of bounds for attempts_history len {len(sanitized)}",
                )

            raw_fb = raw.get("feedback")
            if not isinstance(raw_fb, str) or not raw_fb.strip():
                raise MetaRsiError(
                    "E_META_CONTRACT",
                    "select_next_repair_action feedback must be a non-empty string",
                )
            fb = raw_fb.strip()[:MAX_FEEDBACK_CHARS]
            return {
                "mode": raw_mode,
                "temperature": round(temp, 4),
                "anchor_idx": anchor_idx,
                "second_anchor_idx": second_anchor_idx,
                "feedback": fb,
                "custom_action": True,
            }

        if sanitized:
            last = sanitized[-1]
            prev_code = last["code"]
            compiler_error = last["error"] or last["error_code"]
            turn_idx = last["turn"] + 1
        else:
            prev_code = ""
            compiler_error = ""
            turn_idx = 1
        fb = self.build_repair_feedback(task_prompt, prev_code, compiler_error, turn_idx)
        clamped_temp = max(0.0, min(1.15, def_temp_f))
        return {
            "mode": "patch_last",
            "temperature": round(clamped_temp, 4),
            "anchor_idx": -1,
            "second_anchor_idx": -1,
            "feedback": fb[:MAX_FEEDBACK_CHARS],
            "custom_action": False,
        }

    def run_self_test_battery(self) -> dict[str, Any]:
        """Verify determinism + output contracts on synthetic DEV smoke fixtures."""
        ctx = {
            "domains": sorted(ALLOWED_DOMAINS),
            "domain_weights": {d: 1.0 for d in ALLOWED_DOMAINS},
            "attempts": 6,
            "frontier_temp": 0.90,
        }
        p1 = self.propose_frontier_strategy(ctx)
        p2 = self.propose_frontier_strategy(ctx)
        if p1 != p2:
            raise MetaRsiError("E_META_NONDETERMINISTIC", "propose_frontier_strategy is non-deterministic")

        fb1 = self.build_repair_feedback("Spec", "pub fn f() -> i64 { buf.len() as i64 }", "E_NOBLE_LEN", 1)
        fb2 = self.build_repair_feedback("Spec", "pub fn f() -> i64 { buf.len() as i64 }", "E_NOBLE_LEN", 1)
        if fb1 != fb2:
            raise MetaRsiError("E_META_NONDETERMINISTIC", "build_repair_feedback is non-deterministic")

        sched1 = self.plan_repair_schedule("Spec", "pub fn f() -> i64 { buf.len() as i64 }", "E_NOBLE_LEN", 3)
        sched2 = self.plan_repair_schedule("Spec", "pub fn f() -> i64 { buf.len() as i64 }", "E_NOBLE_LEN", 3)
        if sched1 != sched2:
            raise MetaRsiError("E_META_NONDETERMINISTIC", "plan_repair_schedule is non-deterministic")

        has_action_hook = self.has_hook("select_next_repair_action")
        smoke_action: dict[str, Any] | None = None
        if has_action_hook:
            smoke_hist_1 = [
                {
                    "turn": 0,
                    "code": "pub fn f(buf: &[u8], n: u64) -> i64 { buf.len() as i64 }",
                    "error": "E_R2N_PARSE: method `.len()` unsupported in Noble subset",
                    "error_code": "E_R2N_PARSE",
                    "cases_passed": 0,
                    "cases_total": 6,
                    "case_results": [],
                    "failing_cases": [],
                }
            ]
            self.select_next_repair_action("Spec: fold u8 buffer", smoke_hist_1, 5)
            smoke_hist_multi = [
                {
                    "turn": 0,
                    "code": "pub fn f(buf: &[u8], n: u64) -> i64 { let mut acc: u64 = 0u64; acc as i64 }",
                    "error": "E_EVAL_WRONG_RETURN: case 2 expected 19 got 17",
                    "error_code": "E_EVAL_WRONG_RETURN",
                    "cases_passed": 4,
                    "cases_total": 6,
                    "case_results": [True, True, False, False, True, True],
                    "failing_cases": [
                        {"case_idx": 2, "detail": "case 2: expected 19, got 17"},
                        {"case_idx": 3, "detail": "case 3: expected 41, got 39"},
                    ],
                },
                {
                    "turn": 1,
                    "code": "pub fn f(buf: &[u8], n: u64) -> i64 { broken syntax ",
                    "error": "E_R2N_PARSE: unexpected EOF while parsing block",
                    "error_code": "E_R2N_PARSE",
                    "cases_passed": 0,
                    "cases_total": 6,
                    "case_results": [],
                    "failing_cases": [],
                },
            ]
            act1 = self.select_next_repair_action("Spec: fold u8 buffer", smoke_hist_multi, 4)
            act2 = self.select_next_repair_action("Spec: fold u8 buffer", smoke_hist_multi, 4)
            if act1 != act2:
                raise MetaRsiError("E_META_NONDETERMINISTIC", "select_next_repair_action is non-deterministic")
            # Edge-case smoke fixtures (Stage-0 B3): cases_total == 0 (guards zero-division) and
            # deep 6-turn history with complementary case_results + budget_left == 1 (guards
            # late-turn anchor_idx / second_anchor_idx / crossover indexing bugs).
            smoke_hist_zero_cases = [
                {
                    "turn": 0,
                    "code": "",
                    "error": "E_EMPTY_CODE",
                    "error_code": "E_EMPTY_CODE",
                    "cases_passed": 0,
                    "cases_total": 0,
                    "case_results": [],
                    "failing_cases": [],
                }
            ]
            self.select_next_repair_action("Spec: empty draft edge case", smoke_hist_zero_cases, 3)
            smoke_hist_deep = []
            for t_i in range(6):
                n_pass = min(5, t_i)
                cr = [((k + t_i) % 6) < n_pass for k in range(6)]
                fc = [
                    {"case_idx": k, "detail": f"case {k}: expected 99, got {t_i}"}
                    for k, ok_c in enumerate(cr)
                    if not ok_c
                ][:4]
                smoke_hist_deep.append(
                    {
                        "turn": t_i,
                        "code": f"pub fn f(x: u64) -> u64 {{ x.wrapping_add({t_i}u64) }}",
                        "error": f"E_EVAL_WRONG_RETURN: case {t_i % 4}: expected 99, got {t_i}",
                        "error_code": "E_EVAL_WRONG_RETURN",
                        "cases_passed": n_pass,
                        "cases_total": 6,
                        "case_results": cr,
                        "failing_cases": fc,
                    }
                )
            self.select_next_repair_action("Spec: deep 6-turn history", smoke_hist_deep, 1)
            self.select_next_repair_action("Spec: fold u8 buffer", smoke_hist_multi, 1)
            smoke_action = act1

        train_ctx_smoke = {
            "default_lr": 1.8e-4,
            "default_steps": 6,
            "default_kl_beta": 0.03,
            "default_lora_rank": 16,
            "default_grad_accum": 2,
            "default_max_epochs": 3.0,
            "n_sft_rows": 8,
            "n_noble_rows": 4,
            "n_python_rows": 4,
            "candidate_generation": 3,
            "history_len": 14,
        }
        tr1 = self.plan_training_recipe(train_ctx_smoke)
        tr2 = self.plan_training_recipe(train_ctx_smoke)
        if tr1 != tr2:
            raise MetaRsiError("E_META_NONDETERMINISTIC", "plan_training_recipe is non-deterministic")
        # Also verify low-count edge case (0 SFT rows) cannot divide by zero or fail bounds
        self.plan_training_recipe({**train_ctx_smoke, "n_sft_rows": 0, "n_noble_rows": 0, "n_python_rows": 0})

        sft = self.select_and_weight_sft(
            [{"task_id": "t_rep_1", "repair_turns_used": 2}],
            [{"task_id": "t_t0_1"}],
            {"repair_diff_weight": 2.0, "turn0_weight": 1.0},
        )
        if not sft:
            raise MetaRsiError("E_META_EMPTY_SFT", "select_and_weight_sft dropped all valid rows")

        ws = self.select_warmstart_parent(
            0,
            {
                "available_adapters": ["g1_c2", "g1_c3"],
                "slot_to_adapter": {"2": "g1_c2", "3": "g1_c3"},
                "adapter_dev_gains": {"g1_c2": 0.0, "g1_c3": 3.0},
            },
        )
        return {
            "ok": True,
            "ast_nodes": self.audit.node_count,
            "source_sha256": self.audit.source_sha256,
            "smoke_plan_len": len(p1),
            "smoke_feedback_len": len(fb1),
            "smoke_schedule_len": len(sched1),
            "smoke_has_custom_schedule": callable(self._ns.get("plan_repair_schedule")),
            "smoke_has_custom_training_recipe": callable(self._ns.get("plan_training_recipe")),
            "smoke_has_custom_action_selector": has_action_hook,
            "smoke_next_repair_action": smoke_action,
            "smoke_training_recipe": tr1,
            "smoke_sft_len": len(sft),
            "smoke_warmstart": ws,
        }


@dataclass(frozen=True)
class MetaPromotionDecision:
    promote: bool
    verdict: str  # "PROMOTE_META" | "HOLD_META"
    reason: str
    wins: int
    losses: int
    p_one_sided: float
    anchor_regressions: int


def evaluate_meta_promotion_gate(
    *,
    meta_wins: int,
    meta_losses: int,
    anchor_regressions: int,
    ast_ok: bool,
    sandbox_ok: bool,
    min_net_gain: int = 2,
    max_p_one_sided: float = 0.25,
) -> MetaPromotionDecision:
    """Causal paired meta-gate: promotes `M_{t+1}` ONLY when it strictly beats `M_t`
    on matched-compute DEV-Meta repair/consolidation tasks with zero anchor regressions."""
    p1 = round(exact_one_sided_sign_p(meta_wins, meta_losses), 6)
    if not ast_ok or not sandbox_ok:
        return MetaPromotionDecision(False, "HOLD_META", "SANDBOX_OR_AST_FAIL", meta_wins, meta_losses, p1, anchor_regressions)
    if anchor_regressions > 0:
        return MetaPromotionDecision(False, "HOLD_META", "META_ANCHOR_REGRESSION", meta_wins, meta_losses, p1, anchor_regressions)
    net = int(meta_wins) - int(meta_losses)
    if net < int(min_net_gain) or meta_losses > 0 or p1 > float(max_p_one_sided):
        return MetaPromotionDecision(False, "HOLD_META", "INSUFFICIENT_META_GAIN", meta_wins, meta_losses, p1, anchor_regressions)
    return MetaPromotionDecision(True, "PROMOTE_META", "CAUSAL_META_GAIN_CONFIRMED", meta_wins, meta_losses, p1, anchor_regressions)


_PY_BLOCK_RE = re.compile(r"^[ \t]*```(?:python|py)[ \t]*\r?\n(.*?)^[ \t]*```[ \t]*$", re.S | re.M | re.I)
_RS_BLOCK_RE = re.compile(r"^[ \t]*```(?:rust|rs)[ \t]*\r?\n(.*?)^[ \t]*```[ \t]*$", re.S | re.M | re.I)
_PY_BLOCK_FALLBACK_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.S | re.I)
_RS_BLOCK_FALLBACK_RE = re.compile(r"```(?:rust|rs)\s*\n(.*?)```", re.S | re.I)


def strip_thinking_trace(raw_text: str) -> str:
    """Strip reasoning `<think>...</think>` prefix so code-block extractors read only the final answer."""
    text = raw_text or ""
    end_tag = "</think>"
    idx = text.rfind(end_tag)
    if idx >= 0:
        return text[idx + len(end_tag) :].strip()
    return text


KERNEL_OPTIMIZATION_HINTS: Mapping[str, str] = {
    "skill_router_dot": (
        "Preserve `@post ret >= -1`, exact tie-breaking (`first best cluster` when `dot >= threshold`, "
        "strictly `dot > best_score` thereafter), and bounded `for` loops. Every single-use `let` binding "
        "emits an extra NSSA statement; inline genuinely single-use intermediate bindings (without duplicating "
        "multi-use buffer loads) or simplify branch structure to strictly beat the live incumbent."
    ),
    "paired_gate": (
        "CRITICAL: `rsi_paired_gate` enforces `@ct public(out, n, ceiling_pct) secret(pairs)` (ZERO secret-dependent branches!). "
        "Gen-0 baseline is 73 NSSA statements (0 branches). Preserve all 4 `write_u64_le(out, ...)` outputs "
        "(`wins`, `losses`, `g0_pass`, `g1_pass`) and exact return value. Every single-use `let` binding emits "
        "an extra NSSA statement; inline genuinely single-use intermediate bindings (without duplicating multi-use "
        "buffer loads) while keeping 0 branches so `nssa_stmt_count` strictly drops below the incumbent."
    ),
    "q16_gemv_relu": (
        "Preserve `@post ret >= 0`, exact signed 8-bit/4-bit unpacking (`ab >= 128`, `nib >= 8`), Q16 arithmetic right shift, "
        "ReLU clamping (`if res < 0i64`), and `write_u64_le(out, (r & 3u64) << 3u64, res as u64)`. "
        "Inline genuinely single-use intermediate bindings (without duplicating multi-use buffer loads, mixing `i64`/`u64`, "
        "or using `while`/`loop`) to strictly reduce NSSA statements and branches."
    ),
    "evidence_tlv_crc": (
        "Gen-0 baseline is 75 NSSA statements (6 branches). Preserve exact TLV parsing over `0..32u64` steps, "
        "tag==255 terminator, bounds checks (`off + 2 > len`, `off + rlen > len`), `acc = acc.wrapping_mul(mul).wrapping_add(b)`, "
        "`acc & 2147483647u64`, and `-1i64` on failure. Inline genuinely single-use intermediate bindings "
        "(zero `while`/`loop`, zero `&&`/`||`, no duplicated buffer loads) so `nssa_stmt_count` strictly drops below the incumbent."
    ),
}


def build_meta_mutation_prompt(
    *,
    parent_source: str,
    dev_diagnostics: Mapping[str, Any],
    target_kernel_name: str | None = None,
    target_kernel_source: str | None = None,
    target_kernel_meta: Mapping[str, Any] | None = None,
    meta_archive_block: str = "",
) -> str:
    """Build a strictly DEV-only prompt asking `G_t` (`teacher_calls = 0`) to improve its own
    executable `MetaImproverProgram` (`M_t -> M_{t+1}`) and optionally optimize a Noble loop kernel."""
    diag_lines = [f"  - {k}: {v}" for k, v in sorted(dev_diagnostics.items())]
    archive_part = (
        "\n\n" + meta_archive_block.strip()
        if isinstance(meta_archive_block, str) and meta_archive_block.strip()
        else ""
    )
    kernel_part = ""
    if target_kernel_name and target_kernel_source:
        k_hint = KERNEL_OPTIMIZATION_HINTS.get(
            str(target_kernel_name),
            "Eliminate redundant single-use `let` bindings and simplify expressions without using `while`/`loop` or `&&`/`||`.",
        )
        inc_line = ""
        if target_kernel_meta:
            inc_line = (
                f"Current live incumbent generation={target_kernel_meta.get('generation', 0)}, "
                f"nssa_stmt_count={target_kernel_meta.get('nssa_stmt_count', '?')}, "
                f"nssa_branch_count={target_kernel_meta.get('nssa_branch_count', '?')}, "
                f"regalloc_text_len={target_kernel_meta.get('regalloc_text_len', '?')} bytes. "
                "You MUST strictly beat `nssa_stmt_count` OR `regalloc_text_len` with ZERO branch/stack regression!\n"
            )
        kernel_part = (
            f"\n\nPART 2 — Self-Hosted Noble Loop Kernel Optimization (`{target_kernel_name}`):\n"
            "ALSO emit one ```rust block with a genuinely DIFFERENT, strictly fewer-NSSA-statement (or smaller native ELF text) equivalent "
            "implementation preserving ALL `/// @pre`/`/// @post`/`/// @ct` contracts and 100% differential parity.\n"
            "CRITICAL: Identical copies of the incumbent are rejected fail-closed (`E_META_KERNEL_IDENTICAL_TO_BASELINE`). "
            + inc_line
            + "Measured Noble NSSA lowering rules:\n"
            "1. NEVER use `while` or `loop` (rejected fail-closed with `E_R2N_UNBOUNDED_LOOP_FORBIDDEN`) — bounded `for` loops ONLY!\n"
            "2. Do NOT use `&&`/`||` (short-circuit operators expand to MORE NSSA statements).\n"
            f"3. Kernel-specific contract & optimization notes: {k_hint}\n"
            f"```rust\n{target_kernel_source.strip()}\n```\n"
        )
    emit_tail = (
        "\n\nEmit your SUBSTANTIVELY IMPROVED `M_{t+1}` inside ONE ```python block (complete file with all 4 required functions "
        "plus optional `plan_repair_schedule`, `plan_training_recipe`, and `select_next_repair_action`), followed by your optimized Noble loop kernel inside ONE ```rust block."
        if kernel_part
        else "\n\nEmit your SUBSTANTIVELY IMPROVED `M_{t+1}` inside ONE ```python block (complete file with all 4 required functions "
        "plus optional `plan_repair_schedule`, `plan_training_recipe`, and `select_next_repair_action`)."
    )
    return (
        "You are performing REAL CODE-LEVEL META-RSI: improving the executable Python code of your own "
        "learning loop (`MetaImproverProgram`) based strictly on DEV-only failure diagnostics.\n\n"
        "CRITICAL REQUIREMENT: Do NOT return `M_t` unchanged (`E_META_IDENTICAL_TO_PARENT`) AND do NOT submit "
        "trivial temperature-only or numeric epsilon nudges (`<= 0.08`), which are rejected fail-closed "
        "(`E_META_TRIVIAL_EPSILON_TWEAK`)! You MUST make substantive, structural algorithmic improvements.\n\n"
        "MEASURED FORENSIC CEILING OF `M_3` (WHY PREVIOUS EPSILON CANDIDATES TIED 0W:0L):\n"
        "  1. `M_3` runs a static open-loop schedule (`plan_repair_schedule` called ONCE on `err0`) at a flat `temp=0.95` across all 6 turns.\n"
        "  2. When a later turn introduces a syntax/type regression (`E_R2N_PARSE`), `M_3` discards earlier high-`cases_passed` drafts instead of backtracking to the best attempt.\n"
        "  3. On `E_EVAL_WRONG_RETURN` near-misses (`cases_passed > 0`), `M_3` keeps rewriting at high temperature instead of isolating the exact failing input/expected/actual case and patching the best draft at low temperature.\n\n"
        "HIGHEST-IMPACT ALGORITHMIC UPGRADE: Implement the 7th hook `select_next_repair_action(task_prompt, attempts_history, budget_left)` "
        "for closed-loop tree-search repair (backtracking via `patch_best`, targeted case-debugging via `verify_and_fix_case`, "
        "multi-draft recombination via `crossover_drafts` when two partial-pass drafts cover complementary `case_results`, "
        "clean restarts via `rewrite_from_spec` when `cases_passed == 0`, and temperature annealing as `budget_left` shrinks), "
        "AND/OR structurally upgrade `build_repair_feedback` and `plan_repair_schedule` targeting real Noble v3 compiler/verifier traps:\n"
        "  - `E_TYPE_MISMATCH` / `i64` vs `u64` mixing -> explicit `as u64` / `as i64`, suffixed literals (`0u64`, `1i64`)\n"
        "  - Signed shift `i64 >> k` forbidden -> cast to `u64` first + sign-extend mask (`0xFFFF_0000_0000_0000u64`)\n"
        "  - Hallucinated `.wrapping_xor`/`.wrapping_and`/`.wrapping_or` -> use `^`, `&`, `|`\n"
        "  - Uninitialized `let x: u64;` or `match` or `/` or `%` -> always initialize `let`, use `if`/`else` & masks\n"
        "  - Buffer helper errors -> `read_u16_be(buf, off)`, `read_u64_le(buf, off)`, `write_u64_le(buf, off, val)` with masked u64 offset\n"
        "  - `E_EVAL_WRONG_RETURN` -> isolate the exact failing input/expected/actual case, inspect bit-order (LE vs BE), accumulator init, final `return rc;`, and anchor on the highest-`cases_passed` draft\n"
        "  - Turn-aware escalation (`turn_idx >= 2`): explicitly instruct the model to rewrite from scratch following the exact `@pre`/`@ct` signature.\n\n"
        "Strict Sandbox Constraints (fail-closed AST validator):\n"
        "- Pure Python ONLY: ZERO `import` statements, ZERO `while` loops (bounded `for` loops only), "
        "ZERO `try`/`except`, ZERO `class`, ZERO dunder attributes (`__*`), ZERO I/O/eval/exec.\n"
        "- Available safe helpers: `clamp(x, lo, hi)`, `floor`, `ceil`, `sqrt`, `log`, `exp`, plus basic builtins.\n"
        "- MUST define all 4 top-level functions with exact arities (and MAY define optional 5th, 6th & 7th algorithmic hooks):\n"
        "  1. `propose_frontier_strategy(epoch_ctx)` -> list of `{domain, addendum, temperature}`\n"
        "  2. `build_repair_feedback(task_prompt, prev_code, compiler_error, turn_idx)` -> non-empty str\n"
        "  3. `select_and_weight_sft(solved_rows, turn0_rows, policy_ctx)` -> list of `{task_id, sample_weight, priority}` (strict subset of input task_ids, weight in [0.25, 4.0])\n"
        "  4. `select_warmstart_parent(cluster_id, lineage_ctx)` -> adapter_name in `available_adapters` or None\n"
        "  5. OPTIONAL ALGORITHMIC LEVER: `plan_repair_schedule(task_prompt, prev_code, compiler_error, budget_calls)` -> "
        "list of up to `budget_calls` dicts `{mode: 'patch' | 'rewrite_from_spec', temperature: float in [0.0, 1.15], feedback: str}`.\n"
        "  6. OPTIONAL TRAINING-RECIPE LEVER: `plan_training_recipe(train_ctx)` -> dict `{learning_rate in [5e-5, 3e-4], "
        "max_steps in [4, 16], kl_beta in [0.01, 0.15], lora_rank: 16, grad_accum in {1, 2, 4}, max_epochs in [1.0, 4.0]}` "
        "adapting consolidation hyperparameters to `n_sft_rows` (typically 6–24 rows per epoch!), `n_noble_rows`, `n_python_rows`, "
        "and `candidate_generation` (note: proven convergence on 6–24 rows uses lr ~ 1.8e-4..2.4e-4, max_steps 7–10, max_epochs 3.0, grad_accum 2, kl_beta 0.03–0.05)!\n"
        "  7. OPTIONAL CLOSED-LOOP TREE-SEARCH LEVER: `select_next_repair_action(task_prompt, attempts_history, budget_left)` -> "
        "dict `{mode: 'patch_last' | 'patch_best' | 'rewrite_from_spec' | 'verify_and_fix_case' | 'crossover_drafts', "
        "temperature: float in [0.0, 1.15], anchor_idx: int, second_anchor_idx: int (optional, default -1), feedback: str}`. "
        "Each element of `attempts_history` is `{turn: int, code: str, error: str, error_code: str, "
        "cases_passed: int, cases_total: int, case_results: list[bool], failing_cases: list[{case_idx: int, detail: str}]}`; "
        "`anchor_idx` and `second_anchor_idx` may each be `-1` (mode default) or an explicit `0 <= idx < len(attempts_history)`. "
        "Use `crossover_drafts` with `anchor_idx` + `second_anchor_idx` when two partial-pass drafts exhibit complementary `case_results` "
        "(e.g. draft A passes cases where draft B fails and vice versa) to recombine their passing logic at low temperature (`0.15–0.45`), "
        "`patch_best` when a recent turn regressed (`cases_passed` dropped), "
        "`verify_and_fix_case` at low temperature (`0.0–0.45`) on `E_EVAL_WRONG_RETURN` near-misses using `failing_cases` to isolate the exact failing input/expected/actual case, "
        "`patch_last` at low temperature (`0.20–0.45`) on first-turn static/compile errors (`E_R2N_*`, `E_TYPE_*`) to fix syntax/types without discarding sound logic, "
        "and high-diversity `rewrite_from_spec` (`0.85–1.05`) ONLY after repeated stuck turns at `0` cases passed!\n\n"
        "Prior Epoch DEV-Only Failure Diagnostics:\n"
        + "\n".join(diag_lines)
        + archive_part
        + "\n\nCurrent Parent `MetaImproverProgram` (`M_t`):\n```python\n"
        + parent_source.strip()
        + "\n```"
        + kernel_part
        + emit_tail
    )


def _format_fenced_nssa_block(ir_text: str, max_block_chars: int) -> str:
    """Format a fenced ```nssa``` block strictly bounded to `<= max_block_chars` chars."""
    prefix = "```nssa\n"
    suffix = "\n```"
    trunc_marker = "\n; ... (truncated)"
    body_budget = max(1, int(max_block_chars) - len(prefix) - len(suffix))
    cleaned = ir_text.strip()
    if len(cleaned) > body_budget:
        if body_budget > len(trunc_marker):
            cleaned = cleaned[: body_budget - len(trunc_marker)].rstrip() + trunc_marker
        else:
            cleaned = cleaned[:body_budget]
    return f"{prefix}{cleaned}{suffix}"


def build_kernel_repair_prompt(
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
    """Build a verifier-guided Noble v3 loop kernel repair prompt from a live `rsi-noble-ca evolve-kernel` rejection."""
    prev_block = ""
    if prev_candidate_source and prev_candidate_source.strip():
        prev_block = (
            f"\nYour previous candidate (turn {int(turn_idx) - 1}):\n```rust\n"
            f"{prev_candidate_source.strip()}\n```\n"
        )
    k_hint = KERNEL_OPTIMIZATION_HINTS.get(
        str(target_kernel_name),
        "Inline redundant single-use `let` temporaries without introducing `while`/`loop` or `&&`/`||`.",
    )
    inc_line = ""
    if incumbent_meta and int(incumbent_meta.get("generation", 0)) > 0:
        inc_line = (
            f"Live incumbent is ALREADY Gen-{incumbent_meta['generation']} "
            f"(nssa_stmt_count={incumbent_meta.get('nssa_stmt_count')}, "
            f"nssa_branch_count={incumbent_meta.get('nssa_branch_count')}, "
            f"regalloc_text_len={incumbent_meta.get('regalloc_text_len')} bytes). "
            "You MUST strictly beat this incumbent (`nssa_stmt_count` OR `regalloc_text_len`) with zero branch/stack regression!\n"
        )

    nssa_block = ""
    stats_items = (
        [f"{k}={v}" for k, v in sorted(nssa_ir_stats.items()) if v is not None]
        if isinstance(nssa_ir_stats, Mapping)
        else []
    )
    stats_suffix = f" ({', '.join(stats_items)})" if stats_items else ""
    if incumbent_nssa_ir and incumbent_nssa_ir.strip():
        nssa_block += (
            f"\nExact lowered NSSA IR of the current incumbent kernel{stats_suffix} "
            "(inspect redundant `%tmp = copy ...` and dead statements to eliminate):\n"
            + _format_fenced_nssa_block(incumbent_nssa_ir, 2400)
            + "\n"
        )
    elif stats_suffix:
        nssa_block += f"\nLowered NSSA IR stats{stats_suffix}.\n"
    if candidate_nssa_ir and candidate_nssa_ir.strip():
        nssa_block += (
            "\nLowered `.nssa` IR of your previous candidate "
            "(eliminate redundant `%tmp = copy ...` bindings and dead statements while preserving exact semantics):\n"
            + _format_fenced_nssa_block(candidate_nssa_ir, 1800)
            + "\n"
        )

    return (
        f"You are performing REAL SELF-HOSTED NOBLE LOOP KERNEL EVOLUTION on `{target_kernel_name}` "
        f"(repair turn {int(turn_idx)}).\n"
        "Your candidate MUST be admitted by `rsi-noble-ca evolve-kernel`: 100% bit-exact differential "
        "CPU parity on native x86-64 ELF64, all `/// @pre`/`/// @post`/`/// @ct` contracts formally verified, "
        "ZERO `while`/`loop` constructs, ZERO `&&`/`||`, and STRICTLY FEWER NSSA statements (or smaller ELF text) "
        "with <= branches and <= static stack than incumbent.\n"
        + inc_line
        + f"Kernel optimization guidance: {k_hint}\n\n"
        f"Live verifier rejection from `rsi-noble-ca evolve-kernel`:\n{evolve_verdict[:600]}\n"
        + prev_block
        + nssa_block
        + "\nCurrent incumbent kernel to strictly dominate:\n```rust\n"
        + baseline_source.strip()
        + "\n```\n\n"
        "Fix the exact rejection cause above without changing the function signature or `/// @pre`/`/// @post`/`/// @ct` contracts. "
        "Emit ONLY the complete corrected Noble Rust-subset function inside ONE ```rust block."
    )


def select_best_meta_candidate(
    candidate_scores: Sequence[Mapping[str, Any]],
) -> int | None:
    """Deterministically pick the best candidate index from DEV-Meta-Screen results.

    Ranking priority (strictly higher is better):
      1. Zero-loss flag (`losses == 0`)
      2. Net gain (`wins - losses`)
      3. Raw wins (`wins`)
      4. Fewer losses (`-losses`)
      5. Lowest candidate index (deterministic tie-break)
    """
    if not candidate_scores:
        return None
    best = max(
        candidate_scores,
        key=lambda row: (
            1 if int(row.get("losses", 0)) == 0 else 0,
            int(row.get("wins", 0)) - int(row.get("losses", 0)),
            int(row.get("wins", 0)),
            -int(row.get("losses", 0)),
            -int(row.get("candidate_idx", 0)),
        ),
    )
    return int(best["candidate_idx"])


def parse_meta_mutation_proposal(raw_text: str) -> tuple[str | None, str | None]:
    """Extract candidate `(meta_python_source, optional_kernel_rust_source)` from `G_t`'s output.

    Strips any `<think>...</think>` trace first and uses line-anchored closing fences so inline
    triple backticks inside Python string literals never truncate the extracted program.
    """
    cleaned = strip_thinking_trace(raw_text)
    py_matches = list(_PY_BLOCK_RE.finditer(cleaned))
    if not py_matches:
        py_matches = list(_PY_BLOCK_FALLBACK_RE.finditer(cleaned))
    rs_matches = list(_RS_BLOCK_RE.finditer(cleaned))
    if not rs_matches:
        rs_matches = list(_RS_BLOCK_FALLBACK_RE.finditer(cleaned))
    py_src = py_matches[-1].group(1).strip() if py_matches else None
    rs_src = rs_matches[-1].group(1).strip() if rs_matches else None
    return py_src, rs_src

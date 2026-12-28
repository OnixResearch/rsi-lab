"""Real Code-Level Open-Ended Meta-RSI Core (`M_0 -> M_1 -> M_2 -> ... -> M_t`).

Pure functional core (zero GPU/network/file-I/O dependencies) implementing:
  - AI-authored, AST-sandboxed executable `MetaImproverProgram` defining 4 real hooks
    that directly govern how the RSI loop discovers, repairs, curates, and transfers skills:
      1. `propose_frontier_strategy(epoch_ctx)`
      2. `build_repair_feedback(task_prompt, prev_code, compiler_error, turn_idx)`
      3. `select_and_weight_sft(solved_rows, turn0_rows, policy_ctx)`
      4. `select_warmstart_parent(cluster_id, lineage_ctx)`
  - Fail-closed AST security validator (zero imports, zero `while` loops, zero dunder access,
    zero I/O or reflection builtins, bounded AST size, anti-fabrication output invariants).
  - Causal Meta-Promotion Gate (`M_candidate` vs `M_parent` on matched-compute disjoint DEV-Meta
    tasks with exact paired sign testing and zero anchor regression).
  - Autonomous prompt builder & parser letting `G_t` mutate its own `MetaImproverProgram`
    AND optimize its own native Noble loop kernels (`rsi-noble-ca evolve-kernel`).
"""

from __future__ import annotations

import ast
import copy
from dataclasses import dataclass
import hashlib
import math
import re
from typing import Any, Mapping, Sequence


META_PROGRAM_SCHEMA = "rsi-lab.meta-improver-program.v1"
MAX_META_SOURCE_BYTES = 16_384
MAX_META_AST_NODES = 1_600
MAX_FEEDBACK_CHARS = 4_000
REQUIRED_META_HOOKS: Mapping[str, int] = {
    "propose_frontier_strategy": 1,
    "build_repair_feedback": 4,
    "select_and_weight_sft": 3,
    "select_warmstart_parent": 2,
}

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

    return MetaAstAudit(True, "OK", "AST validated", len(nodes), digest, tuple(sorted(hooks_found.keys())))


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
) -> str:
    """Build a strictly DEV-only prompt asking `G_t` (`teacher_calls = 0`) to improve its own
    executable `MetaImproverProgram` (`M_t -> M_{t+1}`) and optionally optimize a Noble loop kernel."""
    diag_lines = [f"  - {k}: {v}" for k, v in sorted(dev_diagnostics.items())]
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
        "plus optional `plan_repair_schedule` and `plan_training_recipe`), followed by your optimized Noble loop kernel inside ONE ```rust block."
        if kernel_part
        else "\n\nEmit your SUBSTANTIVELY IMPROVED `M_{t+1}` inside ONE ```python block (complete file with all 4 required functions "
        "plus optional `plan_repair_schedule` and `plan_training_recipe`)."
    )
    return (
        "You are performing REAL CODE-LEVEL META-RSI: improving the executable Python code of your own "
        "learning loop (`MetaImproverProgram`) based strictly on DEV-only failure diagnostics.\n\n"
        "CRITICAL REQUIREMENT: Do NOT return `M_t` unchanged — identical programs are rejected fail-closed "
        "(`E_META_IDENTICAL_TO_PARENT`). You MUST make substantive, concrete algorithmic improvements to "
        "`build_repair_feedback` and `plan_repair_schedule` (and optionally `propose_frontier_strategy`, `select_and_weight_sft`, "
        "`select_warmstart_parent`, `plan_training_recipe`) targeting real Noble v3 compiler/verifier traps:\n"
        "  - `E_TYPE_MISMATCH` / `i64` vs `u64` mixing -> explicit `as u64` / `as i64`, suffixed literals (`0u64`, `1i64`)\n"
        "  - Signed shift `i64 >> k` forbidden -> cast to `u64` first + sign-extend mask (`0xFFFF_0000_0000_0000u64`)\n"
        "  - Hallucinated `.wrapping_xor`/`.wrapping_and`/`.wrapping_or` -> use `^`, `&`, `|`\n"
        "  - Uninitialized `let x: u64;` or `match` or `/` or `%` -> always initialize `let`, use `if`/`else` & masks\n"
        "  - Buffer helper errors -> `read_u16_be(buf, off)`, `read_u64_le(buf, off)`, `write_u64_le(buf, off, val)` with masked u64 offset\n"
        "  - `E_EVAL_WRONG_RETURN` -> inspect bit-order (LE vs BE), accumulator init, final `return rc;`, and public examples\n"
        "  - Turn-aware escalation (`turn_idx >= 2`): explicitly instruct the model to rewrite from scratch following the exact `@pre`/`@ct` signature.\n\n"
        "Strict Sandbox Constraints (fail-closed AST validator):\n"
        "- Pure Python ONLY: ZERO `import` statements, ZERO `while` loops (bounded `for` loops only), "
        "ZERO `try`/`except`, ZERO `class`, ZERO dunder attributes (`__*`), ZERO I/O/eval/exec.\n"
        "- Available safe helpers: `clamp(x, lo, hi)`, `floor`, `ceil`, `sqrt`, `log`, `exp`, plus basic builtins.\n"
        "- MUST define all 4 top-level functions with exact arities (and MAY define optional 5th & 6th algorithmic hooks):\n"
        "  1. `propose_frontier_strategy(epoch_ctx)` -> list of `{domain, addendum, temperature}`\n"
        "  2. `build_repair_feedback(task_prompt, prev_code, compiler_error, turn_idx)` -> non-empty str\n"
        "  3. `select_and_weight_sft(solved_rows, turn0_rows, policy_ctx)` -> list of `{task_id, sample_weight, priority}` (strict subset of input task_ids, weight in [0.25, 4.0])\n"
        "  4. `select_warmstart_parent(cluster_id, lineage_ctx)` -> adapter_name in `available_adapters` or None\n"
        "  5. OPTIONAL ALGORITHMIC LEVER: `plan_repair_schedule(task_prompt, prev_code, compiler_error, budget_calls)` -> "
        "list of up to `budget_calls` dicts `{mode: 'patch' | 'rewrite_from_spec', temperature: float in [0.0, 1.15], feedback: str}`.\n"
        "  6. OPTIONAL TRAINING-RECIPE LEVER: `plan_training_recipe(train_ctx)` -> dict `{learning_rate in [5e-5, 3e-4], "
        "max_steps in [4, 16], kl_beta in [0.01, 0.15], lora_rank: 16, grad_accum in {1, 2, 4}, max_epochs in [1.0, 4.0]}` "
        "adapting consolidation hyperparameters to `n_sft_rows` (typically 6–24 rows per epoch!), `n_noble_rows`, `n_python_rows`, "
        "and `candidate_generation` (note: proven convergence on 6–24 rows uses lr ~ 1.8e-4..2.4e-4, max_steps 7–10, max_epochs 3.0, grad_accum 2, kl_beta 0.03–0.05)!\n\n"
        "Prior Epoch DEV-Only Failure Diagnostics:\n"
        + "\n".join(diag_lines)
        + "\n\nCurrent Parent `MetaImproverProgram` (`M_t`):\n```python\n"
        + parent_source.strip()
        + "\n```"
        + kernel_part
        + emit_tail
    )


def build_kernel_repair_prompt(
    *,
    target_kernel_name: str,
    baseline_source: str,
    prev_candidate_source: str | None,
    evolve_verdict: str,
    turn_idx: int,
    incumbent_meta: Mapping[str, Any] | None = None,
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

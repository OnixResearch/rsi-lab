#!/usr/bin/env python3
"""Wave K4-CompilerLib-RSI: Counterexample-Guided Verified Multi-Generation
`noble-ssa/0` Rewrite-Library RSI via Compiled Rust `compiler-lab` Cranelift JIT `-O3`.

Root-cause upgrades over Wave K3 (`HOLD_INVESTIGATE`):
  1. Verifier-Feedback Counterexample Loop: captures exact failing 64-bit counterexamples
     `(env, lhs_val, rhs_val)` on `E_RULE_UNSOUND` and runs a fixed `1` concise repair turn,
     charged 100% identically across `L1`, `L2_recursive`, `L1_union_fresh_B`,
     `L2_placebo_parent`, and `L_flat` (enforced fail-closed by `E_BUDGET_MISMATCH`).
  2. Strengthened 6-Family Compositional Cranelift-`-O3`-Blind Benchmark:
     replaces K3's `k3_mba_2or_mux` Hop-1 regression trap (`0.698x`) with
     `k4_mba_2or_mulcomp` (`1.387x -> 3.858x`); Stage 1a proves `Oracle_Hop1 > 1.00x`
     and `0.0%` solve rate on ALL 6/6 families, `Oracle_Full >= 2.50x` (`~3.00x`,
     `100%` solved `>= 1.50x`), Hop-2 strictly > Hop-1 on ALL 6/6 families, and
     `K_enum = 1.000x` (`0.0%` solved).
  3. Strict Instrument Hygiene (`AGENTS.md §7.2`): unified `K4_UNIFIED_MAX_TOKENS = 2048`
     across ALL stages/turns, concise `<= 2` `// CHECK` lines, explicit `stop=["END_RULES"]`,
     `return_token_ids=True`, `enable_thinking=False`, `trunc <= 5%` on EVERY slice,
     `0` raw think token IDs (`12`/`13`), and `>= 90%` distinctness.
  4. Fresh-Process SHA-256 Reload (`G0 -> G1 -> G2`) + Blind Single-Use `environment-lab`
     Lockbox Replication Hook.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Mapping, Sequence
import urllib.request

_THIS_DIR = Path(__file__).resolve().parent
for _p in (str(_THIS_DIR), str(_THIS_DIR / "lab_bridges")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import compiler_lab_bridge as clb  # noqa: E402
import readiness_gate as rg  # noqa: E402

PARENT_ENDPOINT = "http://192.0.2.10:8101/v1"
K4_UNIFIED_MAX_TOKENS = 2048
K4_STOP_SEQUENCES: tuple[str, ...] = ("END_RULES",)
K4_THINK_OPEN_ID = 12
K4_THINK_CLOSE_ID = 13
MASK64 = (1 << 64) - 1
SIGN64 = 1 << 63

K4_FAMILIES: tuple[str, ...] = (
    "k4_mba_2or_mulcomp",
    "k4_mba_or2_mulnot",
    "k4_mba_sub_succ",
    "k4_mba_sub2_pred",
    "k4_demorgan_to_2or",
    "k4_mba_disj_xor",
)

BIN_OPS = frozenset({"add", "sub", "mul", "and", "or", "xor", "shl", "lshr"})
UN_OPS = frozenset({"not", "neg"})


class K4Error(RuntimeError):
    def __init__(
        self,
        code: str,
        message: str,
        *,
        counterexample: dict[str, Any] | None = None,
    ) -> None:
        self.code = code
        self.counterexample = counterexample
        super().__init__(f"[{code}] {message}")


def _to_u64(x: int) -> int:
    return x & MASK64


def _to_i64(x: int) -> int:
    u = x & MASK64
    return u - (1 << 64) if (u & SIGN64) else u


# ---------------------------------------------------------------------------
# BitVec64 Expression AST
# ---------------------------------------------------------------------------

Expr = tuple[Any, ...]


def var(name: str) -> Expr:
    return ("var", name)


def const(v: int) -> Expr:
    return ("const", _to_i64(int(v)))


def un(op: str, a: Expr) -> Expr:
    return ("un", op, a)


def bn_op(op: str, a: Expr, b: Expr) -> Expr:
    return ("bin", op, a, b)


def expr_size(e: Expr) -> int:
    k = e[0]
    if k in ("var", "const"):
        return 1
    if k == "un":
        return 1 + expr_size(e[2])
    return 1 + expr_size(e[2]) + expr_size(e[3])


def expr_vars(e: Expr) -> set[str]:
    k = e[0]
    if k == "var":
        return {e[1]}
    if k == "const":
        return set()
    if k == "un":
        return expr_vars(e[2])
    return expr_vars(e[2]) | expr_vars(e[3])


def eval_expr(e: Expr, env: Mapping[str, int]) -> int:
    k = e[0]
    if k == "var":
        return _to_i64(env[e[1]])
    if k == "const":
        return e[1]
    if k == "un":
        a = eval_expr(e[2], env)
        if e[1] == "not":
            return _to_i64(~_to_u64(a))
        if e[1] == "neg":
            return _to_i64(-_to_u64(a))
        raise K4Error("E_RULE_PARSE", f"Unknown unary op {e[1]}")
    a = _to_u64(eval_expr(e[2], env))
    b = _to_u64(eval_expr(e[3], env))
    op = e[1]
    if op == "add":
        return _to_i64(a + b)
    if op == "sub":
        return _to_i64(a - b)
    if op == "mul":
        return _to_i64(a * b)
    if op == "and":
        return _to_i64(a & b)
    if op == "or":
        return _to_i64(a | b)
    if op == "xor":
        return _to_i64(a ^ b)
    if op == "shl":
        return _to_i64(a << (b & 63))
    if op == "lshr":
        return _to_i64(a >> (b & 63))
    raise K4Error("E_RULE_PARSE", f"Unknown binary op {op}")


def expr_to_sexpr(e: Expr) -> str:
    k = e[0]
    if k == "var":
        return e[1]
    if k == "const":
        return str(e[1])
    if k == "un":
        return f"({e[1]} {expr_to_sexpr(e[2])})"
    return f"({e[1]} {expr_to_sexpr(e[2])} {expr_to_sexpr(e[3])})"


_RE_TOK = re.compile(r"\(|\)|\$[a-z][a-z0-9_]*|-?\d+|[a-z][a-z0-9_]*")


def parse_sexpr(text: str) -> Expr:
    toks = _RE_TOK.findall(text.strip())
    if not toks:
        raise K4Error("E_RULE_PARSE", f"Empty S-expression: {text!r}")
    pos = 0

    def _p() -> Expr:
        nonlocal pos
        if pos >= len(toks):
            raise K4Error("E_RULE_PARSE", "Unexpected EOF in S-expression")
        t = toks[pos]
        if t == "(":
            pos += 1
            if pos >= len(toks):
                raise K4Error("E_RULE_PARSE", "Missing operator after '('")
            op = toks[pos]
            pos += 1
            if op in UN_OPS:
                a = _p()
                if pos >= len(toks) or toks[pos] != ")":
                    raise K4Error("E_RULE_PARSE", f"Missing ')' for unary {op}")
                pos += 1
                return un(op, a)
            if op in BIN_OPS:
                a = _p()
                b = _p()
                if pos >= len(toks) or toks[pos] != ")":
                    raise K4Error("E_RULE_PARSE", f"Missing ')' for binary {op}")
                pos += 1
                return bn_op(op, a, b)
            raise K4Error("E_RULE_PARSE", f"Unknown operator {op!r}")
        if t == ")":
            raise K4Error("E_RULE_PARSE", "Unexpected ')'")
        pos += 1
        if t.startswith("$"):
            return var(t)
        if re.fullmatch(r"-?\d+", t):
            return const(int(t))
        if re.fullmatch(r"[a-z][a-z0-9_]*", t):
            return var("$" + t)
        raise K4Error("E_RULE_PARSE", f"Invalid atom {t!r}")

    expr = _p()
    if pos != len(toks):
        raise K4Error("E_RULE_PARSE", f"Trailing tokens: {toks[pos:]}")
    return expr


def expr_to_noble_ssa(fn_name: str, params: Sequence[str], e: Expr) -> str:
    """Lower BitVec64 AST cleanly to valid `noble-ssa/0` with simple local CSE."""
    lines: list[str] = []
    memo: dict[Expr, str] = {}
    counter = 0

    def emit(node: Expr) -> str:
        nonlocal counter
        k = node[0]
        if k == "var":
            return f"%{node[1].lstrip('$')}"
        if k == "const":
            return str(node[1])
        if node in memo:
            return memo[node]
        if k == "un":
            a = emit(node[2])
            r = f"%t{counter}"
            counter += 1
            lines.append(f"  {r} = i64.{node[1]} {a}")
            memo[node] = r
            return r
        a = emit(node[2])
        b = emit(node[3])
        r = f"%t{counter}"
        counter += 1
        lines.append(f"  {r} = i64.{node[1]} {a}, {b}")
        memo[node] = r
        return r

    res_reg = emit(e)
    p_str = ", ".join(f"%{p}: i64" for p in params)
    body = "\n".join(lines)
    if body:
        return f"fn {fn_name}({p_str}) -> i64 {{\n{body}\n  ret {res_reg}\n}}\n"
    return f"fn {fn_name}({p_str}) -> i64 {{\n  ret {res_reg}\n}}\n"


# ---------------------------------------------------------------------------
# Pattern Matching, Term Rewriting, & 256-Vector Soundness Verifier with
# Structured 64-Bit Counterexample Capture
# ---------------------------------------------------------------------------

def _match_pat(pat: Expr, target: Expr, subst: dict[str, Expr]) -> bool:
    pk = pat[0]
    if pk == "var":
        name = pat[1]
        if name in subst:
            return subst[name] == target
        subst[name] = target
        return True
    if pk == "const":
        return target[0] == "const" and target[1] == pat[1]
    if target[0] != pk or target[1] != pat[1]:
        return False
    if pk == "un":
        return _match_pat(pat[2], target[2], subst)
    s_copy = dict(subst)
    if _match_pat(pat[2], target[2], s_copy) and _match_pat(pat[3], target[3], s_copy):
        subst.update(s_copy)
        return True
    if pat[1] in ("add", "mul", "and", "or", "xor"):
        s_swap = dict(subst)
        if _match_pat(pat[2], target[3], s_swap) and _match_pat(pat[3], target[2], s_swap):
            subst.update(s_swap)
            return True
    return False


def _apply_subst(expr: Expr, subst: Mapping[str, Expr]) -> Expr:
    k = expr[0]
    if k == "var":
        return subst[expr[1]]
    if k == "const":
        return expr
    if k == "un":
        return un(expr[1], _apply_subst(expr[2], subst))
    return bn_op(expr[1], _apply_subst(expr[2], subst), _apply_subst(expr[3], subst))


@dataclass(frozen=True)
class RewriteRule:
    rule_id: str
    lhs_str: str
    rhs_str: str
    lhs: Expr
    rhs: Expr
    origin: str = "learned"


@dataclass(frozen=True)
class RuleFailure:
    code: str
    lhs_str: str
    rhs_str: str
    detail: str
    counterexample: dict[str, Any] | None = None


def canonicalize_rule(lhs: Expr, rhs: Expr) -> tuple[str, str]:
    """Alpha-normalize pattern variable names ($v0, $v1, ...) for exact rule deduplication."""
    vmap: dict[str, str] = {}

    def _norm(e: Expr) -> Expr:
        k = e[0]
        if k == "var":
            if e[1] not in vmap:
                vmap[e[1]] = f"$v{len(vmap)}"
            return var(vmap[e[1]])
        if k == "const":
            return e
        if k == "un":
            return un(e[1], _norm(e[2]))
        return bn_op(e[1], _norm(e[2]), _norm(e[3]))

    nl = _norm(lhs)
    nr = _norm(rhs)
    return expr_to_sexpr(nl), expr_to_sexpr(nr)


_BOUNDARY_VALS = (
    0, 1, -1, 2, -2, 3, 7, 15, 63, 64, 127, -128,
    (1 << 63) - 1, -(1 << 63), _to_i64(0x5555555555555555), _to_i64(0xAAAAAAAAAAAAAAAA),
    _to_i64(0x0F0F0F0F0F0F0F0F), _to_i64(0xFFFFFFFF00000000), _to_i64(0x00000000FFFFFFFF),
)


def verify_and_build_rule(
    lhs_str: str,
    rhs_str: str,
    *,
    rule_id: str,
    origin: str = "learned",
    allow_equal_size: bool = False,
) -> RewriteRule:
    """Strictly verify BitVec64 rule equivalence on 256 boundary + random vectors + strict size shrink.

    On `E_RULE_UNSOUND`, attaches exact 64-bit counterexample `(env, lhs_val, rhs_val)`.
    """
    lhs = parse_sexpr(lhs_str)
    rhs = parse_sexpr(rhs_str)
    l_vars = expr_vars(lhs)
    r_vars = expr_vars(rhs)
    if not r_vars.issubset(l_vars):
        raise K4Error("E_RULE_FREE_VAR", f"RHS introduces unbound vars {sorted(r_vars - l_vars)}")
    if expr_size(lhs) > 25:
        raise K4Error("E_RULE_TOO_LARGE", f"LHS size {expr_size(lhs)} > 25")

    vs = sorted(l_vars)
    rng = random.Random(int(hashlib.sha256(f"{lhs_str}->{rhs_str}".encode()).hexdigest()[:8], 16))
    for i in range(256):
        if i < len(_BOUNDARY_VALS):
            env = {v: _BOUNDARY_VALS[(i + j * 3) % len(_BOUNDARY_VALS)] for j, v in enumerate(vs)}
        elif i < 64:
            env = {v: rng.choice(_BOUNDARY_VALS) for v in vs}
        else:
            env = {v: _to_i64(rng.getrandbits(64)) for v in vs}
        lv = eval_expr(lhs, env)
        rv = eval_expr(rhs, env)
        if lv != rv:
            cex = {
                "vector_index": i,
                "env": dict(env),
                "lhs_val": lv,
                "rhs_val": rv,
                "lhs_str": lhs_str,
                "rhs_str": rhs_str,
            }
            raise K4Error(
                "E_RULE_UNSOUND",
                f"Counterexample at vec {i}: env={env} LHS={lv} != RHS={rv}",
                counterexample=cex,
            )

    if lhs == rhs:
        raise K4Error("E_RULE_NO_SHRINK", "LHS and RHS are identical")
    if not allow_equal_size and expr_size(rhs) >= expr_size(lhs):
        raise K4Error("E_RULE_NO_SHRINK", f"RHS size {expr_size(rhs)} >= LHS size {expr_size(lhs)}")

    cl, cr = canonicalize_rule(lhs, rhs)
    return RewriteRule(rule_id=rule_id, lhs_str=cl, rhs_str=cr, lhs=parse_sexpr(cl), rhs=parse_sexpr(cr), origin=origin)


def format_counterexample_feedback(
    failures: Sequence[RuleFailure],
    verified_so_far: Sequence[RewriteRule],
    *,
    max_items: int = 3,
) -> str:
    """Format concise, verifier-only feedback for Turn-2 repair/refinement."""
    unsound = [f for f in failures if f.code == "E_RULE_UNSOUND" and f.counterexample is not None]
    other = [f for f in failures if f.code != "E_RULE_UNSOUND"]
    lines: list[str] = []

    if unsound:
        lines.append("Verifier rejected unsound BitVec64 rule(s) with exact 64-bit counterexamples:")
        for f in unsound[:max_items]:
            cex = f.counterexample or {}
            env_s = ", ".join(f"{k}={v}" for k, v in sorted((cex.get("env") or {}).items()))
            lines.append(
                f"- UNSOUND: `{f.lhs_str} -> {f.rhs_str}` failed at ({env_s}): "
                f"LHS={cex.get('lhs_val')} != RHS={cex.get('rhs_val')}"
            )
        lines.append(
            "Repair the unsound rule(s) above (or replace with valid recurring identities from the function) "
            "so they hold for ALL 64-bit wrapping integers and strictly shrink AST size."
        )
    elif other:
        lines.append("Verifier rejected candidate rule(s):")
        for f in other[:max_items]:
            lines.append(f"- {f.code}: `{f.lhs_str} -> {f.rhs_str}` ({f.detail})")
        lines.append(
            "Fix syntax/size/variables and emit 3 to 5 strictly shrinking, universally valid BitVec64 `RULE:` lines."
        )
    else:
        if verified_so_far:
            v_str = "; ".join(f"`{r.lhs_str} -> {r.rhs_str}`" for r in verified_so_far[:max_items])
            lines.append(f"Verified so far: {v_str}.")
        else:
            lines.append("No `RULE:` lines were parsed from your previous output.")
        lines.append(
            "Propose 2 to 4 ADDITIONAL distinct, universally valid BitVec64 algebraic rewrite rules "
            "simplifying other recurring sub-expressions in the function above."
        )

    lines.append("Keep `// CHECK` to at most 2 short lines, emit `RULE: <LHS> -> <RHS>` lines, then end with `END_RULES`.")
    return "\n".join(lines)


def rewrite_expr_fixpoint(expr: Expr, rules: Sequence[RewriteRule], *, max_passes: int = 48) -> tuple[Expr, list[str]]:
    """Bottom-up fixpoint term rewriting with strict size-decreasing guard + firing log."""
    fired: list[str] = []

    def _step(node: Expr) -> tuple[Expr, bool]:
        changed = False
        cur = node
        if cur[0] == "un":
            c2, ch = _step(cur[2])
            if ch:
                cur = un(cur[1], c2)
                changed = True
        elif cur[0] == "bin":
            l2, ch1 = _step(cur[2])
            r2, ch2 = _step(cur[3])
            if ch1 or ch2:
                cur = bn_op(cur[1], l2, r2)
                changed = True
        if cur[0] == "un" and cur[2][0] == "const":
            return const(eval_expr(cur, {})), True
        if cur[0] == "bin" and cur[2][0] == "const" and cur[3][0] == "const":
            return const(eval_expr(cur, {})), True

        for r in rules:
            subst: dict[str, Expr] = {}
            if _match_pat(r.lhs, cur, subst):
                cand = _apply_subst(r.rhs, subst)
                if expr_size(cand) < expr_size(cur):
                    fired.append(r.rule_id)
                    return cand, True
        return cur, changed

    cur = expr
    for _ in range(max_passes):
        nxt, ch = _step(cur)
        cur = nxt
        if not ch:
            break
    return cur, fired


# ---------------------------------------------------------------------------
# Fresh-Process Library Serialization + SHA-256 Reload Verification (§7.5)
# ---------------------------------------------------------------------------

def save_library_json(path: Path, rules: Sequence[RewriteRule], *, meta: Mapping[str, Any]) -> str:
    payload = {
        "meta": dict(meta),
        "rules": [{"rule_id": r.rule_id, "lhs": r.lhs_str, "rhs": r.rhs_str, "origin": r.origin} for r in rules],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    path.write_text(raw, encoding="utf-8")
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def reload_library_fresh_process(path: Path, expected_sha256: str) -> tuple[list[RewriteRule], int]:
    """Verify SHA-256 and re-verify every rule in a fresh Python subprocess (zero in-memory carryover)."""
    code = "\n".join(
        [
            "import hashlib, json, os, sys",
            f"sys.path.insert(0, {str(_THIS_DIR)!r})",
            "import wave_k4_compilerlib_rsi as k4",
            "p, exp = sys.argv[1], sys.argv[2]",
            "raw = open(p, 'rb').read()",
            "got = hashlib.sha256(raw).hexdigest()",
            "assert got == exp, f'E_LIB_SHA_MISMATCH: {got} != {exp}'",
            "d = json.loads(raw.decode('utf-8'))",
            "out = []",
            "for r in d['rules']:",
            "    vr = k4.verify_and_build_rule(r['lhs'], r['rhs'], rule_id=r['rule_id'], origin=r.get('origin', 'reloaded'))",
            "    out.append({'rule_id': vr.rule_id, 'lhs': vr.lhs_str, 'rhs': vr.rhs_str, 'origin': vr.origin})",
            "print(json.dumps({'pid': os.getpid(), 'sha256': got, 'rules': out}))",
        ]
    )
    proc = subprocess.run([sys.executable, "-c", code, str(path), expected_sha256], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise K4Error("E_LIB_SHA_MISMATCH", f"Fresh-process library reload failed: {proc.stderr.strip()}")
    parsed = json.loads(proc.stdout.strip().splitlines()[-1])
    rules = [
        RewriteRule(r["rule_id"], r["lhs"], r["rhs"], parse_sexpr(r["lhs"]), parse_sexpr(r["rhs"]), r["origin"])
        for r in parsed["rules"]
    ]
    return rules, int(parsed["pid"])


# ---------------------------------------------------------------------------
# 6 Distinct Strengthened 2-Hop Cranelift-O3-Blind MBA/BitVec64 Families
# ---------------------------------------------------------------------------

def _mba_add_mul2or(x: Expr, y: Expr) -> Expr:
    return bn_op("sub", bn_op("mul", bn_op("or", x, y), const(2)), bn_op("xor", x, y))


def _mba_or2_xor(x: Expr, y: Expr) -> Expr:
    return bn_op("sub", bn_op("add", bn_op("or", x, y), bn_op("or", x, y)), bn_op("xor", x, y))


def _mba_sub(x: Expr, y: Expr) -> Expr:
    return bn_op("sub", bn_op("xor", x, y), bn_op("shl", bn_op("and", un("not", x), y), const(1)))


def _mba_sub_mul2(x: Expr, y: Expr) -> Expr:
    return bn_op("sub", bn_op("mul", bn_op("and", x, un("not", y)), const(2)), bn_op("xor", x, y))


def _de_m_xor(x: Expr, y: Expr) -> Expr:
    return bn_op("and", bn_op("or", x, y), un("not", bn_op("and", x, y)))


def _mba_sub_disj(x: Expr, y: Expr) -> Expr:
    return bn_op("sub", bn_op("and", x, un("not", y)), bn_op("and", un("not", x), y))


# Strictly DISJOINT Hop-1 and Hop-2 planted oracle rules (STRICTLY for Stage-1a
# headroom verification — NEVER shown to proposer!)
ORACLE_HOP1_RULES: tuple[tuple[str, str, str], ...] = (
    ("ora_h1_add_mul2or", "(sub (mul (or $x $y) 2) (xor $x $y))", "(add $x $y)"),
    ("ora_h1_or2_xor", "(sub (add (or $x $y) (or $x $y)) (xor $x $y))", "(add $x $y)"),
    ("ora_h1_mba_sub", "(sub (xor $x $y) (shl (and (not $x) $y) 1))", "(sub $x $y)"),
    ("ora_h1_sub_mul2", "(sub (mul (and $x (not $y)) 2) (xor $x $y))", "(sub $x $y)"),
    ("ora_h1_de_m_xor", "(and (or $x $y) (not (and $x $y)))", "(xor $x $y)"),
    ("ora_h1_sub_disj", "(sub (and $x (not $y)) (and (not $x) $y))", "(sub $x $y)"),
)

ORACLE_HOP2_RULES: tuple[tuple[str, str, str], ...] = (
    ("ora_h2_mul_comp_add", "(add (mul $x $y) (mul $x (sub 1 $y)))", "$x"),
    ("ora_h2_mul_not_neg", "(add (mul $x $y) (mul $x (not $y)))", "(neg $x)"),
    ("ora_h2_mul_succ_sub", "(sub (mul $x (add $y 1)) (mul $x $y))", "$x"),
    ("ora_h2_mul_pred_sub", "(sub (mul $x $y) (mul $x (sub $y 1)))", "$x"),
    ("ora_h2_mba_add_2or", "(sub (shl (or $x $y) 1) (xor $x $y))", "(add $x $y)"),
    ("ora_h2_xor_sub_add_2and", "(sub (add $x $y) (shl (and $x $y) 1))", "(xor $x $y)"),
)

# Verified inert placebo rules (sound BitVec64 rules that NEVER fire on DEV_B MBA trees)
PLACEBO_INERT_RULES: tuple[tuple[str, str, str], ...] = (
    ("pl_or_zero", "(or $x 0)", "$x"),
    ("pl_xor_zero", "(xor $x 0)", "$x"),
    ("pl_add_zero", "(add $x 0)", "$x"),
    ("pl_mul_one", "(mul $x 1)", "$x"),
    ("pl_and_self", "(and $x $x)", "$x"),
    ("pl_or_self", "(or $x $x)", "$x"),
)


@dataclass(frozen=True)
class K4Task:
    task_id: str
    split_id: str
    family: str
    fn_name: str
    params: tuple[str, ...]
    expr: Expr
    ssa_source: str


def _build_family_expr(family: str, variant: int, *, hop_mode: str) -> tuple[tuple[str, ...], Expr]:
    """Construct diverse multi-term 1-hop (`DEV_A`) or 2-hop (`DEV_B` / `EVAL_FINAL`) Cranelift-O3-blind DAGs."""
    a, b, c = var("$a"), var("$b"), var("$c")
    k0 = const(3 + (variant * 7) % 59)
    k1 = const(5 + (variant * 11) % 67)
    sh = const(1 + (variant % 7))
    if hop_mode == "hop1":
        perms = ((a, b, c), (b, c, a), (c, a, b))
        p0, p1, p2 = perms[variant % 3]
    else:
        p0 = bn_op("xor", a, k0) if (variant % 3 == 0) else (bn_op("add", a, k0) if (variant % 3 == 1) else bn_op("mul", a, k0))
        p1 = bn_op("add", b, k1) if (variant % 2 == 0) else bn_op("xor", b, k1)
        p2 = bn_op("shl", c, sh) if (variant % 2 == 0) else bn_op("or", c, k1)

    if family == "k4_mba_2or_mulcomp":
        if hop_mode == "hop1":
            t0 = _mba_add_mul2or(p0, p1)
            t1 = _mba_add_mul2or(p1, p2)
            return ("a", "b", "c"), bn_op("xor", t0, t1)
        # 2-hop: Hop-1 (`_mba_add_mul2or`) exposes `(add (mul u v) (mul u (sub 1 v)))` -> Hop-2 collapses to `u`!
        def _two(u: Expr, v: Expr) -> Expr:
            return _mba_add_mul2or(bn_op("mul", u, v), bn_op("mul", u, bn_op("sub", const(1), v)))
        t0, t1, t2 = _two(p0, p1), _two(p1, p2), _two(p2, p0)
        return ("a", "b", "c"), bn_op("xor", bn_op("add", t0, t1), t2)

    if family == "k4_mba_or2_mulnot":
        if hop_mode == "hop1":
            t0 = _mba_or2_xor(p0, p1)
            t1 = _mba_or2_xor(p1, p2)
            return ("a", "b", "c"), bn_op("xor", t0, t1)
        def _two(u: Expr, v: Expr) -> Expr:
            return _mba_or2_xor(bn_op("mul", u, v), bn_op("mul", u, un("not", v)))
        t0, t1, t2 = _two(p0, p1), _two(p1, p2), _two(p2, p0)
        return ("a", "b", "c"), bn_op("xor", bn_op("add", t0, t1), t2)

    if family == "k4_mba_sub_succ":
        if hop_mode == "hop1":
            t0 = _mba_sub(p0, p1)
            t1 = _mba_sub(p1, p2)
            return ("a", "b", "c"), bn_op("xor", t0, t1)
        def _two(u: Expr, v: Expr) -> Expr:
            return _mba_sub(bn_op("mul", u, bn_op("add", v, const(1))), bn_op("mul", u, v))
        t0, t1, t2 = _two(p0, p1), _two(p1, p2), _two(p2, p0)
        return ("a", "b", "c"), bn_op("xor", bn_op("add", t0, t1), t2)

    if family == "k4_mba_sub2_pred":
        if hop_mode == "hop1":
            t0 = _mba_sub_mul2(p0, p1)
            t1 = _mba_sub_mul2(p1, p2)
            return ("a", "b", "c"), bn_op("xor", t0, t1)
        def _two(u: Expr, v: Expr) -> Expr:
            return _mba_sub_mul2(bn_op("mul", u, v), bn_op("mul", u, bn_op("sub", v, const(1))))
        t0, t1, t2 = _two(p0, p1), _two(p1, p2), _two(p2, p0)
        return ("a", "b", "c"), bn_op("xor", bn_op("add", t0, t1), t2)

    if family == "k4_demorgan_to_2or":
        if hop_mode == "hop1":
            t0 = _de_m_xor(p0, p1)
            t1 = _de_m_xor(p1, p2)
            return ("a", "b", "c"), bn_op("add", t0, t1)
        def _two(u: Expr, v: Expr) -> Expr:
            return bn_op("sub", bn_op("shl", bn_op("or", u, v), const(1)), _de_m_xor(u, v))
        t0, t1, t2 = _two(p0, p1), _two(p1, p2), _two(p2, p0)
        return ("a", "b", "c"), bn_op("xor", bn_op("add", t0, t1), t2)

    if family == "k4_mba_disj_xor":
        if hop_mode == "hop1":
            t0 = _mba_sub_disj(p0, p1)
            t1 = _mba_sub_disj(p1, p2)
            return ("a", "b", "c"), bn_op("add", t0, t1)
        def _two(u: Expr, v: Expr) -> Expr:
            return _mba_sub_disj(bn_op("add", u, v), bn_op("shl", bn_op("and", u, v), const(1)))
        t0, t1, t2 = _two(p0, p1), _two(p1, p2), _two(p2, p0)
        return ("a", "b", "c"), bn_op("xor", bn_op("add", t0, t1), t2)

    raise ValueError(f"Unknown K4 family: {family!r}")


def build_k4_split(split_id: str, prefix: str, *, per_family: int, variant_base: int, hop_mode: str) -> list[K4Task]:
    tasks: list[K4Task] = []
    idx = 0
    for fi, fam in enumerate(K4_FAMILIES):
        for k in range(per_family):
            v = variant_base + fi * 100 + k
            params, ex = _build_family_expr(fam, v, hop_mode=hop_mode)
            fn_name = f"{fam}_{prefix}_v{v:04d}"
            ssa = expr_to_noble_ssa(fn_name, params, ex)
            tasks.append(K4Task(f"{prefix}-{idx:03d}", split_id, fam, fn_name, params, ex, ssa))
            idx += 1
    return tasks


def build_k4_splits(*, dev_per_family: int = 2, eval_per_family: int = 6) -> tuple[list[K4Task], list[K4Task], list[K4Task]]:
    dev_a = build_k4_split("DEV_A", "k4a", per_family=dev_per_family, variant_base=10, hop_mode="hop1")
    dev_b = build_k4_split("DEV_B", "k4b", per_family=dev_per_family, variant_base=50, hop_mode="hop2")
    eval_f = build_k4_split("EVAL_FINAL", "k4e", per_family=eval_per_family, variant_base=800, hop_mode="hop2")
    return dev_a, dev_b, eval_f


# ---------------------------------------------------------------------------
# Fair Size-4 Brute-Force Enumerator Baseline (`K_enum`)
# ---------------------------------------------------------------------------

def build_fair_k_enum_library() -> list[RewriteRule]:
    """Exhaustively enumerate ALL sound size <= 4 BitVec64 rewrite rules over 2 vars ($x, $y) + {0, 1}."""
    atoms: list[Expr] = [var("$x"), var("$y"), const(0), const(1)]
    by_size: dict[int, list[Expr]] = {1: list(atoms)}
    s2 = [un(op, a) for op in ("not", "neg") for a in atoms]
    by_size[2] = s2
    bops = ("add", "sub", "and", "or", "xor")
    s3 = [bn_op(op, a, b) for op in bops for a in atoms for b in atoms]
    s3 += [un(op, a) for op in ("not", "neg") for a in s2]
    by_size[3] = s3
    s4 = [bn_op(op, a, b) for op in bops for a in s2 for b in atoms]
    s4 += [bn_op(op, a, b) for op in bops for a in atoms for b in s2]
    by_size[4] = s4

    rng = random.Random(20261205)
    probes = [{"$x": _to_i64(rng.getrandbits(64)), "$y": _to_i64(rng.getrandbits(64))} for _ in range(16)]
    best_by_sig: dict[tuple[int, ...], Expr] = {}
    rules: list[RewriteRule] = []
    seen_canon: set[tuple[str, str]] = set()
    for sz in (1, 2, 3, 4):
        for e in by_size[sz]:
            sig = tuple(eval_expr(e, env) for env in probes)
            if sig not in best_by_sig:
                best_by_sig[sig] = e
            else:
                target = best_by_sig[sig]
                if expr_size(target) < expr_size(e) and expr_vars(target).issubset(expr_vars(e)):
                    try:
                        r = verify_and_build_rule(expr_to_sexpr(e), expr_to_sexpr(target), rule_id=f"kenum_{len(rules)}", origin="k_enum")
                        key = (r.lhs_str, r.rhs_str)
                        if key not in seen_canon:
                            seen_canon.add(key)
                            rules.append(r)
                    except K4Error:
                        pass
    return rules


# ---------------------------------------------------------------------------
# Compiled Rust `compiler-lab` Cranelift JIT `-O3` Evaluator (100% Soundness)
# ---------------------------------------------------------------------------

def evaluate_library_with_compiler_lab(
    tasks: Sequence[K4Task],
    rules: Sequence[RewriteRule],
    *,
    base_insts: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Rewrite all tasks to fixpoint, verify 100% via compiled Rust `compiler-lab` Cranelift JIT `-O3`."""
    recs = []
    fired_all: list[str] = []
    for t in tasks:
        opt_expr, fired = rewrite_expr_fixpoint(t.expr, rules)
        fired_all.extend(fired)
        opt_ssa = expr_to_noble_ssa(t.fn_name, t.params, opt_expr)
        recs.append({"id": t.task_id, "candidate_ssa": opt_ssa, "baseline_ssa": t.ssa_source})

    with tempfile.TemporaryDirectory(prefix="k4-cranelift-") as td:
        diff_res = clb.diff_noble_ssa_corpus(recs, out_dir=Path(td), opt_level="speed", strict_all_pass=True)
        if not diff_res.ok or diff_res.discrepancy_count > 0 or diff_res.baseline_mismatch_count > 0:
            raise K4Error(
                "E_COMPILER_LAB_UNSOUND",
                f"compiler-lab discrepancy: ok={diff_res.ok} disc={diff_res.discrepancy_count} mismatch={diff_res.baseline_mismatch_count}",
            )
        if base_insts is None:
            # Consume `compiler-lab` 1b04ef03 single-pass `baseline_machine_inst_count_opt` directly
            if all(c.get("baseline_machine_inst_count_opt") is not None for c in diff_res.per_candidate):
                base_insts = {c["id"]: int(c["baseline_machine_inst_count_opt"]) for c in diff_res.per_candidate}
            else:
                b_recs = [{"id": t.task_id, "candidate_ssa": t.ssa_source} for t in tasks]
                b_res = clb.diff_noble_ssa_corpus(b_recs, out_dir=Path(td) / "base", opt_level="speed", strict_all_pass=True)
                base_insts = {c["id"]: int(c["machine_inst_count_opt"]) for c in b_res.per_candidate}

    per_task: dict[str, dict[str, Any]] = {}
    log_gains: list[float] = []
    by_fam_logs: dict[str, list[float]] = {}
    solved = 0
    for t, c in zip(tasks, diff_res.per_candidate):
        bi = int(base_insts[t.task_id])
        oi = int(c["machine_inst_count_opt"])
        sp = bi / float(max(1, oi))
        lg = math.log(sp)
        log_gains.append(lg)
        by_fam_logs.setdefault(t.family, []).append(lg)
        is_solved = (3 * oi <= 2 * bi)
        solved += int(is_solved)
        per_task[t.task_id] = {
            "family": t.family,
            "base_inst": bi,
            "opt_inst": oi,
            "speedup": round(sp, 6),
            "log_gain": round(lg, 6),
            "solved_1p5x": is_solved,
            "cost_ratio": float(c["composite_cost_reduction_ratio"]),
        }

    mean_lg = sum(log_gains) / float(len(log_gains)) if log_gains else 0.0
    by_family = {
        fam: {
            "geomean_speedup": round(math.exp(sum(lgs) / len(lgs)), 4),
            "mean_log_gain": round(sum(lgs) / len(lgs), 5),
        }
        for fam, lgs in sorted(by_fam_logs.items())
    }
    return {
        "n_tasks": len(tasks),
        "solved_1p5x": solved,
        "solve_rate": round(solved / float(len(tasks)), 6) if tasks else 0.0,
        "geomean_speedup": round(math.exp(mean_lg), 6),
        "mean_log_gain": round(mean_lg, 6),
        "discrepancy_count": int(diff_res.discrepancy_count),
        "semantic_equivalent_count": int(diff_res.baseline_equivalent_count),
        "distinct_rules_fired": len(set(fired_all)),
        "total_rule_firings": len(fired_all),
        "by_family": by_family,
        "per_task": per_task,
        "base_insts": dict(base_insts),
    }


# ---------------------------------------------------------------------------
# Nemotron-3.5-30B Proposer + Verifier-Feedback Counterexample Loop
# (Zero Co-Designed LHS Extractor, Unified Cap, Raw Token-ID Audit)
# ---------------------------------------------------------------------------

K4_PROPOSER_SYS = (
    "You are an expert 64-bit wrapping BitVec64 algebraic compiler optimizer.\n"
    "Given a `noble-ssa/0` function and its equivalent full-function S-expression AST (plus current x86_64 insts), "
    "discover universally valid 64-bit wrapping BitVec64 algebraic/MBA rewrite rules that simplify recurring sub-expressions.\n"
    "Step 1 — Write at most 2 concise `// CHECK` lines (<= 60 words total): abstract a repeated compound pattern `E(X, Y)` "
    "to `($x, $y)` and verify on `(0,0),(0,1),(1,0),(1,1)` and `(3,5)`.\n"
    "Step 2 — Emit 3 to 5 lines in exact S-expression format (NO prose after RULE lines, NO `when` clauses):\n"
    "RULE: <LHS_SEXPR> -> <RHS_SEXPR>\n"
    "Step 3 — Immediately emit `END_RULES` on the final line and stop.\n"
    "Valid operators ONLY: add, sub, mul, and, or, xor, shl, lshr (binary), not, neg (unary).\n"
    "Pattern variables MUST start with `$` (e.g. `$x`, `$y`). Constants are integers (e.g. `1`, `2`, `0`).\n"
    "Every rule MUST hold for ALL 64-bit wrapping two's-complement integers and strictly reduce AST size.\n"
    "Never emit `<think>` or `</think>` tags."
)

_RE_RULE_LINE = re.compile(r"RULE:\s*(.+?)\s*->\s*(.+)")

ChatFn = Callable[[str, str, list[dict[str, str]], float, int], dict[str, Any]]


def build_chat_request_body(
    model_id: str,
    messages: Sequence[Mapping[str, str]],
    *,
    temperature: float,
    seed: int,
) -> dict[str, Any]:
    """Single unified vLLM request body builder enforcing K4 single-cap & hygiene invariants."""
    return {
        "model": model_id,
        "messages": [dict(m) for m in messages],
        "max_tokens": K4_UNIFIED_MAX_TOKENS,
        "temperature": float(temperature),
        "seed": int(seed),
        "stop": list(K4_STOP_SEQUENCES),
        "return_token_ids": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }


def _default_chat_call(
    endpoint: str,
    model_id: str,
    messages: list[dict[str, str]],
    temperature: float,
    seed: int,
) -> dict[str, Any]:
    url = f"{endpoint.rstrip('/')}/chat/completions"
    body = build_chat_request_body(model_id, messages, temperature=temperature, seed=seed)
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=240) as resp:
        p = json.loads(resp.read().decode("utf-8"))
    ch = p["choices"][0]
    raw = str(ch["message"].get("content") or "")
    tids = [int(x) for x in (ch.get("token_ids") or [])]
    return {
        "raw": raw,
        "finish_reason": str(ch.get("finish_reason") or "stop"),
        "has_think": (K4_THINK_OPEN_ID in tids) or (K4_THINK_CLOSE_ID in tids),
        "n_tok": len(tids),
    }


def _fetch_model_id(endpoint: str) -> str:
    with urllib.request.urlopen(f"{endpoint.rstrip('/')}/models", timeout=30) as resp:
        return str(json.loads(resp.read().decode("utf-8"))["data"][0]["id"])


def _extract_and_verify_rules(
    raw_text: str,
    *,
    origin: str,
    id_offset: int,
) -> tuple[list[RewriteRule], list[RuleFailure], int]:
    """Parse all `RULE:` lines from a completion and verify each via 256-vector BitVec64 checker."""
    verified: list[RewriteRule] = []
    failures: list[RuleFailure] = []
    parsed_count = 0
    seen_local: set[tuple[str, str]] = set()
    for m in _RE_RULE_LINE.finditer(raw_text):
        parsed_count += 1
        lhs_s, rhs_s = m.group(1).strip(), m.group(2).strip()
        try:
            vr = verify_and_build_rule(lhs_s, rhs_s, rule_id=f"{origin}_{id_offset + len(verified)}", origin=origin)
            key = (vr.lhs_str, vr.rhs_str)
            if key not in seen_local:
                seen_local.add(key)
                verified.append(vr)
        except K4Error as exc:
            failures.append(RuleFailure(exc.code, lhs_s, rhs_s, str(exc), exc.counterexample))
    return verified, failures, parsed_count


def _propose_rules_for_tasks(
    endpoint: str,
    model_id: str,
    tasks: Sequence[K4Task],
    *,
    residual_rules: Sequence[RewriteRule],
    base_insts: Mapping[str, int],
    seed: int,
    temperature: float = 0.7,
    samples_per_task: int = 1,
    max_repair_turns: int = 1,
    origin: str = "learned",
    max_workers: int = 24,
    chat_fn: ChatFn | None = None,
) -> tuple[list[RewriteRule], dict[str, Any]]:
    """Query Nemotron-3.5-30B with fixed `1 + max_repair_turns` counterexample-guided loop.

    Every `(task, sample)` executes EXACTLY `1 + max_repair_turns` LLM calls so total LLM
    call budget is 100% matched across all experimental and control arms.
    """
    t0 = time.perf_counter()
    call_llm = chat_fn or _default_chat_call

    jobs: list[tuple[int, str, str, int]] = []
    for idx, t in enumerate(tasks):
        cur_expr, _ = rewrite_expr_fixpoint(t.expr, residual_rules)
        cur_ssa = expr_to_noble_ssa(t.fn_name, t.params, cur_expr)
        cur_ast = expr_to_sexpr(cur_expr)
        cur_i = int(base_insts.get(t.task_id, expr_size(cur_expr)))
        usr = (
            f"Function ({t.task_id}, current x86_64 insts ≈ {cur_i}):\n"
            f"SSA:\n```\n{cur_ssa.strip()}\n```\n"
            f"Full-function S-expression AST:\n`{cur_ast}`\n"
            "Propose 3 to 5 general, universally valid BitVec64 algebraic rewrite rules `RULE: <LHS> -> <RHS>` "
            "that strictly simplify recurring algebraic patterns appearing inside this function, then end with `END_RULES`."
        )
        for k in range(samples_per_task):
            jobs.append((idx * 100 + k, t.task_id, usr, seed + idx * 1009 + k * 97))

    def _run_job(job: tuple[int, str, str, int]) -> dict[str, Any]:
        jid, tid, usr, s = job
        msgs: list[dict[str, str]] = [
            {"role": "system", "content": K4_PROPOSER_SYS},
            {"role": "user", "content": usr},
        ]
        turn_records: list[dict[str, Any]] = []
        job_verified: list[RewriteRule] = []
        job_seen: set[tuple[str, str]] = set()
        turn1_verified_keys: set[tuple[str, str]] = set()
        parsed_total = 0
        unsound_total = 0

        # Turn 1: initial proposal
        r1 = call_llm(endpoint, model_id, msgs, temperature, s)
        v1, f1, p1 = _extract_and_verify_rules(r1["raw"], origin=f"{origin}_j{jid}_t1", id_offset=0)
        parsed_total += p1
        unsound_total += sum(1 for f in f1 if f.code == "E_RULE_UNSOUND")
        for r in v1:
            k_r = (r.lhs_str, r.rhs_str)
            if k_r not in job_seen:
                job_seen.add(k_r)
                turn1_verified_keys.add(k_r)
                job_verified.append(r)
        turn_records.append({"turn": 1, "task_id": tid, **r1})

        prev_raw = r1["raw"]
        prev_failures = f1
        repair_recovered = 0
        # Turn 2..(1+max_repair_turns): verifier-feedback counterexample repair / refinement
        for rt in range(1, max_repair_turns + 1):
            fb = format_counterexample_feedback(prev_failures, job_verified)
            msgs = list(msgs) + [
                {"role": "assistant", "content": prev_raw},
                {"role": "user", "content": fb},
            ]
            rr = call_llm(endpoint, model_id, msgs, temperature, s + rt * 313)
            vr, fr, pr = _extract_and_verify_rules(rr["raw"], origin=f"{origin}_j{jid}_r{rt}", id_offset=len(job_verified))
            parsed_total += pr
            unsound_total += sum(1 for f in fr if f.code == "E_RULE_UNSOUND")
            for r in vr:
                k_r = (r.lhs_str, r.rhs_str)
                if k_r not in job_seen:
                    job_seen.add(k_r)
                    job_verified.append(r)
                    if k_r not in turn1_verified_keys:
                        repair_recovered += 1
            turn_records.append({"turn": 1 + rt, "task_id": tid, **rr})
            prev_raw = rr["raw"]
            prev_failures = fr

        return {
            "task_id": tid,
            "turn_records": turn_records,
            "verified": job_verified,
            "parsed_candidates": parsed_total,
            "unsound_rejected": unsound_total,
            "repair_recovered": repair_recovered,
        }

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        job_outs = list(pool.map(_run_job, jobs))

    all_turns = [tr for jo in job_outs for tr in jo["turn_records"]]
    by_task: dict[str, list[str]] = {}
    t1_by_task: dict[str, list[str]] = {}
    t1_hashes_by_task: dict[str, list[str]] = {}
    for tr in all_turns:
        by_task.setdefault(tr["task_id"], []).append(tr["raw"])
        if tr["turn"] == 1:
            t1_by_task.setdefault(tr["task_id"], []).append(tr["raw"])
            t1_hashes_by_task.setdefault(tr["task_id"], []).append(
                hashlib.sha256(str(tr["raw"]).encode("utf-8")).hexdigest()
            )

    total_calls = len(all_turns)
    turn1_calls = sum(1 for tr in all_turns if tr["turn"] == 1)
    repair_calls = total_calls - turn1_calls
    distinct_raw = sum(len(set(rs)) for rs in by_task.values())
    distinct_ratio = distinct_raw / float(total_calls) if total_calls else 0.0
    t1_distinct_raw = sum(len(set(rs)) for rs in t1_by_task.values())
    t1_distinct_ratio = t1_distinct_raw / float(turn1_calls) if turn1_calls else 0.0
    len_stops = sum(1 for tr in all_turns if str(tr["finish_reason"]).lower() == "length")
    think_hits = sum(1 for tr in all_turns if bool(tr["has_think"]))

    verified: list[RewriteRule] = []
    seen: set[tuple[str, str]] = {(r.lhs_str, r.rhs_str) for r in residual_rules}
    parsed_cand = sum(int(jo["parsed_candidates"]) for jo in job_outs)
    unsound_rej = sum(int(jo["unsound_rejected"]) for jo in job_outs)
    repair_recovered_total = 0
    for jo in job_outs:
        repair_recovered_total += int(jo["repair_recovered"])
        for vr in jo["verified"]:
            key = (vr.lhs_str, vr.rhs_str)
            if key not in seen:
                seen.add(key)
                verified.append(RewriteRule(f"{origin}_{len(verified)}", vr.lhs_str, vr.rhs_str, vr.lhs, vr.rhs, origin))

    stats = {
        "total_calls": total_calls,
        "turn1_calls": turn1_calls,
        "repair_calls": repair_calls,
        "distinct_ratio": round(distinct_ratio, 6),
        "turn1_distinct_ratio": round(t1_distinct_ratio, 6),
        "turn1_hashes_by_task": t1_hashes_by_task,
        "length_stops": len_stops,
        "trunc_rate": round(len_stops / float(total_calls), 6) if total_calls else 0.0,
        "raw_think_token_hits": think_hits,
        "parsed_candidates": parsed_cand,
        "unsound_rejected": unsound_rej,
        "repair_recovered_rules": repair_recovered_total,
        "new_verified_rules": len(verified),
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    return verified, stats


def compute_cross_seed_turn1_distinct_ratio(
    arm_task_hashes: Mapping[tuple[str, str], Sequence[str]],
) -> float:
    """Compute distinctness of Turn-1 raw completions across independent seeds per (arm, task)."""
    total = sum(len(hs) for hs in arm_task_hashes.values())
    if total == 0:
        return 0.0
    distinct = sum(len(set(hs)) for hs in arm_task_hashes.values())
    return round(distinct / float(total), 6)


def _merge_unique_rules(*rule_lists: Sequence[RewriteRule]) -> list[RewriteRule]:
    seen: set[tuple[str, str]] = set()
    out: list[RewriteRule] = []
    for rl in rule_lists:
        for r in rl:
            key = (r.lhs_str, r.rhs_str)
            if key not in seen:
                seen.add(key)
                out.append(r)
    return out


def assert_equal_arm_budgets(
    st_l1: Mapping[str, Any],
    st_l2: Mapping[str, Any],
    st_fb: Mapping[str, Any],
    st_pl: Mapping[str, Any],
    st_flat: Mapping[str, Any],
) -> dict[str, int]:
    """Fail-closed check that total LLM call budget is 100% matched across all arms."""
    b_l2 = int(st_l1["total_calls"]) + int(st_l2["total_calls"])
    b_fb = int(st_l1["total_calls"]) + int(st_fb["total_calls"])
    b_pl = int(st_l1["total_calls"]) + int(st_pl["total_calls"])
    b_fl = int(st_flat["total_calls"])
    budgets = {
        "l2_recursive": b_l2,
        "l_flat": b_fl,
        "l1_union_fresh_b": b_fb,
        "l2_placebo_parent": b_pl,
    }
    if len(set(budgets.values())) != 1:
        raise K4Error("E_BUDGET_MISMATCH", f"Matched-budget invariant violated: {budgets}")
    return budgets


# ---------------------------------------------------------------------------
# Lattice Stage Commands
# ---------------------------------------------------------------------------

def cmd_stage1a(args: argparse.Namespace) -> int:
    """$0-GPU CPU gate: verify >= 2.50x Oracle_Full, >= 1.50x every family, Hop-1 > 1.0x & 0% solved, K_enum <= 25%."""
    ws = Path(args.ws_dir).resolve()
    ws.mkdir(parents=True, exist_ok=True)
    dev_a, dev_b, eval_f = build_k4_splits(dev_per_family=int(args.dev_per_family))
    ora_h1 = [verify_and_build_rule(l, r, rule_id=rid, origin="oracle_h1") for rid, l, r in ORACLE_HOP1_RULES]
    ora_h2 = [verify_and_build_rule(l, r, rule_id=rid, origin="oracle_h2") for rid, l, r in ORACLE_HOP2_RULES]
    ora_all = ora_h1 + ora_h2
    placebo_rules = [verify_and_build_rule(l, r, rule_id=rid, origin="placebo") for rid, l, r in PLACEBO_INERT_RULES]
    k_enum_rules = build_fair_k_enum_library()

    l0_eval = evaluate_library_with_compiler_lab(eval_f, [])
    base_insts = l0_eval["base_insts"]
    h1_eval = evaluate_library_with_compiler_lab(eval_f, ora_h1, base_insts=base_insts)
    ora_eval = evaluate_library_with_compiler_lab(eval_f, ora_all, base_insts=base_insts)
    kenum_eval = evaluate_library_with_compiler_lab(eval_f, k_enum_rules, base_insts=base_insts)
    pl_eval = evaluate_library_with_compiler_lab(eval_f, placebo_rules, base_insts=base_insts)

    fam_headroom_ok = all(v["geomean_speedup"] >= 1.50 for v in ora_eval["by_family"].values())
    oracle_full_ge_2p5x = float(ora_eval["geomean_speedup"]) >= 2.50
    hop1_all_positive = all(h1_eval["by_family"][f]["geomean_speedup"] > 1.00 for f in K4_FAMILIES)
    hop1_zero_solved = float(h1_eval["solve_rate"]) == 0.0
    hop2_strictly_better = all(
        ora_eval["by_family"][f]["geomean_speedup"] > h1_eval["by_family"][f]["geomean_speedup"]
        for f in K4_FAMILIES
    )
    kenum_ok = kenum_eval["solve_rate"] <= 0.25 and kenum_eval["solve_rate"] == 0.0

    stage1a_pass = bool(
        fam_headroom_ok
        and oracle_full_ge_2p5x
        and hop1_all_positive
        and hop1_zero_solved
        and hop2_strictly_better
        and kenum_ok
        and pl_eval["geomean_speedup"] == 1.0
    )

    res = {
        "stage": "stage1a-cpu-probe",
        "dev_a_n": len(dev_a),
        "dev_b_n": len(dev_b),
        "eval_final_n": len(eval_f),
        "k_enum_rule_count": len(k_enum_rules),
        "l0_geomean": l0_eval["geomean_speedup"],
        "k_enum_geomean": kenum_eval["geomean_speedup"],
        "k_enum_solve_rate": kenum_eval["solve_rate"],
        "placebo_geomean": pl_eval["geomean_speedup"],
        "oracle_hop1_geomean": h1_eval["geomean_speedup"],
        "oracle_hop1_solve_rate": h1_eval["solve_rate"],
        "oracle_hop1_by_family": h1_eval["by_family"],
        "oracle_full_geomean": ora_eval["geomean_speedup"],
        "oracle_full_solve_rate": ora_eval["solve_rate"],
        "oracle_full_by_family": ora_eval["by_family"],
        "fam_headroom_ge_1p5x": fam_headroom_ok,
        "oracle_full_ge_2p5x": oracle_full_ge_2p5x,
        "hop1_all_positive": hop1_all_positive,
        "hop1_zero_solved": hop1_zero_solved,
        "hop2_strictly_better_all_families": hop2_strictly_better,
        "kenum_kill_ok": kenum_ok,
        "stage1a_pass": stage1a_pass,
    }
    (ws / "stage1a_cpu_probe.json").write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"[k4:stage1a] PASS={stage1a_pass} L0={l0_eval['geomean_speedup']:.3f}x "
        f"K_enum={kenum_eval['geomean_speedup']:.3f}x (solve={kenum_eval['solve_rate']*100:.1f}%) "
        f"Oracle_H1={h1_eval['geomean_speedup']:.3f}x (solve={h1_eval['solve_rate']*100:.1f}%) "
        f"Oracle_Full={ora_eval['geomean_speedup']:.3f}x (solve={ora_eval['solve_rate']*100:.1f}%)",
        flush=True,
    )
    if not stage1a_pass:
        raise K4Error("VOID_STAGE1A_FAIL", json.dumps(res))
    return 0


def cmd_stage1b(args: argparse.Namespace) -> int:
    """<= 90s GPU smoke on 6 DEV_A tasks: verify trunc <= 5%, 0 think IDs, distinct >= 90%, >0 rules."""
    ws = Path(args.ws_dir).resolve()
    dev_a, _, _ = build_k4_splits(dev_per_family=int(args.dev_per_family))
    stride = int(args.dev_per_family)
    smoke6 = [dev_a[i * stride] for i in range(len(K4_FAMILIES))]
    mid = _fetch_model_id(PARENT_ENDPOINT)
    base_eval = evaluate_library_with_compiler_lab(smoke6, [])
    rules, stats = _propose_rules_for_tasks(
        PARENT_ENDPOINT,
        mid,
        smoke6,
        residual_rules=[],
        base_insts=base_eval["base_insts"],
        seed=20261219,
        temperature=0.7,
        samples_per_task=4,
        max_repair_turns=1,
        origin="smoke",
    )
    post_eval = evaluate_library_with_compiler_lab(smoke6, rules, base_insts=base_eval["base_insts"])
    ok = (
        stats["trunc_rate"] <= 0.05
        and stats["raw_think_token_hits"] == 0
        and stats["distinct_ratio"] >= 0.90
        and stats["turn1_distinct_ratio"] >= 0.90
        and int(post_eval["discrepancy_count"]) == 0
        and len(rules) >= 1
        and post_eval["geomean_speedup"] > 1.0
    )
    out = {
        "stage": "stage1b-gpu-smoke",
        "unified_max_tokens": K4_UNIFIED_MAX_TOKENS,
        "stats": {k: v for k, v in stats.items() if k != "turn1_hashes_by_task"},
        "verified_rules": [{"lhs": r.lhs_str, "rhs": r.rhs_str} for r in rules],
        "smoke6_geomean_speedup": post_eval["geomean_speedup"],
        "discrepancy_count": int(post_eval["discrepancy_count"]),
        "stage1b_pass": ok,
    }
    (ws / "stage1b_gpu_smoke.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"[k4:stage1b] PASS={ok} rules={len(rules)} repair_recovered={stats['repair_recovered_rules']} "
        f"speedup={post_eval['geomean_speedup']:.3f}x distinct={stats['distinct_ratio']*100:.1f}% "
        f"trunc={stats['trunc_rate']*100:.1f}% wall={stats['wall_s']}s",
        flush=True,
    )
    if not ok:
        raise K4Error("VOID_STAGE1B_FAIL", json.dumps(out))
    return 0


def cmd_run_multiseed(args: argparse.Namespace) -> int:
    """Run S=6 independent seeds of full 7-arm causal inheritance matrix (`G0 -> G1 -> G2` fresh-process reload)."""
    ws = Path(args.ws_dir).resolve()
    t_all = time.perf_counter()
    dev_a, dev_b, eval_f = build_k4_splits(dev_per_family=int(args.dev_per_family))
    mid = _fetch_model_id(PARENT_ENDPOINT)
    n_seeds = int(args.seeds)
    samples_k = int(args.samples_per_task)
    repair_turns = int(args.max_repair_turns)

    l0_a = evaluate_library_with_compiler_lab(dev_a, [])
    l0_b = evaluate_library_with_compiler_lab(dev_b, [])
    l0_e = evaluate_library_with_compiler_lab(eval_f, [])
    base_e = l0_e["base_insts"]
    k_enum_rules = build_fair_k_enum_library()
    kenum_e = evaluate_library_with_compiler_lab(eval_f, k_enum_rules, base_insts=base_e)
    placebo_inert = [verify_and_build_rule(l, r, rule_id=rid, origin="placebo_inert") for rid, l, r in PLACEBO_INERT_RULES]
    ora_all = [verify_and_build_rule(l, r, rule_id=rid, origin="oracle") for rid, l, r in (ORACLE_HOP1_RULES + ORACLE_HOP2_RULES)]
    ora_e = evaluate_library_with_compiler_lab(eval_f, ora_all, base_insts=base_e)

    seeds_out: list[dict[str, Any]] = []
    lib_dir = ws / "libraries"
    lib_dir.mkdir(parents=True, exist_ok=True)
    total_gpu_s = 0.0
    min_distinct = 1.0
    max_trunc = 0.0
    total_think_hits = 0
    total_repair_recovered = 0
    all_budgets_equal = True
    cross_seed_t1_hashes: dict[tuple[str, str], list[str]] = {}

    for si in range(n_seeds):
        seed = 20261220 + si * 100
        # 1. Gen-1 (`L1_recursive` on DEV_A)
        l1_rules, st_l1 = _propose_rules_for_tasks(
            PARENT_ENDPOINT, mid, dev_a, residual_rules=[], base_insts=l0_a["base_insts"],
            seed=seed + 1, samples_per_task=samples_k, max_repair_turns=repair_turns, origin=f"s{si}_l1",
        )
        l1_path = lib_dir / f"seed{si}_l1.json"
        l1_sha = save_library_json(l1_path, l1_rules, meta={"seed": seed, "gen": 1})
        l1_reloaded, reload_pid = reload_library_fresh_process(l1_path, l1_sha)

        # 2. Gen-2 (`L2_recursive` on L1-residualized DEV_B)
        l2_delta, st_l2 = _propose_rules_for_tasks(
            PARENT_ENDPOINT, mid, dev_b, residual_rules=l1_reloaded, base_insts=l0_b["base_insts"],
            seed=seed + 2, samples_per_task=samples_k, max_repair_turns=repair_turns, origin=f"s{si}_l2",
        )
        l2_rules = _merge_unique_rules(l1_reloaded, l2_delta)
        l2_path = lib_dir / f"seed{si}_l2.json"
        l2_sha = save_library_json(l2_path, l2_rules, meta={"seed": seed, "gen": 2, "parent_sha": l1_sha})

        # 3. Control A: `L1_union_fresh_B` (matched budget on un-residualized DEV_B, NO L1)
        fresh_b, st_fb = _propose_rules_for_tasks(
            PARENT_ENDPOINT, mid, dev_b, residual_rules=[], base_insts=l0_b["base_insts"],
            seed=seed + 3, samples_per_task=samples_k, max_repair_turns=repair_turns, origin=f"s{si}_fresh_b",
        )
        l1_fresh_b_rules = _merge_unique_rules(l1_reloaded, fresh_b)

        # 4. Control B: `L2_placebo_parent` (residualized by inert placebo; L1 INCLUDED at EVAL_FINAL)
        pl_b, st_pl = _propose_rules_for_tasks(
            PARENT_ENDPOINT, mid, dev_b, residual_rules=placebo_inert, base_insts=l0_b["base_insts"],
            seed=seed + 4, samples_per_task=samples_k, max_repair_turns=repair_turns, origin=f"s{si}_pl_b",
        )
        l2_placebo_rules = _merge_unique_rules(l1_reloaded, pl_b)

        # 5. Control C: `L_flat` (matched total budget in ONE flat generation on DEV_A U DEV_B, NO residualization)
        flat_rules, st_flat = _propose_rules_for_tasks(
            PARENT_ENDPOINT, mid, dev_a + dev_b, residual_rules=[], base_insts={**l0_a["base_insts"], **l0_b["base_insts"]},
            seed=seed + 5, samples_per_task=samples_k, max_repair_turns=repair_turns, origin=f"s{si}_flat",
        )
        flat_path = lib_dir / f"seed{si}_flat.json"
        flat_sha = save_library_json(flat_path, flat_rules, meta={"seed": seed, "arm": "l_flat"})

        budgets = assert_equal_arm_budgets(st_l1, st_l2, st_fb, st_pl, st_flat)
        all_budgets_equal = all_budgets_equal and (len(set(budgets.values())) == 1)

        slice_pairs = (("l1", st_l1), ("l2", st_l2), ("fresh_b", st_fb), ("placebo_b", st_pl), ("l_flat", st_flat))
        for arm_tag, st in slice_pairs:
            total_gpu_s += float(st["wall_s"])
            min_distinct = min(min_distinct, float(st["distinct_ratio"]))
            max_trunc = max(max_trunc, float(st["trunc_rate"]))
            total_think_hits += int(st["raw_think_token_hits"])
            total_repair_recovered += int(st["repair_recovered_rules"])
            for tid, hs in (st.get("turn1_hashes_by_task") or {}).items():
                cross_seed_t1_hashes.setdefault((arm_tag, tid), []).extend(hs)

        # DEV_B score for lockbox seed selection (strictly NEVER selecting on EVAL_FINAL!)
        ev_l2_dev_b = evaluate_library_with_compiler_lab(dev_b, l2_rules, base_insts=l0_b["base_insts"])

        ev_l1 = evaluate_library_with_compiler_lab(eval_f, l1_reloaded, base_insts=base_e)
        ev_l2 = evaluate_library_with_compiler_lab(eval_f, l2_rules, base_insts=base_e)
        ev_fb = evaluate_library_with_compiler_lab(eval_f, l1_fresh_b_rules, base_insts=base_e)
        ev_pl = evaluate_library_with_compiler_lab(eval_f, l2_placebo_rules, base_insts=base_e)
        ev_fl = evaluate_library_with_compiler_lab(eval_f, flat_rules, base_insts=base_e)

        seeds_out.append({
            "seed": seed,
            "l1_sha256": l1_sha,
            "l2_sha256": l2_sha,
            "l_flat_sha256": flat_sha,
            "fresh_reload_pid": reload_pid,
            "dev_b_l2_mean_log_gain": float(ev_l2_dev_b["mean_log_gain"]),
            "dev_b_l2_geomean_speedup": float(ev_l2_dev_b["geomean_speedup"]),
            "budget_accounting": budgets,
            "slice_stats": {
                arm_tag: {k: v for k, v in st.items() if k != "turn1_hashes_by_task"}
                for arm_tag, st in slice_pairs
            },
            "rule_counts": {
                "l1": len(l1_reloaded),
                "l2": len(l2_rules),
                "l1_fresh_b": len(l1_fresh_b_rules),
                "l2_placebo": len(l2_placebo_rules),
                "l_flat": len(flat_rules),
            },
            "l2_new_rules": [{"lhs": r.lhs_str, "rhs": r.rhs_str} for r in l2_delta],
            "eval_final": {
                "l1_recursive": ev_l1,
                "l2_recursive": ev_l2,
                "l1_union_fresh_b": ev_fb,
                "l2_placebo_parent": ev_pl,
                "l_flat": ev_fl,
            },
        })
        print(
            f"[k4:seed {si+1}/{n_seeds}] L1={ev_l1['geomean_speedup']:.3f}x L_flat={ev_fl['geomean_speedup']:.3f}x "
            f"L1+freshB={ev_fb['geomean_speedup']:.3f}x L2_placebo={ev_pl['geomean_speedup']:.3f}x "
            f"L2_rec={ev_l2['geomean_speedup']:.3f}x (solve={ev_l2['solved_1p5x']}/36, budget={budgets['l2_recursive']})",
            flush=True,
        )

    cross_seed_t1_distinct = compute_cross_seed_turn1_distinct_ratio(cross_seed_t1_hashes)
    payload = {
        "completed_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "unified_max_tokens": K4_UNIFIED_MAX_TOKENS,
        "n_seeds": n_seeds,
        "dev_per_family": int(args.dev_per_family),
        "samples_per_task": samples_k,
        "max_repair_turns": repair_turns,
        "total_gpu_wall_s": round(total_gpu_s, 2),
        "total_elapsed_s": round(time.perf_counter() - t_all, 2),
        "equal_budget_verified": all_budgets_equal,
        "instrument_audit": {
            "min_distinct_ratio": round(min_distinct, 6),
            "cross_seed_turn1_distinct_ratio": cross_seed_t1_distinct,
            "max_trunc_rate": round(max_trunc, 6),
            "total_raw_think_token_hits": total_think_hits,
            "total_repair_recovered_rules": total_repair_recovered,
            "distinct_pids": len({s["fresh_reload_pid"] for s in seeds_out}),
        },
        "baselines": {
            "l0_base": l0_e,
            "k_enum": kenum_e,
            "l_oracle": ora_e,
        },
        "seeds": seeds_out,
    }
    (ws / "multiseed_results.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


def _resolve_envlab_bin(explicit: str | None = None) -> Path:
    cands: list[Path] = []
    if explicit:
        cands.append(Path(explicit))
    if os.environ.get("ENVLAB_BIN"):
        cands.append(Path(os.environ["ENVLAB_BIN"]))
    cands.append(Path.home() / ".cargo-target" / "release" / "environment-lab")
    cands.append(Path("/workspace/git/OnixResearch/environment-lab/target/release/environment-lab"))
    w = shutil.which("environment-lab")
    if w:
        cands.append(Path(w))
    for p in cands:
        if p.is_file() and os.access(p, os.X_OK):
            return p.resolve()
    raise K4Error("E_LOCKBOX_UNAVAILABLE", "Compiled Rust `environment-lab` binary not found")


def _assert_blind_lockbox_zero_leak(public_tasks: Mapping[str, Any]) -> None:
    tasks = public_tasks.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        raise K4Error("E_LOCKBOX_ZERO_LEAK", "Exported lockbox public tasks missing non-empty `tasks` list")
    forbidden_keys = frozenset({"reference_ssa", "reference_code", "solution", "sealed_answers", "family", "family_id"})
    for t in tasks:
        if not isinstance(t, Mapping):
            raise K4Error("E_LOCKBOX_ZERO_LEAK", "Lockbox task entry must be a JSON object")
        leaked = forbidden_keys.intersection(t.keys())
        if leaked:
            raise K4Error("E_LOCKBOX_ZERO_LEAK", f"Zero-leak violation on {t.get('task_id')}: forbidden keys {sorted(leaked)}")
        if t.get("expected") != {}:
            raise K4Error("E_LOCKBOX_ZERO_LEAK", f"Zero-leak violation on {t.get('task_id')}: expected != {{}}")
        if t.get("hidden_vectors") != []:
            raise K4Error("E_LOCKBOX_ZERO_LEAK", f"Zero-leak violation on {t.get('task_id')}: hidden_vectors != []")


def _rewrite_lockbox_tasks(
    tasks: Sequence[Mapping[str, Any]],
    rules: Sequence[RewriteRule],
) -> list[dict[str, str]]:
    """Fail-closed deterministic rewriting of blind lockbox tasks (zero silent fallback)."""
    items: list[dict[str, str]] = []
    for t in tasks:
        tid = str(t.get("task_id") or "")
        if not tid:
            raise K4Error("E_LOCKBOX_SCHEMA_MISMATCH", "Lockbox task missing non-empty `task_id`")
        sexpr_src = t.get("sexpr") or t.get("expr_sexpr")
        if not isinstance(sexpr_src, str) or not sexpr_src.strip():
            raise K4Error(
                "E_LOCKBOX_SCHEMA_MISMATCH",
                f"Lockbox task {tid!r} missing non-empty `sexpr`/`expr_sexpr` field",
            )
        opt_e, _ = rewrite_expr_fixpoint(parse_sexpr(sexpr_src), rules)
        params = tuple(str(p) for p in (t.get("params") or ("a", "b", "c")))
        fn_name = str(t.get("fn_name") or tid.replace("-", "_"))
        items.append({"task_id": tid, "candidate_ssa": expr_to_noble_ssa(fn_name, params, opt_e)})
    return items


def cmd_lockbox_replicate(args: argparse.Namespace) -> int:
    """Blind single-use `environment-lab` lockbox replication hook for sealed Wave K4 libraries."""
    ws = Path(args.ws_dir).resolve()
    envlab = _resolve_envlab_bin(args.envlab_bin)
    lockbox_kind = str(args.lockbox_kind)
    seal_cmd = f"seal-{lockbox_kind}-lockbox"
    export_cmd = f"export-{lockbox_kind}-tasks"
    grade_cmd = f"grade-{lockbox_kind}-submission"

    help_proc = subprocess.run([str(envlab), "--help"], capture_output=True, text=True, check=False)
    help_text = (help_proc.stdout or "") + "\n" + (help_proc.stderr or "")
    if seal_cmd not in help_text or export_cmd not in help_text or grade_cmd not in help_text:
        if args.allow_pending:
            out = {
                "stage": "lockbox-replicate",
                "status": "PENDING_ENVLAB_SUBCOMMAND",
                "lockbox_kind": lockbox_kind,
                "required_subcommands": [seal_cmd, export_cmd, grade_cmd],
                "envlab_bin": str(envlab),
                "sealed_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
            (ws / "lockbox_replication.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            print(f"[k4:lockbox] PENDING_ENVLAB_SUBCOMMAND ({seal_cmd} not yet in {envlab})", flush=True)
            return 0
        raise K4Error(
            "E_LOCKBOX_UNAVAILABLE",
            f"environment-lab binary {envlab} does not yet expose `{seal_cmd}`/`{export_cmd}`/`{grade_cmd}`",
        )

    ms = json.loads((ws / "multiseed_results.json").read_text(encoding="utf-8"))
    # Select best L2 seed strictly on DEV_B (AGENTS.md §7.5: NEVER select on held-out EVAL_FINAL!)
    best_idx = max(
        range(len(ms["seeds"])),
        key=lambda i: float(ms["seeds"][i]["dev_b_l2_mean_log_gain"]),
    )
    best_seed = ms["seeds"][best_idx]
    lib_dir = ws / "libraries"
    l2_rules, l2_pid = reload_library_fresh_process(lib_dir / f"seed{best_idx}_l2.json", best_seed["l2_sha256"])
    flat_rules, flat_pid = reload_library_fresh_process(lib_dir / f"seed{best_idx}_flat.json", best_seed["l_flat_sha256"])

    lb_root = ws / "lockbox"
    pop_dir = lb_root / "population" / args.lockbox_id
    sealed_dir = lb_root / "protected" / args.lockbox_id
    export_dir = lb_root / "exported" / args.lockbox_id
    grade_dir = lb_root / "graded" / args.lockbox_id
    replay_dir = lb_root / "replay_check" / args.lockbox_id
    lb_root.mkdir(parents=True, exist_ok=True)

    for cmd in (
        [str(envlab), seal_cmd, "--lockbox-id", args.lockbox_id, "--population-dir", str(pop_dir), "--sealed-dir", str(sealed_dir)],
        [str(envlab), export_cmd, "--population-dir", str(pop_dir), "--out-dir", str(export_dir)],
    ):
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise K4Error("E_LOCKBOX_UNAVAILABLE", f"Command failed ({cmd[1]}): {proc.stderr.strip()}")

    pub_path = export_dir / "public_tasks.json"
    if not pub_path.is_file():
        raise K4Error("E_LOCKBOX_SCHEMA_MISMATCH", f"Missing exported public_tasks.json at {pub_path}")
    public_tasks = json.loads(pub_path.read_text(encoding="utf-8"))
    _assert_blind_lockbox_zero_leak(public_tasks)

    # Deterministically rewrite blind tasks (expected == {}) with L0, L_flat, and L2_recursive
    arms_spec = (("l0_base", []), ("l_flat", flat_rules), ("l2_recursive", l2_rules))
    arm_submissions: list[dict[str, Any]] = []
    for arm_name, rules in arms_spec:
        items = _rewrite_lockbox_tasks(public_tasks["tasks"], rules)
        arm_submissions.append({"arm_id": arm_name, "submissions": items})

    sub_path = lb_root / f"{args.lockbox_id}_submission.json"
    sub_path.write_text(
        json.dumps({"lockbox_id": args.lockbox_id, "arms": arm_submissions}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    ledger_path = sealed_dir / "lockbox_ledger.json"

    g_proc = subprocess.run(
        [
            str(envlab), grade_cmd,
            "--submission", str(sub_path),
            "--lockbox-ledger", str(ledger_path),
            "--population-dir", str(pop_dir),
            "--sealed-dir", str(sealed_dir),
            "--out-dir", str(grade_dir),
        ],
        capture_output=True, text=True, check=False,
    )
    if g_proc.returncode != 0:
        raise K4Error("E_LOCKBOX_UNAVAILABLE", f"Lockbox grade failed: {g_proc.stderr.strip()}")

    # Verify single-use 2nd-replay refusal (compiled Rust environment-lab 199595d emits E_LOCKBOX_REPLAY_REFUSED)
    r_proc = subprocess.run(
        [
            str(envlab), grade_cmd,
            "--submission", str(sub_path),
            "--lockbox-ledger", str(ledger_path),
            "--population-dir", str(pop_dir),
            "--sealed-dir", str(sealed_dir),
            "--out-dir", str(replay_dir),
        ],
        capture_output=True, text=True, check=False,
    )
    replay_err = (r_proc.stderr or "") + "\n" + (r_proc.stdout or "")
    second_replay_refused = (r_proc.returncode != 0) and ("E_LOCKBOX_REPLAY_REFUSED" in replay_err)
    if not second_replay_refused:
        raise K4Error(
            "E_LOCKBOX_REPLAY_REFUSED",
            f"Single-use lockbox failed to refuse 2nd replay with E_LOCKBOX_REPLAY_REFUSED (rc={r_proc.returncode})",
        )

    verdict_path = grade_dir / "aggregate_verdict.json"
    if not verdict_path.is_file():
        raise K4Error("E_LOCKBOX_SCHEMA_MISMATCH", f"Missing required aggregate_verdict.json at {verdict_path}")
    agg_verdict = json.loads(verdict_path.read_text(encoding="utf-8"))
    out = {
        "stage": "lockbox-replicate",
        "status": "GRADED",
        "lockbox_id": args.lockbox_id,
        "lockbox_kind": lockbox_kind,
        "selected_seed_index": best_idx,
        "selected_on_split": "DEV_B",
        "l2_reload_pid": l2_pid,
        "flat_reload_pid": flat_pid,
        "second_replay_refused": second_replay_refused,
        "aggregate_verdict": agg_verdict,
        "sealed_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    (ws / "lockbox_replication.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[k4:lockbox] GRADED lockbox={args.lockbox_id} second_replay_refused={second_replay_refused}", flush=True)
    return 0


def cmd_seal_verdict(args: argparse.Namespace) -> int:
    ws = Path(args.ws_dir).resolve()
    s1a = json.loads((ws / "stage1a_cpu_probe.json").read_text(encoding="utf-8"))
    s1b = json.loads((ws / "stage1b_gpu_smoke.json").read_text(encoding="utf-8"))
    ms = json.loads((ws / "multiseed_results.json").read_text(encoding="utf-8"))
    seeds = ms["seeds"]
    n_s = len(seeds)

    def _mean_geo(arm: str) -> float:
        lgs = [float(s["eval_final"][arm]["mean_log_gain"]) for s in seeds]
        return round(math.exp(sum(lgs) / len(lgs)), 5)

    def _mean_solve(arm: str) -> float:
        return round(sum(float(s["eval_final"][arm]["solve_rate"]) for s in seeds) / n_s, 5)

    def _seed_wins(arm_a: str, arm_b: str | None = None, base_lg: float = 0.0) -> tuple[int, int, float]:
        w = l = 0
        for s in seeds:
            va = float(s["eval_final"][arm_a]["mean_log_gain"])
            vb = float(s["eval_final"][arm_b]["mean_log_gain"]) if arm_b else base_lg
            if va > vb + 1e-9:
                w += 1
            elif vb > va + 1e-9:
                l += 1
        return w, l, rg.exact_mcnemar_one_sided(w, l)

    def _task_wins_pooled(arm_a: str, arm_b: str) -> tuple[int, int, float]:
        tids = sorted(seeds[0]["eval_final"][arm_a]["per_task"].keys())
        w = l = 0
        for tid in tids:
            ma = sum(float(s["eval_final"][arm_a]["per_task"][tid]["log_gain"]) for s in seeds) / n_s
            mb = sum(float(s["eval_final"][arm_b]["per_task"][tid]["log_gain"]) for s in seeds) / n_s
            if ma > mb + 1e-9:
                w += 1
            elif mb > ma + 1e-9:
                l += 1
        return w, l, rg.exact_mcnemar_one_sided(w, l)

    l0_lg = float(ms["baselines"]["l0_base"]["mean_log_gain"])
    ke_lg = float(ms["baselines"]["k_enum"]["mean_log_gain"])

    w_l1_l0 = _seed_wins("l1_recursive", None, l0_lg)
    w_l2_l1 = _seed_wins("l2_recursive", "l1_recursive")
    w_l2_fl = _seed_wins("l2_recursive", "l_flat")
    tw_l2_fl = _task_wins_pooled("l2_recursive", "l_flat")
    w_l2_fb = _seed_wins("l2_recursive", "l1_union_fresh_b")
    tw_l2_fb = _task_wins_pooled("l2_recursive", "l1_union_fresh_b")
    w_l2_pl = _seed_wins("l2_recursive", "l2_placebo_parent")
    w_l2_ke = _seed_wins("l2_recursive", None, ke_lg)

    fam_deltas: dict[str, float] = {}
    for fam in K4_FAMILIES:
        d = sum(
            float(s["eval_final"]["l2_recursive"]["by_family"][fam]["mean_log_gain"])
            - float(s["eval_final"]["l1_union_fresh_b"]["by_family"][fam]["mean_log_gain"])
            for s in seeds
        ) / n_s
        fam_deltas[fam] = round(d, 5)
    pos_fams = sum(1 for d in fam_deltas.values() if d > 1e-9)

    inst = ms["instrument_audit"]
    all_sound = all(
        int(s["eval_final"][a]["discrepancy_count"]) == 0
        for s in seeds
        for a in ("l1_recursive", "l2_recursive", "l1_union_fresh_b", "l2_placebo_parent", "l_flat")
    )
    gpu_cap_s = float(args.gpu_cap_s)
    cross_seed_t1_distinct = float(inst.get("cross_seed_turn1_distinct_ratio", 0.0))

    lb_path = ws / "lockbox_replication.json"
    lb_summary = json.loads(lb_path.read_text(encoding="utf-8")) if lb_path.is_file() else None
    lb_status = str(lb_summary.get("status", "MISSING")) if isinstance(lb_summary, Mapping) else "MISSING"
    lb_graded_and_refused = bool(
        isinstance(lb_summary, Mapping)
        and lb_status == "GRADED"
        and bool(lb_summary.get("second_replay_refused", False))
    )

    core_clauses = {
        "stage1a_pass": bool(s1a["stage1a_pass"]),
        "stage1b_pass": bool(s1b["stage1b_pass"]),
        "zero_cranelift_discrepancies": all_sound,
        "equal_budget_verified": bool(ms.get("equal_budget_verified", False)),
        "fresh_process_reload_verified": int(inst["distinct_pids"]) == n_s,
        "l1_beats_l0_all_seeds": w_l1_l0[0] == n_s and w_l1_l0[2] < 0.05,
        "l2_beats_l1_all_seeds": w_l2_l1[0] == n_s and w_l2_l1[2] < 0.05,
        "l2_beats_l_flat": w_l2_fl[0] >= (n_s - 1) and tw_l2_fl[2] < 0.05,
        "l2_beats_l1_union_fresh_b_all_seeds": w_l2_fb[0] == n_s and w_l2_fb[2] < 0.05,
        "l2_beats_l2_placebo_parent_all_seeds": w_l2_pl[0] == n_s and w_l2_pl[2] < 0.05,
        "l2_beats_k_enum_all_seeds": w_l2_ke[0] == n_s and w_l2_ke[2] < 0.05,
        "family_breadth_ge_4_of_6": pos_fams >= 4,
        "instrument_hygiene_pass": (
            inst["max_trunc_rate"] <= 0.05
            and inst["min_distinct_ratio"] >= 0.90
            and (n_s <= 1 or cross_seed_t1_distinct >= 0.90)
            and inst["total_raw_think_token_hits"] == 0
        ),
        "gpu_budget_within_cap": float(ms["total_gpu_wall_s"]) <= gpu_cap_s,
    }
    clauses = {
        **core_clauses,
        "lockbox_graded_and_replay_refused": lb_graded_and_refused,
    }
    if all(clauses.values()):
        verdict = "ARTIFACT_LIBRARY_RSI_CONFIRMED"
    elif all(core_clauses.values()) and lb_status == "PENDING_ENVLAB_SUBCOMMAND":
        verdict = "ARTIFACT_LIBRARY_RSI_EVAL_CONFIRMED_LOCKBOX_PENDING"
    else:
        verdict = "HOLD_INVESTIGATE"

    final_rec = {
        "wave": "Wave K4-CompilerLib-RSI",
        "sealed_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "verdict": verdict,
        "clauses": clauses,
        "arm_geomean_speedups": {
            "l0_base": ms["baselines"]["l0_base"]["geomean_speedup"],
            "k_enum": ms["baselines"]["k_enum"]["geomean_speedup"],
            "l1_recursive": _mean_geo("l1_recursive"),
            "l_flat": _mean_geo("l_flat"),
            "l1_union_fresh_b": _mean_geo("l1_union_fresh_b"),
            "l2_placebo_parent": _mean_geo("l2_placebo_parent"),
            "l2_recursive": _mean_geo("l2_recursive"),
            "l_oracle": ms["baselines"]["l_oracle"]["geomean_speedup"],
        },
        "arm_solve_rates_1p5x": {
            "l0_base": ms["baselines"]["l0_base"]["solve_rate"],
            "k_enum": ms["baselines"]["k_enum"]["solve_rate"],
            "l1_recursive": _mean_solve("l1_recursive"),
            "l_flat": _mean_solve("l_flat"),
            "l1_union_fresh_b": _mean_solve("l1_union_fresh_b"),
            "l2_placebo_parent": _mean_solve("l2_placebo_parent"),
            "l2_recursive": _mean_solve("l2_recursive"),
            "l_oracle": ms["baselines"]["l_oracle"]["solve_rate"],
        },
        "contrasts": {
            "l1_vs_l0_seeds": {"wins": w_l1_l0[0], "losses": w_l1_l0[1], "p1": w_l1_l0[2]},
            "l2_vs_l1_seeds": {"wins": w_l2_l1[0], "losses": w_l2_l1[1], "p1": w_l2_l1[2]},
            "l2_vs_l_flat_seeds": {"wins": w_l2_fl[0], "losses": w_l2_fl[1], "p1": w_l2_fl[2]},
            "l2_vs_l_flat_tasks36": {"wins": tw_l2_fl[0], "losses": tw_l2_fl[1], "p1": tw_l2_fl[2]},
            "l2_vs_fresh_b_seeds": {"wins": w_l2_fb[0], "losses": w_l2_fb[1], "p1": w_l2_fb[2]},
            "l2_vs_fresh_b_tasks36": {"wins": tw_l2_fb[0], "losses": tw_l2_fb[1], "p1": tw_l2_fb[2]},
            "l2_vs_placebo_seeds": {"wins": w_l2_pl[0], "losses": w_l2_pl[1], "p1": w_l2_pl[2]},
            "l2_vs_k_enum_seeds": {"wins": w_l2_ke[0], "losses": w_l2_ke[1], "p1": w_l2_ke[2]},
        },
        "family_deltas_l2_vs_fresh_b": fam_deltas,
        "positive_families_over_fresh_b": pos_fams,
        "instrument_audit": inst,
        "total_gpu_wall_s": ms["total_gpu_wall_s"],
        "gpu_cap_s": gpu_cap_s,
        "lockbox_replication": lb_summary,
    }
    (ws / "final_k4_verdict.json").write_text(json.dumps(final_rec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[k4:seal] VERDICT={verdict} speedups={final_rec['arm_geomean_speedups']} clauses={clauses}", flush=True)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Wave K4-CompilerLib-RSI Runner")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1a = sub.add_parser("stage1a")
    p1a.add_argument("--ws-dir", required=True)
    p1a.add_argument("--dev-per-family", type=int, default=2)

    p1b = sub.add_parser("stage1b")
    p1b.add_argument("--ws-dir", required=True)
    p1b.add_argument("--dev-per-family", type=int, default=2)

    pm = sub.add_parser("run-multiseed")
    pm.add_argument("--ws-dir", required=True)
    pm.add_argument("--seeds", type=int, default=6)
    pm.add_argument("--dev-per-family", type=int, default=2)
    pm.add_argument("--samples-per-task", type=int, default=1)
    pm.add_argument("--max-repair-turns", type=int, default=1)

    plb = sub.add_parser("lockbox-replicate")
    plb.add_argument("--ws-dir", required=True)
    plb.add_argument("--lockbox-id", default="envlab-k4-compilerlib-v1")
    plb.add_argument("--lockbox-kind", default="k4-compilerlib")
    plb.add_argument("--envlab-bin", default=None)
    plb.add_argument("--allow-pending", action="store_true")

    ps = sub.add_parser("seal-verdict")
    ps.add_argument("--ws-dir", required=True)
    ps.add_argument("--gpu-cap-s", type=float, default=1800.0)

    ns = ap.parse_args(argv)
    return {
        "stage1a": cmd_stage1a,
        "stage1b": cmd_stage1b,
        "run-multiseed": cmd_run_multiseed,
        "lockbox-replicate": cmd_lockbox_replicate,
        "seal-verdict": cmd_seal_verdict,
    }[ns.cmd](ns)


if __name__ == "__main__":
    raise SystemExit(main())

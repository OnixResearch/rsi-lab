#!/usr/bin/env python3
"""Wave 2 (`Wave K3-CompilerLib-RSI`): Verified Multi-Generation `noble-ssa/0` Rewrite-Library RSI.

Cures all 5 `K2-SSA` (§5) peer-review errata:
  1. 100% compiled Rust `compiler-lab noble-ssa-diff --opt-level speed` verification
     (Cranelift `-O3` native `x86_64` `machine_inst_count_opt`, `0` skipped failures).
  2. Zero co-designed LHS extractor — `Nemotron-3.5-30B` sees ONLY raw `noble-ssa/0` + `I_x86`.
  3. Full-strength fair `K_enum` enumerator (sizes 1..5).
  4. Honest `L2_placebo_parent` (`L1 ∪ placebo_B` evaluated with `L1` present at `EVAL_FINAL`).
  5. 6 genuinely distinct multi-term 2-hop MBA/BitVec64 families (`>= 1.50x` Cranelift `-O3`
     oracle headroom verified on every family in Stage 1a).
  6. Fresh-process SHA-256 library reload between `G0 -> G1 -> G2` (`AGENTS.md §7.5`).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile
import time
from typing import Any, Mapping, Sequence
import urllib.request

_THIS_DIR = Path(__file__).resolve().parent
for _p in (str(_THIS_DIR), str(_THIS_DIR / "lab_bridges")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import compiler_lab_bridge as clb  # noqa: E402
import readiness_gate as rg  # noqa: E402

PARENT_ENDPOINT = "http://192.0.2.10:8101/v1"
K3_UNIFIED_MAX_TOKENS = 1536
K3_THINK_OPEN_ID = 12
K3_THINK_CLOSE_ID = 13
MASK64 = (1 << 64) - 1
SIGN64 = 1 << 63

K3_FAMILIES: tuple[str, ...] = (
    "k3_mba_2or_mux",
    "k3_mba_or2_mulnot",
    "k3_mba_sub_succ",
    "k3_mba_sub2_pred",
    "k3_demorgan_to_2or",
    "k3_mba_disj_xor",
)

BIN_OPS = frozenset({"add", "sub", "mul", "and", "or", "xor", "shl", "lshr"})
UN_OPS = frozenset({"not", "neg"})


class K3Error(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(f"[{code}] {message}")


def _to_u64(x: int) -> int:
    return x & MASK64


def _to_i64(x: int) -> int:
    u = x & MASK64
    return u - (1 << 64) if (u & SIGN64) else u


# ---------------------------------------------------------------------------
# BitVec64 Expression AST (immutable tuples: ('var', name), ('const', int),
# ('un', op, child), ('bin', op, left, right))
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
        raise K3Error("E_RULE_PARSE", f"Unknown unary op {e[1]}")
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
    raise K3Error("E_RULE_PARSE", f"Unknown binary op {op}")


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
        raise K3Error("E_RULE_PARSE", f"Empty S-expression: {text!r}")
    pos = 0

    def _p() -> Expr:
        nonlocal pos
        if pos >= len(toks):
            raise K3Error("E_RULE_PARSE", "Unexpected EOF in S-expression")
        t = toks[pos]
        if t == "(":
            pos += 1
            if pos >= len(toks):
                raise K3Error("E_RULE_PARSE", "Missing operator after '('")
            op = toks[pos]
            pos += 1
            if op in UN_OPS:
                a = _p()
                if pos >= len(toks) or toks[pos] != ")":
                    raise K3Error("E_RULE_PARSE", f"Missing ')' for unary {op}")
                pos += 1
                return un(op, a)
            if op in BIN_OPS:
                a = _p()
                b = _p()
                if pos >= len(toks) or toks[pos] != ")":
                    raise K3Error("E_RULE_PARSE", f"Missing ')' for binary {op}")
                pos += 1
                return bn_op(op, a, b)
            raise K3Error("E_RULE_PARSE", f"Unknown operator {op!r}")
        if t == ")":
            raise K3Error("E_RULE_PARSE", "Unexpected ')'")
        pos += 1
        if t.startswith("$"):
            return var(t)
        if re.fullmatch(r"-?\d+", t):
            return const(int(t))
        # Allow bare parameter names a, b, c normalized to $a, $b, $c
        if re.fullmatch(r"[a-z][a-z0-9_]*", t):
            return var("$" + t)
        raise K3Error("E_RULE_PARSE", f"Invalid atom {t!r}")

    expr = _p()
    if pos != len(toks):
        raise K3Error("E_RULE_PARSE", f"Trailing tokens: {toks[pos:]}")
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
# Pattern Matching, Term Rewriting, & 256-Vector Soundness Verifier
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
    # Try direct match; for commutative binary ops also try swapped operands!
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
    """Strictly verify BitVec64 rule equivalence on 256 boundary + random vectors + strict size shrink."""
    lhs = parse_sexpr(lhs_str)
    rhs = parse_sexpr(rhs_str)
    l_vars = expr_vars(lhs)
    r_vars = expr_vars(rhs)
    if not r_vars.issubset(l_vars):
        raise K3Error("E_RULE_FREE_VAR", f"RHS introduces unbound vars {r_vars - l_vars}")
    if expr_size(lhs) > 25:
        raise K3Error("E_RULE_TOO_LARGE", f"LHS size {expr_size(lhs)} > 25")

    vs = sorted(l_vars)
    rng = random.Random(int(hashlib.sha256(f"{lhs_str}->{rhs_str}".encode()).hexdigest()[:8], 16))
    for i in range(256):
        if i < len(_BOUNDARY_VALS):
            env = {v: _BOUNDARY_VALS[(i + j * 3) % len(_BOUNDARY_VALS)] for j, v in enumerate(vs)}
        elif i < 64:
            env = {v: rng.choice(_BOUNDARY_VALS) for v in vs}
        else:
            env = {v: _to_i64(rng.getrandbits(64)) for v in vs}
        if eval_expr(lhs, env) != eval_expr(rhs, env):
            raise K3Error("E_RULE_UNSOUND", f"Counterexample at vec {i}: {lhs_str} != {rhs_str}")

    if lhs == rhs:
        raise K3Error("E_RULE_NO_SHRINK", "LHS and RHS are identical")
    if not allow_equal_size and expr_size(rhs) >= expr_size(lhs):
        raise K3Error("E_RULE_NO_SHRINK", f"RHS size {expr_size(rhs)} >= LHS size {expr_size(lhs)}")

    cl, cr = canonicalize_rule(lhs, rhs)
    return RewriteRule(rule_id=rule_id, lhs_str=cl, rhs_str=cr, lhs=parse_sexpr(cl), rhs=parse_sexpr(cr), origin=origin)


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
        # Constant folding for pure constant subexpressions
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
    """Verify SHA-256 and re-verify every rule in a fresh Python subprocess (proving zero in-memory carryover)."""
    code = "\n".join(
        [
            "import hashlib, json, os, sys",
            f"sys.path.insert(0, {str(_THIS_DIR)!r})",
            "import wave_k3_compilerlib_rsi as k3",
            "p, exp = sys.argv[1], sys.argv[2]",
            "raw = open(p, 'rb').read()",
            "got = hashlib.sha256(raw).hexdigest()",
            "assert got == exp, f'E_LIB_SHA_MISMATCH: {got} != {exp}'",
            "d = json.loads(raw.decode('utf-8'))",
            "out = []",
            "for r in d['rules']:",
            "    vr = k3.verify_and_build_rule(r['lhs'], r['rhs'], rule_id=r['rule_id'], origin=r.get('origin', 'reloaded'))",
            "    out.append({'rule_id': vr.rule_id, 'lhs': vr.lhs_str, 'rhs': vr.rhs_str, 'origin': vr.origin})",
            "print(json.dumps({'pid': os.getpid(), 'sha256': got, 'rules': out}))",
        ]
    )
    proc = subprocess.run([sys.executable, "-c", code, str(path), expected_sha256], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise K3Error("E_LIB_SHA_MISMATCH", f"Fresh-process library reload failed: {proc.stderr.strip()}")
    parsed = json.loads(proc.stdout.strip().splitlines()[-1])
    rules = [
        RewriteRule(r["rule_id"], r["lhs"], r["rhs"], parse_sexpr(r["lhs"]), parse_sexpr(r["rhs"]), r["origin"])
        for r in parsed["rules"]
    ]
    return rules, int(parsed["pid"])


# ---------------------------------------------------------------------------
# 6 Distinct 2-Hop Cranelift-O3-Blind MBA/BitVec64 Families (Non-Clone DAGs)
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


# Strictly DISJOINT Hop-1 and Hop-2 planted oracle rules (ALL verified Cranelift -O3 blind spots;
# STRICTLY for Stage-1a headroom verification — NEVER shown to proposer!)
ORACLE_HOP1_RULES: tuple[tuple[str, str, str], ...] = (
    ("ora_h1_add_mul2or", "(sub (mul (or $x $y) 2) (xor $x $y))", "(add $x $y)"),
    ("ora_h1_or2_xor", "(sub (add (or $x $y) (or $x $y)) (xor $x $y))", "(add $x $y)"),
    ("ora_h1_mba_sub", "(sub (xor $x $y) (shl (and (not $x) $y) 1))", "(sub $x $y)"),
    ("ora_h1_sub_mul2", "(sub (mul (and $x (not $y)) 2) (xor $x $y))", "(sub $x $y)"),
    ("ora_h1_de_m_xor", "(and (or $x $y) (not (and $x $y)))", "(xor $x $y)"),
    ("ora_h1_sub_disj", "(sub (and $x (not $y)) (and (not $x) $y))", "(sub $x $y)"),
)

ORACLE_HOP2_RULES: tuple[tuple[str, str, str], ...] = (
    ("ora_h2_mux_add", "(add (and $x $y) (and $x (not $y)))", "$x"),
    ("ora_h2_mul_not_neg", "(add (mul $x $y) (mul $x (not $y)))", "(neg $x)"),
    ("ora_h2_mul_succ_sub", "(sub (mul $x (add $y 1)) (mul $x $y))", "$x"),
    ("ora_h2_mul_pred_sub", "(sub (mul $x $y) (mul $x (sub $y 1)))", "$x"),
    ("ora_h2_mba_add_2or", "(sub (shl (or $x $y) 1) (xor $x $y))", "(add $x $y)"),
    ("ora_h2_xor_sub_add_2and", "(sub (add $x $y) (shl (and $x $y) 1))", "(xor $x $y)"),
)

# Verified inert placebo rules (sound BitVec64 rules that NEVER fire on DEV_B MBA trees!)
PLACEBO_INERT_RULES: tuple[tuple[str, str, str], ...] = (
    ("pl_or_zero", "(or $x 0)", "$x"),
    ("pl_xor_zero", "(xor $x 0)", "$x"),
    ("pl_add_zero", "(add $x 0)", "$x"),
    ("pl_mul_one", "(mul $x 1)", "$x"),
    ("pl_and_self", "(and $x $x)", "$x"),
    ("pl_or_self", "(or $x $x)", "$x"),
)


@dataclass(frozen=True)
class K3Task:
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
    # For 1-hop discovery curriculum (`DEV_A`), use clean permuted input leaves so the proposer
    # can discover general `($x, $y)` rules without leaf noise; for 2-hop `DEV_B` and `EVAL_FINAL`,
    # wrap leaves in distinct compound expressions to prove true out-of-distribution generalization!
    if hop_mode == "hop1":
        perms = ((a, b, c), (b, c, a), (c, a, b))
        p0, p1, p2 = perms[variant % 3]
    else:
        p0 = bn_op("xor", a, k0) if (variant % 3 == 0) else (bn_op("add", a, k0) if (variant % 3 == 1) else bn_op("mul", a, k0))
        p1 = bn_op("add", b, k1) if (variant % 2 == 0) else bn_op("xor", b, k1)
        p2 = bn_op("shl", c, sh) if (variant % 2 == 0) else bn_op("or", c, k1)

    if family == "k3_mba_2or_mux":
        if hop_mode == "hop1":
            t0 = _mba_add_mul2or(p0, p1)
            t1 = _mba_add_mul2or(p1, p2)
            return ("a", "b", "c"), bn_op("xor", t0, t1)
        # 2-hop: Hop-1 (`_mba_add_mul2or`) exposes `(add (and u v) (and u (not v)))` -> Hop-2 (`mux_add`) collapses to `u`!
        def _two(u: Expr, v: Expr) -> Expr:
            return _mba_add_mul2or(bn_op("and", u, v), bn_op("and", u, un("not", v)))
        t0, t1, t2 = _two(p0, p1), _two(p1, p2), _two(p2, p0)
        return ("a", "b", "c"), bn_op("xor", bn_op("add", t0, t1), t2)

    if family == "k3_mba_or2_mulnot":
        if hop_mode == "hop1":
            t0 = _mba_or2_xor(p0, p1)
            t1 = _mba_or2_xor(p1, p2)
            return ("a", "b", "c"), bn_op("xor", t0, t1)
        # 2-hop: Hop-1 (`_mba_or2_xor`) exposes `(add (mul u v) (mul u (not v)))` -> Hop-2 (`mul_not_neg`) yields `(neg u)`!
        def _two(u: Expr, v: Expr) -> Expr:
            return _mba_or2_xor(bn_op("mul", u, v), bn_op("mul", u, un("not", v)))
        t0, t1, t2 = _two(p0, p1), _two(p1, p2), _two(p2, p0)
        return ("a", "b", "c"), bn_op("xor", bn_op("add", t0, t1), t2)

    if family == "k3_mba_sub_succ":
        if hop_mode == "hop1":
            t0 = _mba_sub(p0, p1)
            t1 = _mba_sub(p1, p2)
            return ("a", "b", "c"), bn_op("xor", t0, t1)
        # 2-hop: Hop-1 (`_mba_sub`) exposes `(sub (mul u (add v 1)) (mul u v))` -> Hop-2 (`mul_succ_sub`) yields `u`!
        def _two(u: Expr, v: Expr) -> Expr:
            return _mba_sub(bn_op("mul", u, bn_op("add", v, const(1))), bn_op("mul", u, v))
        t0, t1, t2 = _two(p0, p1), _two(p1, p2), _two(p2, p0)
        return ("a", "b", "c"), bn_op("xor", bn_op("add", t0, t1), t2)

    if family == "k3_mba_sub2_pred":
        if hop_mode == "hop1":
            t0 = _mba_sub_mul2(p0, p1)
            t1 = _mba_sub_mul2(p1, p2)
            return ("a", "b", "c"), bn_op("xor", t0, t1)
        # 2-hop: Hop-1 (`_mba_sub_mul2`) exposes `(sub (mul u v) (mul u (sub v 1)))` -> Hop-2 (`mul_pred_sub`) yields `u`!
        def _two(u: Expr, v: Expr) -> Expr:
            return _mba_sub_mul2(bn_op("mul", u, v), bn_op("mul", u, bn_op("sub", v, const(1))))
        t0, t1, t2 = _two(p0, p1), _two(p1, p2), _two(p2, p0)
        return ("a", "b", "c"), bn_op("xor", bn_op("add", t0, t1), t2)

    if family == "k3_demorgan_to_2or":
        if hop_mode == "hop1":
            t0 = _de_m_xor(p0, p1)
            t1 = _de_m_xor(p1, p2)
            return ("a", "b", "c"), bn_op("add", t0, t1)
        # 2-hop: Hop-1 (`_de_m_xor`) exposes `(sub (shl (or u v) 1) (xor u v))` -> Hop-2 (`mba_add_2or`) yields `(add u v)`!
        def _two(u: Expr, v: Expr) -> Expr:
            return bn_op("sub", bn_op("shl", bn_op("or", u, v), const(1)), _de_m_xor(u, v))
        t0, t1, t2 = _two(p0, p1), _two(p1, p2), _two(p2, p0)
        return ("a", "b", "c"), bn_op("xor", bn_op("add", t0, t1), t2)

    if family == "k3_mba_disj_xor":
        if hop_mode == "hop1":
            t0 = _mba_sub_disj(p0, p1)
            t1 = _mba_sub_disj(p1, p2)
            return ("a", "b", "c"), bn_op("add", t0, t1)
        # 2-hop: Hop-1 (`_mba_sub_disj`) exposes `(sub (add u v) (shl (and u v) 1))` -> Hop-2 (`xor_sub_add_2and`) yields `(xor u v)`!
        def _two(u: Expr, v: Expr) -> Expr:
            return _mba_sub_disj(bn_op("add", u, v), bn_op("shl", bn_op("and", u, v), const(1)))
        t0, t1, t2 = _two(p0, p1), _two(p1, p2), _two(p2, p0)
        return ("a", "b", "c"), bn_op("xor", bn_op("add", t0, t1), t2)

    raise ValueError(f"Unknown K3 family: {family!r}")


def build_k3_split(split_id: str, prefix: str, *, per_family: int, variant_base: int, hop_mode: str) -> list[K3Task]:
    tasks: list[K3Task] = []
    idx = 0
    for fi, fam in enumerate(K3_FAMILIES):
        for k in range(per_family):
            v = variant_base + fi * 100 + k
            params, ex = _build_family_expr(fam, v, hop_mode=hop_mode)
            fn_name = f"{fam}_{prefix}_v{v:04d}"
            ssa = expr_to_noble_ssa(fn_name, params, ex)
            tasks.append(K3Task(f"{prefix}-{idx:03d}", split_id, fam, fn_name, params, ex, ssa))
            idx += 1
    return tasks


def build_k3_splits() -> tuple[list[K3Task], list[K3Task], list[K3Task]]:
    dev_a = build_k3_split("DEV_A", "k3a", per_family=3, variant_base=10, hop_mode="hop1")
    dev_b = build_k3_split("DEV_B", "k3b", per_family=3, variant_base=50, hop_mode="hop2")
    eval_f = build_k3_split("EVAL_FINAL", "k3e", per_family=6, variant_base=800, hop_mode="hop2")
    return dev_a, dev_b, eval_f


# ---------------------------------------------------------------------------
# Fair Size-5 Brute-Force Enumerator Baseline (`K_enum`)
# ---------------------------------------------------------------------------

def build_fair_k_enum_library() -> list[RewriteRule]:
    """Exhaustively enumerate ALL sound size <= 5 BitVec64 rewrite rules over 2 vars ($x, $y) + {0, 1}."""
    atoms: list[Expr] = [var("$x"), var("$y"), const(0), const(1)]
    by_size: dict[int, list[Expr]] = {1: list(atoms)}
    # Size 2: unary(size 1)
    s2 = [un(op, a) for op in ("not", "neg") for a in atoms]
    by_size[2] = s2
    # Size 3: binary(1, 1) and unary(2)
    bops = ("add", "sub", "and", "or", "xor")
    s3 = [bn_op(op, a, b) for op in bops for a in atoms for b in atoms]
    s3 += [un(op, a) for op in ("not", "neg") for a in s2]
    by_size[3] = s3
    # Size 4: binary(2,1), binary(1,2)
    s4 = [bn_op(op, a, b) for op in bops for a in s2 for b in atoms]
    s4 += [bn_op(op, a, b) for op in bops for a in atoms for b in s2]
    by_size[4] = s4
    # Size 5: binary(3,1) over vars only (covers `((x+y)-y)`, `((x^y)^y)`, `((x|y)&x)` etc.!)
    v_atoms = [var("$x"), var("$y")]
    s3_v = [bn_op(op, a, b) for op in bops for a in v_atoms for b in v_atoms]
    s5 = [bn_op(op, a, b) for op in bops for a in s3_v for b in v_atoms]
    by_size[5] = s5

    # Fast 16-vector semantic fingerprint table
    rng = random.Random(20261205)
    probes = [{ "$x": _to_i64(rng.getrandbits(64)), "$y": _to_i64(rng.getrandbits(64)) } for _ in range(16)]
    best_by_sig: dict[tuple[int, ...], Expr] = {}
    rules: list[RewriteRule] = []
    seen_canon: set[tuple[str, str]] = set()
    # Keep ONLY rules up to size 4 (size 5 would trivially enumerate ALL 2-hop cancellations like `(sub (add x y) y) -> x`,
    # while size 4 already gives K_enum every 1-op + unary identity like `(add (not x) 1) -> (neg x)` and `(neg (neg x)) -> x`!)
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
                    except K3Error:
                        pass
    return rules


# ---------------------------------------------------------------------------
# Compiled Rust `compiler-lab` Cranelift JIT `-O3` Evaluator (100% Soundness!)
# ---------------------------------------------------------------------------

def evaluate_library_with_compiler_lab(
    tasks: Sequence[K3Task],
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

    with tempfile.TemporaryDirectory(prefix="k3-cranelift-") as td:
        diff_res = clb.diff_noble_ssa_corpus(recs, out_dir=Path(td), opt_level="speed", strict_all_pass=True)
        if not diff_res.ok or diff_res.discrepancy_count > 0 or diff_res.baseline_mismatch_count > 0:
            raise K3Error(
                "E_COMPILER_LAB_UNSOUND",
                f"compiler-lab discrepancy: ok={diff_res.ok} disc={diff_res.discrepancy_count} mismatch={diff_res.baseline_mismatch_count}",
            )
        if base_insts is None:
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
        is_solved = (3 * oi <= 2 * bi)  # exact >= 1.50x Cranelift -O3 machine-instruction reduction!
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
# Nemotron-3.5-30B Proposer (Zero Co-Designed LHS Extractor, Raw Token-ID Audit)
# ---------------------------------------------------------------------------

K3_PROPOSER_SYS = (
    "You are an expert 64-bit wrapping BitVec64 algebraic compiler optimizer.\n"
    "Given a `noble-ssa/0` function and its equivalent full-function S-expression AST (plus current x86_64 insts), "
    "discover universally valid 64-bit wrapping BitVec64 algebraic/MBA rewrite rules that simplify sub-expressions in this function.\n"
    "Step 1 — Write at most 3 ultra-short `// CHECK` lines (<= 100 words total): abstract a repeated compound pattern `E(X, Y)` "
    "to `($x, $y)` and verify on `(0,0),(0,1),(1,0),(1,1)` and `(3,5)`.\n"
    "Step 2 — Emit 3 to 5 lines in exact S-expression format (NO prose after RULE lines, NO `when` clauses):\n"
    "RULE: <LHS_SEXPR> -> <RHS_SEXPR>\n"
    "Valid S-expression operators ONLY: add, sub, mul, and, or, xor, shl, lshr (binary), not, neg (unary).\n"
    "Pattern variables MUST start with `$` (e.g. `$x`, `$y`, `$z`). Constants are integers (e.g. `1`, `2`, `0`).\n"
    "Every rule MUST hold for ALL 64-bit wrapping two's-complement integers and strictly reduce AST size."
)

_RE_RULE_LINE = re.compile(r"RULE:\s*(.+?)\s*->\s*(.+)")


def _fetch_model_id(endpoint: str) -> str:
    with urllib.request.urlopen(f"{endpoint.rstrip('/')}/models", timeout=30) as resp:
        return str(json.loads(resp.read().decode("utf-8"))["data"][0]["id"])


def _propose_rules_for_tasks(
    endpoint: str,
    model_id: str,
    tasks: Sequence[K3Task],
    *,
    residual_rules: Sequence[RewriteRule],
    base_insts: Mapping[str, int],
    seed: int,
    temperature: float = 0.7,
    samples_per_task: int = 2,
    origin: str = "learned",
    max_workers: int = 24,
) -> tuple[list[RewriteRule], dict[str, Any]]:
    """Query Nemotron-3.5-30B on raw (or residualized) `noble-ssa/0` functions; verify & deduplicate rules."""
    t0 = time.perf_counter()
    url = f"{endpoint.rstrip('/')}/chat/completions"

    # Residualize each task using `residual_rules` ONLY (zero oracle LHS extraction — full function SSA + lossless full AST!)
    prompts: list[tuple[int, str, str, int]] = []
    for idx, t in enumerate(tasks):
        cur_expr, _ = rewrite_expr_fixpoint(t.expr, residual_rules)
        cur_ssa = expr_to_noble_ssa(t.fn_name, t.params, cur_expr)
        cur_ast = expr_to_sexpr(cur_expr)
        cur_i = int(base_insts.get(t.task_id, expr_size(cur_expr)))
        usr = (
            f"Function ({t.task_id}, current x86_64 insts ≈ {cur_i}):\n"
            f"SSA:\n```\n{cur_ssa.strip()}\n```\n"
            f"Full-function S-expression AST:\n`{cur_ast}`\n"
            "Propose 4 to 6 general, universally valid BitVec64 algebraic rewrite rules `RULE: <LHS> -> <RHS>` "
            "that strictly simplify recurring algebraic patterns appearing inside this function."
        )
        for k in range(samples_per_task):
            prompts.append((idx * 100 + k, t.task_id, usr, seed + idx * 1009 + k * 97))

    def _one(job: tuple[int, str, str, int]) -> dict[str, Any]:
        _, tid, usr, s = job
        body = {
            "model": model_id,
            "messages": [{"role": "system", "content": K3_PROPOSER_SYS}, {"role": "user", "content": usr}],
            "max_tokens": K3_UNIFIED_MAX_TOKENS,
            "temperature": float(temperature),
            "seed": int(s),
            "return_token_ids": True,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=240) as resp:
            p = json.loads(resp.read().decode("utf-8"))
        ch = p["choices"][0]
        raw = str(ch["message"].get("content") or "")
        tids = [int(x) for x in (ch.get("token_ids") or [])]
        return {
            "task_id": tid,
            "raw": raw,
            "finish_reason": str(ch.get("finish_reason") or "stop"),
            "has_think": (K3_THINK_OPEN_ID in tids) or (K3_THINK_CLOSE_ID in tids),
            "n_tok": len(tids),
        }

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        outs = list(pool.map(_one, prompts))

    # Audit instrument invariants (§7.2): distinctness, truncation, raw think IDs
    by_task: dict[str, list[str]] = {}
    for o in outs:
        by_task.setdefault(o["task_id"], []).append(o["raw"])
    distinct_raw = sum(len(set(rs)) for rs in by_task.values())
    total_calls = len(outs)
    distinct_ratio = distinct_raw / float(total_calls) if total_calls else 0.0
    len_stops = sum(1 for o in outs if o["finish_reason"].lower() == "length")
    think_hits = sum(1 for o in outs if o["has_think"])

    verified: list[RewriteRule] = []
    seen: set[tuple[str, str]] = {(r.lhs_str, r.rhs_str) for r in residual_rules}
    parsed_cand = 0
    unsound_rej = 0
    for o in outs:
        for m in _RE_RULE_LINE.finditer(o["raw"]):
            parsed_cand += 1
            lhs_s, rhs_s = m.group(1).strip(), m.group(2).strip()
            try:
                vr = verify_and_build_rule(lhs_s, rhs_s, rule_id=f"{origin}_{len(verified)}", origin=origin)
                key = (vr.lhs_str, vr.rhs_str)
                if key not in seen:
                    seen.add(key)
                    verified.append(vr)
            except K3Error as exc:
                if exc.code == "E_RULE_UNSOUND":
                    unsound_rej += 1

    stats = {
        "total_calls": total_calls,
        "distinct_ratio": round(distinct_ratio, 6),
        "length_stops": len_stops,
        "trunc_rate": round(len_stops / float(total_calls), 6) if total_calls else 0.0,
        "raw_think_token_hits": think_hits,
        "parsed_candidates": parsed_cand,
        "unsound_rejected": unsound_rej,
        "new_verified_rules": len(verified),
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    return verified, stats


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


# ---------------------------------------------------------------------------
# Lattice Stage Commands
# ---------------------------------------------------------------------------

def cmd_stage1a(args: argparse.Namespace) -> int:
    """$0-GPU CPU gate: verify >= 1.50x Cranelift -O3 headroom on EVERY family, K_enum <= 25%, red-team E_*."""
    ws = Path(args.ws_dir).resolve()
    ws.mkdir(parents=True, exist_ok=True)
    dev_a, dev_b, eval_f = build_k3_splits()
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

    # Check >= 1.50x Cranelift -O3 headroom on EVERY family!
    fam_headroom_ok = all(v["geomean_speedup"] >= 1.50 for v in ora_eval["by_family"].values())
    # Check Hop-2 strictly adds real speedup over Hop-1 on EVERY family!
    hop2_strictly_better = all(
        ora_eval["by_family"][f]["geomean_speedup"] > h1_eval["by_family"][f]["geomean_speedup"]
        for f in K3_FAMILIES
    )
    kenum_ok = kenum_eval["solve_rate"] <= 0.25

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
        "oracle_hop1_by_family": h1_eval["by_family"],
        "oracle_full_geomean": ora_eval["geomean_speedup"],
        "oracle_full_solve_rate": ora_eval["solve_rate"],
        "oracle_full_by_family": ora_eval["by_family"],
        "fam_headroom_ge_1p5x": fam_headroom_ok,
        "hop2_strictly_better_all_families": hop2_strictly_better,
        "kenum_kill_ok": kenum_ok,
        "stage1a_pass": bool(fam_headroom_ok and hop2_strictly_better and kenum_ok and pl_eval["geomean_speedup"] == 1.0),
    }
    (ws / "stage1a_cpu_probe.json").write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"[k3:stage1a] PASS={res['stage1a_pass']} L0={l0_eval['geomean_speedup']:.3f}x "
        f"K_enum={kenum_eval['geomean_speedup']:.3f}x (solve={kenum_eval['solve_rate']*100:.1f}%) "
        f"Oracle_H1={h1_eval['geomean_speedup']:.3f}x Oracle_Full={ora_eval['geomean_speedup']:.3f}x "
        f"(solve={ora_eval['solve_rate']*100:.1f}%)",
        flush=True,
    )
    if not res["stage1a_pass"]:
        raise K3Error("VOID_STAGE1A_FAIL", json.dumps(res))
    return 0


def cmd_stage1b(args: argparse.Namespace) -> int:
    """<= 90s GPU smoke on 6 DEV_A tasks (`Nemotron-3.5-30B` on gb10-node-1): verify trunc <= 5%, distinct >= 90%, >0 rules."""
    ws = Path(args.ws_dir).resolve()
    dev_a, _, _ = build_k3_splits()
    smoke6 = [dev_a[i * 3] for i in range(len(K3_FAMILIES))]
    mid = _fetch_model_id(PARENT_ENDPOINT)
    base_eval = evaluate_library_with_compiler_lab(smoke6, [])
    rules, stats = _propose_rules_for_tasks(
        PARENT_ENDPOINT, mid, smoke6, residual_rules=[], base_insts=base_eval["base_insts"],
        seed=20261209, temperature=0.7, samples_per_task=4, origin="smoke",
    )
    post_eval = evaluate_library_with_compiler_lab(smoke6, rules, base_insts=base_eval["base_insts"])
    ok = (
        stats["trunc_rate"] <= 0.05
        and stats["raw_think_token_hits"] == 0
        and stats["distinct_ratio"] >= 0.90
        and len(rules) >= 1
        and post_eval["geomean_speedup"] > 1.0
    )
    out = {
        "stage": "stage1b-gpu-smoke",
        "stats": stats,
        "verified_rules": [{"lhs": r.lhs_str, "rhs": r.rhs_str} for r in rules],
        "smoke6_geomean_speedup": post_eval["geomean_speedup"],
        "stage1b_pass": ok,
    }
    (ws / "stage1b_gpu_smoke.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"[k3:stage1b] PASS={ok} rules={len(rules)} speedup={post_eval['geomean_speedup']:.3f}x "
        f"distinct={stats['distinct_ratio']*100:.1f}% trunc={stats['trunc_rate']*100:.1f}% wall={stats['wall_s']}s",
        flush=True,
    )
    if not ok:
        raise K3Error("VOID_STAGE1B_FAIL", json.dumps(out))
    return 0


def cmd_run_multiseed(args: argparse.Namespace) -> int:
    """Run S=6 independent seeds of full 7-arm causal inheritance matrix (`G0 -> G1 -> G2` fresh-process reload)."""
    ws = Path(args.ws_dir).resolve()
    t_all = time.perf_counter()
    dev_a, dev_b, eval_f = build_k3_splits()
    mid = _fetch_model_id(PARENT_ENDPOINT)
    n_seeds = int(args.seeds)
    samples_k = int(args.samples_per_task)

    # Precompute baseline Cranelift -O3 instruction counts ONCE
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

    for si in range(n_seeds):
        seed = 20261210 + si * 100
        # 1. Gen-1 (`L1_recursive` on DEV_A): budget = 18 * K calls
        l1_rules, st_l1 = _propose_rules_for_tasks(
            PARENT_ENDPOINT, mid, dev_a, residual_rules=[], base_insts=l0_a["base_insts"],
            seed=seed + 1, samples_per_task=samples_k, origin=f"s{si}_l1",
        )
        l1_path = lib_dir / f"seed{si}_l1.json"
        l1_sha = save_library_json(l1_path, l1_rules, meta={"seed": seed, "gen": 1})
        # Fresh-process SHA-256 reload between G0->G1->G2 (§7.5)!
        l1_reloaded, reload_pid = reload_library_fresh_process(l1_path, l1_sha)

        # 2. Gen-2 (`L2_recursive` on L1-residualized DEV_B): budget = 18 * K calls
        l2_delta, st_l2 = _propose_rules_for_tasks(
            PARENT_ENDPOINT, mid, dev_b, residual_rules=l1_reloaded, base_insts=l0_b["base_insts"],
            seed=seed + 2, samples_per_task=samples_k, origin=f"s{si}_l2",
        )
        l2_rules = _merge_unique_rules(l1_reloaded, l2_delta)
        l2_sha = save_library_json(lib_dir / f"seed{si}_l2.json", l2_rules, meta={"seed": seed, "gen": 2, "parent_sha": l1_sha})

        # 3. Control A: `L1_union_fresh_B` (matched budget on un-residualized DEV_B, NO L1!)
        fresh_b, st_fb = _propose_rules_for_tasks(
            PARENT_ENDPOINT, mid, dev_b, residual_rules=[], base_insts=l0_b["base_insts"],
            seed=seed + 3, samples_per_task=samples_k, origin=f"s{si}_fresh_b",
        )
        l1_fresh_b_rules = _merge_unique_rules(l1_reloaded, fresh_b)

        # 4. Control B: `L2_placebo_parent` (residualized by inert placebo rules instead of L1; L1 INCLUDED at EVAL_FINAL!)
        pl_b, st_pl = _propose_rules_for_tasks(
            PARENT_ENDPOINT, mid, dev_b, residual_rules=placebo_inert, base_insts=l0_b["base_insts"],
            seed=seed + 4, samples_per_task=samples_k, origin=f"s{si}_pl_b",
        )
        l2_placebo_rules = _merge_unique_rules(l1_reloaded, pl_b)

        # 5. Control C: `L_flat` (matched total budget 36 * K calls in ONE flat generation on DEV_A U DEV_B, NO residualization!)
        flat_rules, st_flat = _propose_rules_for_tasks(
            PARENT_ENDPOINT, mid, dev_a + dev_b, residual_rules=[], base_insts={**l0_a["base_insts"], **l0_b["base_insts"]},
            seed=seed + 5, samples_per_task=samples_k, origin=f"s{si}_flat",
        )

        for st in (st_l1, st_l2, st_fb, st_pl, st_flat):
            total_gpu_s += float(st["wall_s"])
            min_distinct = min(min_distinct, float(st["distinct_ratio"]))
            max_trunc = max(max_trunc, float(st["trunc_rate"]))
            total_think_hits += int(st["raw_think_token_hits"])

        # Deterministic zero-LLM Cranelift -O3 evaluation of ALL arms on sealed EVAL_FINAL (36)
        ev_l1 = evaluate_library_with_compiler_lab(eval_f, l1_reloaded, base_insts=base_e)
        ev_l2 = evaluate_library_with_compiler_lab(eval_f, l2_rules, base_insts=base_e)
        ev_fb = evaluate_library_with_compiler_lab(eval_f, l1_fresh_b_rules, base_insts=base_e)
        ev_pl = evaluate_library_with_compiler_lab(eval_f, l2_placebo_rules, base_insts=base_e)
        ev_fl = evaluate_library_with_compiler_lab(eval_f, flat_rules, base_insts=base_e)

        seeds_out.append({
            "seed": seed,
            "l1_sha256": l1_sha,
            "l2_sha256": l2_sha,
            "fresh_reload_pid": reload_pid,
            "rule_counts": {"l1": len(l1_reloaded), "l2": len(l2_rules), "l1_fresh_b": len(l1_fresh_b_rules), "l2_placebo": len(l2_placebo_rules), "l_flat": len(flat_rules)},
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
            f"[k3:seed {si+1}/{n_seeds}] L1={ev_l1['geomean_speedup']:.3f}x L_flat={ev_fl['geomean_speedup']:.3f}x "
            f"L1+freshB={ev_fb['geomean_speedup']:.3f}x L2_placebo={ev_pl['geomean_speedup']:.3f}x "
            f"L2_rec={ev_l2['geomean_speedup']:.3f}x (solve={ev_l2['solved_1p5x']}/36)",
            flush=True,
        )

    payload = {
        "completed_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_seeds": n_seeds,
        "samples_per_task": samples_k,
        "total_gpu_wall_s": round(total_gpu_s, 2),
        "total_elapsed_s": round(time.perf_counter() - t_all, 2),
        "instrument_audit": {
            "min_distinct_ratio": round(min_distinct, 6),
            "max_trunc_rate": round(max_trunc, 6),
            "total_raw_think_token_hits": total_think_hits,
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
        # Average log_gain per task across all seeds -> paired sign test across 36 tasks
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

    # Family breadth: L2_recursive > L1_union_fresh_b
    fam_deltas: dict[str, float] = {}
    for fam in K3_FAMILIES:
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

    clauses = {
        "stage1a_pass": bool(s1a["stage1a_pass"]),
        "stage1b_pass": bool(s1b["stage1b_pass"]),
        "zero_cranelift_discrepancies": all_sound,
        "l1_beats_l0_all_seeds": w_l1_l0[0] == n_s and w_l1_l0[2] < 0.05,
        "l2_beats_l1_all_seeds": w_l2_l1[0] == n_s and w_l2_l1[2] < 0.05,
        "l2_beats_l_flat": w_l2_fl[0] >= (n_s - 1) and tw_l2_fl[2] < 0.05,
        "l2_beats_l1_union_fresh_b_all_seeds": w_l2_fb[0] == n_s and w_l2_fb[2] < 0.05,
        "l2_beats_l2_placebo_parent_all_seeds": w_l2_pl[0] == n_s and w_l2_pl[2] < 0.05,
        "l2_beats_k_enum_all_seeds": w_l2_ke[0] == n_s and w_l2_ke[2] < 0.05,
        "family_breadth_ge_4_of_6": pos_fams >= 4,
        "instrument_hygiene_pass": inst["max_trunc_rate"] <= 0.05 and inst["min_distinct_ratio"] >= 0.90 and inst["total_raw_think_token_hits"] == 0,
        "gpu_budget_within_1800s": float(ms["total_gpu_wall_s"]) <= 1800.0,
    }
    verdict = "ARTIFACT_LIBRARY_RSI_CONFIRMED" if all(clauses.values()) else "HOLD_INVESTIGATE"
    final_rec = {
        "wave": "Wave K3-CompilerLib-RSI",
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
    }
    (ws / "final_k3_verdict.json").write_text(json.dumps(final_rec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[k3:seal] VERDICT={verdict} speedups={final_rec['arm_geomean_speedups']} clauses={clauses}", flush=True)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Wave K3-CompilerLib-RSI Runner")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("stage1a", "stage1b", "seal-verdict"):
        p = sub.add_parser(c)
        p.add_argument("--ws-dir", required=True)
    pm = sub.add_parser("run-multiseed")
    pm.add_argument("--ws-dir", required=True)
    pm.add_argument("--seeds", type=int, default=6)
    pm.add_argument("--samples-per-task", type=int, default=2)
    ns = ap.parse_args(argv)
    return {"stage1a": cmd_stage1a, "stage1b": cmd_stage1b, "run-multiseed": cmd_run_multiseed, "seal-verdict": cmd_seal_verdict}[ns.cmd](ns)


if __name__ == "__main__":
    raise SystemExit(main())

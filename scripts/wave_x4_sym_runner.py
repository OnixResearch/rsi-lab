#!/usr/bin/env python3
"""Wave X4: Strictly Cap-Compliant Symmetric Rust-DSL (Boolean Logic) <-> Sandboxed Python-Subset AST
Zero-Check Differential Repair Benchmark on Live Inkling-2-Mini (N=32, 0 Public Checks, max_new_tokens=384).

Usage:
  # Pre-GPU verification only (sandbox security + boolean cross-VM parity + 32/32 dual expressibility):
  python3 scripts/wave_x4_sym_runner.py --pre-gpu-only <rust_dsl_vm_eval_bin>

  # Full live 4-arm benchmark:
  python3 scripts/wave_x4_sym_runner.py <llama_server_completion_url> <rust_dsl_vm_eval_bin> <out_json_path>
"""

import ast
import concurrent.futures
import json
import math
import os
import re
import subprocess
import sys
import textwrap
import threading
import time
import urllib.request

HARD_SEED = 20_261_128_301
ULTRA_SEED = 20_261_128_401
MAX_NEW_TOKENS = 384  # Exact token-budget parity across ALL 4 arms!
DEV_GPU_CAP_SEC = 1800.0
WAVE_X4_WALL_CAP_SEC = 1200.0
MAX_AST_NODES = 512
MAX_LOOP_BOUND = 512
MAX_VM_STEPS = 4096
INT64_MIN = -(1 << 63)
INT64_MAX = (1 << 63) - 1

MODEL_SHA256 = "78fcedcf93c5d1bfe83e225513b71392bb52259be0eaa5f8899c856a2e5834ae"
MODEL_BYTES = 16610544608

SYNTH_STOPS = [
    "```",
    "\n\nUser:",
    "User:",
    "\nExplanation:",
    "\nPublic check",
    "\nTarget query",
]


class SplitMix64:
    def __init__(self, seed: int):
        self.s = seed & 0xFFFFFFFFFFFFFFFF

    def next_u64(self) -> int:
        self.s = (self.s + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = self.s
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF

    def rng_range(self, lo: int, hi: int) -> int:
        span = (hi - lo) + 1
        return lo + (self.next_u64() % span)


# ---------------------------------------------------------------------------
# Strict Sandboxed Pure-Integer Python-Subset AST Evaluator (ZERO eval/exec!)
# ---------------------------------------------------------------------------


class PySandboxError(Exception):
    def __init__(self, stage: str, msg: str):
        super().__init__(msg)
        self.stage = stage
        self.msg = msg


class ReturnSignal(Exception):
    def __init__(self, value: int):
        self.value = value


def extract_python_source(raw: str, param_names: list[str]) -> str:
    txt = raw.rstrip()
    txt = re.sub(r"^(?:[ \t]*\n)+", "", txt)
    if txt.lstrip().startswith("```"):
        txt = re.sub(r"^\s*```(?:python|py)?\s*\n?", "", txt)
    if "```" in txt:
        txt = txt.split("```", 1)[0].rstrip()
    lines = [ln for ln in txt.splitlines() if ln.strip()]
    if not lines:
        return f"def solve({', '.join(param_names)}):\n    pass\n"
    if lines[0].lstrip().startswith("def "):
        return textwrap.dedent("\n".join(lines)) + "\n"
    dedented = textwrap.dedent("\n".join(lines))
    indented = "\n".join("    " + ln for ln in dedented.splitlines())
    return f"def solve({', '.join(param_names)}):\n{indented}\n"


def _check_int64(v: int) -> int:
    if isinstance(v, bool) or not isinstance(v, int):
        raise PySandboxError("runtime", f"non-integer value {type(v).__name__}")
    if v < INT64_MIN or v > INT64_MAX:
        raise PySandboxError("runtime", "int64 overflow")
    return v


def compile_sandboxed_python(raw_src: str, param_names: list[str]) -> ast.FunctionDef:
    src = extract_python_source(raw_src, param_names)
    try:
        mod = ast.parse(src, mode="exec")
    except SyntaxError as e:
        raise PySandboxError("compile", f"SyntaxError: {e.msg} (line {e.lineno})")

    nodes = list(ast.walk(mod))
    if len(nodes) > MAX_AST_NODES:
        raise PySandboxError("compile", f"AST too large ({len(nodes)} > {MAX_AST_NODES})")

    if len(mod.body) != 1 or not isinstance(mod.body[0], ast.FunctionDef):
        raise PySandboxError("compile", "must contain exactly one top-level `def solve(...)`")
    fn = mod.body[0]
    if fn.decorator_list or fn.args.vararg or fn.args.kwarg or fn.args.kwonlyargs or fn.args.defaults:
        raise PySandboxError("compile", "decorators/varargs/defaults forbidden")
    fn_params = [a.arg for a in fn.args.args]
    if fn_params != param_names:
        raise PySandboxError("compile", f"param mismatch: got {fn_params}, expected {param_names}")

    # Static AST whitelist check: NO imports, NO attribute access, NO comprehensions,
    # NO floats/strings, NO calls outside min/max/range!
    ALLOWED_NODES = (
        ast.Module, ast.FunctionDef, ast.arguments, ast.arg,
        ast.Assign, ast.AugAssign, ast.Return, ast.If, ast.For, ast.Pass,
        ast.BinOp, ast.UnaryOp, ast.Compare, ast.IfExp, ast.Call, ast.Name, ast.Constant, ast.Tuple,
        ast.Load, ast.Store,
        ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod, ast.UAdd, ast.USub,
        ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE,
        ast.BoolOp, ast.And, ast.Or, ast.Not,
    )
    for node in nodes:
        if not isinstance(node, ALLOWED_NODES):
            raise PySandboxError("compile", f"forbidden AST node: {type(node).__name__}")
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, int):
                raise PySandboxError("compile", f"non-integer constant forbidden: {type(node.value).__name__}")
        elif isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in ("min", "max", "range"):
                fname = node.func.id if isinstance(node.func, ast.Name) else type(node.func).__name__
                raise PySandboxError("compile", f"forbidden call: {fname} (only min, max, range allowed)")
            if node.keywords:
                raise PySandboxError("compile", "keyword arguments forbidden")
        elif isinstance(node, ast.Name):
            if node.id.startswith("__"):
                raise PySandboxError("compile", f"dunder name forbidden: {node.id}")
        elif isinstance(node, ast.For):
            if node.orelse:
                raise PySandboxError("compile", "for-else forbidden")
            if not isinstance(node.target, ast.Name):
                raise PySandboxError("compile", "for target must be a simple variable name")
            if not (
                isinstance(node.iter, ast.Call)
                and isinstance(node.iter.func, ast.Name)
                and node.iter.func.id == "range"
            ):
                raise PySandboxError("compile", "for loop must iterate over range(...)")
        elif isinstance(node, ast.Assign):
            if len(node.targets) != 1:
                raise PySandboxError("compile", "chained assignment forbidden")
            t = node.targets[0]
            if isinstance(t, ast.Tuple):
                if not all(isinstance(e, ast.Name) for e in t.elts):
                    raise PySandboxError("compile", "tuple assign target must be simple names")
            elif not isinstance(t, ast.Name):
                raise PySandboxError("compile", "assign target must be simple name or tuple of names")
        elif isinstance(node, ast.AugAssign):
            if not isinstance(node.target, ast.Name):
                raise PySandboxError("compile", "augassign target must be simple name")
    return fn


def eval_sandboxed_python(fn: ast.FunctionDef, param_names: list[str], args: list[int]) -> int:
    env: dict[str, int] = {k: _check_int64(v) for k, v in zip(param_names, args)}
    fuel = [MAX_VM_STEPS]

    def tick(n: int = 1):
        fuel[0] -= n
        if fuel[0] < 0:
            raise PySandboxError("runtime", "fuel exhausted")

    def eval_expr(node: ast.AST):
        tick()
        if isinstance(node, ast.Constant):
            return _check_int64(node.value)
        if isinstance(node, ast.Name):
            if node.id not in env:
                raise PySandboxError("runtime", f"undefined variable: {node.id}")
            return env[node.id]
        if isinstance(node, ast.UnaryOp):
            v = eval_expr(node.operand)
            if isinstance(node.op, ast.UAdd):
                return _check_int64(+v)
            if isinstance(node.op, ast.USub):
                return _check_int64(-v)
            if isinstance(node.op, ast.Not):
                return not bool(v)
            raise PySandboxError("runtime", "unsupported unary op")
        if isinstance(node, ast.BinOp):
            l = _check_int64(eval_expr(node.left))
            r = _check_int64(eval_expr(node.right))
            if isinstance(node.op, ast.Add):
                return _check_int64(l + r)
            if isinstance(node.op, ast.Sub):
                return _check_int64(l - r)
            if isinstance(node.op, ast.Mult):
                return _check_int64(l * r)
            if isinstance(node.op, ast.FloorDiv):
                if r == 0:
                    raise PySandboxError("runtime", "division by zero")
                return _check_int64(l // r)
            if isinstance(node.op, ast.Mod):
                if r == 0:
                    raise PySandboxError("runtime", "modulo by zero")
                return _check_int64(l % r)
            raise PySandboxError("runtime", "unsupported binop")
        if isinstance(node, ast.Compare):
            left = _check_int64(eval_expr(node.left))
            for op, comp in zip(node.ops, node.comparators):
                right = _check_int64(eval_expr(comp))
                ok = (
                    (left == right) if isinstance(op, ast.Eq)
                    else (left != right) if isinstance(op, ast.NotEq)
                    else (left < right) if isinstance(op, ast.Lt)
                    else (left <= right) if isinstance(op, ast.LtE)
                    else (left > right) if isinstance(op, ast.Gt)
                    else (left >= right) if isinstance(op, ast.GtE)
                    else False
                )
                if not ok:
                    return False
                left = right
            return True
        if isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And):
                for val in node.values:
                    if not eval_expr(val):
                        return False
                return True
            if isinstance(node.op, ast.Or):
                for val in node.values:
                    if eval_expr(val):
                        return True
                return False
            raise PySandboxError("runtime", "unsupported boolop")
        if isinstance(node, ast.IfExp):
            return eval_expr(node.body) if eval_expr(node.test) else eval_expr(node.orelse)
        if isinstance(node, ast.Call):
            fname = node.func.id
            if fname in ("min", "max"):
                if len(node.args) < 2:
                    raise PySandboxError("runtime", f"{fname} requires >= 2 args")
                vals = [_check_int64(eval_expr(a)) for a in node.args]
                return min(vals) if fname == "min" else max(vals)
            raise PySandboxError("runtime", f"unexpected call in expr: {fname}")
        if isinstance(node, ast.Tuple):
            return tuple(_check_int64(eval_expr(e)) for e in node.elts)
        raise PySandboxError("runtime", f"unsupported expr {type(node).__name__}")

    def exec_stmts(stmts: list[ast.stmt]):
        for stmt in stmts:
            tick()
            if isinstance(stmt, ast.Pass):
                continue
            elif isinstance(stmt, ast.Assign):
                t = stmt.targets[0]
                val = eval_expr(stmt.value)
                if isinstance(t, ast.Name):
                    env[t.id] = _check_int64(val)
                elif isinstance(t, ast.Tuple):
                    if not isinstance(val, tuple) or len(val) != len(t.elts):
                        raise PySandboxError("runtime", "tuple unpack arity mismatch")
                    for elt, v in zip(t.elts, val):
                        env[elt.id] = _check_int64(v)
            elif isinstance(stmt, ast.AugAssign):
                name = stmt.target.id
                if name not in env:
                    raise PySandboxError("runtime", f"undefined variable in augassign: {name}")
                cur = env[name]
                rhs = _check_int64(eval_expr(stmt.value))
                if isinstance(stmt.op, ast.Add):
                    env[name] = _check_int64(cur + rhs)
                elif isinstance(stmt.op, ast.Sub):
                    env[name] = _check_int64(cur - rhs)
                elif isinstance(stmt.op, ast.Mult):
                    env[name] = _check_int64(cur * rhs)
                elif isinstance(stmt.op, ast.FloorDiv):
                    if rhs == 0:
                        raise PySandboxError("runtime", "division by zero")
                    env[name] = _check_int64(cur // rhs)
                elif isinstance(stmt.op, ast.Mod):
                    if rhs == 0:
                        raise PySandboxError("runtime", "modulo by zero")
                    env[name] = _check_int64(cur % rhs)
                else:
                    raise PySandboxError("runtime", "unsupported augassign op")
            elif isinstance(stmt, ast.If):
                if eval_expr(stmt.test):
                    exec_stmts(stmt.body)
                else:
                    exec_stmts(stmt.orelse)
            elif isinstance(stmt, ast.For):
                rargs = [_check_int64(eval_expr(a)) for a in stmt.iter.args]
                if len(rargs) == 1:
                    start, stop, step = 0, rargs[0], 1
                elif len(rargs) == 2:
                    start, stop, step = rargs[0], rargs[1], 1
                elif len(rargs) == 3:
                    start, stop, step = rargs[0], rargs[1], rargs[2]
                else:
                    raise PySandboxError("runtime", "range takes 1..3 args")
                if step == 0:
                    raise PySandboxError("runtime", "range step 0")
                rng = range(start, stop, step)
                if len(rng) > MAX_LOOP_BOUND:
                    raise PySandboxError("runtime", f"loop bound {len(rng)} exceeds cap {MAX_LOOP_BOUND}")
                tname = stmt.target.id
                for idx_val in rng:
                    env[tname] = _check_int64(idx_val)
                    exec_stmts(stmt.body)
            elif isinstance(stmt, ast.Return):
                if stmt.value is None:
                    raise PySandboxError("runtime", "empty return")
                raise ReturnSignal(_check_int64(eval_expr(stmt.value)))
            else:
                raise PySandboxError("runtime", f"unsupported stmt {type(stmt).__name__}")

    try:
        exec_stmts(fn.body)
    except ReturnSignal as r:
        return r.value
    raise PySandboxError("runtime", "function finished without return")


def run_sandbox_security_tests():
    bad_cases = [
        ("import", "def solve(x):\n    import os\n    return x\n"),
        ("eval", "def solve(x):\n    return eval('1')\n"),
        ("exec", "def solve(x):\n    exec('x = 1')\n    return x\n"),
        ("attr", "def solve(x):\n    return x.__class__\n"),
        ("listcomp", "def solve(x):\n    return sum([i for i in range(5)])\n"),
        ("string", "def solve(x):\n    a = 'hi'\n    return x\n"),
        ("float", "def solve(x):\n    return 1.5\n"),
        ("truediv", "def solve(x):\n    return x / 2\n"),
        ("abs_unlisted", "def solve(x):\n    return abs(x)\n"),
    ]
    for label, code in bad_cases:
        try:
            compile_sandboxed_python(code, ["x"])
            raise AssertionError(f"sandbox FAILED to reject {label}")
        except PySandboxError as e:
            assert e.stage == "compile", f"expected compile error for {label}"
    fn = compile_sandboxed_python(
        "def solve(x):\n    s = 0\n    for i in range(600):\n        s += 1\n    return s\n",
        ["x"],
    )
    try:
        eval_sandboxed_python(fn, ["x"], [1])
        raise AssertionError("sandbox FAILED to cap range(600)")
    except PySandboxError as e:
        assert e.stage == "runtime"
    fn2 = compile_sandboxed_python(
        "def solve(x):\n    s = 0\n    for i in range(100):\n        for j in range(100):\n            s += 1\n    return s\n",
        ["x"],
    )
    try:
        eval_sandboxed_python(fn2, ["x"], [1])
        raise AssertionError("sandbox FAILED to cap fuel")
    except PySandboxError as e:
        assert e.stage == "runtime"


# ---------------------------------------------------------------------------
# Rust VM Bridge (Upgraded Wave X4 Pure-Rust DSL compiler with && / || / !)
# ---------------------------------------------------------------------------


class RustVmBridge:
    def __init__(self, bin_path: str):
        self.proc = subprocess.Popen(
            [bin_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self.lock = threading.Lock()

    def call(self, obj: dict) -> dict:
        with self.lock:
            self.proc.stdin.write(json.dumps(obj) + "\n")
            self.proc.stdin.flush()
            line = self.proc.stdout.readline()
            return json.loads(line)

    def close(self):
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=5)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Reference Evaluators & N = 32 Zero-Check Suite (16 Hard + 16 Ultra-Hard)
# ---------------------------------------------------------------------------


def eval_tank(init, steps, thresh, drain_div, base_drain, inflow, cap, odd_pen):
    s = init
    for i in range(steps):
        if i % 2 == 0:
            if s >= thresh:
                s = max(0, s - (s - thresh) // drain_div - base_drain)
            else:
                s = min(cap, s + inflow)
        else:
            s = s + (s % 11) + inflow // 2
            if s > cap:
                s = max(0, cap - odd_pen)
    return s


def eval_alt_mod(init, steps1, steps2, mult, add1, sub1, mod_m, cap):
    s = init
    for i in range(steps1):
        r = (i + s) % 3
        if r == 0:
            s = (s * mult + add1) % mod_m
        elif r == 1:
            s = max(0, s - sub1)
        else:
            s = min(cap, s + add1 // 2 + i)
    for j in range(steps2):
        if j % 2 == 0:
            s = min(cap, s + (s % 7) + add1 // 3)
        else:
            s = max(0, s - sub1 // 2 - (j % 5))
    return s


def eval_ledger(start, months, income, expense, min_bal, fee, roll_cap, tier1, rate1, rate2):
    s = start
    for _ in range(months):
        s = s + income - expense
        if s < min_bal:
            s = max(0, s - fee)
        elif s > roll_cap:
            s = roll_cap + (s - roll_cap) // 2
    if s <= tier1:
        return max(0, s - fee)
    elif s <= tier1 * 2:
        return max(0, s - fee - ((s - tier1) * rate1) // 100)
    else:
        return max(0, s - fee - (tier1 * rate1) // 100 - ((s - tier1 * 2) * rate2) // 100)


def eval_cascade(x, cut1, cut2, cut3, r1, r2, r3, r4, lo_floor, hi_cap):
    t1 = min(x, cut1) * r1
    t2 = min(cut2 - cut1, max(0, x - cut1)) * r2
    t3 = min(cut3 - cut2, max(0, x - cut2)) * r3
    t4 = max(0, x - cut3) * r4
    raw = (t1 + t2 + t3 + t4) // 100
    if x > cut3:
        if raw % 2 == 1:
            adj = raw + raw // 10 + 15
        else:
            adj = raw + (x - cut3) // 4
    elif x <= cut1:
        adj = max(0, raw - raw // 5)
    elif x > cut2:
        adj = raw + (x - cut2) // 6
    else:
        adj = raw
    return min(hi_cap, max(lo_floor, adj))


def eval_ultra_3reg(a0, b0, c0, steps, cap_a, cap_b, k_ab, k_bc, mod_m, bonus):
    a, b, c = a0, b0, c0
    for i in range(steps):
        r = (i + a + b) % 3
        if r == 0:
            t_ab = min(a, b // k_ab + 10)
            t_bc = min(b, c // k_bc + 5)
            na = min(cap_a, a - t_ab + (c % mod_m))
            nb = min(cap_b, b + t_ab - t_bc)
            nc = max(0, c + t_bc - a // 5)
        elif r == 1:
            na = max(0, a - b // 4 + i)
            nb = min(cap_b, b + (a % 13) + bonus)
            nc = (c + a // 3 + b // 3) % (cap_a + cap_b)
        else:
            na = min(cap_a, (a + c) // 2 + bonus)
            nb = max(0, b - (c % 17) - i)
            nc = min(cap_a, c + (b % 19) + 1)
        a, b, c = na, nb, nc
    if a >= b and b >= c:
        return a * 2 + b - c // 2
    elif b > a:
        return b * 2 + c - a // 3
    else:
        return a + b + c


def eval_ultra_dual_queue(q1, q2, budget, steps, rate1, rate2, thresh, pen, cap, tax_pct):
    cur_q1, cur_q2, cur_b = q1, q2, budget
    for i in range(steps):
        d1 = min(cur_q1, rate1 + (i % 4) * 5)
        d2 = min(cur_q2, rate2 + (cur_b % 7))
        if cur_q1 >= cur_q2:
            cur_q1 = cur_q1 - d1
            cur_q2 = min(cap, cur_q2 + d1 // 3)
            cur_b = cur_b + d1 * 2 - d2
        else:
            cur_q2 = cur_q2 - d2
            cur_q1 = min(cap, cur_q1 + d2 // 2)
            cur_b = cur_b + d2 * 2 - d1
        cur_b = max(0, cur_b)
        if cur_b < thresh:
            cur_b = max(0, cur_b - pen)
        elif cur_b > cap * 2:
            cur_b = cap * 2 + (cur_b - cap * 2) // 3
    for _ in range(4):
        if cur_q1 + cur_q2 > 0:
            take = min(cur_q1 + cur_q2, rate1 + rate2)
            cur_q1 = max(0, cur_q1 - take // 2)
            cur_q2 = max(0, cur_q2 - (take - take // 2))
            cur_b = cur_b + take
    rem = cur_q1 + cur_q2
    gross = max(0, cur_b - rem * 2)
    tax = (gross * tax_pct) // 100
    return max(0, gross - tax)


def build_32_tasks() -> list[dict]:
    """Build exact N=32 zero-check suite:
    - 16 Hard tasks: first 4 of each of the 4 Wave X3-e families (exact SplitMix64(20_261_128_301) stream)
    - 16 Ultra-Hard tasks: exact 8 ultra_coupled_3reg_pipeline + 8 ultra_dual_queue_scheduler (SplitMix64(20_261_128_401))
    """
    hard_all = []
    rng = SplitMix64(HARD_SEED)

    for idx in range(8):
        init = rng.rng_range(180, 750)
        steps = rng.rng_range(7, 15)
        thresh = rng.rng_range(300, 620)
        drain_div = rng.rng_range(3, 8)
        base_drain = rng.rng_range(25, 95)
        inflow = rng.rng_range(120, 310)
        cap = rng.rng_range(680, 1100)
        odd_pen = rng.rng_range(40, 140)
        exp = eval_tank(init, steps, thresh, drain_div, base_drain, inflow, cap, odd_pen)
        prompt = (
            "Compute the final integer tank level using exact truncating integer division.\n"
            "Given integer inputs: init, steps, thresh, drain_div, base_drain, inflow, cap, odd_pen.\n"
            "Rule:\n"
            "Start with s = init. Repeat for i = 0, 1, ..., steps - 1:\n"
            "- If i % 2 == 0:\n"
            "  - If s >= thresh: set s = max(0, s - (s - thresh) / drain_div - base_drain).\n"
            "  - Else: set s = min(cap, s + inflow).\n"
            "- Else (when i % 2 != 0):\n"
            "  - First update s = s + (s % 11) + inflow / 2.\n"
            "  - Then if s > cap: set s = max(0, cap - odd_pen).\n"
            "After all steps finish, return s.\n"
            f"Target query: init = {init}, steps = {steps}, thresh = {thresh}, drain_div = {drain_div}, base_drain = {base_drain}, inflow = {inflow}, cap = {cap}, odd_pen = {odd_pen}.\n"
            "Return the exact integer answer for the target query."
        )
        if idx < 4:
            hard_all.append({"task_id": f"hard_tank_{idx:02d}", "slice": "x3e_hard_16", "family": "hard_coupled_two_phase_tank_loop", "prompt": prompt, "expected": exp})

    for idx in range(8):
        init = rng.rng_range(45, 290)
        steps1 = rng.rng_range(6, 12)
        steps2 = rng.rng_range(5, 10)
        mult = rng.rng_range(2, 5)
        add1 = rng.rng_range(35, 160)
        sub1 = rng.rng_range(18, 85)
        mod_m = rng.rng_range(180, 420)
        cap = rng.rng_range(320, 650)
        exp = eval_alt_mod(init, steps1, steps2, mult, add1, sub1, mod_m, cap)
        prompt = (
            "Compute the final integer register value using exact truncating integer division and remainder.\n"
            "Given integer inputs: init, steps1, steps2, mult, add1, sub1, mod_m, cap.\n"
            "Rule:\n"
            "Start with s = init.\n"
            "Phase 1: Repeat for i = 0, 1, ..., steps1 - 1:\n"
            "- Let r = (i + s) % 3.\n"
            "- If r == 0: set s = (s * mult + add1) % mod_m.\n"
            "- Else if r == 1: set s = max(0, s - sub1).\n"
            "- Else: set s = min(cap, s + add1 / 2 + i).\n"
            "Phase 2: Repeat for j = 0, 1, ..., steps2 - 1:\n"
            "- If j % 2 == 0: set s = min(cap, s + (s % 7) + add1 / 3).\n"
            "- Else: set s = max(0, s - sub1 / 2 - (j % 5)).\n"
            "After Phase 2 finishes, return s.\n"
            f"Target query: init = {init}, steps1 = {steps1}, steps2 = {steps2}, mult = {mult}, add1 = {add1}, sub1 = {sub1}, mod_m = {mod_m}, cap = {cap}.\n"
            "Return the exact integer answer for the target query."
        )
        if idx < 4:
            hard_all.append({"task_id": f"hard_altmod_{idx:02d}", "slice": "x3e_hard_16", "family": "hard_alternating_mod_recurrence", "prompt": prompt, "expected": exp})

    for idx in range(8):
        start = rng.rng_range(400, 1600)
        months = rng.rng_range(6, 12)
        income = rng.rng_range(350, 820)
        expense = rng.rng_range(280, 760)
        min_bal = rng.rng_range(450, 950)
        fee = rng.rng_range(30, 120)
        roll_cap = rng.rng_range(1200, 2200)
        tier1 = rng.rng_range(600, 1100)
        rate1 = rng.rng_range(8, 18)
        rate2 = rng.rng_range(22, 35)
        exp = eval_ledger(start, months, income, expense, min_bal, fee, roll_cap, tier1, rate1, rate2)
        prompt = (
            "Compute the settled integer ledger balance using exact truncating integer division.\n"
            "Given integer inputs: start, months, income, expense, min_bal, fee, roll_cap, tier1, rate1, rate2.\n"
            "Rule:\n"
            "Start with s = start.\n"
            "Monthly loop: Repeat for i = 0, 1, ..., months - 1:\n"
            "- First update s = s + income - expense.\n"
            "- If s < min_bal: set s = max(0, s - fee).\n"
            "- Else if s > roll_cap: set s = roll_cap + (s - roll_cap) / 2.\n"
            "Final settlement after all months finish:\n"
            "- If s <= tier1: return max(0, s - fee).\n"
            "- Else if s <= tier1 * 2: return max(0, s - fee - ((s - tier1) * rate1) / 100).\n"
            "- Else: return max(0, s - fee - (tier1 * rate1) / 100 - ((s - tier1 * 2) * rate2) / 100).\n"
            f"Target query: start = {start}, months = {months}, income = {income}, expense = {expense}, min_bal = {min_bal}, fee = {fee}, roll_cap = {roll_cap}, tier1 = {tier1}, rate1 = {rate1}, rate2 = {rate2}.\n"
            "Return the exact integer answer for the target query."
        )
        if idx < 4:
            hard_all.append({"task_id": f"hard_ledger_{idx:02d}", "slice": "x3e_hard_16", "family": "hard_tiered_carryover_ledger", "prompt": prompt, "expected": exp})

    for idx in range(8):
        cut1 = rng.rng_range(250, 600)
        cut2 = cut1 + rng.rng_range(300, 700)
        cut3 = cut2 + rng.rng_range(350, 800)
        if idx % 4 == 0:
            x = rng.rng_range(100, cut1)
        elif idx % 4 == 1:
            x = rng.rng_range(cut1 + 1, cut2)
        elif idx % 4 == 2:
            x = rng.rng_range(cut2 + 1, cut3)
        else:
            x = rng.rng_range(cut3 + 50, cut3 + 1200)
        r1 = rng.rng_range(8, 16)
        r2 = rng.rng_range(18, 28)
        r3 = rng.rng_range(30, 42)
        r4 = rng.rng_range(45, 60)
        lo_floor = rng.rng_range(40, 120)
        hi_cap = rng.rng_range(550, 1400)
        exp = eval_cascade(x, cut1, cut2, cut3, r1, r2, r3, r4, lo_floor, hi_cap)
        prompt = (
            "Compute the clamped integer cascade score using exact truncating integer division.\n"
            "Given integer inputs: x, cut1, cut2, cut3, r1, r2, r3, r4, lo_floor, hi_cap.\n"
            "Rule:\n"
            "1. Compute 4 marginal tier terms:\n"
            "   t1 = min(x, cut1) * r1\n"
            "   t2 = clamp(x - cut1, 0, cut2 - cut1) * r2\n"
            "   t3 = clamp(x - cut2, 0, cut3 - cut2) * r3\n"
            "   t4 = max(0, x - cut3) * r4\n"
            "2. Let raw = (t1 + t2 + t3 + t4) / 100.\n"
            "3. Compute adjusted value adj:\n"
            "   - If x > cut3:\n"
            "     - If raw % 2 == 1: adj = raw + raw / 10 + 15.\n"
            "     - Else: adj = raw + (x - cut3) / 4.\n"
            "   - Else if x <= cut1: adj = max(0, raw - raw / 5).\n"
            "   - Else if x > cut2: adj = raw + (x - cut2) / 6.\n"
            "   - Else: adj = raw.\n"
            "4. Return clamp(adj, lo_floor, hi_cap).\n"
            f"Target query: x = {x}, cut1 = {cut1}, cut2 = {cut2}, cut3 = {cut3}, r1 = {r1}, r2 = {r2}, r3 = {r3}, r4 = {r4}, lo_floor = {lo_floor}, hi_cap = {hi_cap}.\n"
            "Return the exact integer answer for the target query."
        )
        if idx < 4:
            hard_all.append({"task_id": f"hard_cascade_{idx:02d}", "slice": "x3e_hard_16", "family": "hard_piecewise_clamp_cascade", "prompt": prompt, "expected": exp})

    tasks = list(hard_all)

    # Slice 2: Exact N = 16 Ultra-Hard tasks (seed = 20_261_128_401)
    urng = SplitMix64(ULTRA_SEED)
    for idx in range(8):
        a0 = urng.rng_range(120, 450)
        b0 = urng.rng_range(140, 480)
        c0 = urng.rng_range(100, 420)
        steps = urng.rng_range(8, 16)
        cap_a = urng.rng_range(400, 820)
        cap_b = urng.rng_range(420, 860)
        k_ab = urng.rng_range(3, 8)
        k_bc = urng.rng_range(3, 9)
        mod_m = urng.rng_range(40, 140)
        bonus = urng.rng_range(10, 55)
        exp = eval_ultra_3reg(a0, b0, c0, steps, cap_a, cap_b, k_ab, k_bc, mod_m, bonus)
        prompt = (
            "Compute the final integer score of a 3-register coupled pipeline using exact truncating integer division.\n"
            "Given integer inputs: a0, b0, c0, steps, cap_a, cap_b, k_ab, k_bc, mod_m, bonus.\n"
            "Rule:\n"
            "Start with a = a0, b = b0, c = c0.\n"
            "Repeat for i = 0, 1, ..., steps - 1 (IMPORTANT: compute new values na, nb, nc simultaneously from the OLD a, b, c before assigning a = na, b = nb, c = nc):\n"
            "- Let r = (i + a + b) % 3.\n"
            "- If r == 0:\n"
            "  - t_ab = min(a, b / k_ab + 10)\n"
            "  - t_bc = min(b, c / k_bc + 5)\n"
            "  - na = min(cap_a, a - t_ab + (c % mod_m))\n"
            "  - nb = min(cap_b, b + t_ab - t_bc)\n"
            "  - nc = max(0, c + t_bc - a / 5)\n"
            "- Else if r == 1:\n"
            "  - na = max(0, a - b / 4 + i)\n"
            "  - nb = min(cap_b, b + (a % 13) + bonus)\n"
            "  - nc = (c + a / 3 + b / 3) % (cap_a + cap_b)\n"
            "- Else (r == 2):\n"
            "  - na = min(cap_a, (a + c) / 2 + bonus)\n"
            "  - nb = max(0, b - (c % 17) - i)\n"
            "  - nc = min(cap_a, c + (b % 19) + 1)\n"
            "- Assign a = na, b = nb, c = nc.\n"
            "After all steps finish:\n"
            "- If a >= b and b >= c: return a * 2 + b - c / 2.\n"
            "- Else if b > a: return b * 2 + c - a / 3.\n"
            "- Else: return a + b + c.\n"
            f"Target query: a0 = {a0}, b0 = {b0}, c0 = {c0}, steps = {steps}, cap_a = {cap_a}, cap_b = {cap_b}, k_ab = {k_ab}, k_bc = {k_bc}, mod_m = {mod_m}, bonus = {bonus}.\n"
            "Return the exact integer answer for the target query."
        )
        tasks.append({"task_id": f"ultra_3reg_{idx:02d}", "slice": "x3f_ultra_16", "family": "ultra_coupled_3reg_pipeline", "prompt": prompt, "expected": exp})

    for idx in range(8):
        q1 = urng.rng_range(160, 520)
        q2 = urng.rng_range(160, 520)
        budget = urng.rng_range(120, 480)
        steps = urng.rng_range(7, 14)
        rate1 = urng.rng_range(25, 70)
        rate2 = urng.rng_range(25, 70)
        thresh = urng.rng_range(180, 420)
        pen = urng.rng_range(20, 80)
        cap = urng.rng_range(380, 750)
        tax_pct = urng.rng_range(8, 25)
        exp = eval_ultra_dual_queue(q1, q2, budget, steps, rate1, rate2, thresh, pen, cap, tax_pct)
        prompt = (
            "Compute the final settled integer budget of a dual-queue scheduler using exact truncating integer division.\n"
            "Given integer inputs: q1, q2, budget, steps, rate1, rate2, thresh, pen, cap, tax_pct.\n"
            "Rule:\n"
            "Start with cur_q1 = q1, cur_q2 = q2, cur_b = budget.\n"
            "Phase 1: Repeat for i = 0, 1, ..., steps - 1:\n"
            "- d1 = min(cur_q1, rate1 + (i % 4) * 5)\n"
            "- d2 = min(cur_q2, rate2 + (cur_b % 7))\n"
            "- If cur_q1 >= cur_q2:\n"
            "  - cur_q1 = cur_q1 - d1\n"
            "  - cur_q2 = min(cap, cur_q2 + d1 / 3)\n"
            "  - cur_b = cur_b + d1 * 2 - d2\n"
            "- Else:\n"
            "  - cur_q2 = cur_q2 - d2\n"
            "  - cur_q1 = min(cap, cur_q1 + d2 / 2)\n"
            "  - cur_b = cur_b + d2 * 2 - d1\n"
            "- cur_b = max(0, cur_b)\n"
            "- If cur_b < thresh: cur_b = max(0, cur_b - pen)\n"
            "- Else if cur_b > cap * 2: cur_b = cap * 2 + (cur_b - cap * 2) / 3\n"
            "Phase 2: Repeat for j = 0, 1, 2, 3 (4 drain rounds):\n"
            "- If cur_q1 + cur_q2 > 0:\n"
            "  - take = min(cur_q1 + cur_q2, rate1 + rate2)\n"
            "  - cur_q1 = max(0, cur_q1 - take / 2)\n"
            "  - cur_q2 = max(0, cur_q2 - (take - take / 2))\n"
            "  - cur_b = cur_b + take\n"
            "Final settlement:\n"
            "- rem = cur_q1 + cur_q2\n"
            "- gross = max(0, cur_b - rem * 2)\n"
            "- tax = (gross * tax_pct) / 100\n"
            "- Return max(0, gross - tax).\n"
            f"Target query: q1 = {q1}, q2 = {q2}, budget = {budget}, steps = {steps}, rate1 = {rate1}, rate2 = {rate2}, thresh = {thresh}, pen = {pen}, cap = {cap}, tax_pct = {tax_pct}.\n"
            "Return the exact integer answer for the target query."
        )
        tasks.append({"task_id": f"ultra_dqueue_{idx:02d}", "slice": "x3f_ultra_16", "family": "ultra_dual_queue_scheduler", "prompt": prompt, "expected": exp})

    assert len(tasks) == 32
    return tasks


def generate_8_synthetic_probes(target_args: list[int], task_idx: int) -> list[list[int]]:
    n = len(target_args)
    probes = [
        list(target_args),
        [max(2, v // 2) for v in target_args],
        [min(20, v + 1) if v <= 20 else v + max(1, v // 4) for v in target_args],
        [max(2, v - 1) if v <= 20 else max(2, (v * 3) // 4) for v in target_args],
    ]
    p4 = list(target_args)
    p4[0] = max(2, p4[0] // 3)
    probes.append(p4)
    p5 = list(target_args)
    p5[0] = p5[0] * 2 + 13
    probes.append(p5)
    p6 = list(target_args)
    p6[0] += 1
    if n >= 2:
        p6[1] = min(20, p6[1] + 1) if p6[1] <= 20 else p6[1] + 1
    probes.append(p6)
    p7 = list(target_args)
    ref_idx = 2 if (n >= 3 and target_args[2] > 20) else min(1, n - 1)
    p7[0] = max(2, target_args[ref_idx]) + (task_idx % 3) - 1
    probes.append(p7)
    return probes


def verify_boolean_cross_vm_parity(vm: RustVmBridge):
    """Verify upgraded Rust-DSL VM boolean ops (&&, ||, !, parens, short-circuit) match Python AST."""
    rust_bool = (
        "if a > 0 && (b <= 5 || c == 0) {\n"
        "  if !(b == 5 && c != 0) {\n"
        "    return a * 10 + b\n"
        "  } else {\n"
        "    return a * 2\n"
        "  }\n"
        "} else if c != 0 && a / c > 1 {\n"
        "  return 99\n"
        "} else {\n"
        "  return -1\n"
        "}"
    )
    py_bool = (
        "def solve(a, b, c):\n"
        "    if a > 0 and (b <= 5 or c == 0):\n"
        "        if not (b == 5 and c != 0):\n"
        "            return a * 10 + b\n"
        "        else:\n"
        "            return a * 2\n"
        "    elif c != 0 and a // c > 1:\n"
        "        return 99\n"
        "    else:\n"
        "        return -1\n"
    )
    probes = [
        [a, b, c]
        for a in (-3, 0, 4, 10)
        for b in (2, 5, 8)
        for c in (0, 2, 7)
    ]
    rres = vm.call({"op": "eval_rust_dsl", "code": rust_bool, "param_names": ["a", "b", "c"], "probes": probes})
    assert rres["ok"], f"Rust boolean parity failed: {rres}"
    pfn = compile_sandboxed_python(py_bool, ["a", "b", "c"])
    pvals = [eval_sandboxed_python(pfn, ["a", "b", "c"], pr) for pr in probes]
    assert rres["values"] == pvals, f"Rust vs Py boolean mismatch: {rres['values']} != {pvals}"


def verify_32_dual_expressibility(vm: RustVmBridge, tasks: list[dict]):
    # NOTE: ultra_coupled_3reg_pipeline explicitly uses `&&` in the upgraded Rust-DSL VM!
    rust_refs = {
        "hard_coupled_two_phase_tank_loop": "s = init\nfor i in 0..steps {\n  if i % 2 == 0 {\n    if s >= thresh {\n      s = max(0, s - (s - thresh) / drain_div - base_drain)\n    } else {\n      s = min(cap, s + inflow)\n    }\n  } else {\n    s = s + (s % 11) + inflow / 2\n    if s > cap {\n      s = max(0, cap - odd_pen)\n    }\n  }\n}\nreturn s",
        "hard_alternating_mod_recurrence": "s = init\nfor i in 0..steps1 {\n  r = (i + s) % 3\n  if r == 0 {\n    s = (s * mult + add1) % mod_m\n  } else if r == 1 {\n    s = max(0, s - sub1)\n  } else {\n    s = min(cap, s + add1 / 2 + i)\n  }\n}\nfor j in 0..steps2 {\n  if j % 2 == 0 {\n    s = min(cap, s + (s % 7) + add1 / 3)\n  } else {\n    s = max(0, s - sub1 / 2 - (j % 5))\n  }\n}\nreturn s",
        "hard_tiered_carryover_ledger": "s = start\nfor i in 0..months {\n  s = s + income - expense\n  if s < min_bal {\n    s = max(0, s - fee)\n  } else if s > roll_cap {\n    s = roll_cap + (s - roll_cap) / 2\n  }\n}\nif s <= tier1 {\n  return max(0, s - fee)\n} else if s <= tier1 * 2 {\n  return max(0, s - fee - ((s - tier1) * rate1) / 100)\n} else {\n  return max(0, s - fee - (tier1 * rate1) / 100 - ((s - tier1 * 2) * rate2) / 100)\n}",
        "hard_piecewise_clamp_cascade": "t1 = min(x, cut1) * r1\nt2 = clamp(x - cut1, 0, cut2 - cut1) * r2\nt3 = clamp(x - cut2, 0, cut3 - cut2) * r3\nt4 = max(0, x - cut3) * r4\nraw = (t1 + t2 + t3 + t4) / 100\nif x > cut3 {\n  if raw % 2 == 1 {\n    adj = raw + raw / 10 + 15\n  } else {\n    adj = raw + (x - cut3) / 4\n  }\n} else if x <= cut1 {\n  adj = max(0, raw - raw / 5)\n} else if x > cut2 {\n  adj = raw + (x - cut2) / 6\n} else {\n  adj = raw\n}\nreturn clamp(adj, lo_floor, hi_cap)",
        "ultra_coupled_3reg_pipeline": "a = a0\nb = b0\nc = c0\nfor i in 0..steps {\n  r = (i + a + b) % 3\n  if r == 0 {\n    t_ab = min(a, b / k_ab + 10)\n    t_bc = min(b, c / k_bc + 5)\n    na = min(cap_a, a - t_ab + (c % mod_m))\n    nb = min(cap_b, b + t_ab - t_bc)\n    nc = max(0, c + t_bc - a / 5)\n  } else if r == 1 {\n    na = max(0, a - b / 4 + i)\n    nb = min(cap_b, b + (a % 13) + bonus)\n    nc = (c + a / 3 + b / 3) % (cap_a + cap_b)\n  } else {\n    na = min(cap_a, (a + c) / 2 + bonus)\n    nb = max(0, b - (c % 17) - i)\n    nc = min(cap_a, c + (b % 19) + 1)\n  }\n  a = na\n  b = nb\n  c = nc\n}\nif a >= b && b >= c {\n  return a * 2 + b - c / 2\n} else if b > a {\n  return b * 2 + c - a / 3\n} else {\n  return a + b + c\n}",
        "ultra_dual_queue_scheduler": "cur_q1 = q1\ncur_q2 = q2\ncur_b = budget\nfor i in 0..steps {\n  d1 = min(cur_q1, rate1 + (i % 4) * 5)\n  d2 = min(cur_q2, rate2 + (cur_b % 7))\n  if cur_q1 >= cur_q2 {\n    cur_q1 = cur_q1 - d1\n    cur_q2 = min(cap, cur_q2 + d1 / 3)\n    cur_b = cur_b + d1 * 2 - d2\n  } else {\n    cur_q2 = cur_q2 - d2\n    cur_q1 = min(cap, cur_q1 + d2 / 2)\n    cur_b = cur_b + d2 * 2 - d1\n  }\n  cur_b = max(0, cur_b)\n  if cur_b < thresh {\n    cur_b = max(0, cur_b - pen)\n  } else if cur_b > cap * 2 {\n    cur_b = cap * 2 + (cur_b - cap * 2) / 3\n  }\n}\nfor j in 0..4 {\n  if cur_q1 + cur_q2 > 0 {\n    take = min(cur_q1 + cur_q2, rate1 + rate2)\n    cur_q1 = max(0, cur_q1 - take / 2)\n    cur_q2 = max(0, cur_q2 - (take - take / 2))\n    cur_b = cur_b + take\n  }\n}\nrem = cur_q1 + cur_q2\ngross = max(0, cur_b - rem * 2)\ntax = (gross * tax_pct) / 100\nreturn max(0, gross - tax)",
    }

    py_refs = {
        "hard_coupled_two_phase_tank_loop": "def solve(init, steps, thresh, drain_div, base_drain, inflow, cap, odd_pen):\n    s = init\n    for i in range(steps):\n        if i % 2 == 0:\n            if s >= thresh:\n                s = max(0, s - (s - thresh) // drain_div - base_drain)\n            else:\n                s = min(cap, s + inflow)\n        else:\n            s = s + (s % 11) + inflow // 2\n            if s > cap:\n                s = max(0, cap - odd_pen)\n    return s\n",
        "hard_alternating_mod_recurrence": "def solve(init, steps1, steps2, mult, add1, sub1, mod_m, cap):\n    s = init\n    for i in range(steps1):\n        r = (i + s) % 3\n        if r == 0:\n            s = (s * mult + add1) % mod_m\n        elif r == 1:\n            s = max(0, s - sub1)\n        else:\n            s = min(cap, s + add1 // 2 + i)\n    for j in range(steps2):\n        if j % 2 == 0:\n            s = min(cap, s + (s % 7) + add1 // 3)\n        else:\n            s = max(0, s - sub1 // 2 - (j % 5))\n    return s\n",
        "hard_tiered_carryover_ledger": "def solve(start, months, income, expense, min_bal, fee, roll_cap, tier1, rate1, rate2):\n    s = start\n    for i in range(months):\n        s = s + income - expense\n        if s < min_bal:\n            s = max(0, s - fee)\n        elif s > roll_cap:\n            s = roll_cap + (s - roll_cap) // 2\n    if s <= tier1:\n        return max(0, s - fee)\n    elif s <= tier1 * 2:\n        return max(0, s - fee - ((s - tier1) * rate1) // 100)\n    else:\n        return max(0, s - fee - (tier1 * rate1) // 100 - ((s - tier1 * 2) * rate2) // 100)\n",
        "hard_piecewise_clamp_cascade": "def solve(x, cut1, cut2, cut3, r1, r2, r3, r4, lo_floor, hi_cap):\n    t1 = min(x, cut1) * r1\n    t2 = min(cut2 - cut1, max(0, x - cut1)) * r2\n    t3 = min(cut3 - cut2, max(0, x - cut2)) * r3\n    t4 = max(0, x - cut3) * r4\n    raw = (t1 + t2 + t3 + t4) // 100\n    if x > cut3:\n        if raw % 2 == 1:\n            adj = raw + raw // 10 + 15\n        else:\n            adj = raw + (x - cut3) // 4\n    elif x <= cut1:\n        adj = max(0, raw - raw // 5)\n    elif x > cut2:\n        adj = raw + (x - cut2) // 6\n    else:\n        adj = raw\n    return min(hi_cap, max(lo_floor, adj))\n",
        "ultra_coupled_3reg_pipeline": "def solve(a0, b0, c0, steps, cap_a, cap_b, k_ab, k_bc, mod_m, bonus):\n    a = a0\n    b = b0\n    c = c0\n    for i in range(steps):\n        r = (i + a + b) % 3\n        if r == 0:\n            t_ab = min(a, b // k_ab + 10)\n            t_bc = min(b, c // k_bc + 5)\n            na = min(cap_a, a - t_ab + (c % mod_m))\n            nb = min(cap_b, b + t_ab - t_bc)\n            nc = max(0, c + t_bc - a // 5)\n        elif r == 1:\n            na = max(0, a - b // 4 + i)\n            nb = min(cap_b, b + (a % 13) + bonus)\n            nc = (c + a // 3 + b // 3) % (cap_a + cap_b)\n        else:\n            na = min(cap_a, (a + c) // 2 + bonus)\n            nb = max(0, b - (c % 17) - i)\n            nc = min(cap_a, c + (b % 19) + 1)\n        a = na\n        b = nb\n        c = nc\n    if a >= b and b >= c:\n        return a * 2 + b - c // 2\n    elif b > a:\n        return b * 2 + c - a // 3\n    else:\n        return a + b + c\n",
        "ultra_dual_queue_scheduler": "def solve(q1, q2, budget, steps, rate1, rate2, thresh, pen, cap, tax_pct):\n    cur_q1 = q1\n    cur_q2 = q2\n    cur_b = budget\n    for i in range(steps):\n        d1 = min(cur_q1, rate1 + (i % 4) * 5)\n        d2 = min(cur_q2, rate2 + (cur_b % 7))\n        if cur_q1 >= cur_q2:\n            cur_q1 = cur_q1 - d1\n            cur_q2 = min(cap, cur_q2 + d1 // 3)\n            cur_b = cur_b + d1 * 2 - d2\n        else:\n            cur_q2 = cur_q2 - d2\n            cur_q1 = min(cap, cur_q1 + d2 // 2)\n            cur_b = cur_b + d2 * 2 - d1\n        cur_b = max(0, cur_b)\n        if cur_b < thresh:\n            cur_b = max(0, cur_b - pen)\n        elif cur_b > cap * 2:\n            cur_b = cap * 2 + (cur_b - cap * 2) // 3\n    for j in range(4):\n        if cur_q1 + cur_q2 > 0:\n            take = min(cur_q1 + cur_q2, rate1 + rate2)\n            cur_q1 = max(0, cur_q1 - take // 2)\n            cur_q2 = max(0, cur_q2 - (take - take // 2))\n            cur_b = cur_b + take\n    rem = cur_q1 + cur_q2\n    gross = max(0, cur_b - rem * 2)\n    tax = (gross * tax_pct) // 100\n    return max(0, gross - tax)\n",
    }

    total_probes = 0
    for idx, t in enumerate(tasks):
        assert "Public check" not in t["prompt"]
        assert "=>" not in t["prompt"]
        parsed = vm.call({"op": "parse_problem", "prompt": t["prompt"]})
        assert parsed["ok"] and parsed["public_checks_len"] == 0
        pnames = parsed["param_names"]
        probes = generate_8_synthetic_probes(parsed["target_args"], idx)
        total_probes += len(probes)

        rres = vm.call({"op": "eval_rust_dsl", "code": rust_refs[t["family"]], "param_names": pnames, "probes": probes})
        assert rres["ok"], f"Rust ref failed on {t['task_id']}: {rres}"
        rvals = rres["values"]
        assert rvals[0] == t["expected"], f"Rust ref target mismatch on {t['task_id']}: {rvals[0]} != {t['expected']}"

        pfn = compile_sandboxed_python(py_refs[t["family"]], pnames)
        pvals = [eval_sandboxed_python(pfn, pnames, pr) for pr in probes]
        assert pvals[0] == t["expected"], f"Py ref target mismatch on {t['task_id']}: {pvals[0]} != {t['expected']}"
        assert rvals == pvals, f"Ref Rust vs Py probe mismatch on {t['task_id']}: {rvals} != {pvals}"

    assert total_probes == 256, f"expected 256 probes, got {total_probes}"


# ---------------------------------------------------------------------------
# Prompt Builders (Strictly `prompt: str` ONLY — Zero Ground-Truth Access!)
# ---------------------------------------------------------------------------


def build_python_synthesis_prompt(
    task_prompt: str,
    param_names: list[str],
    variant: int,
    repair_fb: tuple[str, str] | None,
) -> tuple[str, str]:
    sig = ", ".join(param_names)
    examples = (
        "Syntax examples (unrelated toy functions):\n"
        "Example 1 (rectangle perimeter):\n"
        "```python\n"
        "def solve(width, height):\n"
        "    return (width + height) * 2\n"
        "```\n"
        "Example 2 (bounded counter loop):\n"
        "```python\n"
        "def solve(start, inc, reps, hi):\n"
        "    acc = start\n"
        "    for i in range(reps):\n"
        "        acc = min(hi, acc + inc + i)\n"
        "    return acc\n"
        "```"
    )
    if repair_fb is not None:
        prev_code, prev_err = repair_fb
        user_msg = (
            "Fix your previous pure-integer Python function body so it compiles and matches the specification on all inputs. "
            "Use ONLY integer literals, function parameters, local variables, `+ - * // %` (NEVER `/` float division!), "
            "`min(a, b)`, `max(a, b)` (NO `clamp`, NO `abs`, NO imports!), `if/elif/else` (`and`/`or`/`not`), `for i in range(n):`, and `return`. "
            "Do NOT assign constants to input parameters.\n\n"
            f"{examples}\n\nTask:\n{task_prompt}\n\nYour previous attempt:\n```python\n{prev_code}\n```\n"
            f"Observed issue:\n{prev_err}\n\nOutput the corrected function body only."
        )
    else:
        guidance = (
            "Implement `def solve(...)` in pure integer Python using ONLY the given parameters, `+`, `-`, `*`, `//` (integer floor division — NEVER `/`), `%`, `min(a, b)`, `max(a, b)` (express clamp(v, lo, hi) as min(hi, max(lo, v)); NO imports, NO floats, NO abs), `if/elif/else`, `for i in range(n):`, local variables, and `return`. Do NOT evaluate the target query by hand."
            if variant == 0
            else "Write `def solve(...)` step by step in pure integer Python using short local variables, `//` (NEVER `/`), `%`, `min`, `max`, `if/elif/else`, and `for i in range(n):`, ending with `return ...`. No imports, no floats, no `clamp`/`abs`."
        )
        user_msg = f"{guidance}\n\n{examples}\n\nNow write the function for this task:\n{task_prompt}"
    asst_prefix = f"```python\ndef solve({sig}):\n"
    return user_msg, asst_prefix


class InklingHttpClient:
    def __init__(self, url: str):
        self.url = url
        self.lock = threading.Lock()
        self.calls = 0
        self.prompt_tokens = 0
        self.generated_tokens = 0
        self.prompt_ms = 0.0
        self.decode_ms = 0.0
        self.wall_ms = 0.0

    def complete(self, user_msg: str, asst_prefix: str, max_tokens: int, stops: list[str]) -> tuple[str, int, int, float]:
        full_prompt = (
            f"<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
            f"<|message_user|><|content_text|>{user_msg}<|end_message|>"
            f"<|message_model|><|content_text|>{asst_prefix}"
        )
        payload = {
            "prompt": full_prompt,
            "n_predict": max_tokens,
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 1,
            "seed": 42,
            "cache_prompt": False,
            "stop": ["<|end_message|>", "<|content_model_end_sampling|>"] + list(stops),
        }
        body = json.dumps(payload).encode()
        req = urllib.request.Request(self.url, data=body, headers={"Content-Type": "application/json"})
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=180) as r:
            v = json.loads(r.read().decode())
        wall_ms = (time.perf_counter() - t0) * 1000.0
        content = v.get("content", "")
        tim = v.get("timings", {})
        pt = int(tim.get("prompt_n", 0))
        gt = int(tim.get("predicted_n", 0))
        pms = float(tim.get("prompt_ms", 0.0))
        dms = float(tim.get("predicted_ms", 0.0))
        with self.lock:
            self.calls += 1
            self.prompt_tokens += pt
            self.generated_tokens += gt
            self.prompt_ms += pms
            self.decode_ms += dms
            self.wall_ms += wall_ms
        return content, pt, gt, wall_ms

    def telemetry(self) -> dict:
        return {
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "generated_tokens": self.generated_tokens,
            "prompt_ms": self.prompt_ms,
            "decode_ms": self.decode_ms,
            "wall_ms": self.wall_ms,
            "prompt_tok_s": self.prompt_tokens / (self.prompt_ms / 1e3) if self.prompt_ms > 0 else 0.0,
            "decode_tok_s": self.generated_tokens / (self.decode_ms / 1e3) if self.decode_ms > 0 else 0.0,
        }


def split_rust_chat_prompt(full: str) -> tuple[str, str]:
    parts = full.split("\n\nAssistant: <think></think>\n", 1)
    user_msg = parts[0][6:].strip() if parts[0].startswith("User: ") else parts[0].strip()
    asst_prefix = parts[1] if len(parts) > 1 else ""
    return user_msg, asst_prefix


def exact_mcnemar(a: list[bool], b: list[bool]) -> dict:
    assert len(a) == len(b)
    n = len(a)
    ap = sum(a)
    bp = sum(b)
    gains = sum(1 for x, y in zip(a, b) if x and not y)
    losses = sum(1 for x, y in zip(a, b) if (not x) and y)
    m = gains + losses

    def binom_tail(k: int, m_tot: int) -> float:
        if m_tot == 0:
            return 1.0
        return min(1.0, sum(math.comb(m_tot, i) for i in range(k, m_tot + 1)) / (2 ** m_tot))

    p1 = 1.0 if m == 0 else binom_tail(gains, m)
    p2 = 1.0 if m == 0 else min(1.0, 2.0 * binom_tail(max(gains, losses), m))
    return {
        "n_tasks": n,
        "a_passed": ap,
        "b_passed": bp,
        "a_pass_rate": ap / n,
        "b_pass_rate": bp / n,
        "delta_pp": 100.0 * (ap - bp) / n,
        "gains": gains,
        "losses": losses,
        "net_gains": gains - losses,
        "p_one_sided_exact": p1,
        "p_two_sided_exact": p2,
    }


def eval_python_on_probes(raw_py: str, pnames: list[str], probes: list[list[int]]) -> dict:
    try:
        fn = compile_sandboxed_python(raw_py, pnames)
    except PySandboxError as e:
        return {"ok": False, "stage": "compile", "error": e.msg}
    vals = []
    for pi, pr in enumerate(probes):
        try:
            vals.append(eval_sandboxed_python(fn, pnames, pr))
        except PySandboxError as e:
            return {"ok": False, "stage": "runtime", "probe_idx": pi, "error": e.msg}
    return {"ok": True, "values": vals}


def format_probe(pnames: list[str], args: list[int]) -> str:
    return ", ".join(f"{k}={v}" for k, v in zip(pnames, args))


def assert_no_host_leaks(serialized: str):
    for forbidden in ["/home/", "/Users/", "/root/", "/nix/store/", "/tmp/", "192.168."]:
        assert forbidden not in serialized, f"output JSON leaked forbidden host fragment: {forbidden}"


def main():
    if len(sys.argv) >= 3 and sys.argv[1] == "--pre-gpu-only":
        vm_bin = sys.argv[2]
        run_sandbox_security_tests()
        vm = RustVmBridge(vm_bin)
        try:
            verify_boolean_cross_vm_parity(vm)
            tasks = build_32_tasks()
            verify_32_dual_expressibility(vm, tasks)
        finally:
            vm.close()
        print(
            "PRE-GPU VERIFICATION PASSED: sandbox security tests + boolean cross-VM parity (&&/||/!/short-circuit) + 32/32 dual-expressibility (256/256 probes)!",
            flush=True,
        )
        return

    if len(sys.argv) != 4:
        print(
            "Usage: wave_x4_sym_runner.py <llama_completion_url> <rust_dsl_vm_eval_bin> <out_json_path>",
            file=sys.stderr,
        )
        sys.exit(2)

    url = sys.argv[1]
    vm_bin = sys.argv[2]
    out_path = sys.argv[3]

    run_sandbox_security_tests()
    vm = RustVmBridge(vm_bin)
    verify_boolean_cross_vm_parity(vm)
    tasks = build_32_tasks()
    verify_32_dual_expressibility(vm, tasks)
    print(
        "Pre-GPU sandbox security tests PASSED + boolean cross-VM parity PASSED + 32/32 dual-expressibility (256/256 probes) PASSED!",
        flush=True,
    )

    # Strictly isolate prompts ONLY for all solvers (zero expected_answer or family peeking!)
    prompts = [t["prompt"] for t in tasks]
    parsed_problems = [vm.call({"op": "parse_problem", "prompt": p}) for p in prompts]

    client = InklingHttpClient(url)
    t_total = time.perf_counter()

    # ------------------------------------------------------------------
    # Arm 1: arm_x4_raw_384 (max_new_tokens=384, -np 2 parallel slots)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    ans_raw: list[int | None] = [None] * len(prompts)
    raw_calls, raw_tok = 0, 0

    def _run_raw(idx: int):
        um = f"{prompts[idx]}\nDo not restate inputs or use LaTeX/markdown. Compute carefully and finish with `Final Answer: <integer>`."
        content, pt, gt, _ = client.complete(um, "Calculation:\n", MAX_NEW_TOKENS, ["\n\n", "User:"])
        ans = vm.call({"op": "parse_int", "text": content})["answer"]
        return idx, ans, pt + gt

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        for idx, ans, tok in pool.map(_run_raw, range(len(prompts))):
            ans_raw[idx] = ans
            raw_calls += 1
            raw_tok += tok
    raw_wall_ms = (time.perf_counter() - t0) * 1000.0
    print(f"Arm 1 (arm_x4_raw_384) done in {raw_wall_ms/1000:.1f}s (calls={raw_calls}, tok={raw_tok})", flush=True)

    # ------------------------------------------------------------------
    # Arm 2: arm_x4_single_rust_bool_unverified (upgraded Rust-DSL with && / || / !)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    ans_rust: list[int | None] = [None] * len(prompts)
    rust_calls, rust_tok, rust_cerr, rust_rerr = 0, 0, 0, 0

    def _run_rust(idx: int):
        pp = parsed_problems[idx]
        chat = vm.call({"op": "build_rust_prompt", "prompt": prompts[idx], "variant": 0})["chat_prompt"]
        um, ap = split_rust_chat_prompt(chat)
        raw_code, pt, gt, _ = client.complete(um, ap, MAX_NEW_TOKENS, SYNTH_STOPS)
        ev = vm.call({"op": "eval_rust_dsl", "code": raw_code, "param_names": pp["param_names"], "probes": [pp["target_args"]]})
        return idx, ev, pt + gt

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        for idx, ev, tok in pool.map(_run_rust, range(len(prompts))):
            rust_calls += 1
            rust_tok += tok
            if ev["ok"]:
                ans_rust[idx] = ev["values"][0]
            else:
                if ev.get("stage") == "compile":
                    rust_cerr += 1
                else:
                    rust_rerr += 1
                ans_rust[idx] = None
    rust_wall_ms = (time.perf_counter() - t0) * 1000.0
    print(
        f"Arm 2 (arm_x4_single_rust_bool_unverified) done in {rust_wall_ms/1000:.1f}s (cerr={rust_cerr}, rerr={rust_rerr})",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Arm 3: arm_x4_single_py_unverified (sandboxed pure-integer Python-Subset AST)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    ans_py: list[int | None] = [None] * len(prompts)
    py_calls, py_tok, py_cerr, py_rerr = 0, 0, 0, 0

    def _run_py(idx: int):
        pp = parsed_problems[idx]
        um, ap = build_python_synthesis_prompt(prompts[idx], pp["param_names"], 0, None)
        raw_code, pt, gt, _ = client.complete(um, ap, MAX_NEW_TOKENS, SYNTH_STOPS)
        ev = eval_python_on_probes(raw_code, pp["param_names"], [pp["target_args"]])
        return idx, ev, pt + gt

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        for idx, ev, tok in pool.map(_run_py, range(len(prompts))):
            py_calls += 1
            py_tok += tok
            if ev["ok"]:
                ans_py[idx] = ev["values"][0]
            else:
                if ev.get("stage") == "compile":
                    py_cerr += 1
                else:
                    py_rerr += 1
                ans_py[idx] = None
    py_wall_ms = (time.perf_counter() - t0) * 1000.0
    print(
        f"Arm 3 (arm_x4_single_py_unverified) done in {py_wall_ms/1000:.1f}s (cerr={py_cerr}, rerr={py_rerr})",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Arm 4: arm_x4_dual_rust_py_diff_repair (K <= 2 rounds, 8 probes, strict fail-closed abstention)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    ans_dual: list[int | None] = []
    dual_stats = {
        "llm_calls": 0,
        "rust_dsl_calls": 0,
        "python_subset_calls": 0,
        "total_llm_tokens": 0,
        "consensus_reached": 0,
        "consensus_round_0": 0,
        "consensus_round_1": 0,
        "abstained_no_consensus": 0,
        "compile_faults_caught_rust": 0,
        "compile_faults_caught_py": 0,
        "runtime_faults_caught_rust": 0,
        "runtime_faults_caught_py": 0,
        "differential_disagreements_caught": 0,
        "repaired_from_disagreement": 0,
        "repaired_from_compile_or_runtime_fault": 0,
    }
    dual_consensus_flags: list[bool] = []
    dual_r0_rust_ans: list[int | None] = []
    dual_r0_py_ans: list[int | None] = []
    repair_events: list[dict] = []  # aggregate-only per-task repair type (no trajectories)

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        for idx, prompt in enumerate(prompts):
            pp = parsed_problems[idx]
            pnames = pp["param_names"]
            probes = generate_8_synthetic_probes(pp["target_args"], idx)

            rust_fb = None
            py_fb = None
            had_disagreement = False
            had_fault = False
            agreed_ans = None
            r0_r = None
            r0_p = None

            for rnd in range(2):  # K <= 2 (round 0 + at most 1 differential repair round)
                rreq = {"op": "build_rust_prompt", "prompt": prompt, "variant": rnd % 2}
                if rust_fb is not None:
                    rreq["prev_code"], rreq["prev_err"] = rust_fb
                r_chat = vm.call(rreq)["chat_prompt"]
                r_um, r_ap = split_rust_chat_prompt(r_chat)
                p_um, p_ap = build_python_synthesis_prompt(prompt, pnames, rnd % 2, py_fb)

                fut_r = pool.submit(client.complete, r_um, r_ap, MAX_NEW_TOKENS, SYNTH_STOPS)
                fut_p = pool.submit(client.complete, p_um, p_ap, MAX_NEW_TOKENS, SYNTH_STOPS)
                raw_r, rpt, rgt, _ = fut_r.result()
                raw_p, ppt, pgt, _ = fut_p.result()

                dual_stats["llm_calls"] += 2
                dual_stats["rust_dsl_calls"] += 1
                dual_stats["python_subset_calls"] += 1
                dual_stats["total_llm_tokens"] += rpt + rgt + ppt + pgt

                ev_r = vm.call({"op": "eval_rust_dsl", "code": raw_r, "param_names": pnames, "probes": probes})
                ev_p = eval_python_on_probes(raw_p, pnames, probes)

                if rnd == 0:
                    r0_r = ev_r["values"][0] if ev_r["ok"] else None
                    r0_p = ev_p["values"][0] if ev_p["ok"] else None

                if not ev_r["ok"] or not ev_p["ok"]:
                    had_fault = True
                    if not ev_r["ok"]:
                        if ev_r.get("stage") == "compile":
                            dual_stats["compile_faults_caught_rust"] += 1
                        else:
                            dual_stats["runtime_faults_caught_rust"] += 1
                        rust_fb = (
                            raw_r,
                            f"{ev_r.get('stage')} error: {ev_r.get('error')}. Fix syntax/bounds using `if/else` (supports `&&`, `||`, `!`), `for i in 0..n`, `+ - * / %`, `min`, `max`, `clamp`, `return`.",
                        )
                    else:
                        rust_fb = (
                            raw_r,
                            "Re-check simultaneous updates, compound boolean branch conditions (`&&`, `||`, `!`), and truncating integer division carefully.",
                        )

                    if not ev_p["ok"]:
                        if ev_p.get("stage") == "compile":
                            dual_stats["compile_faults_caught_py"] += 1
                        else:
                            dual_stats["runtime_faults_caught_py"] += 1
                        py_fb = (
                            raw_p,
                            f"{ev_p.get('stage')} error: {ev_p.get('error')}. Use ONLY pure int literals, `+ - * // %` (NEVER `/`), `min`, `max` (NO `clamp`/`abs`), `if/elif/else` (`and`/`or`/`not`), `for i in range(n):`, `return`.",
                        )
                    else:
                        py_fb = (
                            raw_p,
                            "Re-check simultaneous updates, branch conditions, and integer floor division carefully.",
                        )
                    continue

                # Both compiled and ran cleanly on all 8 probes -> check exact differential consensus!
                rvals = ev_r["values"]
                pvals = ev_p["values"]
                diff_idx = next((pi for pi in range(len(probes)) if rvals[pi] != pvals[pi]), None)
                if diff_idx is None:
                    agreed_ans = rvals[0]
                    dual_stats["consensus_reached"] += 1
                    if rnd == 0:
                        dual_stats["consensus_round_0"] += 1
                    else:
                        dual_stats["consensus_round_1"] += 1
                    if had_disagreement:
                        dual_stats["repaired_from_disagreement"] += 1
                        repair_events.append({"task_idx": idx, "outcome": "repaired_disagreement", "round": rnd})
                    elif had_fault:
                        dual_stats["repaired_from_compile_or_runtime_fault"] += 1
                        repair_events.append({"task_idx": idx, "outcome": "repaired_fault", "round": rnd})
                    break
                else:
                    had_disagreement = True
                    dual_stats["differential_disagreements_caught"] += 1
                    pstr = format_probe(pnames, probes[diff_idx])
                    rv, pv = rvals[diff_idx], pvals[diff_idx]
                    rust_fb = (
                        raw_r,
                        f"Differential counterexample on synthetic probe ({pstr}): your Rust-DSL returned {rv}, whereas an independent Python implementation returned {pv}. Re-read every step carefully (simultaneous updates na/nb/nc, branch boundaries `<=` vs `<`, boolean `&&`/`||`, floor/cap order, and integer division) and fix any bug.",
                    )
                    py_fb = (
                        raw_p,
                        f"Differential counterexample on synthetic probe ({pstr}): your Python function returned {pv}, whereas an independent Rust-DSL implementation returned {rv}. Re-read every step carefully (simultaneous updates na/nb/nc, branch boundaries `<=` vs `<`, boolean `and`/`or`, floor/cap order, and integer `//` division) and fix any bug.",
                    )

            dual_r0_rust_ans.append(r0_r)
            dual_r0_py_ans.append(r0_p)
            dual_consensus_flags.append(agreed_ans is not None)
            if agreed_ans is None:
                dual_stats["abstained_no_consensus"] += 1
            ans_dual.append(agreed_ans)

    dual_wall_ms = (time.perf_counter() - t0) * 1000.0
    total_wall_sec = time.perf_counter() - t_total
    vm.close()

    # ------------------------------------------------------------------
    # Post-Hoc Grading & Exact Paired McNemar Across All 3 Slices (16 / 16 / 32)
    # ------------------------------------------------------------------
    def grade(ans_list: list[int | None]):
        bools = [ans == t["expected"] for ans, t in zip(ans_list, tasks)]
        by_slice = {}
        for sl in ("x3e_hard_16", "x3f_ultra_16"):
            idxs = [i for i, t in enumerate(tasks) if t["slice"] == sl]
            passed = sum(bools[i] for i in idxs)
            by_slice[sl] = {"passed": passed, "total": len(idxs), "pass_rate": passed / len(idxs)}
        by_fam = {}
        for t, ok in zip(tasks, bools):
            e = by_fam.setdefault(t["family"], {"slice": t["slice"], "passed": 0, "total": 0})
            e["total"] += 1
            if ok:
                e["passed"] += 1
        for e in by_fam.values():
            e["pass_rate"] = e["passed"] / e["total"]
        return bools, {
            "total_passed": sum(bools),
            "total_tasks": len(bools),
            "total_pass_rate": sum(bools) / len(bools),
            "by_slice": by_slice,
            "by_family": by_fam,
        }

    b_raw, g_raw = grade(ans_raw)
    b_rust, g_rust = grade(ans_rust)
    b_py, g_py = grade(ans_py)
    b_dual, g_dual = grade(ans_dual)
    b_r0_r, g_r0_r = grade(dual_r0_rust_ans)
    b_r0_p, g_r0_p = grade(dual_r0_py_ans)

    false_consensus_all = sum(1 for i, ag in enumerate(dual_consensus_flags) if ag and not b_dual[i])
    false_consensus_16_hard = sum(
        1 for i, ag in enumerate(dual_consensus_flags) if tasks[i]["slice"] == "x3e_hard_16" and ag and not b_dual[i]
    )
    false_consensus_16_ultra = sum(
        1 for i, ag in enumerate(dual_consensus_flags) if tasks[i]["slice"] == "x3f_ultra_16" and ag and not b_dual[i]
    )

    fixed_rust_bugs = sum(1 for i in range(len(tasks)) if (not b_r0_r[i]) and b_dual[i])
    fixed_py_bugs = sum(1 for i in range(len(tasks)) if (not b_r0_p[i]) and b_dual[i])

    def slice_bools(bs: list[bool], sl: str) -> list[bool]:
        return [bs[i] for i, t in enumerate(tasks) if t["slice"] == sl]

    paired = []
    for scope, fn_sel in [
        ("all_32_combined", lambda bs: bs),
        ("x3e_hard_16", lambda bs: slice_bools(bs, "x3e_hard_16")),
        ("x3f_ultra_16", lambda bs: slice_bools(bs, "x3f_ultra_16")),
    ]:
        for name, a_b, b_b in [
            ("dual_rust_py_vs_raw_384", b_dual, b_raw),
            ("dual_rust_py_vs_single_rust_bool_unverified", b_dual, b_rust),
            ("dual_rust_py_vs_single_py_unverified", b_dual, b_py),
            ("single_rust_bool_unverified_vs_raw_384", b_rust, b_raw),
            ("single_py_unverified_vs_raw_384", b_py, b_raw),
            ("single_rust_bool_vs_single_py", b_rust, b_py),
        ]:
            paired.append({"comparison": name, "scope": scope, "stats": exact_mcnemar(fn_sel(a_b), fn_sel(b_b))})

    consensus_reached = dual_stats["consensus_reached"]
    precision_on_accepted = (g_dual["total_passed"] / consensus_reached) if consensus_reached > 0 else 1.0

    dual_stats.update({
        "precision_on_accepted": precision_on_accepted,
        "false_consensus_all": false_consensus_all,
        "false_consensus_x3e_hard_16": false_consensus_16_hard,
        "false_consensus_x3f_ultra_16": false_consensus_16_ultra,
        "fixed_round0_rust_bugs": fixed_rust_bugs,
        "fixed_round0_py_bugs": fixed_py_bugs,
        "diagnostic_round0_single_rust": g_r0_r,
        "diagnostic_round0_single_py": g_r0_p,
        "repair_events_summary": repair_events,
    })

    result = {
        "wave": "wave-x4",
        "title": "Wave X4: Pure-Rust DSL Boolean Logic Upgrade (&& / || / !) + Cap-Compliant Symmetric Rust-DSL <-> Sandboxed Python-Subset AST Zero-Check Differential Repair (N=32, 0 Public Checks)",
        "date_utc": "2026-11-28",
        "scope_qualifier": "Standalone zero-check-point dual-language differential synthesis benchmark on Inkling-2-Mini-UD-Q4_K_M (GGUF, llama.cpp 8e23278 CUDA SM121a on DGX Spark GB10); separate from Pure-Rust simulator VAL campaigns.",
        "target_provenance": {
            "regime": "zero_check_point_dual_language_differential_synthesis",
            "teacher_calls": 0,
            "optimizer_updates": 0,
            "retries_beyond_protocol": 0,
            "sidecar": None,
            "alpha_spent": 0.0,
            "public_checks_per_prompt": 0,
            "ground_truth_peeking": False,
            "cross_arm_llm_memoization": False,
            "prompt_caching_disabled": True,
            "decoding": {
                "temperature": 0.0,
                "seed": 42,
                "thinking_effort_level": 0,
                "max_new_tokens_all_arms": MAX_NEW_TOKENS,
                "exact_token_budget_parity_across_all_4_arms": True,
                "max_repair_rounds": 2,
                "parallel_slots_all_4_arms": 2,
            },
        },
        "campaign_ledger_status": {
            "campaign_id": "continual-multitask-20261125",
            "status": "ACTIVE",
            "latest_verdict": "ADVANCE",
            "latest_promoted_checkpoint": "f5d0ef27",
            "remaining_alpha": 0.04,
            "no_advance_streak": "0/5",
            "wave_x4_alpha_spent": 0.0,
            "production_bundle_untouched": True,
        },
        "model_and_engine": {
            "model_repo": "unsloth/Inkling-2-Mini-GGUF",
            "model_file": "Inkling-2-Mini-UD-Q4_K_M.gguf",
            "model_sha256": MODEL_SHA256,
            "model_bytes": MODEL_BYTES,
            "engine": "llama.cpp llama-server (commit 8e23278, CUDA SM121a, -ngl 99 -c 8192 -np 2 -fa on)",
            "rust_vm_bridge": "Upgraded Wave X4 pure-Rust compile_dsl_to_bytecode (with short-circuit &&, ||, unary !, and parenthesized boolean expressions) + execute_bytecode + unmodified build_synthesis_chat_prompt + parse_prompt_problem + parse_llm_integer_answer",
            "python_sandbox": "Strict ast.parse pure-integer AST interpreter (0 eval/exec/import/attribute/comprehensions/floats/strings; whitelisted min/max/range only; loop_bound<=512; fuel<=4096; signed int64 bounds)",
        },
        "suite": {
            "total_tasks": len(tasks),
            "seeds": {
                "x3e_hard_16": HARD_SEED,
                "x3f_ultra_16": ULTRA_SEED,
            },
            "slices": {
                "x3e_hard_16": {
                    "tasks": 16,
                    "families": [
                        "hard_coupled_two_phase_tank_loop",
                        "hard_alternating_mod_recurrence",
                        "hard_tiered_carryover_ledger",
                        "hard_piecewise_clamp_cascade",
                    ],
                    "selection": "first 4 tasks per family (idx 0..3) from exact Wave X3-e SplitMix64(20261128301) stream",
                    "parameters_per_task": "8-10",
                    "public_checks_per_prompt": 0,
                },
                "x3f_ultra_16": {
                    "tasks": 16,
                    "families": [
                        "ultra_coupled_3reg_pipeline",
                        "ultra_dual_queue_scheduler",
                    ],
                    "selection": "exact 8+8 Wave X3-f SplitMix64(20261128401) stream",
                    "parameters_per_task": "10",
                    "public_checks_per_prompt": 0,
                },
            },
            "probes_per_task_for_differential_consensus": 8,
            "total_synthetic_probes_verified_pre_gpu": 256,
        },
        "pre_gpu_verifications": {
            "sandbox_security_negative_tests_passed": True,
            "boolean_logic_cross_vm_parity_passed": True,
            "dual_expressibility_pre_gpu_verified_32_of_32": True,
            "reference_probe_parity_256_of_256": True,
        },
        "timing_and_cap_disclosure": {
            "total_wall_sec": round(total_wall_sec, 3),
            "dev_gpu_cap_sec": DEV_GPU_CAP_SEC,
            "wave_x4_wall_cap_sec": WAVE_X4_WALL_CAP_SEC,
            "within_dev_gpu_cap": total_wall_sec <= DEV_GPU_CAP_SEC,
            "within_wave_x4_wall_cap": total_wall_sec <= WAVE_X4_WALL_CAP_SEC,
            "client_telemetry": client.telemetry(),
        },
        "arms": [
            {
                "arm_id": "arm_x4_raw_384",
                "llm_calls": raw_calls,
                "total_llm_tokens": raw_tok,
                "wall_ms": round(raw_wall_ms, 2),
                **g_raw,
            },
            {
                "arm_id": "arm_x4_single_rust_bool_unverified",
                "llm_calls": rust_calls,
                "total_llm_tokens": rust_tok,
                "compile_errors": rust_cerr,
                "runtime_errors": rust_rerr,
                "wall_ms": round(rust_wall_ms, 2),
                **g_rust,
            },
            {
                "arm_id": "arm_x4_single_py_unverified",
                "llm_calls": py_calls,
                "total_llm_tokens": py_tok,
                "compile_errors": py_cerr,
                "runtime_errors": py_rerr,
                "wall_ms": round(py_wall_ms, 2),
                **g_py,
            },
            {
                "arm_id": "arm_x4_dual_rust_py_diff_repair",
                "wall_ms": round(dual_wall_ms, 2),
                **g_dual,
                **dual_stats,
            },
        ],
        "paired_statistical_tests": paired,
    }

    serialized = json.dumps(result, indent=2) + "\n"
    assert_no_host_leaks(serialized)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w") as f:
        f.write(serialized)

    print(
        f"DONE Wave X4 in {total_wall_sec:.2f}s (within_dev_gpu_cap={result['timing_and_cap_disclosure']['within_dev_gpu_cap']}, within_1200s={result['timing_and_cap_disclosure']['within_wave_x4_wall_cap']})!",
        flush=True,
    )
    for a in result["arms"]:
        sl = a["by_slice"]
        print(
            f"  {a['arm_id']:38s}: all={a['total_passed']:2d}/32 | hard16={sl['x3e_hard_16']['passed']:2d}/16 | ultra16={sl['x3f_ultra_16']['passed']:2d}/16 | calls={a['llm_calls']:3d} | wall={a['wall_ms']/1000:.1f}s",
            flush=True,
        )
    print(
        "  dual telemetry:",
        {
            k: dual_stats[k]
            for k in [
                "consensus_reached",
                "consensus_round_0",
                "consensus_round_1",
                "abstained_no_consensus",
                "false_consensus_all",
                "compile_faults_caught_rust",
                "compile_faults_caught_py",
                "runtime_faults_caught_rust",
                "runtime_faults_caught_py",
                "differential_disagreements_caught",
                "repaired_from_disagreement",
                "repaired_from_compile_or_runtime_fault",
                "fixed_round0_rust_bugs",
                "fixed_round0_py_bugs",
            ]
        },
        flush=True,
    )


if __name__ == "__main__":
    main()

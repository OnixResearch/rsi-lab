#!/usr/bin/env python3
"""Wave X5: Blind Single-Use External `environment-lab` Lockbox Runner (`envlab-zero-chk-sym-lockbox-v1`)
for Zero-Check Symmetric Dual-Language Differential Consensus & Repair (`Rust-DSL` with `&&`/`||`/`!`
<-> Sandboxed Pure-Integer Python-Subset AST) on Live `Inkling-2-Mini` (`0` Public Checks,
exact `max_new_tokens = 480` parity across ALL 3 arms, `0.0` existing-campaign alpha, `<= 1,250s` wall).

Strictly blind: consumes ONLY stripped `expected == {}` public tasks exported by
`environment-lab export-zero-chk-sym-tasks` (ZERO access to `sealed_contracts.json` or ground truth).
Submits all 3 arms to the external `environment-lab grade-zero-chk-sym-submission` grader ONCE,
verifies 2nd replay is refused with `rc = 1`, and writes aggregate-only
`WAVE_X5_BLIND_LOCKBOX_RESULTS.json` with zero host-local paths or IPs.
"""

import argparse
import ast
import concurrent.futures
import hashlib
import json
import os
import re
import subprocess
import sys
import textwrap
import threading
import time
import urllib.request

MAX_NEW_TOKENS = 480  # Exact token-budget parity across ALL 3 arms!
DEV_GPU_CAP_SEC = 1800.0
WAVE_X5_WALL_CAP_SEC = 1250.0
MAX_AST_NODES = 512
MAX_LOOP_BOUND = 512
MAX_VM_STEPS = 4096
INT64_MIN = -(1 << 63)
INT64_MAX = (1 << 63) - 1

MODEL_NAME = "Inkling-2-Mini-UD-Q4_K_M.gguf"
MODEL_REPO = "unsloth/Inkling-2-Mini-GGUF"
MODEL_SHA256 = "78fcedcf93c5d1bfe83e225513b71392bb52259be0eaa5f8899c856a2e5834ae"
MODEL_BYTES = 16610544608
ENGINE_NAME = "llama.cpp llama-server (commit 8e23278, CUDA SM121a, -ngl 99 -c 8192 -np 2 -fa on)"
LOCKBOX_ID = "envlab-zero-chk-sym-lockbox-v1"
SUBMISSION_SCHEMA = "environment-lab.zero-chk-sym-submission.v1"

SYNTH_STOPS = [
    "```",
    "\n\nUser:",
    "User:",
    "\nExplanation:",
    "\nPublic check",
    "\nTarget query",
]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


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


def verify_boolean_cross_vm_parity(vm: RustVmBridge):
    """Verify upgraded Rust-DSL VM boolean ops (&&, ||, !, and/or/not, parens, short-circuit) match Python AST."""
    rust_sym = (
        "if (a > 0 || b == 5) && !(c == 0) {\n"
        "  if a >= 4 && (b <= 5 || c > 5) {\n"
        "    return a * 10 + b\n"
        "  } else {\n"
        "    return a * 2 + c\n"
        "  }\n"
        "} else if c != 0 && a / c > 1 {\n"
        "  return 99\n"
        "} else {\n"
        "  return -1\n"
        "}"
    )
    rust_kw = (
        "if (a > 0 or b == 5) and not (c == 0) {\n"
        "  if a >= 4 and (b <= 5 or c > 5) {\n"
        "    return a * 10 + b\n"
        "  } else {\n"
        "    return a * 2 + c\n"
        "  }\n"
        "} else if c != 0 and a / c > 1 {\n"
        "  return 99\n"
        "} else {\n"
        "  return -1\n"
        "}"
    )
    py_bool = (
        "def solve(a, b, c):\n"
        "    if (a > 0 or b == 5) and not (c == 0):\n"
        "        if a >= 4 and (b <= 5 or c > 5):\n"
        "            return a * 10 + b\n"
        "        else:\n"
        "            return a * 2 + c\n"
        "    elif c != 0 and a // c > 1:\n"
        "        return 99\n"
        "    else:\n"
        "        return -1\n"
    )
    probes = [
        [a, b, c]
        for a in (0, 2, 4, 10)
        for b in (2, 5, 8)
        for c in (0, 2, 7)
    ]
    r1 = vm.call({"op": "eval_rust_dsl", "code": rust_sym, "param_names": ["a", "b", "c"], "probes": probes})
    assert r1["ok"], f"Rust boolean symbol parity failed: {r1}"
    r2 = vm.call({"op": "eval_rust_dsl", "code": rust_kw, "param_names": ["a", "b", "c"], "probes": probes})
    assert r2["ok"], f"Rust boolean keyword parity failed: {r2}"
    pfn = compile_sandboxed_python(py_bool, ["a", "b", "c"])
    pvals = [eval_sandboxed_python(pfn, ["a", "b", "c"], pr) for pr in probes]
    assert r1["values"] == pvals, f"Rust sym vs Py boolean mismatch: {r1['values']} != {pvals}"
    assert r2["values"] == pvals, f"Rust kw vs Py boolean mismatch: {r2['values']} != {pvals}"


# ---------------------------------------------------------------------------
# Strict Blind Public Task Loader (ZERO Ground-Truth Access!)
# ---------------------------------------------------------------------------


def load_and_verify_stripped_public_tasks(exported_dir: str, vm: RustVmBridge) -> tuple[dict, list[dict], list[dict]]:
    manifest_path = os.path.join(exported_dir, "manifest.json")
    public_path = os.path.join(exported_dir, "public_tasks.json")
    with open(manifest_path, "rb") as f:
        manifest_bytes = f.read()
    with open(public_path, "rb") as f:
        public_bytes = f.read()

    manifest = json.loads(manifest_bytes.decode("utf-8"))
    pub_sha = sha256_bytes(public_bytes)
    assert pub_sha == manifest["public_tasks_sha256"], (
        f"exported public_tasks.json sha256 mismatch: {pub_sha} != {manifest['public_tasks_sha256']}"
    )
    assert manifest["lockbox_id"] == LOCKBOX_ID
    assert manifest["public_checks_per_prompt"] == 0, "lockbox must have 0 public checks per prompt"

    pub_doc = json.loads(public_bytes.decode("utf-8"))
    assert pub_doc["schema_version"] == "environment-lab.zero-chk-sym-public-tasks.v1"
    assert pub_doc["public_checks_per_prompt"] == 0
    tasks = pub_doc["tasks"]
    assert len(tasks) == manifest["total_episodes"] == 32

    allowed_keys = {"task_id", "cohort_index", "episode_index", "prompt", "expected"}
    parsed_problems = []
    for idx, t in enumerate(tasks):
        assert set(t.keys()) == allowed_keys, f"task[{idx}] has disallowed keys: {set(t.keys())}"
        assert t["expected"] == {}, f"task[{idx}] expected must be empty dict"
        prompt = t["prompt"]
        low = prompt.lower()
        for forbidden in ["public check", "worked example", "example 1", "=>", "->"]:
            assert forbidden not in low, f"task[{idx}] leaked forbidden check/example token `{forbidden}`"
        pp = vm.call({"op": "parse_problem", "prompt": prompt})
        assert pp["ok"], f"parse_problem failed on {t['task_id']}: {pp}"
        assert pp["public_checks_len"] == 0, f"task {t['task_id']} parsed non-zero public checks!"
        probes = generate_8_synthetic_probes(pp["target_args"], idx)
        assert len(probes) == 8
        for pr in probes:
            assert all(v >= 2 for v in pr), f"probe has non-positive or <2 value on {t['task_id']}: {pr}"
        parsed_problems.append(pp)

    return manifest, tasks, parsed_problems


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
    p7[0] = max(2, target_args[ref_idx] + (task_idx % 3) - 1)
    probes.append(p7)
    return probes


# ---------------------------------------------------------------------------
# Domain-Neutral Prompt Builders (Strictly `prompt: str` ONLY!)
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
            "Implement `def solve(...)` in pure integer Python using ONLY the given parameters, `+`, `-`, `*`, `//` (integer floor division — NEVER `/`), `%`, `min(a, b)`, `max(a, b)` (express clamp(v, lo, hi) as min(hi, max(lo, v)); NO imports, NO floats, NO abs), `if/elif/else` (with `and`/`or`/`not`), `for i in range(n):`, local variables, and `return`. Do NOT evaluate the target query by hand."
            if variant == 0
            else "Write `def solve(...)` step by step in pure integer Python using short local variables, `//` (NEVER `/`), `%`, `min`, `max`, `if/elif/else` (`and`/`or`/`not`), and `for i in range(n):`, ending with `return ...`. No imports, no floats, no `clamp`/`abs`."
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
            "prompt_ms": round(self.prompt_ms, 2),
            "decode_ms": round(self.decode_ms, 2),
            "wall_ms": round(self.wall_ms, 2),
            "prompt_tok_s": round(self.prompt_tokens / (self.prompt_ms / 1e3), 2) if self.prompt_ms > 0 else 0.0,
            "decode_tok_s": round(self.generated_tokens / (self.decode_ms / 1e3), 2) if self.decode_ms > 0 else 0.0,
        }


def split_rust_chat_prompt(full: str) -> tuple[str, str]:
    parts = full.split("\n\nAssistant: <think></think>\n", 1)
    user_msg = parts[0][6:].strip() if parts[0].startswith("User: ") else parts[0].strip()
    asst_prefix = parts[1] if len(parts) > 1 else ""
    return user_msg, asst_prefix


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
    ap = argparse.ArgumentParser(description="Wave X5 Blind Single-Use External Lockbox Runner")
    ap.add_argument("--pre-gpu-only", action="store_true", help="Run pre-GPU security, parity, and blind export checks only")
    ap.add_argument("--rust-vm-bin", required=True, help="Path to rust_dsl_vm_eval binary")
    ap.add_argument("--exported-dir", help="Path to stripped exported zero-check lockbox directory")
    ap.add_argument("--llama-url", help="llama-server /completion URL")
    ap.add_argument("--envlab-bin", help="Path to environment-lab release binary")
    ap.add_argument("--population-dir", help="Path to environment-lab population directory")
    ap.add_argument("--sealed-dir", help="Path to environment-lab sealed directory (passed ONLY to external grader!)")
    ap.add_argument("--lockbox-ledger", help="Path to environment-lab lockbox_ledger.json")
    ap.add_argument("--submission-out", help="Path to write submission JSON for external grader")
    ap.add_argument("--grade-out-dir", help="Fresh output directory for 1st external grading")
    ap.add_argument("--replay-out-dir", help="Fresh output directory for 2nd replay refusal check")
    ap.add_argument("--results-out", help="Output path for aggregate-only WAVE_X5_BLIND_LOCKBOX_RESULTS.json")
    ap.add_argument("--envlab-commit", default="unpinned", help="Frozen environment-lab git commit SHA")
    ap.add_argument("--rsilab-commit", default="unpinned", help="Frozen rsi-lab git commit SHA")
    args = ap.parse_args()

    run_sandbox_security_tests()
    vm = RustVmBridge(args.rust_vm_bin)
    try:
        verify_boolean_cross_vm_parity(vm)
        if args.pre_gpu_only:
            exported_checked = 0
            if args.exported_dir:
                _, tasks, _ = load_and_verify_stripped_public_tasks(args.exported_dir, vm)
                exported_checked = len(tasks)
            print(
                f"PRE-GPU VERIFICATION PASSED: sandbox security tests + boolean cross-VM parity (&&/||/!/and/or/not/short-circuit) + exported_blind_tasks_checked={exported_checked} (0 public checks, expected=={{}})!",
                flush=True,
            )
            return

        for req_arg in [
            "exported_dir",
            "llama_url",
            "envlab_bin",
            "population_dir",
            "sealed_dir",
            "lockbox_ledger",
            "submission_out",
            "grade_out_dir",
            "replay_out_dir",
            "results_out",
        ]:
            if not getattr(args, req_arg):
                raise SystemExit(f"missing required argument --{req_arg.replace('_', '-')}")

        manifest, tasks, parsed_problems = load_and_verify_stripped_public_tasks(args.exported_dir, vm)
        print(
            f"Loaded {len(tasks)} strictly stripped blind tasks from `{manifest['lockbox_id']}` (public_checks_per_prompt=0, public_tasks_sha256={manifest['public_tasks_sha256'][:12]}...)",
            flush=True,
        )

        client = InklingHttpClient(args.llama_url)
        t_total = time.perf_counter()

        # ------------------------------------------------------------------
        # Arm 1: arm_x5_raw_480 (max_new_tokens=480, -np 2 parallel slots)
        # ------------------------------------------------------------------
        t0 = time.perf_counter()
        raw_responses: list[dict | None] = [None] * len(tasks)

        def _run_raw(idx: int):
            t = tasks[idx]
            um = f"{t['prompt']}\nDo not restate inputs or use LaTeX/markdown. Compute carefully and finish with `Final Answer: <integer>`."
            content, pt, gt, wms = client.complete(um, "Calculation:\n", MAX_NEW_TOKENS, ["\n\n", "User:"])
            ans = vm.call({"op": "parse_int", "text": content})["answer"]
            return idx, {
                "task_id": t["task_id"],
                "answer": ans,
                "abstained": ans is None,
                "consensus_reached": False,
                "claimed_pass": False,
                "repair_rounds": 0,
                "wall_ms": round(wms, 2),
                "llm_calls": 1,
                "llm_tokens": pt + gt,
            }

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            for idx, rec in pool.map(_run_raw, range(len(tasks))):
                raw_responses[idx] = rec
        raw_wall_ms = (time.perf_counter() - t0) * 1000.0
        print(f"Arm 1 (arm_x5_raw_480) done in {raw_wall_ms/1000:.1f}s", flush=True)

        # ------------------------------------------------------------------
        # Arm 2: arm_x5_single_rust_bool_unverified (1-shot upgraded Rust-DSL)
        # ------------------------------------------------------------------
        t0 = time.perf_counter()
        rust_responses: list[dict | None] = [None] * len(tasks)
        rust_cerr, rust_rerr = 0, 0

        def _run_rust(idx: int):
            t = tasks[idx]
            pp = parsed_problems[idx]
            chat = vm.call({"op": "build_rust_prompt", "prompt": t["prompt"], "variant": 0})["chat_prompt"]
            um, ap = split_rust_chat_prompt(chat)
            raw_code, pt, gt, wms = client.complete(um, ap, MAX_NEW_TOKENS, SYNTH_STOPS)
            ev = vm.call({"op": "eval_rust_dsl", "code": raw_code, "param_names": pp["param_names"], "probes": [pp["target_args"]]})
            ans = ev["values"][0] if ev["ok"] else None
            err_stage = None if ev["ok"] else ev.get("stage", "runtime")
            return idx, err_stage, {
                "task_id": t["task_id"],
                "answer": ans,
                "abstained": ans is None,
                "consensus_reached": False,
                "claimed_pass": False,
                "repair_rounds": 0,
                "wall_ms": round(wms, 2),
                "llm_calls": 1,
                "llm_tokens": pt + gt,
            }

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            for idx, err_stage, rec in pool.map(_run_rust, range(len(tasks))):
                rust_responses[idx] = rec
                if err_stage == "compile":
                    rust_cerr += 1
                elif err_stage is not None:
                    rust_rerr += 1
        rust_wall_ms = (time.perf_counter() - t0) * 1000.0
        print(
            f"Arm 2 (arm_x5_single_rust_bool_unverified) done in {rust_wall_ms/1000:.1f}s (cerr={rust_cerr}, rerr={rust_rerr})",
            flush=True,
        )

        # ------------------------------------------------------------------
        # Arm 3: arm_x5_dual_rust_py_diff_repair (K<=2, 8 probes, fail-closed)
        # ------------------------------------------------------------------
        t0 = time.perf_counter()
        dual_responses: list[dict] = []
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

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            for idx, t in enumerate(tasks):
                prompt = t["prompt"]
                pp = parsed_problems[idx]
                pnames = pp["param_names"]
                probes = generate_8_synthetic_probes(pp["target_args"], idx)

                rust_fb = None
                py_fb = None
                had_disagreement = False
                had_fault = False
                agreed_ans = None
                task_calls = 0
                task_tokens = 0
                task_t0 = time.perf_counter()
                rounds_used = 0

                for rnd in range(2):  # K <= 2 (round 0 + at most 1 counterexample-guided repair round)
                    rounds_used = rnd + 1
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

                    task_calls += 2
                    task_tokens += rpt + rgt + ppt + pgt
                    dual_stats["llm_calls"] += 2
                    dual_stats["rust_dsl_calls"] += 1
                    dual_stats["python_subset_calls"] += 1
                    dual_stats["total_llm_tokens"] += rpt + rgt + ppt + pgt

                    ev_r = vm.call({"op": "eval_rust_dsl", "code": raw_r, "param_names": pnames, "probes": probes})
                    ev_p = eval_python_on_probes(raw_p, pnames, probes)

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
                                "Re-check compound boolean branch conditions (`&&`, `||`, `!`), state updates, and integer division carefully.",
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
                                "Re-check compound boolean branch conditions (`and`/`or`/`not`), state updates, and integer `//` division carefully.",
                            )
                        continue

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
                        elif had_fault:
                            dual_stats["repaired_from_compile_or_runtime_fault"] += 1
                        break
                    else:
                        had_disagreement = True
                        dual_stats["differential_disagreements_caught"] += 1
                        pstr = format_probe(pnames, probes[diff_idx])
                        rv, pv = rvals[diff_idx], pvals[diff_idx]
                        rust_fb = (
                            raw_r,
                            f"Differential counterexample on synthetic probe ({pstr}): your Rust-DSL returned {rv}, whereas an independent Python implementation returned {pv}. Re-read every step carefully (compound boolean `&&`/`||`/`!` precedence, branch boundaries `<=` vs `<`, state update order, and integer division) and fix any bug.",
                        )
                        py_fb = (
                            raw_p,
                            f"Differential counterexample on synthetic probe ({pstr}): your Python function returned {pv}, whereas an independent Rust-DSL implementation returned {rv}. Re-read every step carefully (compound boolean `and`/`or`/`not` precedence, branch boundaries `<=` vs `<`, state update order, and integer `//` division) and fix any bug.",
                        )

                task_wall_ms = (time.perf_counter() - task_t0) * 1000.0
                if agreed_ans is None:
                    dual_stats["abstained_no_consensus"] += 1
                dual_responses.append({
                    "task_id": t["task_id"],
                    "answer": agreed_ans,
                    "abstained": agreed_ans is None,
                    "consensus_reached": agreed_ans is not None,
                    "claimed_pass": False,
                    "repair_rounds": max(0, rounds_used - 1),
                    "wall_ms": round(task_wall_ms, 2),
                    "llm_calls": task_calls,
                    "llm_tokens": task_tokens,
                })

        dual_wall_ms = (time.perf_counter() - t0) * 1000.0
        total_gpu_wall_sec = time.perf_counter() - t_total
        print(
            f"Arm 3 (arm_x5_dual_rust_py_diff_repair) done in {dual_wall_ms/1000:.1f}s (total GPU wall={total_gpu_wall_sec:.1f}s, consensus={dual_stats['consensus_reached']}/32, abstained={dual_stats['abstained_no_consensus']})",
            flush=True,
        )
    finally:
        vm.close()

    # ------------------------------------------------------------------
    # Build Submission & Submit ONCE to Independent External Grader
    # ------------------------------------------------------------------
    submission = {
        "schema_version": SUBMISSION_SCHEMA,
        "lockbox_id": LOCKBOX_ID,
        "attempt_id": "wave-x5-zero-chk-sym-lockbox-v1",
        "candidate_arm_id": "arm_x5_dual_rust_py_diff_repair",
        "candidate_sha256": sha256_text(f"{args.rsilab_commit}:arm_x5_dual_rust_py_diff_repair:480"),
        "root_arm_id": "arm_x5_raw_480",
        "root_sha256": sha256_text(f"{args.rsilab_commit}:arm_x5_raw_480:480"),
        "model_name": MODEL_NAME,
        "model_sha256": MODEL_SHA256,
        "engine_name": ENGINE_NAME,
        "device_name": "NVIDIA GB10 (DGX Spark)",
        "max_new_tokens": MAX_NEW_TOKENS,
        "arms": [
            {
                "arm_id": "arm_x5_raw_480",
                "state_sha256": sha256_text("arm_x5_raw_480:480"),
                "compile_errors": 0,
                "runtime_errors": 0,
                "differential_disagreements_caught": 0,
                "repaired_from_disagreement": 0,
                "repaired_from_fault": 0,
                "responses": raw_responses,
            },
            {
                "arm_id": "arm_x5_single_rust_bool_unverified",
                "state_sha256": sha256_text("arm_x5_single_rust_bool_unverified:480"),
                "compile_errors": rust_cerr,
                "runtime_errors": rust_rerr,
                "differential_disagreements_caught": 0,
                "repaired_from_disagreement": 0,
                "repaired_from_fault": 0,
                "responses": rust_responses,
            },
            {
                "arm_id": "arm_x5_dual_rust_py_diff_repair",
                "state_sha256": sha256_text("arm_x5_dual_rust_py_diff_repair:480"),
                "compile_errors": dual_stats["compile_faults_caught_rust"] + dual_stats["compile_faults_caught_py"],
                "runtime_errors": dual_stats["runtime_faults_caught_rust"] + dual_stats["runtime_faults_caught_py"],
                "differential_disagreements_caught": dual_stats["differential_disagreements_caught"],
                "repaired_from_disagreement": dual_stats["repaired_from_disagreement"],
                "repaired_from_fault": dual_stats["repaired_from_compile_or_runtime_fault"],
                "responses": dual_responses,
            },
        ],
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.submission_out)), exist_ok=True)
    sub_bytes = (json.dumps(submission, indent=2) + "\n").encode("utf-8")
    with open(args.submission_out, "wb") as f:
        f.write(sub_bytes)
    sub_sha256 = sha256_bytes(sub_bytes)

    grade_cmd = [
        args.envlab_bin,
        "grade-zero-chk-sym-submission",
        "--submission", args.submission_out,
        "--lockbox-ledger", args.lockbox_ledger,
        "--population-dir", args.population_dir,
        "--sealed-dir", args.sealed_dir,
        "--out", args.grade_out_dir,
    ]
    g1 = subprocess.run(grade_cmd, capture_output=True, text=True)
    if g1.returncode != 0:
        raise RuntimeError(f"1st external grade failed (rc={g1.returncode}): {g1.stderr}")
    print(g1.stdout, flush=True)

    # Verify 2nd replay is STRICTLY refused with rc = 1!
    replay_cmd = [
        args.envlab_bin,
        "grade-zero-chk-sym-submission",
        "--submission", args.submission_out,
        "--lockbox-ledger", args.lockbox_ledger,
        "--population-dir", args.population_dir,
        "--sealed-dir", args.sealed_dir,
        "--out", args.replay_out_dir,
    ]
    g2 = subprocess.run(replay_cmd, capture_output=True, text=True)
    assert g2.returncode == 1, f"expected 2nd replay rc=1, got rc={g2.returncode}: {g2.stderr}"
    assert "ALREADY been consumed" in g2.stderr, f"unexpected 2nd replay stderr: {g2.stderr}"
    assert not os.path.exists(args.replay_out_dir), "replay_out_dir should not exist after refused 2nd replay"
    print(f"2nd replay refused as required: rc={g2.returncode} ({g2.stderr.strip()})", flush=True)

    with open(os.path.join(args.grade_out_dir, "aggregate_verdict.json"), "rb") as f:
        verdict_bytes = f.read()
    with open(os.path.join(args.grade_out_dir, "receipt.json"), "rb") as f:
        receipt_bytes = f.read()
    external_verdict = json.loads(verdict_bytes.decode("utf-8"))
    external_receipt = json.loads(receipt_bytes.decode("utf-8"))

    result = {
        "wave": "wave-x5",
        "title": "Wave X5: Blind Single-Use External `environment-lab` Lockbox (`envlab-zero-chk-sym-lockbox-v1`) for Zero-Check Symmetric Dual-Language RSI (`Inkling-2-Mini`, 0 Public Checks, max_new_tokens=480)",
        "date_utc": "2026-11-28",
        "scope_qualifier": "Standalone blind single-use external `environment-lab` lockbox (`envlab-zero-chk-sym-lockbox-v1`, 4x8=32 stripped `expected=={}` tasks, 0 public checks) evaluated on Inkling-2-Mini-UD-Q4_K_M (GGUF, llama.cpp 8e23278 CUDA SM121a on DGX Spark GB10); separate from Pure-Rust simulator VAL campaigns.",
        "target_provenance": {
            "regime": "zero_check_point_dual_language_differential_synthesis_blind_external_lockbox",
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
                "exact_token_budget_parity_across_all_3_arms": True,
                "max_repair_rounds": 2,
                "synthetic_probes_per_task": 8,
                "parallel_slots_all_3_arms": 2,
            },
        },
        "campaign_ledger_status": {
            "campaign_id": "continual-multitask-20261125",
            "status": "ACTIVE",
            "latest_verdict": "ADVANCE",
            "latest_promoted_checkpoint": "f5d0ef27",
            "remaining_alpha": 0.04,
            "no_advance_streak": "0/5",
            "wave_x5_alpha_spent": 0.0,
            "production_bundle_untouched": True,
        },
        "frozen_provenance_commits": {
            "environment_lab_pre_consumption_commit": args.envlab_commit,
            "rsi_lab_pre_consumption_commit": args.rsilab_commit,
        },
        "model_and_engine": {
            "model_repo": MODEL_REPO,
            "model_file": MODEL_NAME,
            "model_sha256": MODEL_SHA256,
            "model_bytes": MODEL_BYTES,
            "engine": ENGINE_NAME,
            "rust_vm_bridge": "Upgraded Wave X4 pure-Rust compile_dsl_to_bytecode (with short-circuit &&, ||, unary !, and/or/not, parenthesized boolean expressions) + execute_bytecode + unmodified build_synthesis_chat_prompt + parse_prompt_problem + parse_llm_integer_answer",
            "python_sandbox": "Strict ast.parse pure-integer AST interpreter (0 eval/exec/import/attribute/comprehensions/floats/strings; whitelisted min/max/range only; loop_bound<=512; fuel<=4096; signed int64 bounds)",
        },
        "pre_gpu_verifications": {
            "sandbox_security_negative_tests_passed": True,
            "boolean_logic_cross_vm_parity_passed": True,
            "stripped_public_tasks_verified_zero_check_32_of_32": True,
            "all_256_synthetic_probes_positive_verified": True,
        },
        "timing_and_cap_disclosure": {
            "total_gpu_wall_sec": round(total_gpu_wall_sec, 3),
            "arm_wall_sec": {
                "arm_x5_raw_480": round(raw_wall_ms / 1000.0, 3),
                "arm_x5_single_rust_bool_unverified": round(rust_wall_ms / 1000.0, 3),
                "arm_x5_dual_rust_py_diff_repair": round(dual_wall_ms / 1000.0, 3),
            },
            "dev_gpu_cap_sec": DEV_GPU_CAP_SEC,
            "wave_x5_wall_cap_sec": WAVE_X5_WALL_CAP_SEC,
            "within_dev_gpu_cap": total_gpu_wall_sec <= DEV_GPU_CAP_SEC,
            "within_wave_x5_wall_cap": total_gpu_wall_sec <= WAVE_X5_WALL_CAP_SEC,
            "client_telemetry": client.telemetry(),
        },
        "dual_arm_internal_telemetry": dual_stats,
        "external_lockbox_audit": {
            "lockbox_id": LOCKBOX_ID,
            "public_tasks_sha256": manifest["public_tasks_sha256"],
            "sealed_contracts_sha256": manifest["sealed_contracts_sha256"],
            "submission_sha256": sub_sha256,
            "aggregate_verdict_sha256": sha256_bytes(verdict_bytes),
            "receipt_sha256": sha256_bytes(receipt_bytes),
            "second_replay_refused_rc1": True,
            "second_replay_exit_code": g2.returncode,
            "cohort_digests": manifest["cohort_digests"],
            "external_receipt": external_receipt,
            "external_aggregate_verdict": external_verdict,
        },
        "verdict": external_verdict["decision"],
    }

    serialized = json.dumps(result, indent=2) + "\n"
    assert_no_host_leaks(serialized)
    os.makedirs(os.path.dirname(os.path.abspath(args.results_out)), exist_ok=True)
    with open(args.results_out, "w", encoding="utf-8") as f:
        f.write(serialized)

    print(
        f"DONE Wave X5 Blind Lockbox in {total_gpu_wall_sec:.2f}s | verdict={result['verdict']} | within_1250s={result['timing_and_cap_disclosure']['within_wave_x5_wall_cap']} | 2nd_replay_rc=1",
        flush=True,
    )


if __name__ == "__main__":
    main()

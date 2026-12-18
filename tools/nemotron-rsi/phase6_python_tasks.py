"""Phase-6 (`Nemotron-Native-Python-RLVR-v1`) native Python algorithmic synthesis suite.

Eliminates Phase-5's 72% synthetic-DSL opcode-prior tax (`E_SSA_BAD_OP`) by moving
pure binary-verifier Dr. GRPO onto native Python 3 algorithmic verification (`10`
parameterized algorithmic families: `8` train/eval + `2` strictly unseen OOF transfer
families, `192` strictly unique tasks, `0%` overlap with prior waves, isolated
subprocess verification with strict CPU/RAM/AST safety guards).
"""

from __future__ import annotations

import ast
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
from typing import Any, Callable, Sequence

P6_UNIFIED_MAX_TOKENS = 1280
P6_UNIFIED_ENABLE_THINKING = False
P6_NEMOTRON_THINK_OPEN_ID = 12
P6_NEMOTRON_THINK_CLOSE_ID = 13

P6_PYTHON_SYSTEM_PROMPT = (
    "You are an expert Python 3 algorithms engineer.\n"
    "Response format:\n"
    "1. First write a concise 3-5 line `# PLAN:` comment outlining the exact O(N log N) / DP / state-machine algorithm and edge cases.\n"
    "2. Immediately emit ONLY the complete, self-contained Python 3 function matching the requested signature inside a ```python ... ``` block.\n"
    "Rules:\n"
    "- Standard library imports allowed ONLY from: math, collections, heapq, bisect, itertools, functools.\n"
    "- Do NOT use eval, exec, open, os, sys, subprocess, or print.\n"
    "- Handle all edge cases (empty inputs, negative values, huge K via cycle detection / binary search, exact modulo semantics)."
)

P6_FAMILIES: tuple[str, ...] = (
    "p6_weighted_interval_gap",
    "p6_parity_shortest_path",
    "p6_cycle_jump_state",
    "p6_dp_forbid_run",
    "p6_nested_expr_eval",
    "p6_bitmask_conflict_team",
    "p6_sliding_subarray_mod",
    "p6_grid_laser_reflect",
)

P6_OOF_FAMILIES: tuple[str, ...] = (
    "p6_oof_monotonic_water_cap",
    "p6_oof_minmax_partition_k",
)

P6_ALL_FAMILIES: tuple[str, ...] = P6_FAMILIES + P6_OOF_FAMILIES
assert set(P6_FAMILIES).isdisjoint(set(P6_OOF_FAMILIES))

ALLOWED_IMPORTS = frozenset({"math", "collections", "heapq", "bisect", "itertools", "functools", "typing"})
FORBIDDEN_CALLS = frozenset({"eval", "exec", "compile", "open", "__import__", "input", "breakpoint", "getattr", "setattr", "globals", "locals"})

_RE_PY_FENCE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", flags=re.DOTALL | re.IGNORECASE)


def extract_python_solution(raw: str) -> str:
    """Extract the final Python code block (preferring the last ```python fence containing `def `)."""
    fences = _RE_PY_FENCE.findall(raw)
    if fences:
        def_fences = [b for b in fences if "def " in b]
        if def_fences:
            return def_fences[-1].strip() + "\n"
        return fences[-1].strip() + "\n"
    # Fallback: slice from first `import ` or `def ` line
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
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__") and node.attr.endswith("__"):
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
    detail: str = ""


_HARNESS_RUNNER = r"""
import json, resource, sys
try:
    resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
    resource.setrlimit(resource.RLIMIT_AS, (512 * 1024 * 1024, 512 * 1024 * 1024))
except Exception:
    pass
payload = json.loads(sys.stdin.read())
ns = {}
exec(compile(payload["code"], "<candidate>", "exec"), ns)
fn = ns[payload["fn_name"]]
passed = 0
for idx, (args, exp) in enumerate(payload["cases"]):
    got = fn(*args)
    if got != exp:
        print(json.dumps({"ok": False, "err": "E_PY_WRONG_ANSWER", "passed": passed, "detail": f"case {idx}: got {got!r} != {exp!r}"}))
        sys.exit(0)
    passed += 1
print(json.dumps({"ok": True, "err": "E_NONE", "passed": passed, "detail": ""}))
"""


def verify_python_solution(
    code: str,
    *,
    fn_name: str,
    test_cases: Sequence[tuple[tuple[Any, ...], Any]],
    timeout_s: float = 3.0,
) -> PyVerifyResult:
    """Sandboxed subprocess verification of candidate Python function across all test cases."""
    n = len(test_cases)
    safe, err = audit_python_ast_safety(code, fn_name)
    if not safe:
        return PyVerifyResult(False, err, 0, n, f"AST check failed: {err}")

    payload = json.dumps({"code": code, "fn_name": fn_name, "cases": [[list(a), e] for a, e in test_cases]})
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", _HARNESS_RUNNER],
            input=payload,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return PyVerifyResult(False, "E_PY_TIMEOUT", 0, n, "Timed out")

    if proc.returncode != 0:
        return PyVerifyResult(False, "E_PY_RUNTIME", 0, n, (proc.stderr or "")[-240:])
    try:
        res = json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception:
        return PyVerifyResult(False, "E_PY_RUNTIME", 0, n, "Malformed harness output")
    return PyVerifyResult(bool(res["ok"]), str(res["err"]), int(res["passed"]), n, str(res.get("detail", "")))


def verify_python_batch_fast(
    items: Sequence[tuple[str, str, Sequence[tuple[tuple[Any, ...], Any]]]],
    *,
    max_workers: int = 8,
) -> list[PyVerifyResult]:
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        return list(ex.map(lambda x: verify_python_solution(x[0], fn_name=x[1], test_cases=x[2]), items))


@dataclass(frozen=True)
class Phase6PythonTask:
    task_id: str
    split_id: str
    family: str
    variant: int
    tier: int
    fn_name: str
    signature: str
    spec_text: str
    reference_code: str
    stub_code: str
    test_cases: tuple[tuple[tuple[Any, ...], Any], ...]
    semantic_fingerprint: str

    def format_prompt(self) -> str:
        ex_in, ex_out = self.test_cases[0]
        return (
            f"TASK_ID={self.task_id}\n"
            f"Signature: `{self.signature}`\n"
            f"Specification: {self.spec_text}\n"
            f"Example: `{self.fn_name}{ex_in!r} == {ex_out!r}`\n"
            "Write a concise 3-5 line `# PLAN:` comment, then the complete Python 3 function inside a ```python ... ``` block."
        )


# ---------------------------------------------------------------------------
# Exact reference solvers & parameterized task generators (10 families)
# ---------------------------------------------------------------------------

def _ref_weighted_interval_gap(intervals: list[list[int]], gap: int, bonus_per_pick: int) -> int:
    import bisect
    valid = [(s, e, w + bonus_per_pick) for s, e, w in intervals if e > s and (w + bonus_per_pick) > 0]
    if not valid:
        return 0
    valid.sort(key=lambda x: (x[1], x[0]))
    ends = [x[1] for x in valid]
    dp = [0] * (len(valid) + 1)
    for i, (s, e, w) in enumerate(valid, 1):
        prev = bisect.bisect_right(ends, s - gap, 0, i - 1)
        dp[i] = max(dp[i - 1], dp[prev] + w)
    return dp[-1]


def _ref_parity_shortest_path(n: int, edges: list[list[int]], mod_m: int, target_rem: int, edge_penalty: int) -> int:
    if n <= 0:
        return -1
    adj: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    for u, v, w in edges:
        if 0 <= u < n and 0 <= v < n:
            adj[u].append((v, w + edge_penalty))
    INF = 10**18
    dist = [[INF] * mod_m for _ in range(n)]
    dist[0][0] = 0
    pq = [(0, 0, 0)]
    while pq:
        d, u, r = heapq.heappop(pq)
        if d > dist[u][r]:
            continue
        nr = (r + 1) % mod_m
        for v, w in adj[u]:
            nd = d + w
            if nd < dist[v][nr]:
                dist[v][nr] = nd
                heapq.heappush(pq, (nd, v, nr))
    ans = dist[n - 1][target_rem]
    return -1 if ans >= INF else ans


def _ref_cycle_jump_state(x0: int, k: int, a: int, b: int, c: int, mod_m: int, sum_mod: int) -> int:
    if k <= 0:
        return x0 % sum_mod
    x = x0 % mod_m
    seen: dict[int, tuple[int, int]] = {}
    pref = [0]
    step = 0
    acc = x % sum_mod
    seen[x] = (0, acc)
    while step < k:
        x = (a * x * x + b * x + c) % mod_m
        step += 1
        acc = (acc + x) % sum_mod
        if x in seen:
            start_step, start_acc = seen[x]
            cycle_len = step - start_step
            cycle_sum = (acc - start_acc) % sum_mod
            rem = k - step
            full = rem // cycle_len
            acc = (acc + full * cycle_sum) % sum_mod
            left = rem % cycle_len
            for _ in range(left):
                x = (a * x * x + b * x + c) % mod_m
                acc = (acc + x) % sum_mod
            return acc
        seen[x] = (step, acc)
    return acc


def _ref_dp_forbid_run(n: int, alpha: int, max_run: int, forbid_div: int, forbid_rem: int, mod_m: int) -> int:
    if n == 0:
        return 1 % mod_m
    if alpha <= 0 or max_run <= 0:
        return 0
    # dp[ch][run_len]
    dp = [[0] * (max_run + 1) for _ in range(alpha)]
    for ch in range(alpha):
        dp[ch][1] = 1 % mod_m
    for _ in range(n - 1):
        ndp = [[0] * (max_run + 1) for _ in range(alpha)]
        totals = [sum(dp[ch]) % mod_m for ch in range(alpha)]
        for prev in range(alpha):
            # extend run
            if (prev + prev) % forbid_div != forbid_rem:
                for r in range(1, max_run):
                    if dp[prev][r]:
                        ndp[prev][r + 1] = (ndp[prev][r + 1] + dp[prev][r]) % mod_m
            # switch char
            t = totals[prev]
            if not t:
                continue
            for nxt in range(alpha):
                if nxt == prev:
                    continue
                if (prev + nxt) % forbid_div == forbid_rem:
                    continue
                ndp[nxt][1] = (ndp[nxt][1] + t) % mod_m
        dp = ndp
    return sum(sum(row) for row in dp) % mod_m


def _ref_nested_expr_eval(expr: str, mult_k: int, mod_m: int) -> int:
    # Grammar: integer, (E + E), (E - E), (E * E), [E, E] => max(a,b) in signed int before final mod, <E # d> => (E * mult_k + d)
    tokens = re.findall(r"-?\d+|[()\[\]<>,+\-*#]", expr)
    pos = 0

    def parse() -> int:
        nonlocal pos
        tok = tokens[pos]
        if tok == "(":
            pos += 1
            lhs = parse()
            op = tokens[pos]
            pos += 1
            rhs = parse()
            pos += 1  # ')'
            if op == "+":
                return lhs + rhs
            if op == "-":
                return lhs - rhs
            return lhs * rhs
        if tok == "[":
            pos += 1
            a = parse()
            pos += 1  # ','
            b = parse()
            pos += 1  # ']'
            return a if a >= b else b
        if tok == "<":
            pos += 1
            val = parse()
            pos += 1  # '#'
            d = parse()
            pos += 1  # '>'
            return val * mult_k + d
        pos += 1
        return int(tok)

    return parse() % mod_m


def _ref_bitmask_conflict_team(values: list[int], conflicts: list[list[int]], bonuses: list[list[int]], min_k: int, max_k: int) -> int:
    n = len(values)
    cmask = [0] * n
    for u, v in conflicts:
        cmask[u] |= 1 << v
        cmask[v] |= 1 << u
    best = None
    for mask in range(1 << n):
        cnt = mask.bit_count()
        if cnt < min_k or cnt > max_k:
            continue
        ok = True
        tot = 0
        for i in range(n):
            if mask & (1 << i):
                if mask & cmask[i]:
                    ok = False
                    break
                tot += values[i]
        if not ok:
            continue
        for u, v, w in bonuses:
            if (mask & (1 << u)) and (mask & (1 << v)):
                tot += w
        if best is None or tot > best:
            best = tot
    return -10**18 if best is None else best


def _ref_sliding_subarray_mod(nums: list[int], mod_k: int, target_rem: int, min_len: int, max_len: int) -> int:
    from collections import Counter
    n = len(nums)
    if min_len > max_len or min_len <= 0 or n < min_len:
        return 0
    pref = [0] * (n + 1)
    for i, x in enumerate(nums):
        pref[i + 1] = (pref[i] + x) % mod_k
    cnt: Counter[int] = Counter()
    ans = 0
    for r in range(min_len, n + 1):
        # add index r - min_len
        cnt[pref[r - min_len]] += 1
        # remove index r - max_len - 1 if >= 0
        rem_idx = r - max_len - 1
        if rem_idx >= 0:
            cnt[pref[rem_idx]] -= 1
        need = (pref[r] - target_rem) % mod_k
        ans += cnt[need]
    return ans


def _ref_grid_laser_reflect(grid: list[str], start_r: int, start_c: int, start_dir: int, steps: int) -> int:
    # dirs: 0=up(-1,0), 1=right(0,1), 2=down(1,0), 3=left(0,-1)
    # '/' maps 0->1,1->0,2->3,3->2; '\' maps 0->3,3->0,1->2,2->1; '#' bounces back (d^2) without moving into '#'
    h, w = len(grid), len(grid[0])
    dr = (-1, 0, 1, 0)
    dc = (0, 1, 0, -1)
    slash = (1, 0, 3, 2)
    bslash = (3, 2, 1, 0)

    def advance(r: int, c: int, d: int) -> tuple[int, int, int]:
        nr, nc = r + dr[d], c + dc[d]
        if not (0 <= nr < h and 0 <= nc < w) or grid[nr][nc] == "#":
            return r, c, d ^ 2
        ch = grid[nr][nc]
        if ch == "/":
            return nr, nc, slash[d]
        if ch == "\\":
            return nr, nc, bslash[d]
        return nr, nc, d

    state = (start_r, start_c, start_dir)
    seen: dict[tuple[int, int, int], int] = {state: 0}
    hist = [state]
    t = 0
    while t < steps:
        state = advance(*state)
        t += 1
        if state in seen:
            s0 = seen[state]
            clen = t - s0
            final = hist[s0 + ((steps - s0) % clen)]
            return final[0] * w + final[1]
        seen[state] = t
        hist.append(state)
    return state[0] * w + state[1]


def _ref_oof_monotonic_water_cap(heights: list[int], caps: list[int], drains: list[int]) -> int:
    n = len(heights)
    if n == 0:
        return 0
    drain_set = set(drains)
    lmax = [0] * n
    rmax = [0] * n
    cur = 0
    for i in range(n):
        if i in drain_set:
            cur = 0
            lmax[i] = 0
        else:
            cur = max(cur, heights[i])
            lmax[i] = cur
    cur = 0
    for i in range(n - 1, -1, -1):
        if i in drain_set:
            cur = 0
            rmax[i] = 0
        else:
            cur = max(cur, heights[i])
            rmax[i] = cur
    total = 0
    for i in range(n):
        if i in drain_set:
            continue
        water = min(lmax[i], rmax[i]) - heights[i]
        if water > 0:
            total += min(water, caps[i])
    return total


def _ref_oof_minmax_partition_k(weights: list[int], k: int, quad_penalty: int) -> int:
    if not weights or k <= 0:
        return 0
    lo = max(w + quad_penalty for w in weights)
    hi = sum(weights) + quad_penalty * len(weights) * len(weights)

    def can(limit: int) -> bool:
        segs = 1
        cur_s = 0
        cur_l = 0
        for w in weights:
            nl = cur_l + 1
            ns = cur_s + w
            if ns + quad_penalty * nl * nl <= limit:
                cur_s = ns
                cur_l = nl
            else:
                segs += 1
                if segs > k or w + quad_penalty > limit:
                    return False
                cur_s = w
                cur_l = 1
        return True

    while lo < hi:
        mid = (lo + hi) // 2
        if can(mid):
            hi = mid
        else:
            lo = mid + 1
    return lo


def _gen_expr(rng: random.Random, depth: int) -> str:
    if depth <= 0:
        return str(rng.randint(-9, 12))
    kind = rng.choice(["(", "(", "[", "<"])
    if kind == "(":
        op = rng.choice(["+", "-", "*"])
        return f"({_gen_expr(rng, depth - 1)} {op} {_gen_expr(rng, depth - 1)})"
    if kind == "[":
        return f"[{_gen_expr(rng, depth - 1)}, {_gen_expr(rng, depth - 1)}]"
    return f"<{_gen_expr(rng, depth - 1)} # {rng.randint(-5, 9)}>"


def build_p6_task(family: str, variant: int, *, tier: int, split_id: str, task_id: str) -> Phase6PythonTask:
    rng = random.Random(60_000_000 + hash((family, variant, tier)) & 0x7FFFFFFF)
    # Ensure deterministic seed independent of PYTHONHASHSEED!
    seed_int = int(hashlib.sha256(f"p6|{family}|{variant}|{tier}".encode()).hexdigest()[:8], 16)
    rng = random.Random(seed_int)
    fn_name = f"solve_{family}_v{variant:04d}"
    cases: list[tuple[tuple[Any, ...], Any]] = []

    if family == "p6_weighted_interval_gap":
        gap = 1 + (variant % 5) + (tier - 2) * 2
        bonus = (variant % 7) - 2
        sig = f"def {fn_name}(intervals: list[list[int]]) -> int:"
        spec = (
            f"Given `intervals` as `[start, end, weight]` triples, ignore any interval with `end <= start` "
            f"or effective weight `weight + ({bonus}) <= 0`. Choose a subset of remaining intervals with maximum total "
            f"effective weight `sum(weight + ({bonus}))` such that for any two chosen intervals ordered by time, "
            f"`next_start >= prev_end + {gap}`. Return 0 if none can be chosen."
        )
        ref = (
            f"import bisect\n"
            f"def {fn_name}(intervals: list[list[int]]) -> int:\n"
            f"    valid = [(s, e, w + ({bonus})) for s, e, w in intervals if e > s and w + ({bonus}) > 0]\n"
            f"    if not valid:\n        return 0\n"
            f"    valid.sort(key=lambda x: (x[1], x[0]))\n"
            f"    ends = [x[1] for x in valid]\n"
            f"    dp = [0] * (len(valid) + 1)\n"
            f"    for i, (s, e, w) in enumerate(valid, 1):\n"
            f"        prev = bisect.bisect_right(ends, s - {gap}, 0, i - 1)\n"
            f"        dp[i] = max(dp[i - 1], dp[prev] + w)\n"
            f"    return dp[-1]\n"
        )
        # Edge + random + stress cases
        test_inputs = [
            [],
            [[5, 5, 100], [1, 4, -50]],
            [[0, 3, 5], [3, 6, 5], [3 + gap, 9, 5]],
        ]
        for ci in range(15):
            m = 4 + ci * 2 if ci < 12 else 180
            ivs = []
            for _ in range(m):
                s = rng.randint(-10, 80)
                e = s + rng.randint(-1, 18)
                w = rng.randint(-5, 30)
                ivs.append([s, e, w])
            test_inputs.append(ivs)
        for inp in test_inputs:
            cases.append(((inp,), _ref_weighted_interval_gap(inp, gap, bonus)))

    elif family == "p6_parity_shortest_path":
        mod_m = 2 + (variant % 3) + (1 if tier == 3 else 0)
        target_rem = 1 + (variant % (mod_m - 1)) if mod_m > 1 else 0
        pen = 1 + (variant % 4)
        sig = f"def {fn_name}(n: int, edges: list[list[int]]) -> int:"
        spec = (
            f"Given a directed graph with `n` nodes `0..n-1` and `edges` as `[u, v, w]` (`w >= 0`), "
            f"each traversed edge has effective cost `w + {pen}`. Return the minimum total effective cost of a walk "
            f"(nodes and edges may be revisited) from `0` to `n - 1` whose total number of traversed edges `E` "
            f"satisfies `E % {mod_m} == {target_rem}`. Return `-1` if no such walk exists."
        )
        ref = (
            f"import heapq\n"
            f"def {fn_name}(n: int, edges: list[list[int]]) -> int:\n"
            f"    if n <= 0:\n        return -1\n"
            f"    adj = [[] for _ in range(n)]\n"
            f"    for u, v, w in edges:\n"
            f"        if 0 <= u < n and 0 <= v < n:\n            adj[u].append((v, w + {pen}))\n"
            f"    INF = 10**18\n"
            f"    dist = [[INF] * {mod_m} for _ in range(n)]\n"
            f"    dist[0][0] = 0\n"
            f"    pq = [(0, 0, 0)]\n"
            f"    while pq:\n"
            f"        d, u, r = heapq.heappop(pq)\n"
            f"        if d > dist[u][r]:\n            continue\n"
            f"        nr = (r + 1) % {mod_m}\n"
            f"        for v, w in adj[u]:\n"
            f"            nd = d + w\n"
            f"            if nd < dist[v][nr]:\n"
            f"                dist[v][nr] = nd\n"
            f"                heapq.heappush(pq, (nd, v, nr))\n"
            f"    ans = dist[n - 1][{target_rem}]\n"
            f"    return -1 if ans >= INF else ans\n"
        )
        for ci in range(18):
            if ci == 0:
                n, ed = 3, [[0, 1, 2], [1, 2, 3], [0, 2, 10], [2, 1, 1]]
            elif ci == 1:
                n, ed = 2, []
            elif ci == 2:
                n, ed = 1, [[0, 0, 2]]
            else:
                n = 4 + (ci % 10) + (6 if ci >= 15 else 0)
                ed = [[rng.randint(0, n - 1), rng.randint(0, n - 1), rng.randint(0, 20)] for _ in range(n * 3)]
            cases.append(((n, ed), _ref_parity_shortest_path(n, ed, mod_m, target_rem, pen)))

    elif family == "p6_cycle_jump_state":
        a = 1 + (variant % 5)
        b = 2 + ((variant * 3) % 11)
        c = 3 + ((variant * 7) % 17)
        mod_m = 47 + ((variant * 13) % 190) + (tier - 2) * 80
        sum_mod = 1000000007
        sig = f"def {fn_name}(x0: int, k: int) -> int:"
        spec = (
            f"Define `x_0 = x0 % {mod_m}` and `x_{{t+1}} = ({a} * x_t^2 + {b} * x_t + {c}) % {mod_m}` for `t >= 0`. "
            f"Return `(x_0 + x_1 + ... + x_k) % {sum_mod}` for `0 <= k <= 10^12` (must use cycle detection for large `k`)."
        )
        ref = (
            f"def {fn_name}(x0: int, k: int) -> int:\n"
            f"    M, P = {mod_m}, {sum_mod}\n"
            f"    x = x0 % M\n"
            f"    if k <= 0:\n        return x % P\n"
            f"    seen = {{x: (0, x % P)}}\n"
            f"    acc = x % P\n"
            f"    step = 0\n"
            f"    while step < k:\n"
            f"        x = ({a} * x * x + {b} * x + {c}) % M\n"
            f"        step += 1\n"
            f"        acc = (acc + x) % P\n"
            f"        if x in seen:\n"
            f"            s0, a0 = seen[x]\n"
            f"            clen = step - s0\n"
            f"            csum = (acc - a0) % P\n"
            f"            rem = k - step\n"
            f"            acc = (acc + (rem // clen) * csum) % P\n"
            f"            for _ in range(rem % clen):\n"
            f"                x = ({a} * x * x + {b} * x + {c}) % M\n"
            f"                acc = (acc + x) % P\n"
            f"            return acc\n"
            f"        seen[x] = (step, acc)\n"
            f"    return acc\n"
        )
        ks = [0, 1, 2, 5, 17, 100, 1000, 10**6, 10**9, 10**12, 10**12 - 7, 987654321012]
        for ci, k in enumerate(ks + [rng.randint(10**8, 10**12) for _ in range(6)]):
            x0 = rng.randint(0, 1000) if ci > 0 else 7
            cases.append(((x0, k), _ref_cycle_jump_state(x0, k, a, b, c, mod_m, sum_mod)))

    elif family == "p6_dp_forbid_run":
        alpha = 3 + (variant % 4)
        max_run = 1 + (variant % 3) + (1 if tier == 3 else 0)
        fdiv = 2 + (variant % 3)
        frem = variant % fdiv
        mod_m = 1000000007
        sig = f"def {fn_name}(n: int) -> int:"
        spec = (
            f"Count length-`n` sequences over integers `0..{alpha - 1}` modulo `{mod_m}` such that: "
            f"(1) no value appears more than `{max_run}` times consecutively, AND "
            f"(2) no adjacent pair `(u, v)` satisfies `(u + v) % {fdiv} == {frem}`. "
            f"For `n == 0`, return `1`."
        )
        ref = (
            f"def {fn_name}(n: int) -> int:\n"
            f"    MOD = {mod_m}\n"
            f"    if n == 0:\n        return 1\n"
            f"    A, R = {alpha}, {max_run}\n"
            f"    dp = [[0] * (R + 1) for _ in range(A)]\n"
            f"    for c in range(A):\n        dp[c][1] = 1\n"
            f"    for _ in range(n - 1):\n"
            f"        ndp = [[0] * (R + 1) for _ in range(A)]\n"
            f"        tot = [sum(dp[c]) % MOD for c in range(A)]\n"
            f"        for u in range(A):\n"
            f"            if (u + u) % {fdiv} != {frem}:\n"
            f"                for r in range(1, R):\n"
            f"                    ndp[u][r + 1] = (ndp[u][r + 1] + dp[u][r]) % MOD\n"
            f"            for v in range(A):\n"
            f"                if v != u and (u + v) % {fdiv} != {frem}:\n"
            f"                    ndp[v][1] = (ndp[v][1] + tot[u]) % MOD\n"
            f"        dp = ndp\n"
            f"    return sum(sum(row) for row in dp) % MOD\n"
        )
        for n in [0, 1, 2, 3, 4, 5, 7, 10, 15, 25, 40, 75, 120, 200]:
            cases.append(((n,), _ref_dp_forbid_run(n, alpha, max_run, fdiv, frem, mod_m)))

    elif family == "p6_nested_expr_eval":
        mult_k = 2 + (variant % 7)
        mod_m = 1000003 + (variant % 1000)
        sig = f"def {fn_name}(expr: str) -> int:"
        spec = (
            f"Parse and evaluate a fully-parenthesized recursive expression `expr` (WITHOUT `eval`): "
            f"integers (possibly negative), `(A + B)`, `(A - B)`, `(A * B)`, `[A, B]` meaning `max(A, B)` "
            f"(exact signed Python integer comparison BEFORE final modulo), and `<A # B>` meaning `A * {mult_k} + B`. "
            f"Return the final result modulo `{mod_m}` (Python non-negative `% {mod_m}`)."
        )
        ref = (
            f"def {fn_name}(expr: str) -> int:\n"
            f"    toks = []\n"
            f"    i, n = 0, len(expr)\n"
            f"    while i < n:\n"
            f"        if expr[i].isspace():\n            i += 1; continue\n"
            f"        if expr[i] in '()[],<>*+#':\n            toks.append(expr[i]); i += 1\n"
            f"        elif expr[i] == '-' and not (i + 1 < n and expr[i + 1].isdigit() and (not toks or toks[-1] in '([<,#+-*')):\n"
            f"            toks.append('-'); i += 1\n"
            f"        else:\n"
            f"            j = i + (1 if expr[i] == '-' else 0)\n"
            f"            while j < n and expr[j].isdigit():\n                j += 1\n"
            f"            toks.append(expr[i:j]); i = j\n"
            f"    p = 0\n"
            f"    def parse():\n"
            f"        nonlocal p\n"
            f"        t = toks[p]\n"
            f"        if t == '(':\n"
            f"            p += 1; a = parse(); op = toks[p]; p += 1; b = parse(); p += 1\n"
            f"            return a + b if op == '+' else (a - b if op == '-' else a * b)\n"
            f"        if t == '[':\n"
            f"            p += 1; a = parse(); p += 1; b = parse(); p += 1\n"
            f"            return a if a >= b else b\n"
            f"        if t == '<':\n"
            f"            p += 1; a = parse(); p += 1; b = parse(); p += 1\n"
            f"            return a * {mult_k} + b\n"
            f"        p += 1; return int(t)\n"
            f"    return parse() % {mod_m}\n"
        )
        for ci in range(16):
            depth = 1 + (ci % 4) + (1 if tier == 3 and ci >= 8 else 0)
            e = _gen_expr(rng, depth)
            cases.append(((e,), _ref_nested_expr_eval(e, mult_k, mod_m)))

    elif family == "p6_bitmask_conflict_team":
        min_k = 1 + (variant % 2)
        max_k = min_k + 2 + (1 if tier == 3 else 0)
        sig = f"def {fn_name}(values: list[int], conflicts: list[list[int]], bonuses: list[list[int]]) -> int:"
        spec = (
            f"Given `n <= 13` items with integer `values[i]` (may be negative), undirected `conflicts` pairs `[u, v]` "
            f"(cannot pick both `u` and `v`), and synergy `bonuses` `[u, v, w]` (add `w` whenever both `u` and `v` are picked), "
            f"find the maximum total score over all conflict-free subsets of size `k` with `{min_k} <= k <= {max_k}`. "
            f"Return `-10**18` if no valid subset exists."
        )
        ref = (
            f"def {fn_name}(values: list[int], conflicts: list[list[int]], bonuses: list[list[int]]) -> int:\n"
            f"    n = len(values)\n"
            f"    cm = [0] * n\n"
            f"    for u, v in conflicts:\n        cm[u] |= 1 << v; cm[v] |= 1 << u\n"
            f"    best = None\n"
            f"    for m in range(1 << n):\n"
            f"        c = m.bit_count()\n"
            f"        if c < {min_k} or c > {max_k}:\n            continue\n"
            f"        ok = True; tot = 0\n"
            f"        for i in range(n):\n"
            f"            if m & (1 << i):\n"
            f"                if m & cm[i]:\n                    ok = False; break\n"
            f"                tot += values[i]\n"
            f"        if not ok:\n            continue\n"
            f"        for u, v, w in bonuses:\n"
            f"            if (m & (1 << u)) and (m & (1 << v)):\n                tot += w\n"
            f"        if best is None or tot > best:\n            best = tot\n"
            f"    return -10**18 if best is None else best\n"
        )
        for ci in range(14):
            if ci == 0:
                vals, conf, bon = [5, -2, 8, 4], [[0, 2]], [[0, 3, 6], [1, 2, 10]]
            elif ci == 1:
                vals, conf, bon = [1, 2], [[0, 1]], []
            else:
                n = 5 + (ci % 7)
                vals = [rng.randint(-15, 25) for _ in range(n)]
                conf = [[rng.randint(0, n - 1), rng.randint(0, n - 1)] for _ in range(n)]
                conf = [p for p in conf if p[0] != p[1]]
                bon = [[rng.randint(0, n - 1), rng.randint(0, n - 1), rng.randint(-8, 20)] for _ in range(n)]
                bon = [b for b in bon if b[0] != b[1]]
            cases.append(((vals, conf, bon), _ref_bitmask_conflict_team(vals, conf, bon, min_k, max_k)))

    elif family == "p6_sliding_subarray_mod":
        mod_k = 3 + (variant % 9)
        target_rem = variant % mod_k
        min_l = 1 + (variant % 3)
        max_l = min_l + 3 + (variant % 5) + (tier - 2) * 3
        sig = f"def {fn_name}(nums: list[int]) -> int:"
        spec = (
            f"Count the number of contiguous subarrays of `nums` (elements may be negative) whose length `L` satisfies "
            f"`{min_l} <= L <= {max_l}` AND whose sum `S` satisfies `S % {mod_k} == {target_rem}` (mathematical non-negative modulo). "
            f"Must run in O(N) time for `len(nums) <= 5000`."
        )
        ref = (
            f"from collections import Counter\n"
            f"def {fn_name}(nums: list[int]) -> int:\n"
            f"    n = len(nums)\n"
            f"    if n < {min_l}:\n        return 0\n"
            f"    pref = [0] * (n + 1)\n"
            f"    for i, x in enumerate(nums):\n        pref[i + 1] = (pref[i] + x) % {mod_k}\n"
            f"    cnt = Counter()\n"
            f"    ans = 0\n"
            f"    for r in range({min_l}, n + 1):\n"
            f"        cnt[pref[r - {min_l}]] += 1\n"
            f"        rem = r - {max_l} - 1\n"
            f"        if rem >= 0:\n            cnt[pref[rem]] -= 1\n"
            f"        ans += cnt[(pref[r] - {target_rem}) % {mod_k}]\n"
            f"    return ans\n"
        )
        for ci in range(16):
            if ci == 0:
                arr = [1, -2, 3, 4, -5, 6]
            elif ci == 1:
                arr = []
            else:
                ln = 8 + ci * 4 if ci < 14 else 3000
                arr = [rng.randint(-20, 20) for _ in range(ln)]
            cases.append(((arr,), _ref_sliding_subarray_mod(arr, mod_k, target_rem, min_l, max_l)))

    elif family == "p6_grid_laser_reflect":
        start_dir = variant % 4
        sig = f"def {fn_name}(grid: list[str], start_r: int, start_c: int, steps: int) -> int:"
        spec = (
            f"A laser starts at `(start_r, start_c)` facing direction `{start_dir}` (`0=up(-1,0), 1=right(0,1), 2=down(1,0), 3=left(0,-1)`). "
            f"In each step: attempt to move 1 cell in current direction `(nr, nc)`. If out of bounds or `grid[nr][nc] == '#'`, "
            f"stay at `(r, c)` and reverse direction (`d ^= 2`). Otherwise move to `(nr, nc)` and if cell is `'/'` reflect "
            f"`(0<->1, 2<->3)` or if `'\\\\'` reflect `(0<->3, 1<->2)`. After `steps` (`<= 10^9`, use cycle detection!) return `r * W + c`."
        )
        ref = (
            f"def {fn_name}(grid: list[str], start_r: int, start_c: int, steps: int) -> int:\n"
            f"    h, w = len(grid), len(grid[0])\n"
            f"    dr, dc = (-1, 0, 1, 0), (0, 1, 0, -1)\n"
            f"    sl, bs = (1, 0, 3, 2), (3, 2, 1, 0)\n"
            f"    st = (start_r, start_c, {start_dir})\n"
            f"    seen = {{st: 0}}; hist = [st]; t = 0\n"
            f"    while t < steps:\n"
            f"        r, c, d = st\n"
            f"        nr, nc = r + dr[d], c + dc[d]\n"
            f"        if not (0 <= nr < h and 0 <= nc < w) or grid[nr][nc] == '#':\n"
            f"            st = (r, c, d ^ 2)\n"
            f"        else:\n"
            f"            ch = grid[nr][nc]\n"
            f"            nd = sl[d] if ch == '/' else (bs[d] if ch == '\\\\' else d)\n"
            f"            st = (nr, nc, nd)\n"
            f"        t += 1\n"
            f"        if st in seen:\n"
            f"            s0 = seen[st]; f = hist[s0 + (steps - s0) % (t - s0)]\n"
            f"            return f[0] * w + f[1]\n"
            f"        seen[st] = t; hist.append(st)\n"
            f"    return st[0] * w + st[1]\n"
        )
        for ci in range(14):
            h = 4 + (ci % 4)
            w = 5 + (ci % 4)
            g = []
            for r in range(h):
                row = "".join(rng.choice("...../#\\") for _ in range(w))
                g.append(row)
            sr, sc = rng.randint(0, h - 1), rng.randint(0, w - 1)
            row_l = list(g[sr])
            row_l[sc] = "."
            g[sr] = "".join(row_l)
            st_n = [0, 1, 5, 25, 1000, 10**7, 10**9][ci % 7]
            cases.append(((g, sr, sc, st_n), _ref_grid_laser_reflect(g, sr, sc, start_dir, st_n)))

    elif family == "p6_oof_monotonic_water_cap":
        # Unseen OOF family 1: rainwater trapping with drains + per-cell capacity caps
        extra_cap = 1 + (variant % 5)
        sig = f"def {fn_name}(heights: list[int], caps: list[int], drains: list[int]) -> int:"
        spec = (
            f"Given non-negative bar `heights`, per-index storage limits `caps`, and 0-based `drains` indices where water "
            f"leaks to height 0 (splitting the array into independent basins; drain cells hold 0 water and do not act as walls), "
            f"compute total trapped water where each non-drain index `i` holds at most `caps[i] + {extra_cap}` units of water "
            f"(bounded by `min(max_left_since_drain, max_right_until_drain) - heights[i]`). Must run in O(N)."
        )
        ref = (
            f"def {fn_name}(heights: list[int], caps: list[int], drains: list[int]) -> int:\n"
            f"    n = len(heights)\n"
            f"    ds = set(drains)\n"
            f"    lm, rm = [0] * n, [0] * n\n"
            f"    cur = 0\n"
            f"    for i in range(n):\n"
            f"        if i in ds:\n            cur = 0\n"
            f"        else:\n            cur = max(cur, heights[i]); lm[i] = cur\n"
            f"    cur = 0\n"
            f"    for i in range(n - 1, -1, -1):\n"
            f"        if i in ds:\n            cur = 0\n"
            f"        else:\n            cur = max(cur, heights[i]); rm[i] = cur\n"
            f"    tot = 0\n"
            f"    for i in range(n):\n"
            f"        if i not in ds:\n"
            f"            w = min(lm[i], rm[i]) - heights[i]\n"
            f"            if w > 0:\n                tot += min(w, caps[i] + {extra_cap})\n"
            f"    return tot\n"
        )
        for ci in range(16):
            if ci == 0:
                h_l, c_l, d_l = [4, 0, 2, 0, 5, 0, 3], [2, 1, 5, 10, 2, 2, 2], [2]
            elif ci == 1:
                h_l, c_l, d_l = [], [], []
            else:
                ln = 10 + ci * 3 if ci < 14 else 2000
                h_l = [rng.randint(0, 12) for _ in range(ln)]
                c_l = [rng.randint(0, 6) for _ in range(ln)]
                d_l = [rng.randint(0, ln - 1) for _ in range(max(1, ln // 8))]
            cases.append(((h_l, c_l, d_l), _ref_oof_monotonic_water_cap(h_l, [x + extra_cap for x in c_l], d_l)))

    elif family == "p6_oof_minmax_partition_k":
        # Unseen OOF family 2: binary-search-on-answer contiguous partition with quadratic length penalty
        pen = 1 + (variant % 6) + (tier - 2) * 2
        sig = f"def {fn_name}(weights: list[int], k: int) -> int:"
        spec = (
            f"Partition positive `weights` into at most `k` (`k >= 1`) non-empty contiguous segments (return 0 if empty) "
            f"minimizing the maximum segment cost, where a segment `S` has cost `sum(S) + {pen} * len(S)^2`. "
            f"Return that minimum possible maximum segment cost (must handle `len(weights) <= 2000` via binary search)."
        )
        ref = (
            f"def {fn_name}(weights: list[int], k: int) -> int:\n"
            f"    if not weights:\n        return 0\n"
            f"    lo = max(w + {pen} for w in weights)\n"
            f"    hi = sum(weights) + {pen} * len(weights) * len(weights)\n"
            f"    def ok(lim):\n"
            f"        segs, s, l = 1, 0, 0\n"
            f"        for w in weights:\n"
            f"            if s + w + {pen} * (l + 1) * (l + 1) <= lim:\n"
            f"                s += w; l += 1\n"
            f"            else:\n"
            f"                segs += 1\n"
            f"                if segs > k:\n                    return False\n"
            f"                s, l = w, 1\n"
            f"        return True\n"
            f"    while lo < hi:\n"
            f"        m = (lo + hi) // 2\n"
            f"        if ok(m):\n            hi = m\n"
            f"        else:\n            lo = m + 1\n"
            f"    return lo\n"
        )
        for ci in range(16):
            if ci == 0:
                ws_l, kv = [5, 10, 3, 8, 6], 2
            elif ci == 1:
                ws_l, kv = [], 3
            else:
                ln = 6 + ci * 2 if ci < 14 else 1200
                ws_l = [rng.randint(1, 50) for _ in range(ln)]
                kv = rng.randint(1, max(1, min(ln, 12)))
            cases.append(((ws_l, kv), _ref_oof_minmax_partition_k(ws_l, kv, pen)))
    else:
        raise ValueError(f"Unknown Phase-6 family: {family!r}")

    stub = f"{sig}\n    return 0\n"
    fp = hashlib.sha256(f"p6|{family}|t{tier}|v{variant}|{sig}|{spec}".encode("utf-8")).hexdigest()
    return Phase6PythonTask(
        task_id=task_id,
        split_id=split_id,
        family=family,
        variant=variant,
        tier=tier,
        fn_name=fn_name,
        signature=sig,
        spec_text=spec,
        reference_code=ref,
        stub_code=stub,
        test_cases=tuple(cases),
        semantic_fingerprint=fp,
    )


def _build_split(split_id: str, prefix: str, specs: Sequence[tuple[str, int, int]]) -> list[Phase6PythonTask]:
    return [
        build_p6_task(fam, var, tier=tier, split_id=split_id, task_id=f"{prefix}-{idx:03d}")
        for idx, (fam, tier, var) in enumerate(specs)
    ]


def build_p6_dev_grpo_g1(n: int = 32) -> list[Phase6PythonTask]:
    per = n // len(P6_FAMILIES)
    t2 = per // 2
    t3 = per - t2
    specs = [(f, 2, 100 + fi * 10 + k) for fi, f in enumerate(P6_FAMILIES) for k in range(t2)]
    specs += [(f, 3, 200 + fi * 10 + k) for fi, f in enumerate(P6_FAMILIES) for k in range(t3)]
    return _build_split("P6_DEV_GRPO_G1", "p6-g1", specs)


def build_p6_dev_grpo_g2(n: int = 32) -> list[Phase6PythonTask]:
    per = n // len(P6_FAMILIES)
    specs = [(f, 3, 300 + fi * 10 + k) for fi, f in enumerate(P6_FAMILIES) for k in range(per)]
    return _build_split("P6_DEV_GRPO_G2", "p6-g2", specs)


def build_p6_dev_guard(n: int = 32) -> list[Phase6PythonTask]:
    per = n // len(P6_FAMILIES)
    t2 = per // 2
    t3 = per - t2
    specs = [(f, 2, 400 + fi * 10 + k) for fi, f in enumerate(P6_FAMILIES) for k in range(t2)]
    specs += [(f, 3, 500 + fi * 10 + k) for fi, f in enumerate(P6_FAMILIES) for k in range(t3)]
    return _build_split("P6_DEV_GUARD", "p6-guard", specs)


def build_p6_eval_confirm(n: int = 96) -> list[Phase6PythonTask]:
    specs = [(f, 2, 600 + fi * 10 + k) for fi, f in enumerate(P6_FAMILIES) for k in range(3)]
    specs += [(f, 3, 700 + fi * 20 + k) for fi, f in enumerate(P6_FAMILIES) for k in range(6)]
    for oi, f in enumerate(P6_OOF_FAMILIES):
        specs += [(f, 2, 800 + oi * 20 + k) for k in range(6)]
        specs += [(f, 3, 900 + oi * 20 + k) for k in range(6)]
    return _build_split("P6_EVAL_CONFIRM", "p6-eval", specs)


def run_rule_kill_control(tasks: Sequence[Phase6PythonTask]) -> dict[str, Any]:
    res = verify_python_batch_fast([(t.stub_code, t.fn_name, t.test_cases) for t in tasks])
    passed = sum(1 for r in res if r.ok)
    n = len(tasks)
    rate = passed / float(n) if n else 0.0
    return {"n_tasks": n, "passed": passed, "pass_rate": round(rate, 6), "rule_kill_ok": rate <= 0.25}

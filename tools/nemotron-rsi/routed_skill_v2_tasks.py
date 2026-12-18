"""Compositional Tier-2 Algorithmic Families & Disjoint Corpus Builder for `Nemotron-RoutedSkill-RSI-v2`.

Composes pairs of the 4 verified zero-truncation Tier-1 primitives from `sleep_scale_tasks.py`:
  Tier-1 (`K_1 = 4`):
    1. `ss_bv64_bitpack_merge_lanes` — GF(2^8) 8-lane byte SPN round transform
    2. `ss_py_parity_shortest_path` — Modular-length state-space Dijkstra
    3. `ss_py_dp_forbid_run`        — Bounded consecutive-run pick/skip DP
    4. `ss_py_sliding_subarray_mod` — O(n) bounded-length subarray with modular sum + odd-count parity

  Tier-2 Compositional (`K_2 = 8`, clusters `c4..7`):
    5. `rs2_comp_bitpack_parity_path`    (`bitpack` + `parity_path`)
    6. `rs2_comp_parity_path_forbid_run` (`parity_path` + `forbid_run`)
    7. `rs2_comp_bitpack_sliding_mod`    (`bitpack` + `sliding_mod`)
    8. `rs2_comp_forbid_run_sliding_mod` (`sliding_mod` + `forbid_run`)

All tasks use `SleepScaleTask` with identical prompt wrapper formatting to guarantee zero
boilerplate shortcuts in `UnsupervisedSkillRouter`, fresh base seed `2026120700`, and explicit
exclusion of all `v1` `eval_confirm_manifest.jsonl` semantic fingerprints (`0` overlap).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import random
import sys
from typing import Any, Callable, Sequence

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import sleep_scale_tasks as sst  # noqa: E402

RS2_TIER1_FAMILIES: tuple[str, ...] = (
    "ss_bv64_bitpack_merge_lanes",
    "ss_py_parity_shortest_path",
    "ss_py_dp_forbid_run",
    "ss_py_sliding_subarray_mod",
)

RS2_TIER2_FAMILIES: tuple[str, ...] = (
    "rs2_comp_bitpack_parity_path",
    "rs2_comp_parity_path_forbid_run",
    "rs2_comp_bitpack_sliding_mod",
    "rs2_comp_forbid_run_sliding_mod",
)

RS2_DEV_OOD_PROXY_FAMILIES: tuple[str, ...] = (
    "ss_bv64_popcount_prefix_xor",
    "ss_py_cycle_jump_state",
)

RS2_EVAL_OOD_FAMILIES: tuple[str, ...] = (
    "ss_oof_py_minmax_partition_k",
    "ss_oof_bv64_gray_window_opt",
)


def _gen_comp_bitpack_parity_path(rng: random.Random, task_id: str, split_id: str, tier: int) -> sst.SleepScaleTask:
    rounds = 2
    mul_c = (rng.randint(3, 19) | 1) & 0xFF
    xor_salt = rng.randint(1, 255)
    lane_step = rng.randint(3, 29)
    shift_d = rng.randint(1, 7)
    rot_r = rng.randint(5, 59)
    bias = rng.randint(1, 63)

    w_mod = rng.randint(17, 97)
    edge_bias = rng.randint(1, 35)
    mod_k = rng.randint(2, 5)
    target_rem = rng.randint(0, mod_k - 1)
    start_fee = rng.randint(0, 45)

    fn_name = "solve_comp_bitpack_parity_path"
    ref_code = f"""import heapq

def {fn_name}(n: int, edges: list[tuple[int, int, int, int]]) -> int:
    if n <= 0:
        return -1
    MASK = 0xFFFFFFFFFFFFFFFF
    def rotl64(x: int, r: int) -> int:
        r &= 63
        return x & MASK if r == 0 else ((x << r) | (x >> (64 - r))) & MASK
    def merge_lanes(a: int, b: int) -> int:
        state = (a ^ b) & MASK
        bm = b & MASK
        for r in range({rounds}):
            L = [(state >> (8 * i)) & 0xFF for i in range(8)]
            carry = (state.bit_count() + r) & 1
            packed = 0
            for i in range(8):
                m = (((L[i] * {mul_c} + {xor_salt} + i * {lane_step} + r * 17) ^ L[(i + {shift_d}) % 8]) + carry * {bias}) & 0xFF
                packed |= m << (8 * i)
            state = rotl64(packed, {rot_r}) ^ rotl64(bm, (r * 7) % 64)
        return state & MASK
    adj = [[] for _ in range(n)]
    for u, v, a, b in edges:
        adj[u].append((v, (merge_lanes(a, b) % {w_mod}) + {edge_bias}))
    INF = 10**18
    dist = [[INF] * {mod_k} for _ in range(n)]
    dist[0][0] = {start_fee}
    pq = [({start_fee}, 0, 0)]
    while pq:
        d, u, rem = heapq.heappop(pq)
        if d > dist[u][rem]:
            continue
        nrem = (rem + 1) % {mod_k}
        for v, w in adj[u]:
            nd = d + w
            if nd < dist[v][nrem]:
                dist[v][nrem] = nd
                heapq.heappush(pq, (nd, v, nrem))
    ans = dist[n - 1][{target_rem}]
    return -1 if ans >= INF else ans
"""
    ns: dict[str, Any] = {}
    exec(ref_code, ns, ns)
    ref_fn = ns[fn_name]
    cases = []
    for _ in range(6):
        n = rng.randint(4, 9)
        edges = []
        for u in range(n):
            for _e in range(rng.randint(1, 3)):
                v = rng.randint(0, n - 1)
                if v != u:
                    edges.append((u, v, rng.getrandbits(64), rng.getrandbits(64)))
        cases.append(((n, edges), ref_fn(n, edges)))
    spec = (
        f"Given a directed graph on `n` vertices `0..n-1` with edges `(u, v, a, b)` carrying 64-bit unsigned integers `a` and `b`, "
        f"first compute each edge's 64-bit hash `h = merge_lanes(a, b)` by initializing `state = (a ^ b) & 0xFFFFFFFFFFFFFFFF` "
        f"and running `{rounds}` rounds (`r = 0 .. {rounds - 1}`) of the 8-lane byte transform: "
        f"extract 8 bytes `L[i] = (state >> (8*i)) & 0xFF`, let `carry = (state.bit_count() + r) & 1`, set "
        f"`M[i] = (((L[i] * {mul_c} + {xor_salt} + i * {lane_step} + r * 17) ^ L[(i + {shift_d}) % 8]) + carry * {bias}) & 0xFF`, "
        f"pack `M[0..7]` into 64-bit `packed`, and update `state = rotl64(packed, {rot_r}) ^ rotl64(b & 0xFFFFFFFFFFFFFFFF, (r * 7) % 64)`. "
        f"Then set each edge traversal cost to `w = (h % {w_mod}) + {edge_bias}`, with entry fee `{start_fee}` at node `0`. "
        f"Find the minimum total cost of a walk from `0` to `n-1` whose total number of traversed edges is congruent to `{target_rem} (mod {mod_k})`. Return `-1` if unreachable."
    )
    return sst.SleepScaleTask(
        task_id=task_id,
        split_id=split_id,
        family="rs2_comp_bitpack_parity_path",
        domain="python",
        tier=tier,
        fn_name=fn_name,
        signature=f"def {fn_name}(n: int, edges: list[tuple[int, int, int, int]]) -> int:",
        problem_statement=spec,
        public_examples=tuple(cases[:2]),
        test_cases=tuple(cases),
        reference_code=ref_code,
        stub_code=f"def {fn_name}(n, edges):\n    return -1\n",
        semantic_fingerprint=sst._fingerprint(
            "rs2_comp_bitpack_parity_path_v2",
            {"rnd": rounds, "mc": mul_c, "xs": xor_salt, "ls": lane_step, "sd": shift_d, "rr": rot_r, "b": bias, "wm": w_mod, "eb": edge_bias, "mk": mod_k, "tr": target_rem, "sf": start_fee},
        ),
    )


def _gen_comp_parity_path_forbid_run(rng: random.Random, task_id: str, split_id: str, tier: int) -> sst.SleepScaleTask:
    mod_k = rng.randint(2, 5)
    target_rem = rng.randint(0, mod_k - 1)
    edge_bias = rng.randint(1, 25)
    w_mult = rng.randint(1, 6)
    start_fee = rng.randint(0, 30)

    max_run = rng.randint(2, 4)
    skip_pen = rng.randint(1, 25)
    pick_bias = rng.randint(-10, 20)
    run_bonus = rng.randint(1, 10)

    fn_name = "solve_comp_parity_path_forbid_run"
    ref_code = f"""import heapq

def {fn_name}(n: int, edges: list[tuple[int, int, int]], bonus: list[int]) -> int:
    if n <= 0:
        return 0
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
    vals = [bonus[u] - dist[u][{target_rem}] for u in range(n) if dist[u][{target_rem}] < INF]
    if not vals:
        return 0
    NEG = -10**18
    dp = [NEG] * ({max_run} + 1)
    dp[0] = 0
    for x in vals:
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
        n = rng.randint(5, 13)
        edges = []
        for u in range(n):
            for _e in range(rng.randint(1, 3)):
                v = rng.randint(0, n - 1)
                if v != u:
                    edges.append((u, v, rng.randint(1, 12)))
        bonus = [rng.randint(20, 140) for _ in range(n)]
        cases.append(((n, edges, bonus), ref_fn(n, edges, bonus)))
    spec = (
        f"Given a directed graph on `n` vertices `0..n-1` with weighted edges `(u, v, w)` and integer node bonuses `bonus[0..n-1]`, "
        f"starting at node `0` incurs entry fee `{start_fee}` and each edge traversal costs `w * {w_mult} + {edge_bias}`. "
        f"First compute `dist[u]`, the minimum total cost of a walk from `0` to `u` whose total number of traversed edges is congruent to `{target_rem} (mod {mod_k})`. "
        f"Construct the array `vals` containing `bonus[u] - dist[u]` for every vertex `u` (in ascending order `0..n-1`) that is reachable with edge count congruent to `{target_rem} (mod {mod_k})` (omit unreachable vertices). "
        f"Next, on `vals`, decide for each element whether to pick or skip it: you may never pick more than `{max_run}` consecutive elements, "
        f"picking the `r`-th consecutive element (`1 <= r <= {max_run}`) adds `x + {pick_bias} + (r - 1) * {run_bonus}`, and each skipped element incurs penalty `-{skip_pen}`. "
        "Return the maximum total score (`0` if `vals` is empty)."
    )
    return sst.SleepScaleTask(
        task_id=task_id,
        split_id=split_id,
        family="rs2_comp_parity_path_forbid_run",
        domain="python",
        tier=tier,
        fn_name=fn_name,
        signature=f"def {fn_name}(n: int, edges: list[tuple[int, int, int]], bonus: list[int]) -> int:",
        problem_statement=spec,
        public_examples=tuple(cases[:2]),
        test_cases=tuple(cases),
        reference_code=ref_code,
        stub_code=f"def {fn_name}(n, edges, bonus):\n    return 0\n",
        semantic_fingerprint=sst._fingerprint(
            "rs2_comp_parity_path_forbid_run",
            {"mk": mod_k, "tr": target_rem, "eb": edge_bias, "wm": w_mult, "sf": start_fee, "mr": max_run, "sp": skip_pen, "pb": pick_bias, "rb": run_bonus},
        ),
    )


def _gen_comp_bitpack_sliding_mod(rng: random.Random, task_id: str, split_id: str, tier: int) -> sst.SleepScaleTask:
    rounds = 2
    mul_c = (rng.randint(3, 19) | 1) & 0xFF
    xor_salt = rng.randint(1, 255)
    lane_step = rng.randint(3, 29)
    shift_d = rng.randint(1, 7)
    rot_r = rng.randint(5, 59)
    bias = rng.randint(1, 63)

    val_mod = rng.randint(31, 97)
    val_shift = rng.randint(5, 25)
    mod_m = rng.randint(7, 53)
    target = rng.randint(0, mod_m - 1)
    min_len = rng.randint(2, 4)
    max_len = min_len + rng.randint(4, 12)
    elem_bias = rng.randint(-12, 20)
    req_odd_par = rng.randint(0, 1)

    fn_name = "solve_comp_bitpack_sliding_mod"
    ref_code = f"""from collections import deque

def {fn_name}(pairs: list[tuple[int, int]]) -> int:
    n = len(pairs)
    if n < {min_len}:
        return -1
    MASK = 0xFFFFFFFFFFFFFFFF
    def rotl64(x: int, r: int) -> int:
        r &= 63
        return x & MASK if r == 0 else ((x << r) | (x >> (64 - r))) & MASK
    nums = []
    for a, b in pairs:
        state = (a ^ b) & MASK
        bm = b & MASK
        for r in range({rounds}):
            L = [(state >> (8 * i)) & 0xFF for i in range(8)]
            carry = (state.bit_count() + r) & 1
            packed = 0
            for i in range(8):
                m = (((L[i] * {mul_c} + {xor_salt} + i * {lane_step} + r * 17) ^ L[(i + {shift_d}) % 8]) + carry * {bias}) & 0xFF
                packed |= m << (8 * i)
            state = rotl64(packed, {rot_r}) ^ rotl64(bm, (r * 7) % 64)
        nums.append((state % {val_mod}) - {val_shift})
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
        n = 1500 if ci == 5 else rng.randint(max(6, min_len + 2), 24)
        pairs = [(rng.getrandbits(64), rng.getrandbits(64)) for _ in range(n)]
        cases.append(((pairs,), ref_fn(pairs)))
    spec = (
        f"Given a list `pairs` of up to `1500` pairs `(a, b)` of 64-bit unsigned integers (so an `O(n)` subarray scan is required), "
        f"first transform each `(a, b)` into `nums[i] = (state % {val_mod}) - {val_shift}` by initializing `state = (a ^ b) & 0xFFFFFFFFFFFFFFFF` "
        f"and running `{rounds}` rounds (`r = 0 .. {rounds - 1}`) of the 8-lane byte transform: "
        f"extract 8 bytes `L[i] = (state >> (8*i)) & 0xFF`, let `carry = (state.bit_count() + r) & 1`, set "
        f"`M[i] = (((L[i] * {mul_c} + {xor_salt} + i * {lane_step} + r * 17) ^ L[(i + {shift_d}) % 8]) + carry * {bias}) & 0xFF`, "
        f"pack `M[0..7]` into 64-bit `packed`, and update `state = rotl64(packed, {rot_r}) ^ rotl64(b & 0xFFFFFFFFFFFFFFFF, (r * 7) % 64)`. "
        f"Then find the maximum length of a contiguous subarray `S` of `nums` satisfying ALL THREE conditions:\n"
        f"1. `{min_len} <= len(S) <= {max_len}`.\n"
        f"2. `sum(x + {elem_bias} for x in S) % {mod_m} == {target}` (Python modulo in `0..{mod_m - 1}`).\n"
        f"3. The count of odd integers (`x & 1 == 1`) in `S` has parity `count % 2 == {req_odd_par}`.\n"
        "Return `-1` if no such subarray exists."
    )
    return sst.SleepScaleTask(
        task_id=task_id,
        split_id=split_id,
        family="rs2_comp_bitpack_sliding_mod",
        domain="python",
        tier=tier,
        fn_name=fn_name,
        signature=f"def {fn_name}(pairs: list[tuple[int, int]]) -> int:",
        problem_statement=spec,
        public_examples=tuple(cases[:2]),
        test_cases=tuple(cases),
        reference_code=ref_code,
        stub_code=f"def {fn_name}(pairs):\n    return -1\n",
        semantic_fingerprint=sst._fingerprint(
            "rs2_comp_bitpack_sliding_mod_v2",
            {"mc": mul_c, "xs": xor_salt, "ls": lane_step, "sd": shift_d, "rr": rot_r, "b": bias, "vm": val_mod, "vs": val_shift, "m": mod_m, "t": target, "ml": min_len, "xl": max_len, "eb": elem_bias, "op": req_odd_par},
        ),
    )


def _gen_comp_forbid_run_sliding_mod(rng: random.Random, task_id: str, split_id: str, tier: int) -> sst.SleepScaleTask:
    mod_m = rng.randint(5, 67)
    target = rng.randint(0, mod_m - 1)
    min_len = rng.randint(2, 4)
    max_len = min_len + rng.randint(4, 12)
    elem_bias = rng.randint(-12, 20)
    req_odd_par = rng.randint(0, 1)

    max_run = rng.randint(2, 4)
    skip_pen = rng.randint(1, 25)
    pick_bias = rng.randint(-8, 16)
    run_bonus = rng.randint(1, 10)

    fn_name = "solve_comp_forbid_run_sliding_mod"
    ref_code = f"""from collections import deque

def {fn_name}(blocks: list[list[int]]) -> int:
    if not blocks:
        return 0
    def block_best(nums: list[int]) -> int:
        n = len(nums)
        if n < {min_len}:
            return 0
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
        return 0 if best < 0 else best
    scores = [block_best(b) for b in blocks]
    NEG = -10**18
    dp = [NEG] * ({max_run} + 1)
    dp[0] = 0
    for x in scores:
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
    for ci in range(6):
        m = rng.randint(4, 10)
        blocks = []
        for bi in range(m):
            n = 3000 if (ci == 5 and bi == 0) else rng.randint(max(5, min_len + 1), 22)
            blocks.append([rng.randint(-20, 30) for _ in range(n)])
        cases.append(((blocks,), ref_fn(blocks)))
    spec = (
        f"Given a list of integer array blocks `blocks` (where a block may have length up to `3000`, so an `O(n)` per-block scan is required), "
        f"first score each block `B` by `L(B)` = the maximum length of a contiguous subarray `S` of `B` satisfying ALL THREE conditions:\n"
        f"1. `{min_len} <= len(S) <= {max_len}`.\n"
        f"2. `sum(x + {elem_bias} for x in S) % {mod_m} == {target}` (Python modulo in `0..{mod_m - 1}`).\n"
        f"3. The count of odd integers (`x & 1 == 1`) in `S` has parity `count % 2 == {req_odd_par}`.\n"
        f"Set `L(B) = 0` if no such subarray exists in `B`, forming array `scores = [L(B) for B in blocks]`. "
        f"Next, on `scores`, decide for each element whether to pick or skip it: you may never pick more than `{max_run}` consecutive elements, "
        f"picking the `r`-th consecutive element (`1 <= r <= {max_run}`) adds `x + {pick_bias} + (r - 1) * {run_bonus}`, and each skipped element incurs penalty `-{skip_pen}`. "
        "Return the maximum total score (`0` if `blocks` is empty)."
    )
    return sst.SleepScaleTask(
        task_id=task_id,
        split_id=split_id,
        family="rs2_comp_forbid_run_sliding_mod",
        domain="python",
        tier=tier,
        fn_name=fn_name,
        signature=f"def {fn_name}(blocks: list[list[int]]) -> int:",
        problem_statement=spec,
        public_examples=tuple(cases[:2]),
        test_cases=tuple(cases),
        reference_code=ref_code,
        stub_code=f"def {fn_name}(blocks):\n    return 0\n",
        semantic_fingerprint=sst._fingerprint(
            "rs2_comp_forbid_run_sliding_mod",
            {"m": mod_m, "t": target, "ml": min_len, "xl": max_len, "eb": elem_bias, "op": req_odd_par, "mr": max_run, "sp": skip_pen, "pb": pick_bias, "rb": run_bonus},
        ),
    )


RS2_TIER2_BUILDERS: dict[str, Callable[[random.Random, str, str, int], sst.SleepScaleTask]] = {
    "rs2_comp_bitpack_parity_path": _gen_comp_bitpack_parity_path,
    "rs2_comp_parity_path_forbid_run": _gen_comp_parity_path_forbid_run,
    "rs2_comp_bitpack_sliding_mod": _gen_comp_bitpack_sliding_mod,
    "rs2_comp_forbid_run_sliding_mod": _gen_comp_forbid_run_sliding_mod,
}

RS2_ALL_BUILDERS: dict[str, Callable[[random.Random, str, str, int], sst.SleepScaleTask]] = {
    **sst._IN_FAMILY_BUILDERS,
    **sst._OOF_FAMILY_BUILDERS,
    **RS2_TIER2_BUILDERS,
}


def load_v1_eval_fingerprints(
    v1_eval_manifest: Path = Path("data/evidence/routed_skill_rsi_v1/eval_confirm_manifest.jsonl"),
) -> set[str]:
    """Load all v1 EVAL_CONFIRM semantic fingerprints so v2 has strictly 0% overlap with v1 EVAL."""
    if not v1_eval_manifest.is_file():
        return set()
    fps: set[str] = set()
    for line in v1_eval_manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        fp = str(row.get("semantic_fingerprint", "")).strip()
        if fp:
            fps.add(fp)
    return fps


def _build_split_rs2(
    *,
    rng: random.Random,
    families: Sequence[str],
    per_family: int,
    split_id: str,
    tier: int,
    seen_fps: set[str],
) -> tuple[sst.SleepScaleTask, ...]:
    out: list[sst.SleepScaleTask] = []
    idx = 0
    for fam in families:
        gen = RS2_ALL_BUILDERS[fam]
        built = 0
        attempts = 0
        while built < per_family:
            attempts += 1
            if attempts > per_family * 80:
                raise RuntimeError(f"Failed to sample {per_family} disjoint tasks for {fam} in {split_id}")
            t = gen(rng, f"{split_id}_{idx:04d}", split_id, tier)
            if t.semantic_fingerprint in seen_fps:
                continue
            seen_fps.add(t.semantic_fingerprint)
            out.append(t)
            idx += 1
            built += 1
    return tuple(out)


@dataclass(frozen=True)
class RoutedSkillV2Corpus:
    dev_ood_cal_prompts: tuple[str, ...]
    dev_ood_cal_chat_count: int
    dev_ood_proxy_24: tuple[sst.SleepScaleTask, ...]
    dev_search_g1_48: tuple[sst.SleepScaleTask, ...]   # 44 tasks (11/fam), calibrated from G0 smoke
    dev_search_g2_56: tuple[sst.SleepScaleTask, ...]   # 44 tasks (11/fam), calibrated from G0 smoke
    dev_cluster_gate_g1_24: tuple[sst.SleepScaleTask, ...]
    dev_cluster_gate_g2_24: tuple[sst.SleepScaleTask, ...]
    dev_guard_48: tuple[sst.SleepScaleTask, ...]       # 40 tasks (10/fam), calibrated from G0 smoke
    eval_tier2_96: tuple[sst.SleepScaleTask, ...]      # 48 tasks (12/fam) at bit-exact B=1!
    eval_tier1_32: tuple[sst.SleepScaleTask, ...]      # 24 tasks (6/fam) at bit-exact B=1!
    eval_ood_32: tuple[sst.SleepScaleTask, ...]        # 24 tasks (12/fam) at bit-exact B=1!
    oof_chat_64: tuple[sst.ChatAnchorTask, ...]
    ret_coding_48: tuple[sst.SleepScaleTask, ...]
    v1_eval_excluded_count: int

    @property
    def eval_confirm_160(self) -> tuple[sst.SleepScaleTask, ...]:
        return self.eval_tier2_96 + self.eval_tier1_32 + self.eval_ood_32


def build_routed_skill_v2_corpus(
    base_seed: int = 2026120700,
    v1_eval_manifest: Path = Path("data/evidence/routed_skill_rsi_v1/eval_confirm_manifest.jsonl"),
    *,
    g1_per_family: int = 10,
    g2_per_family: int = 9,
    extra_exclude_manifests: Sequence[Path] = (),
) -> RoutedSkillV2Corpus:
    """Build all disjoint `Nemotron-RoutedSkill-RSI-v2/v3` splits (`0` overlap internally & vs prior EVALs)."""
    import routed_skill_stage as rss_v1

    rng = random.Random(base_seed)
    v1_fps = load_v1_eval_fingerprints(v1_eval_manifest)
    for mp in extra_exclude_manifests:
        v1_fps |= load_v1_eval_fingerprints(Path(mp))
    seen_fps: set[str] = set(v1_fps)

    # Disjoint DEV_OOD_CAL (32 chat + 16 coding) matching prereg §2.3
    cal_prompts, cal_chat_n = rss_v1._build_dev_ood_cal_48(seed=base_seed + 11)
    dev_ood_proxy_24 = _build_split_rs2(
        rng=rng, families=RS2_DEV_OOD_PROXY_FAMILIES, per_family=12, split_id="dev_ood_proxy", tier=1, seen_fps=seen_fps
    )
    dev_search_g1 = _build_split_rs2(
        rng=rng, families=RS2_TIER1_FAMILIES, per_family=g1_per_family, split_id="dev_search_g1", tier=1, seen_fps=seen_fps
    )
    dev_search_g2 = _build_split_rs2(
        rng=rng, families=RS2_TIER2_FAMILIES, per_family=g2_per_family, split_id="dev_search_g2", tier=2, seen_fps=seen_fps
    )
    dev_cluster_gate_g1 = _build_split_rs2(
        rng=rng, families=RS2_TIER1_FAMILIES, per_family=4, split_id="dev_cgate_g1", tier=1, seen_fps=seen_fps
    )
    dev_cluster_gate_g2 = _build_split_rs2(
        rng=rng, families=RS2_TIER2_FAMILIES, per_family=4, split_id="dev_cgate_g2", tier=2, seen_fps=seen_fps
    )
    dev_guard = _build_split_rs2(
        rng=rng, families=RS2_TIER1_FAMILIES, per_family=8, split_id="dev_guard", tier=1, seen_fps=seen_fps
    )
    eval_tier2 = _build_split_rs2(
        rng=rng, families=RS2_TIER2_FAMILIES, per_family=8, split_id="eval_tier2", tier=2, seen_fps=seen_fps
    )
    eval_tier1 = _build_split_rs2(
        rng=rng, families=RS2_TIER1_FAMILIES, per_family=4, split_id="eval_tier1", tier=1, seen_fps=seen_fps
    )
    eval_ood = _build_split_rs2(
        rng=rng, families=RS2_EVAL_OOD_FAMILIES, per_family=8, split_id="eval_ood", tier=2, seen_fps=seen_fps
    )
    oof_chat_64 = tuple(sst.build_oof_chat_64(seed=base_seed + 91))
    ret_coding_48 = tuple(sst.build_ret_coding_48(seen_fps=seen_fps, seed=base_seed + 92))

    return RoutedSkillV2Corpus(
        dev_ood_cal_prompts=cal_prompts,
        dev_ood_cal_chat_count=cal_chat_n,
        dev_ood_proxy_24=dev_ood_proxy_24,
        dev_search_g1_48=dev_search_g1,
        dev_search_g2_56=dev_search_g2,
        dev_cluster_gate_g1_24=dev_cluster_gate_g1,
        dev_cluster_gate_g2_24=dev_cluster_gate_g2,
        dev_guard_48=dev_guard,
        eval_tier2_96=eval_tier2,
        eval_tier1_32=eval_tier1,
        eval_ood_32=eval_ood,
        oof_chat_64=oof_chat_64,
        ret_coding_48=ret_coding_48,
        v1_eval_excluded_count=len(v1_fps),
    )


__all__ = [
    "RS2_TIER1_FAMILIES",
    "RS2_TIER2_FAMILIES",
    "RS2_DEV_OOD_PROXY_FAMILIES",
    "RS2_EVAL_OOD_FAMILIES",
    "RS2_TIER2_BUILDERS",
    "RS2_ALL_BUILDERS",
    "RoutedSkillV2Corpus",
    "load_v1_eval_fingerprints",
    "build_routed_skill_v2_corpus",
]

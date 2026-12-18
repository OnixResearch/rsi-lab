"""Path A In-Distribution Difficulty-Ladder Tasks & Corpus Builder for `Nemotron-RoutedSkill-RSI-v4`.

Each Tier-2 family extends its paired Tier-1 algorithm while keeping the EXACT same function
signature, core data structure, and `K = 4` router cluster (`100%` alignment, `0.0%` truncation):
  Cluster 0: `ss_bv64_bitpack_merge_lanes` -> `rs4_t2_bitpack_acc_nibble`
  Cluster 1: `ss_py_parity_shortest_path`  -> `rs4_t2_parity_hard_cost`
  Cluster 2: `ss_py_sliding_subarray_mod`  -> `rs4_t2_sliding_weighted`
  Cluster 3: `ss_py_dp_forbid_run`         -> `rs4_t2_dp_decay`

Excludes 100% of `v1`, `v2`, and `v3` `EVAL_CONFIRM` semantic fingerprints (`0` overlap).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random
import sys
from typing import Any, Callable, Sequence

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import routed_skill_v2_tasks as t2  # noqa: E402
import sleep_scale_tasks as sst  # noqa: E402

RS4_TIER1_FAMILIES: tuple[str, ...] = t2.RS2_TIER1_FAMILIES
RS4_TIER2_FAMILIES: tuple[str, ...] = (
    "rs4_t2_bitpack_acc_nibble",
    "rs4_t2_parity_hard_cost",
    "rs4_t2_sliding_weighted",
    "rs4_t2_dp_decay",
)
RS7_TIER2_FAMILIES: tuple[str, ...] = (
    "rs4_t2_bitpack_acc_nibble",
    "rs4_t2_parity_hard_cost",
    "rs7_t2_sliding_triphase",
    "rs4_t2_dp_decay",
)
RS4_DEV_OOD_PROXY_FAMILIES: tuple[str, ...] = t2.RS2_DEV_OOD_PROXY_FAMILIES
RS4_EVAL_OOD_FAMILIES: tuple[str, ...] = t2.RS2_EVAL_OOD_FAMILIES


def _gen_t2_bitpack_acc_nibble(rng: random.Random, task_id: str, split_id: str, tier: int) -> sst.SleepScaleTask:
    rounds = rng.randint(4, 6)
    poly = rng.choice([0x11B, 0x11D, 0x12B])
    mul_c = (rng.randint(3, 19) | 1) & 0xFF
    xor_salt = rng.randint(1, 255)
    lane_step = rng.randint(3, 29)
    shift_d = rng.randint(1, 7)
    rot_r = rng.randint(5, 59)
    bias = rng.randint(1, 63)
    acc_rot = rng.randint(7, 55)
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
        return x & MASK if r == 0 else ((x << r) | (x >> (64 - r))) & MASK
    state = (a ^ b) & MASK
    b_mask = b & MASK
    acc = 0
    for r in range({rounds}):
        lanes = [(state >> (8 * i)) & 0xFF for i in range(8)]
        sub = [gf256_mul(lanes[i], {mul_c}) ^ (({xor_salt} + i * {lane_step} + r * 17) & 0xFF) for i in range(8)]
        carry = (state.bit_count() + r) & 1
        mixed = [(sub[i] + sub[(i + {shift_d}) % 8] + carry * {bias}) & 0xFF for i in range(8)]
        if r & 1:
            mixed = [((m >> 4) | ((m & 0xF) << 4)) for m in reversed(mixed)]
        packed = 0
        for i in range(8):
            packed |= mixed[i] << (8 * i)
        state = rotl64(packed, {rot_r}) ^ rotl64(b_mask, (r * 7) % 64)
        acc = (acc ^ rotl64(state, (r * 11 + {acc_rot}) % 64)) & MASK
    return (state ^ acc) & MASK
"""
    ns: dict[str, Any] = {}
    exec(ref_code, ns, ns)
    ref_fn = ns[fn_name]
    cases = [((a, b), ref_fn(a, b)) for a, b in ((rng.getrandbits(64), rng.getrandbits(64)) for _ in range(6))]
    spec = (
        f"Given 64-bit unsigned integers `a` and `b`, initialize `state = (a ^ b) & 0xFFFFFFFFFFFFFFFF`, `acc = 0`, "
        f"and run `{rounds}` rounds (`r = 0 .. {rounds - 1}`) of the following 8-lane (byte `i` at bits `8*i .. 8*i+7`) transform:\n"
        f"1. Extract 8 bytes `L[i] = (state >> (8*i)) & 0xFF`.\n"
        f"2. Compute `S[i] = gf256_mul(L[i], {mul_c}, poly=0x{poly:x}) ^ (({xor_salt} + i * {lane_step} + r * 17) & 0xFF)` "
        f"(standard GF(2^8) polynomial multiplication reduced modulo `0x{poly:x}`).\n"
        f"3. Let `carry = (state.bit_count() + r) & 1` (computed on `state` at the start of round `r`), and simultaneously set "
        f"`M[i] = (S[i] + S[(i + {shift_d}) % 8] + carry * {bias}) & 0xFF` for all `i in 0..7`. "
        f"If `r` is odd (`r % 2 == 1`), reverse `M` and swap the upper and lower 4-bit nibbles of each byte (`((m >> 4) | ((m & 0xF) << 4))`).\n"
        f"4. Pack `M[0..7]` into 64-bit unsigned `packed`, update `state = rotl64(packed, {rot_r}) ^ rotl64(b & 0xFFFFFFFFFFFFFFFF, (r * 7) % 64)`, "
        f"and accumulate `acc = (acc ^ rotl64(state, (r * 11 + {acc_rot}) % 64)) & 0xFFFFFFFFFFFFFFFF`.\n"
        "Return the final 64-bit unsigned `(state ^ acc) & 0xFFFFFFFFFFFFFFFF`."
    )
    return sst.SleepScaleTask(
        task_id=task_id,
        split_id=split_id,
        family="rs4_t2_bitpack_acc_nibble",
        domain="bitvec64",
        tier=tier,
        fn_name=fn_name,
        signature=f"def {fn_name}(a: int, b: int) -> int:",
        problem_statement=spec,
        public_examples=tuple(cases[:2]),
        test_cases=tuple(cases),
        reference_code=ref_code,
        stub_code=f"def {fn_name}(a, b):\n    return 0\n",
        semantic_fingerprint=sst._fingerprint(
            "rs4_t2_bitpack_acc_nibble",
            {"r": rounds, "p": poly, "mc": mul_c, "xs": xor_salt, "ls": lane_step, "sd": shift_d, "rr": rot_r, "b": bias, "ar": acc_rot},
        ),
    )


def _gen_t2_parity_hard_cost(rng: random.Random, task_id: str, split_id: str, tier: int) -> sst.SleepScaleTask:
    mod_k = rng.randint(3, 6)
    rem_a = rng.randint(0, mod_k - 1)
    rem_b = (rem_a + rng.randint(1, mod_k - 1)) % mod_k
    edge_bias = rng.randint(1, 35)
    w_mult = rng.randint(1, 8)
    rem_pen = rng.randint(2, 15)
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
        step_pen = r * {rem_pen}
        for v, w in adj[u]:
            nd = d + w + step_pen
            if nd < dist[v][nr]:
                dist[v][nr] = nd
                heapq.heappush(pq, (nd, v, nr))
    ans = min(dist[n - 1][{rem_a}], dist[n - 1][{rem_b}])
    return -1 if ans >= INF else ans
"""
    ns: dict[str, Any] = {}
    exec(ref_code, ns, ns)
    ref_fn = ns[fn_name]
    cases = []
    for _ in range(6):
        n = rng.randint(5, 11)
        edges = []
        for u in range(n):
            for _e in range(rng.randint(1, 3)):
                v = rng.randint(0, n - 1)
                if v != u:
                    edges.append((u, v, rng.randint(1, 15)))
        cases.append(((n, edges), ref_fn(n, edges)))
    spec = (
        f"Given a directed graph on `n` vertices `0..n-1` with weighted edges `(u, v, w)`, "
        f"starting at node `0` incurs an entry fee of `{start_fee}`. When departing a vertex after `t` prior edges (`r = t % {mod_k}`), "
        f"each edge traversal costs `w * {w_mult} + {edge_bias} + r * {rem_pen}`. "
        f"Find the minimum total cost of a walk from `0` to `n-1` whose total number of traversed edges is congruent to either `{rem_a}` OR `{rem_b} (mod {mod_k})`. Return `-1` if unreachable."
    )
    return sst.SleepScaleTask(
        task_id=task_id,
        split_id=split_id,
        family="rs4_t2_parity_hard_cost",
        domain="python",
        tier=tier,
        fn_name=fn_name,
        signature=f"def {fn_name}(n: int, edges: list[tuple[int, int, int]]) -> int:",
        problem_statement=spec,
        public_examples=tuple(cases[:2]),
        test_cases=tuple(cases),
        reference_code=ref_code,
        stub_code=f"def {fn_name}(n, edges):\n    return -1\n",
        semantic_fingerprint=sst._fingerprint(
            "rs4_t2_parity_hard_cost",
            {"k": mod_k, "ra": rem_a, "rb": rem_b, "eb": edge_bias, "wm": w_mult, "rp": rem_pen, "sf": start_fee},
        ),
    )


def _gen_t2_sliding_weighted(rng: random.Random, task_id: str, split_id: str, tier: int) -> sst.SleepScaleTask:
    mod_m = rng.randint(5, 67)
    target = rng.randint(0, mod_m - 1)
    min_len = rng.randint(2, 5)
    max_len = min_len + rng.randint(4, 14)
    elem_bias = rng.randint(-15, 25)
    req_odd_par = rng.randint(0, 1)
    len_w = rng.randint(3, 17)
    fn_name = "solve_sliding_subarray_mod"
    ref_code = f"""from collections import deque

def {fn_name}(nums: list[int]) -> int:
    n = len(nums)
    if n < {min_len}:
        return -10**18
    pref_m = [0] * (n + 1)
    pref_o = [0] * (n + 1)
    pref_s = [0] * (n + 1)
    for i, x in enumerate(nums):
        pref_m[i + 1] = (pref_m[i] + x + {elem_bias}) % {mod_m}
        pref_o[i + 1] = pref_o[i] ^ (x & 1)
        pref_s[i + 1] = pref_s[i] + x
    buckets = {{}}
    NEG = -10**18
    best = NEG
    for r in range({min_len}, n + 1):
        l_add = r - {min_len}
        k_add = (pref_m[l_add], pref_o[l_add])
        val_l = -l_add * {len_w} - pref_s[l_add]
        dq_add = buckets.get(k_add)
        if dq_add is None:
            dq_add = deque()
            buckets[k_add] = dq_add
        while dq_add and dq_add[-1][1] <= val_l:
            dq_add.pop()
        dq_add.append((l_add, val_l))
        k_need = ((pref_m[r] - {target}) % {mod_m}, pref_o[r] ^ {req_odd_par})
        dq = buckets.get(k_need)
        if dq:
            min_l = r - {max_len}
            while dq and dq[0][0] < min_l:
                dq.popleft()
            if dq:
                cand = r * {len_w} + pref_s[r] + dq[0][1]
                if cand > best:
                    best = cand
    return -1 if best <= NEG // 2 else best
"""
    ns: dict[str, Any] = {}
    exec(ref_code, ns, ns)
    ref_fn = ns[fn_name]
    cases = []
    for ci in range(6):
        n = 5000 if ci == 5 else rng.randint(max(6, min_len + 2), 26)
        nums = [rng.randint(-20, 30) for _ in range(n)]
        cases.append(((nums,), ref_fn(nums)))
    spec = (
        f"Given an integer array `nums` (up to length `5000`, so an `O(n)` solution is required), "
        f"consider all contiguous subarrays `S` satisfying ALL THREE conditions:\n"
        f"1. `{min_len} <= len(S) <= {max_len}`.\n"
        f"2. `sum(x + {elem_bias} for x in S) % {mod_m} == {target}` (Python modulo in `0..{mod_m - 1}`).\n"
        f"3. The count of odd integers (`x & 1 == 1`) in `S` has parity `count % 2 == {req_odd_par}`.\n"
        f"Return the MAXIMUM value of `len(S) * {len_w} + sum(S)` over all valid subarrays `S`, or `-1` if no valid subarray exists."
    )
    return sst.SleepScaleTask(
        task_id=task_id,
        split_id=split_id,
        family="rs4_t2_sliding_weighted",
        domain="python",
        tier=tier,
        fn_name=fn_name,
        signature=f"def {fn_name}(nums: list[int]) -> int:",
        problem_statement=spec,
        public_examples=tuple(cases[:2]),
        test_cases=tuple(cases),
        reference_code=ref_code,
        stub_code=f"def {fn_name}(nums):\n    return -1\n",
        semantic_fingerprint=sst._fingerprint(
            "rs4_t2_sliding_weighted",
            {"m": mod_m, "t": target, "ml": min_len, "xl": max_len, "eb": elem_bias, "op": req_odd_par, "lw": len_w},
        ),
    )


def _gen_t2_dp_decay(rng: random.Random, task_id: str, split_id: str, tier: int) -> sst.SleepScaleTask:
    max_run = rng.randint(2, 5)
    skip_pen = rng.randint(1, 30)
    pick_bias = rng.randint(-10, 20)
    run_bonus = rng.randint(1, 12)
    even_b = rng.randint(-8, 12)
    odd_b = rng.randint(-8, 12)
    end_b = rng.randint(2, 15)
    fn_name = "solve_dp_forbid_run"
    ref_code = f"""def {fn_name}(nums: list[int]) -> int:
    if not nums:
        return 0
    NEG = -10**18
    dp = [NEG] * ({max_run} + 1)
    dp[0] = 0
    for i, x in enumerate(nums):
        ndp = [NEG] * ({max_run} + 1)
        ndp[0] = max(dp) - {skip_pen}
        pos_b = {even_b} if (i & 1) == 0 else {odd_b}
        for r in range(1, {max_run} + 1):
            if dp[r - 1] > NEG // 2:
                ndp[r] = dp[r - 1] + x + {pick_bias} + pos_b + (r - 1) * {run_bonus}
        dp = ndp
    return max(dp[r] + r * {end_b} for r in range({max_run} + 1) if dp[r] > NEG // 2)
"""
    ns: dict[str, Any] = {}
    exec(ref_code, ns, ns)
    ref_fn = ns[fn_name]
    cases = [(([rng.randint(-12, 20) for _ in range(rng.randint(6, 18))],), None) for _ in range(6)]
    cases = [(inp, ref_fn(*inp)) for inp, _ in cases]
    spec = (
        f"Given an integer array `nums` (0-indexed), decide for each element `nums[i]` whether to pick or skip it. "
        f"You may never pick more than `{max_run}` consecutive elements. Picking `nums[i]` as the `r`-th consecutive element (`1 <= r <= {max_run}`) "
        f"adds `nums[i] + {pick_bias} + ({even_b} if i % 2 == 0 else {odd_b}) + (r - 1) * {run_bonus}`. "
        f"Each skipped element incurs a penalty of `-{skip_pen}`. At the end of the array, if your final streak length is `r`, add a terminal bonus `r * {end_b}`. "
        "Return the maximum total score (`0` if `nums` is empty)."
    )
    return sst.SleepScaleTask(
        task_id=task_id,
        split_id=split_id,
        family="rs4_t2_dp_decay",
        domain="python",
        tier=tier,
        fn_name=fn_name,
        signature=f"def {fn_name}(nums: list[int]) -> int:",
        problem_statement=spec,
        public_examples=tuple(cases[:2]),
        test_cases=tuple(cases),
        reference_code=ref_code,
        stub_code=f"def {fn_name}(nums):\n    return 0\n",
        semantic_fingerprint=sst._fingerprint(
            "rs4_t2_dp_decay",
            {"mr": max_run, "sp": skip_pen, "pb": pick_bias, "rb": run_bonus, "eb": even_b, "ob": odd_b, "end": end_b},
        ),
    )


def _gen_t2_sliding_triphase(rng: random.Random, task_id: str, split_id: str, tier: int) -> sst.SleepScaleTask:
    mod_m = rng.randint(5, 37)
    target = rng.randint(0, mod_m - 1)
    min_len = rng.randint(3, 5)
    max_len = min_len + rng.randint(5, 14)
    elem_bias = rng.randint(-12, 20)
    req_odd_par = rng.randint(0, 1)
    len_w = rng.randint(3, 15)
    w0 = rng.randint(1, 5)
    w1 = rng.randint(-5, -1)
    w2 = rng.randint(2, 6)
    ban_mod = rng.randint(7, 13)
    ban_rem = rng.randint(0, ban_mod - 1)
    fn_name = "solve_sliding_subarray_mod"
    ref_code = f"""from collections import deque

def {fn_name}(nums: list[int]) -> int:
    n = len(nums)
    if n < {min_len}:
        return -1
    W = ({w0}, {w1}, {w2})
    pref_m = [0] * (n + 1)
    pref_o = [0] * (n + 1)
    pref_w = [[0] * (n + 1) for _ in range(3)]
    for i, x in enumerate(nums):
        pref_m[i + 1] = (pref_m[i] + x + {elem_bias}) % {mod_m}
        pref_o[i + 1] = pref_o[i] ^ (x & 1)
        for p in range(3):
            pref_w[p][i + 1] = pref_w[p][i] + x * W[(i - p) % 3]
    buckets = {{}}
    NEG = -10**18
    best = NEG
    seg_start = 0
    for r in range(1, n + 1):
        if nums[r - 1] % {ban_mod} == {ban_rem}:
            buckets.clear()
            seg_start = r
            continue
        if r - seg_start < {min_len}:
            continue
        l_add = r - {min_len}
        p_l = l_add % 3
        k_add = (pref_m[l_add], pref_o[l_add], p_l)
        val_l = -l_add * {len_w} - pref_w[p_l][l_add]
        dq_add = buckets.get(k_add)
        if dq_add is None:
            dq_add = deque()
            buckets[k_add] = dq_add
        while dq_add and dq_add[-1][1] <= val_l:
            dq_add.pop()
        dq_add.append((l_add, val_l))
        need_m = (pref_m[r] - {target}) % {mod_m}
        need_o = pref_o[r] ^ {req_odd_par}
        min_l = max(seg_start, r - {max_len})
        for p_need in range(3):
            dq = buckets.get((need_m, need_o, p_need))
            if not dq:
                continue
            while dq and dq[0][0] < min_l:
                dq.popleft()
            if dq:
                cand = r * {len_w} + pref_w[p_need][r] + dq[0][1]
                if cand > best:
                    best = cand
    return -1 if best <= NEG // 2 else best
"""
    ns: dict[str, Any] = {}
    exec(ref_code, ns, ns)
    ref_fn = ns[fn_name]
    cases = []
    for ci in range(6):
        n = 5000 if ci == 5 else rng.randint(max(9, min_len + 4), 26)
        nums = [rng.randint(-20, 30) for _ in range(n)]
        cases.append(((nums,), ref_fn(nums)))
    spec = (
        f"Given an integer array `nums` (up to length `5000`, so an `O(n)` solution is required), "
        f"consider all contiguous subarrays `S = nums[l:r]` satisfying ALL FOUR conditions:\n"
        f"1. `{min_len} <= len(S) <= {max_len}`.\n"
        f"2. `S` contains NO forbidden barrier element `x` with `x % {ban_mod} == {ban_rem}` (Python modulo in `0..{ban_mod - 1}`).\n"
        f"3. `sum(x + {elem_bias} for x in S) % {mod_m} == {target}` (Python modulo in `0..{mod_m - 1}`).\n"
        f"4. The count of odd integers (`x & 1 == 1`) in `S` has parity `count % 2 == {req_odd_par}`.\n"
        f"Define the 3-phase cyclic weighted sum of `S` using 0-based index `j` INSIDE `S` and weights `W = ({w0}, {w1}, {w2})`: "
        f"`cyc_sum(S) = sum(S[j] * W[j % 3] for j in range(len(S)))`. "
        f"Return the MAXIMUM value of `len(S) * {len_w} + cyc_sum(S)` over all valid subarrays `S`, or `-1` if no valid subarray exists."
    )
    return sst.SleepScaleTask(
        task_id=task_id,
        split_id=split_id,
        family="rs7_t2_sliding_triphase",
        domain="python",
        tier=tier,
        fn_name=fn_name,
        signature=f"def {fn_name}(nums: list[int]) -> int:",
        problem_statement=spec,
        public_examples=tuple(cases[:2]),
        test_cases=tuple(cases),
        reference_code=ref_code,
        stub_code=f"def {fn_name}(nums):\n    return -1\n",
        semantic_fingerprint=sst._fingerprint(
            "rs7_t2_sliding_triphase",
            {"m": mod_m, "t": target, "ml": min_len, "xl": max_len, "eb": elem_bias, "op": req_odd_par, "lw": len_w, "w": (w0, w1, w2), "bm": ban_mod, "br": ban_rem},
        ),
    )


RS4_TIER2_BUILDERS: dict[str, Callable[[random.Random, str, str, int], sst.SleepScaleTask]] = {
    "rs4_t2_bitpack_acc_nibble": _gen_t2_bitpack_acc_nibble,
    "rs4_t2_parity_hard_cost": _gen_t2_parity_hard_cost,
    "rs4_t2_sliding_weighted": _gen_t2_sliding_weighted,
    "rs7_t2_sliding_triphase": _gen_t2_sliding_triphase,
    "rs4_t2_dp_decay": _gen_t2_dp_decay,
}

RS4_ALL_BUILDERS: dict[str, Callable[[random.Random, str, str, int], sst.SleepScaleTask]] = {
    **sst._IN_FAMILY_BUILDERS,
    **sst._OOF_FAMILY_BUILDERS,
    **RS4_TIER2_BUILDERS,
}


def _resolve_rs4_builder(fam: str) -> Callable[[random.Random, str, str, int], sst.SleepScaleTask]:
    if fam in RS4_ALL_BUILDERS:
        return RS4_ALL_BUILDERS[fam]
    import routed_skill_g3_tasks as t3  # noqa: PLC0415

    if fam in t3.RS33_TIER3_BUILDERS:
        return t3.RS33_TIER3_BUILDERS[fam]
    import routed_skill_t4_tasks as t4_hard  # noqa: PLC0415

    if fam in t4_hard.RS69_TIER4_BUILDERS:
        return t4_hard.RS69_TIER4_BUILDERS[fam]
    import repofix_tasks as rt  # noqa: PLC0415

    if fam in rt.REPO_ALL_BUILDERS:
        return rt.REPO_ALL_BUILDERS[fam]
    import noble_v3_tasks as nt  # noqa: PLC0415

    if fam in nt.NOBLE_ALL_BUILDERS:
        return nt.NOBLE_ALL_BUILDERS[fam]
    raise KeyError(f"Unknown routed_skill_v4 task family: {fam!r}")


def _build_split_rs4(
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
        gen = _resolve_rs4_builder(fam)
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
class RoutedSkillV4Corpus:
    dev_ood_cal_prompts: tuple[str, ...]
    dev_ood_cal_chat_count: int
    dev_ood_proxy_24: tuple[sst.SleepScaleTask, ...]
    dev_search_g1_64: tuple[sst.SleepScaleTask, ...]
    dev_search_g2_40: tuple[sst.SleepScaleTask, ...]
    dev_cluster_gate_g1_16: tuple[sst.SleepScaleTask, ...]
    dev_cluster_gate_g2_16: tuple[sst.SleepScaleTask, ...]
    dev_guard_32: tuple[sst.SleepScaleTask, ...]
    eval_tier2_48: tuple[sst.SleepScaleTask, ...]
    eval_tier1_16: tuple[sst.SleepScaleTask, ...]
    eval_ood_16: tuple[sst.SleepScaleTask, ...]
    oof_chat_64: tuple[sst.ChatAnchorTask, ...]
    ret_coding_48: tuple[sst.SleepScaleTask, ...]
    prior_eval_excluded_count: int

    @property
    def eval_confirm_80(self) -> tuple[sst.SleepScaleTask, ...]:
        return self.eval_tier2_48 + self.eval_tier1_16 + self.eval_ood_16


def build_routed_skill_v4_corpus(
    base_seed: int = 2026121200,
    prior_manifests: Sequence[Path] = (
        Path("data/evidence/routed_skill_rsi_v1/eval_confirm_manifest.jsonl"),
        Path("data/evidence/routed_skill_rsi_v2/eval_confirm_manifest.jsonl"),
        Path("data/evidence/routed_skill_rsi_v3/eval_confirm_manifest.jsonl"),
    ),
    tier1_families: Sequence[str] = RS4_TIER1_FAMILIES,
    tier2_families: Sequence[str] = RS4_TIER2_FAMILIES,
    g1_per_family: int = 16,
    g2_per_family: int = 10,
    cg1_per_family: int = 4,
    cg2_per_family: int = 4,
    guard_per_family: int = 8,
    guard_tier: int = 1,
    eval_t2_per_family: int = 12,
) -> RoutedSkillV4Corpus:
    """Build all disjoint `Nemotron/Qwen4-RoutedSkill-RSI` splits (`0` overlap internally & vs prior EVALs)."""
    import routed_skill_stage as rss_v1

    rng = random.Random(base_seed)
    excluded_fps: set[str] = set()
    for mp in prior_manifests:
        excluded_fps |= t2.load_v1_eval_fingerprints(Path(mp))
    seen_fps: set[str] = set(excluded_fps)

    cal_prompts, cal_chat_n = rss_v1._build_dev_ood_cal_48(seed=base_seed + 11)
    dev_ood_proxy_24 = _build_split_rs4(rng=rng, families=RS4_DEV_OOD_PROXY_FAMILIES, per_family=12, split_id="dev_ood_proxy", tier=1, seen_fps=seen_fps)
    dev_search_g1_64 = _build_split_rs4(rng=rng, families=tier1_families, per_family=int(g1_per_family), split_id="dev_search_g1", tier=1, seen_fps=seen_fps)
    dev_search_g2_40 = _build_split_rs4(rng=rng, families=tier2_families, per_family=int(g2_per_family), split_id="dev_search_g2", tier=2, seen_fps=seen_fps)
    dev_cluster_gate_g1_16 = _build_split_rs4(rng=rng, families=tier1_families, per_family=int(cg1_per_family), split_id="dev_cgate_g1", tier=1, seen_fps=seen_fps)
    dev_cluster_gate_g2_16 = _build_split_rs4(rng=rng, families=tier2_families, per_family=int(cg2_per_family), split_id="dev_cgate_g2", tier=2, seen_fps=seen_fps)
    guard_fams = tier2_families if int(guard_tier) == 2 else tier1_families
    dev_guard_32 = _build_split_rs4(rng=rng, families=guard_fams, per_family=int(guard_per_family), split_id="dev_guard_32", tier=int(guard_tier), seen_fps=seen_fps)
    eval_tier2_48 = _build_split_rs4(rng=rng, families=tier2_families, per_family=int(eval_t2_per_family), split_id="eval_tier2_48", tier=2, seen_fps=seen_fps)
    eval_tier1_16 = _build_split_rs4(rng=rng, families=tier1_families, per_family=4, split_id="eval_tier1_16", tier=1, seen_fps=seen_fps)
    eval_ood_16 = _build_split_rs4(rng=rng, families=RS4_EVAL_OOD_FAMILIES, per_family=8, split_id="eval_ood_16", tier=2, seen_fps=seen_fps)
    oof_chat_64 = tuple(sst.build_oof_chat_64(seed=base_seed + 91))
    ret_coding_48 = tuple(sst.build_ret_coding_48(seen_fps=seen_fps, seed=base_seed + 92))

    return RoutedSkillV4Corpus(
        dev_ood_cal_prompts=cal_prompts,
        dev_ood_cal_chat_count=cal_chat_n,
        dev_ood_proxy_24=dev_ood_proxy_24,
        dev_search_g1_64=dev_search_g1_64,
        dev_search_g2_40=dev_search_g2_40,
        dev_cluster_gate_g1_16=dev_cluster_gate_g1_16,
        dev_cluster_gate_g2_16=dev_cluster_gate_g2_16,
        dev_guard_32=dev_guard_32,
        eval_tier2_48=eval_tier2_48,
        eval_tier1_16=eval_tier1_16,
        eval_ood_16=eval_ood_16,
        oof_chat_64=oof_chat_64,
        ret_coding_48=ret_coding_48,
        prior_eval_excluded_count=len(excluded_fps),
    )


__all__ = [
    "RS4_TIER1_FAMILIES",
    "RS4_TIER2_FAMILIES",
    "RS7_TIER2_FAMILIES",
    "RS4_DEV_OOD_PROXY_FAMILIES",
    "RS4_EVAL_OOD_FAMILIES",
    "RS4_TIER2_BUILDERS",
    "RS4_ALL_BUILDERS",
    "RoutedSkillV4Corpus",
    "build_routed_skill_v4_corpus",
]

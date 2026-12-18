"""Path A Tier-3 Difficulty-Ladder Tasks & Corpus Builder for `Nemotron-RoutedSkill-RSI-v33-G3` (`G0 -> G1 -> G2 -> G3`).

Each Tier-3 family extends its paired Tier-1 -> Tier-2 algorithm while preserving the EXACT
function name, signature, core data structure, and `K = 4` zero-label router cluster (`100%`
cluster alignment verified live against `v32`'s `skillbank_g2/router.json`, `0%` stub kill):
  Cluster 0: `ss_bv64_bitpack_merge_lanes` -> `rs4_t2_bitpack_acc_nibble` -> `rs33_t3_bitpack_keysched`
  Cluster 1: `ss_py_parity_shortest_path`  -> `rs4_t2_parity_hard_cost`   -> `rs33_t3_parity_heat_dijkstra`
  Cluster 2: `ss_py_sliding_subarray_mod`  -> `rs7_t2_sliding_triphase`   -> `rs33_t3_sliding_triphase_pos`
  Cluster 3: `ss_py_dp_forbid_run`         -> `rs4_t2_dp_decay`           -> `rs33_t3_dp_quad_triphase`

Excludes 100% of prior `v1..v32` `EVAL_CONFIRM` semantic fingerprints (`0` overlap).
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

import routed_skill_t4_tasks as t4_tier  # noqa: E402
import routed_skill_v2_tasks as t2  # noqa: E402
import routed_skill_v4_tasks as t4  # noqa: E402
import sleep_scale_tasks as sst  # noqa: E402

RS33_TIER3_FAMILIES: tuple[str, ...] = (
    "rs33_t3_bitpack_keysched",
    "rs33_t3_parity_heat_dijkstra",
    "rs33_t3_sliding_triphase_pos",
    "rs33_t3_dp_quad_triphase",
)


def _gen_t3_bitpack_keysched(rng: random.Random, task_id: str, split_id: str, tier: int) -> sst.SleepScaleTask:
    rounds = rng.randint(5, 7)
    poly = rng.choice([0x11B, 0x11D, 0x12B])
    mul_c = (rng.randint(3, 19) | 1) & 0xFF
    xor_salt = rng.randint(1, 255)
    lane_step = rng.randint(3, 29)
    shift_d = rng.randint(1, 7)
    rot_r = rng.randint(5, 59)
    bias = rng.randint(1, 15)
    acc_rot = rng.randint(7, 55)
    feistel_c = rng.randint(17, 251) | 1
    feistel_rot = rng.randint(3, 29)
    fold_rot = rng.randint(1, 7)
    chk_mul = rng.randint(3, 15) | 1
    key_rot = rng.randint(5, 57)
    fn_name = "solve_bv64_bitpack_merge_lanes"
    ref_code = f"""def {fn_name}(a: int, b: int) -> int:
    MASK = 0xFFFFFFFFFFFFFFFF
    M32 = 0xFFFFFFFF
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
    def rotl32(x: int, r: int) -> int:
        r &= 31
        return x & M32 if r == 0 else ((x << r) | (x >> (32 - r))) & M32
    state = (a ^ b) & MASK
    key = b & MASK
    acc = 0
    for r in range({rounds}):
        lo = state & M32
        hi = (state >> 32) & M32
        f_mix = rotl32(hi ^ (((r + 1) * {feistel_c}) & M32), {feistel_rot})
        state = ((hi << 32) | ((lo ^ f_mix) & M32)) & MASK
        lanes = [(state >> (8 * i)) & 0xFF for i in range(8)]
        sub = [gf256_mul(lanes[i], {mul_c}) ^ (({xor_salt} + i * {lane_step} + r * 17) & 0xFF) for i in range(8)]
        chk = (sum(sub) ^ (state.bit_count() * {chk_mul} + r)) & 0xFF
        mixed = [(sub[i] + sub[(i + {shift_d}) % 8] + ((chk >> (i & 3)) & 0xF) * {bias}) & 0xFF for i in range(8)]
        if r & 1:
            mixed = [((m >> 4) | ((m & 0xF) << 4)) for m in reversed(mixed)]
        else:
            mixed = [(mixed[i] ^ (((mixed[(i + 1) % 8] >> {fold_rot}) | (mixed[(i + 1) % 8] << (8 - {fold_rot}))) & 0xFF)) & 0xFF for i in range(8)]
        packed = 0
        for i in range(8):
            packed |= mixed[i] << (8 * i)
        state = rotl64(packed, {rot_r}) ^ rotl64(key, (r * 7) % 64)
        acc = (acc ^ rotl64(state, (r * 11 + {acc_rot}) % 64)) & MASK
        key = (rotl64(key, {key_rot}) ^ acc ^ state) & MASK
    return (state ^ acc ^ key) & MASK
"""
    ns: dict[str, Any] = {}
    exec(ref_code, ns, ns)
    ref_fn = ns[fn_name]
    cases = [((a, b), ref_fn(a, b)) for a, b in ((rng.getrandbits(64), rng.getrandbits(64)) for _ in range(6))]
    spec = (
        f"Given 64-bit unsigned integers `a` and `b`, initialize `state = (a ^ b) & 0xFFFFFFFFFFFFFFFF`, `key = b & 0xFFFFFFFFFFFFFFFF`, `acc = 0`, "
        f"and run `{rounds}` rounds (`r = 0 .. {rounds - 1}`) of the following 8-lane (byte `i` at bits `8*i .. 8*i+7`) transform:\n"
        f"1. Apply a 32-bit Feistel cross-half mix to `state`: let `lo = state & 0xFFFFFFFF`, `hi = (state >> 32) & 0xFFFFFFFF`, "
        f"`f_mix = rotl32(hi ^ (((r + 1) * {feistel_c}) & 0xFFFFFFFF), {feistel_rot})`, and set `state = ((hi << 32) | ((lo ^ f_mix) & 0xFFFFFFFF)) & 0xFFFFFFFFFFFFFFFF`.\n"
        f"2. Extract 8 bytes `L[i] = (state >> (8*i)) & 0xFF` and compute "
        f"`S[i] = gf256_mul(L[i], {mul_c}, poly=0x{poly:x}) ^ (({xor_salt} + i * {lane_step} + r * 17) & 0xFF)` "
        f"(standard GF(2^8) polynomial multiplication reduced modulo `0x{poly:x}`).\n"
        f"3. Compute `chk = (sum(S) ^ (state.bit_count() * {chk_mul} + r)) & 0xFF` (using `state` after step 1), "
        f"and simultaneously set `M[i] = (S[i] + S[(i + {shift_d}) % 8] + ((chk >> (i & 3)) & 0xF) * {bias}) & 0xFF` for all `i in 0..7`. "
        f"If `r` is odd (`r % 2 == 1`), reverse `M` and swap the upper and lower 4-bit nibbles of each byte (`((m >> 4) | ((m & 0xF) << 4))`). "
        f"If `r` is even (`r % 2 == 0`), simultaneously replace `M[i]` with `M[i] ^ rotr8(M[(i + 1) % 8], {fold_rot})`, where `rotr8(x, k) = ((x >> k) | (x << (8 - k))) & 0xFF`.\n"
        f"4. Pack `M[0..7]` into 64-bit unsigned `packed`, update `state = rotl64(packed, {rot_r}) ^ rotl64(key, (r * 7) % 64)`, "
        f"accumulate `acc = (acc ^ rotl64(state, (r * 11 + {acc_rot}) % 64)) & 0xFFFFFFFFFFFFFFFF`, "
        f"and evolve `key = (rotl64(key, {key_rot}) ^ acc ^ state) & 0xFFFFFFFFFFFFFFFF`.\n"
        "Return the final 64-bit unsigned `(state ^ acc ^ key) & 0xFFFFFFFFFFFFFFFF`."
    )
    return sst.SleepScaleTask(
        task_id=task_id,
        split_id=split_id,
        family="rs33_t3_bitpack_keysched",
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
            "rs33_t3_bitpack_keysched",
            {"r": rounds, "p": poly, "mc": mul_c, "xs": xor_salt, "ls": lane_step, "sd": shift_d, "rr": rot_r, "b": bias, "ar": acc_rot, "fc": feistel_c, "fr": feistel_rot, "f8": fold_rot, "cm": chk_mul, "kr": key_rot},
        ),
    )


def _gen_t3_parity_heat_dijkstra(rng: random.Random, task_id: str, split_id: str, tier: int) -> sst.SleepScaleTask:
    mod_k = rng.randint(3, 5)
    rem_a = rng.randint(0, mod_k - 1)
    rem_b = (rem_a + rng.randint(1, mod_k - 1)) % mod_k
    edge_bias = rng.randint(5, 25)
    w_mult = rng.randint(2, 6)
    rem_pen = rng.randint(2, 12)
    start_fee = rng.randint(0, 30)
    hot_thresh = rng.randint(7, 11)
    heat_pen = rng.randint(4, 15)
    cool_disc = rng.randint(3, 12)
    end_heat_pen = rng.randint(6, 22)
    fn_name = "solve_parity_shortest_path"
    ref_code = f"""import heapq

def {fn_name}(n: int, edges: list[tuple[int, int, int]]) -> int:
    if n <= 0:
        return -1
    adj = [[] for _ in range(n)]
    for u, v, w in edges:
        adj[u].append((v, w))
    INF = 10**18
    dist = [[[INF, INF, INF] for _ in range({mod_k})] for _ in range(n)]
    dist[0][0][0] = {start_fee}
    pq = [({start_fee}, 0, 0, 0)]
    while pq:
        d, u, r, c = heapq.heappop(pq)
        if d > dist[u][r][c]:
            continue
        nr = (r + 1) % {mod_k}
        step_pen = r * {rem_pen} + c * {heat_pen}
        for v, w in adj[u]:
            if w >= {hot_thresh}:
                if c == 2:
                    continue
                nc = c + 1
                cost = w * {w_mult} + {edge_bias} + step_pen
            else:
                nc = max(0, c - 1)
                base = w * {w_mult} + {edge_bias} + step_pen
                cost = max(1, base - {cool_disc}) if c > 0 else base
            nd = d + cost
            if nd < dist[v][nr][nc]:
                dist[v][nr][nc] = nd
                heapq.heappush(pq, (nd, v, nr, nc))
    ans = INF
    for rem in ({rem_a}, {rem_b}):
        for c in (0, 1):
            if dist[n - 1][rem][c] < INF:
                cand = dist[n - 1][rem][c] + c * {end_heat_pen}
                if cand < ans:
                    ans = cand
    return -1 if ans >= INF else ans
"""
    ns: dict[str, Any] = {}
    exec(ref_code, ns, ns)
    ref_fn = ns[fn_name]
    for _attempt in range(256):
        cases = []
        for _ in range(6):
            n = rng.randint(6, 12)
            edges = []
            for u in range(n):
                for _e in range(rng.randint(2, 3)):
                    v = rng.randint(0, n - 1)
                    if v != u:
                        edges.append((u, v, rng.randint(1, 15)))
            cases.append(((n, edges), ref_fn(n, edges)))
        if any(y != -1 for _, y in cases):
            break
    else:
        raise RuntimeError(f"Failed to sample reachable cases for {task_id}")
    spec = (
        f"Given a directed graph on `n` vertices `0..n-1` with weighted edges `(u, v, w)`, "
        f"you start at node `0` with entry fee `{start_fee}` and heat level `c = 0` (`c in {{0, 1, 2}}`). "
        f"When departing a vertex after `t` prior edges (`r = t % {mod_k}`) at heat level `c`, let `base = w * {w_mult} + {edge_bias} + r * {rem_pen} + c * {heat_pen}`:\n"
        f"- If `w >= {hot_thresh}` (a heavy edge): traversal is FORBIDDEN when `c == 2`; otherwise the edge costs `base` and your new heat level is `nc = c + 1`.\n"
        f"- If `w < {hot_thresh}` (a light edge): your new heat level cools to `nc = max(0, c - 1)`, and the edge costs `max(1, base - {cool_disc})` if `c > 0`, else `base`.\n"
        f"Find the minimum total cost of a walk from `0` to `n-1` whose total number of traversed edges is congruent to `{rem_a}` OR `{rem_b} (mod {mod_k})` "
        f"AND finishes with heat level `c <= 1`, adding a terminal heat surcharge of `c * {end_heat_pen}`. Return `-1` if unreachable."
    )
    return sst.SleepScaleTask(
        task_id=task_id,
        split_id=split_id,
        family="rs33_t3_parity_heat_dijkstra",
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
            "rs33_t3_parity_heat_dijkstra",
            {"k": mod_k, "ra": rem_a, "rb": rem_b, "eb": edge_bias, "wm": w_mult, "rp": rem_pen, "sf": start_fee, "ht": hot_thresh, "hp": heat_pen, "cd": cool_disc, "ep": end_heat_pen},
        ),
    )


def _gen_t3_sliding_triphase_pos(rng: random.Random, task_id: str, split_id: str, tier: int) -> sst.SleepScaleTask:
    # Restrict mod_m to ODD values so Condition 3 (sum(x + elem_bias) % mod_m == target)
    # and Condition 4 (odd_count % 2 == req_odd_par) are never parity-contradictory.
    mod_m = rng.randrange(5, 30, 2)
    target = rng.randint(0, mod_m - 1)
    min_len = rng.randint(4, 8)
    max_len = rng.randint(400, 1200)
    elem_bias = rng.randint(-12, 20)
    req_odd_par = rng.randint(0, 1)
    req_pos_par = rng.randint(0, 1)
    len_w = rng.randint(3, 15)
    w0 = rng.randint(1, 5)
    w1 = rng.randint(-5, -1)
    w2 = rng.randint(2, 6)
    ban_mod = rng.randint(17, 29)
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
    pref_pos = [0] * (n + 1)
    pref_w = [[0] * (n + 1) for _ in range(3)]
    for i, x in enumerate(nums):
        pref_m[i + 1] = (pref_m[i] + x + {elem_bias}) % {mod_m}
        pref_o[i + 1] = pref_o[i] ^ (x & 1)
        pref_pos[i + 1] = pref_pos[i] ^ (1 if x > 0 else 0)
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
        k_add = (pref_m[l_add], pref_o[l_add], pref_pos[l_add], p_l)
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
        need_pos = pref_pos[r] ^ {req_pos_par}
        min_l = max(seg_start, r - {max_len})
        for p_need in range(3):
            dq = buckets.get((need_m, need_o, need_pos, p_need))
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
    for _attempt in range(256):
        cases = []
        for ci in range(6):
            n = 5000 if ci == 5 else rng.randint(max(16, min_len + 8), 36)
            nums = [rng.randint(-20, 30) for _ in range(n)]
            cases.append(((nums,), ref_fn(nums)))
        if any(y != -1 for _, y in cases):
            break
    else:
        raise RuntimeError(f"Failed to sample satisfiable sliding cases for {task_id}")
    spec = (
        f"Given an integer array `nums` (up to length `5000` with window up to `{max_len}`, so an `O(n)` solution is strictly required), "
        f"consider all contiguous subarrays `S = nums[l:r]` satisfying ALL FIVE conditions:\n"
        f"1. `{min_len} <= len(S) <= {max_len}`.\n"
        f"2. `S` contains NO forbidden barrier element `x` with `x % {ban_mod} == {ban_rem}` (Python modulo in `0..{ban_mod - 1}`).\n"
        f"3. `sum(x + {elem_bias} for x in S) % {mod_m} == {target}` (Python modulo in `0..{mod_m - 1}`).\n"
        f"4. The count of odd integers (`x & 1 == 1`) in `S` has parity `count % 2 == {req_odd_par}`.\n"
        f"5. The count of strictly positive integers (`x > 0`) in `S` has parity `pos_count % 2 == {req_pos_par}`.\n"
        f"Score each valid subarray `S` using 3-phase cyclic weights `W = ({w0}, {w1}, {w2})` by "
        f"`len(S) * {len_w} + sum(S[j] * W[j % 3] for j in range(len(S)))`. "
        "Return the MAXIMUM score over all valid subarrays `S`, or `-1` if no valid subarray exists."
    )
    return sst.SleepScaleTask(
        task_id=task_id,
        split_id=split_id,
        family="rs33_t3_sliding_triphase_pos",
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
            "rs33_t3_sliding_triphase_pos",
            {"m": mod_m, "t": target, "ml": min_len, "xl": max_len, "eb": elem_bias, "op": req_odd_par, "rp": req_pos_par, "lw": len_w, "w": (w0, w1, w2), "bm": ban_mod, "br": ban_rem},
        ),
    )


def _gen_t3_dp_quad_triphase(rng: random.Random, task_id: str, split_id: str, tier: int) -> sst.SleepScaleTask:
    max_run = rng.randint(2, 5)
    skip_pen = rng.randint(2, 26)
    pick_bias = rng.randint(-10, 18)
    run_bonus = rng.randint(1, 10)
    quad_b = rng.randint(1, 5)
    b0 = rng.randint(-8, 12)
    b1 = rng.randint(-8, 12)
    b2 = rng.randint(-8, 12)
    end_b = rng.randint(2, 15)
    fn_name = "solve_dp_forbid_run"
    ref_code = f"""def {fn_name}(nums: list[int]) -> int:
    if not nums:
        return 0
    NEG = -10**18
    dp = [NEG] * ({max_run} + 1)
    dp[0] = 0
    B = ({b0}, {b1}, {b2})
    for i, x in enumerate(nums):
        ndp = [NEG] * ({max_run} + 1)
        ndp[0] = max(dp) - {skip_pen}
        pos_b = B[i % 3]
        for r in range(1, {max_run} + 1):
            if dp[r - 1] > NEG // 2:
                ndp[r] = dp[r - 1] + x + {pick_bias} + pos_b + (r - 1) * {run_bonus} + (r - 1) * (r - 1) * {quad_b}
        dp = ndp
    return max(dp[r] + r * {end_b} for r in range({max_run} + 1) if dp[r] > NEG // 2)
"""
    ns: dict[str, Any] = {}
    exec(ref_code, ns, ns)
    ref_fn = ns[fn_name]
    for _attempt in range(256):
        cases = [(([rng.randint(-12, 20) for _ in range(rng.randint(8, 20))],), None) for _ in range(6)]
        cases = [(inp, ref_fn(*inp)) for inp, _ in cases]
        if any(y != 0 for _, y in cases):
            break
    else:
        raise RuntimeError(f"Failed to sample non-zero DP cases for {task_id}")
    spec = (
        f"Given an integer array `nums` (0-indexed), decide for each element `nums[i]` whether to pick or skip it. "
        f"You may never pick more than `{max_run}` consecutive elements. "
        f"Picking `nums[i]` as the `r`-th consecutive element (`1 <= r <= {max_run}`) adds "
        f"`nums[i] + {pick_bias} + ({b0}, {b1}, {b2})[i % 3] + (r - 1) * {run_bonus} + (r - 1) ** 2 * {quad_b}`. "
        f"Each skipped element incurs a penalty of `-{skip_pen}`. "
        f"At the end of the array, if your final streak length is `r`, add a terminal bonus `r * {end_b}`. "
        "Return the maximum total score (`0` if `nums` is empty)."
    )
    return sst.SleepScaleTask(
        task_id=task_id,
        split_id=split_id,
        family="rs33_t3_dp_quad_triphase",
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
            "rs33_t3_dp_quad_triphase",
            {"mr": max_run, "sp": skip_pen, "pb": pick_bias, "rb": run_bonus, "qb": quad_b, "b": (b0, b1, b2), "eb": end_b},
        ),
    )


RS33_TIER3_BUILDERS: dict[str, Callable[[random.Random, str, str, int], sst.SleepScaleTask]] = {
    "rs33_t3_bitpack_keysched": _gen_t3_bitpack_keysched,
    "rs33_t3_parity_heat_dijkstra": _gen_t3_parity_heat_dijkstra,
    "rs33_t3_sliding_triphase_pos": _gen_t3_sliding_triphase_pos,
    "rs33_t3_dp_quad_triphase": _gen_t3_dp_quad_triphase,
}

RS33_ALL_BUILDERS: dict[str, Callable[[random.Random, str, str, int], sst.SleepScaleTask]] = {
    **t4.RS4_ALL_BUILDERS,
    **RS33_TIER3_BUILDERS,
    **t4_tier.RS69_TIER4_BUILDERS,
}

TARGET_TIER_FAMILIES: dict[str, tuple[tuple[str, ...], int]] = {
    "t3": (RS33_TIER3_FAMILIES, 3),
    "t4": (t4_tier.RS69_TIER4_FAMILIES, 4),
}


def _build_split_g3(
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
        gen = RS33_ALL_BUILDERS[fam]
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
class RoutedSkillG3Corpus:
    dev_search_g3: tuple[sst.SleepScaleTask, ...]
    dev_cluster_gate_g3: tuple[sst.SleepScaleTask, ...]
    eval_tier3: tuple[sst.SleepScaleTask, ...]
    eval_tier2: tuple[sst.SleepScaleTask, ...]
    eval_tier1: tuple[sst.SleepScaleTask, ...]
    eval_ood_16: tuple[sst.SleepScaleTask, ...]
    oof_chat_64: tuple[sst.ChatAnchorTask, ...]
    ret_coding_48: tuple[sst.SleepScaleTask, ...]
    prior_eval_excluded_count: int

    @property
    def eval_confirm_all(self) -> tuple[sst.SleepScaleTask, ...]:
        return self.eval_tier3 + self.eval_tier2 + self.eval_tier1 + self.eval_ood_16


def build_routed_skill_g3_corpus(
    base_seed: int = 2027020100,
    prior_manifests: Sequence[Path] = (),
    tier2_families: Sequence[str] = t4.RS7_TIER2_FAMILIES,
    tier3_families: Sequence[str] | None = None,
    target_tier: str = "t3",
    g3_per_family: int = 12,
    cg3_per_family: int = 4,
    eval_t3_per_family: int = 8,
    eval_t2_per_family: int = 3,
    eval_t1_per_family: int = 3,
) -> RoutedSkillG3Corpus:
    """Build 100% disjoint Stage-C (`G2 -> G3`) splits excluding all prior EVALs (`target_tier` in `{'t3', 't4'}`)."""
    if target_tier not in TARGET_TIER_FAMILIES:
        raise ValueError(f"Unsupported target_tier={target_tier!r}; expected one of {sorted(TARGET_TIER_FAMILIES)}")
    default_fams, target_tier_num = TARGET_TIER_FAMILIES[target_tier]
    active_target_fams = tuple(tier3_families) if tier3_families is not None else default_fams

    rng = random.Random(base_seed)
    excluded_fps: set[str] = set()
    for mp in prior_manifests:
        p = Path(mp)
        if p.exists():
            excluded_fps |= t2.load_v1_eval_fingerprints(p)
    seen_fps: set[str] = set(excluded_fps)

    dev_search_g3 = _build_split_g3(
        rng=rng,
        families=active_target_fams,
        per_family=int(g3_per_family),
        split_id="dev_search_g3",
        tier=target_tier_num,
        seen_fps=seen_fps,
    )
    dev_cluster_gate_g3 = _build_split_g3(
        rng=rng,
        families=active_target_fams,
        per_family=int(cg3_per_family),
        split_id="dev_cgate_g3",
        tier=target_tier_num,
        seen_fps=seen_fps,
    )
    eval_tier3 = _build_split_g3(
        rng=rng,
        families=active_target_fams,
        per_family=int(eval_t3_per_family),
        split_id="eval_tier3",
        tier=target_tier_num,
        seen_fps=seen_fps,
    )
    eval_tier2 = _build_split_g3(rng=rng, families=tier2_families, per_family=int(eval_t2_per_family), split_id="eval_tier2", tier=2, seen_fps=seen_fps)
    eval_tier1 = _build_split_g3(rng=rng, families=t4.RS4_TIER1_FAMILIES, per_family=int(eval_t1_per_family), split_id="eval_tier1", tier=1, seen_fps=seen_fps)
    eval_ood_16 = _build_split_g3(rng=rng, families=t4.RS4_EVAL_OOD_FAMILIES, per_family=8, split_id="eval_ood_16", tier=2, seen_fps=seen_fps)
    oof_chat_64 = tuple(sst.build_oof_chat_64(seed=base_seed + 91))
    ret_coding_48 = tuple(sst.build_ret_coding_48(seen_fps=seen_fps, seed=base_seed + 92))

    return RoutedSkillG3Corpus(
        dev_search_g3=dev_search_g3,
        dev_cluster_gate_g3=dev_cluster_gate_g3,
        eval_tier3=eval_tier3,
        eval_tier2=eval_tier2,
        eval_tier1=eval_tier1,
        eval_ood_16=eval_ood_16,
        oof_chat_64=oof_chat_64,
        ret_coding_48=ret_coding_48,
        prior_eval_excluded_count=len(excluded_fps),
    )


__all__ = [
    "RS33_TIER3_FAMILIES",
    "RS33_TIER3_BUILDERS",
    "RS33_ALL_BUILDERS",
    "RoutedSkillG3Corpus",
    "build_routed_skill_g3_corpus",
]

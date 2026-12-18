"""Sprint 69 Frontier Tier-4 Difficulty-Ladder Tasks for `Qwen4-RoutedSkill-RSI` (`--ladder t3_to_t4`).

Each Tier-4 family extends its paired Tier-3 algorithm (`routed_skill_g3_tasks.py`) while preserving
the EXACT function name, signature, core data structure, and `K = 4` zero-label router cluster
(`100%` cluster alignment verified against `Router_1` fitted on `RS33_TIER3_FAMILIES`, `0%` rule-kill):
  Cluster 0: `rs33_t3_bitpack_keysched`      -> `rs69_t4_bitpack_sbox_cbc`
  Cluster 1: `rs33_t3_parity_heat_dijkstra`  -> `rs69_t4_parity_heat_cooldown`
  Cluster 2: `rs33_t3_sliding_triphase_pos`  -> `rs69_t4_sliding_quadphase_budget`
  Cluster 3: `rs33_t3_dp_quad_triphase`      -> `rs69_t4_dp_mod_skip_quad`

Calibrated specifically so `Qwen/Qwen4-35B-A3B-FP8` `G0_raw` sits strictly in the low `[5%, 25%]`
Turn-0 band and cannot saturate 3-turn repair without `G1` Tier-3 consolidation.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path
from typing import Any, Callable

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import sleep_scale_tasks as sst  # noqa: E402

RS69_TIER4_FAMILIES: tuple[str, ...] = (
    "rs69_t4_bitpack_sbox_cbc",
    "rs69_t4_parity_heat_cooldown",
    "rs69_t4_sliding_quadphase_budget",
    "rs69_t4_dp_mod_skip_quad",
)


def _gen_t4_bitpack_sbox_cbc(rng: random.Random, task_id: str, split_id: str, tier: int) -> sst.SleepScaleTask:
    rounds = rng.randint(5, 7)
    poly_e = rng.choice([0x11B, 0x11D])
    poly_o = rng.choice([0x12B, 0x14D])
    mul_c = (rng.randint(5, 29) | 1) & 0xFF
    xor_salt = rng.randint(1, 255)
    lane_step = rng.randint(5, 31)
    cbc_rot = rng.randint(1, 7)
    iv_seed = rng.randint(17, 241)
    rot_r = rng.randint(5, 59)
    bias = rng.randint(3, 19)
    acc_rot = rng.randint(7, 55)
    feistel_c = rng.randint(19, 251) | 1
    feistel_rot = rng.randint(3, 29)
    fold_rot = rng.randint(1, 7)
    chk_mul = rng.randint(3, 17) | 1
    key_rot = rng.randint(5, 57)
    fn_name = "solve_bv64_bitpack_merge_lanes"
    ref_code = f"""def {fn_name}(a: int, b: int) -> int:
    MASK = 0xFFFFFFFFFFFFFFFF
    M32 = 0xFFFFFFFF
    def gf256_mul(x: int, y: int, p: int) -> int:
        res = 0
        for _ in range(8):
            if y & 1:
                res ^= x
            hi = x & 0x80
            x = (x << 1) & 0xFF
            if hi:
                x ^= (p & 0xFF)
            y >>= 1
        return res
    def rotl64(x: int, r: int) -> int:
        r &= 63
        return x & MASK if r == 0 else ((x << r) | (x >> (64 - r))) & MASK
    def rotl32(x: int, r: int) -> int:
        r &= 31
        return x & M32 if r == 0 else ((x << r) | (x >> (32 - r))) & M32
    def rotr8(x: int, k: int) -> int:
        return ((x >> k) | (x << (8 - k))) & 0xFF
    def bitrev8(x: int) -> int:
        y = 0
        for _ in range(8):
            y = (y << 1) | (x & 1)
            x >>= 1
        return y
    state = (a ^ b) & MASK
    key = b & MASK
    acc = (a + b) & MASK
    for r in range({rounds}):
        lo = state & M32
        hi = (state >> 32) & M32
        f_mix = rotl32(hi ^ (((r + 1) * {feistel_c}) & M32), {feistel_rot})
        state = ((hi << 32) | ((lo ^ f_mix) & M32)) & MASK
        lanes = [(state >> (8 * i)) & 0xFF for i in range(8)]
        sub = []
        for i in range(8):
            p = {poly_o} if ((lanes[i] ^ r) & 1) else {poly_e}
            sq = gf256_mul(lanes[i], lanes[i], p)
            sub.append(gf256_mul(sq, {mul_c}, p) ^ (({xor_salt} + i * {lane_step} + r * 23) & 0xFF))
        chk = (sum(sub) ^ (state.bit_count() * {chk_mul} + r * 3)) & 0xFF
        cbc = [0] * 8
        prev = ({iv_seed} ^ (r * 37) ^ (key & 0xFF)) & 0xFF
        for i in range(8):
            prev = ((sub[i] ^ rotr8(prev, {cbc_rot})) + ((chk >> (i & 3)) & 0xF) * {bias}) & 0xFF
            cbc[i] = prev
        mode = r % 3
        if mode == 0:
            mixed = [bitrev8(m) for m in cbc]
        elif mode == 1:
            mixed = [((m >> 4) | ((m & 0xF) << 4)) for m in reversed(cbc)]
        else:
            mixed = [(cbc[i] ^ rotr8(cbc[(i + 1) % 8], {fold_rot})) & 0xFF for i in range(8)]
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
        f"Given 64-bit unsigned integers `a` and `b`, initialize `state = (a ^ b) & 0xFFFFFFFFFFFFFFFF`, "
        f"`key = b & 0xFFFFFFFFFFFFFFFF`, `acc = (a + b) & 0xFFFFFFFFFFFFFFFF`, "
        f"and run `{rounds}` rounds (`r = 0 .. {rounds - 1}`) of the following 8-lane (byte `i` at bits `8*i .. 8*i+7`) transform:\n"
        f"1. Apply a 32-bit Feistel cross-half mix to `state`: let `lo = state & 0xFFFFFFFF`, `hi = (state >> 32) & 0xFFFFFFFF`, "
        f"`f_mix = rotl32(hi ^ (((r + 1) * {feistel_c}) & 0xFFFFFFFF), {feistel_rot})`, and set `state = ((hi << 32) | ((lo ^ f_mix) & 0xFFFFFFFF)) & 0xFFFFFFFFFFFFFFFF`.\n"
        f"2. Extract 8 bytes `L[i] = (state >> (8*i)) & 0xFF`. For each lane `i`, choose reduction polynomial "
        f"`p = 0x{poly_o:x}` if `((L[i] ^ r) & 1) == 1` else `0x{poly_e:x}`, square `sq = gf256_mul(L[i], L[i], p)`, "
        f"and set `S[i] = gf256_mul(sq, {mul_c}, p) ^ (({xor_salt} + i * {lane_step} + r * 23) & 0xFF)`.\n"
        f"3. Compute `chk = (sum(S) ^ (state.bit_count() * {chk_mul} + r * 3)) & 0xFF` (using `state` after step 1). "
        f"Run sequential CBC lane chaining with initial `prev = ({iv_seed} ^ (r * 37) ^ (key & 0xFF)) & 0xFF`: for `i = 0..7` in order, "
        f"set `prev = ((S[i] ^ rotr8(prev, {cbc_rot})) + ((chk >> (i & 3)) & 0xF) * {bias}) & 0xFF` and `C[i] = prev`.\n"
        f"4. Permute `C` according to `r % 3`: "
        f"if `r % 3 == 0`, reverse the 8 bits of each byte `M[i] = bitrev8(C[i])`; "
        f"if `r % 3 == 1`, reverse the 8-byte list `C` and swap upper/lower 4-bit nibbles `((m >> 4) | ((m & 0xF) << 4))`; "
        f"if `r % 3 == 2`, simultaneously set `M[i] = (C[i] ^ rotr8(C[(i + 1) % 8], {fold_rot})) & 0xFF`.\n"
        f"5. Pack `M[0..7]` into 64-bit unsigned `packed`, update `state = rotl64(packed, {rot_r}) ^ rotl64(key, (r * 7) % 64)`, "
        f"accumulate `acc = (acc ^ rotl64(state, (r * 11 + {acc_rot}) % 64)) & 0xFFFFFFFFFFFFFFFF`, "
        f"and evolve `key = (rotl64(key, {key_rot}) ^ acc ^ state) & 0xFFFFFFFFFFFFFFFF`.\n"
        "Return the final 64-bit unsigned `(state ^ acc ^ key) & 0xFFFFFFFFFFFFFFFF`."
    )
    return sst.SleepScaleTask(
        task_id=task_id,
        split_id=split_id,
        family="rs69_t4_bitpack_sbox_cbc",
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
            "rs69_t4_bitpack_sbox_cbc",
            {"r": rounds, "pe": poly_e, "po": poly_o, "mc": mul_c, "xs": xor_salt, "ls": lane_step, "cr": cbc_rot, "iv": iv_seed, "rr": rot_r, "b": bias, "ar": acc_rot, "fc": feistel_c, "fr": feistel_rot, "f8": fold_rot, "cm": chk_mul, "kr": key_rot},
        ),
    )


def _gen_t4_parity_heat_cooldown(rng: random.Random, task_id: str, split_id: str, tier: int) -> sst.SleepScaleTask:
    mod_k = rng.randint(4, 6)
    rem_a = rng.randint(0, mod_k - 1)
    rem_b = (rem_a + rng.randint(1, mod_k - 1)) % mod_k
    ban_rem_step = rng.randint(0, mod_k - 1)
    edge_bias = rng.randint(6, 22)
    w_mult = rng.randint(2, 6)
    rem_pen = rng.randint(2, 11)
    start_fee = rng.randint(2, 28)
    cool_thresh = rng.randint(3, 5)
    hot_thresh = rng.randint(8, 10)
    turbo_thresh = rng.randint(12, 14)
    heat_pen = rng.randint(5, 16)
    cd_pen = rng.randint(4, 14)
    cool_disc = rng.randint(3, 12)
    phase_surge = rng.randint(7, 21)
    end_heat_pen = rng.randint(8, 24)
    fn_name = "solve_parity_shortest_path"
    ref_code = f"""import heapq

def {fn_name}(n: int, edges: list[tuple[int, int, int]]) -> int:
    if n <= 0:
        return -1
    adj = [[] for _ in range(n)]
    for u, v, w in edges:
        adj[u].append((v, w))
    INF = 10**18
    dist = [[[[INF] * 3 for _ in range(3)] for _ in range({mod_k})] for _ in range(n)]
    dist[0][0][0][0] = {start_fee}
    pq = [({start_fee}, 0, 0, 0, 0)]
    while pq:
        d, u, r, c, cd = heapq.heappop(pq)
        if d > dist[u][r][c][cd]:
            continue
        nr = (r + 1) % {mod_k}
        step_pen = r * {rem_pen} + c * {heat_pen} + cd * {cd_pen}
        if r == {ban_rem_step} and c == 1:
            step_pen += {phase_surge}
        for v, w in adj[u]:
            base = w * {w_mult} + {edge_bias} + step_pen
            if w >= {hot_thresh}:
                if c == 2 or cd == 2:
                    continue
                nc = c + 1
                ncd = 2 if w >= {turbo_thresh} else max(0, cd - 1)
                cost = base
            elif w <= {cool_thresh}:
                nc = 0
                ncd = max(0, cd - 1)
                cost = max(1, base - {cool_disc}) if c > 0 else base
            else:
                nc = max(0, c - 1)
                ncd = max(0, cd - 1)
                cost = base
            nd = d + cost
            if nd < dist[v][nr][nc][ncd]:
                dist[v][nr][nc][ncd] = nd
                heapq.heappush(pq, (nd, v, nr, nc, ncd))
    ans = INF
    for rem in ({rem_a}, {rem_b}):
        for c in (0, 1):
            if dist[n - 1][rem][c][0] < INF:
                cand = dist[n - 1][rem][c][0] + c * {end_heat_pen}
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
            n = rng.randint(7, 13)
            edges = []
            for u in range(n):
                for _e in range(rng.randint(2, 4)):
                    v = rng.randint(0, n - 1)
                    if v != u:
                        edges.append((u, v, rng.randint(1, 16)))
            cases.append(((n, edges), ref_fn(n, edges)))
        if sum(1 for _, y in cases if y != -1) >= 4:
            break
    else:
        raise RuntimeError(f"Failed to sample reachable T4 cases for {task_id}")
    spec = (
        f"Given a directed graph on `n` vertices `0..n-1` with weighted edges `(u, v, w)`, "
        f"you start at node `0` with entry fee `{start_fee}`, heat `c = 0` (`c in {{0, 1, 2}}`), and turbo-cooldown `cd = 0` (`cd in {{0, 1, 2}}`). "
        f"When departing a vertex after `t` prior edges (`r = t % {mod_k}`) at state `(c, cd)`, let "
        f"`step_pen = r * {rem_pen} + c * {heat_pen} + cd * {cd_pen} + ({phase_surge} if (r == {ban_rem_step} and c == 1) else 0)` and `base = w * {w_mult} + {edge_bias} + step_pen`:\n"
        f"- Heavy edge (`w >= {hot_thresh}`): FORBIDDEN if `c == 2` OR `cd == 2`; otherwise cost is `base`, `nc = c + 1`, and `ncd = 2` if `w >= {turbo_thresh}` else `max(0, cd - 1)`.\n"
        f"- Deep-cool edge (`w <= {cool_thresh}`): resets `nc = 0`, `ncd = max(0, cd - 1)`, and costs `max(1, base - {cool_disc})` if `c > 0`, else `base`.\n"
        f"- Medium edge (`{cool_thresh} < w < {hot_thresh}`): `nc = max(0, c - 1)`, `ncd = max(0, cd - 1)`, and costs `base`.\n"
        f"Find the minimum total cost of a walk from `0` to `n-1` whose total edge count is congruent to `{rem_a}` OR `{rem_b} (mod {mod_k})`, "
        f"finishes with `c <= 1` AND `cd == 0`, adding terminal surcharge `c * {end_heat_pen}`. Return `-1` if unreachable."
    )
    return sst.SleepScaleTask(
        task_id=task_id,
        split_id=split_id,
        family="rs69_t4_parity_heat_cooldown",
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
            "rs69_t4_parity_heat_cooldown",
            {"k": mod_k, "ra": rem_a, "rb": rem_b, "br": ban_rem_step, "eb": edge_bias, "wm": w_mult, "rp": rem_pen, "sf": start_fee, "ct": cool_thresh, "ht": hot_thresh, "tt": turbo_thresh, "hp": heat_pen, "cp": cd_pen, "cd": cool_disc, "ps": phase_surge, "ep": end_heat_pen},
        ),
    )


def _gen_t4_sliding_quadphase_budget(rng: random.Random, task_id: str, split_id: str, tier: int) -> sst.SleepScaleTask:
    # Odd mod_m not divisible by 3 avoids algebraic contradictions with odd/m3 parities.
    mod_m = rng.choice([5, 7, 11, 13, 17, 19, 23, 25])
    target = rng.randint(0, mod_m - 1)
    min_len = rng.randint(5, 9)
    max_len = rng.randint(400, 1200)
    elem_bias = rng.randint(-12, 20)
    req_odd_par = rng.randint(0, 1)
    req_pos_par = rng.randint(0, 1)
    req_m3_par = rng.randint(0, 1)
    len_w = rng.randint(3, 14)
    even_len_bonus = rng.randint(7, 29)
    w0 = rng.randint(2, 6)
    w1 = rng.randint(-5, -1)
    w2 = rng.randint(1, 5)
    w3 = rng.randint(-4, -1)
    ban_mod = rng.randint(19, 31)
    ban_rem_a = rng.randint(0, ban_mod - 1)
    ban_rem_b = (ban_rem_a + rng.randint(1, ban_mod - 1)) % ban_mod
    fn_name = "solve_sliding_subarray_mod"
    ref_code = f"""from collections import deque

def {fn_name}(nums: list[int]) -> int:
    n = len(nums)
    if n < {min_len}:
        return -1
    W = ({w0}, {w1}, {w2}, {w3})
    pref_m = [0] * (n + 1)
    pref_o = [0] * (n + 1)
    pref_pos = [0] * (n + 1)
    pref_m3 = [0] * (n + 1)
    pref_w = [[0] * (n + 1) for _ in range(4)]
    for i, x in enumerate(nums):
        pref_m[i + 1] = (pref_m[i] + x + {elem_bias}) % {mod_m}
        pref_o[i + 1] = pref_o[i] ^ (x & 1)
        pref_pos[i + 1] = pref_pos[i] ^ (1 if x > 0 else 0)
        pref_m3[i + 1] = pref_m3[i] ^ (1 if x % 3 == 0 else 0)
        for p in range(4):
            pref_w[p][i + 1] = pref_w[p][i] + x * W[(i - p) % 4]
    buckets = {{}}
    NEG = -10**18
    best = NEG
    seg_start = 0
    for r in range(1, n + 1):
        rm = nums[r - 1] % {ban_mod}
        if rm == {ban_rem_a} or rm == {ban_rem_b}:
            buckets.clear()
            seg_start = r
            continue
        if r - seg_start < {min_len}:
            continue
        l_add = r - {min_len}
        p_l = l_add & 3
        k_add = (pref_m[l_add], pref_o[l_add], pref_pos[l_add], pref_m3[l_add], p_l)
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
        need_m3 = pref_m3[r] ^ {req_m3_par}
        min_l = max(seg_start, r - {max_len})
        r_par = r & 1
        for p_need in range(4):
            dq = buckets.get((need_m, need_o, need_pos, need_m3, p_need))
            if not dq:
                continue
            while dq and dq[0][0] < min_l:
                dq.popleft()
            if dq:
                bonus = {even_len_bonus} if ((r_par ^ (p_need & 1)) == 0) else 0
                cand = r * {len_w} + pref_w[p_need][r] + dq[0][1] + bonus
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
            n = 5000 if ci == 5 else rng.randint(max(24, min_len + 14), 56)
            nums = [rng.randint(-20, 30) for _ in range(n)]
            cases.append(((nums,), ref_fn(nums)))
        if sum(1 for _, y in cases if y != -1) >= 4:
            break
    else:
        raise RuntimeError(f"Failed to sample satisfiable T4 sliding cases for {task_id}")
    spec = (
        f"Given an integer array `nums` (up to length `5000` with window up to `{max_len}`, so an `O(n)` solution is strictly required), "
        f"consider all contiguous subarrays `S = nums[l:r]` satisfying ALL SIX conditions:\n"
        f"1. `{min_len} <= len(S) <= {max_len}`.\n"
        f"2. `S` contains NO forbidden barrier element `x` with `x % {ban_mod} in {{{ban_rem_a}, {ban_rem_b}}}` (Python modulo).\n"
        f"3. `sum(x + {elem_bias} for x in S) % {mod_m} == {target}` (Python modulo in `0..{mod_m - 1}`).\n"
        f"4. The count of odd integers (`x & 1 == 1`) in `S` has parity `odd_count % 2 == {req_odd_par}`.\n"
        f"5. The count of strictly positive integers (`x > 0`) in `S` has parity `pos_count % 2 == {req_pos_par}`.\n"
        f"6. The count of multiples of 3 (`x % 3 == 0`) in `S` has parity `m3_count % 2 == {req_m3_par}`.\n"
        f"Score each valid subarray `S` using 4-phase cyclic weights `W = ({w0}, {w1}, {w2}, {w3})` by "
        f"`len(S) * {len_w} + sum(S[j] * W[j % 4] for j in range(len(S))) + ({even_len_bonus} if len(S) % 2 == 0 else 0)`. "
        "Return the MAXIMUM score over all valid subarrays `S`, or `-1` if no valid subarray exists."
    )
    return sst.SleepScaleTask(
        task_id=task_id,
        split_id=split_id,
        family="rs69_t4_sliding_quadphase_budget",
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
            "rs69_t4_sliding_quadphase_budget",
            {"m": mod_m, "t": target, "ml": min_len, "xl": max_len, "eb": elem_bias, "op": req_odd_par, "rp": req_pos_par, "m3": req_m3_par, "lw": len_w, "elb": even_len_bonus, "w": (w0, w1, w2, w3), "bm": ban_mod, "ba": ban_rem_a, "bb": ban_rem_b},
        ),
    )


def _gen_t4_dp_mod_skip_quad(rng: random.Random, task_id: str, split_id: str, tier: int) -> sst.SleepScaleTask:
    max_run = rng.randint(2, 4)
    mod_p = rng.choice([3, 4])
    req_m = rng.randint(0, mod_p - 1)
    skip_pen = rng.randint(3, 18)
    consec_skip_extra = rng.randint(4, 16)
    pick_bias = rng.randint(-8, 16)
    run_bonus = rng.randint(2, 10)
    quad_b = rng.randint(1, 5)
    b0 = rng.randint(-8, 12)
    b1 = rng.randint(-8, 12)
    b2 = rng.randint(-8, 12)
    b3 = rng.randint(-8, 12)
    mod_hit_bonus = rng.randint(5, 19)
    end_b = rng.randint(2, 14)
    fn_name = "solve_dp_forbid_run"
    ref_code = f"""def {fn_name}(nums: list[int]) -> int:
    if not nums:
        return 0
    NEG = -10**18
    # State: r in 0..max_run (consecutive picks), sk in 0..1 (1 iff previous element was skipped), m in 0..mod_p-1 (total picks % mod_p)
    dp = [[[NEG] * {mod_p} for _ in range(2)] for _ in range({max_run} + 1)]
    dp[0][0][0] = 0
    B = ({b0}, {b1}, {b2}, {b3})
    for i, x in enumerate(nums):
        ndp = [[[NEG] * {mod_p} for _ in range(2)] for _ in range({max_run} + 1)]
        pos_b = B[i & 3]
        for r in range({max_run} + 1):
            for sk in range(2):
                for m in range({mod_p}):
                    cur = dp[r][sk][m]
                    if cur <= NEG // 2:
                        continue
                    # Option 1: skip nums[i]
                    sp = {skip_pen} + ({consec_skip_extra} if sk == 1 else 0)
                    v_skip = cur - sp
                    if v_skip > ndp[0][1][m]:
                        ndp[0][1][m] = v_skip
                    # Option 2: pick nums[i] as (r + 1)-th consecutive element
                    if r < {max_run}:
                        nr = r + 1
                        nm = (m + 1) % {mod_p}
                        mb = {mod_hit_bonus} if nm == 0 else 0
                        v_pick = cur + x + {pick_bias} + pos_b + (nr - 1) * {run_bonus} + (nr - 1) * (nr - 1) * {quad_b} + mb
                        if v_pick > ndp[nr][0][nm]:
                            ndp[nr][0][nm] = v_pick
        dp = ndp
    best = NEG
    for r in range({max_run} + 1):
        for sk in range(2):
            cur = dp[r][sk][{req_m}]
            if cur > NEG // 2:
                cand = cur + r * {end_b}
                if cand > best:
                    best = cand
    return 0 if best <= NEG // 2 else best
"""
    ns: dict[str, Any] = {}
    exec(ref_code, ns, ns)
    ref_fn = ns[fn_name]
    for _attempt in range(256):
        cases = [(([rng.randint(-12, 20) for _ in range(rng.randint(10, 24))],), None) for _ in range(6)]
        cases = [(inp, ref_fn(*inp)) for inp, _ in cases]
        if sum(1 for _, y in cases if y != 0) >= 5:
            break
    else:
        raise RuntimeError(f"Failed to sample non-zero T4 DP cases for {task_id}")
    spec = (
        f"Given an integer array `nums` (0-indexed), decide for each element `nums[i]` whether to pick or skip it. "
        f"You may never pick more than `{max_run}` consecutive elements. "
        f"Picking `nums[i]` as the `r`-th consecutive picked element (`1 <= r <= {max_run}`) increments your total picked count `K` by 1 and adds "
        f"`nums[i] + {pick_bias} + ({b0}, {b1}, {b2}, {b3})[i % 4] + (r - 1) * {run_bonus} + (r - 1) ** 2 * {quad_b} + ({mod_hit_bonus} if K % {mod_p} == 0 else 0)`. "
        f"Skipping `nums[i]` resets your consecutive pick streak to `0` and incurs `-{skip_pen}`, PLUS an extra `-{consec_skip_extra}` if `nums[i-1]` was ALSO skipped (consecutive skip penalty; skipping `nums[0]` incurs only `-{skip_pen}`). "
        f"At the end of the array, your total number of picked elements `K` MUST satisfy `K % {mod_p} == {req_m}`, and you add terminal bonus `r * {end_b}` where `r` is your final consecutive streak length. "
        "Return the maximum total score (`0` if `nums` is empty or no valid selection exists)."
    )
    return sst.SleepScaleTask(
        task_id=task_id,
        split_id=split_id,
        family="rs69_t4_dp_mod_skip_quad",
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
            "rs69_t4_dp_mod_skip_quad",
            {"mr": max_run, "mp": mod_p, "rm": req_m, "sp": skip_pen, "cs": consec_skip_extra, "pb": pick_bias, "rb": run_bonus, "qb": quad_b, "b": (b0, b1, b2, b3), "mh": mod_hit_bonus, "eb": end_b},
        ),
    )


RS69_TIER4_BUILDERS: dict[str, Callable[[random.Random, str, str, int], sst.SleepScaleTask]] = {
    "rs69_t4_bitpack_sbox_cbc": _gen_t4_bitpack_sbox_cbc,
    "rs69_t4_parity_heat_cooldown": _gen_t4_parity_heat_cooldown,
    "rs69_t4_sliding_quadphase_budget": _gen_t4_sliding_quadphase_budget,
    "rs69_t4_dp_mod_skip_quad": _gen_t4_dp_mod_skip_quad,
}

__all__ = ["RS69_TIER4_FAMILIES", "RS69_TIER4_BUILDERS"]

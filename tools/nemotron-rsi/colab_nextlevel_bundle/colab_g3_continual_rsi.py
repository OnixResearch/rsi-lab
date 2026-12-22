#!/usr/bin/env python3
"""Sprint 77 Pillar 1 (Colab Arm 1): 3-Generation Continual Stacking (`G0 -> G1 -> G2 -> G3`)
with Auto-Expanding DynamicContinualRouter (`0 -> 2 -> 4 -> 6` slots) + Matched-Budget `frozen_G0` Control.

Strictly DEV-only (`DataClassification::AnonymizedExternalOk`, `teacher_calls = 0`, `0%` VAL/lockbox overlap).
"""

from __future__ import annotations

import argparse
import bisect
import json
import random
import time
from typing import Any, Callable, Sequence

import colab_rsi_core as core


# ---------------------------------------------------------------------------
# 3-Tier Verifiable Escalating Ladder (T1 -> T2 -> T3, 2 Orthogonal Families)
# ---------------------------------------------------------------------------

def _gen_interval_t1(rng: random.Random, task_id: str) -> core.DevTask:
    gap = rng.randint(2, 5)
    bonus = rng.randint(2, 6)
    fn_name = "solve_interval_tier1"
    ref_code = f"""import bisect

def {fn_name}(intervals: list[tuple[int, int, int]]) -> int:
    if not intervals:
        return 0
    items = sorted(intervals, key=lambda x: (x[1], x[0]))
    ends = [x[1] for x in items]
    n = len(items)
    dp = [0] * (n + 1)
    for i in range(1, n + 1):
        s, e, w = items[i - 1]
        prev = bisect.bisect_right(ends, s - {gap}, 0, i - 1)
        take = dp[prev] + w + ({bonus} if (e - s) >= 4 else 0)
        dp[i] = dp[i - 1] if dp[i - 1] >= take else take
    return dp[n]
"""
    ns: dict[str, Any] = {}
    exec(ref_code, ns, ns)  # noqa: S102
    ref_fn = ns[fn_name]
    cases = []
    for _ in range(5):
        n_iv = rng.randint(5, 10)
        ivs = []
        for _ in range(n_iv):
            s = rng.randint(0, 18)
            ivs.append((s, s + rng.randint(2, 7), rng.randint(1, 20)))
        cases.append(((ivs,), ref_fn(ivs)))
    ex = "\n".join(f"- {fn_name}({a[0]!r}) == {y!r}" for a, y in cases[:2])
    prompt = (
        f"[Tier-1 Interval Schedule] Implement `{fn_name}(intervals: list[tuple[int, int, int]]) -> int`.\n"
        f"Each tuple is `(start, end, weight)`. Select non-overlapping intervals with gap >= `{gap}` "
        f"(`prev_end <= next_start - {gap}`). Any chosen interval with `(end - start) >= 4` gains `+{bonus}` bonus.\n"
        f"Return the maximum total score.\n\nPublic examples:\n{ex}"
    )
    return core.DevTask(task_id, "interval_t1", 1, fn_name, prompt, ref_code, tuple(cases))


def _gen_bitpack_t1(rng: random.Random, task_id: str) -> core.DevTask:
    rot = rng.randint(1, 7)
    mul = rng.choice([3, 5, 7, 11, 13])
    salt = rng.randint(17, 240)
    fn_name = "solve_bitpack_tier1"
    ref_code = f"""def {fn_name}(x: int) -> int:
    x &= 0xFFFFFFFF
    lanes = [(x >> (8 * i)) & 0xFF for i in range(4)]
    out = 0
    for i, b in enumerate(lanes):
        v = ((b * {mul}) + {salt} + i * 19) & 0xFF
        v = ((v << {rot}) | (v >> (8 - {rot}))) & 0xFF
        out |= v << (8 * i)
    return out
"""
    ns: dict[str, Any] = {}
    exec(ref_code, ns, ns)  # noqa: S102
    ref_fn = ns[fn_name]
    cases = [((v,), ref_fn(v)) for v in [rng.getrandbits(32) for _ in range(6)]]
    ex = "\n".join(f"- {fn_name}(0x{a[0]:08x}) == 0x{y:08x}" for a, y in cases[:2])
    prompt = (
        f"[Tier-1 Bitpack Lanes] Implement `{fn_name}(x: int) -> int` on a 32-bit unsigned integer `x`.\n"
        f"For each byte lane `i in 0..3` (`b = (x >> (8*i)) & 0xFF`):\n"
        f"1. `v = ((b * {mul}) + {salt} + i * 19) & 0xFF`\n"
        f"2. Rotate `v` left by `{rot}` bits within 8 bits: `((v << {rot}) | (v >> (8 - {rot}))) & 0xFF`\n"
        f"Pack the 4 bytes back into a 32-bit unsigned integer.\n\nPublic examples:\n{ex}"
    )
    return core.DevTask(task_id, "bitpack_t1", 1, fn_name, prompt, ref_code, tuple(cases))


def _gen_interval_t2(rng: random.Random, task_id: str) -> core.DevTask:
    gap = rng.randint(2, 5)
    bonus = rng.randint(2, 6)
    max_k = rng.randint(2, 4)
    pen = rng.randint(1, 4)
    fn_name = "solve_interval_tier2"
    ref_code = f"""import bisect

def {fn_name}(intervals: list[tuple[int, int, int]]) -> int:
    if not intervals:
        return 0
    items = sorted(intervals, key=lambda x: (x[1], x[0]))
    ends = [x[1] for x in items]
    n = len(items)
    dp = [[0] * ({max_k} + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        s, e, w = items[i - 1]
        prev = bisect.bisect_right(ends, s - {gap}, 0, i - 1)
        val = w + ({bonus} if (e - s) >= 4 else -{pen})
        for k in range(1, {max_k} + 1):
            skip = dp[i - 1][k]
            take = dp[prev][k - 1] + val
            dp[i][k] = skip if skip >= take else take
    return max(dp[n])
"""
    ns: dict[str, Any] = {}
    exec(ref_code, ns, ns)  # noqa: S102
    ref_fn = ns[fn_name]
    cases = []
    for _ in range(5):
        n_iv = rng.randint(6, 11)
        ivs = []
        for _ in range(n_iv):
            s = rng.randint(0, 20)
            ivs.append((s, s + rng.randint(1, 7), rng.randint(3, 22)))
        cases.append(((ivs,), ref_fn(ivs)))
    ex = "\n".join(f"- {fn_name}({a[0]!r}) == {y!r}" for a, y in cases[:2])
    prompt = (
        f"[Tier-2 Bounded-K Interval Schedule] Implement `{fn_name}(intervals: list[tuple[int, int, int]]) -> int`.\n"
        f"Select AT MOST `{max_k}` intervals `(start, end, weight)` with gap >= `{gap}` (`prev_end <= next_start - {gap}`).\n"
        f"Each chosen interval contributes `weight + {bonus}` if `(end - start) >= 4`, else `weight - {pen}`.\n"
        f"Return the maximum total score (minimum 0 if choosing none).\n\nPublic examples:\n{ex}"
    )
    return core.DevTask(task_id, "interval_t2", 2, fn_name, prompt, ref_code, tuple(cases))


def _gen_bitpack_t2(rng: random.Random, task_id: str) -> core.DevTask:
    rounds = rng.randint(2, 3)
    rot = rng.randint(1, 7)
    mul = rng.choice([3, 5, 7, 11, 13])
    salt = rng.randint(17, 240)
    feistel_c = rng.randint(13, 251) | 1
    fn_name = "solve_bitpack_tier2"
    ref_code = f"""def {fn_name}(x: int) -> int:
    state = x & 0xFFFFFFFF
    for r in range({rounds}):
        lo = state & 0xFFFF
        hi = (state >> 16) & 0xFFFF
        f_mix = ((hi * {feistel_c} + r * 31) ^ (hi >> 5)) & 0xFFFF
        state = ((hi << 16) | ((lo ^ f_mix) & 0xFFFF)) & 0xFFFFFFFF
        lanes = [(state >> (8 * i)) & 0xFF for i in range(4)]
        out = 0
        for i, b in enumerate(lanes):
            v = ((b * {mul}) + {salt} + i * 19 + r * 11) & 0xFF
            v = ((v << {rot}) | (v >> (8 - {rot}))) & 0xFF
            out |= v << (8 * i)
        state = out ^ ((lanes[0] ^ lanes[2]) << 8)
    return state & 0xFFFFFFFF
"""
    ns: dict[str, Any] = {}
    exec(ref_code, ns, ns)  # noqa: S102
    ref_fn = ns[fn_name]
    cases = [((v,), ref_fn(v)) for v in [rng.getrandbits(32) for _ in range(6)]]
    ex = "\n".join(f"- {fn_name}(0x{a[0]:08x}) == 0x{y:08x}" for a, y in cases[:2])
    prompt = (
        f"[Tier-2 Multi-Round Feistel Bitpack] Implement `{fn_name}(x: int) -> int` on 32-bit unsigned `state = x & 0xFFFFFFFF`.\n"
        f"Run `{rounds}` rounds (`r = 0 .. {rounds - 1}`):\n"
        f"1. 16-bit Feistel cross-half: `lo = state & 0xFFFF`, `hi = (state >> 16) & 0xFFFF`, "
        f"`f_mix = ((hi * {feistel_c} + r * 31) ^ (hi >> 5)) & 0xFFFF`, `state = ((hi << 16) | ((lo ^ f_mix) & 0xFFFF)) & 0xFFFFFFFF`.\n"
        f"2. Extract 4 bytes `lanes[i] = (state >> (8*i)) & 0xFF`. For each lane `i`, compute "
        f"`v = ((lanes[i] * {mul}) + {salt} + i * 19 + r * 11) & 0xFF`, rotate left by `{rot}` within 8 bits, and pack into `out`.\n"
        f"3. Set `state = out ^ ((lanes[0] ^ lanes[2]) << 8)` (using `lanes` from step 2).\n"
        f"Return `state & 0xFFFFFFFF`.\n\nPublic examples:\n{ex}"
    )
    return core.DevTask(task_id, "bitpack_t2", 2, fn_name, prompt, ref_code, tuple(cases))


def _gen_interval_t3(rng: random.Random, task_id: str) -> core.DevTask:
    gap = rng.randint(2, 4)
    bonus = rng.randint(3, 7)
    max_k = rng.randint(3, 4)
    pen = rng.randint(1, 3)
    same_tag_pen = rng.randint(2, 5)
    fn_name = "solve_interval_tier3"
    ref_code = f"""import bisect

def {fn_name}(intervals: list[tuple[int, int, int, int]]) -> int:
    if not intervals:
        return 0
    items = sorted(intervals, key=lambda x: (x[1], x[0]))
    ends = [x[1] for x in items]
    n = len(items)
    NEG = -10**9
    # dp[i][k][last_tag] where last_tag in {{0: none, 1: tag0, 2: tag1}}
    dp = [[[NEG, NEG, NEG] for _ in range({max_k} + 1)] for _ in range(n + 1)]
    dp[0][0][0] = 0
    for i in range(1, n + 1):
        s, e, w, tag = items[i - 1]
        t_idx = 1 if (tag & 1) == 0 else 2
        prev = bisect.bisect_right(ends, s - {gap}, 0, i - 1)
        base_val = w + ({bonus} if (e - s) >= 4 else -{pen})
        for k in range({max_k} + 1):
            for lt in range(3):
                dp[i][k][lt] = dp[i - 1][k][lt]
        for k in range(1, {max_k} + 1):
            best_take = NEG
            for prev_lt in range(3):
                pv = dp[prev][k - 1][prev_lt]
                if pv == NEG:
                    continue
                cand = pv + base_val - ({same_tag_pen} if prev_lt == t_idx else 0)
                if cand > best_take:
                    best_take = cand
            if best_take > dp[i][k][t_idx]:
                dp[i][k][t_idx] = best_take
    return max(0, max(dp[n][k][lt] for k in range({max_k} + 1) for lt in range(3)))
"""
    ns: dict[str, Any] = {}
    exec(ref_code, ns, ns)  # noqa: S102
    ref_fn = ns[fn_name]
    cases = []
    for _ in range(5):
        n_iv = rng.randint(7, 12)
        ivs = []
        for _ in range(n_iv):
            s = rng.randint(0, 22)
            ivs.append((s, s + rng.randint(1, 7), rng.randint(4, 24), rng.randint(0, 3)))
        cases.append(((ivs,), ref_fn(ivs)))
    ex = "\n".join(f"- {fn_name}({a[0]!r}) == {y!r}" for a, y in cases[:2])
    prompt = (
        f"[Tier-3 Tag-Transition Bounded-K Interval Schedule] Implement `{fn_name}(intervals: list[tuple[int, int, int, int]]) -> int`.\n"
        f"Each tuple is `(start, end, weight, tag)`. Select AT MOST `{max_k}` intervals in increasing end-time order with gap >= `{gap}` (`prev_end <= next_start - {gap}`).\n"
        f"Each chosen interval adds `weight + {bonus}` if `(end - start) >= 4` else `weight - {pen}`.\n"
        f"Additionally, if two consecutively chosen intervals share the SAME parity of `tag` (`(prev_tag & 1) == (cur_tag & 1)`), subtract `{same_tag_pen}`.\n"
        f"Return the maximum total score (at least 0).\n\nPublic examples:\n{ex}"
    )
    return core.DevTask(task_id, "interval_t3", 3, fn_name, prompt, ref_code, tuple(cases))


def _gen_bitpack_t3(rng: random.Random, task_id: str) -> core.DevTask:
    rounds = rng.randint(3, 4)
    rot = rng.randint(1, 7)
    mul = rng.choice([3, 5, 7, 11, 13])
    salt = rng.randint(17, 240)
    feistel_c = rng.randint(13, 251) | 1
    key_rot = rng.randint(3, 13)
    fn_name = "solve_bitpack_tier3"
    ref_code = f"""def {fn_name}(x: int, key: int) -> int:
    def rotl32(v: int, r: int) -> int:
        r &= 31
        return ((v << r) | (v >> (32 - r))) & 0xFFFFFFFF if r else (v & 0xFFFFFFFF)
    state = (x ^ key) & 0xFFFFFFFF
    k = key & 0xFFFFFFFF
    acc = 0
    for r in range({rounds}):
        lo = state & 0xFFFF
        hi = (state >> 16) & 0xFFFF
        f_mix = ((hi * {feistel_c} + r * 31) ^ (hi >> 5) ^ (k & 0xFFFF)) & 0xFFFF
        state = ((hi << 16) | ((lo ^ f_mix) & 0xFFFF)) & 0xFFFFFFFF
        lanes = [(state >> (8 * i)) & 0xFF for i in range(4)]
        chk = (sum(lanes) + r) & 0xFF
        mixed = []
        for i, b in enumerate(lanes):
            v = ((b * {mul}) + {salt} + i * 19 + r * 11 + ((chk >> (i & 3)) & 0xF)) & 0xFF
            v = ((v << {rot}) | (v >> (8 - {rot}))) & 0xFF
            mixed.append(v)
        if r & 1:
            mixed = [((m >> 4) | ((m & 0xF) << 4)) for m in reversed(mixed)]
        out = 0
        for i, m in enumerate(mixed):
            out |= m << (8 * i)
        state = out ^ k
        acc = (acc ^ rotl32(state, (r * 5 + 3) & 31)) & 0xFFFFFFFF
        k = (rotl32(k, {key_rot}) ^ acc ^ state) & 0xFFFFFFFF
    return (state ^ acc ^ k) & 0xFFFFFFFF
"""
    ns: dict[str, Any] = {}
    exec(ref_code, ns, ns)  # noqa: S102
    ref_fn = ns[fn_name]
    cases = [((a, b), ref_fn(a, b)) for a, b in [(rng.getrandbits(32), rng.getrandbits(32)) for _ in range(6)]]
    ex = "\n".join(f"- {fn_name}(0x{a[0]:08x}, 0x{a[1]:08x}) == 0x{y:08x}" for a, y in cases[:2])
    prompt = (
        f"[Tier-3 Key-Scheduled Feistel Bitpack] Implement `{fn_name}(x: int, key: int) -> int` (32-bit unsigned).\n"
        f"Initialize `state = (x ^ key) & 0xFFFFFFFF`, `k = key & 0xFFFFFFFF`, `acc = 0`. Run `{rounds}` rounds (`r = 0 .. {rounds - 1}`):\n"
        f"1. `lo = state & 0xFFFF`, `hi = (state >> 16) & 0xFFFF`, "
        f"`f_mix = ((hi * {feistel_c} + r * 31) ^ (hi >> 5) ^ (k & 0xFFFF)) & 0xFFFF`, `state = ((hi << 16) | ((lo ^ f_mix) & 0xFFFF)) & 0xFFFFFFFF`.\n"
        f"2. Extract 4 bytes `lanes[i] = (state >> (8*i)) & 0xFF`, `chk = (sum(lanes) + r) & 0xFF`. "
        f"Compute `v = ((lanes[i] * {mul}) + {salt} + i * 19 + r * 11 + ((chk >> (i & 3)) & 0xF)) & 0xFF`, rotate left by `{rot}` within 8 bits -> `mixed[i]`.\n"
        f"3. If `r` is odd, reverse `mixed` and swap nibbles `((m >> 4) | ((m & 0xF) << 4))` of each byte.\n"
        f"4. Pack `mixed` into 32-bit `out`, set `state = out ^ k`, `acc = (acc ^ rotl32(state, (r*5 + 3) & 31)) & 0xFFFFFFFF`, "
        f"`k = (rotl32(k, {key_rot}) ^ acc ^ state) & 0xFFFFFFFF`.\n"
        f"Return `(state ^ acc ^ k) & 0xFFFFFFFF`.\n\nPublic examples:\n{ex}"
    )
    return core.DevTask(task_id, "bitpack_t3", 3, fn_name, prompt, ref_code, tuple(cases))


TIER_GENS: dict[int, tuple[tuple[str, Callable[[random.Random, str], core.DevTask]], ...]] = {
    1: (("interval", _gen_interval_t1), ("bitpack", _gen_bitpack_t1)),
    2: (("interval", _gen_interval_t2), ("bitpack", _gen_bitpack_t2)),
    3: (("interval", _gen_interval_t3), ("bitpack", _gen_bitpack_t3)),
}


def build_g3_corpus(seed: int, n_search: int, n_guard: int) -> dict[str, dict[int, list[core.DevTask]]]:
    out: dict[str, dict[int, list[core.DevTask]]] = {"search": {}, "guard": {}}
    for tier, fams in TIER_GENS.items():
        rng_s = random.Random(seed + tier * 10007)
        rng_g = random.Random(seed + tier * 10007 + 99991)
        out["search"][tier] = [gen(rng_s, f"g3_s_t{tier}_{fn}_{i:02d}") for fn, gen in fams for i in range(n_search)]
        out["guard"][tier] = [gen(rng_g, f"g3_g_t{tier}_{fn}_{i:02d}") for fn, gen in fams for i in range(n_guard)]
    return out


def run_self_test() -> int:
    core.self_test_core()
    corp = build_g3_corpus(2029070101, 2, 2)
    total = 0
    for split in ("search", "guard"):
        for tier, tasks in corp[split].items():
            for t in tasks:
                ok, err = core.verify_task(t, f"```python\n{t.ref_code}\n```")
                assert ok, f"Pos ctrl failed {t.task_id}: {err}"
                ok_bad, _ = core.verify_task(t, f"```python\ndef {t.fn_name}(*a): return 0\n```")
                assert not ok_bad, f"Stub passed {t.task_id}"
                total += 1
    print(json.dumps({"pillar": "g3_continual", "self_test": "PASS", "tasks_verified": total}))
    return 0


def _search_and_repair(
    tok: Any,
    model: Any,
    tasks: Sequence[core.DevTask],
    *,
    router: core.DynamicContinualRouter | None,
    repair_turns: int,
    batch_size: int,
    max_new_tokens: int = 512,
) -> tuple[dict[str, list[tuple[str, str]]], dict[str, int]]:
    t0_outs, _ = core.generate_routed(
        tok, model, [t.prompt for t in tasks], router, temperature=0.0, max_new_tokens=max_new_tokens, batch_size=batch_size
    )
    by_fam: dict[str, list[tuple[str, str]]] = {}
    pending: list[tuple[core.DevTask, str, str]] = []
    t0_ok = 0
    rec_ok = 0
    for t, raw in zip(tasks, t0_outs):
        ok, err = core.verify_task(t, raw)
        if ok:
            t0_ok += 1
            by_fam.setdefault(t.family, []).append((t.prompt, f"```python\n{core.extract_python_code(raw)}\n```"))
        else:
            pending.append((t, core.extract_python_code(raw), err))

    for turn in range(1, repair_turns + 1):
        if not pending:
            break
        rprompts = [
            f"{t.prompt}\n\nPrevious attempt failed verification:\n```python\n{prev[:1200]}\n```\n"
            f"Verifier feedback: {err[:300]}\nFix the bug and emit ONLY the corrected Python function inside a ```python block."
            for t, prev, err in pending
        ]
        # Turn 1 uses current router; Turn 2 falls back to base_model (symmetric base self-fallback)
        rtr_use = router if turn == 1 else None
        outs, _ = core.generate_routed(
            tok, model, rprompts, rtr_use, temperature=0.75 + 0.1 * turn, max_new_tokens=max_new_tokens, batch_size=batch_size
        )
        nxt: list[tuple[core.DevTask, str, str]] = []
        for (t, _, _), raw in zip(pending, outs):
            ok, err = core.verify_task(t, raw)
            if ok:
                rec_ok += 1
                by_fam.setdefault(t.family, []).append((t.prompt, f"```python\n{core.extract_python_code(raw)}\n```"))
            else:
                nxt.append((t, core.extract_python_code(raw), err))
        pending = nxt
    return by_fam, {"total": len(tasks), "turn0_solved": t0_ok, "repaired": rec_ok, "total_solved": t0_ok + rec_ok}


def _eval_tier(
    tok: Any,
    model: Any,
    tasks: Sequence[core.DevTask],
    router: core.DynamicContinualRouter | None,
    batch_size: int,
    max_new_tokens: int = 512,
) -> list[bool]:
    outs, _ = core.generate_routed(
        tok, model, [t.prompt for t in tasks], router, temperature=0.0, max_new_tokens=max_new_tokens, batch_size=batch_size
    )
    return [core.verify_task(t, raw)[0] for t, raw in zip(tasks, outs)]


def run_g3_experiment(args: argparse.Namespace) -> int:
    import torch

    t0 = time.perf_counter()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2) if torch.cuda.is_available() else 0.0
    model_id = core.select_model_for_vram(args.model, vram_gb)
    print(f"[pillar1_g3] gpu={gpu_name} ({vram_gb}GB) model={model_id}", flush=True)

    corpus = build_g3_corpus(args.seed, args.n_search_per_family, args.n_guard_per_family)
    tok, model, lora_cfg = core.load_hf_peft_host(model_id, initial_adapter="init_stub")

    # Baseline G0 across ALL 3 tiers
    mnt = int(args.max_new_tokens)
    g0_guard = {tier: _eval_tier(tok, model, corpus["guard"][tier], None, args.eval_batch_size, max_new_tokens=mnt) for tier in (1, 2, 3)}
    print(f"[pillar1_g3] G0 guard: T1={sum(g0_guard[1])}/{len(g0_guard[1])} T2={sum(g0_guard[2])}/{len(g0_guard[2])} T3={sum(g0_guard[3])}/{len(g0_guard[3])}", flush=True)

    router = core.DynamicContinualRouter(tau=0.20)
    gen_logs: dict[str, Any] = {}
    prev_adapter_by_basefam: dict[str, str] = {}

    for tier in (1, 2, 3):
        gen_tag = f"G{tier}"
        parent_router = router if tier > 1 else None
        by_fam, s_stats = _search_and_repair(
            tok, model, corpus["search"][tier], router=parent_router, repair_turns=args.repair_turns, batch_size=args.eval_batch_size, max_new_tokens=mnt
        )
        train_stats = []
        for base_fam in ("interval", "bitpack"):
            fam_key = f"{base_fam}_t{tier}"
            ad_name = f"g{tier}_{base_fam}"
            pairs = by_fam.get(fam_key, [])
            parent_ad = prev_adapter_by_basefam.get(base_fam) if tier > 1 else None
            tr = core.train_kl_lora_adapter(
                tok, model, lora_cfg,
                adapter_name=ad_name,
                pairs=pairs,
                init_from_adapter=parent_ad,
                max_steps=args.max_steps,
                grad_accum=2,
                lr=args.lr,
                kl_beta=args.kl_beta,
                surprise_alpha=0.5 if tier > 1 else 0.0,
                seed=args.seed + tier * 131 + (0 if base_fam == "interval" else 17),
            )
            train_stats.append(tr)
            if pairs:
                fam_prompts = [t.prompt for t in corpus["search"][tier] if t.family == fam_key]
                router.add_slot(ad_name, fam_prompts, tier=tier, family=fam_key)
                prev_adapter_by_basefam[base_fam] = ad_name

        # Evaluate current generation on its target tier + continual retention on all prior tiers!
        guard_scores = {tt: _eval_tier(tok, model, corpus["guard"][tt], router, args.eval_batch_size, max_new_tokens=mnt) for tt in range(1, tier + 1)}
        gen_logs[gen_tag] = {
            "search": s_stats,
            "train": train_stats,
            "router_slots": len(router.slots),
            "guard_passed": {f"T{tt}": f"{sum(guard_scores[tt])}/{len(guard_scores[tt])}" for tt in range(1, tier + 1)},
            "guard_ok_raw": {f"T{tt}": guard_scores[tt] for tt in range(1, tier + 1)},
        }
        print(f"[pillar1_g3] {gen_tag} search={s_stats['total_solved']}/{s_stats['total']} guard={gen_logs[gen_tag]['guard_passed']} slots={len(router.slots)}", flush=True)

    # Matched-budget frozen_G0 control on Tier-3 (cold-start from G0, identical search turns & optimizer steps)
    fr_by_fam, fr_s_stats = _search_and_repair(
        tok, model, corpus["search"][3], router=None, repair_turns=args.repair_turns, batch_size=args.eval_batch_size, max_new_tokens=mnt
    )
    fr_router = core.DynamicContinualRouter(tau=0.20)
    fr_train = []
    for base_fam in ("interval", "bitpack"):
        fam_key = f"{base_fam}_t3"
        ad_name = f"frozen_t3_{base_fam}"
        pairs = fr_by_fam.get(fam_key, [])
        tr = core.train_kl_lora_adapter(
            tok, model, lora_cfg,
            adapter_name=ad_name,
            pairs=pairs,
            init_from_adapter=None,
            max_steps=args.max_steps,
            grad_accum=2,
            lr=args.lr,
            kl_beta=args.kl_beta,
            surprise_alpha=0.5,
            seed=args.seed + 999 + (0 if base_fam == "interval" else 17),
        )
        fr_train.append(tr)
        if pairs:
            fam_prompts = [t.prompt for t in corpus["search"][3] if t.family == fam_key]
            fr_router.add_slot(ad_name, fam_prompts, tier=3, family=fam_key)
    fr_t3_ok = _eval_tier(tok, model, corpus["guard"][3], fr_router, args.eval_batch_size, max_new_tokens=mnt)

    g3_t3_ok = gen_logs["G3"]["guard_ok_raw"]["T3"]
    g3_t2_ok = gen_logs["G3"]["guard_ok_raw"]["T2"]
    g3_t1_ok = gen_logs["G3"]["guard_ok_raw"]["T1"]
    g2_t2_ok = gen_logs["G2"]["guard_ok_raw"]["T2"]
    g1_t1_ok = gen_logs["G1"]["guard_ok_raw"]["T1"]

    def _pair(cand: Sequence[bool], base: Sequence[bool]) -> dict[str, Any]:
        w = sum(1 for a, b in zip(base, cand) if (not a) and b)
        l = sum(1 for a, b in zip(base, cand) if a and (not b))
        return {"wins": w, "losses": l, "net": w - l, "p1": round(core.exact_mcnemar_p1(w, l), 6)}

    # Strip raw boolean lists from summary JSON for crisp aggregate receipt
    for g in gen_logs.values():
        g.pop("guard_ok_raw", None)

    result = {
        "pillar": "pillar1_g3_continual_stacking",
        "model": model_id,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "teacher_calls": 0,
        "router": router.summary(),
        "g0_guard": {f"T{tt}": f"{sum(g0_guard[tt])}/{len(g0_guard[tt])}" for tt in (1, 2, 3)},
        "generations": gen_logs,
        "frozen_G0_T3": {
            "search": fr_s_stats,
            "train": fr_train,
            "passed": f"{sum(fr_t3_ok)}/{len(fr_t3_ok)}",
        },
        "contrasts": {
            "G3_vs_G0_on_T3": _pair(g3_t3_ok, g0_guard[3]),
            "G3_vs_frozen_G0_on_T3": _pair(g3_t3_ok, fr_t3_ok),
            "T1_retention_G3_vs_G1": _pair(g3_t1_ok, g1_t1_ok),
            "T2_retention_G3_vs_G2": _pair(g3_t2_ok, g2_t2_ok),
            "T1_gain_G3_vs_G0": _pair(g3_t1_ok, g0_guard[1]),
            "T2_gain_G3_vs_G0": _pair(g3_t2_ok, g0_guard[2]),
        },
        "total_secs": round(time.perf_counter() - t0, 2),
    }
    print("__RSI_DEV_RESULT__:" + json.dumps(result, sort_keys=True), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--model", default="auto")
    ap.add_argument("--seed", type=int, default=2029070101)
    ap.add_argument("--n-search-per-family", type=int, default=4)
    ap.add_argument("--n-guard-per-family", type=int, default=6)
    ap.add_argument("--repair-turns", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1.8e-4)
    ap.add_argument("--kl-beta", type=float, default=0.03)
    ap.add_argument("--eval-batch-size", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=384)
    args = ap.parse_args()
    if args.self_test:
        return run_self_test()
    return run_g3_experiment(args)


if __name__ == "__main__":
    raise SystemExit(main())

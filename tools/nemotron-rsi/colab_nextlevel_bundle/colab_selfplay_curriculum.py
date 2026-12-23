#!/usr/bin/env python3
"""Sprint 77 Pillar 2 (Colab Arm 2): Autonomous AZR-Style Self-Play Curriculum Engine.

Zero human training tasks! `G0` proposes brand-new verifiable Python systems/algorithmic specs,
reference solvers, and test inputs; a deterministic AST + execution + anti-triviality + dedup
verifier filters proposals into a learnable self-play corpus; `G0` solves & repairs its OWN
proposed curriculum (`teacher_calls = 0`); consolidates into `G1_selfplay`; and evaluates transfer
on an independent held-out `DEV_TRANSFER_GUARD` benchmark.

Strictly DEV-only (`DataClassification::AnonymizedExternalOk`, `teacher_calls = 0`, `0%` VAL/lockbox overlap).
"""

from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import inspect
import json
import random
import re
import time
from typing import Any, Sequence

import colab_rsi_core as core

PROPOSER_SYSTEM_PROMPT = (
    "You are an expert algorithmic problem designer. Emit ONLY these 3 exact sections following this example:\n"
    "SPEC:\nImplement `mix_bytes(xs: list[int]) -> int`. XOR each byte `x` at index `i` with `(i * 7 + 13) & 0xFF` and return the sum modulo 65536.\n"
    "```python\ndef mix_bytes(xs: list[int]) -> int:\n    return sum(((x ^ (i * 7 + 13)) & 0xFF) for i, x in enumerate(xs)) & 0xFFFF\n```\n"
    "```json\n[[[1, 2, 3]], [[10, 20, 30]], [[255, 0, 128]], [[7, 7, 7, 7]], [[100, 200]], [[42, 99]]]\n```"
)

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*\n(.*?)```", re.S | re.I)
_PY_BLOCK_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.S | re.I)
_DEF_NAME_RE = re.compile(r"^\s*def\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", re.M)

PROPOSER_DOMAINS: tuple[tuple[str, str], ...] = (
    (
        "bitpack_crypto",
        "Design a non-trivial 32-bit unsigned integer bit-packing / byte-lane rotation / XOR-checksum function taking 1 or 2 non-negative ints and returning an int. Include 6 diverse test_inputs (each a list of ints).",
    ),
    (
        "interval_dp",
        "Design a non-trivial interval scheduling or DP optimization function taking a list of `(start, end, weight)` integer lists and returning the maximum int score under a gap/cooldown/bonus rule. Include 6 diverse test_inputs.",
    ),
    (
        "wire_tlv_parse",
        "Design a deterministic binary/wire-frame TLV or run-length packet parser/encoder taking a list of ints (bytes 0..255) and returning an int checksum or decoded list of ints. Include 6 diverse test_inputs.",
    ),
    (
        "sliding_window_mod",
        "Design a non-trivial sliding-window or subarray modulo/prefix-sum algorithmic function taking a list of ints and an int parameter k, returning an int. Include 6 diverse test_inputs.",
    ),
)


def extract_proposal_sections(raw: str) -> dict[str, Any] | None:
    """Parse plain fenced SPEC + ```python + ```json[test_inputs] (or legacy JSON object fallback)."""
    py_m = _PY_BLOCK_RE.search(raw)
    if py_m:
        ref_code = py_m.group(1).strip()
        fn_m = _DEF_NAME_RE.search(ref_code)
        if not fn_m:
            return None
        fn_name = fn_m.group(1)
        spec_raw = raw[: py_m.start()].strip()
        spec = re.sub(r"^\s*SPEC\s*:\s*", "", spec_raw, flags=re.I).strip()
        after_py = raw[py_m.end() :]
        jm = _JSON_BLOCK_RE.search(after_py)
        jtxt = jm.group(1).strip() if jm else after_py.strip()
        lb, rb = jtxt.find("["), jtxt.rfind("]")
        if lb < 0 or rb <= lb:
            return None
        snippet = jtxt[lb : rb + 1]
        try:
            test_inputs = json.loads(snippet)
        except json.JSONDecodeError:
            try:
                test_inputs = ast.literal_eval(snippet)
            except (SyntaxError, ValueError):
                return None
        if isinstance(test_inputs, tuple):
            test_inputs = list(test_inputs)
        if not isinstance(test_inputs, list):
            return None
        return {"fn_name": fn_name, "spec": spec, "ref_code": ref_code, "test_inputs": test_inputs}

    m = _JSON_BLOCK_RE.search(raw)
    txt = m.group(1).strip() if m else raw.strip()
    start = txt.find("{")
    end = txt.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        obj = json.loads(txt[start : end + 1])
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def validate_proposed_task(obj: dict[str, Any], task_id: str, domain: str) -> tuple[core.DevTask | None, str]:
    """Deterministically verify a model-proposed task (AST safe, ref passes, anti-triviality stubs fail)."""
    fn_name = str(obj.get("fn_name", "")).strip()
    spec = str(obj.get("spec", "")).strip()
    ref_code = str(obj.get("ref_code", "")).strip()
    test_inputs = obj.get("test_inputs")

    if not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]{2,48}", fn_name):
        return None, "invalid_fn_name"
    if len(spec) < 40 or len(ref_code) < 40:
        return None, "too_short"
    if not isinstance(test_inputs, list) or len(test_inputs) < 5:
        return None, "too_few_inputs"

    ok_ast, err_ast = core.audit_python_ast(ref_code, fn_name)
    if not ok_ast:
        return None, f"ast_reject:{err_ast}"

    ns: dict[str, Any] = {"__builtins__": __builtins__}
    try:
        with core.time_limit(2):
            exec(compile(ref_code, "<proposed_ref>", "exec"), ns, ns)  # noqa: S102
    except Exception as exc:  # noqa: BLE001
        return None, f"ref_import_err:{type(exc).__name__}"
    fn = ns.get(fn_name)
    if not callable(fn):
        return None, "ref_not_callable"

    def _try_eval_inputs(single_arg_mode: bool) -> tuple[list[tuple[tuple[Any, ...], Any]], set[str], str]:
        c_list: list[tuple[tuple[Any, ...], Any]] = []
        seen_out: set[str] = set()
        for raw_in in test_inputs[:8]:
            if single_arg_mode:
                args = (raw_in,)
            else:
                args = tuple(raw_in) if isinstance(raw_in, list) else (raw_in,)
            call_args = copy.deepcopy(args)
            try:
                with core.time_limit(2):
                    res = fn(*call_args)
            except Exception as exc:  # noqa: BLE001
                return [], set(), f"ref_exec_err:{type(exc).__name__}"
            try:
                out_key = json.dumps(res, sort_keys=True)
            except TypeError:
                return [], set(), "non_serializable_output"
            seen_out.add(out_key)
            c_list.append((args, res))
        return c_list, seen_out, "ok"

    # Determine consistent argument binding mode using inspect.signature(fn):
    # Models frequently emit flat `[[1, 2, 3], [4, 5, 6], ...]` for 1-arg `list[int]` functions
    # instead of triple-nested `[[[1, 2, 3]], ...]`. Try unpacked first unless fn takes exactly
    # 1 positional parameter and unpacked raises TypeError/ValueError, keeping one consistent mode.
    try:
        sig = inspect.signature(fn)
        pos_params = [
            p
            for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
    except (TypeError, ValueError):
        pos_params = []
        has_varargs = False

    cases, outputs_seen, eval_err = _try_eval_inputs(single_arg_mode=False)
    if eval_err != "ok" and (len(pos_params) == 1 or has_varargs):
        cases_s, outputs_s, eval_err_s = _try_eval_inputs(single_arg_mode=True)
        if eval_err_s == "ok":
            cases, outputs_seen, eval_err = cases_s, outputs_s, eval_err_s
    if eval_err != "ok":
        return None, eval_err

    # Anti-triviality: require >= 3 distinct outputs across test cases
    if len(outputs_seen) < 3:
        return None, "trivial_constant_output"

    ex_lines = "\n".join(f"- {fn_name}({', '.join(repr(x) for x in a)}) == {y!r}" for a, y in cases[:2])
    prompt = (
        f"[Self-Play {domain}] Implement `{fn_name}` in Python 3.\n"
        f"Specification:\n{spec}\n\nPublic examples:\n{ex_lines}"
    )
    task = core.DevTask(task_id=task_id, family=f"selfplay_{domain}", tier=1, fn_name=fn_name, prompt=prompt, ref_code=ref_code, cases=tuple(cases))

    # Anti-gaming stub kill-controls: trivial constant/identity functions must ALL fail!
    for stub in (
        f"def {fn_name}(*a): return 0",
        f"def {fn_name}(*a): return []",
        f"def {fn_name}(*a): return ''",
        f"def {fn_name}(*a): return a[0] if a else 0",
    ):
        ok_stub, _ = core.verify_task(task, f"```python\n{stub}\n```")
        if ok_stub:
            return None, "stub_solvable"
    return task, "ok"


# ---------------------------------------------------------------------------
# Independent Held-Out Transfer Guard (Never Seen During Self-Play Training!)
# ---------------------------------------------------------------------------

def _gen_transfer_tlv_crc(rng: random.Random, task_id: str) -> core.DevTask:
    magic = rng.randint(0xA0, 0xEF)
    xor_k = rng.randint(13, 241)
    fn_name = "transfer_tlv_checksum"
    ref_code = f"""def {fn_name}(buf: list[int]) -> int:
    i = 0
    n = len(buf)
    acc = 0
    while i + 2 <= n:
        tag = buf[i] & 0xFF
        ln = buf[i + 1] & 0xFF
        if i + 2 + ln > n:
            break
        if tag == {magic}:
            for j in range(ln):
                b = (buf[i + 2 + j] ^ {xor_k}) & 0xFF
                acc = ((acc * 31) + b + j) & 0xFFFF
        i += 2 + ln
    return acc
"""
    ns: dict[str, Any] = {}
    exec(ref_code, ns, ns)  # noqa: S102
    ref_fn = ns[fn_name]
    cases = []
    for _ in range(6):
        buf: list[int] = []
        for _ in range(rng.randint(3, 6)):
            tag = magic if rng.random() < 0.6 else rng.randint(1, 0x9F)
            ln = rng.randint(1, 5)
            buf.extend([tag, ln] + [rng.randint(0, 255) for _ in range(ln)])
        cases.append(((buf,), ref_fn(buf)))
    ex = "\n".join(f"- {fn_name}({a[0]!r}) == {y!r}" for a, y in cases[:2])
    prompt = (
        f"[Transfer Guard TLV] Implement `{fn_name}(buf: list[int]) -> int`.\n"
        f"Parse sequential TLV frames `(tag, length, payload[0..length-1])` from `buf` starting at `i = 0`. "
        f"Stop if `i + 2 > len(buf)` or `i + 2 + length > len(buf)`.\n"
        f"For each complete frame with `tag == {magic}`, iterate `j = 0..length-1`, set `b = (payload[j] ^ {xor_k}) & 0xFF`, "
        f"and update `acc = ((acc * 31) + b + j) & 0xFFFF` (starting from `acc = 0`). Return final `acc`.\n\nPublic examples:\n{ex}"
    )
    return core.DevTask(task_id, "transfer_tlv", 1, fn_name, prompt, ref_code, tuple(cases))


def _gen_transfer_window_mod(rng: random.Random, task_id: str) -> core.DevTask:
    mod_m = rng.randint(5, 11)
    bonus = rng.randint(2, 7)
    fn_name = "transfer_window_mod_max"
    ref_code = f"""def {fn_name}(nums: list[int], k: int) -> int:
    if k <= 0 or k > len(nums):
        return 0
    cur = sum(nums[:k])
    best = cur + ({bonus} if (cur % {mod_m}) == 0 else 0)
    for i in range(k, len(nums)):
        cur += nums[i] - nums[i - k]
        val = cur + ({bonus} if (cur % {mod_m}) == 0 else 0)
        if val > best:
            best = val
    return best
"""
    ns: dict[str, Any] = {}
    exec(ref_code, ns, ns)  # noqa: S102
    ref_fn = ns[fn_name]
    cases = []
    for _ in range(6):
        nums = [rng.randint(-15, 25) for _ in range(rng.randint(6, 12))]
        k = rng.randint(2, min(5, len(nums)))
        cases.append(((nums, k), ref_fn(nums, k)))
    ex = "\n".join(f"- {fn_name}({a[0]!r}, {a[1]!r}) == {y!r}" for a, y in cases[:2])
    prompt = (
        f"[Transfer Guard Sliding Window] Implement `{fn_name}(nums: list[int], k: int) -> int`.\n"
        f"If `k <= 0` or `k > len(nums)`, return `0`. Otherwise over every contiguous subarray of exact length `k`, "
        f"compute `score = sum(subarray) + ({bonus} if sum(subarray) % {mod_m} == 0 else 0)` and return the maximum `score`.\n\nPublic examples:\n{ex}"
    )
    return core.DevTask(task_id, "transfer_window", 1, fn_name, prompt, ref_code, tuple(cases))


def _gen_transfer_bit_fold(rng: random.Random, task_id: str) -> core.DevTask:
    rot = rng.randint(1, 6)
    mask_c = rng.randint(17, 250)
    fn_name = "transfer_bit_lane_fold"
    ref_code = f"""def {fn_name}(vals: list[int]) -> int:
    acc = 0
    for idx, x in enumerate(vals):
        b = (x ^ {mask_c} ^ (idx * 7)) & 0xFF
        r = ((b << {rot}) | (b >> (8 - {rot}))) & 0xFF
        acc = ((acc << 3) | (acc >> 13)) & 0xFFFF
        acc = (acc ^ r ^ ((idx & 0xF) << 8)) & 0xFFFF
    return acc
"""
    ns: dict[str, Any] = {}
    exec(ref_code, ns, ns)  # noqa: S102
    ref_fn = ns[fn_name]
    raw_lists = [[rng.randint(0, 255) for _ in range(rng.randint(4, 10))] for _ in range(6)]
    cases = [((xs,), ref_fn(xs)) for xs in raw_lists]
    ex = "\n".join(f"- {fn_name}({a[0]!r}) == {y!r}" for a, y in cases[:2])
    prompt = (
        f"[Transfer Guard Bit Fold] Implement `{fn_name}(vals: list[int]) -> int`.\n"
        f"Initialize 16-bit `acc = 0`. For each `(idx, x)` in `enumerate(vals)`:\n"
        f"1. `b = (x ^ {mask_c} ^ (idx * 7)) & 0xFF`\n"
        f"2. `r = ((b << {rot}) | (b >> (8 - {rot}))) & 0xFF`\n"
        f"3. Rotate 16-bit `acc` left by 3: `acc = ((acc << 3) | (acc >> 13)) & 0xFFFF`\n"
        f"4. `acc = (acc ^ r ^ ((idx & 0xF) << 8)) & 0xFFFF`\nReturn final `acc`.\n\nPublic examples:\n{ex}"
    )
    return core.DevTask(task_id, "transfer_bit_fold", 1, fn_name, prompt, ref_code, tuple(cases))


def _gen_transfer_gap_dp(rng: random.Random, task_id: str) -> core.DevTask:
    gap = rng.randint(2, 5)
    bonus = rng.randint(2, 6)
    fn_name = "transfer_gap_schedule"
    ref_code = f"""import bisect

def {fn_name}(jobs: list[tuple[int, int, int]]) -> int:
    if not jobs:
        return 0
    items = sorted(jobs, key=lambda x: (x[1], x[0]))
    ends = [x[1] for x in items]
    dp = [0] * (len(items) + 1)
    for i, (s, e, w) in enumerate(items, 1):
        p = bisect.bisect_right(ends, s - {gap}, 0, i - 1)
        take = dp[p] + w + ({bonus} if (e - s) >= 5 else 0)
        dp[i] = dp[i - 1] if dp[i - 1] >= take else take
    return dp[-1]
"""
    ns: dict[str, Any] = {}
    exec(ref_code, ns, ns)  # noqa: S102
    ref_fn = ns[fn_name]
    cases = []
    for _ in range(6):
        jobs = [(s := rng.randint(0, 20), s + rng.randint(2, 8), rng.randint(2, 20)) for _ in range(rng.randint(5, 10))]
        cases.append(((jobs,), ref_fn(jobs)))
    ex = "\n".join(f"- {fn_name}({a[0]!r}) == {y!r}" for a, y in cases[:2])
    prompt = (
        f"[Transfer Guard Gap DP] Implement `{fn_name}(jobs: list[tuple[int, int, int]]) -> int`.\n"
        f"Select jobs `(start, end, weight)` with gap >= `{gap}` (`prev_end <= next_start - {gap}`). "
        f"Jobs with `(end - start) >= 5` gain `+{bonus}` bonus. Return max total score.\n\nPublic examples:\n{ex}"
    )
    return core.DevTask(task_id, "transfer_gap_dp", 1, fn_name, prompt, ref_code, tuple(cases))


def build_transfer_guard(seed: int, n_per_fam: int = 5) -> list[core.DevTask]:
    rng = random.Random(seed + 555555)
    gens = (_gen_transfer_tlv_crc, _gen_transfer_window_mod, _gen_transfer_bit_fold, _gen_transfer_gap_dp)
    return [g(rng, f"xfer_f{fi}_{i:02d}") for fi, g in enumerate(gens) for i in range(n_per_fam)]


def run_self_test() -> int:
    core.self_test_core()
    sample = {
        "title": "byte_xor_rot",
        "fn_name": "selfplay_byte_mix",
        "spec": "Given a list of ints in 0..255, XOR each element with (idx*5 + 17) & 0xFF and sum them modulo 65536.",
        "ref_code": "def selfplay_byte_mix(xs):\n    return sum(((x ^ (i * 5 + 17)) & 0xFF) for i, x in enumerate(xs)) & 0xFFFF\n",
        "test_inputs": [[[1, 2, 3]], [[10, 20, 30, 40]], [[255, 0, 128]], [[7, 7, 7, 7, 7]], [[100, 200]], [[42]]],
    }
    task, status = validate_proposed_task(sample, "sp_test_0", "bitpack_crypto")
    assert task is not None and status == "ok", status
    guard = build_transfer_guard(2029070201, 2)
    for t in guard:
        ok, err = core.verify_task(t, f"```python\n{t.ref_code}\n```")
        assert ok, f"Transfer guard pos failed {t.task_id}: {err}"
    print(json.dumps({"pillar": "selfplay_curriculum", "self_test": "PASS", "guard_tasks": len(guard)}))
    return 0


def run_selfplay_experiment(args: argparse.Namespace) -> int:
    import torch

    t0 = time.perf_counter()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2) if torch.cuda.is_available() else 0.0
    model_id = core.select_model_for_vram(args.model, vram_gb)
    print(f"[pillar2_selfplay] gpu={gpu_name} ({vram_gb}GB) model={model_id}", flush=True)

    tok, model, lora_cfg = core.load_hf_peft_host(model_id, initial_adapter="init_stub")
    transfer_guard = build_transfer_guard(args.seed, args.n_guard_per_family)

    # 1. Baseline G0 on independent held-out Transfer Guard
    g0_raw = core.generate_batch(tok, model, [t.prompt for t in transfer_guard], adapter_name=None, temperature=0.0, batch_size=args.eval_batch_size)
    g0_ok = [core.verify_task(t, r)[0] for t, r in zip(transfer_guard, g0_raw)]
    print(f"[pillar2_selfplay] G0 transfer_guard={sum(g0_ok)}/{len(g0_ok)}", flush=True)

    # 2. Autonomous Task Proposal by G0 itself (ZERO human training tasks!)
    prop_prompts = []
    prop_domains = []
    for round_i in range(args.proposals_per_domain):
        for dom, desc in PROPOSER_DOMAINS:
            prop_prompts.append(
                f"Domain: {dom} (variant #{round_i + 1}, seed_hint={args.seed + round_i * 37}).\n{desc}\n"
                "Make sure the reference Python code is 100% self-contained (standard library only, no os/sys/eval) "
                "and produces at least 4 distinct outputs across the 6 test_inputs."
            )
            prop_domains.append(dom)

    raw_props = core.generate_batch(
        tok, model, prop_prompts,
        system_prompt=PROPOSER_SYSTEM_PROMPT,
        adapter_name=None,
        temperature=0.85,
        max_new_tokens=900,
        batch_size=args.eval_batch_size,
    )

    proposed_tasks: list[core.DevTask] = []
    seen_hashes: set[str] = set()
    reject_reasons: dict[str, int] = {}
    for idx, (dom, raw_p) in enumerate(zip(prop_domains, raw_props)):
        obj = extract_proposal_sections(raw_p)
        if obj is None:
            reject_reasons["section_parse_fail"] = reject_reasons.get("section_parse_fail", 0) + 1
            continue
        task, reason = validate_proposed_task(obj, f"sp_{dom}_{idx:02d}", dom)
        if task is None:
            reject_reasons[reason] = reject_reasons.get(reason, 0) + 1
            continue
        fp = hashlib.sha256((task.fn_name + "::" + task.ref_code).encode()).hexdigest()[:16]
        if fp in seen_hashes:
            reject_reasons["duplicate"] = reject_reasons.get("duplicate", 0) + 1
            continue
        seen_hashes.add(fp)
        proposed_tasks.append(task)

    print(f"[pillar2_selfplay] proposed_raw={len(raw_props)} verified_valid={len(proposed_tasks)} rejects={reject_reasons}", flush=True)

    # 3. G0 solves & repairs its OWN proposed curriculum (Goldilocks difficulty filter: prioritize repaired misses!)
    verified_pairs: list[tuple[str, str]] = []
    t0_solved = 0
    t1_repaired = 0
    if proposed_tasks:
        s0_outs = core.generate_batch(tok, model, [t.prompt for t in proposed_tasks], adapter_name=None, temperature=0.0, batch_size=args.eval_batch_size)
        retry: list[tuple[core.DevTask, str, str]] = []
        easy_pairs: list[tuple[str, str]] = []
        for t, raw in zip(proposed_tasks, s0_outs):
            ok, err = core.verify_task(t, raw)
            if ok:
                t0_solved += 1
                easy_pairs.append((t.prompt, f"```python\n{core.extract_python_code(raw)}\n```"))
            else:
                retry.append((t, core.extract_python_code(raw), err))

        hard_repaired_pairs: list[tuple[str, str]] = []
        if retry:
            rprompts = [
                f"{t.prompt}\n\nYour previous attempt failed:\n```python\n{prev[:1200]}\n```\n"
                f"Feedback: {err[:300]}\nFix the bug and emit ONLY the corrected Python function inside a ```python block."
                for t, prev, err in retry
            ]
            s1_outs = core.generate_batch(tok, model, rprompts, adapter_name=None, temperature=0.80, batch_size=args.eval_batch_size)
            for (t, _, _), raw in zip(retry, s1_outs):
                ok, _ = core.verify_task(t, raw)
                if ok:
                    t1_repaired += 1
                    hard_repaired_pairs.append((t.prompt, f"```python\n{core.extract_python_code(raw)}\n```"))
        # Goldilocks priority: train primarily on self-repaired hard tasks + verified self-proposed solutions
        verified_pairs = hard_repaired_pairs + easy_pairs

    # 4. Consolidate strictly on self-proposed verified curriculum -> G1_selfplay
    tr_stats = core.train_kl_lora_adapter(
        tok, model, lora_cfg,
        adapter_name="g1_selfplay",
        pairs=verified_pairs,
        init_from_adapter=None,
        max_steps=args.max_steps,
        grad_accum=2,
        lr=args.lr,
        kl_beta=args.kl_beta,
        surprise_alpha=0.75,
        seed=args.seed + 404,
    )

    # 5. Evaluate G1_selfplay on independent held-out Transfer Guard
    if verified_pairs:
        g1_raw = core.generate_batch(tok, model, [t.prompt for t in transfer_guard], adapter_name="g1_selfplay", temperature=0.0, batch_size=args.eval_batch_size)
        g1_ok = [core.verify_task(t, r)[0] for t, r in zip(transfer_guard, g1_raw)]
    else:
        g1_ok = list(g0_ok)

    wins = sum(1 for a, b in zip(g0_ok, g1_ok) if (not a) and b)
    losses = sum(1 for a, b in zip(g0_ok, g1_ok) if a and (not b))

    result = {
        "pillar": "pillar2_autonomous_selfplay_curriculum",
        "model": model_id,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "teacher_calls": 0,
        "human_training_tasks": 0,
        "proposals_attempted": len(raw_props),
        "proposals_verified_valid": len(proposed_tasks),
        "proposal_yield_pct": round(100.0 * len(proposed_tasks) / max(1, len(raw_props)), 2),
        "reject_reasons": reject_reasons,
        "selfplay_t0_solved": t0_solved,
        "selfplay_t1_repaired": t1_repaired,
        "selfplay_training_pairs": len(verified_pairs),
        "train": tr_stats,
        "transfer_guard_total": len(transfer_guard),
        "g0_passed": sum(g0_ok),
        "g1_selfplay_passed": sum(g1_ok),
        "transfer_wins": wins,
        "transfer_losses": losses,
        "transfer_net": wins - losses,
        "transfer_mcnemar_p1": round(core.exact_mcnemar_p1(wins, losses), 6),
        "total_secs": round(time.perf_counter() - t0, 2),
    }
    print("__RSI_DEV_RESULT__:" + json.dumps(result, sort_keys=True), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--model", default="auto")
    ap.add_argument("--seed", type=int, default=2029070201)
    ap.add_argument("--proposals-per-domain", type=int, default=5)
    ap.add_argument("--n-guard-per-family", type=int, default=5)
    ap.add_argument("--max-steps", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--kl-beta", type=float, default=0.04)
    ap.add_argument("--eval-batch-size", type=int, default=4)
    args = ap.parse_args()
    if args.self_test:
        return run_self_test()
    return run_selfplay_experiment(args)


if __name__ == "__main__":
    raise SystemExit(main())

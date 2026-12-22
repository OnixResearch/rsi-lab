#!/usr/bin/env python3
"""Sprint 77 Pillar 3 (Colab Arm 3): Second-Order Code-Level Meta-RSI Optimizer.

`G0` optimizes real functional-core primitives drawn from our own `rsi-lab` / `inference-lab` stack
(token diff weighter, char-3gram TF-IDF cosine router, exact McNemar gate, chunked-CE KL-surprise
kernel, KV eviction, batched top-k softmax, lineage dedup, LoRA delta norm). Every candidate patch
must satisfy BOTH:
  1. 100% bit-exact / numerical parity (`max_abs_err <= 1e-5`) against the slow reference, AND
  2. Measured wall-clock speedup >= `min_speedup` (`1.20x`) live on the Colab worker!
Verified speedup-winning optimization traces are consolidated into `G1_meta` (`teacher_calls = 0`),
and `G1_meta` vs `G0` is evaluated on an unseen held-out Meta-RSI Optimization Guard!

Strictly DEV-only (`DataClassification::AnonymizedExternalOk`, `teacher_calls = 0`, `0%` VAL/lockbox overlap).
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass
import json
import math
import random
import time
from typing import Any, Callable, Sequence

import colab_rsi_core as core

META_SYSTEM_PROMPT = (
    "You are an expert Python/algorithmic performance engineer optimizing hot loops inside an RSI engine. "
    "Emit ONLY the complete optimized Python 3 function inside a single ```python code block with ZERO prose or comments. "
    "You may use Python standard library modules (`math`, `bisect`, `collections`, `itertools`, `heapq`, `array`, `functools`)."
)


@dataclass(frozen=True)
class OptTask:
    task_id: str
    split: str
    fn_name: str
    prompt: str
    slow_code: str
    fast_ref_code: str
    test_cases: tuple[tuple[Any, ...], ...]
    bench_args: tuple[Any, ...]
    min_speedup: float = 1.20
    atol: float = 1e-5


def _values_close(a: Any, b: Any, atol: float = 1e-5) -> bool:
    if isinstance(a, float) or isinstance(b, float):
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            return math.isfinite(float(a)) and math.isfinite(float(b)) and abs(float(a) - float(b)) <= atol
        return False
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_values_close(x, y, atol) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a.keys()) == set(b.keys()) and all(_values_close(a[k], b[k], atol) for k in a)
    return a == b


def verify_and_bench_opt(
    task: OptTask,
    raw_text: str,
    *,
    bench_iters: int = 3,
    case_timeout_secs: int = 2,
    bench_timeout_secs: int = 5,
) -> tuple[bool, float, str]:
    code = core.extract_python_code(raw_text)
    ok_ast, err_ast = core.audit_python_ast(code, task.fn_name)
    if not ok_ast:
        return False, 0.0, err_ast

    ns_slow: dict[str, Any] = {"__builtins__": __builtins__}
    ns_cand: dict[str, Any] = {"__builtins__": __builtins__}
    exec(compile(task.slow_code, "<slow_ref>", "exec"), ns_slow, ns_slow)  # noqa: S102
    try:
        with core.time_limit(case_timeout_secs):
            exec(compile(code, "<cand_opt>", "exec"), ns_cand, ns_cand)  # noqa: S102
    except Exception as exc:  # noqa: BLE001
        return False, 0.0, f"import_err:{type(exc).__name__}: {exc}"

    slow_fn = ns_slow[task.fn_name]
    cand_fn = ns_cand.get(task.fn_name)
    if not callable(cand_fn):
        return False, 0.0, "not_callable"

    # 1. Exact correctness check across all edge-case test inputs (deep-copied so in-place mutation never leaks)
    for idx, args in enumerate(task.test_cases):
        expected = slow_fn(*copy.deepcopy(args))
        cand_args = copy.deepcopy(args)
        try:
            with core.time_limit(case_timeout_secs):
                got = cand_fn(*cand_args)
        except Exception as exc:  # noqa: BLE001
            return False, 0.0, f"case_{idx}_err:{type(exc).__name__}: {exc}"
        if not _values_close(got, expected, atol=task.atol):
            return False, 0.0, f"case_{idx}_mismatch: expected={expected!r} got={got!r}"

    # 2. Exact parity + live wall-clock benchmark on large workload (deep-copied outside timing window!)
    exp_b = slow_fn(*copy.deepcopy(task.bench_args))
    cand_bench_args = copy.deepcopy(task.bench_args)
    try:
        with core.time_limit(bench_timeout_secs):
            got_b = cand_fn(*cand_bench_args)
    except Exception as exc:  # noqa: BLE001
        return False, 0.0, f"bench_err:{type(exc).__name__}: {exc}"
    if not _values_close(got_b, exp_b, atol=task.atol):
        return False, 0.0, "bench_parity_mismatch"

    t_slow_runs = []
    t_cand_runs = []
    for _ in range(bench_iters):
        slow_in = copy.deepcopy(task.bench_args)
        t0 = time.perf_counter()
        slow_fn(*slow_in)
        t_slow_runs.append(time.perf_counter() - t0)

        cand_in = copy.deepcopy(task.bench_args)
        try:
            with core.time_limit(bench_timeout_secs):
                t1 = time.perf_counter()
                cand_fn(*cand_in)
                t_cand_runs.append(time.perf_counter() - t1)
        except Exception as exc:  # noqa: BLE001
            return False, 0.0, f"bench_err:{type(exc).__name__}: {exc}"

    slow_med = sorted(t_slow_runs)[len(t_slow_runs) // 2]
    cand_med = max(1e-9, sorted(t_cand_runs)[len(t_cand_runs) // 2])
    speedup = slow_med / cand_med
    if speedup < task.min_speedup:
        return False, round(speedup, 3), f"too_slow:speedup={speedup:.2f}x<{task.min_speedup:.2f}x"
    return True, round(speedup, 3), "ok"


def build_meta_rsi_tasks() -> tuple[list[OptTask], list[OptTask]]:
    """4 Search/Train RSI Core Optimizations + 4 Disjoint Held-Out Guard RSI/Inference Optimizations."""
    rng = random.Random(2029070301)

    # --- TRAIN 1: O(N^2) -> O(N) RSI lineage deduplicator ---
    t1_slow = """def dedup_lineage_fps(fps: list[str], prior: list[str]) -> list[str]:
    out = []
    for fp in fps:
        if fp in prior:
            continue
        if fp in out:
            continue
        out.append(fp)
    return out
"""
    t1_fast = """def dedup_lineage_fps(fps: list[str], prior: list[str]) -> list[str]:
    seen = set(prior)
    out = []
    for fp in fps:
        if fp not in seen:
            seen.add(fp)
            out.append(fp)
    return out
"""
    t1_bench_fps = [f"fp_{rng.randint(0, 1800)}" for _ in range(2500)]
    t1_bench_prior = [f"fp_{i}" for i in range(900)]
    t1 = OptTask(
        "meta_train_lineage_dedup", "train", "dedup_lineage_fps",
        f"Optimize this O(N*M) RSI lineage deduplication function to O(N+M) while preserving exact output order:\n```python\n{t1_slow}```",
        t1_slow, t1_fast,
        ((["a", "b", "a", "c"], ["b"]), ([], ["x"]), (["z", "z", "y"], [])),
        (t1_bench_fps, t1_bench_prior),
        min_speedup=2.0,
    )

    # --- TRAIN 2: O(N*K) -> O(N) sliding window surprise mean ---
    t2_slow = """def sliding_surprise_sums(nlls: list[float], k: int) -> list[float]:
    if k <= 0 or k > len(nlls):
        return []
    out = []
    for i in range(len(nlls) - k + 1):
        s = 0.0
        for j in range(i, i + k):
            s += nlls[j]
        out.append(s)
    return out
"""
    t2_fast = """def sliding_surprise_sums(nlls: list[float], k: int) -> list[float]:
    if k <= 0 or k > len(nlls):
        return []
    cur = sum(nlls[:k])
    out = [cur]
    for i in range(k, len(nlls)):
        cur += nlls[i] - nlls[i - k]
        out.append(cur)
    return out
"""
    t2_bench = ([rng.uniform(0.1, 4.0) for _ in range(3000)], 200)
    t2 = OptTask(
        "meta_train_sliding_surprise", "train", "sliding_surprise_sums",
        f"Optimize this O(N*K) sliding-window surprise sum kernel to O(N) with exact float parity (atol=1e-5):\n```python\n{t2_slow}```",
        t2_slow, t2_fast,
        (([1.0, 2.0, 3.0, 4.0], 2), ([5.0], 2), ([1.5, 2.5, 3.5], 3)),
        t2_bench,
        min_speedup=2.0,
    )

    # --- TRAIN 3: O(N^2) -> O(N) char-3gram cosine router dot product ---
    t3_slow = """def sparse_cosine_pairs(vec_a: list[tuple[str, float]], vec_b: list[tuple[str, float]]) -> float:
    dot = 0.0
    for ka, va in vec_a:
        for kb, vb in vec_b:
            if ka == kb:
                dot += va * vb
    return dot
"""
    t3_fast = """def sparse_cosine_pairs(vec_a: list[tuple[str, float]], vec_b: list[tuple[str, float]]) -> float:
    if len(vec_a) > len(vec_b):
        vec_a, vec_b = vec_b, vec_a
    mb = dict(vec_b)
    return sum(va * mb[ka] for ka, va in vec_a if ka in mb)
"""
    va_b = [(f"g{i}", rng.uniform(0.01, 1.0)) for i in range(600)]
    vb_b = [(f"g{i * 2}", rng.uniform(0.01, 1.0)) for i in range(600)]
    t3 = OptTask(
        "meta_train_sparse_cosine", "train", "sparse_cosine_pairs",
        f"Optimize this O(|A|*|B|) sparse skill-router dot product to O(|A|+|B|) (keys within each list are unique):\n```python\n{t3_slow}```",
        t3_slow, t3_fast,
        (([("abc", 0.5), ("bcd", 0.5)], [("bcd", 0.4), ("xyz", 0.9)]), ([], [("a", 1.0)])),
        (va_b, vb_b),
        min_speedup=2.0,
    )

    # --- TRAIN 4: O(N^2) -> O(N log N) exact paired bootstrap / rank-percentile count ---
    t4_slow = """def count_pairs_below_gap(scores: list[int], targets: list[int]) -> list[int]:
    out = []
    for t in targets:
        c = 0
        for s in scores:
            if s <= t:
                c += 1
        out.append(c)
    return out
"""
    t4_fast = """import bisect

def count_pairs_below_gap(scores: list[int], targets: list[int]) -> list[int]:
    ss = sorted(scores)
    return [bisect.bisect_right(ss, t) for t in targets]
"""
    t4_bench = ([rng.randint(0, 5000) for _ in range(1500)], [rng.randint(0, 5000) for _ in range(1500)])
    t4 = OptTask(
        "meta_train_rank_count", "train", "count_pairs_below_gap",
        f"Optimize this O(|scores|*|targets|) paired score rank counter to O((N+M) log N):\n```python\n{t4_slow}```",
        t4_slow, t4_fast,
        (([5, 1, 3, 3], [0, 3, 5, 9]), ([], [1, 2])),
        t4_bench,
        min_speedup=2.0,
    )

    # --- GUARD 1 (Unseen): O(N^2) -> O(N) repair-diff token overlap counter ---
    g1_slow = """def count_novel_repair_tokens(prev_tokens: list[int], new_tokens: list[int]) -> int:
    novel = 0
    for tok in new_tokens:
        if tok not in prev_tokens:
            novel += 1
    return novel
"""
    g1_fast = """def count_novel_repair_tokens(prev_tokens: list[int], new_tokens: list[int]) -> int:
    ps = set(prev_tokens)
    return sum(1 for tok in new_tokens if tok not in ps)
"""
    g1 = OptTask(
        "meta_guard_repair_novel_tokens", "guard", "count_novel_repair_tokens",
        f"Optimize this O(N*M) repair-diff novel token counter to O(N+M):\n```python\n{g1_slow}```",
        g1_slow, g1_fast,
        (([1, 2, 3], [2, 3, 4, 4, 5]), ([], [1, 2]), ([1], [1, 1])),
        ([rng.randint(0, 4000) for _ in range(2000)], [rng.randint(0, 6000) for _ in range(2000)]),
        min_speedup=2.0,
    )

    # --- GUARD 2 (Unseen): O(N^2) -> O(N) KV-cache LRU eviction simulation ---
    g2_slow = """def kv_cache_hit_count(requests: list[int], capacity: int) -> int:
    if capacity <= 0:
        return 0
    cache = []
    hits = 0
    for key in requests:
        if key in cache:
            hits += 1
            cache.remove(key)
            cache.append(key)
        else:
            if len(cache) >= capacity:
                cache.pop(0)
            cache.append(key)
    return hits
"""
    g2_fast = """from collections import OrderedDict

def kv_cache_hit_count(requests: list[int], capacity: int) -> int:
    if capacity <= 0:
        return 0
    cache = OrderedDict()
    hits = 0
    for key in requests:
        if key in cache:
            hits += 1
            cache.move_to_end(key)
        else:
            if len(cache) >= capacity:
                cache.popitem(last=False)
            cache[key] = True
    return hits
"""
    g2 = OptTask(
        "meta_guard_kv_lru_sim", "guard", "kv_cache_hit_count",
        f"Optimize this O(N*C) KV-cache LRU hit counter to O(N) using OrderedDict:\n```python\n{g2_slow}```",
        g2_slow, g2_fast,
        (([1, 2, 1, 3, 2, 4, 1], 2), ([1, 1, 1], 1), ([1, 2], 0)),
        ([rng.randint(0, 1200) for _ in range(4500)], 600),
        min_speedup=2.0,
    )

    # --- GUARD 3 (Unseen): O(N^2) -> O(N) prefix-range sum queries for budget ledger ---
    g3_slow = """def ledger_range_totals(secs: list[float], queries: list[tuple[int, int]]) -> list[float]:
    out = []
    for lo, hi in queries:
        s = 0.0
        for i in range(lo, hi):
            s += secs[i]
        out.append(s)
    return out
"""
    g3_fast = """def ledger_range_totals(secs: list[float], queries: list[tuple[int, int]]) -> list[float]:
    pref = [0.0] * (len(secs) + 1)
    acc = 0.0
    for i, v in enumerate(secs):
        acc += v
        pref[i + 1] = acc
    return [pref[hi] - pref[lo] for lo, hi in queries]
"""
    g3_secs = [rng.uniform(0.5, 50.0) for _ in range(2000)]
    g3_qs = [(a := rng.randint(0, 1000), a + rng.randint(50, 950)) for _ in range(1500)]
    g3 = OptTask(
        "meta_guard_ledger_prefix", "guard", "ledger_range_totals",
        f"Optimize this O(Q*N) budget-ledger range-sum function to O(N+Q) using prefix sums (atol=1e-5):\n```python\n{g3_slow}```",
        g3_slow, g3_fast,
        (([1.0, 2.5, 3.5, 4.0], [(0, 2), (1, 4), (2, 2)]), ([10.0], [(0, 1)])),
        (g3_secs, g3_qs),
        min_speedup=2.0,
    )

    # --- GUARD 4 (Unseen): O(N*M) -> O(N+M) top-k weighted skill score selector ---
    g4_slow = """def topk_skill_indices(scores: list[float], k: int) -> list[int]:
    if k <= 0 or not scores:
        return []
    k = min(k, len(scores))
    used = []
    out = []
    for _ in range(k):
        best_i = -1
        best_v = -1e300
        for i, v in enumerate(scores):
            if i in used:
                continue
            if v > best_v:
                best_v = v
                best_i = i
        used.append(best_i)
        out.append(best_i)
    return out
"""
    g4_fast = """import heapq

def topk_skill_indices(scores: list[float], k: int) -> list[int]:
    if k <= 0 or not scores:
        return []
    k = min(k, len(scores))
    top = heapq.nlargest(k, range(len(scores)), key=lambda i: (scores[i], -i))
    return top
"""
    g4 = OptTask(
        "meta_guard_topk_skills", "guard", "topk_skill_indices",
        f"Optimize this O(K*N) top-k skill index selector to O(N log K) (ties broken by smaller index):\n```python\n{g4_slow}```",
        g4_slow, g4_fast,
        (([0.2, 0.9, 0.5, 0.9, 0.1], 3), ([1.0], 5), ([1.0, 2.0], 0)),
        ([rng.uniform(0.0, 1000.0) for _ in range(3000)], 120),
        min_speedup=2.0,
    )

    return [t1, t2, t3, t4], [g1, g2, g3, g4]


def run_self_test() -> int:
    core.self_test_core()
    train_t, guard_t = build_meta_rsi_tasks()
    speedups = {}
    for t in train_t + guard_t:
        ok, sp, msg = verify_and_bench_opt(t, f"```python\n{t.fast_ref_code}\n```", bench_iters=3)
        assert ok, f"Fast ref failed on {t.task_id}: {msg}"
        ok_slow, _, _ = verify_and_bench_opt(t, f"```python\n{t.slow_code}\n```", bench_iters=1)
        assert not ok_slow, f"Slow ref unexpectedly beat speedup gate on {t.task_id}"
        speedups[t.task_id] = sp
    print(json.dumps({"pillar": "meta_rsi_optimizer", "self_test": "PASS", "ref_speedups": speedups}))
    return 0


def run_meta_rsi_experiment(args: argparse.Namespace) -> int:
    import torch

    t0 = time.perf_counter()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2) if torch.cuda.is_available() else 0.0
    model_id = core.select_model_for_vram(args.model, vram_gb)
    print(f"[pillar3_meta_rsi] gpu={gpu_name} ({vram_gb}GB) model={model_id}", flush=True)

    train_tasks, guard_tasks = build_meta_rsi_tasks()
    tok, model, lora_cfg = core.load_hf_peft_host(model_id, initial_adapter="init_stub")

    # 1. Baseline G0 on Held-Out Meta-RSI Guard
    g0_guard_raw = core.generate_batch(
        tok, model, [t.prompt for t in guard_tasks], system_prompt=META_SYSTEM_PROMPT,
        adapter_name=None, temperature=0.0, batch_size=args.eval_batch_size,
    )
    g0_guard_res = [verify_and_bench_opt(t, r) for t, r in zip(guard_tasks, g0_guard_raw)]
    print(
        f"[pillar3_meta_rsi] G0 guard pass={sum(1 for x in g0_guard_res if x[0])}/{len(guard_tasks)} "
        f"speedups={[x[1] for x in g0_guard_res]}",
        flush=True,
    )

    # 2. G0 searches & self-repairs code optimizations on Train RSI Core tasks (teacher_calls = 0)
    verified_pairs: list[tuple[str, str]] = []
    train_speedups: dict[str, float] = {}
    s0_raw = core.generate_batch(
        tok, model, [t.prompt for t in train_tasks], system_prompt=META_SYSTEM_PROMPT,
        adapter_name=None, temperature=0.0, batch_size=args.eval_batch_size,
    )
    pending: list[tuple[OptTask, str, str]] = []
    for t, raw in zip(train_tasks, s0_raw):
        ok, sp, msg = verify_and_bench_opt(t, raw)
        if ok:
            train_speedups[t.task_id] = sp
            verified_pairs.append((t.prompt, f"```python\n{core.extract_python_code(raw)}\n```"))
        else:
            pending.append((t, core.extract_python_code(raw), msg))

    for turn in range(1, args.repair_turns + 1):
        if not pending:
            break
        rprompts = [
            f"{t.prompt}\n\nYour previous optimization failed gate ({err}):\n```python\n{prev[:1200]}\n```\n"
            "Fix correctness and algorithmic complexity so it runs >= 2x faster than the naive version. "
            "Emit ONLY the complete Python function inside a ```python block."
            for t, prev, err in pending
        ]
        outs = core.generate_batch(
            tok, model, rprompts, system_prompt=META_SYSTEM_PROMPT,
            adapter_name=None, temperature=0.75 + 0.1 * turn, batch_size=args.eval_batch_size,
        )
        nxt: list[tuple[OptTask, str, str]] = []
        for (t, _, _), raw in zip(pending, outs):
            ok, sp, msg = verify_and_bench_opt(t, raw)
            if ok:
                train_speedups[t.task_id] = sp
                verified_pairs.append((t.prompt, f"```python\n{core.extract_python_code(raw)}\n```"))
            else:
                nxt.append((t, core.extract_python_code(raw), msg))
        pending = nxt

    # 3. Consolidate verified code-optimization traces into G1_meta
    tr_stats = core.train_kl_lora_adapter(
        tok, model, lora_cfg,
        adapter_name="g1_meta_opt",
        pairs=verified_pairs,
        init_from_adapter=None,
        system_prompt=META_SYSTEM_PROMPT,
        max_steps=args.max_steps,
        grad_accum=2,
        lr=args.lr,
        kl_beta=args.kl_beta,
        surprise_alpha=0.5,
        seed=args.seed + 707,
    )

    # 4. Evaluate G1_meta on Held-Out Meta-RSI Guard
    if verified_pairs:
        g1_guard_raw = core.generate_batch(
            tok, model, [t.prompt for t in guard_tasks], system_prompt=META_SYSTEM_PROMPT,
            adapter_name="g1_meta_opt", temperature=0.0, batch_size=args.eval_batch_size,
        )
        g1_guard_res = [verify_and_bench_opt(t, r) for t, r in zip(guard_tasks, g1_guard_raw)]
    else:
        g1_guard_res = list(g0_guard_res)

    g0_ok = [x[0] for x in g0_guard_res]
    g1_ok = [x[0] for x in g1_guard_res]
    wins = sum(1 for a, b in zip(g0_ok, g1_ok) if (not a) and b)
    losses = sum(1 for a, b in zip(g0_ok, g1_ok) if a and (not b))

    def _geomean(vals: Sequence[float]) -> float:
        pos = [max(1.0, v) for v in vals]
        return round(math.exp(sum(math.log(v) for v in pos) / max(1, len(pos))), 3)

    result = {
        "pillar": "pillar3_second_order_meta_rsi",
        "model": model_id,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "teacher_calls": 0,
        "train_solved": len(verified_pairs),
        "train_total": len(train_tasks),
        "train_speedups": train_speedups,
        "train": tr_stats,
        "guard_total": len(guard_tasks),
        "g0_passed": sum(g0_ok),
        "g1_meta_passed": sum(g1_ok),
        "g0_guard_speedups": {t.task_id: r[1] for t, r in zip(guard_tasks, g0_guard_res)},
        "g1_guard_speedups": {t.task_id: r[1] for t, r in zip(guard_tasks, g1_guard_res)},
        "g0_geomean_speedup": _geomean([r[1] if r[0] else 1.0 for r in g0_guard_res]),
        "g1_meta_geomean_speedup": _geomean([r[1] if r[0] else 1.0 for r in g1_guard_res]),
        "wins": wins,
        "losses": losses,
        "net": wins - losses,
        "mcnemar_p1": round(core.exact_mcnemar_p1(wins, losses), 6),
        "total_secs": round(time.perf_counter() - t0, 2),
    }
    print("__RSI_DEV_RESULT__:" + json.dumps(result, sort_keys=True), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--model", default="auto")
    ap.add_argument("--seed", type=int, default=2029070301)
    ap.add_argument("--repair-turns", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--kl-beta", type=float, default=0.04)
    ap.add_argument("--eval-batch-size", type=int, default=4)
    args = ap.parse_args()
    if args.self_test:
        return run_self_test()
    return run_meta_rsi_experiment(args)


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Self-contained DEV-only Cross-Model Sleep-Consolidation Ablation Worker for `colab-gpu-pool`.

Strictly DEV-only (`DataClassification::AnonymizedExternalOk`, `teacher_calls = 0`, `0%` VAL/lockbox
overlap). Evaluates `G0` -> self-repair (`DEV_SEARCH`) -> KL-anchored surgical LoRA sleep
consolidation (uniform vs calibrated 16x G0-surprise weighting) -> held-out `DEV_GUARD` on 4
verifiable pure-Python algorithmic systems task families.
"""

from __future__ import annotations

import argparse
import ast
import bisect
from dataclasses import dataclass
import gc
import heapq
import json
import math
import random
import re
import time
from typing import Any, Callable, Sequence

SYSTEM_PROMPT = (
    "You are an expert algorithms & systems engineer. "
    "Emit ONLY the complete Python 3 function inside a single ```python code block with ZERO prose or comments."
)

_CODE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S | re.I)
_FORBIDDEN_IMPORTS = frozenset({"os", "sys", "subprocess", "socket", "shutil", "pathlib", "ctypes", "importlib"})


@dataclass(frozen=True)
class DevTask:
    task_id: str
    family: str
    fn_name: str
    prompt: str
    ref_code: str
    cases: tuple[tuple[tuple[Any, ...], Any], ...]


def extract_python_code(raw: str) -> str:
    m = _CODE_RE.search(raw)
    if m:
        return m.group(1).strip()
    return raw.strip()


def audit_python_ast(code: str, fn_name: str) -> tuple[bool, str]:
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"SyntaxError: {exc.msg} (line {exc.lineno})"
    has_fn = False
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == fn_name:
            has_fn = True
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in _FORBIDDEN_IMPORTS:
                    return False, f"Forbidden import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if mod in _FORBIDDEN_IMPORTS:
                return False, f"Forbidden import: {mod}"
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in {"eval", "exec", "open", "__import__", "compile"}:
                return False, f"Forbidden builtin: {node.func.id}"
    if not has_fn:
        return False, f"Missing required function `def {fn_name}(...)`"
    return True, ""


def verify_task(task: DevTask, raw_text: str) -> tuple[bool, str]:
    code = extract_python_code(raw_text)
    ok_ast, err_ast = audit_python_ast(code, task.fn_name)
    if not ok_ast:
        return False, err_ast
    ns: dict[str, Any] = {"__builtins__": __builtins__}
    try:
        exec(compile(code, "<candidate>", "exec"), ns, ns)  # noqa: S102
    except Exception as exc:  # noqa: BLE001
        return False, f"Runtime error on import: {type(exc).__name__}: {exc}"
    fn = ns.get(task.fn_name)
    if not callable(fn):
        return False, f"`{task.fn_name}` is not callable"
    for idx, (args, expected) in enumerate(task.cases):
        try:
            got = fn(*args)
        except Exception as exc:  # noqa: BLE001
            return False, f"Case {idx} raised {type(exc).__name__}: {exc} on args={args!r}"
        if got != expected:
            return False, f"Case {idx} wrong answer: expected {expected!r}, got {got!r} on args={args!r}"
    return True, ""


def _gen_weighted_interval_gap(rng: random.Random, task_id: str) -> DevTask:
    gap = rng.randint(2, 6)
    bonus = rng.randint(1, 5)
    fn_name = "solve_weighted_interval_gap"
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
    for ci in range(12):
        k = rng.randint(4, 14) if ci > 0 else 0
        ivs = []
        for _ in range(k):
            s = rng.randint(0, 25)
            e = s + rng.randint(1, 8)
            w = rng.randint(1, 20)
            ivs.append((s, e, w))
        cases.append(((ivs,), ref_fn(ivs)))
    ex = "\n".join(f"  Example {i + 1}: {fn_name}({c[0][0]!r}) == {c[1]!r}" for i, c in enumerate(cases[1:3]))
    prompt = (
        f"Task ID: {task_id}\n"
        f"Implement `def {fn_name}(intervals: list[tuple[int, int, int]]) -> int:`.\n"
        f"Each tuple `(start, end, weight)` is a half-open job (`start < end`). "
        f"Select a subset of jobs maximizing total value such that for any two selected jobs with `end_i <= start_j`, "
        f"we strictly satisfy `start_j - end_i >= {gap}` (mandatory cooldown gap `{gap}`). "
        f"Additionally, any selected job with duration `end - start >= 4` earns a flat bonus `+{bonus}` added to its weight.\n"
        f"Return `0` for an empty list.\n\nPublic examples:\n{ex}"
    )
    return DevTask(task_id, "weighted_interval_gap", fn_name, prompt, ref_code, tuple(cases))


def _gen_parity_shortest_path(rng: random.Random, task_id: str) -> DevTask:
    req_parity = rng.choice([0, 1])
    k_mod = rng.choice([3, 4])
    penalty = rng.randint(2, 7)
    fn_name = "solve_parity_shortest_path"
    ref_code = f"""import heapq

def {fn_name}(n: int, edges: list[tuple[int, int, int]]) -> int:
    adj = [[] for _ in range(n)]
    for u, v, w in edges:
        adj[u].append((v, w))
    INF = 10**18
    dist = [[INF] * (2 * {k_mod}) for _ in range(n)]
    dist[0][0] = 0
    pq = [(0, 0, 0, 0)]
    while pq:
        d, u, par, step_m = heapq.heappop(pq)
        st = par * {k_mod} + step_m
        if d != dist[u][st]:
            continue
        for v, w in adj[u]:
            npar = par ^ 1
            nstep = (step_m + 1) % {k_mod}
            extra = {penalty} if nstep == 0 else 0
            nd = d + w + extra
            nst = npar * {k_mod} + nstep
            if nd < dist[v][nst]:
                dist[v][nst] = nd
                heapq.heappush(pq, (nd, v, npar, nstep))
    best = min(dist[n - 1][{req_parity} * {k_mod} + r] for r in range({k_mod}))
    return -1 if best >= INF else best
"""
    ns: dict[str, Any] = {}
    exec(ref_code, ns, ns)  # noqa: S102
    ref_fn = ns[fn_name]
    cases = []
    for _ in range(12):
        n = rng.randint(4, 9)
        m = rng.randint(n, n * 3)
        edges = [(rng.randint(0, n - 1), rng.randint(0, n - 1), rng.randint(1, 15)) for _ in range(m)]
        cases.append(((n, edges), ref_fn(n, edges)))
    p_word = "even" if req_parity == 0 else "odd"
    ex = "\n".join(f"  Example {i + 1}: {fn_name}({c[0][0]}, {c[0][1]!r}) == {c[1]!r}" for i, c in enumerate(cases[:2]))
    prompt = (
        f"Task ID: {task_id}\n"
        f"Implement `def {fn_name}(n: int, edges: list[tuple[int, int, int]]) -> int:`.\n"
        f"Given a directed weighted graph on nodes `0..n-1` (`edges` are `(u, v, w)` with `w >= 1`), "
        f"find the minimum cost walk from `0` to `n - 1` using an **{p_word}** total number of edges (revisiting nodes/edges is allowed). "
        f"Every `{k_mod}`-th edge traversed along the walk (i.e. edges #`{k_mod}`, #`{2*k_mod}`, ...) incurs an extra toll `+{penalty}`.\n"
        f"Return `-1` if no valid walk exists.\n\nPublic examples:\n{ex}"
    )
    return DevTask(task_id, "parity_shortest_path", fn_name, prompt, ref_code, tuple(cases))


def _gen_sliding_subarray_mod(rng: random.Random, task_id: str) -> DevTask:
    mod_m = rng.randint(4, 9)
    rem_r = rng.randint(0, mod_m - 1)
    l_min = rng.randint(2, 4)
    l_max = l_min + rng.randint(2, 5)
    fn_name = "solve_sliding_subarray_mod"
    ref_code = f"""def {fn_name}(nums: list[int]) -> int:
    n = len(nums)
    pref = [0] * (n + 1)
    for i, x in enumerate(nums):
        pref[i + 1] = pref[i] + x
    best = None
    for j in range({l_min}, n + 1):
        lo = max(0, j - {l_max})
        hi = j - {l_min}
        for i in range(lo, hi + 1):
            s = pref[j] - pref[i]
            if s % {mod_m} == {rem_r}:
                if best is None or s > best:
                    best = s
    return -10**18 if best is None else best
"""
    ns: dict[str, Any] = {}
    exec(ref_code, ns, ns)  # noqa: S102
    ref_fn = ns[fn_name]
    cases = []
    for _ in range(12):
        n = rng.randint(l_min, 24)
        nums = [rng.randint(-15, 20) for _ in range(n)]
        cases.append(((nums,), ref_fn(nums)))
    ex = "\n".join(f"  Example {i + 1}: {fn_name}({c[0][0]!r}) == {c[1]!r}" for i, c in enumerate(cases[:2]))
    prompt = (
        f"Task ID: {task_id}\n"
        f"Implement `def {fn_name}(nums: list[int]) -> int:`.\n"
        f"Find the maximum sum of any contiguous subarray `nums[i:j]` whose length satisfies "
        f"`{l_min} <= j - i <= {l_max}` AND whose sum satisfies `sum(nums[i:j]) % {mod_m} == {rem_r}` "
        f"(using Python's non-negative `%` remainder in `0..{mod_m - 1}`).\n"
        f"If no such subarray exists, return `-10**18`.\n\nPublic examples:\n{ex}"
    )
    return DevTask(task_id, "sliding_subarray_mod", fn_name, prompt, ref_code, tuple(cases))


def _gen_bitpack_crc_fold(rng: random.Random, task_id: str) -> DevTask:
    rot = rng.randint(3, 13)
    poly = rng.choice([0xEDB88320, 0x82F63B78, 0xA001B1C3, 0x4C11DB7])
    salt = rng.randint(17, 251)
    fn_name = "solve_bitpack_crc_fold"
    ref_code = f"""def {fn_name}(words: list[int]) -> int:
    MASK32 = 0xFFFFFFFF
    acc = {salt} & MASK32
    for idx, w in enumerate(words):
        x = (w ^ (idx * 0x9E3779B1)) & MASK32
        hi = (x >> 16) & 0xFFFF
        lo = x & 0xFFFF
        swapped = ((lo << 16) | hi) & MASK32
        rot_v = ((swapped << {rot}) | (swapped >> (32 - {rot}))) & MASK32
        acc ^= rot_v
        for _ in range(4):
            if acc & 1:
                acc = ((acc >> 1) ^ {poly}) & MASK32
            else:
                acc = (acc >> 1) & MASK32
    return acc
"""
    ns: dict[str, Any] = {}
    exec(ref_code, ns, ns)  # noqa: S102
    ref_fn = ns[fn_name]
    cases = []
    for ci in range(12):
        k = 0 if ci == 0 else rng.randint(2, 16)
        words = [rng.randint(0, 0xFFFFFFFF) for _ in range(k)]
        cases.append(((words,), ref_fn(words)))
    ex = "\n".join(f"  Example {i + 1}: {fn_name}({c[0][0]!r}) == {c[1]!r}" for i, c in enumerate(cases[1:3]))
    prompt = (
        f"Task ID: {task_id}\n"
        f"Implement `def {fn_name}(words: list[int]) -> int:`.\n"
        f"All arithmetic is unsigned 32-bit (`& 0xFFFFFFFF`). Start with `acc = {salt}`.\n"
        f"For each index `idx` and word `w` in `words`:\n"
        f"1. `x = (w ^ (idx * 0x9E3779B1)) & 0xFFFFFFFF`.\n"
        f"2. Swap the low 16 bits and high 16 bits of `x` to form `swapped`.\n"
        f"3. Rotate `swapped` left by `{rot}` bits within 32 bits (`rot_v`), then set `acc ^= rot_v`.\n"
        f"4. Perform 4 LSB-first CRC steps: if `(acc & 1) == 1`, `acc = (acc >> 1) ^ 0x{poly:08X}`; else `acc = acc >> 1` (masked to 32 bits).\n"
        f"Return final `acc`.\n\nPublic examples:\n{ex}"
    )
    return DevTask(task_id, "bitpack_crc_fold", fn_name, prompt, ref_code, tuple(cases))


FAMILIES: tuple[Callable[[random.Random, str], DevTask], ...] = (
    _gen_weighted_interval_gap,
    _gen_parity_shortest_path,
    _gen_sliding_subarray_mod,
    _gen_bitpack_crc_fold,
)


def build_dev_splits(seed: int, n_search_per_fam: int, n_guard_per_fam: int) -> tuple[list[DevTask], list[DevTask]]:
    rng_s = random.Random(seed)
    rng_g = random.Random(seed + 777777)
    search_tasks: list[DevTask] = []
    guard_tasks: list[DevTask] = []
    for fi, gen in enumerate(FAMILIES):
        for i in range(n_search_per_fam):
            search_tasks.append(gen(rng_s, f"colab_dev_search_f{fi}_{i:02d}"))
        for i in range(n_guard_per_fam):
            guard_tasks.append(gen(rng_g, f"colab_dev_guard_f{fi}_{i:02d}"))
    return search_tasks, guard_tasks


def exact_mcnemar_p1(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    return sum(math.comb(n, k) for k in range(wins, n + 1)) / float(2**n)


def run_self_test() -> int:
    search_t, guard_t = build_dev_splits(2029010101, 2, 2)
    for t in search_t + guard_t:
        ok, err = verify_task(t, f"```python\n{t.ref_code}\n```")
        if not ok:
            raise AssertionError(f"Positive control failed on {t.task_id}: {err}")
        ok_bad, _ = verify_task(t, f"```python\ndef {t.fn_name}(*a): return 0\n```")
        if ok_bad:
            raise AssertionError(f"Stub control unexpectedly passed on {t.task_id}")
    print(json.dumps({"self_test": "PASS", "tasks_verified": len(search_t) + len(guard_t)}))
    return 0


def run_colab_ablation(args: argparse.Namespace) -> int:
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2) if torch.cuda.is_available() else 0.0
    print(f"[colab_dev] arm={args.arm} model={args.model} gpu={gpu_name} ({vram_gb}GB) alpha={args.surprise_alpha}", flush=True)

    search_tasks, guard_tasks = build_dev_splits(args.seed, args.n_search_per_family, args.n_guard_per_family)

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    base_model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    num_layers = int(getattr(base_model.config, "num_hidden_layers", 28))
    upper_layers = list(range(num_layers // 2, num_layers))
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj"],
        layers_to_transform=upper_layers,
    )
    model = get_peft_model(base_model, lora_cfg)
    model.eval()

    def generate_batch(prompts: Sequence[str], *, temperature: float = 0.0, max_new_tokens: int = 768, batch_size: int = 4) -> list[str]:
        outs: list[str] = []
        for i in range(0, len(prompts), batch_size):
            chunk = prompts[i : i + batch_size]
            texts = [
                tok.apply_chat_template(
                    [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": p}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for p in chunk
            ]
            enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=2048).to(model.device)
            in_len = enc["input_ids"].shape[1]
            with torch.no_grad():
                gen_kw: dict[str, Any] = {
                    "max_new_tokens": max_new_tokens,
                    "pad_token_id": tok.pad_token_id,
                    "eos_token_id": tok.eos_token_id,
                }
                if temperature > 0.0:
                    gen_kw.update({"do_sample": True, "temperature": temperature, "top_p": 0.95})
                else:
                    gen_kw["do_sample"] = False
                seq = model.generate(**enc, **gen_kw)
            for row in seq:
                outs.append(tok.decode(row[in_len:], skip_special_tokens=True))
            del enc, seq
            torch.cuda.empty_cache()
        return outs

    # 1. G0 baseline on DEV_GUARD (with LoRA disabled -> exact base model)
    t_g0 = time.perf_counter()
    with model.disable_adapter():
        g0_guard_raw = generate_batch([t.prompt for t in guard_tasks], temperature=0.0, batch_size=args.eval_batch_size)
    g0_guard_ok = [verify_task(t, r)[0] for t, r in zip(guard_tasks, g0_guard_raw)]
    print(f"[colab_dev] G0 DEV_GUARD={sum(g0_guard_ok)}/{len(g0_guard_ok)} in {time.perf_counter()-t_g0:.1f}s", flush=True)

    # 2. DEV self-repair search (Turn 0 greedy + Turn 1 feedback repair, teacher_calls=0)
    t_s = time.perf_counter()
    verified_pairs: list[tuple[str, str]] = []
    search_t0_solved = 0
    search_t1_recovered = 0
    with model.disable_adapter():
        s0_raw = generate_batch([t.prompt for t in search_tasks], temperature=0.0, batch_size=args.eval_batch_size)
    retry_tasks: list[tuple[DevTask, str, str]] = []
    for t, raw in zip(search_tasks, s0_raw):
        ok, err = verify_task(t, raw)
        if ok:
            search_t0_solved += 1
            verified_pairs.append((t.prompt, f"```python\n{extract_python_code(raw)}\n```"))
        else:
            retry_tasks.append((t, extract_python_code(raw), err))

    if retry_tasks:
        repair_prompts = [
            f"{t.prompt}\n\nYour previous attempt failed verification:\n```python\n{prev[:1200]}\n```\n"
            f"Verifier feedback: {err[:300]}\nFix the bug and emit ONLY the corrected Python function inside a ```python block."
            for t, prev, err in retry_tasks
        ]
        with model.disable_adapter():
            s1_raw = generate_batch(repair_prompts, temperature=0.7, batch_size=args.eval_batch_size)
        for (t, _, _), raw in zip(retry_tasks, s1_raw):
            ok, _ = verify_task(t, raw)
            if ok:
                search_t1_recovered += 1
                verified_pairs.append((t.prompt, f"```python\n{extract_python_code(raw)}\n```"))
    print(
        f"[colab_dev] DEV_SEARCH solved={len(verified_pairs)}/{len(search_tasks)} "
        f"(t0={search_t0_solved}, t1_rec={search_t1_recovered}) in {time.perf_counter()-t_s:.1f}s",
        flush=True,
    )

    # 3. KL-anchored LoRA Sleep Consolidation (G0 -> G1)
    t_tr = time.perf_counter()
    final_loss = 0.0
    mean_kl = 0.0
    executed_steps = 0
    if verified_pairs:
        model.train()
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
        trainable = [p for p in model.parameters() if p.requires_grad]

        def seq_logprobs(full_ids: torch.Tensor, p_len: int) -> torch.Tensor:
            # Chunked LM-head CE from hidden states so 152k-vocab float32 logits never OOM L4-24G.
            base = model.get_base_model()
            bb = getattr(base, "model", None) or getattr(base, "backbone", None)
            lm_head = getattr(base, "lm_head", None)
            if bb is not None and lm_head is not None:
                bb_out = bb(input_ids=full_ids, use_cache=False)
                hidden = bb_out.last_hidden_state if hasattr(bb_out, "last_hidden_state") else bb_out[0]
                comp_h = hidden[:, p_len - 1 : -1, :]
                targets = full_ids[:, p_len:]
                chunks = []
                for ci in range(0, comp_h.shape[1], 64):
                    ch_logits = lm_head(comp_h[:, ci : ci + 64, :]).float()
                    ch_tgt = targets[:, ci : ci + 64]
                    chunks.append(
                        -F.cross_entropy(ch_logits.reshape(-1, ch_logits.size(-1)), ch_tgt.reshape(-1), reduction="none")
                    )
                return torch.cat(chunks, dim=0) if chunks else torch.zeros((0,), device=full_ids.device, dtype=torch.float32)
            out = model(input_ids=full_ids, use_cache=False)
            logits = out.logits[:, p_len - 1 : -1, :].float()
            targets = full_ids[:, p_len:]
            return -F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="none")

        cached_ref: list[tuple[torch.Tensor, int, torch.Tensor]] = []
        eos = tok.eos_token or ""
        for p_txt, c_txt in verified_pairs:
            p_str = tok.apply_chat_template(
                [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": p_txt}],
                tokenize=False,
                add_generation_prompt=True,
            )
            p_ids = tok(p_str, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=1536)["input_ids"]
            f_ids = tok(p_str + c_txt + eos, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=2048)["input_ids"]
            p_len = int(p_ids.shape[1])
            if f_ids.shape[1] <= p_len + 1:
                continue
            with torch.no_grad(), model.disable_adapter():
                lp_r = seq_logprobs(f_ids.to(model.device), p_len).detach().cpu()
            cached_ref.append((f_ids, p_len, lp_r))
            torch.cuda.empty_cache()

        opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
        rng_tr = random.Random(args.seed + 99)
        rng_tr.shuffle(cached_ref)
        losses: list[float] = []
        kls: list[float] = []
        max_steps = min(args.max_steps, max(2, len(cached_ref)))
        for step in range(max_steps):
            opt.zero_grad(set_to_none=True)
            mb = [cached_ref[(step * args.grad_accum + j) % len(cached_ref)] for j in range(args.grad_accum)]
            s_loss = 0.0
            s_kl = 0.0
            for f_cpu, p_len, lp_r_cpu in mb:
                f_ids = f_cpu.to(model.device)
                lp_r = lp_r_cpu.to(model.device)
                lp_c = seq_logprobs(f_ids, p_len)
                if args.surprise_alpha > 0.0:
                    surp = torch.clamp(-lp_r.detach(), min=0.0, max=10.0)
                    w = torch.clamp(args.surprise_floor + args.surprise_alpha * surp, min=args.surprise_floor, max=args.surprise_cap)
                    w = w / w.mean().clamp_min(1e-6)
                    sft_nll = -(w * lp_c).mean()
                else:
                    sft_nll = -lp_c.mean()
                kl = (torch.exp(torch.clamp(lp_r - lp_c, -10.0, 10.0)) - (lp_r - lp_c) - 1.0).mean()
                loss = (sft_nll + args.kl_beta * kl) / float(len(mb))
                loss.backward()
                s_loss += float(loss.detach().cpu().item())
                s_kl += float(kl.detach().cpu().item()) / float(len(mb))
                del f_ids, lp_r, lp_c, sft_nll, kl, loss
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            losses.append(s_loss)
            kls.append(s_kl)
            torch.cuda.empty_cache()
        executed_steps = len(losses)
        final_loss = round(losses[-1], 6) if losses else 0.0
        mean_kl = round(sum(kls) / max(1, len(kls)), 6)
        del opt
        gc.collect()
        model.gradient_checkpointing_disable()
        model.config.use_cache = True
        model.eval()
        torch.cuda.empty_cache()
    train_secs = round(time.perf_counter() - t_tr, 2)
    print(f"[colab_dev] trained steps={executed_steps} loss={final_loss} kl={mean_kl} in {train_secs}s", flush=True)

    # 4. G1 held-out DEV_GUARD evaluation
    t_g1 = time.perf_counter()
    g1_guard_raw = generate_batch([t.prompt for t in guard_tasks], temperature=0.0, batch_size=args.eval_batch_size)
    g1_guard_ok = [verify_task(t, r)[0] for t, r in zip(guard_tasks, g1_guard_raw)]
    wins = sum(1 for a, b in zip(g0_guard_ok, g1_guard_ok) if (not a) and b)
    losses_cnt = sum(1 for a, b in zip(g0_guard_ok, g1_guard_ok) if a and (not b))
    p1 = round(exact_mcnemar_p1(wins, losses_cnt), 6)

    per_family = {}
    for fam in ("weighted_interval_gap", "parity_shortest_path", "sliding_subarray_mod", "bitpack_crc_fold"):
        idxs = [i for i, t in enumerate(guard_tasks) if t.family == fam]
        per_family[fam] = {
            "n": len(idxs),
            "g0": sum(g0_guard_ok[i] for i in idxs),
            "g1": sum(g1_guard_ok[i] for i in idxs),
        }

    result = {
        "arm": args.arm,
        "model": args.model,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "teacher_calls": 0,
        "optimizer_updates": executed_steps,
        "surprise_alpha": args.surprise_alpha,
        "surprise_floor": args.surprise_floor,
        "surprise_cap": args.surprise_cap,
        "kl_beta": args.kl_beta,
        "search_total": len(search_tasks),
        "search_t0_solved": search_t0_solved,
        "search_t1_recovered": search_t1_recovered,
        "search_verified_total": len(verified_pairs),
        "train_secs": train_secs,
        "final_loss": final_loss,
        "mean_kl": mean_kl,
        "guard_total": len(guard_tasks),
        "g0_passed": sum(g0_guard_ok),
        "g1_passed": sum(g1_guard_ok),
        "gain_pp": round(100.0 * (sum(g1_guard_ok) - sum(g0_guard_ok)) / max(1, len(guard_tasks)), 2),
        "wins": wins,
        "losses": losses_cnt,
        "net": wins - losses_cnt,
        "mcnemar_p1": p1,
        "per_family": per_family,
        "total_secs": round(time.perf_counter() - t0, 2),
    }
    print("__RSI_DEV_RESULT__:" + json.dumps(result, sort_keys=True), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--arm", default="dev_arm")
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    ap.add_argument("--seed", type=int, default=2029010101)
    ap.add_argument("--n-search-per-family", type=int, default=4)
    ap.add_argument("--n-guard-per-family", type=int, default=6)
    ap.add_argument("--max-steps", type=int, default=6)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--kl-beta", type=float, default=0.03)
    ap.add_argument("--surprise-alpha", type=float, default=0.0)
    ap.add_argument("--surprise-floor", type=float, default=0.25)
    ap.add_argument("--surprise-cap", type=float, default=4.0)
    ap.add_argument("--eval-batch-size", type=int, default=4)
    args = ap.parse_args()
    if args.self_test:
        return run_self_test()
    return run_colab_ablation(args)


if __name__ == "__main__":
    raise SystemExit(main())

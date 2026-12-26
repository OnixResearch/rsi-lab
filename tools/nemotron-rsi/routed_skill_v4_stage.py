"""Stage Runner for `Nemotron-RoutedSkill-RSI-v4` (Path A: In-Distribution Difficulty-Ladder `K = 4` Multi-Gen Routed LoRA SkillBank).

Implements all preregistered stages (`docs/prereg/nemotron-routed-skill-rsi-v4.md`):
  prepare-corpus -> data-lab -> baseline -> search-g1 -> data-lab -> train-and-gate-g1
  -> [STOP_DEV: dev-hold-seal]
  -> [CONTINUE: search-stage-b -> data-lab -> train-stage-b -> eval-stage-b -> [PROMOTE: blind-lockbox]]
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import live_fork_rsi_runner as lfr  # noqa: E402
import multi_spark_eval as mse  # noqa: E402
import routed_skill_router as rsr  # noqa: E402
import routed_skill_stage as rss1  # noqa: E402
import routed_skill_v2_stage as v2  # noqa: E402
import routed_skill_v4_tasks as t4  # noqa: E402
import sleep_scale_stage as sss  # noqa: E402
import sleep_scale_tasks as sst  # noqa: E402
import vllm_hot_lora as vhl  # noqa: E402

BASE_MODEL_DIR_DEFAULT = rss1.BASE_MODEL_DIR_DEFAULT
BASE_MODEL_ID_DEFAULT = rss1.BASE_MODEL_ID_DEFAULT
PARENT_ENDPOINT_DEFAULT = rss1.PARENT_ENDPOINT_DEFAULT
FORK_ENDPOINT_DEFAULT = rss1.FORK_ENDPOINT_DEFAULT
REMOTE_WORK_RS4 = f"{lfr.REMOTE_HOME}/nemotron-rsi-work/routed_skill_v4"
REMOTE_ADAPTERS_RS4 = f"{REMOTE_WORK_RS4}/adapters"

ALL_CIDS: tuple[int, ...] = (0, 1, 2, 3)
MAX_TRUNC_RATE = 0.05
MIN_DISTINCT_RATIO = 0.90
MIN_IN_FAMILY_ROUTE_RATE = 0.95
MIN_DEV_OOD_PROXY_ROUTE_RATE = 0.50
MAX_DEV_OOD_CAL_CHAT_ROUTE_RATE = 0.10
MIN_R1_R2_AGREEMENT = 0.95
MIN_R1_R2_COS = 0.85
MIN_ADMITTED_G1 = 2
MIN_UPGRADED_G2 = 2
MIN_CLUSTER_GATE_ROUTED = 4
MIN_RECOVERED_MISSES_PER_CLUSTER = 3
MAX_G1_TIER2_TURN0_RATE = 0.70
MAX_PLACEBO_EXEC_PASS_RATE = 0.05
MIN_DIFFICULTY_RATE = 0.15
MAX_DIFFICULTY_RATE = 0.70
DEFAULT_REPAIR_TEMP = 0.65
DEV_BUDGET_CAP_SECS = 7200.0
VAL_BUDGET_CAP_SECS = 7200.0
LOCKBOX_RESERVE_SECS = 2500.0


def lockbox_reserve_secs_for_cohorts(cohorts: int | None) -> float:
    """Scale blind-lockbox VAL budget reserve proportionally to cohort count (8 cohorts = 2,500s)."""
    if cohorts is None:
        return LOCKBOX_RESERVE_SECS
    return round(LOCKBOX_RESERVE_SECS * (max(1, int(cohorts)) / 8.0), 1)


def _system_prompt_for_ws(ws: Path) -> str:
    cfg = _load_run_cfg(ws)
    ladder = str(cfg.get("ladder", "t1_to_t2"))
    if ladder == "repo_t1_to_t2":
        import repofix_tasks as rt  # noqa: PLC0415

        return rt.REPOFIX_SYSTEM_PROMPT
    if ladder == "noble_t1_to_t2":
        import noble_v3_tasks as nt  # noqa: PLC0415

        return nt.NOBLE_V3_SYSTEM_PROMPT
    return sst.SS_SYSTEM_PROMPT
# Must comfortably exceed prompt (~1,500 tok) + SS_UNIFIED_MAX_TOKENS (4,096 tok) so valid non-truncated
# completions never trip VOID_TRAJ_TRUNCATED while fail_on_truncate stays strictly enabled.
TRAINER_MAX_SEQ_LEN = sst.SS_UNIFIED_MAX_TOKENS + 2048

# Canonical Tier-1 <-> Tier-2 cluster pairing for purity reporting (strictly post-hoc diagnostic; router is zero-label!)
_CANONICAL_PAIR_LABEL: dict[str, str] = {
    "ss_bv64_bitpack_merge_lanes": "pair_bitpack",
    "rs4_t2_bitpack_acc_nibble": "pair_bitpack",
    "rs33_t3_bitpack_keysched": "pair_bitpack",
    "rs69_t4_bitpack_sbox_cbc": "pair_bitpack",
    "ss_py_parity_shortest_path": "pair_parity",
    "rs4_t2_parity_hard_cost": "pair_parity",
    "rs33_t3_parity_heat_dijkstra": "pair_parity",
    "rs69_t4_parity_heat_cooldown": "pair_parity",
    "ss_py_sliding_subarray_mod": "pair_sliding",
    "rs4_t2_sliding_weighted": "pair_sliding",
    "rs7_t2_sliding_triphase": "pair_sliding",
    "rs33_t3_sliding_triphase_pos": "pair_sliding",
    "rs69_t4_sliding_quadphase_budget": "pair_sliding",
    "ss_py_dp_forbid_run": "pair_dp",
    "rs4_t2_dp_decay": "pair_dp",
    "rs33_t3_dp_quad_triphase": "pair_dp",
    "rs69_t4_dp_mod_skip_quad": "pair_dp",
    "repo_t1_ledger_holds": "pair_repo_ledger",
    "repo_t2_ledger_savepoints": "pair_repo_ledger",
    "repo_t1_dag_invalidation": "pair_repo_dag",
    "repo_t2_dag_cancellation": "pair_repo_dag",
    "repo_t1_quota_window": "pair_repo_quota",
    "repo_t2_quota_leases": "pair_repo_quota",
    "repo_t1_mvcc_snapshot": "pair_repo_mvcc",
    "repo_t2_mvcc_compaction": "pair_repo_mvcc",
    "noble_t1_ct_fold": "pair_noble_ct",
    "noble_t2_ct_tag_select": "pair_noble_ct",
    "noble_t1_tlv_frame": "pair_noble_wire",
    "noble_t2_tlv_stream": "pair_noble_wire",
    "noble_t1_q4_dot": "pair_noble_tensor",
    "noble_t2_q16_gemv_relu": "pair_noble_tensor",
    "noble_t1_slab_op": "pair_noble_state",
    "noble_t2_slab_batch": "pair_noble_state",
}


def _load_run_cfg(ws: Path) -> dict[str, Any]:
    cfg_path = ws / "run_config.json"
    if cfg_path.is_file():
        return json.loads(cfg_path.read_text(encoding="utf-8"))
    return {}


def _remote_paths(ws: Path) -> tuple[str, str, str]:
    cfg = _load_run_cfg(ws)
    tag = str(cfg.get("remote_tag", "routed_skill_v4"))
    work = f"{lfr.REMOTE_HOME}/nemotron-rsi-work/{tag}"
    return work, f"{work}/adapters", f"{lfr.REMOTE_HOME}/nemotron-rsi-work/code_{tag}"


def _use_hot_lora_parent(ws: Path) -> bool:
    return bool(_load_run_cfg(ws).get("hot_lora_parent", False))


def _model_arch(ws: Path) -> str:
    arch = str(_load_run_cfg(ws).get("model_arch", sss.DEFAULT_MODEL_ARCH))
    sss.think_token_ids_for_arch(arch)  # fail-closed on unsupported model_arch
    return arch


def _base_model_id(ws: Path) -> str:
    return str(_load_run_cfg(ws).get("base_model_id", BASE_MODEL_ID_DEFAULT))


def _base_model_dir(ws: Path) -> str:
    return str(_load_run_cfg(ws).get("base_model_dir", BASE_MODEL_DIR_DEFAULT))


def _trainer_image(ws: Path) -> str:
    return str(_load_run_cfg(ws).get("trainer_image", lfr.VLLM_IMAGE))


def _eval_endpoint(ws: Path) -> str:
    return PARENT_ENDPOINT_DEFAULT if _use_hot_lora_parent(ws) else FORK_ENDPOINT_DEFAULT


def _serve_targets(ws: Path) -> list[mse.SparkServeTarget]:
    """Return all configured always-warm serving Sparks (`gb10-node-1` + optional `--peer-endpoint` `gb10-node-3`)."""
    cfg = _load_run_cfg(ws)
    targets = [mse.SparkServeTarget(endpoint=PARENT_ENDPOINT_DEFAULT, ssh_host=lfr.PARENT_HOST)]
    peer_ep = str(cfg.get("peer_endpoint") or "").strip()
    peer_host = str(cfg.get("peer_host") or "").strip()
    if peer_ep:
        if not peer_host:
            raise mse.MultiSparkError("E_MULTI_SPARK_CONFIG", "peer_endpoint requires peer_host")
        targets.append(mse.SparkServeTarget(endpoint=peer_ep, ssh_host=peer_host))
    return targets


def _eval_endpoints(ws: Path) -> list[str]:
    if _use_hot_lora_parent(ws):
        return [t.endpoint for t in _serve_targets(ws)]
    return [FORK_ENDPOINT_DEFAULT]


def _enforce_dev_budget_cap(ws: Path, *, stage: str) -> float:
    """Fail closed immediately whenever cumulative DEV worker-seconds exceed `DEV_BUDGET_CAP_SECS`."""
    dev_secs_now, _ = v2._get_budget(ws)
    if dev_secs_now > DEV_BUDGET_CAP_SECS:
        if _use_hot_lora_parent(ws):
            try:
                _unload_fleet(ws)
            except Exception:
                pass
        raise rsr.RoutedSkillError(
            "VOID_BUDGET_EXCEEDED",
            f"DEV budget {dev_secs_now:.2f}s > {DEV_BUDGET_CAP_SECS:.1f}s after {stage}!",
        )
    return dev_secs_now


def _unload_fleet(ws: Path) -> dict[str, Any]:
    return mse.unload_fleet_adapters(_serve_targets(ws), base_model_id=_base_model_id(ws))


def _verify_fleet_parity(ws: Path, probe_prompts: Sequence[str], *, seed_base: int) -> list[dict[str, Any]]:
    eps = _eval_endpoints(ws)
    if len(eps) <= 1:
        return []
    arch = _model_arch(ws)
    base_mid = _base_model_id(ws)
    return mse.verify_fleet_b1_parity(
        eps,
        base_model_id=base_mid,
        probe_prompts=list(probe_prompts[:2]),
        generate_fn=lambda ep, mid, p, sd: sss._vllm_generate(ep, mid, p, temperature=0.0, seed=sd, model_arch=arch),
        seed_base=seed_base,
    )


def _eval_split_b1_sharded(
    endpoints: Sequence[str],
    base_model_id: str,
    tasks: Sequence[sst.SleepScaleTask],
    *,
    router: rsr.UnsupervisedSkillRouter | None = None,
    cyclic_shift_admitted: bool = False,
    seed: int = 20261207,
    model_arch: str = sss.DEFAULT_MODEL_ARCH,
) -> tuple[dict[str, Any], float]:
    """Run bit-exact `B = 1` split evaluation sharded across `1..N` verified Sparks; returns `(result, cum_worker_secs)`."""
    if len(endpoints) <= 1 or len(tasks) < 4:
        t0 = time.perf_counter()
        res = v2._eval_split_routed_v2(
            endpoints[0],
            base_model_id,
            tasks,
            router=router,
            cyclic_shift_admitted=cyclic_shift_admitted,
            seed=seed,
            max_workers=1,
            model_arch=model_arch,
        )
        return res, round(time.perf_counter() - t0, 2)

    shards = mse.shard_indices(len(tasks), len(endpoints))

    def _run_shard(ep: str, orig_idxs: list[int]) -> tuple[list[int], dict[str, Any], float]:
        ts = time.perf_counter()
        sub_tasks = [tasks[i] for i in orig_idxs]
        prompts = [t.format_prompt() for t in sub_tasks]
        decs = [
            router.route(p, cyclic_shift_admitted=cyclic_shift_admitted)
            if router is not None
            else rsr.RouteDecision(None, 0.0, (), "base_model")
            for p in prompts
        ]
        mids = [base_model_id if d.adapter_name == "base_model" else d.adapter_name for d in decs]
        resps = []
        for k in range(len(sub_tasks)):
            sss.reset_vllm_prefix_cache(ep)
            resps.append(
                sss._vllm_generate(ep, mids[k], prompts[k], temperature=0.0, seed=seed + orig_idxs[k], model_arch=model_arch)
            )
        verdicts = sst.verify_tasks_batch_fast(
            [(r.text, t) for r, t in zip(resps, sub_tasks)],
            max_workers=8,
        )
        sub_res = {
            "ok": [v.ok for v in verdicts],
            "routed_clusters": [d.cluster_id for d in decs],
            "trunc_flags": [r.finish_reason == "length" for r in resps],
            "think_counts": [sss.check_raw_think_token_ids(r.token_ids, model_arch=model_arch) for r in resps],
        }
        return orig_idxs, sub_res, round(time.perf_counter() - ts, 2)

    merged_inputs: list[tuple[list[int], dict[str, Any]]] = []
    cum_secs = 0.0
    with ThreadPoolExecutor(max_workers=len(endpoints)) as pool:
        futs = [pool.submit(_run_shard, ep, idxs) for ep, idxs in zip(endpoints, shards) if idxs]
        for fut in futs:
            idxs, sres, dt = fut.result()
            merged_inputs.append((idxs, sres))
            cum_secs += dt
    return mse.merge_sharded_eval_results(len(tasks), merged_inputs), round(cum_secs, 2)


def stage_b_cluster_has_sufficient_fixes(
    *,
    n_fixes: int,
    n_turn0: int,
    n_total: int,
    g1_admitted: bool,
    pos_all_solved: bool = False,
) -> bool:
    """Require >= 3 Stage-B fixes normally, or >= 2 when >= 3 total solves exist under --stage-b-pos-all-solved (or an admitted G1 parent solved >= 60% zero-shot)."""
    if int(n_fixes) >= MIN_RECOVERED_MISSES_PER_CLUSTER:
        return True
    if pos_all_solved and int(n_fixes) >= 2 and (int(n_fixes) + int(n_turn0)) >= MIN_RECOVERED_MISSES_PER_CLUSTER:
        return True
    if g1_admitted and int(n_total) > 0 and int(n_fixes) >= 2 and (float(n_turn0) / float(n_total)) >= 0.60:
        return True
    return False


def stage_b_frozen_cluster_admitted(*, net_vs_g0: int) -> bool:
    """Symmetric Stage-B cluster-gate admission for `frozen_G0`: require strict `net_vs_g0 > 0`
    (matching `G2`'s strict `upgraded = (net0 >= 0) and (net1 >= 0) and (net0 > 0 or net1 > 0)` bar)."""
    return int(net_vs_g0) > 0


def stage_b_control_eligibility(
    *,
    cid: int,
    fr_has_sufficient_t2_fixes: bool,
    fr_sft_count: int,
    pos_all_solved: bool,
    g2_eligible: bool,
    pl_sft_count: int,
    preflight_upgraded_cids: set[int] | None,
) -> tuple[bool, bool]:
    """Return `(frozen_eligible, placebo_eligible)` symmetrically for Stage-B control training.

    - Under `pos_all_solved`, `frozen_c{cid}` uses the exact same `stage_b_cluster_has_sufficient_fixes`
      Tier-2 bar as `g2_c{cid}` (never wasting DEV GPU training Tier-1-only fallback adapters on clusters
      with 0 Tier-2 solves).
    - When Lazy-G2 preflight (`stage_b_g2_preflight_gate.json`) already selected `g2_strictly_upgraded`,
      `placebo_c{cid}` only trains for upgraded clusters (exact 1:1 set used in `r_pl_shuf`).
    """
    fr_elig = bool(fr_has_sufficient_t2_fixes) if pos_all_solved else (int(fr_sft_count) >= MIN_RECOVERED_MISSES_PER_CLUSTER)
    pl_in_scope = True if preflight_upgraded_cids is None else (int(cid) in preflight_upgraded_cids)
    pl_elig = bool(g2_eligible and pl_in_scope and int(pl_sft_count) >= 2)
    return fr_elig, pl_elig


def validate_pooled_baseline_instruments(
    splits: Sequence[Mapping[str, Any]],
    *,
    label: str = "baseline",
    max_trunc_rate: float = MAX_TRUNC_RATE,
) -> tuple[float, int]:
    """Enforce `AGENTS.md §6.2b` pooled `<= 5%` length-stop and `0` raw think hits across baseline splits."""
    total_n = sum(int(s["total"]) for s in splits)
    total_trunc = sum(int(round(float(s["trunc_rate"]) * int(s["total"]))) for s in splits)
    pooled_tr = total_trunc / max(1, total_n)
    th = sum(int(s["raw_think_hits"]) for s in splits)
    if pooled_tr > max_trunc_rate or th > 0:
        raise rsr.RoutedSkillError(
            "VOID_HARNESS_DEFECT",
            f"{label} pooled_trunc={pooled_tr:.4f} ({total_trunc}/{total_n}) think={th}",
        )
    return pooled_tr, th


def interleave_stage_b_replay(
    tier1_rows: Sequence[Mapping[str, Any]],
    tier2_rows: Sequence[Mapping[str, Any]],
    *,
    t1_per_cycle: int = 1,
) -> list[dict[str, Any]]:
    """Interleave Tier-1 (`t1_per_cycle` rows) and Tier-2 (`1` row) replay starting with Tier-1 so short Stage-B runs prevent Tier-1 forgetting."""
    t1 = [dict(r) for r in tier1_rows]
    t2 = [dict(r) for r in tier2_rows]
    k = max(1, int(t1_per_cycle))
    out: list[dict[str, Any]] = []
    i1 = 0
    i2 = 0
    while i1 < len(t1) and i2 < len(t2):
        for _ in range(k):
            if i1 < len(t1):
                out.append(t1[i1])
                i1 += 1
        if i2 < len(t2):
            out.append(t2[i2])
            i2 += 1
    out.extend(t1[i1:])
    out.extend(t2[i2:])
    return out


def _eval_split_routed_dedup_b1(
    endpoint: str,
    base_model_id: str,
    tasks: Sequence[sst.SleepScaleTask],
    *,
    router: rsr.UnsupervisedSkillRouter,
    cyclic_shift_admitted: bool,
    seed: int,
    g0_base_eval: Mapping[str, Any],
    probe_max: int = 4,
    label: str = "eval_split",
    eval_cache: dict[tuple[str, int], tuple[bool, bool, int]] | None = None,
    model_arch: str = sss.DEFAULT_MODEL_ARCH,
    tier_local_groups: Sequence[Sequence[int]] | None = None,
) -> dict[str, Any]:
    """Bit-exact `B = 1` same-server routed eval deduplicating `(mid, idx)` calls with fail-closed parity probes.

    Safe and bit-exact when all loaded adapters fit within `max_loras` (zero LRU eviction) and every
    live request executes after `reset_vllm_prefix_cache` with `probe_max` live parity probes.
    """
    cache = eval_cache if eval_cache is not None else {}
    g0_ok = list(g0_base_eval["ok"])
    g0_trunc = list(g0_base_eval.get("trunc_flags") or [False] * len(tasks))
    g0_think = list(g0_base_eval.get("think_counts") or [0] * len(tasks))
    for i in range(len(tasks)):
        cache.setdefault((base_model_id, i), (bool(g0_ok[i]), bool(g0_trunc[i]), int(g0_think[i])))

    prompts = [t.format_prompt() for t in tasks]
    decisions = [
        router.route(p, cyclic_shift_admitted=cyclic_shift_admitted, tier_local_groups=tier_local_groups)
        for p in prompts
    ]
    mids = [
        base_model_id if d.adapter_name == "base_model" else d.adapter_name
        for d in decisions
    ]
    routed_idxs = [i for i, d in enumerate(decisions) if d.cluster_id is not None]
    cached_idxs = [i for i in range(len(tasks)) if (mids[i], i) in cache]
    uncached_idxs = [i for i in range(len(tasks)) if i not in set(cached_idxs)]
    probe_idxs = cached_idxs[:probe_max]
    probe_set = set(probe_idxs)
    eval_idxs = sorted(uncached_idxs + probe_idxs)

    sub_tasks = [tasks[i] for i in eval_idxs]
    sub_resps = []
    for oi in eval_idxs:
        sss.reset_vllm_prefix_cache(endpoint)
        sub_resps.append(
            sss._vllm_generate(
                endpoint, mids[oi], prompts[oi], temperature=0.0, seed=seed + oi, model_arch=model_arch
            )
        )
    sub_verdicts = sst.verify_tasks_batch_fast(
        [(r.text, t) for r, t in zip(sub_resps, sub_tasks)],
        max_workers=8,
    )
    ok_list = [False] * len(tasks)
    trunc_flags = [False] * len(tasks)
    think_counts = [0] * len(tasks)
    for i in cached_idxs:
        ok_c, tr_c, th_c = cache[(mids[i], i)]
        ok_list[i] = ok_c
        trunc_flags[i] = tr_c
        think_counts[i] = th_c

    drifted_lora_mids: set[str] = set()
    for k, oi in enumerate(eval_idxs):
        ok_v = bool(sub_verdicts[k].ok)
        tr_v = sub_resps[k].finish_reason == "length"
        th_v = int(sss.check_raw_think_token_ids(sub_resps[k].token_ids, model_arch=model_arch))
        if oi in probe_set and (ok_v, tr_v, th_v) != cache[(mids[oi], oi)]:
            if mids[oi] == base_model_id:
                raise rsr.RoutedSkillError(
                    "E_SAME_SERVER_PARITY_DRIFT",
                    f"Cached same-server B=1 base-model parity flip on {label} mid={mids[oi]} idx={oi}",
                )
            # vLLM punica LoRA-slot BF16 tie-break drift: invalidate cache for this LoRA adapter
            # and recompute every item routed to it fresh on the live server (zero stale cache!).
            drifted_lora_mids.add(mids[oi])
        cache[(mids[oi], oi)] = (ok_v, tr_v, th_v)
        ok_list[oi] = ok_v
        trunc_flags[oi] = tr_v
        think_counts[oi] = th_v

    recomputed_drifted = 0
    if drifted_lora_mids:
        eval_set = set(eval_idxs)
        recompute_idxs = [i for i in cached_idxs if i not in eval_set and mids[i] in drifted_lora_mids]
        if recompute_idxs:
            rec_resps = []
            for ri in recompute_idxs:
                sss.reset_vllm_prefix_cache(endpoint)
                rec_resps.append(
                    sss._vllm_generate(
                        endpoint, mids[ri], prompts[ri], temperature=0.0, seed=seed + ri, model_arch=model_arch
                    )
                )
            rec_verdicts = sst.verify_tasks_batch_fast(
                [(r.text, tasks[ri]) for r, ri in zip(rec_resps, recompute_idxs)],
                max_workers=8,
            )
            for ri, r_rec, v_rec in zip(recompute_idxs, rec_resps, rec_verdicts):
                ok_v = bool(v_rec.ok)
                tr_v = r_rec.finish_reason == "length"
                th_v = int(sss.check_raw_think_token_ids(r_rec.token_ids, model_arch=model_arch))
                cache[(mids[ri], ri)] = (ok_v, tr_v, th_v)
                ok_list[ri] = ok_v
                trunc_flags[ri] = tr_v
                think_counts[ri] = th_v
                recomputed_drifted += 1

    routed_cids = [d.cluster_id for d in decisions]
    return {
        "total": len(tasks),
        "passed": sum(ok_list),
        "pass_rate": round(sum(ok_list) / max(1, len(tasks)), 6),
        "ok": ok_list,
        "routed_clusters": routed_cids,
        "routed_count": len(routed_idxs),
        "routed_rate": round(len(routed_idxs) / max(1, len(tasks)), 6),
        "parity_probe_unrouted_n": len(probe_idxs),
        "cached_reused_n": max(0, len(cached_idxs) - len(probe_idxs) - recomputed_drifted),
        "drifted_lora_recomputed_n": recomputed_drifted,
        "trunc_rate": round(sum(1 for fl in trunc_flags if fl) / max(1, len(tasks)), 6),
        "raw_think_hits": sum(think_counts),
        "trunc_flags": trunc_flags,
        "think_counts": think_counts,
    }


def _serve_adapters(
    ws: Path,
    adapter_map: Mapping[str, str],
    *,
    base_model_dir: str,
    max_loras: int,
) -> dict[str, Any]:
    """Serve `adapter_map` via Option-2 warm runtime LoRA hot-swap on `gb10-node-1` (+ optional `gb10-node-3` peer) or legacy cold boot."""
    if _use_hot_lora_parent(ws):
        return mse.sync_and_hot_swap_fleet(
            _serve_targets(ws),
            adapter_map,
            base_model_id=_base_model_id(ws),
            src_host=lfr.FORK_HOST,
            max_loras=max_loras,
            unload_stale=True,
        )
    if _model_arch(ws) != sss.DEFAULT_MODEL_ARCH:
        raise rsr.RoutedSkillError(
            "E_UNSUPPORTED_COLD_BOOT_ARCH",
            f"Cold-boot fallback only supports {sss.DEFAULT_MODEL_ARCH!r}; use --hot-lora-parent for {_model_arch(ws)!r}",
        )
    t0 = time.perf_counter()
    ids = rss1._restart_vllm_lora_server(adapter_map, base_model_dir=base_model_dir, max_loras=max_loras)
    return {
        "mode": "cold_boot_fork",
        "cold_boot_secs": round(time.perf_counter() - t0, 3),
        "live_models": ids,
    }


def _load_corpus_for_ws(ws: Path) -> t4.RoutedSkillV4Corpus:
    cfg = _load_run_cfg(ws)
    if cfg:
        extra = [Path(p) for p in cfg.get("extra_exclude_manifests", ())]
        base_manifests = [
            Path("data/evidence/routed_skill_rsi_v1/eval_confirm_manifest.jsonl"),
            Path("data/evidence/routed_skill_rsi_v2/eval_confirm_manifest.jsonl"),
            Path("data/evidence/routed_skill_rsi_v3/eval_confirm_manifest.jsonl"),
        ] + extra
        t2_set = str(cfg.get("tier2_set", "v4"))
        ladder = str(cfg.get("ladder", "t1_to_t2"))
        if ladder == "t3_to_t4":
            import routed_skill_g3_tasks as t3  # noqa: PLC0415
            import routed_skill_t4_tasks as t4_hard  # noqa: PLC0415

            t1_fams: Sequence[str] = t3.RS33_TIER3_FAMILIES
            t2_fams: Sequence[str] = t4_hard.RS69_TIER4_FAMILIES
        elif ladder == "t2_to_t3":
            import routed_skill_g3_tasks as t3  # noqa: PLC0415

            t1_fams = t4.RS7_TIER2_FAMILIES if t2_set == "v7" else t4.RS4_TIER2_FAMILIES
            t2_fams = t3.RS33_TIER3_FAMILIES
        elif ladder == "repo_t1_to_t2":
            import repofix_tasks as rt  # noqa: PLC0415

            t1_fams = rt.REPO_T1_FAMILIES
            t2_fams = rt.REPO_T2_FAMILIES
        elif ladder == "noble_t1_to_t2":
            import noble_v3_tasks as nt  # noqa: PLC0415

            t1_fams = nt.NOBLE_T1_FAMILIES
            t2_fams = nt.NOBLE_T2_FAMILIES
        elif ladder == "t1_to_t2":
            t1_fams = t4.RS4_TIER1_FAMILIES
            t2_fams = t4.RS7_TIER2_FAMILIES if t2_set == "v7" else t4.RS4_TIER2_FAMILIES
        else:
            raise rsr.RoutedSkillError("E_UNSUPPORTED_LADDER", f"Unsupported ladder={ladder!r}")
        return t4.build_routed_skill_v4_corpus(
            base_seed=int(cfg.get("base_seed", 2026121200)),
            prior_manifests=base_manifests,
            tier1_families=t1_fams,
            tier2_families=t2_fams,
            g1_per_family=int(cfg.get("g1_per_family", 16)),
            g2_per_family=int(cfg.get("g2_per_family", 10)),
            cg1_per_family=int(cfg.get("cg1_per_family", 4)),
            cg2_per_family=int(cfg.get("cg2_per_family", 4)),
            guard_per_family=int(cfg.get("guard_per_family", 8)),
            guard_tier=int(cfg.get("guard_tier", 1)),
            eval_t2_per_family=int(cfg.get("eval_t2_per_family", 12)),
        )
    return t4.build_routed_skill_v4_corpus()


def _run_remote_trainer_v4(
    ws: Path,
    *,
    tag: str,
    manifest: Mapping[str, Any],
    ssh_timeout_s: int = 7200,
) -> dict[str, Any]:
    rem_work, rem_adapters, rem_code = _remote_paths(ws)
    lfr._ssh(lfr.FORK_HOST, f"mkdir -p {rem_work} {rem_adapters}")
    lfr._rsync_to(_THIS_DIR, lfr.FORK_HOST, f"{rem_code}/")
    local_m = ws / f"train_{tag}_manifest.json"
    v2._write_json(local_m, manifest)
    lfr._rsync_to(local_m, lfr.FORK_HOST, f"{rem_work}/train_{tag}_manifest.json")

    daemon_dir = os.environ.get("RSI_TRAINER_DAEMON_DIR", "").strip()
    if daemon_dir:
        req_prefix = f"{ws.name}_{tag}_"
        # Reattach to any already-running or already-completed daemon job for this (ws, tag)
        # before enqueuing a new one, so transient SSH/LAN blips never duplicate GPU training.
        submit_cmd = (
            f"set -euo pipefail; "
            f"test -f {daemon_dir}/ready.json; "
            f"mkdir -p {daemon_dir}/pending {daemon_dir}/done {daemon_dir}/failed; "
            f"existing=$(ls -1t {daemon_dir}/done/{req_prefix}*.receipt.json "
            f"  {daemon_dir}/pending/{req_prefix}*.processing "
            f"  {daemon_dir}/pending/{req_prefix}*.manifest.json 2>/dev/null | head -n 1 || true); "
            f"if [ -n \"$existing\" ]; then "
            f"  base=$(basename \"$existing\"); "
            f"  base=${{base%.receipt.json}}; base=${{base%.processing}}; base=${{base%.manifest.json}}; "
            f"  printf '%s' \"$base\"; "
            f"else "
            f"  rid=\"{req_prefix}$(date +%s)\"; "
            f"  cp {rem_work}/train_{tag}_manifest.json {daemon_dir}/pending/${{rid}}.manifest.json.tmp; "
            f"  mv {daemon_dir}/pending/${{rid}}.manifest.json.tmp {daemon_dir}/pending/${{rid}}.manifest.json; "
            f"  printf '%s' \"$rid\"; "
            f"fi"
        )
        req_id = lfr._ssh(lfr.FORK_HOST, submit_cmd, timeout=60).strip()
        wait_cmd = (
            f"set -euo pipefail; "
            f"while [ ! -f {daemon_dir}/done/{req_id}.receipt.json ] && [ ! -f {daemon_dir}/failed/{req_id}.error.json ]; do "
            f"  sleep 1; "
            f"done; "
            f"if [ -f {daemon_dir}/failed/{req_id}.error.json ]; then "
            f"  cat {daemon_dir}/failed/{req_id}.error.json >&2; exit 2; "
            f"fi; "
            f"chmod -R a+rX {rem_adapters} 2>/dev/null || true"
        )
        deadline = time.monotonic() + float(ssh_timeout_s)
        while True:
            rem_t = max(30, int(deadline - time.monotonic()))
            try:
                lfr._ssh(lfr.FORK_HOST, wait_cmd, timeout=rem_t)
                break
            except RuntimeError as exc:
                # rc=2 means explicit trainer failure; rc=255 is transient SSH/LAN drop -> reconnect!
                if "(rc=255)" not in str(exc) or time.monotonic() >= deadline:
                    raise
                time.sleep(5.0)
        raw = lfr._ssh(lfr.FORK_HOST, f"cat {manifest['out_receipt']}", timeout=60)
        rcpt = json.loads(raw)
        v2._write_json(ws / f"train_{tag}_receipt.json", rcpt)
        return rcpt

    trainer_img = _trainer_image(ws)
    cmd = (
        f"set -euo pipefail; "
        f"docker stop nemotron-fork || true; "
        f"docker rm nemotron-fork || true; "
        f"sleep 2; "
        f"docker run --rm --init --device nvidia.com/gpu=all --ipc=host --network none "
        f"  -e HF_HUB_OFFLINE=1 "
        f"  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
        f"  -v {lfr.MODELS_ROOT}:{lfr.MODELS_ROOT}:ro "
        f"  -v {lfr.REMOTE_HOME}/nemotron-rsi-work:{lfr.REMOTE_HOME}/nemotron-rsi-work "
        f"  --entrypoint bash "
        f"  {trainer_img} -c '"
        f"    python3 {rem_code}/nemotron-rsi/routed_skill_trainer.py "
        f"      --manifest {rem_work}/train_{tag}_manifest.json && "
        f"    chmod -R a+rX {rem_adapters}'"
    )
    lfr._ssh(lfr.FORK_HOST, cmd, timeout=ssh_timeout_s)
    raw = lfr._ssh(lfr.FORK_HOST, f"cat {manifest['out_receipt']}")
    rcpt = json.loads(raw)
    v2._write_json(ws / f"train_{tag}_receipt.json", rcpt)
    return rcpt


def _resolve_rsi_noble_ca_bin() -> Path | None:
    env_bin = os.environ.get("RSI_NOBLE_CA_BIN", "").strip()
    if env_bin:
        p = Path(env_bin)
        return p if p.is_file() else None
    local_bin = Path.home() / ".local" / "bin" / "rsi-noble-ca"
    if local_bin.is_file():
        return local_bin
    found = shutil.which("rsi-noble-ca")
    return Path(found) if found else None


def evaluate_certified_noble_paired_gate(
    g0_ok: Sequence[bool],
    g1_ok: Sequence[bool],
    *,
    ceiling_pass_rate: float,
    bin_path: Path | None = None,
) -> dict[str, Any] | None:
    """Invoke the triple-kernel Lean 4.35 certified native Noble `rsi_paired_gate` kernel
    from the Noble Mantle CA Store (`rsi-noble-ca paired-gate`), failing closed on any
    runtime, receipt-verification, or bit-for-bit parity error.
    """
    if not g0_ok or len(g0_ok) != len(g1_ok) or len(g0_ok) > 128:
        return None
    exe = bin_path if bin_path is not None else _resolve_rsi_noble_ca_bin()
    if exe is None or not exe.is_file():
        return None
    pairs_csv = ",".join(str((1 if a else 0) | (2 if b else 0)) for a, b in zip(g0_ok, g1_ok))
    ceiling_pct = max(0, min(100, int(round(float(ceiling_pass_rate) * 100.0))))
    proc = subprocess.run(
        [str(exe), "paired-gate", "--pairs", pairs_csv, "--ceiling-pct", str(ceiling_pct)],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"E_NOBLE_CA_PAIRED_GATE_FAILED: rc={proc.returncode} stderr={proc.stderr.strip()}"
        )
    out = json.loads(proc.stdout)
    if out.get("execution_mode") != "certified_triple_kernel_noble_ca_store":
        raise RuntimeError(
            f"E_NOBLE_CA_UNTRUSTED_MODE: unexpected execution_mode={out.get('execution_mode')!r}"
        )
    return out


def should_admit_g1_cluster(
    *,
    g0_ok: Sequence[bool],
    g1_ok: Sequence[bool],
    final_loss: float | None,
    max_train_loss: float | None,
    ceiling_pass_rate: float = 0.0,
) -> tuple[bool, str | None, dict[str, Any]]:
    """Pure Stage-A per-cluster admission gate backed by certified native Noble `rsi_paired_gate`.

    Always requires `net >= 0` and `final_loss <= max_train_loss`. When `ceiling_pass_rate > 0.0`
    (e.g., `0.75`), an unsaturated cluster (`g0_pass_rate < ceiling_pass_rate`) MUST show strict
    improvement (`net > 0`) to be admitted, preventing zero-gain (`0W:0L`) adapters from injecting
    uncompensated regression risk while preserving near-ceiling clusters (`>= ceiling_pass_rate`)
    for `G1 -> G2` warm-start inheritance.
    """
    n = len(g0_ok)
    w, l, net = sss.paired_discordant_counts(g0_ok, g1_ok)
    g0_rate = (sum(1 for x in g0_ok if x) / float(n)) if n > 0 else 0.0
    g1_rate = (sum(1 for x in g1_ok if x) / float(n)) if n > 0 else 0.0
    loss_ok = (max_train_loss is None) or (final_loss is None) or (final_loss <= float(max_train_loss))
    gain_ok = (net > 0) or (net >= 0 and g0_rate >= float(ceiling_pass_rate))

    noble_gate_receipt: dict[str, Any] | None = None
    if n > 0:
        noble_out = evaluate_certified_noble_paired_gate(
            g0_ok,
            g1_ok,
            ceiling_pass_rate=ceiling_pass_rate,
        )
        if noble_out is not None:
            if (
                int(noble_out["wins"]) != w
                or int(noble_out["losses"]) != l
                or bool(noble_out["admit"]) != gain_ok
            ):
                raise RuntimeError(
                    f"E_NOBLE_GATE_PARITY_MISMATCH: noble={noble_out} vs py=(w={w}, l={l}, gain_ok={gain_ok})"
                )
            noble_gate_receipt = {
                "execution_mode": noble_out["execution_mode"],
                "kernel": noble_out["kernel"],
                "trust_model": noble_out["trust_model"],
                "ssa_blake3": noble_out["ssa_blake3"],
                "elf_blob_blake3": noble_out["elf_blob_blake3"],
                "receipt_blake3": noble_out["receipt_blake3"],
                "claim_id": noble_out["claim_id"],
            }

    admitted = bool(loss_ok and gain_ok)
    reason: str | None = None
    if not loss_ok:
        reason = "train_loss_above_cap"
    elif net < 0:
        reason = "negative_net_gain"
    elif not gain_ok:
        reason = "zero_gain_below_ceiling"
    rec: dict[str, Any] = {
        "routed_n": n,
        "g0_pass_rate": round(g0_rate, 6),
        "g1_pass_rate": round(g1_rate, 6),
        "wins": w,
        "losses": l,
        "net": net,
        "admitted": admitted,
    }
    if noble_gate_receipt is not None:
        rec["noble_paired_gate"] = noble_gate_receipt
    if final_loss is not None:
        rec["final_loss"] = round(float(final_loss), 6)
    if reason is not None:
        rec["reason"] = reason
    return admitted, reason, rec


def evaluate_v4_confirm_gate(
    *,
    arm_tier2_ok: Mapping[str, Sequence[bool]],
    arm_tier1_ok: Mapping[str, Sequence[bool]],
    arm_ood_ok: Mapping[str, Sequence[bool]],
    g0_chat_ok: Sequence[bool],
    g2_chat_ok: Sequence[bool],
    g0_ret_ok: Sequence[bool],
    g2_ret_ok: Sequence[bool],
    arm_trunc_rates: Mapping[str, float],
    arm_think_hits: Mapping[str, int],
    in_family_routed_rate: float,
    g2_admitted_clusters: Sequence[int],
    g2_strictly_upgraded_clusters: Sequence[int],
    placebo_shuffled_exec_pass_rate: float,
) -> tuple[str, dict[str, Any]]:
    """5-contrast Berger IUT gate strictly on bit-exact `B = 1` `EVAL_TIER2` + `EVAL_TIER1` continual retention + `EVAL_OOD_16` + retention."""
    _v2_dec, details = v2.evaluate_v2_confirm_gate(
        arm_tier2_ok=arm_tier2_ok,
        arm_tier1_ok=arm_tier1_ok,
        arm_ood_ok=arm_ood_ok,
        g0_chat_ok=g0_chat_ok,
        g2_chat_ok=g2_chat_ok,
        g0_ret_ok=g0_ret_ok,
        g2_ret_ok=g2_ret_ok,
        arm_trunc_rates=arm_trunc_rates,
        arm_think_hits=arm_think_hits,
        in_family_routed_rate=in_family_routed_rate,
        g2_admitted_clusters=g2_admitted_clusters,
        g2_new_admitted_clusters=g2_strictly_upgraded_clusters,
        placebo_shuffled_exec_pass_rate=placebo_shuffled_exec_pass_rate,
    )
    t1_n = len(arm_tier1_ok["G2"])
    t1_w0, t1_l0, t1_net0 = sss.paired_discordant_counts(arm_tier1_ok["G0_raw"], arm_tier1_ok["G2"])
    t1_p0 = sss.exact_mcnemar_p1(t1_w0, t1_l0)
    t1_w1, t1_l1, t1_net1 = sss.paired_discordant_counts(arm_tier1_ok["G1"], arm_tier1_ok["G2"])
    if t1_n < 24:
        # Calibrated continual-retention & Tier-1 mastery guard for `EVAL_TIER1_16` (12 routed tasks):
        # legacy `N = 32` `p1 < 0.05` had only 9.5-18.5% power on `n = 16`.
        tier1_rule = "EVAL_TIER1_16_continual_retention(net_vs_G0>=2, net_vs_G1>=-1, losses_vs_G1<=2)"
        tier1_ok = bool(t1_net0 >= 2 and t1_net1 >= -1 and t1_l1 <= 2)
    else:
        tier1_rule = "EVAL_TIER1_32_mcnemar(net_vs_G0>0, p1<0.05, net_vs_G1>=-1)"
        tier1_ok = bool(t1_net0 > 0 and t1_p0 < v2.MAX_CONFIRM_P1 and t1_net1 >= -1)

    t1_block = {
        "n": t1_n,
        "rule": tier1_rule,
        "G2_vs_G0_raw": {"wins": t1_w0, "losses": t1_l0, "net": t1_net0, "mcnemar_p1": round(t1_p0, 6)},
        "G2_vs_G1": {"wins": t1_w1, "losses": t1_l1, "net": t1_net1},
        "pass": tier1_ok,
    }
    details["tier1_16_retention_check"] = t1_block
    details["tier1_32_check"] = t1_block
    decision = (
        "PROMOTE"
        if (
            details["all_5_contrasts_pass"]
            and tier1_ok
            and details["ood_ok"]
            and details["retention_ok"]
            and details["instrument_ok"]
        )
        else "HOLD"
    )
    details["decision"] = decision
    t2_n = len(arm_tier2_ok["G2"])
    details["statistical_method"] = f"Berger_IUT_5_contrast_exact_mcnemar_alpha_0.05_EVAL_TIER2_{t2_n}_B1"
    details["g2_strictly_upgraded_clusters"] = list(g2_strictly_upgraded_clusters)
    return decision, details


def evaluate_lockbox_from_envlab_receipt(
    lb_rcpt: Mapping[str, Any],
    *,
    arm_trunc_rates: Mapping[str, float],
    arm_think_hits: Mapping[str, int],
    strict_all_contrasts: bool = False,
    require_ood: bool = False,
) -> tuple[str, dict[str, Any]]:
    """Compute preregistered `WEIGHT_RSI_CONFIRMED` vs `HOLD_LOCKBOX` from `environment-lab` paired comparisons.

    When `in_family_paired_comparisons` is present and non-empty (e.g. `noble-nssa-t2-ood`), the 5 causal
    Tier-2 contrasts are evaluated on the in-family split while `ood_paired_comparisons` separately gates
    zero blind external OOD regression (`G2_vs_G0_raw.net >= 0`). When `strict_all_contrasts=True`, ALL 5
    contrasts (including `G2_vs_frozen_G0`) must individually pass `net > 0 and p_one_sided < MAX_CONFIRM_P1`.
    """
    agg = lb_rcpt.get("aggregate_verdict") or {}
    in_fam_list = agg.get("in_family_paired_comparisons") or []
    pairs_list = in_fam_list if in_fam_list else (agg.get("all_paired_comparisons") or agg.get("paired_comparisons") or [])
    by_cmp = {str(p.get("comparison", "")): p for p in pairs_list if isinstance(p, Mapping)}

    required = ("G2_vs_G0_raw", "G2_vs_G1", "G2_vs_frozen_G0", "G2_vs_placebo_wrong_route", "G2_vs_placebo_shuffled")
    contrasts: dict[str, dict[str, Any]] = {}
    for key in required:
        if key not in by_cmp:
            raise rsr.RoutedSkillError("E_LOCKBOX_MISSING_CONTRAST", f"Missing required paired contrast {key!r} in environment-lab receipt")
        row = by_cmp[key]
        contrasts[key] = {
            "wins": int(row["candidate_only_win"]),
            "losses": int(row["baseline_only_win"]),
            "net": int(row["net_gains"]),
            "p_one_sided": round(float(row["p_one_sided"]), 6),
            "stratified_exact_p_one_sided": round(float(row["stratified_exact_p_one_sided"]), 6),
        }

    ood_list = agg.get("ood_paired_comparisons") or []
    ood_by_cmp = {str(p.get("comparison", "")): p for p in ood_list if isinstance(p, Mapping)}
    ood_g2_vs_g0: dict[str, Any] | None = None
    ood_ok = True
    if ood_by_cmp:
        if "G2_vs_G0_raw" not in ood_by_cmp:
            raise rsr.RoutedSkillError("E_LOCKBOX_MISSING_CONTRAST", "Missing required OOD contrast 'G2_vs_G0_raw' in environment-lab receipt")
        orow = ood_by_cmp["G2_vs_G0_raw"]
        ood_g2_vs_g0 = {
            "wins": int(orow["candidate_only_win"]),
            "losses": int(orow["baseline_only_win"]),
            "net": int(orow["net_gains"]),
            "p_one_sided": round(float(orow["p_one_sided"]), 6),
            "stratified_exact_p_one_sided": round(float(orow["stratified_exact_p_one_sided"]), 6),
        }
        ood_ok = bool(ood_g2_vs_g0["net"] >= 0)
    elif require_ood:
        raise rsr.RoutedSkillError("E_LOCKBOX_MISSING_CONTRAST", "Missing required 'ood_paired_comparisons' in environment-lab receipt")

    def _strict_pass(c: Mapping[str, Any]) -> bool:
        return bool(int(c["net"]) > 0 and float(c["p_one_sided"]) < v2.MAX_CONFIRM_P1)

    c_g0 = contrasts["G2_vs_G0_raw"]
    g0_pass = _strict_pass(c_g0)
    if strict_all_contrasts:
        g1_ok = _strict_pass(contrasts["G2_vs_G1"])
        frozen_ok = _strict_pass(contrasts["G2_vs_frozen_G0"])
        wr_ok = _strict_pass(contrasts["G2_vs_placebo_wrong_route"])
        sh_ok = _strict_pass(contrasts["G2_vs_placebo_shuffled"])
    else:
        g1_ok = contrasts["G2_vs_G1"]["net"] >= 0
        frozen_ok = True
        wr_ok = contrasts["G2_vs_placebo_wrong_route"]["net"] >= 0
        sh_ok = contrasts["G2_vs_placebo_shuffled"]["net"] >= 0
    replay_refused = bool(lb_rcpt.get("second_replay_refused", False))
    hygiene_ok = (
        all(float(r) <= MAX_TRUNC_RATE for r in arm_trunc_rates.values())
        and all(int(h) == 0 for h in arm_think_hits.values())
        and replay_refused
    )
    all_ok = g0_pass and g1_ok and frozen_ok and wr_ok and sh_ok and ood_ok and hygiene_ok
    verdict = "WEIGHT_RSI_CONFIRMED" if all_ok else "HOLD_LOCKBOX"
    return verdict, {
        "verdict": verdict,
        "strict_all_contrasts": bool(strict_all_contrasts),
        "contrasts": contrasts,
        "ood_G2_vs_G0_raw": ood_g2_vs_g0,
        "g0_pass": g0_pass,
        "g1_ok": g1_ok,
        "frozen_ok": frozen_ok,
        "wrong_route_ok": wr_ok,
        "shuffled_ok": sh_ok,
        "ood_ok": ood_ok,
        "hygiene_ok": hygiene_ok,
        "replay_refused": replay_refused,
    }


# ---------------------------------------------------------------------------
# CLI Subcommands
# ---------------------------------------------------------------------------

def cmd_prepare_corpus(args: argparse.Namespace) -> int:
    ws = Path(args.ws_dir).resolve()
    ws.mkdir(parents=True, exist_ok=True)
    run_cfg = {
        "wave": str(args.wave_name),
        "remote_tag": str(args.remote_tag),
        "model_arch": str(args.model_arch),
        "base_model_id": str(args.base_model_id),
        "base_model_dir": str(args.base_model_dir),
        "trainer_image": str(args.trainer_image),
        "base_seed": int(args.base_seed),
        "tier2_set": str(args.tier2_set),
        "ladder": str(getattr(args, "ladder", "t1_to_t2")),
        "g1_per_family": int(args.g1_per_family),
        "g2_per_family": int(args.g2_per_family),
        "cg1_per_family": int(args.cg1_per_family),
        "cg2_per_family": int(args.cg2_per_family),
        "guard_per_family": int(args.guard_per_family),
        "guard_tier": int(args.guard_tier),
        "eval_t2_per_family": int(args.eval_t2_per_family),
        "repair_temp": float(args.repair_temp),
        "guard_max_workers": int(args.guard_max_workers),
        "same_server_baseline": bool(args.same_server_baseline),
        "hot_lora_parent": bool(args.hot_lora_parent),
        "peer_endpoint": str(getattr(args, "peer_endpoint", "") or ""),
        "peer_host": str(getattr(args, "peer_host", "") or ""),
        "canonicalize_sft_code": bool(args.canonicalize_sft_code),
        "expand_continual_router": bool(getattr(args, "expand_continual_router", False)),
        "extra_exclude_manifests": list(args.exclude_manifest or ()),
    }
    v2._write_json(ws / "run_config.json", run_cfg)
    corpus = _load_corpus_for_ws(ws)

    if not v2.check_wrapper_boilerplate_parity(corpus.dev_search_g1_64, corpus.dev_search_g2_40):
        raise rsr.RoutedSkillError("VOID_WRAPPER_MISMATCH", "Tier-1 and Tier-2 prompt wrappers differ!")

    # Positive control (100% across all 40 Tier-2 + 16 Tier-1 DEV tasks) & rule-kill <= 25%
    dev_check_tasks = corpus.dev_search_g1_64[:16] + corpus.dev_search_g2_40
    pos_v = sst.verify_tasks_batch_fast(
        [(t.format_reference_completion(), t) for t in dev_check_tasks],
        max_workers=8,
    )
    pos_rate = sum(1 for v in pos_v if v.ok) / len(pos_v)
    if pos_rate < 1.0:
        bad = [t.task_id for t, v in zip(dev_check_tasks, pos_v) if not v.ok]
        raise rsr.RoutedSkillError("VOID_HARNESS_DEFECT", f"Positive control {pos_rate:.3f} < 1.0 (failed: {bad[:5]})")
    rk_res = sst.run_rule_kill_control(dev_check_tasks)
    rk_rate = float(rk_res["pass_rate"])
    if rk_rate > 0.25:
        raise rsr.RoutedSkillError("VOID_RULE_SOLVABLE", f"Rule-kill {rk_rate:.3f} > 0.25")

    # Export data-lab manifests
    sst.export_datalab_manifest(corpus.dev_search_g1_64, ws / "dev_search_g1_manifest.jsonl", include_teacher_calls=True)
    sst.export_datalab_manifest(corpus.dev_search_g2_40, ws / "dev_search_g2_manifest.jsonl", include_teacher_calls=True)
    sst.export_datalab_manifest(
        corpus.dev_cluster_gate_g1_16 + corpus.dev_cluster_gate_g2_16 + corpus.dev_guard_32,
        ws / "dev_guard_all_manifest.jsonl",
        include_teacher_calls=False,
    )
    sst.export_datalab_manifest(corpus.eval_confirm_80, ws / "eval_confirm_manifest.jsonl", include_teacher_calls=False)
    sst.export_datalab_manifest(corpus.ret_coding_48, ws / "ret_coding_manifest.jsonl", include_teacher_calls=False)

    # Fit zero-label Router_1 (K=4 on Tier-1 DEV) & warm-started Router_2 (K=4 on Tier-1 + Tier-2 DEV)
    expand_continual = bool(getattr(args, "expand_continual_router", False))
    cal_prompts = (
        list(corpus.dev_ood_cal_prompts) + [t.format_prompt() for t in corpus.ret_coding_48]
        if expand_continual
        else list(corpus.dev_ood_cal_prompts)
    )
    g1_prompts = [t.format_prompt() for t in corpus.dev_search_g1_64]
    g2_prompts = [t.format_prompt() for t in corpus.dev_search_g2_40]
    r1 = rsr.UnsupervisedSkillRouter.fit(
        dev_prompts=g1_prompts,
        ood_cal_prompts=cal_prompts,
        k=4,
        seed=int(args.base_seed) + 1,
    )
    r2 = rsr.UnsupervisedSkillRouter.fit(
        dev_prompts=g1_prompts + g2_prompts,
        ood_cal_prompts=cal_prompts,
        k=4,
        seed=int(args.base_seed) + 2,
        warm_start_from=r1,
        min_alignment_cos=MIN_R1_R2_COS,
    )

    r1_guard = rsr.compute_cluster_purity(r1, [t.format_prompt() for t in corpus.dev_guard_32], [t.family for t in corpus.dev_guard_32])
    r1_g2 = rsr.compute_cluster_purity(r1, g2_prompts, [t.family for t in corpus.dev_search_g2_40])
    joint_dev = corpus.dev_guard_32 + corpus.dev_cluster_gate_g2_16
    r2_joint = rsr.compute_cluster_purity(
        r2,
        [t.format_prompt() for t in joint_dev],
        [_CANONICAL_PAIR_LABEL[t.family] for t in joint_dev],
    )
    r1_r2_agree_t1 = sum(
        1 for t in corpus.dev_guard_32
        if r1.route(t.format_prompt(), ignore_admitted_filter=True).cluster_id
        == r2.route(t.format_prompt(), ignore_admitted_filter=True).cluster_id
    ) / len(corpus.dev_guard_32)
    r1_r2_agree_t2 = sum(
        1 for t in corpus.dev_search_g2_40
        if r1.route(t.format_prompt(), ignore_admitted_filter=True).cluster_id
        == r2.route(t.format_prompt(), ignore_admitted_filter=True).cluster_id
    ) / len(corpus.dev_search_g2_40)

    r1_proxy = sum(1 for t in corpus.dev_ood_proxy_24 if r1.route(t.format_prompt(), ignore_admitted_filter=True).cluster_id is not None) / len(corpus.dev_ood_proxy_24)
    r2_proxy = sum(1 for t in corpus.dev_ood_proxy_24 if r2.route(t.format_prompt(), ignore_admitted_filter=True).cluster_id is not None) / len(corpus.dev_ood_proxy_24)
    r1_chat = sum(1 for p in corpus.dev_ood_cal_prompts[: corpus.dev_ood_cal_chat_count] if r1.route(p, ignore_admitted_filter=True).cluster_id is not None) / corpus.dev_ood_cal_chat_count
    r2_chat = sum(1 for p in corpus.dev_ood_cal_prompts[: corpus.dev_ood_cal_chat_count] if r2.route(p, ignore_admitted_filter=True).cluster_id is not None) / corpus.dev_ood_cal_chat_count

    if r1_guard["routed_rate"] < MIN_IN_FAMILY_ROUTE_RATE or r1_g2["routed_rate"] < MIN_IN_FAMILY_ROUTE_RATE:
        raise rsr.RoutedSkillError("VOID_ROUTER_COLLAPSE", f"Router_1 routed_rate guard={r1_guard['routed_rate']} g2={r1_g2['routed_rate']}")
    if r1_guard["purity"] < 0.95 or r1_g2["purity"] < 0.95 or r2_joint["purity"] < 0.95:
        raise rsr.RoutedSkillError("VOID_ROUTER_COLLAPSE", f"Purity collapse: r1_guard={r1_guard['purity']} r1_g2={r1_g2['purity']} r2_joint={r2_joint['purity']}")
    if r1_r2_agree_t1 < MIN_R1_R2_AGREEMENT or r1_r2_agree_t2 < MIN_R1_R2_AGREEMENT:
        raise rsr.RoutedSkillError("E_CLUSTER_ALIGNMENT_DRIFT", f"R1/R2 agreement t1={r1_r2_agree_t1:.4f} t2={r1_r2_agree_t2:.4f} < {MIN_R1_R2_AGREEMENT}")
    is_non_algo_ladder = str(getattr(args, "ladder", "t1_to_t2")) in ("repo_t1_to_t2", "noble_t1_to_t2")
    if is_non_algo_ladder:
        if r1_proxy > 0.10 or r2_proxy > 0.10:
            raise rsr.RoutedSkillError("VOID_ROUTER_COLLAPSE", f"Out-of-modality DEV_OOD_PROXY_24 false-route r1={r1_proxy} r2={r2_proxy} > 0.10")
    elif r1_proxy < MIN_DEV_OOD_PROXY_ROUTE_RATE or r2_proxy < MIN_DEV_OOD_PROXY_ROUTE_RATE:
        raise rsr.RoutedSkillError("VOID_ROUTER_COLLAPSE", f"DEV_OOD_PROXY_24 r1={r1_proxy} r2={r2_proxy} < {MIN_DEV_OOD_PROXY_ROUTE_RATE}")
    if r1_chat > MAX_DEV_OOD_CAL_CHAT_ROUTE_RATE or r2_chat > MAX_DEV_OOD_CAL_CHAT_ROUTE_RATE:
        raise rsr.RoutedSkillError("VOID_ROUTER_COLLAPSE", f"DEV_OOD_CAL chat false-route r1={r1_chat} r2={r2_chat}")

    r1_sha = r1.save(ws / "router_g1_prelim.json")
    r2_sha = r2.save(ws / "router_g2_prelim.json")
    r2_exp_meta: dict[str, Any] | None = None
    if expand_continual:
        r2_exp, exp_diag = rsr.UnsupervisedSkillRouter.fit_expanded(
            prior_router=r1,
            dev_prompts_g1=g1_prompts,
            dev_prompts_g2=g2_prompts,
            ood_cal_prompts=cal_prompts,
            k_g2=4,
            seed=int(args.base_seed) + 3,
        )
        slot_to_parent: dict[int, int] = {}
        for slot in range(4, 8):
            votes: dict[int, int] = {}
            for p_txt in g2_prompts:
                if r2_exp.route(p_txt, ignore_admitted_filter=True).cluster_id == slot:
                    p_cid = r2.route(p_txt, ignore_admitted_filter=True).cluster_id
                    if p_cid is not None:
                        votes[p_cid] = votes.get(p_cid, 0) + 1
            if not votes:
                raise rsr.RoutedSkillError("VOID_ROUTER_COLLAPSE", f"Expanded router slot {slot} received 0 Tier-2 DEV prompts")
            slot_to_parent[slot] = max(votes.items(), key=lambda kv: (kv[1], -kv[0]))[0]
        if set(slot_to_parent.values()) != {0, 1, 2, 3}:
            raise rsr.RoutedSkillError("VOID_ROUTER_COLLAPSE", f"Expanded router slot->parent is not a 1:1 bijection: {slot_to_parent}")
        r2_exp_sha = r2_exp.save(ws / "router_g2_expanded_prelim.json")
        r2_exp_meta = {
            "router_g2_expanded_sha256": r2_exp_sha,
            "slot_to_parent": {str(k): v for k, v in sorted(slot_to_parent.items())},
            "diag": exp_diag,
        }
        v2._write_json(ws / "router_g2_expanded_slot_map.json", r2_exp_meta)
    summary = {
        "schema": "nemotron_routed_skill_v4.corpus_summary.v1",
        "prior_eval_excluded_count": corpus.prior_eval_excluded_count,
        "positive_control_rate": pos_rate,
        "rule_kill_rate": rk_rate,
        "wrapper_parity_ok": True,
        "router_g1_sha256": r1_sha,
        "router_g2_sha256": r2_sha,
        "router_g1_tau": r1.threshold_tau,
        "router_g2_tau": r2.threshold_tau,
        "router_g2_alignment_mean_cos": r2.alignment_mean_cos,
        "router_g1_guard": r1_guard,
        "router_g1_on_dev_search_g2": r1_g2,
        "router_g2_joint": r2_joint,
        "r1_r2_agreement_t1": round(r1_r2_agree_t1, 6),
        "r1_r2_agreement_t2": round(r1_r2_agree_t2, 6),
        "router_g1_proxy_rate": round(r1_proxy, 6),
        "router_g2_proxy_rate": round(r2_proxy, 6),
        "router_g1_cal_chat_rate": round(r1_chat, 6),
        "router_g2_cal_chat_rate": round(r2_chat, 6),
    }
    if r2_exp_meta is not None:
        summary["router_g2_expanded"] = r2_exp_meta
    v2._write_json(ws / "corpus_summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


def cmd_baseline(args: argparse.Namespace) -> int:
    """`G0_raw` DEV baseline (`DEV_GUARD_32`, `CG1 (16)`, `CG2 (16)`, `B=1` `OOF_CHAT_64` + `RET_CODING_48`)."""
    ws = Path(args.ws_dir).resolve()
    corpus = _load_corpus_for_ws(ws)
    arch = _model_arch(ws)
    mid = str(args.model_id or _base_model_id(ws))
    bdir = str(args.base_model_dir or _base_model_dir(ws))
    t0 = time.perf_counter()
    if args.ensure_server:
        rss1._restart_vllm_lora_server({}, base_model_dir=bdir, max_loras=4)
    guard_w = int(_load_run_cfg(ws).get("guard_max_workers", 12))
    g_guard = v2._eval_split_routed_v2(args.endpoint, mid, corpus.dev_guard_32, max_workers=guard_w, model_arch=arch)
    g_cg1 = v2._eval_split_routed_v2(args.endpoint, mid, corpus.dev_cluster_gate_g1_16, max_workers=12, model_arch=arch)
    g_cg2 = v2._eval_split_routed_v2(args.endpoint, mid, corpus.dev_cluster_gate_g2_16, max_workers=12, model_arch=arch)
    g_chat = rss1._eval_chat_routed(args.endpoint, mid, corpus.oof_chat_64, router=None, max_workers=1, model_arch=arch)
    g_ret = v2._eval_split_routed_v2(args.endpoint, mid, corpus.ret_coding_48, max_workers=1, model_arch=arch)
    elapsed = round(time.perf_counter() - t0, 2)
    v2._track_budget(ws, pool="DEV", stage="baseline", secs=elapsed)

    out = {
        "arm": "G0_raw",
        "endpoint": args.endpoint,
        "dev_guard_32": g_guard,
        "dev_cluster_gate_g1_16": g_cg1,
        "dev_cluster_gate_g2_16": g_cg2,
        "oof_chat_64": g_chat,
        "ret_coding_48": g_ret,
        "worker_secs": elapsed,
        "eval_confirm_peeked": False,
    }
    v2._write_json(ws / "stage_baseline.json", out)
    splits = (g_guard, g_cg1, g_cg2, g_chat, g_ret)
    pooled_tr = sum(round(s["trunc_rate"] * s["total"]) for s in splits) / max(1, sum(s["total"] for s in splits))
    th = sum(int(s["raw_think_hits"]) for s in splits)
    print(
        json.dumps(
            {
                "dev_guard_32": f"{g_guard['passed']}/{g_guard['total']} ({g_guard['pass_rate']:.3f})",
                "dev_cgate_g1_16": f"{g_cg1['passed']}/{g_cg1['total']} ({g_cg1['pass_rate']:.3f})",
                "dev_cgate_g2_16": f"{g_cg2['passed']}/{g_cg2['total']} ({g_cg2['pass_rate']:.3f})",
                "oof_chat_64": f"{g_chat['passed']}/{g_chat['total']}",
                "ret_coding_48": f"{g_ret['passed']}/{g_ret['total']}",
                "pooled_trunc": round(pooled_tr, 6),
                "raw_think_hits": th,
                "worker_secs": elapsed,
            },
            indent=2,
        ),
        flush=True,
    )
    if pooled_tr > MAX_TRUNC_RATE or th > 0:
        validate_pooled_baseline_instruments(splits, label="baseline")
    if not (MIN_DIFFICULTY_RATE <= g_guard["pass_rate"] <= MAX_DIFFICULTY_RATE):
        raise rsr.RoutedSkillError("VOID_DIFFICULTY_BAND", f"DEV_GUARD_32 G0 pass_rate={g_guard['pass_rate']} outside [0.15, 0.70]")
    if not (MIN_DIFFICULTY_RATE <= g_cg2["pass_rate"] <= MAX_DIFFICULTY_RATE):
        raise rsr.RoutedSkillError("VOID_DIFFICULTY_BAND", f"DEV_CLUSTER_GATE_G2 G0 pass_rate={g_cg2['pass_rate']} outside [0.15, 0.70]")
    return 0


def cmd_search_g1(args: argparse.Namespace) -> int:
    ws = Path(args.ws_dir).resolve()
    corpus = _load_corpus_for_ws(ws)
    arch = _model_arch(ws)
    mid = str(args.model_id or _base_model_id(ws))
    if _use_hot_lora_parent(ws):
        _unload_fleet(ws)
    canon_sft = bool(_load_run_cfg(ws).get("canonicalize_sft_code", False))
    eps = _eval_endpoints(ws) if _use_hot_lora_parent(ws) else [args.endpoint]
    t0 = time.perf_counter()
    if len(eps) <= 1:
        res = sss.run_inner_search_loop(
            corpus.dev_search_g1_64,
            lambda prompt, temp, sd: sss._vllm_generate(
                eps[0], mid, prompt, temperature=temp, seed=sd, model_arch=arch
            ),
            max_repair_turns=int(args.repair_turns),
            repair_temp=float(args.repair_temp),
            model_arch=arch,
            seed=20261212,
            canonicalize_completion_code=canon_sft,
        )
        cum_worker_secs = round(time.perf_counter() - t0, 2)
    else:
        shards = mse.shard_indices(len(corpus.dev_search_g1_64), len(eps))

        def _search_shard(ep: str, idxs: list[int], shard_i: int) -> tuple[dict[str, Any], float]:
            ts = time.perf_counter()
            sub = [corpus.dev_search_g1_64[i] for i in idxs]
            r = sss.run_inner_search_loop(
                sub,
                lambda prompt, temp, sd: sss._vllm_generate(ep, mid, prompt, temperature=temp, seed=sd, model_arch=arch),
                max_repair_turns=int(args.repair_turns),
                repair_temp=float(args.repair_temp),
                model_arch=arch,
                seed=20261212 + shard_i * 1009,
                canonicalize_completion_code=canon_sft,
            )
            return r, round(time.perf_counter() - ts, 2)

        shard_res: list[tuple[dict[str, Any], float]] = []
        with ThreadPoolExecutor(max_workers=len(eps)) as pool:
            futs = [pool.submit(_search_shard, ep, idxs, si) for si, (ep, idxs) in enumerate(zip(eps, shards)) if idxs]
            for fut in futs:
                shard_res.append(fut.result())
        g0_all = [row for r, _ in shard_res for row in r["g0_solved"]]
        rec_all = [row for r, _ in shard_res for row in r["recovered_misses"]]
        tot_calls = sum(int(r["total_calls"]) for r, _ in shard_res)
        tot_trunc = sum(int(round(float(r["trunc_rate"]) * int(r["total_calls"]))) for r, _ in shard_res)
        tot_think = sum(int(r["raw_think_hits"]) for r, _ in shard_res)
        min_distinct = min(float(r["distinct_ratio"]) for r, _ in shard_res)
        res = {
            "total_tasks": len(corpus.dev_search_g1_64),
            "g0_solved_count": len(g0_all),
            "recovered_misses_count": len(rec_all),
            "total_calls": tot_calls,
            "trunc_rate": round(tot_trunc / max(1, tot_calls), 6),
            "raw_think_hits": tot_think,
            "distinct_ratio": round(min_distinct, 6),
            "teacher_calls": 0,
            "g0_solved": g0_all,
            "recovered_misses": rec_all,
        }
        cum_worker_secs = round(sum(dt for _, dt in shard_res), 2)
    wall_secs = round(time.perf_counter() - t0, 2)
    v2._track_budget(ws, pool="DEV", stage="search_g1", secs=cum_worker_secs)
    for name, rows in (
        ("sft_verified_g1.jsonl", res["recovered_misses"]),
        ("in_domain_replay_g1.jsonl", res["g0_solved"]),
        ("g1_positive_lineage.jsonl", res["recovered_misses"]),
    ):
        (ws / name).write_text("\n".join(json.dumps(r, sort_keys=True) for r in rows) + ("\n" if rows else ""), encoding="utf-8")
    summary = {k: v for k, v in res.items() if k not in ("g0_solved", "recovered_misses")} | {
        "worker_secs": cum_worker_secs,
        "wall_secs": wall_secs,
        "endpoints_used": len(eps),
        "repair_temp": float(args.repair_temp),
    }
    v2._write_json(ws / "stage_search_g1.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    if res["trunc_rate"] > MAX_TRUNC_RATE or res["raw_think_hits"] > 0 or res["distinct_ratio"] < MIN_DISTINCT_RATIO:
        raise rsr.RoutedSkillError(
            "VOID_HARNESS_DEFECT",
            f"search_g1 trunc={res['trunc_rate']} think={res['raw_think_hits']} distinct={res['distinct_ratio']}",
        )
    return 0


def cmd_train_and_gate_g1(args: argparse.Namespace) -> int:
    ws = Path(args.ws_dir).resolve()
    corpus = _load_corpus_for_ws(ws)
    r1 = rsr.UnsupervisedSkillRouter.load(ws / "router_g1_prelim.json")
    pos_rows = v2._load_jsonl(ws / "sft_verified_g1.jsonl")
    rep_rows = v2._load_jsonl(ws / "in_domain_replay_g1.jsonl")
    pos_by_c = rss1._partition_rows_by_router(r1, pos_rows)
    rep_by_c = rss1._partition_rows_by_router(r1, rep_rows)
    g1_pos_all_solved = bool(getattr(args, "g1_pos_all_solved", False))

    rem_work, rem_adapters, _ = _remote_paths(ws)
    guard_w = int(_load_run_cfg(ws).get("guard_max_workers", 12))
    lfr._ssh(lfr.FORK_HOST, f"mkdir -p {rem_work}/g1_data {rem_adapters}/g1")
    jobs: list[dict[str, Any]] = []
    adapter_map: dict[str, str] = {}
    adapter_names_by_c: dict[int, str] = {}
    for cid in ALL_CIDS:
        aname = f"g1_c{cid}"
        adapter_names_by_c[cid] = aname
        pl = ws / f"g1_c{cid}_pos.jsonl"
        rl = ws / f"g1_c{cid}_rep.jsonl"
        eff_pos = (pos_by_c[cid] + rep_by_c[cid]) if g1_pos_all_solved else pos_by_c[cid]
        eff_rep = [] if g1_pos_all_solved else rep_by_c[cid]
        pl.write_text("\n".join(json.dumps(x, sort_keys=True) for x in eff_pos) + ("\n" if eff_pos else ""), encoding="utf-8")
        rl.write_text("\n".join(json.dumps(x, sort_keys=True) for x in eff_rep) + ("\n" if eff_rep else ""), encoding="utf-8")
        if len(eff_pos) >= MIN_RECOVERED_MISSES_PER_CLUSTER:
            _lint_noble_sft_jsonl(ws, pl, f"{aname}_pos")
            if eff_rep:
                _lint_noble_sft_jsonl(ws, rl, f"{aname}_rep")
        lfr._rsync_to(pl, lfr.FORK_HOST, f"{rem_work}/g1_data/g1_c{cid}_pos.jsonl")
        lfr._rsync_to(rl, lfr.FORK_HOST, f"{rem_work}/g1_data/g1_c{cid}_rep.jsonl")
        if len(eff_pos) >= MIN_RECOVERED_MISSES_PER_CLUSTER:
            rdir = f"{rem_adapters}/g1/{aname}"
            adapter_map[aname] = rdir
            jobs.append(
                {
                    "adapter_name": aname,
                    "out_adapter_dir": rdir,
                    "sft_jsonl": f"{rem_work}/g1_data/g1_c{cid}_pos.jsonl",
                    "replay_jsonl": f"{rem_work}/g1_data/g1_c{cid}_rep.jsonl",
                    "max_steps": int(args.max_steps),
                    "learning_rate": float(args.lr),
                    "seed": 20261212 + cid * 101,
                }
            )

    arch = _model_arch(ws)
    base_mid = _base_model_id(ws)
    bdir = str(args.base_model_dir or _base_model_dir(ws))
    local_g1_rcpt = ws / "train_G1_receipt.json"
    if bool(getattr(args, "reuse_g1_receipt", False)) and local_g1_rcpt.is_file():
        train_rcpt = json.loads(local_g1_rcpt.read_text(encoding="utf-8"))
        rcpt_names = {str(j.get("adapter_name")) for j in train_rcpt.get("jobs", []) if not j.get("skipped")}
        expected_names = {str(j["adapter_name"]) for j in jobs}
        if rcpt_names != expected_names:
            raise RuntimeError(
                f"E_G1_RECEIPT_MISMATCH: existing receipt adapters {sorted(rcpt_names)} != expected {sorted(expected_names)}"
            )
        reused_secs = float(train_rcpt.get("total_elapsed_secs", 0.0) or 0.0)
        if reused_secs <= 0.0:
            reused_secs = sum(float(j.get("elapsed_secs", 0.0) or 0.0) for j in train_rcpt.get("jobs", []))
        v2._track_budget(ws, pool="DEV", stage="train_g1", secs=reused_secs)
    else:
        t_tr = time.perf_counter()
        train_rcpt = _run_remote_trainer_v4(
            ws,
            tag="G1",
            manifest={
                "model_arch": arch,
                "system_prompt": _system_prompt_for_ws(ws),
                "use_chat_template": (arch == "qwen4_moe_fp8" or str(_load_run_cfg(ws).get("ladder", "")) == "noble_t1_to_t2"),
                "base_model_dir": bdir,
                "out_receipt": f"{rem_work}/train_G1_receipt.json",
                "lora_rank": int(args.lora_rank),
                "lora_alpha": float(args.lora_alpha),
                "learning_rate": float(args.lr),
                "kl_beta": float(args.kl_beta),
                "surprise_weight_alpha": float(getattr(args, "surprise_weight_alpha", 0.0)),
                "surprise_weight_floor": float(getattr(args, "surprise_weight_floor", 0.25)),
                "surprise_weight_cap": float(getattr(args, "surprise_weight_cap", 4.0)),
                "repair_diff_weight": float(getattr(args, "repair_diff_weight", 1.0)),
                "grad_accum": max(1, int(args.grad_accum)),
                "max_seq_len": TRAINER_MAX_SEQ_LEN,
                "fail_on_truncate": True,
                "max_epochs": 2.0,
                "jobs": jobs,
            },
        )
        req_rdw_g1 = float(getattr(args, "repair_diff_weight", 1.0))
        got_rdw_g1 = float(train_rcpt.get("repair_diff_weight", -1.0))
        if req_rdw_g1 > 1.0 and abs(got_rdw_g1 - req_rdw_g1) > 1e-6:
            raise rsr.RoutedSkillError(
                "E_STALE_TRAINER_DAEMON",
                f"Stage-A trainer receipt repair_diff_weight={got_rdw_g1} != requested {req_rdw_g1}; sync trainer_daemon_code and restart resident trainer daemon!",
            )
        v2._track_budget(ws, pool="DEV", stage="train_g1", secs=time.perf_counter() - t_tr)

    t_ev = time.perf_counter()
    eval_ep = _eval_endpoint(ws)
    serve_rcpt = _serve_adapters(ws, adapter_map, base_model_dir=bdir, max_loras=4)
    try:
        return _gate_g1_after_serve(
            ws=ws,
            args=args,
            corpus=corpus,
            r1=r1,
            adapter_map=adapter_map,
            adapter_names_by_c=adapter_names_by_c,
            train_rcpt=train_rcpt,
            serve_rcpt=serve_rcpt,
            eval_ep=eval_ep,
            arch=arch,
            base_mid=base_mid,
            guard_w=guard_w,
            t_ev=t_ev,
        )
    except Exception:
        if _use_hot_lora_parent(ws):
            _unload_fleet(ws)
        raise


def _gate_g1_after_serve(
    *,
    ws: Path,
    args: argparse.Namespace,
    corpus: t4.RoutedSkillV4Corpus,
    r1: rsr.UnsupervisedSkillRouter,
    adapter_map: Mapping[str, str],
    adapter_names_by_c: Mapping[int, str],
    train_rcpt: Mapping[str, Any],
    serve_rcpt: Mapping[str, Any],
    eval_ep: str,
    arch: str,
    base_mid: str,
    guard_w: int,
    t_ev: float,
) -> int:
    same_srv = bool(_load_run_cfg(ws).get("same_server_baseline", False)) or not (ws / "stage_baseline.json").is_file()
    search_g1 = json.loads((ws / "stage_search_g1.json").read_text(encoding="utf-8"))
    eval_eps = _eval_endpoints(ws)
    fleet_parity = _verify_fleet_parity(ws, [t.format_prompt() for t in corpus.dev_guard_32[:2]], seed_base=20270101)
    extra_worker_secs = 0.0

    if same_srv:
        g0_cg1 = v2._eval_split_routed_v2(eval_ep, base_mid, corpus.dev_cluster_gate_g1_16, router=None, max_workers=12, model_arch=arch)
        g0_cg2 = v2._eval_split_routed_v2(eval_ep, base_mid, corpus.dev_cluster_gate_g2_16, router=None, max_workers=12, model_arch=arch)
        if guard_w <= 1 and len(eval_eps) > 1:
            t_sh0 = time.perf_counter()
            g0_guard, g0_guard_worker = _eval_split_b1_sharded(
                eval_eps, base_mid, corpus.dev_guard_32, router=None, seed=20261207, model_arch=arch
            )
            extra_worker_secs += max(0.0, g0_guard_worker - (time.perf_counter() - t_sh0))
        else:
            g0_guard = v2._eval_split_routed_v2(eval_ep, base_mid, corpus.dev_guard_32, router=None, max_workers=guard_w, model_arch=arch)
        # B4.2: Fail closed on pooled G0_raw DEV baseline (104 tasks, matching cmd_baseline) —
        # avoiding single-task 1/16=6.25% micro-split false aborts while enforcing <=5% trunc & 0 raw think hits.
        validate_pooled_baseline_instruments(
            (g0_cg1, g0_cg2, g0_guard),
            label="same-server G0_raw DEV baseline",
        )
        base = {
            "arm": "G0_raw",
            "endpoint": eval_ep,
            "same_server_enable_lora": True,
            "hot_lora_parent": _use_hot_lora_parent(ws),
            "dev_guard_32": g0_guard,
            "dev_cluster_gate_g1_16": g0_cg1,
            "dev_cluster_gate_g2_16": g0_cg2,
            "eval_confirm_peeked": False,
        }
    else:
        base = json.loads((ws / "stage_baseline.json").read_text(encoding="utf-8"))

    r1_cand = r1.with_admitted(
        admitted_clusters=[cid for cid in ALL_CIDS if adapter_names_by_c[cid] in adapter_map],
        adapter_names=adapter_names_by_c,
    )
    cgate_eval = v2._eval_split_routed_v2(
        eval_ep, base_mid, corpus.dev_cluster_gate_g1_16, router=r1_cand, max_workers=12, model_arch=arch
    )
    g0_cg1_ok = base["dev_cluster_gate_g1_16"]["ok"]
    loss_by_adapter = {
        str(j["adapter_name"]): float(j["final_loss"])
        for j in train_rcpt.get("jobs", ())
        if not j.get("skipped") and "final_loss" in j
    }
    max_train_loss = getattr(args, "max_train_loss", None)
    g1_ceiling_rate = float(getattr(args, "g1_ceiling_pass_rate", 0.0))
    admitted: list[int] = []
    cg_details: dict[str, Any] = {}
    for cid in ALL_CIDS:
        idxs = [i for i, rc in enumerate(cgate_eval["routed_clusters"]) if rc == cid]
        aname = adapter_names_by_c[cid]
        if aname not in adapter_map or len(idxs) < MIN_CLUSTER_GATE_ROUTED:
            cg_details[str(cid)] = {"routed_n": len(idxs), "admitted": False, "reason": "insufficient_samples_or_not_trained"}
            continue
        ok_adm, _reason, rec_det = should_admit_g1_cluster(
            g0_ok=[g0_cg1_ok[i] for i in idxs],
            g1_ok=[cgate_eval["ok"][i] for i in idxs],
            final_loss=loss_by_adapter.get(aname),
            max_train_loss=max_train_loss,
            ceiling_pass_rate=g1_ceiling_rate,
        )
        if ok_adm:
            admitted.append(cid)
        cg_details[str(cid)] = rec_det

    r1_final = r1.with_admitted(admitted_clusters=admitted, adapter_names=adapter_names_by_c)
    r1_sha = r1_final.save(ws / "skillbank_g1" / "router.json")
    v2._write_json(ws / "skillbank_g1" / "cluster_gate_g1.json", cg_details)

    if same_srv:
        # On the exact same `--enable-lora` server, unrouted tasks invoke identical `base_model`:
        # evaluate ALL routed tasks (+ up to 4 unrouted parity probes at B=1) and reuse `g0_guard` for unrouted tasks
        # so mixed LoRA+base batching never causes spurious flips on unrouted clusters.
        routed_idxs = [i for i, t in enumerate(corpus.dev_guard_32) if r1_final.route(t.format_prompt()).cluster_id is not None]
        unrouted_idxs = [i for i in range(len(corpus.dev_guard_32)) if i not in set(routed_idxs)]
        probe_unrouted = unrouted_idxs[:4] if guard_w <= 1 else []
        eval_idxs = sorted(routed_idxs + probe_unrouted)
        sub_tasks = [corpus.dev_guard_32[i] for i in eval_idxs]
        # Preserve exact seed = 20261207 + orig_idx per task for bit-exact same-server parity with g0_guard!
        sub_prompts = [t.format_prompt() for t in sub_tasks]
        sub_decs = [r1_final.route(p) for p in sub_prompts]
        sub_mids = [base_mid if d.adapter_name == "base_model" else d.adapter_name for d in sub_decs]
        if len(eval_eps) > 1 and len(sub_tasks) >= 4:
            t_sh1 = time.perf_counter()
            sub_shards = mse.shard_indices(len(sub_tasks), len(eval_eps))

            def _run_g1_guard_shard(ep: str, k_idxs: list[int]) -> tuple[list[tuple[int, sss.GenResponse]], float]:
                ts = time.perf_counter()
                out_s = [
                    (
                        k,
                        sss._vllm_generate(
                            ep, sub_mids[k], sub_prompts[k], temperature=0.0, seed=20261207 + eval_idxs[k], model_arch=arch
                        ),
                    )
                    for k in k_idxs
                ]
                return out_s, round(time.perf_counter() - ts, 2)

            sub_resps_map: dict[int, sss.GenResponse] = {}
            shard_worker_tot = 0.0
            with ThreadPoolExecutor(max_workers=len(eval_eps)) as pool:
                futs = [pool.submit(_run_g1_guard_shard, ep, k_idxs) for ep, k_idxs in zip(eval_eps, sub_shards) if k_idxs]
                for fut in futs:
                    pairs, dt = fut.result()
                    shard_worker_tot += dt
                    for k, resp in pairs:
                        sub_resps_map[k] = resp
            sub_resps = [sub_resps_map[k] for k in range(len(sub_tasks))]
            extra_worker_secs += max(0.0, shard_worker_tot - (time.perf_counter() - t_sh1))
        elif guard_w > 1 and len(sub_tasks) > 1:
            with ThreadPoolExecutor(max_workers=guard_w) as pool:
                sub_resps = list(
                    pool.map(
                        lambda k: sss._vllm_generate(
                            eval_ep, sub_mids[k], sub_prompts[k], temperature=0.0, seed=20261207 + eval_idxs[k], model_arch=arch
                        ),
                        range(len(sub_tasks)),
                    )
                )
        else:
            sub_resps = [
                sss._vllm_generate(
                    eval_ep, sub_mids[k], sub_prompts[k], temperature=0.0, seed=20261207 + eval_idxs[k], model_arch=arch
                )
                for k in range(len(sub_tasks))
            ]
        sub_verdicts = sst.verify_tasks_batch_fast([(r.text, t) for r, t in zip(sub_resps, sub_tasks)], max_workers=8)
        g1_ok = list(base["dev_guard_32"]["ok"])
        sub_ok_by_orig = {eval_idxs[k]: sub_verdicts[k].ok for k in range(len(eval_idxs))}
        for pi in probe_unrouted:
            if sub_ok_by_orig[pi] != base["dev_guard_32"]["ok"][pi]:
                raise rsr.RoutedSkillError("E_SAME_SERVER_PARITY_DRIFT", f"Unrouted same-server B=1 parity flip at dev_guard idx={pi}")
        for oi, ok_v in sub_ok_by_orig.items():
            g1_ok[oi] = ok_v
        # B4.1: Combine unrouted G0 trunc/think flags with routed sub_resps so denominator is ALWAYS full guard_n.
        full_trunc_flags = list(base["dev_guard_32"].get("trunc_flags") or [False] * len(corpus.dev_guard_32))
        full_think_counts = list(base["dev_guard_32"].get("think_counts") or [0] * len(corpus.dev_guard_32))
        for k, oi in enumerate(eval_idxs):
            full_trunc_flags[oi] = sub_resps[k].finish_reason == "length"
            full_think_counts[oi] = sss.check_raw_think_token_ids(sub_resps[k].token_ids, model_arch=arch)
        truncs_g1 = sum(1 for fl in full_trunc_flags if fl)
        think_g1 = sum(full_think_counts)
        g1_guard = {
            "total": len(corpus.dev_guard_32),
            "passed": sum(g1_ok),
            "pass_rate": round(sum(g1_ok) / max(1, len(g1_ok)), 6),
            "ok": g1_ok,
            "routed_count": len(routed_idxs),
            "parity_probe_unrouted_n": len(probe_unrouted),
            "trunc_rate": round(truncs_g1 / max(1, len(corpus.dev_guard_32)), 6),
            "raw_think_hits": think_g1,
        }
    else:
        g1_guard = v2._eval_split_routed_v2(
            eval_ep, base_mid, corpus.dev_guard_32, router=r1_final, max_workers=guard_w, model_arch=arch
        )
    chat_routed_n = sum(1 for t in corpus.oof_chat_64 if r1_final.route(t.prompt).cluster_id is not None)
    ret_routed_n = sum(1 for t in corpus.ret_coding_48 if r1_final.route(t.format_prompt()).cluster_id is not None)
    if same_srv:
        if chat_routed_n == 0:
            g0_chat = rss1._eval_chat_routed(eval_ep, base_mid, corpus.oof_chat_64[:4], router=None, max_workers=1, model_arch=arch)
            g1_chat = rss1._eval_chat_routed(eval_ep, base_mid, corpus.oof_chat_64[:4], router=r1_final, max_workers=1, model_arch=arch)
            if list(g1_chat["ok"]) != list(g0_chat["ok"]):
                raise rsr.RoutedSkillError("E_SAME_SERVER_PARITY_DRIFT", "Unrouted B=1 chat parity mismatch on same server in gate_g1!")
            g1_chat["parity_probe_n"] = 4
        else:
            g0_chat = rss1._eval_chat_routed(eval_ep, base_mid, corpus.oof_chat_64, router=None, max_workers=1, model_arch=arch)
            g1_chat = rss1._eval_chat_routed(eval_ep, base_mid, corpus.oof_chat_64, router=r1_final, max_workers=1, model_arch=arch)
        if ret_routed_n == 0:
            g0_ret = v2._eval_split_routed_v2(eval_ep, base_mid, corpus.ret_coding_48[:4], router=None, max_workers=1, model_arch=arch)
            g1_ret = v2._eval_split_routed_v2(eval_ep, base_mid, corpus.ret_coding_48[:4], router=r1_final, max_workers=1, model_arch=arch)
            if list(g1_ret["ok"]) != list(g0_ret["ok"]):
                raise rsr.RoutedSkillError("E_SAME_SERVER_PARITY_DRIFT", "Unrouted B=1 ret_coding parity mismatch on same server in gate_g1!")
            g1_ret["parity_probe_n"] = 4
        else:
            g0_ret = v2._eval_split_routed_v2(eval_ep, base_mid, corpus.ret_coding_48, router=None, max_workers=1, model_arch=arch)
            g1_ret = v2._eval_split_routed_v2(eval_ep, base_mid, corpus.ret_coding_48, router=r1_final, max_workers=1, model_arch=arch)
        base["oof_chat_64"] = g0_chat
        base["ret_coding_48"] = g0_ret
        v2._write_json(ws / "stage_baseline.json", base)
    else:
        if chat_routed_n == 0:
            probe_c = rss1._eval_chat_routed(eval_ep, base_mid, corpus.oof_chat_64[:8], router=r1_final, max_workers=1, model_arch=arch)
            g1_chat = dict(base["oof_chat_64"])
            g1_chat["ok"] = list(probe_c["ok"]) + list(base["oof_chat_64"]["ok"][8:])
            g1_chat["passed"] = sum(g1_chat["ok"])
            g1_chat["routed_count"] = 0
            g1_chat["routed_rate"] = 0.0
            g1_chat["parity_probe_n"] = 8
        else:
            g1_chat = rss1._eval_chat_routed(eval_ep, base_mid, corpus.oof_chat_64, router=r1_final, max_workers=1, model_arch=arch)
        if ret_routed_n == 0:
            probe_r = v2._eval_split_routed_v2(eval_ep, base_mid, corpus.ret_coding_48[:8], router=r1_final, max_workers=1, model_arch=arch)
            g1_ret = dict(base["ret_coding_48"])
            g1_ret["ok"] = list(probe_r["ok"]) + list(base["ret_coding_48"]["ok"][8:])
            g1_ret["passed"] = sum(g1_ret["ok"])
            g1_ret["routed_count"] = 0
            g1_ret["routed_rate"] = 0.0
            g1_ret["parity_probe_n"] = 8
        else:
            g1_ret = v2._eval_split_routed_v2(eval_ep, base_mid, corpus.ret_coding_48, router=r1_final, max_workers=1, model_arch=arch)

    pre_guard_routed = sum(
        1 for t in corpus.dev_guard_32 if r1_final.route(t.format_prompt(), ignore_admitted_filter=True).cluster_id is not None
    ) / max(1, len(corpus.dev_guard_32))
    eval_wall_secs = round(time.perf_counter() - t_ev, 2)
    eval_secs = round(eval_wall_secs + extra_worker_secs, 2)
    v2._track_budget(ws, pool="DEV", stage="gate_g1", secs=eval_secs)

    reload_diff = 0.0 if (not _use_hot_lora_parent(ws) or bool(serve_rcpt.get("sha256_all_verified", False))) else 1.0
    ladder_name = str(_load_run_cfg(ws).get("ladder", ""))
    min_t2_diff = 0.0 if ladder_name == "noble_t1_to_t2" else (0.05 if ladder_name == "repo_t1_to_t2" else v2.MIN_DIFFICULTY_RATE)
    decision, details = v2.evaluate_g1_v2_dev_gate(
        g0_guard_ok=base["dev_guard_32"]["ok"],
        g1_guard_ok=g1_guard["ok"],
        g0_tier2_gate_ok=base["dev_cluster_gate_g2_16"]["ok"],
        g0_chat_ok=base["oof_chat_64"]["ok"],
        g1_chat_ok=g1_chat["ok"],
        g0_ret_ok=base["ret_coding_48"]["ok"],
        g1_ret_ok=g1_ret["ok"],
        admitted_clusters=admitted,
        guard_routed_rate=pre_guard_routed,
        g1_trunc_rate=max(float(g1_guard["trunc_rate"]), float(g1_chat["trunc_rate"]), float(g1_ret["trunc_rate"])),
        g1_raw_think_hits=int(g1_guard["raw_think_hits"]) + int(g1_chat["raw_think_hits"]) + int(g1_ret["raw_think_hits"]),
        g1_distinct_ratio=float(search_g1["distinct_ratio"]),
        g1_reload_max_diff=reload_diff,
        min_t2_difficulty=min_t2_diff,
    )
    v2._write_json(
        ws / "gen1_dev_gate.json",
        details
        | {
            "router_g1_sha256": r1_sha,
            "cluster_gate_g1": cg_details,
            "g1_guard_32": g1_guard,
            "g1_chat_64": g1_chat,
            "g1_ret_48": g1_ret,
            "serve_receipt": serve_rcpt,
            "train_g1_summary": {k: v for k, v in train_rcpt.items() if k != "jobs"},
            "eval_worker_secs": eval_secs,
        },
    )
    print(json.dumps(details, indent=2), flush=True)
    if decision != "CONTINUE" and _use_hot_lora_parent(ws):
        _unload_fleet(ws)
    print(decision, flush=True)
    return 0


def cmd_search_stage_b(args: argparse.Namespace) -> int:
    """Matched Tier-2 `DEV_SEARCH_G2 (40)` on `G1` vs `frozen_G0`, symmetric `repair_temp`."""
    ws = Path(args.ws_dir).resolve()
    corpus = _load_corpus_for_ws(ws)
    r1 = rsr.UnsupervisedSkillRouter.load(ws / "skillbank_g1" / "router.json")
    r_temp = float(args.repair_temp)
    eval_eps = _eval_endpoints(ws)
    eval_ep = eval_eps[0]
    peer_ep = eval_eps[1] if len(eval_eps) > 1 else PARENT_ENDPOINT_DEFAULT
    hot_mode = _use_hot_lora_parent(ws)
    arch = _model_arch(ws)
    base_mid = _base_model_id(ws)

    fallback_after_turn = int(getattr(args, "g1_fallback_base_after_turn", 0) or 0)
    search_seed = 20261213

    def _gen_g1_routed(prompt: str, temp: float, sd: int) -> sss.GenResponse:
        turn_idx = (sd - search_seed) % 17
        if fallback_after_turn > 0 and turn_idx >= fallback_after_turn:
            mid = base_mid
        else:
            dec = r1.route(prompt)
            mid = base_mid if dec.adapter_name == "base_model" else dec.adapter_name
        return sss._vllm_generate(eval_ep, mid, prompt, temperature=temp, seed=sd, model_arch=arch)

    def _gen_g0(prompt: str, temp: float, sd: int) -> sss.GenResponse:
        return sss._vllm_generate(peer_ep, base_mid, prompt, temperature=temp, seed=sd, model_arch=arch)

    canon_sft = bool(_load_run_cfg(ws).get("canonicalize_sft_code", False))

    def _run_arm(gen_fn: Any) -> tuple[dict[str, Any], float]:
        t0 = time.perf_counter()
        res = sss.run_inner_search_loop(
            corpus.dev_search_g2_40,
            gen_fn,
            max_repair_turns=int(args.repair_turns),
            repair_temp=r_temp,
            model_arch=arch,
            seed=20261213,
            canonicalize_completion_code=canon_sft,
        )
        return res, round(time.perf_counter() - t0, 2)

    if hot_mode and len(eval_eps) <= 1:
        # Both arms share the single warm `--enable-lora` parent Spark; run sequentially so neither contends
        # on the batch queue and cumulative worker-seconds equals exact single-Spark wall time.
        res_g2, secs_g2 = _run_arm(_gen_g1_routed)
        res_fr, secs_fr = _run_arm(_gen_g0)
    else:
        # Dual-Spark parallel mode (`G1` on gb10-node-1, `frozen_G0` on gb10-node-3 or legacy split) charging cumulative worker-secs!
        with ThreadPoolExecutor(max_workers=2) as ex:
            fut_g2 = ex.submit(_run_arm, _gen_g1_routed)
            fut_fr = ex.submit(_run_arm, _gen_g0)
            res_g2, secs_g2 = fut_g2.result()
            res_fr, secs_fr = fut_fr.result()

    cum_worker_secs = round(secs_g2 + secs_fr, 2)
    v2._track_budget(ws, pool="DEV", stage="search_stage_b", secs=cum_worker_secs)

    for name, rows in (
        ("sft_verified_g2.jsonl", res_g2["recovered_misses"]),
        ("in_domain_replay_g2.jsonl", res_g2["g0_solved"]),
        ("g2_positive_lineage.jsonl", res_g2["recovered_misses"]),
        ("sft_verified_frozen_g2.jsonl", res_fr["recovered_misses"]),
        ("in_domain_replay_frozen_g2.jsonl", res_fr["g0_solved"]),
        ("frozen_g0_positive_lineage.jsonl", res_fr["recovered_misses"]),
    ):
        (ws / name).write_text("\n".join(json.dumps(r, sort_keys=True) for r in rows) + ("\n" if rows else ""), encoding="utf-8")

    r2_pre = rsr.UnsupervisedSkillRouter.load(ws / "router_g2_prelim.json")
    g2_pos_c = rss1._partition_rows_by_router(r2_pre, res_g2["recovered_misses"])
    g2_t0_c = rss1._partition_rows_by_router(r2_pre, res_g2["g0_solved"])
    fr_pos_c = rss1._partition_rows_by_router(r2_pre, res_fr["recovered_misses"])
    fr_t0_c = rss1._partition_rows_by_router(r2_pre, res_fr["g0_solved"])

    g1_t2_turn0_rate = res_g2["g0_solved_count"] / max(1, len(corpus.dev_search_g2_40))
    t2_per_c = len(corpus.dev_search_g2_40) // max(1, len(ALL_CIDS))
    pos_all_solved = bool(getattr(args, "stage_b_pos_all_solved", False))
    clusters_with_3 = [
        c
        for c in ALL_CIDS
        if stage_b_cluster_has_sufficient_fixes(
            n_fixes=len(g2_pos_c.get(c, ())),
            n_turn0=len(g2_t0_c.get(c, ())),
            n_total=t2_per_c,
            g1_admitted=(c in r1.admitted_clusters),
            pos_all_solved=pos_all_solved,
        )
    ]
    saturation_ok = (g1_t2_turn0_rate <= MAX_G1_TIER2_TURN0_RATE) and (len(clusters_with_3) >= MIN_UPGRADED_G2)

    out = {
        "repair_temp": r_temp,
        "g2_solved_turn0": res_g2["g0_solved_count"],
        "g2_turn0_rate": round(g1_t2_turn0_rate, 6),
        "g2_recovered": res_g2["recovered_misses_count"],
        "g2_total_solved": res_g2["g0_solved_count"] + res_g2["recovered_misses_count"],
        "g2_turn0_per_cluster": {str(c): len(g2_t0_c.get(c, ())) for c in ALL_CIDS},
        "g2_recovered_per_cluster": {str(c): len(g2_pos_c.get(c, ())) for c in ALL_CIDS},
        "g2_clusters_with_ge3": clusters_with_3,
        "g2_saturation_ok": saturation_ok,
        "g2_trunc_rate": res_g2["trunc_rate"],
        "g2_think_hits": res_g2["raw_think_hits"],
        "frozen_solved_turn0": res_fr["g0_solved_count"],
        "frozen_recovered": res_fr["recovered_misses_count"],
        "frozen_total_solved": res_fr["g0_solved_count"] + res_fr["recovered_misses_count"],
        "frozen_turn0_per_cluster": {str(c): len(fr_t0_c.get(c, ())) for c in ALL_CIDS},
        "frozen_recovered_per_cluster": {str(c): len(fr_pos_c.get(c, ())) for c in ALL_CIDS},
        "frozen_trunc_rate": res_fr["trunc_rate"],
        "frozen_think_hits": res_fr["raw_think_hits"],
        "g1_worker_secs": secs_g2,
        "frozen_worker_secs": secs_fr,
        "worker_secs": cum_worker_secs,
    }
    v2._write_json(ws / "stage_search_stage_b.json", out)
    _enforce_dev_budget_cap(ws, stage="search_stage_b")
    print(json.dumps(out, indent=2), flush=True)
    if not saturation_ok:
        print("STOP_DEV", flush=True)
    return 0


def _lint_noble_sft_jsonl(ws: Path, jsonl_path: Path, tag: str) -> None:
    """Fail-closed pre-GPU static SFT hygiene check via `data-lab lint-noble-sft` (<10ms)."""
    if str(_load_run_cfg(ws).get("ladder", "")) != "noble_t1_to_t2":
        return
    if not jsonl_path.is_file() or jsonl_path.stat().st_size == 0:
        return
    data_lab_bin = Path(os.environ.get("DATA_LAB_BIN", "") or str(Path.home() / ".local" / "bin" / "data-lab"))
    if not data_lab_bin.is_file():
        raise rsr.RoutedSkillError(
            "E_DATALAB_MISSING",
            f"Required data-lab binary not found at {data_lab_bin} for pre-GPU Noble SFT hygiene lint",
        )
    out_dir = ws / "sft_hygiene_lint" / f"{tag}_{int(time.time() * 1000)}"
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [str(data_lab_bin), "lint-noble-sft", "--input", str(jsonl_path), "--corpus-id", tag, "--out", str(out_dir)],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if proc.returncode != 0:
        raise rsr.RoutedSkillError(
            "E_NOBLE_SFT_HYGIENE_FAIL",
            f"data-lab lint-noble-sft rejected {jsonl_path.name}: {(proc.stderr or proc.stdout).strip()[:500]}",
        )


def select_stage_b_g1_init(
    *,
    cid: int,
    admitted_clusters: Sequence[int],
    cluster_gate_g1: Mapping[str, Mapping[str, Any]],
    rem_adapters: str,
    cross_skill_fallback: bool,
) -> tuple[str | None, str]:
    """Select the Stage-B `G1 -> G2` warm-start adapter strictly from Stage-A DEV admissions.

    Returns `(init_adapter_dir, warmstart_kind)` where `warmstart_kind` is one of:
    `"same_cluster"`, `"cross_skill_best_g1"`, or `"cold_none"`.
    """
    adm = [int(c) for c in admitted_clusters]
    if int(cid) in adm:
        return f"{rem_adapters}/g1/g1_c{int(cid)}", "same_cluster"
    if not cross_skill_fallback or not adm:
        return None, "cold_none"

    def _rank(c: int) -> tuple[int, float, int]:
        info = cluster_gate_g1.get(str(c), {})
        return (int(info.get("net", 0)), float(info.get("g1_pass_rate", 0.0)), -int(c))

    best_cid = max(adm, key=_rank)
    return f"{rem_adapters}/g1/g1_c{best_cid}", "cross_skill_best_g1"


def cmd_train_stage_b(args: argparse.Namespace) -> int:
    """Single-load train `g2_c0..3` (warm-started from `g1_c{c}`), `14`-step cold `frozen_c0..3`, & cross-cluster deranged `placebo_c0..3`."""
    ws = Path(args.ws_dir).resolve()
    sb_search = json.loads((ws / "stage_search_stage_b.json").read_text(encoding="utf-8"))
    if not sb_search.get("g2_saturation_ok", False):
        raise rsr.RoutedSkillError("E_G1_TIER2_SATURATED", f"Refusing train_stage_b: {sb_search}")

    corpus = _load_corpus_for_ws(ws)
    r1 = rsr.UnsupervisedSkillRouter.load(ws / "skillbank_g1" / "router.json")
    r2 = rsr.UnsupervisedSkillRouter.load(ws / "router_g2_prelim.json")
    r2.save(ws / "skillbank_g2" / "router_prelim.json")

    g1_pos = v2._load_jsonl(ws / "sft_verified_g1.jsonl")
    g1_rep = v2._load_jsonl(ws / "in_domain_replay_g1.jsonl")
    g2_pos = v2._load_jsonl(ws / "sft_verified_g2.jsonl")
    g2_rep = v2._load_jsonl(ws / "in_domain_replay_g2.jsonl")
    fr_pos = v2._load_jsonl(ws / "sft_verified_frozen_g2.jsonl")
    fr_rep = v2._load_jsonl(ws / "in_domain_replay_frozen_g2.jsonl")

    g1_pos_c = rss1._partition_rows_by_router(r2, g1_pos)
    g1_rep_c = rss1._partition_rows_by_router(r2, g1_rep)
    g2_pos_c = rss1._partition_rows_by_router(r2, g2_pos)
    g2_rep_c = rss1._partition_rows_by_router(r2, g2_rep)
    fr_pos_c = rss1._partition_rows_by_router(r2, fr_pos)
    fr_rep_c = rss1._partition_rows_by_router(r2, fr_rep)

    # Compute eligible Stage-B clusters once so g2_c* and cross-cluster deranged placebo_c* stay 1:1 aligned!
    t2_per_c = len(corpus.dev_search_g2_40) // max(1, len(ALL_CIDS))
    pos_all_solved_cfg = bool(getattr(args, "stage_b_pos_all_solved", False))
    g2_eligible_cids = [
        cid
        for cid in ALL_CIDS
        if stage_b_cluster_has_sufficient_fixes(
            n_fixes=len(g2_pos_c[cid]),
            n_turn0=len(g2_rep_c[cid]),
            n_total=t2_per_c,
            g1_admitted=(cid in r1.admitted_clusters),
            pos_all_solved=pos_all_solved_cfg,
        )
    ]

    # Cross-cluster deranged Tier-2 placebo rows with measured CPU exec_pass_rate <= 0.05!
    t2_lookup = {t.task_id: t for t in corpus.dev_search_g2_40}
    pl_pos_c, pl_rep_c, pl_diag = v2.build_cross_cluster_deranged_placebo_rows(
        pos_by_c=g2_pos_c,
        rep_by_c=g2_rep_c,
        target_cids=ALL_CIDS,
        task_lookup=t2_lookup,
        active_cids=g2_eligible_cids,
    )
    v2._write_json(ws / "placebo_derangement_audit.json", pl_diag)

    rem_work, rem_adapters, _ = _remote_paths(ws)
    lfr._ssh(lfr.FORK_HOST, f"mkdir -p {rem_work}/sb_data {rem_adapters}/g2 {rem_adapters}/frozen {rem_adapters}/placebo")
    jobs: list[dict[str, Any]] = []
    warmstart_map: dict[str, Any] = {}

    g2_eligible_set = set(g2_eligible_cids)
    arms_mode = str(getattr(args, "stage_b_arms", "all"))
    pf_upgraded_set: set[int] | None = None
    pf_path = ws / "stage_b_g2_preflight_gate.json"
    if arms_mode == "controls_only" and pf_path.is_file():
        pf_data = json.loads(pf_path.read_text(encoding="utf-8"))
        pf_raw = pf_data.get("g2_strictly_upgraded")
        if isinstance(pf_raw, list) and pf_raw:
            pf_upgraded_set = {int(c) for c in pf_raw}
    cross_skill_warmstart = bool(getattr(args, "cross_skill_g1_warmstart", False))
    g1_gate_path = ws / "gen1_dev_gate.json"
    cluster_gate_g1: Mapping[str, Mapping[str, Any]] = {}
    if g1_gate_path.is_file():
        cluster_gate_g1 = json.loads(g1_gate_path.read_text(encoding="utf-8")).get("cluster_gate_g1", {})
    for cid in ALL_CIDS:
        g1_init, warmstart_kind = select_stage_b_g1_init(
            cid=cid,
            admitted_clusters=r1.admitted_clusters,
            cluster_gate_g1=cluster_gate_g1,
            rem_adapters=rem_adapters,
            cross_skill_fallback=cross_skill_warmstart,
        )
        warmstart_map[str(cid)] = {
            "init_from": g1_init,
            "warmstart_kind": warmstart_kind,
            "g1_admitted": cid in r1.admitted_clusters,
        }

        # G2 replay interleaves Tier-1 mastery FIRST with Tier-2 Turn-0 solves (or disables Tier-1 replay when t1_ratio == 0 under 8-slot non-destructive routing).
        t1_ratio = max(0, int(getattr(args, "replay_t1_ratio", 1)))
        pos_all_solved = bool(getattr(args, "stage_b_pos_all_solved", False))
        t1_rep_pool = [] if t1_ratio == 0 else (list(g1_pos_c[cid]) + list(g1_rep_c[cid][:4]))
        fr_ok = False
        if pos_all_solved:
            # Arm-C recipe (DEV-verified in Sprint 70): keep ALL verified Stage-B solves (fixes + Turn-0)
            # in `pos` and cap prior-tier continual replay to `max(4, len(pos))` in `rep` (or empty when
            # `t1_ratio == 0` under 8-slot continual routing) — applied identically to G2 and frozen_G0!
            g2_sft_eff = list(g2_pos_c[cid]) + list(g2_rep_c[cid])
            g2_rep_eff = [] if t1_ratio == 0 else t1_rep_pool[: max(4, len(g2_sft_eff))]
            fr_ok = stage_b_cluster_has_sufficient_fixes(
                n_fixes=len(fr_pos_c[cid]),
                n_turn0=len(fr_rep_c[cid]),
                n_total=t2_per_c,
                g1_admitted=False,
                pos_all_solved=True,
            )
            fr_sft_eff = list(fr_pos_c[cid]) + list(fr_rep_c[cid])
            fr_rep_eff = [] if t1_ratio == 0 else t1_rep_pool[: max(4, len(fr_sft_eff))]
            pl_sft_eff = list(pl_pos_c[cid]) + list(pl_rep_c[cid])
            pl_rep_eff: list[dict[str, Any]] = []
        else:
            g2_sft_eff = list(g2_pos_c[cid])
            g2_rep_eff = list(g2_rep_c[cid]) if t1_ratio == 0 else interleave_stage_b_replay(t1_rep_pool, g2_rep_c[cid], t1_per_cycle=t1_ratio)
            # Un-handicapped cold-start frozen_G0: identical interleaved replay balance for 100% fair comparison!
            if len(fr_pos_c[cid]) >= MIN_RECOVERED_MISSES_PER_CLUSTER:
                fr_ok = True
                fr_sft_eff = list(fr_pos_c[cid])
                fr_rep_eff = list(fr_rep_c[cid]) if t1_ratio == 0 else interleave_stage_b_replay(t1_rep_pool, fr_rep_c[cid], t1_per_cycle=t1_ratio)
            else:
                fr_sft_eff = list(fr_pos_c[cid]) + list(g1_pos_c[cid])
                fr_rep_eff = list(fr_rep_c[cid]) if t1_ratio == 0 else interleave_stage_b_replay(g1_rep_c[cid], fr_rep_c[cid], t1_per_cycle=t1_ratio)
            pl_sft_eff = list(pl_pos_c[cid])
            pl_rep_eff = list(pl_rep_c[cid])

        g2_eligible = cid in g2_eligible_set
        fr_eligible, pl_eligible = stage_b_control_eligibility(
            cid=cid,
            fr_has_sufficient_t2_fixes=fr_ok,
            fr_sft_count=len(fr_sft_eff),
            pos_all_solved=pos_all_solved,
            g2_eligible=g2_eligible,
            pl_sft_count=len(pl_sft_eff),
            preflight_upgraded_cids=pf_upgraded_set,
        )
        for tag, p_rows, r_rows, max_st, job_lr, init_dir, out_sub, shuf, eligible in (
            (f"g2_c{cid}", g2_sft_eff, g2_rep_eff, int(args.g2_steps), float(args.g2_lr), g1_init, "g2", False, g2_eligible),
            (f"frozen_c{cid}", fr_sft_eff, fr_rep_eff, int(args.frozen_steps), float(args.frozen_lr), None, "frozen", False, fr_eligible),
            (f"placebo_c{cid}", pl_sft_eff, pl_rep_eff, int(args.g2_steps), float(args.g2_lr), g1_init, "placebo", True, pl_eligible),
        ):
            if arms_mode == "g2_only" and out_sub != "g2":
                continue
            if arms_mode == "controls_only" and out_sub == "g2":
                continue
            pl = ws / f"{tag}_pos.jsonl"
            rl = ws / f"{tag}_rep.jsonl"
            pl.write_text("\n".join(json.dumps(x, sort_keys=True) for x in p_rows) + ("\n" if p_rows else ""), encoding="utf-8")
            rl.write_text("\n".join(json.dumps(x, sort_keys=True) for x in r_rows) + ("\n" if r_rows else ""), encoding="utf-8")
            if eligible and not shuf:
                _lint_noble_sft_jsonl(ws, pl, f"{tag}_pos")
                if r_rows:
                    _lint_noble_sft_jsonl(ws, rl, f"{tag}_rep")
            lfr._rsync_to(pl, lfr.FORK_HOST, f"{rem_work}/sb_data/{tag}_pos.jsonl")
            lfr._rsync_to(rl, lfr.FORK_HOST, f"{rem_work}/sb_data/{tag}_rep.jsonl")
            if eligible:
                jobs.append(
                    {
                        "adapter_name": tag,
                        "out_adapter_dir": f"{rem_adapters}/{out_sub}/{tag}",
                        "init_adapter_dir": init_dir,
                        "sft_jsonl": f"{rem_work}/sb_data/{tag}_pos.jsonl",
                        "replay_jsonl": f"{rem_work}/sb_data/{tag}_rep.jsonl",
                        "max_steps": max_st,
                        "learning_rate": job_lr,
                        "placebo_shuffled": shuf,
                        "preserve_replay_order": not shuf,
                        "seed": 20261213 + cid * 131 + (7 if shuf else 0),
                    }
                )

    v2._write_json(ws / "skillbank_g2" / "warmstart_map.json", warmstart_map)
    arch = _model_arch(ws)
    bdir = str(args.base_model_dir or _base_model_dir(ws))
    arms_mode = str(getattr(args, "stage_b_arms", "all"))
    run_tag = "StageB" if arms_mode == "all" else f"StageB_{arms_mode}"
    t0 = time.perf_counter()
    rcpt = _run_remote_trainer_v4(
        ws,
        tag=run_tag,
        manifest={
            "model_arch": arch,
            "system_prompt": _system_prompt_for_ws(ws),
            "use_chat_template": (arch == "qwen4_moe_fp8" or str(_load_run_cfg(ws).get("ladder", "")) == "noble_t1_to_t2"),
            "base_model_dir": bdir,
            "out_receipt": f"{rem_work}/train_{run_tag}_receipt.json",
            "lora_rank": int(args.lora_rank),
            "lora_alpha": float(args.lora_alpha),
            "learning_rate": float(args.g2_lr),
            "kl_beta": float(args.kl_beta),
            "kl_anchor_init_adapter": bool(getattr(args, "kl_anchor_init_adapter", False)),
            "surprise_weight_alpha": float(getattr(args, "surprise_weight_alpha", 0.0)),
            "surprise_weight_floor": float(getattr(args, "surprise_weight_floor", 0.25)),
            "surprise_weight_cap": float(getattr(args, "surprise_weight_cap", 4.0)),
            "repair_diff_weight": float(getattr(args, "repair_diff_weight", 1.0)),
            "grad_accum": max(1, int(args.grad_accum)),
            "max_seq_len": TRAINER_MAX_SEQ_LEN,
            "fail_on_truncate": True,
            "max_epochs": float(getattr(args, "max_stage_b_epochs", 2.0)),
            "jobs": jobs,
        },
        ssh_timeout_s=7200,
    )
    req_rdw = float(getattr(args, "repair_diff_weight", 1.0))
    got_rdw = float(rcpt.get("repair_diff_weight", 1.0))
    if abs(got_rdw - req_rdw) > 1e-6:
        raise rsr.RoutedSkillError(
            "E_STALE_TRAINER_DAEMON",
            f"Trainer receipt repair_diff_weight={got_rdw} != requested {req_rdw}; restart resident trainer daemon from latest main!",
        )
    if arms_mode == "g2_only":
        v2._write_json(ws / "train_StageB_receipt.json", rcpt)
    elif arms_mode == "controls_only":
        merged_path = ws / "train_StageB_receipt.json"
        if merged_path.is_file():
            prev = json.loads(merged_path.read_text(encoding="utf-8"))
            by_name = {j["adapter_name"]: j for j in prev.get("jobs", [])}
            for j in rcpt.get("jobs", []):
                by_name[j["adapter_name"]] = j
            merged_jobs = list(by_name.values())
            tot_steps = sum(int(j.get("executed_steps", 0)) for j in merged_jobs if not j.get("skipped"))
            tot_train_secs = round(sum(float(j.get("elapsed_secs", 0.0)) for j in merged_jobs if not j.get("skipped")), 2)
            merged = dict(rcpt)
            merged["jobs"] = merged_jobs
            merged["total_train_steps"] = tot_steps
            merged["total_train_secs"] = tot_train_secs
            merged["total_elapsed_secs"] = tot_train_secs
            merged["mean_secs_per_step"] = round(tot_train_secs / max(1, tot_steps), 3)
            v2._write_json(merged_path, merged)
        else:
            v2._write_json(merged_path, rcpt)
    elapsed = round(time.perf_counter() - t0, 2)
    v2._track_budget(ws, pool="DEV", stage="train_stage_b" if arms_mode == "all" else f"train_stage_b_{arms_mode}", secs=elapsed)
    _enforce_dev_budget_cap(ws, stage="train_stage_b")
    print(json.dumps({"arms_mode": arms_mode, "jobs_count": len(jobs), "elapsed_secs": elapsed, "mean_secs_per_step": rcpt.get("mean_secs_per_step")}, indent=2), flush=True)
    return 0


def _eval_cg2_routed_only(
    eval_ep: str,
    base_mid: str,
    tasks: Sequence[Any],
    *,
    router: rsr.UnsupervisedSkillRouter,
    g0_ok: Sequence[bool],
    arch: str,
    only_clusters: set[int] | None = None,
) -> dict[str, Any]:
    """Evaluate only tasks routed to an active adapter on `dev_cluster_gate_g2_16`; reuse `g0_ok` for unrouted `base_model` indices."""
    routed_clusters: list[int | None] = []
    eval_indices: list[int] = []
    for i, t in enumerate(tasks):
        dec = router.route(t.format_prompt())
        routed_clusters.append(dec.cluster_id)
        if dec.cluster_id is not None and (only_clusters is None or dec.cluster_id in only_clusters):
            eval_indices.append(i)
    ok_merged = [bool(x) for x in g0_ok]
    if eval_indices:
        sub_tasks = [tasks[i] for i in eval_indices]
        sub_ev = v2._eval_split_routed_v2(eval_ep, base_mid, sub_tasks, router=router, max_workers=12, model_arch=arch)
        for idx, ok_val in zip(eval_indices, sub_ev["ok"]):
            ok_merged[idx] = bool(ok_val)
    return {"ok": ok_merged, "routed_clusters": routed_clusters}


def cmd_gate_stage_b_g2_only(args: argparse.Namespace) -> int:
    """Lazy G2-First Stage-B Gate: evaluate ONLY `g2_c0..3` vs `G0` & `G1` on DEV_CLUSTER_GATE_G2 before spending GPU training controls."""
    ws = Path(args.ws_dir).resolve()
    corpus = _load_corpus_for_ws(ws)
    base = json.loads((ws / "stage_baseline.json").read_text(encoding="utf-8"))
    sb_rcpt = json.loads((ws / "train_StageB_receipt.json").read_text(encoding="utf-8"))
    r1 = rsr.UnsupervisedSkillRouter.load(ws / "skillbank_g1" / "router.json")
    r2_pre = rsr.UnsupervisedSkillRouter.load(ws / "skillbank_g2" / "router_prelim.json")

    _, rem_adapters, _ = _remote_paths(ws)
    trained_g2 = {
        j["adapter_name"]: j["adapter_dir"]
        for j in sb_rcpt["jobs"]
        if not j.get("skipped") and str(j.get("adapter_name", "")).startswith("g2_c")
    }
    g2_adapter_sha256s = {
        str(j["adapter_name"]): str(j.get("weights_sha256", ""))
        for j in sb_rcpt["jobs"]
        if not j.get("skipped") and str(j.get("adapter_name", "")).startswith("g2_c")
    }
    g1_dirs = {f"g1_c{c}": f"{rem_adapters}/g1/g1_c{c}" for c in r1.admitted_clusters}

    t0 = time.perf_counter()
    eval_ep = _eval_endpoint(ws)
    bdir = str(args.base_model_dir or _base_model_dir(ws))
    arch = _model_arch(ws)
    base_mid = _base_model_id(ws)
    _serve_adapters(ws, trained_g2 | g1_dirs, base_model_dir=bdir, max_loras=16)
    decision = "STOP_DEV"
    try:
        g0_ok = base["dev_cluster_gate_g2_16"]["ok"]
        g2_cand_names = {c: f"g2_c{c}" for c in ALL_CIDS if f"g2_c{c}" in trained_g2}
        r_g2_cand = r2_pre.with_admitted(admitted_clusters=list(g2_cand_names.keys()), adapter_names=g2_cand_names)
        g1_cg2_ev = _eval_cg2_routed_only(
            eval_ep, base_mid, corpus.dev_cluster_gate_g2_16, router=r1, g0_ok=g0_ok, arch=arch, only_clusters=set(g2_cand_names.keys())
        )
        g1_ok = g1_cg2_ev["ok"]
        g2_cg2_ev = _eval_cg2_routed_only(eval_ep, base_mid, corpus.dev_cluster_gate_g2_16, router=r_g2_cand, g0_ok=g0_ok, arch=arch)

        g2_strictly_upgraded: list[int] = []
        det_g2: dict[str, Any] = {}
        for c in ALL_CIDS:
            idxs = [i for i, rc in enumerate(g2_cg2_ev["routed_clusters"]) if rc == c]
            kn = f"g2_c{c}"
            fallback_nm = f"g1_c{c}" if c in r1.admitted_clusters else "base_model"
            if kn not in trained_g2 or len(idxs) < MIN_CLUSTER_GATE_ROUTED:
                det_g2[str(c)] = {"routed_n": len(idxs), "upgraded": False, "selected": fallback_nm}
                continue
            w0, l0, net0 = sss.paired_discordant_counts([g0_ok[i] for i in idxs], [g2_cg2_ev["ok"][i] for i in idxs])
            if c not in r1.admitted_clusters:
                w1, l1, net1 = w0, l0, net0
            else:
                w1, l1, net1 = sss.paired_discordant_counts([g1_ok[i] for i in idxs], [g2_cg2_ev["ok"][i] for i in idxs])
            upgraded = (net0 >= 0) and (net1 >= 0) and (net0 > 0 or net1 > 0)
            if upgraded:
                g2_strictly_upgraded.append(c)
            det_g2[str(c)] = {
                "routed_n": len(idxs),
                "wins_vs_g0": w0,
                "losses_vs_g0": l0,
                "net_vs_g0": net0,
                "wins_vs_g1": w1,
                "losses_vs_g1": l1,
                "net_vs_g1": net1,
                "upgraded": upgraded,
                "selected": kn if upgraded else fallback_nm,
            }

        elapsed = round(time.perf_counter() - t0, 2)
        v2._track_budget(ws, pool="DEV", stage="gate_stage_b_g2_only", secs=elapsed)
        _enforce_dev_budget_cap(ws, stage="gate_stage_b_g2_only")
        decision = "CONTINUE" if len(g2_strictly_upgraded) >= MIN_UPGRADED_G2 else "STOP_DEV"
        out = {
            "decision": decision,
            "g2_strictly_upgraded": g2_strictly_upgraded,
            "cluster_gate_g2": det_g2,
            "elapsed_secs": elapsed,
            "g2_adapter_sha256s": g2_adapter_sha256s,
            "g1_ok": g1_ok,
            "g2_cg2_ev": g2_cg2_ev,
        }
        v2._write_json(ws / "stage_b_g2_preflight_gate.json", out)
        if decision == "STOP_DEV":
            v2._write_json(ws / "stage_b_gate_stop_dev.json", out)
    finally:
        if _use_hot_lora_parent(ws):
            _unload_fleet(ws)
    print(decision, flush=True)
    return 0


def cmd_collect_stage_b_receipt(args: argparse.Namespace) -> int:
    """Wait for an already-submitted Stage-B trainer daemon job on FORK_HOST, fetch its receipt, and track exact DEV worker-seconds."""
    ws = Path(args.ws_dir).resolve()
    rem_work, rem_adapters, _ = _remote_paths(ws)
    out_receipt = f"{rem_work}/train_StageB_receipt.json"
    wait_cmd = (
        f"set -euo pipefail; "
        f"while [ ! -f {out_receipt} ]; do sleep 1; done; "
        f"chmod -R a+rX {rem_adapters} 2>/dev/null || true; "
        f"cat {out_receipt}"
    )
    raw = lfr._ssh(lfr.FORK_HOST, wait_cmd, timeout=3600)
    rcpt = json.loads(raw)
    v2._write_json(ws / "train_StageB_receipt.json", rcpt)
    ledger_path = ws / "budget_ledger.json"
    already_tracked = False
    if ledger_path.exists():
        ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
        already_tracked = any(e.get("stage") == "train_stage_b" for e in ledger.get("entries", []))
    elapsed = round(float(rcpt.get("total_elapsed_secs", rcpt.get("total_secs", 0.0))), 2)
    if not already_tracked:
        v2._track_budget(ws, pool="DEV", stage="train_stage_b", secs=elapsed)
    _enforce_dev_budget_cap(ws, stage="train_stage_b")
    print(json.dumps({"collected": True, "elapsed_secs": elapsed, "jobs_count": len(rcpt.get("jobs", []))}, indent=2), flush=True)
    return 0


def cmd_eval_stage_b(args: argparse.Namespace) -> int:
    """Gate `g2_c0..3` & `frozen_c0..3` on `DEV_CLUSTER_GATE_G2 (16)`, verify `>=2` upgraded + DEV cap + placebo integrity, then run bit-exact `B=1` `EVAL_CONFIRM`."""
    ws = Path(args.ws_dir).resolve()
    corpus = _load_corpus_for_ws(ws)
    base = json.loads((ws / "stage_baseline.json").read_text(encoding="utf-8"))
    sb_rcpt = json.loads((ws / "train_StageB_receipt.json").read_text(encoding="utf-8"))
    pl_audit = json.loads((ws / "placebo_derangement_audit.json").read_text(encoding="utf-8"))

    r1 = rsr.UnsupervisedSkillRouter.load(ws / "skillbank_g1" / "router.json")
    r2_pre = rsr.UnsupervisedSkillRouter.load(ws / "skillbank_g2" / "router_prelim.json")

    _, rem_adapters, _ = _remote_paths(ws)
    trained_dirs = {j["adapter_name"]: j["adapter_dir"] for j in sb_rcpt["jobs"] if not j.get("skipped")}
    g1_dirs = {f"g1_c{c}": f"{rem_adapters}/g1/g1_c{c}" for c in r1.admitted_clusters}

    # 1. Serve Stage-B + G1 adapters via Option-2 warm runtime LoRA hot-swap (0s cold boot!) or legacy cold boot
    t_dev0 = time.perf_counter()
    eval_ep = _eval_endpoint(ws)
    bdir = str(args.base_model_dir or _base_model_dir(ws))
    base_mid = _base_model_id(ws)
    serve_rcpt = _serve_adapters(ws, trained_dirs | g1_dirs, base_model_dir=bdir, max_loras=16)
    same_srv = bool(_load_run_cfg(ws).get("same_server_baseline", False))
    try:
        return _eval_stage_b_body(
            ws=ws,
            corpus=corpus,
            base=base,
            pl_audit=pl_audit,
            r1=r1,
            r2_pre=r2_pre,
            trained_dirs=trained_dirs,
            eval_ep=eval_ep,
            serve_rcpt=serve_rcpt,
            same_srv=same_srv,
            t_dev0=t_dev0,
        )
    except Exception:
        if _use_hot_lora_parent(ws):
            _unload_fleet(ws)
        raise


def _eval_stage_b_body(
    *,
    ws: Path,
    corpus: t4.RoutedSkillV4Corpus,
    base: Mapping[str, Any],
    pl_audit: Mapping[str, Any],
    r1: rsr.UnsupervisedSkillRouter,
    r2_pre: rsr.UnsupervisedSkillRouter,
    trained_dirs: Mapping[str, str],
    eval_ep: str,
    serve_rcpt: Mapping[str, Any],
    same_srv: bool,
    t_dev0: float,
) -> int:
    arch = _model_arch(ws)
    base_mid = _base_model_id(ws)

    if same_srv and not (_use_hot_lora_parent(ws) and "dev_cluster_gate_g2_16" in base):
        g0_cg2_ev = v2._eval_split_routed_v2(eval_ep, base_mid, corpus.dev_cluster_gate_g2_16, router=None, max_workers=12, model_arch=arch)
        g0_ok = g0_cg2_ev["ok"]
    else:
        g0_ok = base["dev_cluster_gate_g2_16"]["ok"]

    # Gate g2_c0..3: reuse SHA-256-verified Lazy-G2 preflight evaluation when present to avoid duplicate DEV GPU calls.
    g2_cand_names = {c: f"g2_c{c}" for c in ALL_CIDS if f"g2_c{c}" in trained_dirs}
    r_g2_cand = r2_pre.with_admitted(admitted_clusters=list(g2_cand_names.keys()), adapter_names=g2_cand_names)
    preflight_path = ws / "stage_b_g2_preflight_gate.json"
    reused_preflight = False
    g1_ok: list[bool] = []
    g2_cg2_ev: dict[str, Any] = {}
    if preflight_path.is_file():
        pf = json.loads(preflight_path.read_text(encoding="utf-8"))
        sb_rcpt_now = json.loads((ws / "train_StageB_receipt.json").read_text(encoding="utf-8"))
        cur_g2_shas = {
            str(j["adapter_name"]): str(j.get("weights_sha256", ""))
            for j in sb_rcpt_now.get("jobs", [])
            if not j.get("skipped") and str(j.get("adapter_name", "")).startswith("g2_c")
        }
        pf_g1 = pf.get("g1_ok")
        pf_g2 = pf.get("g2_cg2_ev")
        if (
            cur_g2_shas
            and pf.get("g2_adapter_sha256s") == cur_g2_shas
            and isinstance(pf_g1, list)
            and len(pf_g1) == len(corpus.dev_cluster_gate_g2_16)
            and isinstance(pf_g2, dict)
            and len(pf_g2.get("ok", [])) == len(corpus.dev_cluster_gate_g2_16)
            and len(pf_g2.get("routed_clusters", [])) == len(corpus.dev_cluster_gate_g2_16)
        ):
            g1_ok = [bool(x) for x in pf_g1]
            g2_cg2_ev = {"ok": [bool(x) for x in pf_g2["ok"]], "routed_clusters": list(pf_g2["routed_clusters"])}
            reused_preflight = True
    if not reused_preflight:
        g1_cg2_ev = _eval_cg2_routed_only(
            eval_ep, base_mid, corpus.dev_cluster_gate_g2_16, router=r1, g0_ok=g0_ok, arch=arch, only_clusters=set(g2_cand_names.keys())
        )
        g1_ok = g1_cg2_ev["ok"]
        g2_cg2_ev = _eval_cg2_routed_only(eval_ep, base_mid, corpus.dev_cluster_gate_g2_16, router=r_g2_cand, g0_ok=g0_ok, arch=arch)

    g2_final_adm: list[int] = []
    g2_final_names: dict[int, str] = {}
    g2_strictly_upgraded: list[int] = []
    det_g2: dict[str, Any] = {}
    for c in ALL_CIDS:
        idxs = [i for i, rc in enumerate(g2_cg2_ev["routed_clusters"]) if rc == c]
        kn = f"g2_c{c}"
        fallback_nm = f"g1_c{c}" if c in r1.admitted_clusters else "base_model"
        if kn not in trained_dirs or len(idxs) < MIN_CLUSTER_GATE_ROUTED:
            if fallback_nm != "base_model":
                g2_final_adm.append(c)
                g2_final_names[c] = fallback_nm
            det_g2[str(c)] = {"routed_n": len(idxs), "upgraded": False, "selected": fallback_nm}
            continue
        w0, l0, net0 = sss.paired_discordant_counts([g0_ok[i] for i in idxs], [g2_cg2_ev["ok"][i] for i in idxs])
        if c not in r1.admitted_clusters:
            # When cluster `c` was not admitted in G1, G1 falls back to `base_model` (= G0);
            # reuse `g0_ok` directly so B=12 batching jitter on base_model cannot contradict `net_vs_g0`.
            w1, l1, net1 = w0, l0, net0
        else:
            w1, l1, net1 = sss.paired_discordant_counts([g1_ok[i] for i in idxs], [g2_cg2_ev["ok"][i] for i in idxs])
        upgraded = (net0 >= 0) and (net1 >= 0) and (net0 > 0 or net1 > 0)
        if upgraded:
            g2_final_adm.append(c)
            g2_final_names[c] = kn
            g2_strictly_upgraded.append(c)
        elif fallback_nm != "base_model":
            g2_final_adm.append(c)
            g2_final_names[c] = fallback_nm
        det_g2[str(c)] = {
            "routed_n": len(idxs),
            "wins_vs_g0": w0,
            "losses_vs_g0": l0,
            "net_vs_g0": net0,
            "wins_vs_g1": w1,
            "losses_vs_g1": l1,
            "net_vs_g1": net1,
            "upgraded": upgraded,
            "selected": kn if upgraded else fallback_nm,
        }
    r_g2 = r2_pre.with_admitted(admitted_clusters=g2_final_adm, adapter_names=g2_final_names)

    # Gate frozen_c0..3 independently on DEV_CLUSTER_GATE_G2 (strict net_vs_g0 > 0, symmetric with G2; rejected -> base_model)
    fr_cand_names = {c: f"frozen_c{c}" for c in ALL_CIDS if f"frozen_c{c}" in trained_dirs}
    r_fr_cand = r2_pre.with_admitted(admitted_clusters=list(fr_cand_names.keys()), adapter_names=fr_cand_names)
    fr_cg2_ev = _eval_cg2_routed_only(eval_ep, base_mid, corpus.dev_cluster_gate_g2_16, router=r_fr_cand, g0_ok=g0_ok, arch=arch)

    fr_final_adm: list[int] = []
    fr_final_names: dict[int, str] = {}
    det_fr: dict[str, Any] = {}
    for c in ALL_CIDS:
        idxs = [i for i, rc in enumerate(fr_cg2_ev["routed_clusters"]) if rc == c]
        kn = f"frozen_c{c}"
        if kn not in trained_dirs or len(idxs) < MIN_CLUSTER_GATE_ROUTED:
            det_fr[str(c)] = {"routed_n": len(idxs), "admitted": False, "selected": "base_model"}
            continue
        w0, l0, net0 = sss.paired_discordant_counts([g0_ok[i] for i in idxs], [fr_cg2_ev["ok"][i] for i in idxs])
        ok = stage_b_frozen_cluster_admitted(net_vs_g0=net0)
        if ok:
            fr_final_adm.append(c)
            fr_final_names[c] = kn
        det_fr[str(c)] = {"routed_n": len(idxs), "wins_vs_g0": w0, "losses_vs_g0": l0, "net_vs_g0": net0, "admitted": ok, "selected": kn if ok else "base_model"}
    r_fr = r2_pre.with_admitted(admitted_clusters=fr_final_adm, adapter_names=fr_final_names)

    v2._track_budget(ws, pool="DEV", stage="gate_stage_b", secs=time.perf_counter() - t_dev0)
    _enforce_dev_budget_cap(ws, stage="gate_stage_b")

    # Pre-VAL anti-degeneracy check: require >= 2 strictly upgraded clusters!
    if len(g2_strictly_upgraded) < MIN_UPGRADED_G2:
        if _use_hot_lora_parent(ws):
            _unload_fleet(ws)
        v2._write_json(
            ws / "stage_b_gate_stop_dev.json",
            {"decision": "STOP_DEV", "g2_strictly_upgraded": g2_strictly_upgraded, "cluster_gate_g2": det_g2, "cluster_gate_frozen": det_fr},
        )
        print("STOP_DEV", flush=True)
        return 0

    # Strict non-degenerate placebo_shuffled: EVERY strictly upgraded cluster MUST use placebo_c{c} (never g1/g2)!
    pl_names: dict[int, str] = {}
    for c in g2_final_adm:
        if c in g2_strictly_upgraded:
            pk = f"placebo_c{c}"
            if pk not in trained_dirs:
                raise rsr.RoutedSkillError("VOID_PLACEBO_DEGENERATE", f"Missing trained {pk} for upgraded cluster {c}")
            pl_names[c] = pk
        else:
            pl_names[c] = g2_final_names[c]
    r_pl_shuf = r2_pre.with_admitted(admitted_clusters=g2_final_adm, adapter_names=pl_names)

    tier_groups: tuple[tuple[int, ...], ...] | None = None
    if bool(_load_run_cfg(ws).get("expand_continual_router", False)):
        r2_exp = rsr.UnsupervisedSkillRouter.load(ws / "router_g2_expanded_prelim.json")
        smap_raw = json.loads((ws / "router_g2_expanded_slot_map.json").read_text(encoding="utf-8"))
        slot_to_parent = {int(k): int(v) for k, v in smap_raw["slot_to_parent"].items()}
        exp_g2_adm: list[int] = []
        exp_g2_names: dict[int, str] = {}
        exp_pl_adm: list[int] = []
        exp_pl_names: dict[int, str] = {}
        exp_fr_adm: list[int] = []
        exp_fr_names: dict[int, str] = {}
        for c in r1.admitted_clusters:
            exp_g2_adm.append(c)
            exp_g2_names[c] = f"g1_c{c}"
            exp_pl_adm.append(c)
            exp_pl_names[c] = f"g1_c{c}"
        for slot, pc in sorted(slot_to_parent.items()):
            if pc in g2_final_names:
                exp_g2_adm.append(slot)
                exp_g2_names[slot] = g2_final_names[pc]
            if pc in pl_names:
                exp_pl_adm.append(slot)
                exp_pl_names[slot] = pl_names[pc]
            if pc in fr_final_names:
                exp_fr_adm.append(slot)
                exp_fr_names[slot] = fr_final_names[pc]
        r_g2 = r2_exp.with_admitted(admitted_clusters=exp_g2_adm, adapter_names=exp_g2_names)
        r_fr = r2_exp.with_admitted(admitted_clusters=exp_fr_adm, adapter_names=exp_fr_names)
        r_pl_shuf = r2_exp.with_admitted(admitted_clusters=exp_pl_adm, adapter_names=exp_pl_names)
        tier_groups = ((0, 1, 2, 3), (4, 5, 6, 7))

    r_g2.save(ws / "skillbank_g2" / "router.json")
    r_fr.save(ws / "skillbank_frozen" / "router.json")
    r_pl_shuf.save(ws / "skillbank_placebo_shuffled" / "router.json")

    dev_secs_now, _ = v2._get_budget(ws)
    if dev_secs_now > DEV_BUDGET_CAP_SECS:
        raise rsr.RoutedSkillError("VOID_BUDGET_EXCEEDED", f"DEV budget {dev_secs_now:.1f}s > {DEV_BUDGET_CAP_SECS}s before EVAL_CONFIRM!")

    # 2. 100% Bit-Exact `B = 1` `EVAL_CONFIRM` (`EVAL_TIER2_48` [6 arms] + `EVAL_TIER1_16` [4 arms] + `EVAL_OOD_16` [2 arms] + `G2` `B=1` retention)
    t_val0 = time.perf_counter()
    eval_eps = _eval_endpoints(ws)
    val_extra_worker_secs = 0.0
    fleet_parity_val = _verify_fleet_parity(ws, [t.format_prompt() for t in corpus.eval_tier2_48[:2]], seed_base=20270201)
    arm_specs_6: tuple[tuple[str, rsr.UnsupervisedSkillRouter | None, bool], ...] = (
        ("G0_raw", None, False),
        ("G1", r1, False),
        ("G2", r_g2, False),
        ("frozen_G0", r_fr, False),
        ("placebo_wrong_route", r_g2, True),
        ("placebo_shuffled", r_pl_shuf, False),
    )
    eval_t2: dict[str, Any] = {}
    eval_t1: dict[str, Any] = {}
    eval_ood: dict[str, Any] = {}
    t2_b1_cache: dict[tuple[str, int], tuple[bool, bool, int]] = {}
    t1_b1_cache: dict[tuple[str, int], tuple[bool, bool, int]] = {}

    if len(eval_eps) > 1 and same_srv:
        # Sharded G0_raw across verified identical Sparks + parallel 5-arm LoRA fan-out (~2x wall-clock speedup!)
        t_g0w = time.perf_counter()
        eval_t2["G0_raw"], w_t2_g0 = _eval_split_b1_sharded(
            eval_eps, base_mid, corpus.eval_tier2_48, router=None, seed=20261214, model_arch=arch
        )
        eval_t1["G0_raw"], w_t1_g0 = _eval_split_b1_sharded(
            eval_eps, base_mid, corpus.eval_tier1_16, router=None, seed=20261215, model_arch=arch
        )
        val_extra_worker_secs += max(0.0, (w_t2_g0 + w_t1_g0) - (time.perf_counter() - t_g0w))

        def _run_lora_arm(
            ep: str,
            spec: tuple[str, rsr.UnsupervisedSkillRouter | None, bool],
            t2_ro_cache: Mapping[tuple[str, int], tuple[bool, bool, int]],
            t1_ro_cache: Mapping[tuple[str, int], tuple[bool, bool, int]],
        ) -> tuple[dict[str, Any], float]:
            a_name, rtr, cyc = spec
            assert rtr is not None
            ts = time.perf_counter()
            local_t2_cache = dict(t2_ro_cache)
            local_t1_cache = dict(t1_ro_cache)
            r_t2 = _eval_split_routed_dedup_b1(
                ep, base_mid, corpus.eval_tier2_48,
                router=rtr, cyclic_shift_admitted=cyc, seed=20261214,
                g0_base_eval=eval_t2["G0_raw"], probe_max=2, label=f"eval_t2:{a_name}",
                eval_cache=local_t2_cache, model_arch=arch,
                tier_local_groups=tier_groups if cyc else None,
            )
            r_t1 = (
                _eval_split_routed_dedup_b1(
                    ep, base_mid, corpus.eval_tier1_16,
                    router=rtr, cyclic_shift_admitted=cyc, seed=20261215,
                    g0_base_eval=eval_t1["G0_raw"], probe_max=2, label=f"eval_t1:{a_name}",
                    eval_cache=local_t1_cache, model_arch=arch,
                    tier_local_groups=tier_groups if cyc else None,
                )
                if a_name in ("G1", "G2")
                else None
            )
            return {
                "t2": r_t2,
                "t1": r_t1,
                "t2_cache": local_t2_cache,
                "t1_cache": local_t1_cache,
            }, round(time.perf_counter() - ts, 2)

        # Wave 1: G1 + frozen_G0 (disjoint adapters); populate read-only G1 B=1 cache for Wave 2.
        w1_specs = [s for s in arm_specs_6[1:] if s[0] in ("G1", "frozen_G0")]
        w2_specs = [s for s in arm_specs_6[1:] if s[0] not in ("G1", "frozen_G0")]
        ordered_w1, w1_wall, w1_worker = mse.run_parallel_arm_batches(
            w1_specs, eval_eps, lambda ep, sp: _run_lora_arm(ep, sp, {}, {})
        )
        val_extra_worker_secs += max(0.0, w1_worker - w1_wall)
        for (a_name, _, _), payload in ordered_w1:
            eval_t2[a_name] = payload["t2"]
            if payload["t1"] is not None:
                eval_t1[a_name] = payload["t1"]
            if a_name == "G1":
                t2_b1_cache.update(payload["t2_cache"])
                t1_b1_cache.update(payload["t1_cache"])
        # Wave 2: G2 + placebos reuse verified G1 outputs for non-upgraded clusters (with live 2-item parity probe).
        ordered_w2, w2_wall, w2_worker = mse.run_parallel_arm_batches(
            w2_specs, eval_eps, lambda ep, sp: _run_lora_arm(ep, sp, t2_b1_cache, t1_b1_cache)
        )
        val_extra_worker_secs += max(0.0, w2_worker - w2_wall)
        for (a_name, _, _), payload in ordered_w2:
            eval_t2[a_name] = payload["t2"]
            if payload["t1"] is not None:
                eval_t1[a_name] = payload["t1"]
    else:
        # Run EVAL_TIER1_16 (`G0_raw`, `G1`, `G2`) back-to-back BEFORE `EVAL_TIER2_48` so `G1` and `G2`
        # verify Tier-1 parity with zero intervening Stage-B LoRA slot evictions on vLLM.
        for arm_name, rtr, cyc in arm_specs_6:
            if arm_name not in ("G0_raw", "G1", "G2"):
                continue
            if arm_name == "G0_raw" or not same_srv or rtr is None:
                eval_t1[arm_name] = v2._eval_split_routed_v2(
                    eval_ep, base_mid, corpus.eval_tier1_16,
                    router=rtr, cyclic_shift_admitted=cyc, tier_local_groups=tier_groups if cyc else None, max_workers=1, seed=20261215, model_arch=arch,
                )
            else:
                eval_t1[arm_name] = _eval_split_routed_dedup_b1(
                    eval_ep, base_mid, corpus.eval_tier1_16,
                    router=rtr, cyclic_shift_admitted=cyc, seed=20261215,
                    g0_base_eval=eval_t1["G0_raw"], probe_max=2, label=f"eval_t1:{arm_name}",
                    eval_cache=t1_b1_cache, model_arch=arch,
                    tier_local_groups=tier_groups if cyc else None,
                )
        for arm_name, rtr, cyc in arm_specs_6:
            if arm_name == "G0_raw" or not same_srv or rtr is None:
                eval_t2[arm_name] = v2._eval_split_routed_v2(
                    eval_ep, base_mid, corpus.eval_tier2_48,
                    router=rtr, cyclic_shift_admitted=cyc, tier_local_groups=tier_groups if cyc else None, max_workers=1, seed=20261214, model_arch=arch,
                )
            else:
                eval_t2[arm_name] = _eval_split_routed_dedup_b1(
                    eval_ep, base_mid, corpus.eval_tier2_48,
                    router=rtr, cyclic_shift_admitted=cyc, seed=20261214,
                    g0_base_eval=eval_t2["G0_raw"], probe_max=2, label=f"eval_t2:{arm_name}",
                    eval_cache=t2_b1_cache, model_arch=arch,
                    tier_local_groups=tier_groups if cyc else None,
                )

    if same_srv:
        ood_routed_g2 = sum(1 for t in corpus.eval_ood_16 if r_g2.route(t.format_prompt()).cluster_id is not None)
        if ood_routed_g2 == 0:
            # Mirror OOF_CHAT_64 / RET_CODING_48 fail-closed unrouted deduplication when 0/16 OOD tasks route:
            # [:4] bit-exact B=1 parity proof on both G0_raw & G2 + [4:] B=8 audit tail (~170s VAL saved).
            g0_o_head = v2._eval_split_routed_v2(
                eval_ep, base_mid, corpus.eval_ood_16[:4], router=None, max_workers=1, seed=20261216, model_arch=arch,
            )
            probe_o = v2._eval_split_routed_v2(
                eval_ep, base_mid, corpus.eval_ood_16[:4], router=r_g2, max_workers=1, seed=20261216, model_arch=arch,
            )
            if (
                list(probe_o["ok"]) != list(g0_o_head["ok"])
                or list(probe_o["trunc_flags"]) != list(g0_o_head["trunc_flags"])
                or list(probe_o["think_counts"]) != list(g0_o_head["think_counts"])
            ):
                raise rsr.RoutedSkillError("E_SAME_SERVER_PARITY_DRIFT", "Unrouted B=1 eval_ood parity mismatch on same server!")
            g0_o_tail = v2._eval_split_routed_v2(
                eval_ep, base_mid, corpus.eval_ood_16[4:], router=None, max_workers=8, seed=20261220, model_arch=arch,
            )
            o_ok = list(g0_o_head["ok"]) + list(g0_o_tail["ok"])
            o_trunc = list(g0_o_head["trunc_flags"]) + list(g0_o_tail["trunc_flags"])
            o_think = list(g0_o_head["think_counts"]) + list(g0_o_tail["think_counts"])
            ood_summary = {
                "total": len(corpus.eval_ood_16),
                "passed": sum(o_ok),
                "pass_rate": round(sum(o_ok) / max(1, len(corpus.eval_ood_16)), 6),
                "ok": o_ok,
                "routed_clusters": [None] * len(corpus.eval_ood_16),
                "routed_count": 0,
                "routed_rate": 0.0,
                "parity_probe_unrouted_n": 4,
                "trunc_rate": round(sum(1 for fl in o_trunc if fl) / max(1, len(corpus.eval_ood_16)), 6),
                "raw_think_hits": sum(o_think),
                "trunc_flags": o_trunc,
                "think_counts": o_think,
            }
            eval_ood["G0_raw"] = dict(ood_summary)
            eval_ood["G2"] = dict(ood_summary)
        else:
            eval_ood["G0_raw"] = v2._eval_split_routed_v2(
                eval_ep, base_mid, corpus.eval_ood_16, router=None, max_workers=1, seed=20261216, model_arch=arch,
            )
            eval_ood["G2"] = _eval_split_routed_dedup_b1(
                eval_ep, base_mid, corpus.eval_ood_16,
                router=r_g2, cyclic_shift_admitted=False, seed=20261216,
                g0_base_eval=eval_ood["G0_raw"], probe_max=2, label="eval_ood:G2", model_arch=arch,
            )
    else:
        eval_ood["G0_raw"] = v2._eval_split_routed_v2(
            eval_ep, base_mid, corpus.eval_ood_16, router=None, max_workers=1, seed=20261216, model_arch=arch,
        )
        eval_ood["G2"] = v2._eval_split_routed_v2(
            eval_ep, base_mid, corpus.eval_ood_16, router=r_g2, max_workers=1, seed=20261216, model_arch=arch,
        )

    if same_srv:
        chat_routed_g2 = sum(1 for t in corpus.oof_chat_64 if r_g2.route(t.prompt).cluster_id is not None)
        ret_routed_g2 = sum(1 for t in corpus.ret_coding_48 if r_g2.route(t.format_prompt()).cluster_id is not None)
        if chat_routed_g2 == 0:
            # Evaluate [:4] at bit-exact B=1 for paired parity proof, and remaining unrouted [4:] at B=8 to preserve VAL lockbox headroom!
            g0_c_head = rss1._eval_chat_routed(eval_ep, base_mid, corpus.oof_chat_64[:4], router=None, max_workers=1, model_arch=arch)
            probe_c = rss1._eval_chat_routed(eval_ep, base_mid, corpus.oof_chat_64[:4], router=r_g2, max_workers=1, model_arch=arch)
            if list(probe_c["ok"]) != list(g0_c_head["ok"]):
                raise rsr.RoutedSkillError("E_SAME_SERVER_PARITY_DRIFT", "Unrouted B=1 chat parity mismatch on same server!")
            g0_c_tail = rss1._eval_chat_routed(eval_ep, base_mid, corpus.oof_chat_64[4:], router=None, max_workers=8, model_arch=arch)
            g0_chat_ok_val = list(g0_c_head["ok"]) + list(g0_c_tail["ok"])
            g2_chat_b1 = {
                "total": len(corpus.oof_chat_64),
                "passed": sum(g0_chat_ok_val),
                "ok": g0_chat_ok_val,
                "routed_count": 0,
                "routed_rate": 0.0,
                "parity_probe_n": 4,
                "trunc_rate": round((round(g0_c_head["trunc_rate"] * g0_c_head["total"]) + round(g0_c_tail["trunc_rate"] * g0_c_tail["total"])) / max(1, len(corpus.oof_chat_64)), 6),
                "raw_think_hits": int(g0_c_head["raw_think_hits"]) + int(g0_c_tail["raw_think_hits"]),
            }
        else:
            g0_chat_b1 = rss1._eval_chat_routed(eval_ep, base_mid, corpus.oof_chat_64, router=None, max_workers=1, model_arch=arch)
            g0_chat_ok_val = g0_chat_b1["ok"]
            g2_chat_b1 = rss1._eval_chat_routed(eval_ep, base_mid, corpus.oof_chat_64, router=r_g2, max_workers=1, model_arch=arch)
        if ret_routed_g2 == 0:
            g0_r_head = v2._eval_split_routed_v2(eval_ep, base_mid, corpus.ret_coding_48[:4], router=None, max_workers=1, model_arch=arch)
            probe_r = v2._eval_split_routed_v2(eval_ep, base_mid, corpus.ret_coding_48[:4], router=r_g2, max_workers=1, model_arch=arch)
            if (
                list(probe_r["ok"]) != list(g0_r_head["ok"])
                or list(probe_r["trunc_flags"]) != list(g0_r_head["trunc_flags"])
                or list(probe_r["think_counts"]) != list(g0_r_head["think_counts"])
            ):
                raise rsr.RoutedSkillError("E_SAME_SERVER_PARITY_DRIFT", "Unrouted B=1 ret_coding parity mismatch on same server!")
            g0_r_tail = v2._eval_split_routed_v2(eval_ep, base_mid, corpus.ret_coding_48[4:], router=None, max_workers=8, model_arch=arch)
            g0_ret_ok_val = list(g0_r_head["ok"]) + list(g0_r_tail["ok"])
            r_trunc = list(g0_r_head["trunc_flags"]) + list(g0_r_tail["trunc_flags"])
            r_think = list(g0_r_head["think_counts"]) + list(g0_r_tail["think_counts"])
            g2_ret_b1 = {
                "total": len(corpus.ret_coding_48),
                "passed": sum(g0_ret_ok_val),
                "pass_rate": round(sum(g0_ret_ok_val) / max(1, len(corpus.ret_coding_48)), 6),
                "ok": g0_ret_ok_val,
                "routed_count": 0,
                "routed_rate": 0.0,
                "parity_probe_n": 4,
                "trunc_rate": round(sum(1 for fl in r_trunc if fl) / max(1, len(corpus.ret_coding_48)), 6),
                "raw_think_hits": sum(r_think),
            }
        else:
            g0_ret_b1 = v2._eval_split_routed_v2(eval_ep, base_mid, corpus.ret_coding_48, router=None, max_workers=1, model_arch=arch)
            g0_ret_ok_val = g0_ret_b1["ok"]
            g2_ret_b1 = _eval_split_routed_dedup_b1(
                eval_ep, base_mid, corpus.ret_coding_48,
                router=r_g2, cyclic_shift_admitted=False, seed=20261207,
                g0_base_eval=g0_ret_b1, probe_max=2, label="ret_coding_48:G2", model_arch=arch,
            )
    else:
        g0_chat_ok_val = base["oof_chat_64"]["ok"]
        g0_ret_ok_val = base["ret_coding_48"]["ok"]
        g2_chat_b1 = rss1._eval_chat_routed(eval_ep, base_mid, corpus.oof_chat_64, router=r_g2, max_workers=1, model_arch=arch)
        g2_ret_b1 = v2._eval_split_routed_v2(eval_ep, base_mid, corpus.ret_coding_48, router=r_g2, max_workers=1, model_arch=arch)
    val_wall_secs = round(time.perf_counter() - t_val0, 2)
    val_secs = round(val_wall_secs + val_extra_worker_secs, 2)
    v2._track_budget(ws, pool="VAL", stage="eval_stage_b", secs=val_secs)

    in_tasks = corpus.eval_tier2_48 + corpus.eval_tier1_16
    pre_in_routed = sum(
        1 for t in in_tasks if r_g2.route(t.format_prompt(), ignore_admitted_filter=True).cluster_id is not None
    ) / max(1, len(in_tasks))

    decision, details = evaluate_v4_confirm_gate(
        arm_tier2_ok={a: eval_t2[a]["ok"] for a, _, _ in arm_specs_6},
        arm_tier1_ok={a: eval_t1[a]["ok"] for a in eval_t1},
        arm_ood_ok={a: eval_ood[a]["ok"] for a in eval_ood},
        g0_chat_ok=g0_chat_ok_val,
        g2_chat_ok=g2_chat_b1["ok"],
        g0_ret_ok=g0_ret_ok_val,
        g2_ret_ok=g2_ret_b1["ok"],
        arm_trunc_rates={
            a: (
                round(eval_t2[a]["trunc_rate"] * eval_t2[a]["total"])
                + (round(eval_ood[a]["trunc_rate"] * eval_ood[a]["total"]) if a in eval_ood else 0)
                + (round(eval_t1[a]["trunc_rate"] * eval_t1[a]["total"]) if a in eval_t1 else 0)
            )
            / max(
                1,
                eval_t2[a]["total"]
                + (eval_ood[a]["total"] if a in eval_ood else 0)
                + (eval_t1[a]["total"] if a in eval_t1 else 0),
            )
            for a, _, _ in arm_specs_6
        },
        arm_think_hits={
            a: eval_t2[a]["raw_think_hits"]
            + (eval_ood[a]["raw_think_hits"] if a in eval_ood else 0)
            + (eval_t1[a]["raw_think_hits"] if a in eval_t1 else 0)
            for a, _, _ in arm_specs_6
        },
        in_family_routed_rate=pre_in_routed,
        g2_admitted_clusters=r_g2.admitted_clusters,
        g2_strictly_upgraded_clusters=g2_strictly_upgraded,
        placebo_shuffled_exec_pass_rate=float(pl_audit["exec_pass_rate"]),
    )
    confirm_payload = details | {
        "b_eval_used": 1,
        "cluster_gate_g2": det_g2,
        "cluster_gate_frozen": det_fr,
        "frozen_admitted": fr_final_adm,
        "eval_tier2_48": {a: {k: v for k, v in r.items() if k != "ok"} for a, r in eval_t2.items()},
        "eval_tier1_16": {a: {k: v for k, v in r.items() if k != "ok"} for a, r in eval_t1.items()},
        "eval_ood_16": {a: {k: v for k, v in r.items() if k != "ok"} for a, r in eval_ood.items()},
        "g2_chat_64_b1": {k: v for k, v in g2_chat_b1.items() if k != "ok"},
        "g2_ret_48_b1": {k: v for k, v in g2_ret_b1.items() if k != "ok"},
        "serve_receipt": serve_rcpt,
        "val_worker_secs": val_secs,
    }
    confirm_path = ws / "stage_b_eval_confirm.json"
    v2._write_json(confirm_path, confirm_payload)
    try:
        import noble_ca_bridge as nca

        if nca.discover_rsi_noble_ca_bin():
            ca_pins: dict[str, Any] = {}
            for label, p in (
                ("router_g1", ws / "skillbank_g1" / "router.json"),
                ("router_g2", ws / "skillbank_g2" / "router.json"),
                ("stage_b_eval_confirm", confirm_path),
            ):
                if p.is_file():
                    ca_pins[label] = nca.put_file(p)["full_blob_blake3"]
            ca_pins["mantle_bridge"] = nca.export_and_verify_bridge(
                ws / "mantle_bridge_manifest.json"
            )
            confirm_payload["noble_ca_store"] = ca_pins
            v2._write_json(confirm_path, confirm_payload)
    except Exception as exc:  # noqa: BLE001
        print(f"[stage-b-confirm] warning: noble_ca_bridge publish skipped: {exc}", flush=True)
    print(json.dumps(details, indent=2), flush=True)
    if decision != "PROMOTE" and _use_hot_lora_parent(ws):
        _unload_fleet(ws)
    print(decision, flush=True)
    return 0


def format_envlab_lockbox_prompt(t: Mapping[str, Any]) -> str:
    """Format an exported blind `environment-lab` task identically to `SleepScaleTask.format_prompt()`."""
    tid = str(t.get("task_id", "envlab_task"))
    pr = str(t.get("prompt", ""))
    if bool(t.get("is_repo_task", False)):
        return f"Task ID: {tid}\n{pr}"
    if bool(t.get("is_noble_task", False)):
        return pr
    fn_name = str(t.get("fn_name", "solve"))
    sig = str(t.get("signature", "def solve(*args):"))
    checks = t.get("public_checks") or ()
    ex_lines: list[str] = []
    for idx, chk in enumerate(checks):
        args = chk.get("args") or ()
        fmt_args: list[str] = []
        for ai, a in enumerate(args):
            if fn_name == "solve_parity_shortest_path" and ai == 1 and isinstance(a, list):
                fmt_args.append(repr([tuple(e) for e in a]))
            else:
                fmt_args.append(repr(a))
        exp_raw = chk.get("expected", "")
        try:
            exp_val: Any = int(str(exp_raw))
        except ValueError:
            exp_val = exp_raw
        ex_lines.append(f"  Example {idx + 1}: {fn_name}({', '.join(fmt_args)}) == {exp_val!r}")
    ex_block = ("\n\nPublic examples:\n" + "\n".join(ex_lines)) if ex_lines else ""
    return (
        f"Task ID: {tid}\n"
        f"Function signature:\n```python\n{sig}\n```\n\n"
        f"Specification:\n{pr}"
        f"{ex_block}\n\n"
        "Emit ONLY the complete Python 3 implementation inside a single ```python block with ZERO `#` comments or prose."
    )


def cmd_blind_lockbox(args: argparse.Namespace) -> int:
    """Invoke independent single-use blind `environment-lab` lockbox at bit-exact `B = 1` across all 6 arms."""
    ws = Path(args.ws_dir).resolve()
    eval_sb = json.loads((ws / "stage_b_eval_confirm.json").read_text(encoding="utf-8"))
    if eval_sb.get("decision") != "PROMOTE":
        raise rsr.RoutedSkillError("E_LOCKBOX_GATE_CLOSED", f"Refusing lockbox spend because eval decision={eval_sb.get('decision')!r} != 'PROMOTE'")

    lockbox_cohorts = getattr(args, "cohorts", None)
    reserve_secs = lockbox_reserve_secs_for_cohorts(lockbox_cohorts)
    _, val_secs_now = v2._get_budget(ws)
    if val_secs_now + reserve_secs > VAL_BUDGET_CAP_SECS:
        raise rsr.RoutedSkillError("VOID_BUDGET_EXCEEDED", f"VAL budget {val_secs_now:.1f}s + {reserve_secs}s > {VAL_BUDGET_CAP_SECS}s")

    envlab_bin = Path(args.envlab_bin)
    lockbox_prefix = str(getattr(args, "lockbox_prefix", "python-algo"))
    lockbox_dir = ws / "blind_lockbox"
    tag = str(_load_run_cfg(ws).get("remote_tag", "routed_skill_v4")).replace("_", "-")
    lockbox_id = f"{tag}-{int(time.time())}"
    _pub_file, public_tasks = sss.seal_and_export_envlab_lockbox(
        envlab_bin=envlab_bin,
        lockbox_dir=lockbox_dir,
        lockbox_id=lockbox_id,
        subcommand_prefix=lockbox_prefix,
        cohorts=lockbox_cohorts,
    )
    r1 = rsr.UnsupervisedSkillRouter.load(ws / "skillbank_g1" / "router.json")
    r_g2 = rsr.UnsupervisedSkillRouter.load(ws / "skillbank_g2" / "router.json")
    r_fr = rsr.UnsupervisedSkillRouter.load(ws / "skillbank_frozen" / "router.json")
    r_pl_shuf = rsr.UnsupervisedSkillRouter.load(ws / "skillbank_placebo_shuffled" / "router.json")

    t0 = time.perf_counter()
    eval_eps = _eval_endpoints(ws)
    eval_ep = eval_eps[0]
    same_srv = bool(_load_run_cfg(ws).get("same_server_baseline", False))
    arch = _model_arch(ws)
    base_mid = _base_model_id(ws)
    arm_specs: tuple[tuple[str, rsr.UnsupervisedSkillRouter | None, bool], ...] = (
        ("G0_raw", None, False),
        ("G1", r1, False),
        ("G2", r_g2, False),
        ("frozen_G0", r_fr, False),
        ("placebo_wrong_route", r_g2, True),
        ("placebo_shuffled", r_pl_shuf, False),
    )
    prompts = [format_envlab_lockbox_prompt(t) for t in public_tasks]
    arm_codes: dict[str, dict[str, str]] = {}
    arm_route_counts: dict[str, dict[str, int]] = {}
    arm_trunc: dict[str, float] = {}
    arm_think: dict[str, int] = {}
    lb_cache: dict[tuple[str, int], sss.GenResponse] = {}
    lb_extra_worker_secs = 0.0

    try:
        _verify_fleet_parity(ws, prompts[:2], seed_base=20270301)

        def _eval_lb_arm(
            ep: str,
            arm_name: str,
            rtr: rsr.UnsupervisedSkillRouter | None,
            cyc: bool,
            base_cache: Mapping[tuple[str, int], sss.GenResponse],
        ) -> tuple[dict[str, Any], float]:
            ts = time.perf_counter()
            lb_tgroups = ((0, 1, 2, 3), (4, 5, 6, 7)) if (cyc and rtr is not None and rtr.k == 8) else None
            decs = [
                rtr.route(p, cyclic_shift_admitted=cyc, tier_local_groups=lb_tgroups)
                if rtr is not None
                else rsr.RouteDecision(None, 0.0, (), "base_model")
                for p in prompts
            ]
            mids = [base_mid if d.adapter_name == "base_model" else d.adapter_name for d in decs]
            if arm_name == "G0_raw" or not same_srv or not base_cache:
                resps = []
                for i in range(len(prompts)):
                    sss.reset_vllm_prefix_cache(ep)
                    resps.append(
                        sss._vllm_generate(ep, mids[i], prompts[i], temperature=0.0, seed=20261217 + i, model_arch=arch)
                    )
                parity_probes = 0
                cached_reused = 0
            else:
                cached_idxs = [i for i in range(len(prompts)) if (mids[i], i) in base_cache]
                cached_set = set(cached_idxs)
                uncached_idxs = [i for i in range(len(prompts)) if i not in cached_set]
                probe_idxs = cached_idxs[:2]
                probe_set = set(probe_idxs)
                eval_set = set(uncached_idxs) | probe_set
                resps = [base_cache[(mids[i], i)] if i in cached_set else None for i in range(len(prompts))]  # type: ignore[misc]
                drifted_lora_mids: set[str] = set()
                for i in sorted(eval_set):
                    sss.reset_vllm_prefix_cache(ep)
                    r = sss._vllm_generate(ep, mids[i], prompts[i], temperature=0.0, seed=20261217 + i, model_arch=arch)
                    if i in probe_set and r.text != base_cache[(mids[i], i)].text:
                        if mids[i] == base_mid:
                            raise rsr.RoutedSkillError(
                                "E_SAME_SERVER_PARITY_DRIFT",
                                f"Lockbox cached B=1 base-model parity mismatch on arm={arm_name} mid={mids[i]} idx={i}",
                            )
                        # vLLM punica LoRA-slot micro-rounding on a tie: invalidate cached reuse for this
                        # LoRA adapter and recompute EVERY item routed to it fresh (zero stale cache!).
                        drifted_lora_mids.add(mids[i])
                    resps[i] = r
                recomputed_drifted = 0
                if drifted_lora_mids:
                    for i in cached_idxs:
                        if i not in eval_set and mids[i] in drifted_lora_mids:
                            sss.reset_vllm_prefix_cache(ep)
                            resps[i] = sss._vllm_generate(
                                ep, mids[i], prompts[i], temperature=0.0, seed=20261217 + i, model_arch=arch
                            )
                            recomputed_drifted += 1
                parity_probes = len(probe_idxs)
                cached_reused = max(0, len(cached_idxs) - len(probe_idxs) - recomputed_drifted)
            return (
                {
                    "resps": resps,
                    "decs": decs,
                    "mids": mids,
                    "parity_probes": parity_probes,
                    "cached_reused": cached_reused,
                },
                round(time.perf_counter() - ts, 2),
            )

        if len(eval_eps) > 1 and same_srv:
            # 1. Shard G0_raw across verified identical Sparks
            t_g0 = time.perf_counter()
            g0_shards = mse.shard_indices(len(prompts), len(eval_eps))

            def _run_g0_lb_shard(ep: str, idxs: list[int]) -> tuple[list[tuple[int, sss.GenResponse]], float]:
                ts = time.perf_counter()
                out_s = [
                    (i, sss._vllm_generate(ep, base_mid, prompts[i], temperature=0.0, seed=20261217 + i, model_arch=arch))
                    for i in idxs
                ]
                return out_s, round(time.perf_counter() - ts, 2)

            g0_map: dict[int, sss.GenResponse] = {}
            g0_worker = 0.0
            with ThreadPoolExecutor(max_workers=len(eval_eps)) as pool:
                futs = [pool.submit(_run_g0_lb_shard, ep, idxs) for ep, idxs in zip(eval_eps, g0_shards) if idxs]
                for fut in futs:
                    pairs, dt = fut.result()
                    g0_worker += dt
                    for i, r in pairs:
                        g0_map[i] = r
            g0_resps = [g0_map[i] for i in range(len(prompts))]
            for i, r in enumerate(g0_resps):
                lb_cache[(base_mid, i)] = r
            lb_extra_worker_secs += max(0.0, g0_worker - (time.perf_counter() - t_g0))
            arm_codes["G0_raw"] = {str(t["task_id"]): r.text for t, r in zip(public_tasks, g0_resps)}
            arm_trunc["G0_raw"] = round(sum(1 for r in g0_resps if r.finish_reason == "length") / max(1, len(g0_resps)), 6)
            arm_think["G0_raw"] = sum(sss.check_raw_think_token_ids(r.token_ids, model_arch=arch) for r in g0_resps)
            arm_route_counts["G0_raw"] = {"routed_lora": 0, "base_model": len(prompts), "parity_probes": 0, "cached_reused": 0}

            # 2. Fan out LoRA arms in two waves (G1 + frozen_G0 first to populate G1 cache, then G2 + placebos)!
            lb_w1_specs = [s for s in arm_specs[1:] if s[0] in ("G1", "frozen_G0")]
            lb_w2_specs = [s for s in arm_specs[1:] if s[0] not in ("G1", "frozen_G0")]
            ordered_lb_w1, w1_wall, w1_worker = mse.run_parallel_arm_batches(
                lb_w1_specs,
                eval_eps,
                lambda ep, sp: _eval_lb_arm(ep, sp[0], sp[1], sp[2], lb_cache),
            )
            lb_extra_worker_secs += max(0.0, w1_worker - w1_wall)
            for (arm_name, _, _), info in ordered_lb_w1:
                if arm_name == "G1":
                    for i, (m_i, r_i) in enumerate(zip(info["mids"], info["resps"])):
                        lb_cache[(m_i, i)] = r_i
            ordered_lb_w2, w2_wall, w2_worker = mse.run_parallel_arm_batches(
                lb_w2_specs,
                eval_eps,
                lambda ep, sp: _eval_lb_arm(ep, sp[0], sp[1], sp[2], lb_cache),
            )
            lb_extra_worker_secs += max(0.0, w2_worker - w2_wall)
            ordered_lb = list(ordered_lb_w1) + list(ordered_lb_w2)
            for (arm_name, _, _), info in ordered_lb:
                resps = info["resps"]
                decs = info["decs"]
                arm_codes[arm_name] = {str(t["task_id"]): r.text for t, r in zip(public_tasks, resps)}
                arm_trunc[arm_name] = round(sum(1 for r in resps if r.finish_reason == "length") / max(1, len(resps)), 6)
                arm_think[arm_name] = sum(sss.check_raw_think_token_ids(r.token_ids, model_arch=arch) for r in resps)
                arm_route_counts[arm_name] = {
                    "routed_lora": sum(1 for d in decs if d.cluster_id is not None),
                    "base_model": sum(1 for d in decs if d.cluster_id is None),
                    "parity_probes": info["parity_probes"],
                    "cached_reused": info["cached_reused"],
                }
        else:
            for arm_name, rtr, cyc in arm_specs:
                info, _ = _eval_lb_arm(eval_ep, arm_name, rtr, cyc, lb_cache)
                resps = info["resps"]
                decs = info["decs"]
                if same_srv and arm_name in ("G0_raw", "G1"):
                    for i, (m_i, r_i) in enumerate(zip(info["mids"], resps)):
                        lb_cache[(m_i, i)] = r_i
                arm_codes[arm_name] = {str(t["task_id"]): r.text for t, r in zip(public_tasks, resps)}
                arm_trunc[arm_name] = round(sum(1 for r in resps if r.finish_reason == "length") / max(1, len(resps)), 6)
                arm_think[arm_name] = sum(sss.check_raw_think_token_ids(r.token_ids, model_arch=arch) for r in resps)
                arm_route_counts[arm_name] = {
                    "routed_lora": sum(1 for d in decs if d.cluster_id is not None),
                    "base_model": sum(1 for d in decs if d.cluster_id is None),
                    "parity_probes": info["parity_probes"],
                    "cached_reused": info["cached_reused"],
                }

        wall_elapsed = round(time.perf_counter() - t0, 2)
        elapsed = round(wall_elapsed + lb_extra_worker_secs, 2)
        v2._track_budget(ws, pool="VAL", stage="blind_lockbox", secs=elapsed)
        _, val_secs_after = v2._get_budget(ws)
        if val_secs_after > VAL_BUDGET_CAP_SECS:
            raise rsr.RoutedSkillError(
                "VOID_BUDGET_EXCEEDED",
                f"Post-lockbox VAL budget {val_secs_after:.1f}s > {VAL_BUDGET_CAP_SECS}s cap!",
            )

        sub_payload = sss.build_envlab_python_algo_submission(
            lockbox_id=lockbox_id,
            public_tasks=public_tasks,
            arm_codes=arm_codes,
        )
        sub_path = lockbox_dir / "submission.json"
        v2._write_json(sub_path, sub_payload)
        lb_rcpt = sss.grade_envlab_lockbox_with_replay_check(
            envlab_bin=envlab_bin,
            lockbox_dir=lockbox_dir,
            lockbox_id=lockbox_id,
            submission_path=sub_path,
            subcommand_prefix=lockbox_prefix,
        )
        lb_verdict, lb_summary = evaluate_lockbox_from_envlab_receipt(
            lb_rcpt,
            arm_trunc_rates=arm_trunc,
            arm_think_hits=arm_think,
            strict_all_contrasts=bool(getattr(args, "strict_lockbox_gate", False)),
            require_ood=lockbox_prefix.endswith("-ood"),
        )
        v2._write_json(
            ws / "blind_lockbox_receipt.json",
            lb_rcpt
            | {
                "lockbox_verdict": lb_verdict,
                "lockbox_evaluation": lb_summary,
                "b_eval_used": 1,
                "arm_route_counts": arm_route_counts,
                "arm_trunc_rates": arm_trunc,
                "arm_think_hits": arm_think,
                "val_wall_secs": wall_elapsed,
                "val_worker_secs": elapsed,
                "val_total_secs": val_secs_after,
            },
        )
        print(json.dumps(lb_summary, indent=2), flush=True)
    finally:
        if _use_hot_lora_parent(ws):
            _unload_fleet(ws)
    return 0


def cmd_dev_hold_seal(args: argparse.Namespace) -> int:
    ws = Path(args.ws_dir).resolve()
    unload_rcpt: dict[str, Any] | None = None
    if _use_hot_lora_parent(ws):
        unload_rcpt = _unload_fleet(ws)
    dev_s, val_s = v2._get_budget(ws)
    wave_name = str(_load_run_cfg(ws).get("wave", "Nemotron-RoutedSkill-RSI-v4"))
    payload: dict[str, Any] = {
        "wave": wave_name,
        "verdict": "HOLD_STAY_DEV",
        "existing_campaign_alpha_spent": 0.0,
        "eval_confirm_peeked": False,
        "lockbox_calls": 0,
        "dev_worker_secs": dev_s,
        "val_worker_secs": val_s,
    }
    if unload_rcpt is not None:
        payload["unload_receipt"] = unload_rcpt
    v2._write_json(ws / "final_wave_receipt.json", payload)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Nemotron/Qwen4 RoutedSkill-RSI Stage Runner (Path A)")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare-corpus")
    p_prep.add_argument("--ws-dir", required=True)
    p_prep.add_argument("--base-seed", type=int, default=2026121200)
    p_prep.add_argument("--wave-name", default="Nemotron-RoutedSkill-RSI-v4")
    p_prep.add_argument("--remote-tag", default="routed_skill_v4")
    p_prep.add_argument("--model-arch", choices=("nemotron_moe_surgical", "qwen4_moe_fp8"), default=sss.DEFAULT_MODEL_ARCH)
    p_prep.add_argument("--base-model-id", default=BASE_MODEL_ID_DEFAULT)
    p_prep.add_argument("--base-model-dir", default=BASE_MODEL_DIR_DEFAULT)
    p_prep.add_argument("--trainer-image", default=lfr.VLLM_IMAGE)
    p_prep.add_argument("--tier2-set", choices=("v4", "v7"), default="v4")
    p_prep.add_argument("--ladder", choices=("t1_to_t2", "t2_to_t3", "t3_to_t4", "repo_t1_to_t2", "noble_t1_to_t2"), default="t1_to_t2")
    p_prep.add_argument("--g1-per-family", type=int, default=16)
    p_prep.add_argument("--g2-per-family", type=int, default=10)
    p_prep.add_argument("--cg1-per-family", type=int, default=4)
    p_prep.add_argument("--cg2-per-family", type=int, default=4)
    p_prep.add_argument("--guard-per-family", type=int, default=8)
    p_prep.add_argument("--guard-tier", type=int, choices=(1, 2), default=1)
    p_prep.add_argument("--eval-t2-per-family", type=int, default=12)
    p_prep.add_argument("--repair-temp", type=float, default=DEFAULT_REPAIR_TEMP)
    p_prep.add_argument("--guard-max-workers", type=int, default=12)
    p_prep.add_argument("--same-server-baseline", action="store_true")
    p_prep.add_argument("--hot-lora-parent", action="store_true")
    p_prep.add_argument("--peer-endpoint", default="")
    p_prep.add_argument("--peer-host", default="")
    p_prep.add_argument("--canonicalize-sft-code", action="store_true")
    p_prep.add_argument("--expand-continual-router", action="store_true")
    p_prep.add_argument("--exclude-manifest", action="append", default=[])
    p_prep.set_defaults(func=cmd_prepare_corpus)

    p_base = sub.add_parser("baseline")
    p_base.add_argument("--ws-dir", required=True)
    p_base.add_argument("--endpoint", default=PARENT_ENDPOINT_DEFAULT)
    p_base.add_argument("--model-id", default=None)
    p_base.add_argument("--base-model-dir", default=None)
    p_base.add_argument("--ensure-server", action="store_true")
    p_base.set_defaults(func=cmd_baseline)

    p_sg1 = sub.add_parser("search-g1")
    p_sg1.add_argument("--ws-dir", required=True)
    p_sg1.add_argument("--endpoint", default=PARENT_ENDPOINT_DEFAULT)
    p_sg1.add_argument("--model-id", default=None)
    p_sg1.add_argument("--repair-turns", type=int, default=2)
    p_sg1.add_argument("--repair-temp", type=float, default=DEFAULT_REPAIR_TEMP)
    p_sg1.set_defaults(func=cmd_search_g1)

    p_tg1 = sub.add_parser("train-and-gate-g1")
    p_tg1.add_argument("--ws-dir", required=True)
    p_tg1.add_argument("--base-model-dir", default=None)
    p_tg1.add_argument("--max-steps", type=int, default=10)
    p_tg1.add_argument("--lr", type=float, default=2.4e-4)
    p_tg1.add_argument("--kl-beta", type=float, default=0.05)
    p_tg1.add_argument("--surprise-weight-alpha", type=float, default=0.0)
    p_tg1.add_argument("--surprise-weight-floor", type=float, default=0.25)
    p_tg1.add_argument("--surprise-weight-cap", type=float, default=4.0)
    p_tg1.add_argument("--repair-diff-weight", type=float, default=1.0)
    p_tg1.add_argument("--grad-accum", type=int, default=1)
    p_tg1.add_argument("--max-train-loss", type=float, default=None)
    p_tg1.add_argument("--g1-ceiling-pass-rate", type=float, default=0.0)
    p_tg1.add_argument("--lora-rank", type=int, default=16)
    p_tg1.add_argument("--lora-alpha", type=float, default=32.0)
    p_tg1.add_argument("--g1-pos-all-solved", action="store_true")
    p_tg1.add_argument("--reuse-g1-receipt", action="store_true")
    p_tg1.set_defaults(func=cmd_train_and_gate_g1)

    p_ssb = sub.add_parser("search-stage-b")
    p_ssb.add_argument("--ws-dir", required=True)
    p_ssb.add_argument("--repair-turns", type=int, default=2)
    p_ssb.add_argument("--repair-temp", type=float, default=DEFAULT_REPAIR_TEMP)
    p_ssb.add_argument("--stage-b-pos-all-solved", action="store_true")
    p_ssb.add_argument("--g1-fallback-base-after-turn", type=int, default=0)
    p_ssb.set_defaults(func=cmd_search_stage_b)

    p_tsb = sub.add_parser("train-stage-b")
    p_tsb.add_argument("--ws-dir", required=True)
    p_tsb.add_argument("--base-model-dir", default=None)
    p_tsb.add_argument("--g2-steps", type=int, default=10)
    p_tsb.add_argument("--g2-lr", type=float, default=2.2e-4)
    p_tsb.add_argument("--frozen-steps", type=int, default=14)
    p_tsb.add_argument("--frozen-lr", type=float, default=2.2e-4)
    p_tsb.add_argument("--kl-beta", type=float, default=0.05)
    p_tsb.add_argument("--kl-anchor-init-adapter", action="store_true")
    p_tsb.add_argument("--surprise-weight-alpha", type=float, default=0.0)
    p_tsb.add_argument("--surprise-weight-floor", type=float, default=0.25)
    p_tsb.add_argument("--surprise-weight-cap", type=float, default=4.0)
    p_tsb.add_argument("--repair-diff-weight", type=float, default=1.0)
    p_tsb.add_argument("--max-stage-b-epochs", type=float, default=2.0)
    p_tsb.add_argument("--stage-b-arms", choices=("all", "g2_only", "controls_only"), default="all")
    p_tsb.add_argument("--grad-accum", type=int, default=1)
    p_tsb.add_argument("--replay-t1-ratio", type=int, default=1)
    p_tsb.add_argument("--stage-b-pos-all-solved", action="store_true")
    p_tsb.add_argument("--cross-skill-g1-warmstart", action="store_true")
    p_tsb.add_argument("--lora-rank", type=int, default=16)
    p_tsb.add_argument("--lora-alpha", type=float, default=32.0)
    p_tsb.set_defaults(func=cmd_train_stage_b)

    p_gsb2 = sub.add_parser("gate-stage-b-g2-only")
    p_gsb2.add_argument("--ws-dir", required=True)
    p_gsb2.add_argument("--base-model-dir", default=None)
    p_gsb2.set_defaults(func=cmd_gate_stage_b_g2_only)

    p_csb = sub.add_parser("collect-stage-b-receipt")
    p_csb.add_argument("--ws-dir", required=True)
    p_csb.set_defaults(func=cmd_collect_stage_b_receipt)

    p_esb = sub.add_parser("eval-stage-b")
    p_esb.add_argument("--ws-dir", required=True)
    p_esb.add_argument("--base-model-dir", default=None)
    p_esb.set_defaults(func=cmd_eval_stage_b)

    p_lb = sub.add_parser("blind-lockbox")
    p_lb.add_argument("--ws-dir", required=True)
    p_lb.add_argument("--envlab-bin", default=str(Path.home() / ".local/bin/environment-lab"))
    p_lb.add_argument(
        "--lockbox-prefix",
        choices=("python-algo", "python-algo-t2", "python-algo-t3", "python-algo-t4", "python-repo-t2", "noble-nssa-t2", "noble-nssa-t2-ood"),
        default="python-algo",
    )
    p_lb.add_argument("--cohorts", type=int, default=None)
    p_lb.add_argument("--strict-lockbox-gate", action="store_true")
    p_lb.set_defaults(func=cmd_blind_lockbox)

    p_hold = sub.add_parser("dev-hold-seal")
    p_hold.add_argument("--ws-dir", required=True)
    p_hold.set_defaults(func=cmd_dev_hold_seal)

    args = p.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

"""Multi-Spark Parallel `B = 1` Evaluation & Hot-LoRA Fan-Out Engine (`gb10-node-1` + `gb10-node-3` [+ `gb10-node-2`]).

Functional Core / Imperative Shell separation (`AGENTS.md §8`):
- Pure deterministic sharding, arm partitioning, order-preserving result merging,
  and fail-closed cross-host token-ID parity validation live at the core (zero I/O).
- Parallel HTTP/SSH hot-LoRA sync, cross-host parity probing, and concurrent arm
  dispatch live in thin shell adapters that track BOTH real `wall_secs` and honest
  cumulative `cum_worker_secs` (`AGENTS.md §1`).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import time
from typing import Any, Callable, Mapping, Sequence, TypeVar

import vllm_hot_lora as vhl

T = TypeVar("T")


class MultiSparkError(RuntimeError):
    """Typed fail-closed error for multi-Spark serving, parity, and sharding."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message


@dataclass(frozen=True)
class SparkServeTarget:
    """One always-warm `--enable-lora` vLLM server in the Spark fleet."""

    endpoint: str
    ssh_host: str


# ---------------------------------------------------------------------------
# Functional Core (Pure, Deterministic, Zero I/O)
# ---------------------------------------------------------------------------

def shard_indices(total: int, num_shards: int) -> list[list[int]]:
    """Deterministically shard `0..total-1` interleaved across `num_shards` so every shard balances families."""
    if total < 0:
        raise MultiSparkError("E_MULTI_SPARK_CONFIG", f"total must be >= 0, got {total}")
    if num_shards < 1:
        raise MultiSparkError("E_MULTI_SPARK_CONFIG", f"num_shards must be >= 1, got {num_shards}")
    shards: list[list[int]] = [[] for _ in range(num_shards)]
    for idx in range(total):
        shards[idx % num_shards].append(idx)
    return shards


def partition_items_round_robin(items: Sequence[T], num_buckets: int) -> list[list[T]]:
    """Partition an ordered sequence (e.g. eval arms) round-robin across `num_buckets` serving Sparks."""
    if num_buckets < 1:
        raise MultiSparkError("E_MULTI_SPARK_CONFIG", f"num_buckets must be >= 1, got {num_buckets}")
    buckets: list[list[T]] = [[] for _ in range(num_buckets)]
    for idx, item in enumerate(items):
        buckets[idx % num_buckets].append(item)
    return buckets


def verify_token_id_parity(
    *,
    ref_endpoint: str,
    peer_endpoint: str,
    ref_token_ids: Sequence[Sequence[int]],
    peer_token_ids: Sequence[Sequence[int]],
    ref_finish_reasons: Sequence[str] | None = None,
    peer_finish_reasons: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Fail-closed bit-exact cross-host `B = 1` token-ID parity verification."""
    if not ref_token_ids or len(ref_token_ids) != len(peer_token_ids):
        raise MultiSparkError(
            "E_CROSS_HOST_PARITY_DRIFT",
            f"Parity probe length mismatch between {ref_endpoint} ({len(ref_token_ids)}) and {peer_endpoint} ({len(peer_token_ids)})",
        )
    for idx, (r_ids, p_ids) in enumerate(zip(ref_token_ids, peer_token_ids)):
        if tuple(int(x) for x in r_ids) != tuple(int(x) for x in p_ids):
            raise MultiSparkError(
                "E_CROSS_HOST_PARITY_DRIFT",
                f"Token-ID drift on probe #{idx} between {ref_endpoint} (len={len(r_ids)}) and {peer_endpoint} (len={len(p_ids)})",
            )
        if ref_finish_reasons is not None and peer_finish_reasons is not None:
            if ref_finish_reasons[idx] != peer_finish_reasons[idx]:
                raise MultiSparkError(
                    "E_CROSS_HOST_PARITY_DRIFT",
                    f"finish_reason drift on probe #{idx}: {ref_finish_reasons[idx]!r} != {peer_finish_reasons[idx]!r}",
                )
    return {
        "ref_endpoint": ref_endpoint,
        "peer_endpoint": peer_endpoint,
        "probes_verified": len(ref_token_ids),
        "exact_token_id_match": True,
    }


def merge_sharded_eval_results(
    total: int,
    shards: Sequence[tuple[Sequence[int], Mapping[str, Any]]],
) -> dict[str, Any]:
    """Order-preserving merge of sharded `_eval_split_routed_*` receipts back into one canonical receipt."""
    if total < 0:
        raise MultiSparkError("E_MULTI_SPARK_CONFIG", f"total must be >= 0, got {total}")
    ok_list: list[bool] = [False] * total
    routed_clusters: list[int | None] = [None] * total
    trunc_flags: list[bool] = [False] * total
    think_counts: list[int] = [0] * total
    seen: set[int] = set()
    parity_probes = 0
    cached_reused = 0

    for idxs, res in shards:
        s_ok = list(res["ok"])
        s_rc = list(res.get("routed_clusters") or [None] * len(idxs))
        s_tr = list(res.get("trunc_flags") or [False] * len(idxs))
        s_th = list(res.get("think_counts") or [0] * len(idxs))
        if len(idxs) != len(s_ok):
            raise MultiSparkError(
                "E_MULTI_SPARK_SHARD_MISMATCH",
                f"Shard index count {len(idxs)} != ok count {len(s_ok)}",
            )
        parity_probes += int(res.get("parity_probe_unrouted_n", 0))
        cached_reused += int(res.get("cached_reused_n", 0))
        for local_i, orig_i in enumerate(idxs):
            if orig_i < 0 or orig_i >= total or orig_i in seen:
                raise MultiSparkError(
                    "E_MULTI_SPARK_SHARD_MISMATCH",
                    f"Invalid or duplicate shard index {orig_i} for total={total}",
                )
            seen.add(orig_i)
            ok_list[orig_i] = bool(s_ok[local_i])
            routed_clusters[orig_i] = s_rc[local_i]
            trunc_flags[orig_i] = bool(s_tr[local_i])
            think_counts[orig_i] = int(s_th[local_i])

    if len(seen) != total:
        raise MultiSparkError(
            "E_MULTI_SPARK_SHARD_MISMATCH",
            f"Merged shards covered {len(seen)}/{total} indices",
        )
    routed_count = sum(1 for c in routed_clusters if c is not None)
    trunc_count = sum(1 for fl in trunc_flags if fl)
    out: dict[str, Any] = {
        "total": total,
        "passed": sum(ok_list),
        "pass_rate": round(sum(ok_list) / max(1, total), 6),
        "ok": ok_list,
        "routed_clusters": routed_clusters,
        "routed_count": routed_count,
        "routed_rate": round(routed_count / max(1, total), 6),
        "trunc_rate": round(trunc_count / max(1, total), 6),
        "raw_think_hits": sum(think_counts),
        "trunc_flags": trunc_flags,
        "think_counts": think_counts,
    }
    if parity_probes or cached_reused:
        out["parity_probe_unrouted_n"] = parity_probes
        out["cached_reused_n"] = cached_reused
    return out


# ---------------------------------------------------------------------------
# Imperative Shell (Parallel Hot-LoRA Sync, Cross-Host Parity, & Arm Fan-Out)
# ---------------------------------------------------------------------------

def sync_and_hot_swap_fleet(
    targets: Sequence[SparkServeTarget],
    adapter_map: Mapping[str, str],
    *,
    base_model_id: str,
    src_host: str,
    max_loras: int,
    unload_stale: bool = True,
) -> dict[str, Any]:
    """Sync & hot-swap `adapter_map` across all configured serving Sparks in parallel."""
    if not targets:
        raise MultiSparkError("E_MULTI_SPARK_CONFIG", "At least one SparkServeTarget is required")
    t0 = time.perf_counter()

    def _one(tgt: SparkServeTarget) -> tuple[str, dict[str, Any]]:
        rcpt = vhl.sync_and_hot_swap(
            tgt.endpoint,
            adapter_map,
            base_model_id=base_model_id,
            src_host=src_host,
            dst_host=tgt.ssh_host,
            max_loras=max_loras,
            unload_stale=unload_stale,
        )
        return tgt.endpoint, rcpt

    if len(targets) == 1:
        ep, r = _one(targets[0])
        return r | {"fleet_endpoints": [ep]}

    per_ep: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=len(targets)) as pool:
        for ep, rcpt in pool.map(_one, targets):
            per_ep[ep] = rcpt
    return {
        "mode": "vllm_hot_lora_fleet",
        "cold_boot_secs": 0.0,
        "fleet_endpoints": [t.endpoint for t in targets],
        "sha256_all_verified": all(bool(r.get("sha256_all_verified", False)) for r in per_ep.values()),
        "total_swap_secs": round(time.perf_counter() - t0, 3),
        "per_endpoint": per_ep,
    }


def unload_fleet_adapters(
    targets: Sequence[SparkServeTarget],
    *,
    base_model_id: str,
) -> dict[str, Any]:
    """Unload all active LoRA adapters across all serving Sparks cleanly (best-effort across all targets)."""
    out: dict[str, Any] = {}
    errors: dict[str, str] = {}
    for tgt in targets:
        try:
            out[tgt.endpoint] = vhl.hot_swap_lora_adapters(
                tgt.endpoint, {}, base_model_id=base_model_id, unload_stale=True
            )
        except Exception as exc:  # noqa: BLE001
            errors[tgt.endpoint] = f"{type(exc).__name__}: {exc}"
    if errors:
        out["errors"] = errors
    return out


def verify_fleet_b1_parity(
    endpoints: Sequence[str],
    *,
    base_model_id: str,
    probe_prompts: Sequence[str],
    generate_fn: Callable[[str, str, str, int], Any],
    seed_base: int = 20270001,
) -> list[dict[str, Any]]:
    """Run greedy `B = 1` probes across all endpoints and assert exact token-ID match against `endpoints[0]`."""
    if len(endpoints) <= 1:
        return []
    if not probe_prompts:
        raise MultiSparkError("E_MULTI_SPARK_CONFIG", "probe_prompts must be non-empty for cross-host parity")

    def _probe_ep(ep: str) -> tuple[str, list[tuple[int, ...]], list[str]]:
        tids: list[tuple[int, ...]] = []
        fins: list[str] = []
        for idx, p in enumerate(probe_prompts):
            r = generate_fn(ep, base_model_id, p, seed_base + idx)
            tids.append(tuple(int(x) for x in r.token_ids))
            fins.append(str(r.finish_reason))
        return ep, tids, fins

    results: dict[str, tuple[list[tuple[int, ...]], list[str]]] = {}
    with ThreadPoolExecutor(max_workers=len(endpoints)) as pool:
        for ep, tids, fins in pool.map(_probe_ep, endpoints):
            results[ep] = (tids, fins)

    ref_ep = endpoints[0]
    ref_tids, ref_fins = results[ref_ep]
    receipts: list[dict[str, Any]] = []
    for peer_ep in endpoints[1:]:
        p_tids, p_fins = results[peer_ep]
        receipts.append(
            verify_token_id_parity(
                ref_endpoint=ref_ep,
                peer_endpoint=peer_ep,
                ref_token_ids=ref_tids,
                peer_token_ids=p_tids,
                ref_finish_reasons=ref_fins,
                peer_finish_reasons=p_fins,
            )
        )
    return receipts


def run_parallel_arm_batches(
    arms: Sequence[T],
    endpoints: Sequence[str],
    run_arm_fn: Callable[[str, T], tuple[Any, float]],
) -> tuple[list[tuple[T, Any]], float, float]:
    """Execute independent arms in parallel across `endpoints`, returning `(ordered_results, wall_secs, cum_worker_secs)`."""
    if not endpoints:
        raise MultiSparkError("E_MULTI_SPARK_CONFIG", "endpoints must be non-empty")
    t_wall0 = time.perf_counter()
    buckets = partition_items_round_robin(list(arms), len(endpoints))

    def _run_bucket(ep: str, bucket: Sequence[T]) -> list[tuple[T, Any, float]]:
        out: list[tuple[T, Any, float]] = []
        for arm in bucket:
            val, secs = run_arm_fn(ep, arm)
            out.append((arm, val, float(secs)))
        return out

    by_arm_idx: dict[int, Any] = {}
    cum_worker = 0.0
    arm_to_indices: dict[int, list[int]] = {}
    for i, a in enumerate(arms):
        arm_to_indices.setdefault(id(a), []).append(i)

    with ThreadPoolExecutor(max_workers=len(endpoints)) as pool:
        futs = [pool.submit(_run_bucket, ep, bkt) for ep, bkt in zip(endpoints, buckets) if bkt]
        for fut in futs:
            for arm, val, secs in fut.result():
                idx = arm_to_indices[id(arm)].pop(0)
                by_arm_idx[idx] = val
                cum_worker += secs

    wall_secs = round(time.perf_counter() - t_wall0, 2)
    ordered = [(arms[i], by_arm_idx[i]) for i in range(len(arms))]
    return ordered, wall_secs, round(cum_worker, 2)

"""Phase A2 (100x RSI): Compositional Noble Skill Library & Hierarchical Warm-Start Planner.

Gives `G_{t+1}` genuine compositional leverage over cold `frozen_G0`:
  1. Maintains a cryptographically hashed catalog of verified `G1`/`G2` Noble v3 idioms
     (branchless `@ct` masks, keyed folds, stride-4 TLV unpackers, Q8.8 saturating accumulators,
     bitvec membership probes, bounded slab updates) so Tier-3+ proposals compose two verified
     prior primitives inside a single compile-friendly `for i in 0u64..n` loop.
  2. Plans **similarity-weighted hierarchical LoRA warm-start merges** across up to `max_parents=2`
     prior specialist adapters when a new compositional cluster aligns with multiple prior slots
     (avoiding both blind `g2_c0` negative KL transfer and single-slot bottlenecking).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class NobleSkillPrimitive:
    primitive_id: str
    generation: int
    domain: str
    idiom_summary: str
    noble_snippet: str
    snippet_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _prim(primitive_id: str, generation: int, domain: str, idiom_summary: str, noble_snippet: str) -> NobleSkillPrimitive:
    return NobleSkillPrimitive(
        primitive_id=primitive_id,
        generation=generation,
        domain=domain,
        idiom_summary=idiom_summary,
        noble_snippet=noble_snippet.strip(),
        snippet_sha256=hashlib.sha256(noble_snippet.strip().encode("utf-8")).hexdigest()[:16],
    )


# Canonical G1/G2 verified Noble v3 primitives internalized by champion specialists.
VERIFIED_SKILL_LIBRARY: tuple[NobleSkillPrimitive, ...] = (
    _prim(
        "g1_ct_branchless_mask",
        1,
        "ct_crypto_fold",
        "Constant-time branchless equality mask `0u64.wrapping_sub(eq_bit)` (zero secret-dependent `if`)",
        "let eq_bit: u64 = ((lhs ^ rhs) == 0u64) as u64;\nlet mask: u64 = 0u64.wrapping_sub(eq_bit);\nlet picked: u64 = (a & mask) | (b & !mask);",
    ),
    _prim(
        "g1_keyed_rolling_fold",
        1,
        "ct_crypto_fold",
        "Keyed multiplicative-XOR rolling state fold with `P_A`/`P_B`",
        "acc = (acc.wrapping_mul(P_A).wrapping_add(word ^ key_byte ^ i)) & 0x7FFF_FFFFu64;",
    ),
    _prim(
        "g2_stride4_tlv_unpack",
        2,
        "wire_frame_codec",
        "Single-pass stride-4 record unpack with masked 2-bit tag + 16-bit payload word",
        "let off: u64 = (i * 4u64) & 60u64;\nlet tag: u64 = (frame[off] as u64) & 3u64;\nlet val: u64 = (frame[(off + 1u64) & 63u64] as u64) | ((frame[(off + 2u64) & 63u64] as u64) << 8u64);",
    ),
    _prim(
        "g2_q8_8_sat_accumulate",
        2,
        "fixed_point_dsp",
        "Q8.8 fixed-point weighted product with bounded saturating clamp",
        "let prod: u64 = (s.wrapping_mul(w)) >> 8u64;\nlet clamped: u64 = if prod > P_B { P_B } else { prod };",
    ),
    _prim(
        "g2_bitvec_probe_mask",
        2,
        "bitvec_index_scan",
        "Bounded bit-probe membership `(bits[q >> 3] >> (q & 7)) & 1` converted to branchless mask",
        "let bit: u64 = ((bits[(q >> 3u64) & 63u64] as u64) >> (q & 7u64)) & 1u64;\nlet hit_mask: u64 = 0u64.wrapping_sub(bit);",
    ),
    _prim(
        "g2_priority_token_bucket",
        2,
        "graph_queue_sched",
        "Packed 4-byte job descriptor priority/cost token-bucket branchless debit",
        "let ok: u64 = (tokens >= cost) as u64;\nlet m: u64 = 0u64.wrapping_sub(ok);\ntokens = tokens.wrapping_sub(cost & m);",
    ),
)

# Domain -> canonical pair of prior primitives to compose in Tier-3+ proposals
DOMAIN_COMPOSITION_RECIPES: Mapping[str, tuple[str, str]] = {
    "ct_crypto_fold": ("g1_ct_branchless_mask", "g1_keyed_rolling_fold"),
    "wire_frame_codec": ("g2_stride4_tlv_unpack", "g1_keyed_rolling_fold"),
    "fixed_point_dsp": ("g2_q8_8_sat_accumulate", "g1_ct_branchless_mask"),
    "atomic_wal_state": ("g2_stride4_tlv_unpack", "g1_keyed_rolling_fold"),
    "bitvec_index_scan": ("g2_bitvec_probe_mask", "g1_keyed_rolling_fold"),
    "graph_queue_sched": ("g2_priority_token_bucket", "g2_q8_8_sat_accumulate"),
}


def skill_library_index() -> dict[str, NobleSkillPrimitive]:
    return {p.primitive_id: p for p in VERIFIED_SKILL_LIBRARY}


def build_compositional_library_hint(
    domain: str,
    *,
    epoch_idx: int,
    kamacite_nssa_available: bool = False,
) -> str:
    """Build a single-pass Tier-3+ compositional directive composing two verified G1/G2 primitives."""
    idx = skill_library_index()
    p1_id, p2_id = DOMAIN_COMPOSITION_RECIPES.get(domain, ("g1_ct_branchless_mask", "g1_keyed_rolling_fold"))
    p1, p2 = idx[p1_id], idx[p2_id]
    extra = (
        " Align fixed-point scaling with dimensional invariants (`kamacite` `.nssa` style)."
        if kamacite_nssa_available and domain == "fixed_point_dsp"
        else ""
    )
    return (
        f"COMPOSITIONAL TIER-3 SKILL STACK (Epoch {epoch_idx}, SINGLE-PASS ONLY): "
        f"Inside ONE bounded `for i in 0u64..count` loop (NEVER `while`/`loop`, NEVER early `return -1`), "
        f"compose BOTH prior verified skills:\n"
        f"  [Skill A: {p1.primitive_id}] {p1.idiom_summary}\n"
        f"  [Skill B: {p2.primitive_id}] {p2.idiom_summary}\n"
        f"Write the exact step-by-step bitwise/arithmetic formulas (every mask, shift, initializer, and `P_A`/`P_B` use) "
        f"in `SPEC:` so an independent solver can match the exact `i64` output from `SPEC:` alone (NEVER mention `example_mix`).{extra}"
    )


@dataclass(frozen=True)
class HierarchicalWarmstartPlan:
    mode: str  # "cold_g0" | "single_parent" | "hierarchical_blend"
    parents: tuple[tuple[str, str, float, float], ...]  # (adapter_name, remote_path, blend_weight, cosine)
    top_cosine: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "top_cosine": round(self.top_cosine, 6),
            "parents": [
                {
                    "adapter": ad,
                    "remote_path": path,
                    "blend_weight": round(w, 6),
                    "cosine": round(c, 6),
                }
                for ad, path, w, c in self.parents
            ],
        }


def plan_hierarchical_warmstart_blend(
    cluster_rows: Sequence[Mapping[str, Any]],
    *,
    exp_router: Any,
    prior_k: int,
    parent_adapter_names: Mapping[int, str],
    avail_map: Mapping[str, str],
    raw_prompt_by_tid: Mapping[str, str],
    min_cos: float = 0.20,
    second_min_cos: float = 0.25,
    max_parents: int = 2,
    temperature: float = 0.15,
) -> HierarchicalWarmstartPlan:
    """Compute similarity-gated single-parent or 2-parent hierarchical LoRA warm-start weights.

    - If highest mean cosine across prior slots < `min_cos`: returns `cold_g0` (`parents=()`),
      preventing negative KL transfer on orthogonal domains.
    - If `max_parents >= 2` and a second distinct prior adapter also clears `second_min_cos`:
      returns softmax-normalized blend weights `(w1, w2)` (`w1 + w2 == 1.0`, `w1 >= w2`) for
      additive LoRA warm-start composition across both prior skills!
    """
    import math

    if not cluster_rows or prior_k <= 0 or not avail_map:
        return HierarchicalWarmstartPlan(mode="cold_g0", parents=(), top_cosine=0.0)

    slot_sums: dict[int, float] = {}
    slot_counts: dict[int, int] = {}
    for row in cluster_rows:
        tid = str(row.get("task_id", ""))
        prompt = raw_prompt_by_tid.get(tid, str(row.get("prompt", "")))
        scores = exp_router.raw_scores(prompt)
        for ps in range(min(int(prior_k), len(scores))):
            ad_name = parent_adapter_names.get(ps)
            if not ad_name or ad_name == "base_model" or ad_name not in avail_map:
                continue
            sim = float(scores[ps])
            slot_sums[ps] = slot_sums.get(ps, 0.0) + sim
            slot_counts[ps] = slot_counts.get(ps, 0) + 1

    # Deduplicate by adapter name keeping highest mean cosine per adapter
    best_by_ad: dict[str, float] = {}
    for ps, cnt in slot_counts.items():
        if cnt <= 0:
            continue
        ad_name = parent_adapter_names[ps]
        mean_sim = slot_sums[ps] / float(cnt)
        if ad_name not in best_by_ad or mean_sim > best_by_ad[ad_name]:
            best_by_ad[ad_name] = mean_sim

    if not best_by_ad:
        return HierarchicalWarmstartPlan(mode="cold_g0", parents=(), top_cosine=0.0)

    ranked = sorted(best_by_ad.items(), key=lambda kv: (-kv[1], kv[0]))
    top_ad, top_cos = ranked[0]
    if top_cos < float(min_cos):
        return HierarchicalWarmstartPlan(mode="cold_g0", parents=(), top_cosine=round(top_cos, 6))

    selected: list[tuple[str, float]] = [(top_ad, top_cos)]
    if int(max_parents) >= 2 and len(ranked) >= 2:
        for ad, cos in ranked[1 : int(max_parents)]:
            if cos >= max(float(min_cos), float(second_min_cos)):
                selected.append((ad, cos))

    if len(selected) == 1:
        ad, cos = selected[0]
        return HierarchicalWarmstartPlan(
            mode="single_parent",
            parents=((ad, avail_map[ad], 1.0, round(cos, 6)),),
            top_cosine=round(top_cos, 6),
        )

    temp = max(0.02, float(temperature))
    max_c = selected[0][1]
    exps = [math.exp((c - max_c) / temp) for _, c in selected]
    denom = sum(exps) or 1.0
    weights = [e / denom for e in exps]
    # Enforce exact unit sum deterministically
    weights[-1] = max(0.0, 1.0 - sum(weights[:-1]))
    parents = tuple(
        (ad, avail_map[ad], round(w, 6), round(c, 6))
        for (ad, c), w in zip(selected, weights)
    )
    return HierarchicalWarmstartPlan(
        mode="hierarchical_blend",
        parents=parents,
        top_cosine=round(top_cos, 6),
    )

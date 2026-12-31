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
import json
from pathlib import Path
import re
from typing import Any, Mapping, Sequence


FORBIDDEN_REPLAY_TOKENS: tuple[str, ...] = ("eval", "val", "lockbox", "heldout", "anchor")
_FORBIDDEN_TASK_ID_RE = re.compile(
    r"(?:^|_)(?:eval|lockbox|heldout|anchor)(?:_|$)|(?:^|_)val_(?!v\d+$)",
    re.I,
)

# Domain-discriminating Noble v3 systems-kernel idiom detectors (pure FCIS).
# Deliberately excludes universal Noble boilerplate (`P_A`, `P_B`, `for i in 0..`, `@pre`) so
# orthogonal domains remain strictly gated to `cold_g0` instead of false-blending!
_STRUCTURAL_IDIOM_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ct_branchless_mask", re.compile(r"wrapping_sub\s*\(|@ct|constant[- ]time|branchless|hit_mask|eq_bit", re.I)),
    ("wrapping_mul_fold", re.compile(r"wrapping_mul|rolling|keyed.*fold|mac|digest|sponge", re.I)),
    ("stride_unpack", re.compile(r"stride|tlv|wire[- _]?frame|record.*unpack|payload.*tag|& 60u?64?", re.I)),
    ("saturating_clamp", re.compile(r"saturat|clamp|q8\.8|q16|fixed[- ]point|dsp|biquad|fir\b", re.I)),
    ("bitvec_probe", re.compile(r"bitvec|bitmap|bitset|>> 3u?64?|& 7u?64?|membership|bloom|popcount", re.I)),
    ("token_bucket", re.compile(r"token[- _]?bucket|credit|debit|priority[- _]?queue|sched|graph[- _]?queue", re.I)),
    ("wal_checksum", re.compile(r"\bwal\b|journal|ledger|crc|checksum|atomic[- _]?wal|commit[- _]?log", re.I)),
)


def extract_noble_structural_features(text: str) -> frozenset[str]:
    """Pure-FCIS structural Noble v3 operator/idiom signature extractor."""
    if not text:
        return frozenset()
    hits = [name for name, pat in _STRUCTURAL_IDIOM_PATTERNS if pat.search(text)]
    return frozenset(hits)


def structural_jaccard_similarity(a: frozenset[str], b: frozenset[str]) -> float:
    """Jaccard similarity over extracted Noble structural idiom sets (`0.0` if either empty)."""
    if not a or not b:
        return 0.0
    union = len(a | b)
    return float(len(a & b)) / float(union) if union > 0 else 0.0


def rank_goldilocks_families(
    family_probes: Sequence[Mapping[str, Any]],
    *,
    max_select: int = 3,
    target_rate: float = 0.40,
) -> list[dict[str, Any]]:
    """Rank DEV-probed candidate families to maximize Goldilocks solvability (`0 < turn0_rate < 1`)
    and cross-domain diversity BEFORE emitting held-out EVAL splits.

    Scoring tiers (strictly deterministic):
      - Tier 3 (ideal Goldilocks): `0 < turn0_hits < probe_total` — closest to `target_rate` wins.
      - Tier 2 (challenging, non-trivial): `turn0_hits == 0` with non-zero partial/syntax progress.
      - Tier 1 (hard `0/N`): `turn0_hits == 0`.
      - Tier 0 (saturated/trivial): `turn0_hits >= probe_total`.
    """
    if not family_probes:
        return []
    scored: list[dict[str, Any]] = []
    for idx, p in enumerate(family_probes):
        total = max(1, int(p.get("probe_total", 1)))
        hits = max(0, min(total, int(p.get("turn0_hits", 0))))
        rate = float(hits) / float(total)
        compile_ok = int(p.get("compile_ok_count", hits))
        if 0 < hits < total:
            tier = 3
            proximity = 1.0 - abs(rate - float(target_rate))
        elif hits == 0 and compile_ok > 0:
            tier = 2
            proximity = float(compile_ok) / float(total)
        elif hits == 0:
            tier = 1
            proximity = 0.0
        else:
            tier = 0
            proximity = 0.0
        entry = dict(p)
        entry["probe_index"] = int(p.get("probe_index", idx))
        entry["turn0_rate"] = round(rate, 4)
        entry["goldilocks_tier"] = tier
        entry["goldilocks_score"] = round(float(tier) * 10.0 + proximity, 6)
        scored.append(entry)

    # First pass: greedy domain-diverse selection among highest-scoring families; then fill remaining slots.
    ordered = sorted(
        scored,
        key=lambda e: (-float(e["goldilocks_score"]), int(e["probe_index"])),
    )
    want = max(1, int(max_select))
    chosen: list[dict[str, Any]] = []
    used_indices: set[int] = set()
    seen_domains: set[str] = set()
    for item in ordered:
        if len(chosen) >= want:
            break
        dom = str(item.get("domain") or "unknown")
        if dom not in seen_domains:
            chosen.append(item)
            used_indices.add(int(item["probe_index"]))
            seen_domains.add(dom)
    for item in ordered:
        if len(chosen) >= want:
            break
        if int(item["probe_index"]) not in used_indices:
            chosen.append(item)
            used_indices.add(int(item["probe_index"]))
    return chosen


def curate_dev_skill_replay_rows(
    epoch_dirs: Sequence[Path],
    *,
    current_epoch_index: int,
    current_family_ids: set[str] | frozenset[str] = frozenset(),
    current_spec_sha256s: set[str] | frozenset[str] = frozenset(),
    target_domain: str = "",
    target_features: frozenset[str] = frozenset(),
    max_rows: int = 4,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Curate up to `max_rows` verified DEV-only prior-epoch skill rows for `G_next` lineage replay.

    STRICT HYGIENE INVARIANTS (fail-closed):
      - Reads ONLY `sft_g_next.jsonl` from prior epochs (`epoch_index < current_epoch_index`).
      - Refuses any path, split, or task_id containing `eval`, `val`, `lockbox`, `heldout`, or `anchor`.
      - Excludes 100% of current-epoch `family_id` and `spec_sha256` overlap.
    """
    candidates: list[tuple[float, int, dict[str, Any]]] = []
    seen_tids: set[str] = set()
    seen_comp_shas: set[str] = set()
    scanned_epochs = 0

    for ep_dir in sorted(epoch_dirs, key=lambda p: p.name, reverse=True):
        ep_p = Path(ep_dir)
        sft_path = ep_p / "sft_g_next.jsonl"
        resolved_parts = [part.lower() for part in sft_path.resolve().parts]
        if any(tok in part for part in resolved_parts for tok in FORBIDDEN_REPLAY_TOKENS):
            raise RuntimeError(f"E_SKILL_REPLAY_FORBIDDEN_PATH: {sft_path}")
        if not sft_path.is_file():
            continue
        plan_path = ep_p / "epoch_plan.json"
        ep_idx = -1
        if plan_path.is_file():
            try:
                ep_idx = int(json.loads(plan_path.read_text(encoding="utf-8")).get("epoch_index", -1))
            except (OSError, ValueError, TypeError):
                ep_idx = -1
        if ep_idx >= int(current_epoch_index) and int(current_epoch_index) > 0:
            continue
        scanned_epochs += 1
        for raw in sft_path.read_text(encoding="utf-8").splitlines():
            if not raw.strip():
                continue
            row = json.loads(raw)
            row_split = str(row.get("split", "dev")).strip().lower()
            if any(tok in row_split for tok in FORBIDDEN_REPLAY_TOKENS):
                raise RuntimeError(f"E_SKILL_REPLAY_FORBIDDEN_SPLIT: {row_split!r}")
            tid = str(row.get("task_id") or "").strip()
            if _FORBIDDEN_TASK_ID_RE.search(tid):
                raise RuntimeError(f"E_SKILL_REPLAY_FORBIDDEN_TASK_ID: {tid!r}")
            if str(row.get("modality", "noble_v3")).strip().lower() not in ("noble", "noble_v3"):
                continue
            fam_id = str(row.get("family_id") or "").strip()
            if fam_id and fam_id in current_family_ids:
                continue
            prompt_txt = str(row.get("prompt") or "")
            comp_txt = str(row.get("completion") or "")
            if not tid or not prompt_txt or not comp_txt:
                continue
            spec_sha = str(
                row.get("spec_sha256")
                or hashlib.sha256(prompt_txt.encode("utf-8")).hexdigest()
            )
            if spec_sha in current_spec_sha256s:
                continue
            comp_sha = hashlib.sha256(comp_txt.encode("utf-8")).hexdigest()[:16]
            if tid in seen_tids or comp_sha in seen_comp_shas:
                continue
            seen_tids.add(tid)
            seen_comp_shas.add(comp_sha)

            row_feats = extract_noble_structural_features(prompt_txt + "\n" + comp_txt)
            sim = structural_jaccard_similarity(target_features, row_feats) if target_features else 0.0
            dom_bonus = 0.5 if (target_domain and target_domain in (fam_id + " " + tid + " " + prompt_txt).lower()) else 0.0
            fix_bonus = 0.35 if bool(row.get("is_fix", False)) else 0.0
            score = round(sim + dom_bonus + fix_bonus, 6)
            clean_row = {
                "record_id": f"replay_{ep_p.name}_{tid}",
                "task_id": tid,
                "family_id": fam_id or tid,
                "modality": "noble_v3",
                "prompt": prompt_txt,
                "completion": comp_txt,
                "is_fix": bool(row.get("is_fix", False)),
                "is_skill_replay": True,
                "source_epoch": ep_p.name,
            }
            if row.get("turn0_rejected"):
                clean_row["turn0_rejected"] = str(row["turn0_rejected"])
            if row.get("orpo_rejected"):
                clean_row["orpo_rejected"] = str(row["orpo_rejected"])
            candidates.append((score, ep_idx, clean_row))

    candidates.sort(key=lambda item: (-item[0], -item[1], item[2]["task_id"]))
    selected = [item[2] for item in candidates[: max(0, int(max_rows))]]
    manifest = {
        "schema": "rsi-lab.dev-skill-replay.v1",
        "source_split": "DEV_ONLY",
        "val_eval_lockbox_overlap": 0,
        "scanned_prior_epochs": scanned_epochs,
        "candidate_pool": len(candidates),
        "selected_count": len(selected),
        "source_epochs": sorted({str(r.get("source_epoch", "")) for r in selected}),
    }
    return selected, manifest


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
        f"Ensure both `P_A` and `P_B` non-trivially govern the composed output.{extra}"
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
    use_structural_sim: bool = False,
    prior_slot_features: Mapping[int, frozenset[str]] | None = None,
    structural_weight: float = 0.40,
) -> HierarchicalWarmstartPlan:
    """Compute similarity-gated single-parent or 2-parent hierarchical LoRA warm-start weights.

    - If highest mean cosine across prior slots < `min_cos`: returns `cold_g0` (`parents=()`),
      preventing negative KL transfer on orthogonal domains.
    - When `use_structural_sim=True`, blends router lexical cosine `(1 - structural_weight)` with
      Noble AST/operator-signature Jaccard `structural_weight` so compositional Tier-3 clusters
      align with both constituent prior specialists.
    - If `max_parents >= 2` and a second distinct prior adapter also clears `second_min_cos`:
      returns softmax-normalized blend weights `(w1, w2)` (`w1 + w2 == 1.0`, `w1 >= w2`) for
      exact SVD rank-`r` hierarchical LoRA composition across both prior skills!
    """
    import math

    if not cluster_rows or prior_k <= 0 or not avail_map:
        return HierarchicalWarmstartPlan(mode="cold_g0", parents=(), top_cosine=0.0)

    w_struct = max(0.0, min(0.8, float(structural_weight))) if use_structural_sim else 0.0
    slot_feats_map: dict[int, frozenset[str]] = {}
    if use_structural_sim:
        if prior_slot_features:
            slot_feats_map = {int(k): frozenset(v) for k, v in prior_slot_features.items()}
        elif hasattr(exp_router, "centroids"):
            for ps in range(min(int(prior_k), len(exp_router.centroids))):
                c_terms = " ".join(str(k) for k in exp_router.centroids[ps].keys())
                slot_feats_map[ps] = extract_noble_structural_features(c_terms)

    slot_sums: dict[int, float] = {}
    slot_counts: dict[int, int] = {}
    for row in cluster_rows:
        tid = str(row.get("task_id", ""))
        prompt = raw_prompt_by_tid.get(tid, str(row.get("prompt", "")))
        scores = exp_router.raw_scores(prompt)
        row_feats = (
            extract_noble_structural_features(prompt + "\n" + str(row.get("completion", "")))
            if use_structural_sim
            else frozenset()
        )
        for ps in range(min(int(prior_k), len(scores))):
            ad_name = parent_adapter_names.get(ps)
            if not ad_name or ad_name == "base_model" or ad_name not in avail_map:
                continue
            sim = float(scores[ps])
            if use_structural_sim and w_struct > 0.0:
                p_feats = slot_feats_map.get(ps, frozenset())
                s_sim = structural_jaccard_similarity(row_feats, p_feats)
                sim = (1.0 - w_struct) * sim + w_struct * s_sim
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
    sec_thresh = float(second_min_cos) if use_structural_sim else max(float(min_cos), float(second_min_cos))
    if int(max_parents) >= 2 and len(ranked) >= 2:
        for ad, cos in ranked[1 : int(max_parents)]:
            if cos >= sec_thresh:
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

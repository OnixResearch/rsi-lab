"""100x RSI v3 (Shift-Left Edition): Pure-FCIS Read-Only Shadow DEV Skill Donor Pool.

Strictly separates a read-only **Shadow DEV Skill Donor Pool** from Hard-Ratchet
`ChampionState.generation` promotion:
  - A candidate adapter that clears paired DEV/EVAL safety (`anchor_losses == 0`,
    `max_trunc_rate <= 0.05`, `vs_parent_wins > vs_parent_losses`, `vs_parent_p1 < 0.10`)
    may be admitted into the read-only shadow donor pool as a warm-start ingredient for
    future `G_next` exact SVD (`A + B -> AB`) blends.
  - Admission NEVER mutates `ChampionState.generation`, NEVER claims a promoted `G3`
    champion, and NEVER admits `lockbox` or `placebo` adapters (fail-closed).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import argparse
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
from typing import Any, Callable, Mapping, Sequence

from compositional_skill_lib import (
    extract_noble_structural_features,
    structural_jaccard_similarity,
)

SHADOW_DONOR_POOL_SCHEMA = "rsi-lab.shadow-donor-pool.v1"
MAX_SHADOW_DONORS = 12
MAX_DONOR_LEXICAL_TOKENS = 40
SHADOW_MAX_TRUNC_RATE = 0.05
SHADOW_MAX_P1 = 0.10
DEFAULT_FORK_HOST = "brittonr@192.168.1.234"
DEFAULT_SSH_PROXY_JUMP = "brittonr@100.91.82.77"

_META_EPOCH_DIR_RE = re.compile(r"^meta_epoch_(\d+)$")
_FORBIDDEN_DONOR_NAME_RE = re.compile(r"(?:lockbox|placebo)", re.IGNORECASE)
_FORBIDDEN_DONOR_PATH_RE = re.compile(
    r"(?:^|[/._-])(?:eval|val(?!_v\d+(?:$|[/._-]))|lockbox|heldout|anchor|placebo)(?:$|[/._-])",
    re.IGNORECASE,
)
_DEV_LEXICAL_TOKEN_RE = re.compile(r"(?<![a-z0-9_])[a-z][a-z0-9_]{2,}(?![a-z0-9_])")
_DEV_LEXICAL_SINGLE_TOKEN_RE = re.compile(r"^[a-z][a-z0-9_]{2,}$")
_EPOCH_FUNCTION_ID_RE = re.compile(r"^(?:noble_ep\d+|sp_ep\d+)(?:_|$)")
_DEV_LEXICAL_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "return",
        "let",
        "mut",
        "pub",
        "fn",
        "u64",
        "i64",
        "const",
        "spec",
        "noble",
        "rust",
        "code",
        "function",
        "implement",
        "must",
        "use",
        "with",
        "from",
        "that",
        "this",
        "only",
        "block",
        "fenced",
        "pre",
        "post",
    }
)


def extract_dev_lexical_tokens(
    texts: Sequence[str],
    *,
    max_tokens: int = MAX_DONOR_LEXICAL_TOKENS,
) -> tuple[str, ...]:
    """Pure-FCIS DEV lexical token extractor for shadow-donor virtual router centroids.

    Tokenizes strictly lowercase `[a-z][a-z0-9_]{2,}` tokens from DEV prompt/code texts,
    filters generic boilerplate stopwords and epoch/function-specific IDs (`noble_ep\\d+_*`,
    `sp_ep\\d+_*`), and returns the top-`max_tokens` (default 40) domain-discriminating
    tokens ordered by descending frequency with alphabetical tie-breaking.
    """
    limit = max(0, int(max_tokens))
    if limit <= 0 or not texts:
        return ()
    items: Sequence[str] = (texts,) if isinstance(texts, str) else texts
    counts: Counter[str] = Counter()
    for raw_text in items:
        if not raw_text:
            continue
        for tok in _DEV_LEXICAL_TOKEN_RE.findall(str(raw_text).lower()):
            if tok in _DEV_LEXICAL_STOPWORDS or _EPOCH_FUNCTION_ID_RE.match(tok):
                continue
            counts[tok] += 1
    if not counts:
        return ()
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return tuple(tok for tok, _ in ranked[:limit])


def _sanitize_lexical_tokens(
    raw_tokens: Any,
    *,
    max_tokens: int = MAX_DONOR_LEXICAL_TOKENS,
) -> tuple[str, ...]:
    """Sanitize, deduplicate (order-preserving), and cap serialized `lexical_tokens`."""
    limit = max(0, int(max_tokens))
    if limit <= 0 or not raw_tokens or isinstance(raw_tokens, (str, bytes)):
        return ()
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in raw_tokens:
        tok = str(item or "").strip().lower()
        if (
            not tok
            or tok in seen
            or tok in _DEV_LEXICAL_STOPWORDS
            or not _DEV_LEXICAL_SINGLE_TOKEN_RE.match(tok)
            or _EPOCH_FUNCTION_ID_RE.match(tok)
        ):
            continue
        seen.add(tok)
        cleaned.append(tok)
        if len(cleaned) >= limit:
            break
    return tuple(cleaned)


class ShadowDonorPoolError(RuntimeError):
    """Typed fail-closed error for the read-only Shadow DEV Skill Donor Pool."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message


def validate_donor_adapter_name(adapter_name: str) -> str:
    """Fail-closed validation refusing empty, `lockbox`, or `placebo` adapter names."""
    cleaned = str(adapter_name or "").strip()
    if not cleaned:
        raise ShadowDonorPoolError("E_SHADOW_DONOR_EMPTY_NAME", "Shadow donor adapter_name must be non-empty")
    if _FORBIDDEN_DONOR_NAME_RE.search(cleaned):
        raise ShadowDonorPoolError(
            "E_SHADOW_DONOR_FORBIDDEN_NAME",
            f"Refusing forbidden shadow donor adapter_name={cleaned!r} (lockbox/placebo disallowed)",
        )
    return cleaned


def validate_donor_remote_path(remote_path: str, *, adapter_name: str = "") -> str:
    """Fail-closed validation checking the FULL `remote_path` string (not only basename)."""
    cleaned = str(remote_path or "").strip()
    if not cleaned:
        raise ShadowDonorPoolError(
            "E_SHADOW_DONOR_EMPTY_PATH",
            f"Shadow donor {adapter_name!r} has empty remote_path",
        )
    if _FORBIDDEN_DONOR_PATH_RE.search(cleaned):
        raise ShadowDonorPoolError(
            "E_SHADOW_DONOR_FORBIDDEN_PATH",
            f"Refusing forbidden shadow donor remote_path={cleaned!r}",
        )
    return cleaned


@dataclass(frozen=True)
class ShadowDonorEntry:
    """Immutable record of a verified read-only DEV shadow donor specialist."""

    adapter_name: str
    remote_path: str
    source_epoch: str
    domain: str
    vs_parent_wins: int
    vs_parent_losses: int
    vs_parent_p1: float
    anchor_losses: int
    weights_sha256: str
    structural_features: tuple[str, ...] = ()
    lexical_tokens: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["structural_features"] = list(self.structural_features)
        d["lexical_tokens"] = list(_sanitize_lexical_tokens(self.lexical_tokens))
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ShadowDonorEntry":
        adapter_name = validate_donor_adapter_name(str(data.get("adapter_name", "")))
        remote_path = validate_donor_remote_path(str(data.get("remote_path", "")), adapter_name=adapter_name)
        raw_feats = data.get("structural_features") or ()
        feats = tuple(sorted({str(f).strip() for f in raw_feats if str(f).strip()}))
        lex_tokens = _sanitize_lexical_tokens(
            data.get("lexical_tokens"),
            max_tokens=MAX_DONOR_LEXICAL_TOKENS,
        )
        return cls(
            adapter_name=adapter_name,
            remote_path=remote_path,
            source_epoch=str(data.get("source_epoch", "")).strip(),
            domain=str(data.get("domain", "")).strip(),
            vs_parent_wins=int(data.get("vs_parent_wins", 0)),
            vs_parent_losses=int(data.get("vs_parent_losses", 0)),
            vs_parent_p1=float(data.get("vs_parent_p1", 1.0)),
            anchor_losses=int(data.get("anchor_losses", 0)),
            weights_sha256=str(data.get("weights_sha256", "")).strip(),
            structural_features=feats,
            lexical_tokens=lex_tokens,
        )


def evaluate_shadow_donor_admission(
    *,
    vs_parent_wins: int,
    vs_parent_losses: int,
    vs_parent_p1: float,
    anchor_losses: int,
    max_trunc_rate: float,
    allow_clean_zero_loss_min_wins: int | None = None,
) -> tuple[bool, str]:
    """Pure admission gate for the read-only Shadow DEV Skill Donor Pool.

    Admits ONLY when:
      - `anchor_losses == 0`
      - `max_trunc_rate <= 0.05`
      - `vs_parent_wins > vs_parent_losses`
      - `vs_parent_p1 < 0.10`, OR (when `allow_clean_zero_loss_min_wins` is set to an int >= 1)
        `vs_parent_losses == 0 and vs_parent_wins >= allow_clean_zero_loss_min_wins`.

    Strictly read-only candidate warm-start donor for future `G_next` SVD blends —
    NEVER mutates `ChampionState.generation` or claims `G3` promotion.
    """
    wins = int(vs_parent_wins)
    losses = int(vs_parent_losses)
    anchors = int(anchor_losses)
    p1 = float(vs_parent_p1)
    trunc = float(max_trunc_rate)

    if not math.isfinite(p1) or p1 < 0.0 or not math.isfinite(trunc) or trunc < 0.0:
        return False, "REJECT_INVALID_METRIC"
    if wins < 0 or losses < 0 or anchors < 0:
        return False, "REJECT_NEGATIVE_COUNT"
    if anchors != 0:
        return False, "REJECT_ANCHOR_LOSS"
    if trunc > SHADOW_MAX_TRUNC_RATE:
        return False, "REJECT_TRUNCATION_CAP"
    if wins <= losses:
        return False, "REJECT_NON_POSITIVE_PAIR_DELTA"
    if p1 < SHADOW_MAX_P1:
        return True, "ADMIT_SHADOW_DEV_DONOR"
    if allow_clean_zero_loss_min_wins is not None:
        min_clean_wins = int(allow_clean_zero_loss_min_wins)
        if min_clean_wins >= 1 and losses == 0 and wins >= min_clean_wins:
            return True, "ADMIT_SHADOW_DEV_DONOR_CLEAN_ZERO_LOSS"
    return False, "REJECT_P1_THRESHOLD"


def _dedup_and_cap_entries(
    entries: Sequence[ShadowDonorEntry],
    *,
    max_entries: int = MAX_SHADOW_DONORS,
) -> list[ShadowDonorEntry]:
    """Validate all entries fail-closed, deduplicate keeping newest, and cap to `max_entries`."""
    cap = max(1, int(max_entries))
    validated: list[ShadowDonorEntry] = []
    for entry in entries:
        validate_donor_adapter_name(entry.adapter_name)
        validate_donor_remote_path(entry.remote_path, adapter_name=entry.adapter_name)
        validated.append(entry)

    # Deduplicate by adapter_name, keeping the newest (last-seen) occurrence in chronological order
    by_name_order: dict[str, ShadowDonorEntry] = {}
    for entry in validated:
        if entry.adapter_name in by_name_order:
            del by_name_order[entry.adapter_name]
        by_name_order[entry.adapter_name] = entry
    deduped = list(by_name_order.values())
    if len(deduped) > cap:
        deduped = deduped[-cap:]
    return deduped


def load_shadow_donor_pool(pool_path: Path | str) -> list[ShadowDonorEntry]:
    """Load and fail-closed validate the Shadow DEV Skill Donor Pool JSON file."""
    path = Path(pool_path)
    if not path.is_file():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        items = raw.get("entries", [])
    elif isinstance(raw, list):
        items = raw
    else:
        raise ShadowDonorPoolError(
            "E_SHADOW_DONOR_SCHEMA",
            f"Unexpected shadow donor pool payload type: {type(raw).__name__}",
        )
    parsed = [ShadowDonorEntry.from_dict(item) for item in items]
    return _dedup_and_cap_entries(parsed, max_entries=MAX_SHADOW_DONORS)


def save_shadow_donor_pool(
    pool_path: Path | str,
    entries: Sequence[ShadowDonorEntry],
    *,
    max_entries: int = MAX_SHADOW_DONORS,
) -> Path:
    """Atomically persist up to `max_entries` (default 12) newest distinct verified shadow donors."""
    capped = _dedup_and_cap_entries(entries, max_entries=max_entries)
    path = Path(pool_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": SHADOW_DONOR_POOL_SCHEMA,
        "read_only_warmstart_only": True,
        "never_mutates_champion_generation": True,
        "max_entries": int(max(1, max_entries)),
        "entry_count": len(capped),
        "entries": [e.to_dict() for e in capped],
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    try:
        os.chmod(tmp, 0o644)
    except OSError:
        pass
    os.replace(tmp, path)
    return path


def merge_donor_candidates_for_warmstart(
    base_avail_map: Mapping[str, str],
    base_slot_feats: Mapping[int, frozenset[str] | Sequence[str]],
    donors: Sequence[ShadowDonorEntry],
    *,
    prior_k: int,
    base_parent_adapter_names: Mapping[int, str] | None = None,
) -> tuple[dict[str, str], dict[int, str], dict[int, frozenset[str]], int]:
    """Append verified shadow donors as virtual prior slots `[prior_k .. prior_k + added - 1]`.

    Returns `(merged_avail_map, merged_parent_adapter_names, merged_slot_feats, extended_prior_k)`
    so `plan_hierarchical_warmstart_blend` can compose base champion specialists + shadow donors
    via exact SVD `A + B -> AB` blending without altering `ChampionState.generation`.
    """
    merged_avail: dict[str, str] = {str(k): str(v) for k, v in base_avail_map.items()}
    merged_parent_names: dict[int, str] = (
        {int(k): str(v) for k, v in base_parent_adapter_names.items()}
        if base_parent_adapter_names is not None
        else {}
    )
    merged_slot_feats: dict[int, frozenset[str]] = {
        int(k): frozenset(str(f) for f in v if str(f).strip())
        for k, v in base_slot_feats.items()
    }
    next_slot = max(0, int(prior_k))
    seen_names: set[str] = set(merged_avail.keys())

    for donor in donors:
        ad_name = validate_donor_adapter_name(donor.adapter_name)
        if not str(donor.remote_path or "").strip():
            continue
        rem_path = validate_donor_remote_path(donor.remote_path, adapter_name=ad_name)
        if ad_name in seen_names:
            continue
        seen_names.add(ad_name)
        merged_avail[ad_name] = rem_path
        merged_parent_names[next_slot] = ad_name
        feats = frozenset(str(f).strip() for f in donor.structural_features if str(f).strip())
        if not feats and (donor.domain or donor.lexical_tokens):
            feats = extract_noble_structural_features(" ".join([donor.domain, *donor.lexical_tokens]))
        merged_slot_feats[next_slot] = feats
        next_slot += 1

    return merged_avail, merged_parent_names, merged_slot_feats, next_slot


class DonorExtendedRouter:
    """Read-only router view appending virtual shadow-donor slots `[prior_k ..]` for SVD blending."""

    def __init__(
        self,
        base_router: Any,
        donors: Sequence[ShadowDonorEntry],
        *,
        prior_k: int | None = None,
        skip_adapter_names: frozenset[str] | set[str] = frozenset(),
    ) -> None:
        self._base_router = base_router
        self._prior_k = max(0, int(prior_k if prior_k is not None else getattr(base_router, "k", 0)))
        self._donor_centroids: list[dict[str, float]] = []
        seen = set(skip_adapter_names)
        for donor in donors:
            ad_name = validate_donor_adapter_name(donor.adapter_name)
            if not str(donor.remote_path or "").strip() or ad_name in seen:
                continue
            seen.add(ad_name)
            centroid_parts = [
                str(part).strip()
                for part in (
                    donor.domain,
                    donor.domain,
                    *donor.structural_features,
                    *donor.lexical_tokens,
                )
                if str(part).strip()
            ]
            text = " ".join(centroid_parts)
            if hasattr(base_router, "embed"):
                self._donor_centroids.append(dict(base_router.embed(text)))
            else:
                self._donor_centroids.append({})
        self.k = self._prior_k + len(self._donor_centroids)
        base_centroids = [dict(c) for c in list(getattr(base_router, "centroids", []))[: self._prior_k]]
        while len(base_centroids) < self._prior_k:
            base_centroids.append({})
        self.centroids = base_centroids + self._donor_centroids

    def raw_scores(self, prompt: str) -> tuple[float, ...]:
        base_scores = tuple(float(x) for x in self._base_router.raw_scores(prompt))[: self._prior_k]
        if len(base_scores) < self._prior_k:
            base_scores = base_scores + (0.0,) * (self._prior_k - len(base_scores))
        if not self._donor_centroids:
            return base_scores
        vec = self._base_router.embed(prompt) if hasattr(self._base_router, "embed") else {}
        extra: list[float] = []
        for centroid in self._donor_centroids:
            if not vec or not centroid:
                extra.append(0.0)
            else:
                small, large = (vec, centroid) if len(vec) <= len(centroid) else (centroid, vec)
                extra.append(round(float(sum(v * large[k] for k, v in small.items() if k in large)), 6))
        return base_scores + tuple(extra)


def build_warmstart_view_with_donors(
    base_router: Any,
    base_avail_map: Mapping[str, str],
    base_slot_feats: Mapping[int, frozenset[str] | Sequence[str]],
    donors: Sequence[ShadowDonorEntry],
    *,
    prior_k: int,
    base_parent_adapter_names: Mapping[int, str] | None = None,
) -> tuple[dict[str, str], dict[int, str], dict[int, frozenset[str]], int, DonorExtendedRouter]:
    """Atomically construct aligned `(avail_map, parent_names, slot_feats, ext_prior_k, ext_router)`.

    Guarantees virtual slot indices in `DonorExtendedRouter` and `merge_donor_candidates_for_warmstart`
    always skip the exact same `base_avail_map.keys()` and can never shift off-by-one.
    """
    skip_names = frozenset(str(k) for k in base_avail_map.keys())
    merged_avail, merged_parent_names, merged_slot_feats, ext_prior_k = merge_donor_candidates_for_warmstart(
        base_avail_map,
        base_slot_feats,
        donors,
        prior_k=prior_k,
        base_parent_adapter_names=base_parent_adapter_names,
    )
    ext_router = DonorExtendedRouter(
        base_router,
        donors,
        prior_k=prior_k,
        skip_adapter_names=skip_names,
    )
    return merged_avail, merged_parent_names, merged_slot_feats, ext_prior_k, ext_router


def compute_ranked_parent_cosines(
    cluster_rows: Sequence[Mapping[str, Any]],
    *,
    exp_router: Any,
    prior_k: int,
    parent_adapter_names: Mapping[int, str],
    avail_map: Mapping[str, str],
    raw_prompt_by_tid: Mapping[str, str] | None = None,
    use_structural_sim: bool = True,
    prior_slot_features: Mapping[int, frozenset[str] | Sequence[str]] | None = None,
    structural_weight: float = 0.40,
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """Return top-`top_k` (default 3) parent similarity diagnostics for warm-start calibration.

    Each returned item carries `adapter`, `score`, `lexical_cos`, and `structural_jaccard`.
    """
    if not cluster_rows or prior_k <= 0 or not avail_map:
        return []

    w_struct = max(0.0, min(0.8, float(structural_weight))) if use_structural_sim else 0.0
    slot_feats_map: dict[int, frozenset[str]] = {}
    if use_structural_sim:
        if prior_slot_features:
            slot_feats_map = {
                int(k): frozenset(str(f) for f in v if str(f).strip())
                for k, v in prior_slot_features.items()
            }
        elif exp_router is not None and hasattr(exp_router, "centroids"):
            for ps in range(min(int(prior_k), len(exp_router.centroids))):
                c_terms = " ".join(str(k) for k in exp_router.centroids[ps].keys())
                slot_feats_map[ps] = extract_noble_structural_features(c_terms)

    score_sums: dict[int, float] = {}
    lex_sums: dict[int, float] = {}
    struct_sums: dict[int, float] = {}
    slot_counts: dict[int, int] = {}

    for row in cluster_rows:
        tid = str(row.get("task_id", ""))
        prompt = (raw_prompt_by_tid or {}).get(tid, str(row.get("prompt", "")))
        scores = tuple(float(x) for x in exp_router.raw_scores(prompt)) if exp_router is not None else ()
        row_feats = (
            extract_noble_structural_features(prompt + "\n" + str(row.get("completion", "")))
            if use_structural_sim
            else frozenset()
        )
        for ps in range(int(prior_k)):
            ad_name = parent_adapter_names.get(ps)
            if not ad_name or ad_name == "base_model" or ad_name not in avail_map:
                continue
            lex = float(scores[ps]) if ps < len(scores) else 0.0
            s_sim = structural_jaccard_similarity(row_feats, slot_feats_map.get(ps, frozenset())) if use_structural_sim else 0.0
            combined = ((1.0 - w_struct) * lex + w_struct * s_sim) if (use_structural_sim and w_struct > 0.0) else lex
            score_sums[ps] = score_sums.get(ps, 0.0) + combined
            lex_sums[ps] = lex_sums.get(ps, 0.0) + lex
            struct_sums[ps] = struct_sums.get(ps, 0.0) + s_sim
            slot_counts[ps] = slot_counts.get(ps, 0) + 1

    best_by_ad: dict[str, tuple[float, float, float]] = {}
    for ps, cnt in slot_counts.items():
        if cnt <= 0:
            continue
        ad_name = parent_adapter_names[ps]
        mean_score = score_sums[ps] / float(cnt)
        mean_lex = lex_sums[ps] / float(cnt)
        mean_struct = struct_sums[ps] / float(cnt)
        prev = best_by_ad.get(ad_name)
        if prev is None or mean_score > prev[0]:
            best_by_ad[ad_name] = (mean_score, mean_lex, mean_struct)

    ranked = sorted(best_by_ad.items(), key=lambda kv: (-kv[1][0], kv[0]))
    limit = max(0, int(top_k))
    return [
        {
            "adapter": ad_name,
            "score": round(sc, 6),
            "lexical_cos": round(lx, 6),
            "structural_jaccard": round(st, 6),
        }
        for ad_name, (sc, lx, st) in ranked[:limit]
    ]


def _exact_one_sided_binomial_p(wins: int, losses: int) -> float:
    """Exact one-sided sign-test p-value P(Binomial(wins + losses, 0.5) >= wins)."""
    w = int(wins)
    l = int(losses)
    if w < 0 or l < 0:
        return 1.0
    n = w + l
    if n <= 0 or w <= 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(w, n + 1))
    return float(tail) / float(1 << n)


def _read_jsonl_rows(path: Path) -> list[dict[str, Any]]:
    """Read newline-delimited JSON objects from a DEV-only artifact file."""
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            if isinstance(obj, dict):
                rows.append(obj)
    return rows


def _is_dev_early_stop(eval_rcpt: Mapping[str, Any], verdict: Mapping[str, Any]) -> bool:
    """Return True if an epoch stopped early on DEV (`STOP_DEV_*`)."""
    details = verdict.get("details")
    detail_reason = details.get("early_stop_reason") if isinstance(details, Mapping) else None
    candidates = (
        eval_rcpt.get("early_stop_reason"),
        eval_rcpt.get("pre_lockbox_hold_reason"),
        verdict.get("early_stop_reason"),
        verdict.get("hold_reason"),
        detail_reason,
    )
    return any(isinstance(val, str) and val.startswith("STOP_DEV_") for val in candidates)


def _extract_dev_slot_features_and_domain(
    ep_dir: Path,
    slot_ids: Sequence[Any],
    dev_rows_all: Sequence[Mapping[str, Any]],
    dev_by_tid: Mapping[str, Mapping[str, Any]],
    dev_by_fid: Mapping[str, Mapping[str, Any]],
) -> tuple[tuple[str, ...], str, tuple[str, ...]]:
    """Extract DEV-only structural AST features, domain label, and lexical tokens from slot SFT / frontier_dev.

    NEVER inspects `winning_domains` or any VAL/EVAL/lockbox/anchor trajectory files.
    """
    slot_dev_rows: list[dict[str, Any]] = []
    for raw_slot in slot_ids:
        try:
            slot_int = int(raw_slot)
        except (TypeError, ValueError):
            continue
        if slot_int < 0:
            continue
        slot_file = ep_dir / f"sft_g_next_s{slot_int}.jsonl"
        if slot_file.is_file():
            slot_dev_rows.extend(_read_jsonl_rows(slot_file))

    if not slot_dev_rows and dev_rows_all:
        slot_dev_rows = [dict(r) for r in dev_rows_all[:24]]

    blob_parts: list[str] = []
    lex_texts: list[str] = []
    dom_counts: dict[str, int] = {}
    for row in slot_dev_rows:
        tid = str(row.get("task_id") or "").strip()
        fid = str(row.get("family_id") or "").strip()
        dev_ref = dev_by_tid.get(tid) or dev_by_fid.get(fid) or {}
        prompt_text = str(dev_ref.get("prompt") or row.get("prompt") or "")
        comp_text = str(row.get("completion") or row.get("code") or "")
        blob_parts.append(prompt_text + "\n" + comp_text)
        if prompt_text:
            lex_texts.append(prompt_text)
        if comp_text:
            lex_texts.append(comp_text)

        dom_val = str(row.get("domain") or dev_ref.get("domain") or "").strip()
        if dom_val:
            dom_counts[dom_val] = dom_counts.get(dom_val, 0) + 1

    feats = tuple(sorted(extract_noble_structural_features("\n".join(blob_parts))))
    lex_tokens = extract_dev_lexical_tokens(lex_texts, max_tokens=MAX_DONOR_LEXICAL_TOKENS)
    if dom_counts:
        dom_label = min(dom_counts.items(), key=lambda kv: (-kv[1], kv[0]))[0]
    else:
        dom_label = "noble_v3"
    return feats, dom_label, lex_tokens


def scan_historical_shadow_donors(
    evidence_root: Path | str,
    *,
    max_epoch_num: int | None = None,
    verify_remote_fn: Callable[[str], bool] | None = None,
    allow_clean_zero_loss_min_wins: int | None = None,
) -> tuple[list[ShadowDonorEntry], dict[str, Any]]:
    """Pure-FCIS historical scanner seeding read-only DEV Shadow Donors from prior meta-epochs.

    Scans `meta_epoch_*` directories strictly up to `max_epoch_num`, applies
    `evaluate_shadow_donor_admission` on aggregate receipts, validates every adapter name and
    full `remote_path` fail-closed, and extracts structural features & domain labels strictly
    from DEV-only `sft_g_next_s{slot}.jsonl` (falling back to `frontier_dev.jsonl` only when
    the slot SFT file does not exist).
    """
    root = Path(evidence_root)
    epoch_dirs: list[tuple[int, Path]] = []
    if root.is_dir():
        for ep_dir in sorted(root.glob("meta_epoch_*")):
            if not ep_dir.is_dir():
                continue
            match = _META_EPOCH_DIR_RE.match(ep_dir.name)
            if not match:
                continue
            ep_num = int(match.group(1))
            if max_epoch_num is not None and ep_num > int(max_epoch_num):
                continue
            epoch_dirs.append((ep_num, ep_dir))
    epoch_dirs.sort(key=lambda item: (item[0], item[1].name))

    scanned_epochs = 0
    qualifying_epochs = 0
    skipped_missing_remote = 0
    rejected_forbidden = 0
    rejected_gate_reasons: dict[str, int] = {}
    raw_entries: list[ShadowDonorEntry] = []

    for _ep_num, ep_dir in epoch_dirs:
        scanned_epochs += 1
        eval_rcpt_path = ep_dir / "epoch_eval_receipt.json"
        verdict_path = ep_dir / "epoch_final_verdict.json"
        if not eval_rcpt_path.is_file() or not verdict_path.is_file():
            rejected_gate_reasons["SKIP_MISSING_RECEIPT"] = (
                rejected_gate_reasons.get("SKIP_MISSING_RECEIPT", 0) + 1
            )
            continue

        try:
            eval_rcpt = json.loads(eval_rcpt_path.read_text(encoding="utf-8"))
            verdict = json.loads(verdict_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            rejected_gate_reasons["SKIP_INVALID_RECEIPT"] = (
                rejected_gate_reasons.get("SKIP_INVALID_RECEIPT", 0) + 1
            )
            continue
        if not isinstance(eval_rcpt, Mapping) or not isinstance(verdict, Mapping):
            rejected_gate_reasons["SKIP_INVALID_RECEIPT"] = (
                rejected_gate_reasons.get("SKIP_INVALID_RECEIPT", 0) + 1
            )
            continue

        if _is_dev_early_stop(eval_rcpt, verdict):
            rejected_gate_reasons["SKIP_EARLY_STOP_DEV"] = (
                rejected_gate_reasons.get("SKIP_EARLY_STOP_DEV", 0) + 1
            )
            continue

        contrasts = eval_rcpt.get("contrasts")
        vs_parent = contrasts.get("vs_parent") if isinstance(contrasts, Mapping) else None
        if not isinstance(vs_parent, Mapping):
            vs_parent = {}
        vs_parent_wins = int(vs_parent.get("wins", 0))
        vs_parent_losses = int(vs_parent.get("losses", 0))

        verdict_details = verdict.get("details")
        p_values = verdict_details.get("p_values") if isinstance(verdict_details, Mapping) else None
        raw_p1 = p_values.get("vs_parent") if isinstance(p_values, Mapping) else None
        if raw_p1 is None:
            vs_parent_p1 = _exact_one_sided_binomial_p(vs_parent_wins, vs_parent_losses)
        else:
            vs_parent_p1 = float(raw_p1)

        anchor_results = eval_rcpt.get("anchor_results") or []
        anchor_losses = sum(
            int(a.get("paired_losses", 0))
            for a in anchor_results
            if isinstance(a, Mapping)
        )
        max_trunc_rate = float(eval_rcpt.get("max_trunc_rate", 0.0))

        admitted, gate_reason = evaluate_shadow_donor_admission(
            vs_parent_wins=vs_parent_wins,
            vs_parent_losses=vs_parent_losses,
            vs_parent_p1=vs_parent_p1,
            anchor_losses=anchor_losses,
            max_trunc_rate=max_trunc_rate,
            allow_clean_zero_loss_min_wins=allow_clean_zero_loss_min_wins,
        )
        if not admitted:
            rejected_gate_reasons[gate_reason] = rejected_gate_reasons.get(gate_reason, 0) + 1
            continue

        qualifying_epochs += 1
        dev_path = ep_dir / "frontier_dev.jsonl"
        dev_rows_all = _read_jsonl_rows(dev_path) if dev_path.is_file() else []
        dev_by_tid = {
            str(r.get("task_id", "")).strip(): r
            for r in dev_rows_all
            if str(r.get("task_id", "")).strip()
        }
        dev_by_fid = {
            str(r.get("family_id", "")).strip(): r
            for r in dev_rows_all
            if str(r.get("family_id", "")).strip()
        }

        for nad in eval_rcpt.get("new_adapters") or []:
            if not isinstance(nad, Mapping):
                continue
            try:
                ad_name = validate_donor_adapter_name(str(nad.get("adapter_name") or ""))
                rem_path = validate_donor_remote_path(
                    str(nad.get("remote_path") or ""),
                    adapter_name=ad_name,
                )
            except ShadowDonorPoolError:
                rejected_forbidden += 1
                continue

            if verify_remote_fn is not None and not bool(verify_remote_fn(rem_path)):
                skipped_missing_remote += 1
                continue

            slot_ids = list(nad.get("slot_ids") or [])
            feats, dom_label, lex_tokens = _extract_dev_slot_features_and_domain(
                ep_dir,
                slot_ids,
                dev_rows_all,
                dev_by_tid,
                dev_by_fid,
            )
            raw_entries.append(
                ShadowDonorEntry(
                    adapter_name=ad_name,
                    remote_path=rem_path,
                    source_epoch=ep_dir.name,
                    domain=dom_label,
                    vs_parent_wins=vs_parent_wins,
                    vs_parent_losses=vs_parent_losses,
                    vs_parent_p1=round(float(vs_parent_p1), 6),
                    anchor_losses=anchor_losses,
                    weights_sha256=str(nad.get("weights_sha256") or "").strip(),
                    structural_features=feats,
                    lexical_tokens=lex_tokens,
                )
            )

    deduped_entries = _dedup_and_cap_entries(raw_entries, max_entries=MAX_SHADOW_DONORS)
    donors_summary = [
        {
            "adapter_name": entry.adapter_name,
            "source_epoch": entry.source_epoch,
            "domain": entry.domain,
            "vs_parent_wins": entry.vs_parent_wins,
            "vs_parent_losses": entry.vs_parent_losses,
            "vs_parent_p1": entry.vs_parent_p1,
            "anchor_losses": entry.anchor_losses,
            "weights_sha256": entry.weights_sha256,
            "structural_features": list(entry.structural_features),
            "lexical_tokens": list(entry.lexical_tokens),
        }
        for entry in deduped_entries
    ]
    audit_summary: dict[str, Any] = {
        "scanned_epochs": scanned_epochs,
        "qualifying_epochs": qualifying_epochs,
        "admitted_count": len(deduped_entries),
        "skipped_missing_remote": skipped_missing_remote,
        "rejected_forbidden": rejected_forbidden,
        "rejected_gate_reasons": dict(sorted(rejected_gate_reasons.items())),
        "donors": donors_summary,
    }
    return deduped_entries, audit_summary


def build_batched_remote_check_command(remote_paths: Sequence[str]) -> str:
    """Build a single POSIX shell command checking `adapter_model.safetensors` for every path."""
    checks = [
        f"if [ -f {shlex.quote(str(p).rstrip('/') + '/adapter_model.safetensors')} ]; "
        f"then echo OK:{idx}; else echo MISS:{idx}; fi"
        for idx, p in enumerate(remote_paths)
    ]
    return "; ".join(checks)


def batch_verify_remote_adapters(
    remote_paths: Sequence[str],
    *,
    host: str | None = None,
    proxy_jump: str | None = None,
    timeout: int = 60,
) -> dict[str, bool]:
    """Verify `adapter_model.safetensors` existence for all candidate paths in ONE SSH round-trip."""
    unique_paths = list(dict.fromkeys(str(p).strip() for p in remote_paths if str(p).strip()))
    if not unique_paths:
        return {}
    target_host = (
        host if host is not None else os.environ.get("RSI_FORK_HOST", DEFAULT_FORK_HOST)
    ).strip()
    jump_raw = (
        proxy_jump
        if proxy_jump is not None
        else os.environ.get("RSI_SSH_PROXY_JUMP", DEFAULT_SSH_PROXY_JUMP)
    )
    jump = str(jump_raw or "").strip()
    cmd_str = build_batched_remote_check_command(unique_paths)
    ssh_cmd = [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=10",
    ]
    if jump:
        ssh_cmd.extend(["-J", jump])
    ssh_cmd.extend([target_host, cmd_str])

    proc = subprocess.run(
        ssh_cmd,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        raise ShadowDonorPoolError(
            "E_SHADOW_DONOR_SSH_CHECK",
            f"Batched Spark-2 adapter verification failed (rc={proc.returncode}): "
            f"{proc.stderr.strip()[-500:]}",
        )
    ok_idxs = {
        int(line.split(":", 1)[1])
        for line in proc.stdout.splitlines()
        if line.startswith("OK:") and line.split(":", 1)[1].isdigit()
    }
    return {path: (idx in ok_idxs) for idx, path in enumerate(unique_paths)}


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for seeding the read-only Shadow DEV Skill Donor Pool."""
    parser = argparse.ArgumentParser(
        prog="shadow_donor_pool",
        description="Read-only historical Shadow DEV Skill Donor Pool utilities.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    seed_p = sub.add_parser(
        "seed",
        help="Scan historical meta_epoch_* receipts and seed shadow_donor_pool.json.",
    )
    seed_p.add_argument(
        "--evidence-root",
        required=True,
        help="Directory containing historical meta_epoch_* directories.",
    )
    seed_p.add_argument(
        "--pool-path",
        default=None,
        help="Target shadow_donor_pool.json path (default: <evidence-root>/shadow_donor_pool.json).",
    )
    seed_p.add_argument(
        "--max-epoch",
        type=int,
        default=None,
        help="Maximum meta_epoch number to scan (inclusive).",
    )
    seed_p.add_argument(
        "--check-spark2",
        action="store_true",
        help="Verify candidate adapter_model.safetensors existence on Spark-2 in one batched SSH call.",
    )
    seed_p.add_argument(
        "--allow-clean-zero-loss-min-wins",
        type=int,
        default=None,
        help="Optional v6 clean zero-loss admission threshold (e.g. 3 for 3W:0L zero-anchor-loss donors).",
    )
    seed_p.add_argument(
        "--dry-run",
        action="store_true",
        help="Scan and print audit summary without writing shadow_donor_pool.json.",
    )

    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command == "seed":
        evidence_root = Path(args.evidence_root)
        pool_path = (
            Path(args.pool_path)
            if args.pool_path
            else evidence_root / "shadow_donor_pool.json"
        )
        verify_fn: Callable[[str], bool] | None = None
        if bool(args.check_spark2):
            candidate_paths: list[str] = []

            def _collect_candidate(rem_path: str) -> bool:
                candidate_paths.append(rem_path)
                return True

            scan_historical_shadow_donors(
                evidence_root,
                max_epoch_num=args.max_epoch,
                verify_remote_fn=_collect_candidate,
                allow_clean_zero_loss_min_wins=args.allow_clean_zero_loss_min_wins,
            )
            remote_status = batch_verify_remote_adapters(candidate_paths)
            verify_fn = lambda rem_path: remote_status.get(rem_path, False)

        entries, audit_summary = scan_historical_shadow_donors(
            evidence_root,
            max_epoch_num=args.max_epoch,
            verify_remote_fn=verify_fn,
            allow_clean_zero_loss_min_wins=args.allow_clean_zero_loss_min_wins,
        )
        wrote_pool = False
        if not bool(args.dry_run):
            save_shadow_donor_pool(pool_path, entries)
            wrote_pool = True

        output = dict(audit_summary)
        output["dry_run"] = bool(args.dry_run)
        output["checked_spark2"] = bool(args.check_spark2)
        output["wrote_pool"] = wrote_pool
        print(json.dumps(output, indent=2, sort_keys=True))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

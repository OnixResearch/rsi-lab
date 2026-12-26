"""Zero-Label Unsupervised Skill Router & SkillBank Manifest Core (`Nemotron-RoutedSkill-RSI-v1`).

Pure functional core (zero GPU/torch/scipy dependencies) implementing:
  - Universal identifier + prompt-wrapper stripping (`normalize_spec_for_routing`)
  - Deterministic L2-normalized TF-IDF (unigram + bigram) vectorization
  - Deterministic spherical k-means (`K = 4`) with warm-start + exact Hungarian alignment
  - Leak-free quantile midpoint OOD threshold calibration strictly on disjoint `DEV_OOD_CAL`
  - SHA-256 `SkillBank` manifest persistence + non-degenerate cyclic `placebo_wrong_route`
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import re
from typing import Any, Mapping, Sequence


class RoutedSkillError(RuntimeError):
    """Typed fail-closed error carrying exact `E_*` / `VOID_*` error code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message


# Stopwords & prompt boilerplate stripped universally before TF-IDF
_RE_TASK_ID = re.compile(r"(?im)^\s*Task\s+ID\s*:.*$")
_RE_FENCE = re.compile(r"```(?:python|py|text)?\s*\n(.*?)```", flags=re.DOTALL | re.IGNORECASE)
_RE_DEF_IDENT = re.compile(r"\bdef\s+[A-Za-z_][A-Za-z0-9_]*\s*\(")
_RE_EXAMPLE_CALL = re.compile(r"(?im)^\s*Example\s*\d+\s*:\s*[A-Za-z_][A-Za-z0-9_]*\s*\(")
_RE_PUBLIC_EXAMPLES_BLOCK = re.compile(r"(?is)\bPublic\s+examples\s*:.*$")
_RE_EMIT_FOOTER = re.compile(r"(?is)\bEmit\s+ONLY\b.*$")
_RE_FUNC_SIG_HDR = re.compile(r"(?im)^\s*Function\s+signature\s*:\s*$")
_RE_SPEC_HDR = re.compile(r"(?im)^\s*Specification\s*:\s*$")
_RE_REPAIR_BLOCK = re.compile(r"(?is)---\s*Repair\s+Turn\s+\d+\s*---.*$")
_RE_HEX_LIT = re.compile(r"\b0x[0-9a-fA-F]+\b")
_RE_NUM_LIT = re.compile(r"\b-?\d+\b")
_RE_TOKEN = re.compile(r"[a-z][a-z0-9_]{1,28}")

_STOPWORDS = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "from", "into", "given", "find",
        "return", "such", "each", "all", "any", "are", "was", "were", "has", "have",
        "not", "you", "your", "can", "will", "must", "only", "one", "two", "its",
        "where", "which", "when", "then", "than", "also", "other", "def", "fn",
        "int", "str", "list", "tuple", "dict", "bool", "none", "python", "function",
        "complete", "implementation", "code", "block", "single", "inside", "zero",
        "comments", "prose", "if", "no", "of", "to", "in", "on", "at", "by", "as",
        "is", "be", "or", "an", "so",
    }
)


def normalize_spec_for_routing(prompt: str) -> str:
    """Universally strip boilerplate, examples, repair feedback, and ALL function identifiers.

    Ensures the router sees ONLY the mathematical/algorithmic problem specification,
    producing identical feature distributions across `ss_*`, `ret_*`, and `environment-lab`
    (`def solve(...)`) tasks with zero family-name or `fn_name` shortcutting.
    """
    txt = str(prompt)
    txt = _RE_REPAIR_BLOCK.sub(" ", txt)
    txt = _RE_PUBLIC_EXAMPLES_BLOCK.sub(" ", txt)
    txt = _RE_EMIT_FOOTER.sub(" ", txt)
    txt = _RE_TASK_ID.sub(" ", txt)
    txt = _RE_FUNC_SIG_HDR.sub(" ", txt)
    txt = _RE_SPEC_HDR.sub(" ", txt)
    # Strip fenced signature blocks cleanly after canonicalizing `def <ident>(` -> `def fn(`
    txt = _RE_DEF_IDENT.sub("def fn(", txt)
    txt = _RE_EXAMPLE_CALL.sub("Example: fn(", txt)
    txt = _RE_FENCE.sub(lambda m: " " + _RE_DEF_IDENT.sub("def fn(", m.group(1)) + " ", txt)
    # Mask instance-specific numeric/hex literals so clustering reflects algorithmic structure
    txt = _RE_HEX_LIT.sub(" hexconst ", txt)
    txt = _RE_NUM_LIT.sub(" numconst ", txt)
    return " ".join(txt.lower().split())


def tokenize_spec(normalized_text: str) -> list[str]:
    """Extract informative unigrams + bigrams from normalized specification text."""
    raw = [t for t in _RE_TOKEN.findall(normalized_text) if t not in _STOPWORDS]
    bigrams = [f"{raw[i]}__{raw[i + 1]}" for i in range(len(raw) - 1)]
    return raw + bigrams


def _l2_normalize(vec: dict[str, float]) -> dict[str, float]:
    norm_sq = sum(v * v for v in vec.values())
    if norm_sq <= 1e-18:
        return {}
    inv = 1.0 / math.sqrt(norm_sq)
    return {k: v * inv for k, v in vec.items()}


def _cosine_sparse(a: Mapping[str, float], b: Mapping[str, float]) -> float:
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    return float(sum(v * b[k] for k, v in a.items() if k in b))


def _quantile(vals: Sequence[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(float(x) for x in vals)
    pos = max(0.0, min(1.0, float(q))) * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return s[lo]
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


@dataclass(frozen=True)
class RouteDecision:
    cluster_id: int | None  # None => OOD abstention -> base_model
    max_cosine: float
    all_cosines: tuple[float, ...]
    adapter_name: str  # "base_model" or cluster adapter name


class UnsupervisedSkillRouter:
    """Deterministic zero-label TF-IDF spherical k-means router with leak-free OOD threshold `τ`."""

    def __init__(
        self,
        *,
        k: int,
        idf: Mapping[str, float],
        centroids: Sequence[Mapping[str, float]],
        threshold_tau: float,
        admitted_clusters: Sequence[int] | None = None,
        adapter_names: Mapping[int, str] | None = None,
        alignment_mean_cos: float = 1.0,
        alignment_perm: Sequence[int] | None = None,
        normalize_centroids: bool = True,
        slot_thresholds: Mapping[int, float] | None = None,
    ) -> None:
        if len(centroids) != k or k < 2:
            raise RoutedSkillError("E_ROUTER_INVALID", f"Invalid k={k}, centroids={len(centroids)}")
        self.k = int(k)
        self.idf = {str(tk): float(w) for tk, w in idf.items()}
        self.centroids = [
            (_l2_normalize({str(tk): float(w) for tk, w in c.items()}) if normalize_centroids else {str(tk): float(w) for tk, w in c.items()})
            for c in centroids
        ]
        self.threshold_tau = float(threshold_tau)
        self.admitted_clusters = tuple(sorted(set(int(c) for c in (admitted_clusters if admitted_clusters is not None else range(k)))))
        self.adapter_names = {int(cid): str(nm) for cid, nm in (adapter_names or {i: f"skill_c{i}" for i in range(k)}).items()}
        self.alignment_mean_cos = float(alignment_mean_cos)
        self.alignment_perm = tuple(int(x) for x in (alignment_perm if alignment_perm is not None else range(k)))
        self.slot_thresholds: dict[int, float] = (
            {int(cid): float(t) for cid, t in slot_thresholds.items()} if slot_thresholds else {}
        )

    def embed(self, prompt: str) -> dict[str, float]:
        norm = normalize_spec_for_routing(prompt)
        toks = tokenize_spec(norm)
        if not toks:
            return {}
        counts = Counter(toks)
        total = float(len(toks))
        vec = {t: (c / total) * self.idf[t] for t, c in counts.items() if t in self.idf}
        return _l2_normalize(vec)

    def raw_scores(self, prompt: str) -> tuple[float, ...]:
        v = self.embed(prompt)
        return tuple(round(_cosine_sparse(v, c), 6) for c in self.centroids)

    def route(
        self,
        prompt: str,
        *,
        ignore_admitted_filter: bool = False,
        cyclic_shift_admitted: bool = False,
        tier_local_groups: Sequence[Sequence[int]] | None = None,
    ) -> RouteDecision:
        """Route a raw prompt string to a cluster adapter or `base_model` (`ΔW = 0`).

        - `ignore_admitted_filter=True`: used strictly during DEV per-cluster gating before admission.
        - `cyclic_shift_admitted=True`: implements non-degenerate `placebo_wrong_route` strictly over
          admitted non-zero adapters (`a_0 -> a_1 -> ... -> a_{M-1} -> a_0`), or strictly within
          each tier group when `tier_local_groups` is provided (preventing Tier-2 from shifting
          onto its own Tier-1 parent).
        """
        cosines = self.raw_scores(prompt)
        if self.slot_thresholds:
            eligible = [
                i for i in range(self.k) if cosines[i] >= self.slot_thresholds.get(i, self.threshold_tau)
            ]
            if not eligible:
                max_cos = max(cosines) if cosines else 0.0
                return RouteDecision(cluster_id=None, max_cosine=max_cos, all_cosines=cosines, adapter_name="base_model")
            best_cid = max(eligible, key=lambda i: (cosines[i], -i))
            best_cos = cosines[best_cid]
        else:
            best_cid = max(range(self.k), key=lambda i: (cosines[i], -i))
            best_cos = cosines[best_cid]
            if best_cos < self.threshold_tau:
                return RouteDecision(cluster_id=None, max_cosine=best_cos, all_cosines=cosines, adapter_name="base_model")
        if ignore_admitted_filter:
            return RouteDecision(
                cluster_id=best_cid,
                max_cosine=best_cos,
                all_cosines=cosines,
                adapter_name=self.adapter_names.get(best_cid, f"skill_c{best_cid}"),
            )
        if best_cid not in self.admitted_clusters:
            return RouteDecision(cluster_id=None, max_cosine=best_cos, all_cosines=cosines, adapter_name="base_model")
        target_cid = best_cid
        if cyclic_shift_admitted:
            shift_pool: tuple[int, ...] = self.admitted_clusters
            if tier_local_groups is not None:
                matched_grp: tuple[int, ...] | None = None
                for grp in tier_local_groups:
                    grp_adm = tuple(sorted(c for c in grp if c in self.admitted_clusters))
                    if best_cid in grp_adm:
                        matched_grp = grp_adm
                        break
                if matched_grp is not None:
                    shift_pool = matched_grp
            if len(shift_pool) < 2:
                raise RoutedSkillError(
                    "E_PLACEBO_DEGENERATE",
                    f"Cannot build cyclic placebo_wrong_route with <2 admitted clusters in pool ({shift_pool})",
                )
            pos = shift_pool.index(best_cid)
            target_cid = shift_pool[(pos + 1) % len(shift_pool)]
        return RouteDecision(
            cluster_id=target_cid,
            max_cosine=best_cos,
            all_cosines=cosines,
            adapter_name=self.adapter_names.get(target_cid, f"skill_c{target_cid}"),
        )

    @classmethod
    def fit(
        cls,
        *,
        dev_prompts: Sequence[str],
        ood_cal_prompts: Sequence[str],
        k: int = 4,
        seed: int = 20261206,
        warm_start_from: "UnsupervisedSkillRouter | None" = None,
        min_alignment_cos: float = 0.85,
        max_iters: int = 40,
    ) -> "UnsupervisedSkillRouter":
        """Fit TF-IDF + spherical k-means strictly on DEV prompts and leak-free `DEV_OOD_CAL`."""
        if len(dev_prompts) < k * 2:
            raise RoutedSkillError("E_ROUTER_TOO_FEW_SAMPLES", f"Need >= {k * 2} DEV prompts, got {len(dev_prompts)}")
        if len(ood_cal_prompts) < 8:
            raise RoutedSkillError("E_OOD_CAL_TOO_SMALL", f"Need >= 8 DEV_OOD_CAL prompts, got {len(ood_cal_prompts)}")

        norm_docs = [normalize_spec_for_routing(p) for p in dev_prompts]
        tok_docs = [tokenize_spec(d) for d in norm_docs]
        n_docs = len(tok_docs)
        df: Counter[str] = Counter()
        for toks in tok_docs:
            for tk in set(toks):
                df[tk] += 1
        # Keep tokens appearing in >=2 DEV docs and <=90% of DEV docs (drops universal template noise)
        idf = {
            tk: math.log((n_docs + 1.0) / (cnt + 1.0)) + 1.0
            for tk, cnt in df.items()
            if cnt >= 2 and cnt <= max(2, int(0.90 * n_docs))
        }
        if not idf:
            raise RoutedSkillError("E_ROUTER_EMPTY_VOCAB", "Empty TF-IDF vocabulary after filtering")

        def _embed_toks(toks: Sequence[str]) -> dict[str, float]:
            if not toks:
                return {}
            c = Counter(toks)
            tot = float(len(toks))
            return _l2_normalize({t: (cnt / tot) * idf[t] for t, cnt in c.items() if t in idf})

        vecs = [_embed_toks(t) for t in tok_docs]
        rng = random.Random(seed)

        if warm_start_from is not None:
            if warm_start_from.k != k:
                raise RoutedSkillError("E_ROUTER_K_MISMATCH", f"Warm-start k={warm_start_from.k} != {k}")
            # Project prior centroids into the new TF-IDF vocabulary space
            centroids = [
                _l2_normalize({tk: w for tk, w in c.items() if tk in idf})
                for c in warm_start_from.centroids
            ]
        else:
            # Deterministic farthest-first (k-means++ greedy) seeding for clean cluster separation
            first_idx = max(range(n_docs), key=lambda i: (len(vecs[i]), -i))
            chosen = [first_idx]
            while len(chosen) < k:
                best_i = -1
                best_min_sim = 2.0
                for i in range(n_docs):
                    if i in chosen:
                        continue
                    max_sim = max(_cosine_sparse(vecs[i], vecs[c]) for c in chosen)
                    if max_sim < best_min_sim:
                        best_min_sim = max_sim
                        best_i = i
                chosen.append(best_i if best_i >= 0 else rng.randrange(n_docs))
            centroids = [dict(vecs[i]) for i in chosen]

        assigns = [-1] * n_docs
        for _it in range(max_iters):
            new_assigns = [
                max(range(k), key=lambda c: (_cosine_sparse(v, centroids[c]), -c))
                for v in vecs
            ]
            if new_assigns == assigns:
                break
            assigns = new_assigns
            for c in range(k):
                members = [vecs[i] for i, a in enumerate(assigns) if a == c]
                if not members:
                    continue
                acc: dict[str, float] = {}
                for mv in members:
                    for tk, val in mv.items():
                        acc[tk] = acc.get(tk, 0.0) + val
                centroids[c] = _l2_normalize(acc)

        # Exact Hungarian matching when warm-starting Router_2 from Router_1
        alignment_mean_cos = 1.0
        alignment_perm = tuple(range(k))
        if warm_start_from is not None:
            prior_c = warm_start_from.centroids
            best_perm: tuple[int, ...] = tuple(range(k))
            best_sum = -1e9
            for perm in itertools.permutations(range(k)):
                s = sum(_cosine_sparse(centroids[perm[old_id]], prior_c[old_id]) for old_id in range(k))
                if s > best_sum:
                    best_sum = s
                    best_perm = perm
            alignment_mean_cos = best_sum / float(k)
            if alignment_mean_cos < min_alignment_cos:
                raise RoutedSkillError(
                    "E_CLUSTER_ALIGNMENT_DRIFT",
                    f"Mean matched Router_1->Router_2 centroid cosine {alignment_mean_cos:.4f} < {min_alignment_cos}",
                )
            # Reorder centroids so new cluster_id `old_id` aligns identically to prior `old_id`
            centroids = [centroids[best_perm[old_id]] for old_id in range(k)]
            alignment_perm = best_perm

        # Leak-free OOD threshold calibration strictly on DEV prompts + DEV_OOD_CAL margin midpoint
        tmp = cls(k=k, idf=idf, centroids=centroids, threshold_tau=0.0)
        ood_max_cos = [max(tmp.raw_scores(p)) for p in ood_cal_prompts]
        in_max_cos = [max(tmp.raw_scores(p)) for p in dev_prompts]
        p95_ood = _quantile(ood_max_cos, 0.95)
        p05_in = _quantile(in_max_cos, 0.05)
        tau = max(0.16, min(0.45, max(p95_ood + 0.08, 0.5 * (p95_ood + p05_in))))
        return cls(
            k=k,
            idf=idf,
            centroids=centroids,
            threshold_tau=round(tau, 6),
            admitted_clusters=tuple(range(k)),
            alignment_mean_cos=round(alignment_mean_cos, 6),
            alignment_perm=alignment_perm,
        )

    @classmethod
    def fit_expanded(
        cls,
        *,
        prior_router: "UnsupervisedSkillRouter",
        dev_prompts_g1: Sequence[str],
        dev_prompts_g2: Sequence[str],
        ood_cal_prompts: Sequence[str],
        k_g2: int = 4,
        seed: int = 20261207,
        min_alignment_cos: float = 0.85,
        min_assignment_agreement: float = 0.95,
        max_iters: int = 40,
        freeze_prior_slots: bool = False,
    ) -> tuple["UnsupervisedSkillRouter", dict[str, Any]]:
        """Generation-staged unsupervised router expansion (`K_1 -> K_1 + K_2`, zero family labels).

        Builds one shared TF-IDF vocabulary over `dev_prompts_g1 + dev_prompts_g2`, fits `k_g1`
        spherical k-means centroids on `dev_prompts_g1` (Hungarian-aligned to `prior_router` with
        fail-closed agreement >= `min_assignment_agreement` AND centroid cosine >= `min_alignment_cos`),
        appends `k_g2` newly fitted centroids on `dev_prompts_g2`, and calibrates `tau_2` strictly
        on disjoint `ood_cal_prompts`.
        """
        k_g1 = prior_router.k
        if len(dev_prompts_g1) < k_g1 * 2 or len(dev_prompts_g2) < k_g2 * 2:
            raise RoutedSkillError(
                "E_ROUTER_TOO_FEW_SAMPLES",
                f"Need >= {k_g1 * 2} G1 and >= {k_g2 * 2} G2 prompts, got {len(dev_prompts_g1)}, {len(dev_prompts_g2)}",
            )
        if len(ood_cal_prompts) < 8:
            raise RoutedSkillError("E_OOD_CAL_TOO_SMALL", f"Need >= 8 DEV_OOD_CAL prompts, got {len(ood_cal_prompts)}")

        all_prompts = list(dev_prompts_g1) + list(dev_prompts_g2)
        tok_all = [tokenize_spec(normalize_spec_for_routing(p)) for p in all_prompts]
        n_all = len(tok_all)
        df: Counter[str] = Counter()
        for toks in tok_all:
            for tk in set(toks):
                df[tk] += 1
        idf = {
            tk: math.log((n_all + 1.0) / (cnt + 1.0)) + 1.0
            for tk, cnt in df.items()
            if cnt >= 2 and cnt <= max(2, int(0.90 * n_all))
        }
        if freeze_prior_slots:
            # Preserve exact prior IDF weights for all existing tokens so prior slots 0..k_g1-1
            # experience ZERO vocabulary/cosine drift on previously mastered anchor skills!
            for tk, w in prior_router.idf.items():
                idf[tk] = float(w)
        if not idf:
            raise RoutedSkillError("E_ROUTER_EMPTY_VOCAB", "Empty shared TF-IDF vocabulary")

        def _embed_toks(toks: Sequence[str]) -> dict[str, float]:
            if not toks:
                return {}
            c = Counter(toks)
            tot = float(len(toks))
            return _l2_normalize({t: (cnt / tot) * idf[t] for t, cnt in c.items() if t in idf})

        vecs_g1 = [_embed_toks(t) for t in tok_all[: len(dev_prompts_g1)]]
        vecs_g2 = [_embed_toks(t) for t in tok_all[len(dev_prompts_g1) :]]

        def _spherical_kmeans(
            vecs: Sequence[dict[str, float]],
            k_part: int,
            init_centroids: list[dict[str, float]] | None,
            rng_seed: int,
        ) -> tuple[list[dict[str, float]], list[int]]:
            rng = random.Random(rng_seed)
            n_v = len(vecs)
            if init_centroids is not None:
                cents = [dict(c) for c in init_centroids]
            else:
                first_idx = max(range(n_v), key=lambda i: (len(vecs[i]), -i))
                chosen = [first_idx]
                while len(chosen) < k_part:
                    best_i = -1
                    best_min_sim = 2.0
                    for i in range(n_v):
                        if i in chosen:
                            continue
                        ms = max(_cosine_sparse(vecs[i], vecs[c]) for c in chosen)
                        if ms < best_min_sim:
                            best_min_sim = ms
                            best_i = i
                    chosen.append(best_i if best_i >= 0 else rng.randrange(n_v))
                cents = [dict(vecs[i]) for i in chosen]
            asgn = [-1] * n_v
            for _it in range(max_iters):
                new_asgn = [max(range(k_part), key=lambda c: (_cosine_sparse(v, cents[c]), -c)) for v in vecs]
                if new_asgn == asgn:
                    break
                asgn = new_asgn
                for c in range(k_part):
                    mems = [vecs[i] for i, a in enumerate(asgn) if a == c]
                    if not mems:
                        continue
                    acc: dict[str, float] = {}
                    for mv in mems:
                        for tk, val in mv.items():
                            acc[tk] = acc.get(tk, 0.0) + val
                    cents[c] = _l2_normalize(acc)
            return cents, asgn

        if freeze_prior_slots:
            cents_g1_aligned = [dict(c) for c in prior_router.centroids]
            alignment_mean_cos = 1.0
            exact_agreement = 1.0
            best_perm = tuple(range(k_g1))
        else:
            init_g1 = [_l2_normalize({tk: w for tk, w in c.items() if tk in idf}) for c in prior_router.centroids]
            cents_g1, asgn_g1_raw = _spherical_kmeans(vecs_g1, k_g1, init_g1, seed)

            # Exact Hungarian alignment of G1 centroids to prior_router
            prior_asgn = [
                max(range(k_g1), key=lambda c: (prior_router.raw_scores(p)[c], -c))
                for p in dev_prompts_g1
            ]
            best_perm = tuple(range(k_g1))
            best_sum = -1e9
            for perm in itertools.permutations(range(k_g1)):
                s = sum(_cosine_sparse(cents_g1[perm[old_id]], prior_router.centroids[old_id]) for old_id in range(k_g1))
                if s > best_sum:
                    best_sum = s
                    best_perm = perm
            alignment_mean_cos = best_sum / float(k_g1)
            inv_perm = {new_id: old_id for old_id, new_id in enumerate(best_perm)}
            aligned_asgn_g1 = [inv_perm[a] for a in asgn_g1_raw]
            exact_agreement = sum(1 for a, b in zip(aligned_asgn_g1, prior_asgn) if a == b) / float(len(prior_asgn))
            if alignment_mean_cos < min_alignment_cos or exact_agreement < min_assignment_agreement:
                raise RoutedSkillError(
                    "E_CLUSTER_ALIGNMENT_DRIFT",
                    f"Router_1->Router_2 alignment failed: mean_cos={alignment_mean_cos:.4f} (<{min_alignment_cos}) "
                    f"or agreement={exact_agreement:.4f} (<{min_assignment_agreement})",
                )
            cents_g1_aligned = [cents_g1[best_perm[old_id]] for old_id in range(k_g1)]

        # Fit K_2 new centroids on DEV_SEARCH_G2 inside the shared vocabulary
        cents_g2, _ = _spherical_kmeans(vecs_g2, k_g2, None, seed + 17)
        all_centroids = cents_g1_aligned + cents_g2
        k_total = k_g1 + k_g2

        # Leak-free OOD threshold calibration strictly on DEV prompts + DEV_OOD_CAL margin midpoint
        if freeze_prior_slots:
            tau = float(prior_router.threshold_tau)
        else:
            tmp = cls(k=k_total, idf=idf, centroids=all_centroids, threshold_tau=0.0)
            ood_max_cos = [max(tmp.raw_scores(p)) for p in ood_cal_prompts]
            in_max_cos = [max(tmp.raw_scores(p)) for p in all_prompts]
            p95_ood = _quantile(ood_max_cos, 0.95)
            p05_in = _quantile(in_max_cos, 0.05)
            tau = max(0.16, min(0.45, max(p95_ood + 0.08, 0.5 * (p95_ood + p05_in))))
        router = cls(
            k=k_total,
            idf=idf,
            centroids=all_centroids,
            threshold_tau=round(tau, 6),
            admitted_clusters=tuple(range(k_total)),
            alignment_mean_cos=round(alignment_mean_cos, 6),
            alignment_perm=best_perm,
        )
        diag = {
            "k_g1": k_g1,
            "k_g2": k_g2,
            "k_total": k_total,
            "alignment_mean_cos": round(alignment_mean_cos, 6),
            "exact_assignment_agreement": round(exact_agreement, 6),
            "threshold_tau": router.threshold_tau,
        }
        return router, diag

    def find_nearest_parent_cluster(
        self,
        new_cid: int,
        admitted_parent_clusters: Sequence[int],
        *,
        tau_parent: float = 0.15,
    ) -> tuple[int | None, float]:
        """Return `(best_parent_cid, cosine)` strictly by unsupervised centroid cosine, or `(None, max_cos)` if `< tau_parent`."""
        if not admitted_parent_clusters or new_cid < 0 or new_cid >= self.k:
            return None, 0.0
        scored = [
            (_cosine_sparse(self.centroids[new_cid], self.centroids[p]), int(p))
            for p in sorted(set(admitted_parent_clusters))
            if 0 <= p < self.k and p != new_cid
        ]
        if not scored:
            return None, 0.0
        best_cos, best_p = max(scored, key=lambda x: (x[0], -x[1]))
        if best_cos < float(tau_parent):
            return None, round(best_cos, 6)
        return best_p, round(best_cos, 6)

    def with_admitted(self, admitted_clusters: Sequence[int], adapter_names: Mapping[int, str] | None = None) -> "UnsupervisedSkillRouter":
        return UnsupervisedSkillRouter(
            k=self.k,
            idf=self.idf,
            centroids=self.centroids,
            threshold_tau=self.threshold_tau,
            admitted_clusters=admitted_clusters,
            adapter_names=adapter_names or self.adapter_names,
            alignment_mean_cos=self.alignment_mean_cos,
            alignment_perm=self.alignment_perm,
            normalize_centroids=False,
            slot_thresholds=self.slot_thresholds or None,
        )

    def with_slot_thresholds(self, slot_thresholds: Mapping[int, float]) -> "UnsupervisedSkillRouter":
        merged = dict(self.slot_thresholds)
        for cid, tau in slot_thresholds.items():
            merged[int(cid)] = float(tau)
        return UnsupervisedSkillRouter(
            k=self.k,
            idf=self.idf,
            centroids=self.centroids,
            threshold_tau=self.threshold_tau,
            admitted_clusters=self.admitted_clusters,
            adapter_names=self.adapter_names,
            alignment_mean_cos=self.alignment_mean_cos,
            alignment_perm=self.alignment_perm,
            normalize_centroids=False,
            slot_thresholds=merged or None,
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "schema": "nemotron_routed_skill.router.v1",
            "k": self.k,
            "threshold_tau": self.threshold_tau,
            "admitted_clusters": list(self.admitted_clusters),
            "adapter_names": {str(k): v for k, v in sorted(self.adapter_names.items())},
            "alignment_mean_cos": self.alignment_mean_cos,
            "alignment_perm": list(self.alignment_perm),
            "idf": dict(sorted(self.idf.items())),
            "centroids": [dict(sorted(c.items())) for c in self.centroids],
        }
        if self.slot_thresholds:
            out["slot_thresholds"] = {str(k): v for k, v in sorted(self.slot_thresholds.items())}
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "UnsupervisedSkillRouter":
        raw_st = data.get("slot_thresholds")
        return cls(
            k=int(data["k"]),
            idf=data["idf"],
            centroids=data["centroids"],
            threshold_tau=float(data["threshold_tau"]),
            admitted_clusters=[int(x) for x in data.get("admitted_clusters", [])],
            adapter_names={int(k): str(v) for k, v in data.get("adapter_names", {}).items()},
            alignment_mean_cos=float(data.get("alignment_mean_cos", 1.0)),
            alignment_perm=[int(x) for x in data.get("alignment_perm", range(int(data["k"])))],
            normalize_centroids=False,
            slot_thresholds=({int(k): float(v) for k, v in raw_st.items()} if isinstance(raw_st, Mapping) else None),
        )

    def save(self, path: Path) -> str:
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"
        path.write_text(raw, encoding="utf-8")
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    @classmethod
    def load(cls, path: Path) -> "UnsupervisedSkillRouter":
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))


def compute_cluster_purity(
    router: UnsupervisedSkillRouter,
    prompts: Sequence[str],
    true_families: Sequence[str],
) -> dict[str, Any]:
    """Diagnostic-only audit of unsupervised cluster purity on DEV (never used at inference)."""
    by_c: dict[int, Counter[str]] = {}
    routed = 0
    for p, fam in zip(prompts, true_families):
        dec = router.route(p, ignore_admitted_filter=True)
        if dec.cluster_id is not None:
            routed += 1
            by_c.setdefault(dec.cluster_id, Counter())[fam] += 1
    correct = sum(cnt.most_common(1)[0][1] for cnt in by_c.values() if cnt)
    return {
        "total": len(prompts),
        "routed": routed,
        "routed_rate": round(routed / max(1, len(prompts)), 6),
        "purity": round(correct / max(1, routed), 6),
        "per_cluster": {str(c): dict(cnt) for c, cnt in sorted(by_c.items())},
    }


def hash_skillbank_dir(bank_dir: Path) -> str:
    """Deterministic SHA-256 over router.json and all sorted PEFT adapter files in a SkillBank."""
    h = hashlib.sha256()
    files = sorted(p for p in bank_dir.rglob("*") if p.is_file() and p.name != "skillbank_manifest.json")
    for fp in files:
        rel = fp.relative_to(bank_dir).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        with fp.open("rb") as f:
            while True:
                chunk = f.read(1 << 20)
                if not chunk:
                    break
                h.update(chunk)
        h.update(b"\n")
    return h.hexdigest()


__all__ = [
    "RoutedSkillError",
    "RouteDecision",
    "UnsupervisedSkillRouter",
    "normalize_spec_for_routing",
    "tokenize_spec",
    "compute_cluster_purity",
    "hash_skillbank_dir",
]

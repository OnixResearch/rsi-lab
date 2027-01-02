"""Prompt-Only DEV-Fitted TF-IDF Domain Specialist Router (`domain_specialist_router.py`).

Pure Functional Core (Python 3.12+ stdlib only, zero external deps, zero oracle labels):
  - Inspects ONLY raw `prompt: str` text — NEVER `task["domain"]`, `pool_id`, or suite metadata.
  - Fits IDF weights and L2-normalized TF-IDF class centroids strictly on DEV prompts
    (`DEV_W1` + `v58` DEV Noble-Rust + `OOF_36` chat; 0% VAL / LOCKBOX / anchor overlap).
  - Enforces fail-closed 5-fold stratified DEV cross-validation (`>= 0.98` slot accuracy)
    and seals `router_state.json` with a cryptographic SHA-256 digest before evaluation.
  - Symmetrically maps any prompt into one of 4 adapter slots for BOTH candidate and placebo:
      * `nssa`      -> `B1_nssa`      (placebo: `placebo_B1_nssa`)
      * `triton`    -> `B1_triton`    (placebo: `placebo_B1_triton`)
      * `pyfix_sys` -> `B1_pyfix_sys` (placebo: `placebo_B1_pyfix_sys`)
      * `b0_frozen` -> `B0_v58_blend` (frozen Gen-2 champion for BOTH candidate & placebo)
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

SCHEMA_ROUTER_STATE = "rsi-lab.neon-bootstrap.domain-router.v1"
ROUTE_SLOTS: tuple[str, ...] = ("nssa", "triton", "pyfix_sys", "b0_frozen")
ROUTE_SLOTS_4: tuple[str, ...] = ("nssa", "triton", "pyfix", "sysmeta", "b0_frozen")

CLASS_TO_SLOT: dict[str, str] = {
    "latest_noble_nssa_kernels": "nssa",
    "triton_blackwell_kernels": "triton",
    "multifile_python_bugfix": "pyfix_sys",
    "systems_and_meta_policy": "pyfix_sys",
    "v58_dev_noble_replay": "b0_frozen",
    "oof_36_chat_replay": "b0_frozen",
}
CLASS_TO_SLOT_4: dict[str, str] = {**CLASS_TO_SLOT, "multifile_python_bugfix": "pyfix", "systems_and_meta_policy": "sysmeta"}

_TOKEN_RE = re.compile(r"```[a-zA-Z0-9_+-]+|///\s*@[a-z_]+|@[a-z_]+|buf\.[a-z0-9]+|i64\.[a-z]+|tl\.[a-z0-9_]+|torch\.[a-z0-9_]+|[a-zA-Z_][a-zA-Z0-9_]{1,}")


class RouterError(RuntimeError):
    """Fail-closed typed error for prompt-only domain specialist routing."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


def _sha256_json(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _splitmix64(x: int) -> int:
    z = (int(x) + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF


def splitmix64_ngram_hashes(
    tokens: Sequence[str],
    *,
    max_ngram: int = 3,
    num_buckets: int = 4096,
) -> list[str]:
    """Zero-VRAM CPU-side conditional hashed n-gram features (`2..max_ngram`) via SplitMix64."""
    if max_ngram < 2 or len(tokens) < 2:
        return []
    out: list[str] = []
    n_tok = len(tokens)
    for n in range(2, int(max_ngram) + 1):
        for i in range(0, n_tok - n + 1):
            acc = n * 0xD6E8FEB86659FD93
            for j in range(n):
                tok_h = int.from_bytes(hashlib.blake2b(tokens[i + j].encode("utf-8"), digest_size=8).digest(), "little")
                acc = _splitmix64(acc ^ tok_h)
            out.append(f"__eng{n}_{acc % int(num_buckets):04d}__")
    return out


def tokenize_prompt_features(prompt: str, *, include_engram_ngrams: bool = False) -> list[str]:
    """Extract deterministic lexical + structural code-marker tokens strictly from raw prompt text.

    Explicitly strips any leading `Task ID:` / `Domain:` header lines before tokenization so routing
    generalizes 100% purely on problem/language/code vocabulary with zero metadata shortcuts.
    When `include_engram_ngrams=True`, appends zero-VRAM SplitMix64 hashed 2/3-gram structural tags.
    """
    text = re.sub(r"(?im)^(?:task\s+id|domain)\s*:[^\n]*$", "", str(prompt or "")).lower()
    raw_toks = _TOKEN_RE.findall(text)
    feats: list[str] = []
    for tok in raw_toks:
        clean = re.sub(r"\s+", " ", tok.strip())
        if not clean:
            continue
        # Strip pool-specific hexadecimal/index suffixes (e.g. `_dw1_`, `_vw2_`, `_003_ab12cd`)
        # so the router generalizes purely on language/domain vocabulary, never pool IDs!
        if re.match(r"^(?:arena|noble)_(?:dw|vw|lba)[0-9a-z]*_", clean):
            continue
        if re.match(r"^(?:dev_search|eval_tier|ret24|oof)_", clean):
            continue
        feats.append(clean)
    if include_engram_ngrams:
        feats.extend(splitmix64_ngram_hashes(feats, max_ngram=3, num_buckets=4096))
    # Add short length bucket feature (helps separate 1-line general chat prompts from multi-paragraph specs)
    n_chars = len(text.strip())
    if n_chars < 220:
        feats.append("__len_short__")
    elif n_chars < 700:
        feats.append("__len_med__")
    else:
        feats.append("__len_long__")
    return feats


def _fit_tfidf_centroids(
    docs: Sequence[tuple[str, str]],
    *,
    max_vocab: int = 2048,
    include_engram_ngrams: bool = False,
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    """Pure TF-IDF IDF + L2-normalized per-class centroid fitter."""
    n_docs = len(docs)
    if n_docs == 0:
        raise RouterError("E_ROUTER_EMPTY_CORPUS", "Cannot fit router on 0 training prompts")

    df: dict[str, int] = {}
    tokenized: list[tuple[str, dict[str, int]]] = []
    for cls_name, prompt in docs:
        toks = tokenize_prompt_features(prompt, include_engram_ngrams=include_engram_ngrams)
        tf: dict[str, int] = {}
        for t in toks:
            tf[t] = tf.get(t, 0) + 1
        for t in tf:
            df[t] = df.get(t, 0) + 1
        tokenized.append((cls_name, tf))

    # Keep top `max_vocab` terms by document frequency (deterministic tie-break by term)
    ranked_terms = sorted(df.items(), key=lambda kv: (-kv[1], kv[0]))[:max_vocab]
    idf: dict[str, float] = {
        term: round(math.log((float(n_docs) + 1.0) / (float(freq) + 1.0)) + 1.0, 6)
        for term, freq in ranked_terms
    }

    sums_by_class: dict[str, dict[str, float]] = {}
    counts_by_class: dict[str, int] = {}
    for cls_name, tf in tokenized:
        vec: dict[str, float] = {}
        norm_sq = 0.0
        for term, cnt in tf.items():
            w_idf = idf.get(term)
            if w_idf is None:
                continue
            val = (1.0 + math.log(float(cnt))) * w_idf
            vec[term] = val
            norm_sq += val * val
        if norm_sq <= 0.0:
            continue
        inv_n = 1.0 / math.sqrt(norm_sq)
        acc = sums_by_class.setdefault(cls_name, {})
        for term, val in vec.items():
            acc[term] = acc.get(term, 0.0) + val * inv_n
        counts_by_class[cls_name] = counts_by_class.get(cls_name, 0) + 1

    centroids: dict[str, dict[str, float]] = {}
    for cls_name, acc in sorted(sums_by_class.items()):
        c_cnt = float(max(1, counts_by_class.get(cls_name, 1)))
        mean_v = {t: v / c_cnt for t, v in acc.items()}
        norm_sq = sum(v * v for v in mean_v.values())
        if norm_sq <= 0.0:
            continue
        inv_n = 1.0 / math.sqrt(norm_sq)
        # Keep top 256 weighted terms per centroid for compact deterministic serialization
        top_terms = sorted(mean_v.items(), key=lambda kv: (-abs(kv[1]), kv[0]))[:256]
        centroids[cls_name] = {t: round(v * inv_n, 6) for t, v in top_terms}
    return idf, centroids


def _score_prompt_against_centroids(
    prompt: str,
    idf: Mapping[str, float],
    centroids: Mapping[str, Mapping[str, float]],
    *,
    include_engram_ngrams: bool = False,
) -> list[tuple[str, float]]:
    toks = tokenize_prompt_features(prompt, include_engram_ngrams=include_engram_ngrams)
    tf: dict[str, int] = {}
    for t in toks:
        if t in idf:
            tf[t] = tf.get(t, 0) + 1
    if not tf:
        return [(cls_name, 0.0) for cls_name in sorted(centroids.keys())]
    vec: dict[str, float] = {}
    norm_sq = 0.0
    for term, cnt in tf.items():
        val = (1.0 + math.log(float(cnt))) * float(idf[term])
        vec[term] = val
        norm_sq += val * val
    inv_n = 1.0 / math.sqrt(max(1e-12, norm_sq))

    scores: list[tuple[str, float]] = []
    for cls_name in sorted(centroids.keys()):
        cent = centroids[cls_name]
        dot = 0.0
        for term, val in vec.items():
            cw = cent.get(term)
            if cw is not None:
                dot += (val * inv_n) * float(cw)
        scores.append((cls_name, dot))
    scores.sort(key=lambda kv: (-kv[1], kv[0]))
    return scores


def fit_domain_specialist_router(
    training_rows: Sequence[Mapping[str, Any]],
    *,
    candidate_adapters: Mapping[str, str],
    placebo_adapters: Mapping[str, str],
    frozen_adapter: str = "B0_v58_blend",
    min_cv_accuracy: float = 0.98,
    n_folds: int = 5,
    include_engram_ngrams: bool = False,
    split_pyfix_sys: bool = False,
) -> dict[str, Any]:
    """Fit prompt-only TF-IDF router strictly on DEV rows + verify leak-free 5-fold CV."""
    cls_to_slot = CLASS_TO_SLOT_4 if split_pyfix_sys else CLASS_TO_SLOT
    route_slots = ROUTE_SLOTS_4 if split_pyfix_sys else ROUTE_SLOTS
    spec_slots = tuple(s for s in route_slots if s != "b0_frozen")
    for slot in spec_slots:
        if not str(candidate_adapters.get(slot, "")).strip():
            raise RouterError("E_ROUTER_MISSING_ADAPTER", f"Missing candidate adapter for slot={slot!r}")
        if not str(placebo_adapters.get(slot, "")).strip():
            raise RouterError("E_ROUTER_MISSING_ADAPTER", f"Missing placebo adapter for slot={slot!r}")

    docs: list[tuple[str, str]] = []
    for row in training_rows:
        dom = str(row.get("domain", "")).strip()
        prompt = str(row.get("prompt", "")).strip()
        if dom not in cls_to_slot or not prompt:
            continue
        docs.append((dom, prompt))

    present_classes = sorted({d[0] for d in docs})
    missing_classes = sorted(set(cls_to_slot.keys()) - set(present_classes))
    if missing_classes:
        raise RouterError("E_ROUTER_MISSING_CLASSES", f"Router DEV corpus missing required domain classes: missing={missing_classes}, have={present_classes}")
    required_slots = {cls_to_slot[c] for c in present_classes}
    if required_slots != set(route_slots):
        raise RouterError("E_ROUTER_MISSING_SLOTS", f"Router DEV corpus missing required slots: have={sorted(required_slots)}, need={list(route_slots)}")

    # Leak-free stratified K-fold CV (re-fits IDF & centroids inside every fold!)
    by_class: dict[str, list[tuple[str, str]]] = {}
    for cls_name, prompt in docs:
        by_class.setdefault(cls_name, []).append((cls_name, prompt))

    cv_total = 0
    cv_correct = 0
    cv_by_slot: dict[str, dict[str, int]] = {s: {"correct": 0, "total": 0} for s in route_slots}
    eff_folds = max(2, min(int(n_folds), min(len(v) for v in by_class.values())))
    for fold_idx in range(eff_folds):
        train_fold: list[tuple[str, str]] = []
        val_fold: list[tuple[str, str]] = []
        for cls_name in sorted(by_class.keys()):
            for i, item in enumerate(by_class[cls_name]):
                (val_fold if i % eff_folds == fold_idx else train_fold).append(item)
        f_idf, f_cent = _fit_tfidf_centroids(train_fold, include_engram_ngrams=include_engram_ngrams)
        for true_cls, prompt in val_fold:
            true_slot = cls_to_slot[true_cls]
            pred_slot = cls_to_slot[_score_prompt_against_centroids(prompt, f_idf, f_cent, include_engram_ngrams=include_engram_ngrams)[0][0]]
            cv_total += 1
            cv_by_slot[true_slot]["total"] += 1
            if pred_slot == true_slot:
                cv_correct += 1
                cv_by_slot[true_slot]["correct"] += 1

    cv_acc = float(cv_correct) / float(max(1, cv_total))
    if cv_acc < float(min_cv_accuracy):
        raise RouterError("E_ROUTER_CV_TOO_LOW", f"Prompt-only DEV {eff_folds}-fold CV slot accuracy {cv_acc:.4f} < {min_cv_accuracy:.4f} ({cv_by_slot})")

    idf, centroids = _fit_tfidf_centroids(docs, include_engram_ngrams=include_engram_ngrams)
    cand_map = {**{s: str(candidate_adapters[s]) for s in spec_slots}, "b0_frozen": str(frozen_adapter)}
    placebo_map = {**{s: str(placebo_adapters[s]) for s in spec_slots}, "b0_frozen": str(frozen_adapter)}

    body: dict[str, Any] = {
        "schema": SCHEMA_ROUTER_STATE,
        "prompt_only": True,
        "oracle_metadata_used": False,
        "include_engram_ngrams": bool(include_engram_ngrams),
        "n_dev_docs": len(docs),
        "class_counts": {k: len(v) for k, v in sorted(by_class.items())},
        "class_to_slot": dict(cls_to_slot),
        "candidate_adapters": cand_map,
        "placebo_adapters": placebo_map,
        "frozen_adapter": str(frozen_adapter),
        "dev_cv_folds": eff_folds,
        "dev_cv_correct": cv_correct,
        "dev_cv_total": cv_total,
        "dev_cv_slot_accuracy": round(cv_acc, 6),
        "dev_cv_by_slot": cv_by_slot,
        "idf": idf,
        "centroids": centroids,
    }
    if split_pyfix_sys:
        body["route_slots"] = list(route_slots)
    body["router_sha256"] = _sha256_json(body)
    return body


def _state_route_slots(router_state: Mapping[str, Any]) -> tuple[str, ...]:
    c2s = router_state.get("class_to_slot")
    return tuple(sorted({str(v) for v in c2s.values()})) if isinstance(c2s, Mapping) and c2s else ROUTE_SLOTS


def verify_router_state(router_state: Mapping[str, Any]) -> None:
    """Fail-closed verify schema, SHA-256 seal, and required adapter maps."""
    if str(router_state.get("schema", "")) != SCHEMA_ROUTER_STATE:
        raise RouterError("E_ROUTER_SCHEMA_INVALID", f"Invalid router schema: {router_state.get('schema')!r}")
    claimed = str(router_state.get("router_sha256", ""))
    if len(claimed) != 64:
        raise RouterError("E_ROUTER_SHA_MISSING", "router_sha256 must be a 64-char hex digest")
    check_body = {k: v for k, v in router_state.items() if k != "router_sha256"}
    actual = _sha256_json(check_body)
    if actual != claimed:
        raise RouterError("E_ROUTER_SHA_MISMATCH", f"Router digest mismatch: expected {claimed}, got {actual}")
    req_slots = _state_route_slots(router_state)
    for key in ("candidate_adapters", "placebo_adapters"):
        amap = router_state.get(key) or {}
        for slot in req_slots:
            if not str(amap.get(slot, "")).strip():
                raise RouterError("E_ROUTER_ADAPTER_MISSING", f"Router missing {key}[{slot!r}]")


def save_router_state(path: Path, router_state: Mapping[str, Any]) -> Path:
    verify_router_state(router_state)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(router_state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def load_router_state(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise RouterError("E_ROUTER_FILE_MISSING", f"Missing router_state.json at {path}")
    state = json.loads(path.read_text(encoding="utf-8"))
    verify_router_state(state)
    return state


def required_adapters_for_role(router_state: Mapping[str, Any], *, role: str = "candidate") -> list[str]:
    """Return sorted unique adapter IDs required on vLLM for `role` (`candidate` or `placebo`)."""
    verify_router_state(router_state)
    if role == "candidate":
        amap = router_state["candidate_adapters"]
    elif role == "placebo":
        amap = router_state["placebo_adapters"]
    else:
        raise RouterError("E_ROUTER_INVALID_ROLE", f"Invalid router role {role!r}; expected 'candidate' or 'placebo'")
    return sorted({str(amap[s]) for s in _state_route_slots(router_state)})


def route_prompt(
    router_state: Mapping[str, Any],
    prompt: str,
    *,
    role: str = "candidate",
) -> dict[str, Any]:
    """Route a raw prompt string strictly from its text (zero oracle labels)."""
    if role == "candidate":
        amap = router_state["candidate_adapters"]
    elif role == "placebo":
        amap = router_state["placebo_adapters"]
    else:
        raise RouterError("E_ROUTER_INVALID_ROLE", f"Invalid router role {role!r}")

    scores = _score_prompt_against_centroids(
        prompt,
        router_state["idf"],
        router_state["centroids"],
        include_engram_ngrams=bool(router_state.get("include_engram_ngrams", False)),
    )
    best_cls, best_score = scores[0]
    second_score = scores[1][1] if len(scores) > 1 else 0.0
    slot = str(router_state["class_to_slot"][best_cls])
    adapter = str(amap.get(slot, "")).strip()
    if not adapter:
        raise RouterError("E_ROUTER_ADAPTER_MISSING", f"Router missing {role}_adapters[{slot!r}]")
    return {
        "adapter_name": adapter,
        "slot": slot,
        "centroid": best_cls,
        "score": round(float(best_score), 6),
        "margin": round(float(best_score - second_score), 6),
    }

"""100x RSI + Meta-RSI v6 (Blind-Spot Elimination Edition): Verified DEV Skill Bank & Trap Miner.

Functional Core (pure Python, strictly learner-continued, strictly DEV-only per `AGENTS.md` §1 & §3):
  - `build_verified_dev_skill_bank`: scans strictly `sft_g_next.jsonl` (matching domain metadata
    from `frontier_dev.jsonl`) across prior `meta_epoch_*` dirs (newest first), fail-closed
    rejecting any forbidden split/task_id (`eval`, `val`, `lockbox`, `anchor`, `heldout`),
    empty prompt/completion, non-`noble_v3` modality, or overlapping `family_id`/`spec_sha256`.
  - `select_domain_matched_bank_rows`: ranks bank rows by domain match + lexical/structural
    Jaccard overlap against current slot rows and returns up to `max_add` non-overlapping rows
    tagged with `sample_weight = 0.75` so current-epoch DEV solves remain primary.
  - `mine_all_task_compiler_trap_pairs`: extracts `(prompt, chosen_compiled_fenced,
    rejected_static_fail_fenced)` contrastive ORPO pairs from ALL DEV tasks that experienced both
    a static/compiler failure (`E_R2N_*`, `E_PROP_*`, `E_STATIC_*`, `E_TYPE_*`) and a compiled
    attempt (`ok` or `E_EVAL_*`), even if the task never achieved 6/6 pass.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

from compositional_skill_lib import (
    extract_noble_structural_features,
    structural_jaccard_similarity,
)


DEV_SKILL_BANK_SOURCE_TYPE = "prior_dev_learner_continued"
DEV_SKILL_BANK_SAMPLE_WEIGHT = 0.75
COMPILER_TRAP_SOURCE_TYPE = "compiler_trap_contrastive"

STATIC_COMPILER_FAIL_PREFIXES: tuple[str, ...] = (
    "E_R2N_",
    "E_PROP_",
    "E_STATIC_",
    "E_TYPE_",
)

_META_EPOCH_DIR_RE = re.compile(r"^meta_epoch_(\d+)$")
_ALLOWED_DEV_SPLITS: frozenset[str] = frozenset({"", "dev", "dev_search", "train"})
_FORBIDDEN_SPLIT_RE = re.compile(r"(?:eval|val|lockbox|heldout|anchor)", re.IGNORECASE)
_FORBIDDEN_TASK_ID_RE = re.compile(
    r"(?:eval|lockbox|heldout|anchor)|(?:^|[^a-z0-9])val(?:$|[^a-z0-9](?!v\d+$))",
    re.IGNORECASE,
)
_NOBLE_TRUNCATED_VAL_FAMILY_RE = re.compile(
    r"^sp_ep\d+_\d+_noble_ep\d+_[a-z0-9_]+_val$",
    re.IGNORECASE,
)
_LEXICAL_TOKEN_RE = re.compile(r"(?<![a-z0-9_])[a-z][a-z0-9_]{2,}(?![a-z0-9_])")
_EPOCH_ID_TOKEN_RE = re.compile(r"^(?:noble_ep\d+|sp_ep\d+)(?:_|$)")
_LEXICAL_STOPWORDS: frozenset[str] = frozenset(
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


def _sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _is_forbidden_split(raw_split: Any) -> bool:
    if raw_split is None:
        return False
    val = str(raw_split).strip().lower()
    if not val:
        return False
    return (val not in _ALLOWED_DEV_SPLITS) or bool(_FORBIDDEN_SPLIT_RE.search(val))


def _is_forbidden_identifier(raw_id: Any) -> bool:
    val = str(raw_id or "").strip()
    if not val:
        return False
    return bool(_FORBIDDEN_TASK_ID_RE.search(val))


def _is_forbidden_family_id(raw_id: Any) -> bool:
    val = str(raw_id or "").strip()
    if not val:
        return False
    if _NOBLE_TRUNCATED_VAL_FAMILY_RE.match(val):
        return False
    return bool(_FORBIDDEN_TASK_ID_RE.search(val))


def _is_forbidden_row(row: Mapping[str, Any]) -> bool:
    if _is_forbidden_split(row.get("split")) or _is_forbidden_split(row.get("source_split")):
        return True
    if _is_forbidden_identifier(row.get("task_id")) or _is_forbidden_identifier(row.get("record_id")):
        return True
    return False


def _read_jsonl_dicts(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    try:
        content = path.read_text(encoding="utf-8")
    except OSError:
        return []
    for line in content.splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            rows.append(obj)
    return rows


def _extract_lexical_token_set(text: str) -> frozenset[str]:
    if not text:
        return frozenset()
    tokens = {
        tok
        for tok in _LEXICAL_TOKEN_RE.findall(str(text).lower())
        if tok not in _LEXICAL_STOPWORDS and not _EPOCH_ID_TOKEN_RE.match(tok)
    }
    return frozenset(tokens)


def _set_jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    union = len(a | b)
    return float(len(a & b)) / float(union) if union > 0 else 0.0


def _ensure_rust_fenced(code_or_completion: str) -> str:
    txt = str(code_or_completion or "").strip()
    if not txt:
        return ""
    if txt.startswith("```") and txt.endswith("```") and len(txt) >= 6:
        return txt
    return f"```rust\n{txt}\n```"


def _normalize_error_code(attempt: Mapping[str, Any]) -> str:
    raw_code = str(attempt.get("error_code") or "").strip()
    if raw_code:
        return raw_code.split(":", 1)[0].strip().upper()
    raw_err = str(attempt.get("error") or attempt.get("error_detail") or "").strip()
    if raw_err:
        return raw_err.split(":", 1)[0].strip().upper()
    return ""


def build_verified_dev_skill_bank(
    evidence_root: Path | str,
    *,
    exclude_epoch: str = "",
    exclude_family_ids: set[str] | frozenset[str] = frozenset(),
    exclude_spec_sha256s: set[str] | frozenset[str] = frozenset(),
    max_epochs_back: int = 12,
    max_total_rows: int = 200,
) -> list[dict[str, Any]]:
    """Build a strictly learner-continued, DEV-only verified Noble v3 skill bank from prior epochs.

    Scans strictly `sft_g_next.jsonl` (enriching `domain`/`spec_sha256` from `frontier_dev.jsonl`)
    across prior `meta_epoch_*` directories (newest first, up to `max_epochs_back`, skipping
    `exclude_epoch`). Fail-closed rejects forbidden splits/task_ids (`eval`, `val`, `lockbox`,
    `anchor`, `heldout`), empty prompt/completion, non-`noble_v3` modality, or overlapping
    `family_id`/`spec_sha256`. Deduplicates by `task_id` and completion SHA-256.
    """
    root = Path(evidence_root)
    max_ep = max(0, int(max_epochs_back))
    max_rows = max(0, int(max_total_rows))
    if max_ep <= 0 or max_rows <= 0 or not root.is_dir():
        return []

    excl_ep = str(exclude_epoch or "").strip()
    excl_match = _META_EPOCH_DIR_RE.match(excl_ep) if excl_ep else None
    excl_num = int(excl_match.group(1)) if excl_match else None
    excl_fids = {str(x).strip() for x in exclude_family_ids if str(x).strip()}
    excl_specs = {str(x).strip() for x in exclude_spec_sha256s if str(x).strip()}

    epoch_dirs: list[tuple[int, Path]] = []
    for ep_dir in root.glob("meta_epoch_*"):
        if not ep_dir.is_dir():
            continue
        match = _META_EPOCH_DIR_RE.match(ep_dir.name)
        if not match:
            continue
        ep_num = int(match.group(1))
        if excl_ep and ep_dir.name == excl_ep:
            continue
        if excl_num is not None and ep_num >= excl_num:
            continue
        epoch_dirs.append((ep_num, ep_dir))
    epoch_dirs.sort(key=lambda item: (item[0], item[1].name), reverse=True)

    bank: list[dict[str, Any]] = []
    seen_tids: set[str] = set()
    seen_comp_shas: set[str] = set()
    scanned_epochs = 0

    for _ep_num, ep_dir in epoch_dirs:
        if scanned_epochs >= max_ep or len(bank) >= max_rows:
            break
        sft_path = ep_dir / "sft_g_next.jsonl"
        if not sft_path.is_file():
            continue
        scanned_epochs += 1

        sft_rows = _read_jsonl_dicts(sft_path)
        if not sft_rows:
            continue

        dev_rows = _read_jsonl_dicts(ep_dir / "frontier_dev.jsonl")
        dev_by_tid: dict[str, dict[str, Any]] = {}
        dev_by_fid: dict[str, dict[str, Any]] = {}
        for drow in dev_rows:
            if _is_forbidden_row(drow):
                continue
            dtid = str(drow.get("task_id") or "").strip()
            dfid = str(drow.get("family_id") or "").strip()
            if dtid:
                dev_by_tid[dtid] = drow
            if dfid:
                dev_by_fid[dfid] = drow

        for row in sft_rows:
            if len(bank) >= max_rows:
                break
            if _is_forbidden_row(row):
                continue
            if str(row.get("modality") or "").strip().lower() != "noble_v3":
                continue

            tid = str(row.get("task_id") or "").strip()
            prompt_txt = str(row.get("prompt") or "").strip()
            comp_txt = str(row.get("completion") or "").strip()
            if not tid or not prompt_txt or not comp_txt:
                continue

            dev_ref = dev_by_tid.get(tid) or dev_by_fid.get(str(row.get("family_id") or "").strip()) or {}
            fam_id = str(row.get("family_id") or dev_ref.get("family_id") or tid).strip()
            if _is_forbidden_family_id(fam_id):
                continue
            if fam_id in excl_fids:
                continue

            prompt_sha = _sha256_hex(prompt_txt)
            row_spec_sha = str(row.get("spec_sha256") or "").strip()
            dev_spec_sha = str(dev_ref.get("spec_sha256") or "").strip()
            candidate_spec_shas = {s for s in (row_spec_sha, dev_spec_sha, prompt_sha) if s}
            if candidate_spec_shas & excl_specs:
                continue
            effective_spec_sha = row_spec_sha or dev_spec_sha or prompt_sha

            comp_sha = _sha256_hex(comp_txt)
            if tid in seen_tids or comp_sha in seen_comp_shas:
                continue
            seen_tids.add(tid)
            seen_comp_shas.add(comp_sha)

            domain = str(row.get("domain") or dev_ref.get("domain") or "").strip()
            clean_row: dict[str, Any] = {
                "record_id": f"dev_bank_{ep_dir.name}_{tid}",
                "task_id": tid,
                "family_id": fam_id,
                "domain": domain,
                "modality": "noble_v3",
                "split": "dev",
                "prompt": prompt_txt,
                "completion": comp_txt,
                "spec_sha256": effective_spec_sha,
                "completion_sha256": comp_sha,
                "is_fix": bool(row.get("is_fix", False)),
                "source_epoch": ep_dir.name,
                "source_type": DEV_SKILL_BANK_SOURCE_TYPE,
            }
            if str(row.get("code") or "").strip():
                clean_row["code"] = str(row["code"])
            for opt_key in ("turn0_rejected", "orpo_rejected", "rejected"):
                opt_val = str(row.get(opt_key) or "").strip()
                if opt_val:
                    clean_row[opt_key] = opt_val
            bank.append(clean_row)

    return bank


def select_domain_matched_bank_rows(
    slot_rows: Sequence[Mapping[str, Any]],
    bank_rows: Sequence[Mapping[str, Any]],
    *,
    slot_domain: str = "",
    max_add: int = 6,
) -> list[dict[str, Any]]:
    """Select up to `max_add` domain- and overlap-matched prior DEV skill-bank rows for a slot.

    Ranks candidate `bank_rows` by domain match + Jaccard lexical/structural overlap with
    `slot_rows`, excludes any `task_id`/`family_id`/`spec_sha256`/`completion` overlap with
    `slot_rows` (and fail-closed rejects forbidden splits/IDs), and tags selected rows with
    `sample_weight = 0.75` so current-epoch DEV solves remain primary.
    """
    limit = max(0, int(max_add))
    if limit <= 0 or not bank_rows:
        return []

    slot_tids: set[str] = set()
    slot_fids: set[str] = set()
    slot_comp_shas: set[str] = set()
    slot_spec_shas: set[str] = set()
    dom_counts: dict[str, int] = {}
    slot_blob_parts: list[str] = []

    for srow in slot_rows:
        stid = str(srow.get("task_id") or "").strip()
        sfid = str(srow.get("family_id") or "").strip()
        scomp = str(srow.get("completion") or "").strip()
        sprompt = str(srow.get("prompt") or "").strip()
        sspec = str(srow.get("spec_sha256") or "").strip()
        if stid:
            slot_tids.add(stid)
        if sfid:
            slot_fids.add(sfid)
        if scomp:
            slot_comp_shas.add(_sha256_hex(scomp))
        if sspec:
            slot_spec_shas.add(sspec)
        if sprompt:
            slot_spec_shas.add(_sha256_hex(sprompt))
        sdom = str(srow.get("domain") or "").strip().lower()
        if sdom:
            dom_counts[sdom] = dom_counts.get(sdom, 0) + 1
        slot_blob_parts.append(sprompt + "\n" + scomp)

    target_dom = str(slot_domain or "").strip().lower()
    if not target_dom and dom_counts:
        target_dom = min(dom_counts.items(), key=lambda kv: (-kv[1], kv[0]))[0]

    slot_blob = "\n".join(slot_blob_parts)
    slot_struct = extract_noble_structural_features(slot_blob)
    slot_lex = _extract_lexical_token_set(slot_blob)

    scored: list[tuple[float, float, int, str, dict[str, Any]]] = []
    seen_bank_tids: set[str] = set()
    seen_bank_comp_shas: set[str] = set()

    for idx, brow in enumerate(bank_rows):
        if _is_forbidden_row(brow):
            continue
        if str(brow.get("modality") or "noble_v3").strip().lower() != "noble_v3":
            continue
        btid = str(brow.get("task_id") or "").strip()
        bfid = str(brow.get("family_id") or "").strip()
        bprompt = str(brow.get("prompt") or "").strip()
        bcomp = str(brow.get("completion") or "").strip()
        if not btid or not bprompt or not bcomp:
            continue
        if _is_forbidden_family_id(bfid):
            continue

        bcomp_sha = str(brow.get("completion_sha256") or _sha256_hex(bcomp)).strip()
        bspec_sha = str(brow.get("spec_sha256") or "").strip()
        bprompt_sha = _sha256_hex(bprompt)

        if (
            btid in slot_tids
            or (bfid and bfid in slot_fids)
            or bcomp_sha in slot_comp_shas
            or (bspec_sha and bspec_sha in slot_spec_shas)
            or bprompt_sha in slot_spec_shas
        ):
            continue
        if btid in seen_bank_tids or bcomp_sha in seen_bank_comp_shas:
            continue
        seen_bank_tids.add(btid)
        seen_bank_comp_shas.add(bcomp_sha)

        bdom = str(brow.get("domain") or "").strip().lower()
        if target_dom and bdom == target_dom:
            dom_match = 1.0
        elif target_dom and not bdom and target_dom in f"{bfid} {btid} {bprompt}".lower():
            dom_match = 0.5
        else:
            dom_match = 0.0

        bblob = bprompt + "\n" + bcomp
        bstruct = extract_noble_structural_features(bblob)
        blex = _extract_lexical_token_set(bblob)
        struct_sim = structural_jaccard_similarity(slot_struct, bstruct)
        lex_sim = _set_jaccard(slot_lex, blex)
        score = round(2.0 * dom_match + 0.6 * lex_sim + 0.4 * struct_sim, 6)

        row_copy = dict(brow)
        row_copy["sample_weight"] = DEV_SKILL_BANK_SAMPLE_WEIGHT
        row_copy["source_type"] = str(brow.get("source_type") or DEV_SKILL_BANK_SOURCE_TYPE)
        row_copy["bank_match_score"] = score
        scored.append((score, dom_match, idx, btid, row_copy))

    scored.sort(key=lambda item: (-item[0], -item[1], item[2], item[3]))
    return [item[4] for item in scored[:limit]]


def mine_all_task_compiler_trap_pairs(
    task_traces: Sequence[Mapping[str, Any]],
    *,
    max_pairs: int = 16,
) -> list[dict[str, str]]:
    """Mine `(prompt, chosen_compiled_fenced, rejected_static_fail_fenced)` ORPO pairs from ALL DEV tasks.

    Extracts one highest-signal pair per qualifying DEV task that had BOTH:
      - at least one static/compiler failure (`E_R2N_*`, `E_PROP_*`, `E_STATIC_*`, `E_TYPE_*`), AND
      - at least one compiled attempt (`ok`/`passed` or `E_EVAL_*`), even if the task never reached
        full 6/6 pass.

    Fail-closed skips any trace with forbidden split or task_id (`eval`, `val`, `lockbox`,
    `anchor`, `heldout`). Pure, deterministic, bounded to `max_pairs`.
    """
    cap = max(0, int(max_pairs))
    if cap <= 0 or not task_traces:
        return []

    ranked_candidates: list[tuple[int, int, str, dict[str, str]]] = []
    seen_task_ids: set[str] = set()

    for trace in task_traces:
        if not isinstance(trace, Mapping):
            continue
        if _is_forbidden_row(trace):
            continue
        tid = str(trace.get("task_id") or "").strip()
        prompt = str(trace.get("prompt") or "").strip()
        if not tid or not prompt or tid in seen_task_ids:
            continue
        modality = str(trace.get("modality") or "noble_v3").strip().lower()
        if modality not in ("noble", "noble_v3"):
            continue

        attempts = list(trace.get("attempts") or [])
        if len(attempts) < 2:
            continue

        compiled_attempts: list[tuple[int, int, int, str, str]] = []
        static_failures: list[tuple[int, str, str]] = []

        for idx, att in enumerate(attempts):
            if not isinstance(att, Mapping):
                continue
            raw_code = str(att.get("code") or att.get("completion") or "").strip()
            if not raw_code:
                continue
            fenced = _ensure_rust_fenced(raw_code)
            passed = bool(att.get("passed", False)) or bool(att.get("ok", False))
            ecode = _normalize_error_code(att)
            turn = int(att.get("turn", idx))
            cases_passed = max(0, int(att.get("cases_passed", 0)))

            if passed or ecode == "OK" or ecode.startswith("E_EVAL_"):
                status = "OK" if (passed or ecode == "OK") else ecode
                compiled_attempts.append((1 if (passed or ecode == "OK") else 0, cases_passed, turn, status, fenced))
            elif any(ecode.startswith(prefix) for prefix in STATIC_COMPILER_FAIL_PREFIXES):
                static_failures.append((turn, ecode, fenced))

        if not compiled_attempts or not static_failures:
            continue

        # Best compiled attempt: prefer full pass, then highest cases_passed, then earliest turn
        compiled_attempts.sort(key=lambda item: (-item[0], -item[1], item[2], item[3]))
        best_passed_flag, best_cases, _best_turn, best_status, chosen_fenced = compiled_attempts[0]

        # Best static/compiler failure distinct from chosen: prefer latest failing turn, then ecode
        distinct_static = [sf for sf in static_failures if sf[2] != chosen_fenced]
        if not distinct_static:
            continue
        distinct_static.sort(key=lambda item: (-item[0], item[1], item[2]))
        _rej_turn, rej_ecode, rejected_fenced = distinct_static[0]

        seen_task_ids.add(tid)
        domain = str(trace.get("domain") or "unknown").strip()
        pair: dict[str, str] = {
            "task_id": tid,
            "domain": domain,
            "prompt": prompt,
            "chosen": chosen_fenced,
            "rejected": rejected_fenced,
            "completion": chosen_fenced,
            "orpo_rejected": rejected_fenced,
            "chosen_status": best_status,
            "rejected_error_code": rej_ecode,
            "source_type": COMPILER_TRAP_SOURCE_TYPE,
        }
        ranked_candidates.append((best_passed_flag, best_cases, tid, pair))

    ranked_candidates.sort(key=lambda item: (-item[0], -item[1], item[2]))
    return [item[3] for item in ranked_candidates[:cap]]

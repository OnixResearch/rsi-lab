"""Regime-Separated Neon-to-Nemotron DEV Corpus & Single-Load Trainer Manifest Builder.

Implements preregistered Waves 1-3 corpus & adapter-blend contracts (`AGENTS.md §1`):
  - `teacher_bootstrap_distillation` (`teacher_calls > 0`, `is_rsi_claim_eligible=False`)
  - `sleep_consolidation` (`teacher_calls == 0` fail-closed, `is_rsi_claim_eligible=True`)
  - `materialize-b0-blend`: equal-weight thin-QR+SVD rank-16 blend of promoted `bootstrap_v58_g2`
  - `verify-dev-corpus` (alias `build-dev-corpus`): DEV verification, replay mixing, self-win merge,
    and single-load/routed-specialist trainer manifest emission.
"""

from __future__ import annotations

import argparse
from enum import Enum
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
from typing import Any, Mapping, Sequence

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent.parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

try:
    from routed_skill_trainer import MODEL_ARCH_NEMOTRON, MODEL_ARCH_NEMOTRON_FULL
except ImportError:
    # Fallback strictly for standalone Spark-2 container execution of `materialize-b0-blend`
    MODEL_ARCH_NEMOTRON = "nemotron_moe_surgical"
    MODEL_ARCH_NEMOTRON_FULL = "nemotron_moe_full_mamba_shared"

ROUTED_SPECIALIST_SLOTS: tuple[str, ...] = ("nssa", "triton", "pyfix_sys")
ROUTED_SPECIALIST_SLOTS_4: tuple[str, ...] = ("nssa", "triton", "pyfix", "sysmeta")
ROUTED_SPECIALIST_DEFAULT_STEPS: dict[str, int] = {"nssa": 16, "triton": 12, "pyfix_sys": 14, "pyfix": 14, "sysmeta": 14}

SCHEMA_B0_MANIFEST = "rsi-lab.neon-bootstrap.b0-blend-manifest.v1"
SCHEMA_CORPUS_RECEIPT = "rsi-lab.neon-bootstrap.dev-corpus-receipt.v1"
SCHEMA_TRAINER_MANIFEST = "rsi-lab.neon-bootstrap.trainer-manifest.v1"

EXPECTED_V58_EPOCH_ID = "bootstrap_v58_g2"
EXPECTED_V58_MANIFEST_SHA256 = "907b7edeb7bb34b4435b883670c3bfbc32ec358d5ba3f9962647b525eacc87a7"
EXPECTED_V58_ADAPTER_NAMES: tuple[str, ...] = ("g1_c1", "g1_c2", "g1_c3", "g2_c0", "g2_c2")
LOCKED_UPPER_ATTN_LAYERS: tuple[int, ...] = (26, 33, 42)
LOCKED_SHARED_MOE_EXPERTS: tuple[int, ...] = (27, 29, 31, 34, 36, 38, 40, 43, 45, 47, 49, 51)
DEFAULT_CHAMPION_STATE_PATH = _REPO_ROOT / "data" / "evidence" / "open_ended_rsi_v58" / "champion_state.json"


class BootstrapRegime(str, Enum):
    TEACHER_BOOTSTRAP_DISTILLATION = "teacher_bootstrap_distillation"
    SLEEP_CONSOLIDATION = "sleep_consolidation"


class CorpusError(RuntimeError):
    """Fail-closed typed error for Neon bootstrap corpus & manifest construction."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_json(obj: Any) -> str:
    return _sha256_bytes(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8"))


def _write_json(path: Path, obj: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, sort_keys=True) + "\n")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _default_base_model_dir() -> str:
    env_dir = os.environ.get("RSI_BASE_MODEL_DIR", "").strip()
    if env_dir:
        return env_dir
    remote_home = os.environ.get("RSI_REMOTE_HOME", "").strip()
    if remote_home:
        return f"{remote_home.rstrip('/')}/models/nemotron-3.5-lightning-30b-a3b-bf16"
    return "models/nemotron-3.5-lightning-30b-a3b-bf16"


# Functional Core: B0 Equal-Weight SVD Rank-16 Adapter Blend
def build_b0_blend_specs(
    champion_state_path: Path = DEFAULT_CHAMPION_STATE_PATH, *, remote_home_override: str = "",
) -> dict[str, Any]:
    """Validate `bootstrap_v58_g2` champion_state.json and construct equal-weight (0.2) blend specs."""
    if not champion_state_path.is_file():
        raise CorpusError("E_CHAMPION_STATE_MISSING", f"Missing champion_state.json at {champion_state_path}")
    state = json.loads(champion_state_path.read_text(encoding="utf-8"))
    epoch_id = str(state.get("epoch_id", ""))
    if epoch_id != EXPECTED_V58_EPOCH_ID:
        raise CorpusError("E_INVALID_WARMSTART_EPOCH", f"Refusing warm-start from epoch_id={epoch_id!r}; expected {EXPECTED_V58_EPOCH_ID!r}")

    reg = state.get("adapter_registry") or []
    by_name = {str(entry.get("adapter_name", "")): entry for entry in reg if isinstance(entry, dict)}
    missing = [nm for nm in EXPECTED_V58_ADAPTER_NAMES if nm not in by_name]
    if missing:
        raise CorpusError("E_V58_ADAPTERS_MISSING", f"Missing promoted adapters in champion_state.json: {missing}")

    eff_remote_home = (remote_home_override or os.environ.get("RSI_REMOTE_HOME", "")).strip()
    weight = round(1.0 / float(len(EXPECTED_V58_ADAPTER_NAMES)), 6)
    blend_specs: list[dict[str, Any]] = []
    for nm in EXPECTED_V58_ADAPTER_NAMES:
        entry = by_name[nm]
        msha = str(entry.get("manifest_sha256", ""))
        if msha != EXPECTED_V58_MANIFEST_SHA256:
            raise CorpusError("E_V58_MANIFEST_SHA_MISMATCH", f"Adapter {nm} manifest_sha256={msha!r} != {EXPECTED_V58_MANIFEST_SHA256!r}")
        rpath = str(entry.get("remote_path", ""))
        if eff_remote_home and "/nemotron-rsi-work/" in rpath:
            rpath = f"{eff_remote_home.rstrip('/')}/nemotron-rsi-work/{rpath.split('/nemotron-rsi-work/', 1)[1]}"
        blend_specs.append({"adapter_name": nm, "path": rpath, "weight": weight, "origin_generation": int(entry.get("origin_generation", 0)), "manifest_sha256": msha})

    return {
        "schema": SCHEMA_B0_MANIFEST, "adapter_name": "B0_v58_blend",
        "source_epoch_id": epoch_id, "source_manifest_sha256": EXPECTED_V58_MANIFEST_SHA256,
        "base_model_id": str(state.get("base_model_id", "nemotron-3.5-lightning-30b-a3b-bf16")),
        "blend_method": "thin_qr_svd_rank16", "lora_rank": 16, "lora_alpha": 32.0,
        "locked_upper_attention_layers": list(LOCKED_UPPER_ATTN_LAYERS),
        "locked_shared_moe_experts": list(LOCKED_SHARED_MOE_EXPERTS),
        "blend_specs": blend_specs, "weight_sum": round(sum(sp["weight"] for sp in blend_specs), 6),
        "blend_spec_sha256": _sha256_json(blend_specs),
    }


def svd_rank_r_blend_lora_matrices(
    adapter_pairs: Sequence[tuple[Any, Any, float]],
    *,
    rank: int = 16,
) -> tuple[Any, Any]:
    """Pure NumPy exact thin-QR + SVD rank-r projection of `sum_i w_i * (B_i @ A_i)`.

    Matches `routed_skill_trainer.py:_load_blended_init_adapters` mathematically without
    requiring PyTorch/CUDA so unit tests and CPU-only hosts can verify exact equivalence.
    """
    import numpy as np

    if not adapter_pairs:
        raise CorpusError("E_INIT_BLEND_EMPTY", "No adapters supplied for SVD blend")
    w_sum = sum(float(w) for _, _, w in adapter_pairs)
    if w_sum <= 0.0:
        raise CorpusError("E_INIT_BLEND_WEIGHTS", "Blend weight sum must be > 0")
    b_cat = np.concatenate([np.asarray(b, dtype=np.float64) * (float(w) / w_sum) for _, b, w in adapter_pairs], axis=1)
    a_cat = np.concatenate([np.asarray(a, dtype=np.float64) for a, _, _ in adapter_pairs], axis=0)
    q_b, r_b = np.linalg.qr(b_cat, mode="reduced")
    q_a, r_a = np.linalg.qr(a_cat.T, mode="reduced")
    core = r_b @ r_a.T
    u, s, vh = np.linalg.svd(core, full_matrices=False)
    k = min(int(rank), int(s.shape[0]))
    sqrt_s = np.sqrt(np.maximum(s[:k], 0.0))
    b_proj = (q_b @ u[:, :k]) * sqrt_s[None, :]
    a_proj = sqrt_s[:, None] * (vh[:k, :] @ q_a.T)
    if k < rank:
        pad_a = np.zeros((rank, a_proj.shape[1]), dtype=np.float64)
        pad_b = np.zeros((b_proj.shape[0], rank), dtype=np.float64)
        pad_a[:k, :] = a_proj
        pad_b[:, :k] = b_proj
        return pad_a.astype(np.float32), pad_b.astype(np.float32)
    return a_proj.astype(np.float32), b_proj.astype(np.float32)


def execute_b0_blend_on_disk(
    blend_specs: Sequence[Mapping[str, Any]],
    out_dir: Path,
    *,
    rank: int = 16,
    lora_alpha: float = 32.0,
) -> dict[str, Any]:
    """Materialize the blended PEFT adapter safetensors on disk (supports torch BF16 & numpy)."""
    use_torch = False
    try:
        import torch  # type: ignore[import-not-found]
        from safetensors.torch import load_file as st_load_torch, save_file as st_save_torch  # type: ignore[import-not-found]

        use_torch = True
    except ImportError:
        from safetensors.numpy import load_file as st_load_np, save_file as st_save_np  # type: ignore[import-not-found]

    sds: list[tuple[dict[str, Any], float, Path]] = []
    for sp in blend_specs:
        p = Path(str(sp["path"])) / "adapter_model.safetensors"
        if not p.is_file():
            raise CorpusError("E_BLEND_SOURCE_MISSING", f"Missing adapter_model.safetensors at {p}")
        loaded = st_load_torch(str(p), device="cpu") if use_torch else st_load_np(str(p))
        sds.append((loaded, float(sp["weight"]), p))

    first_sd = sds[0][0]
    lora_a_keys = sorted(k for k in first_sd.keys() if k.endswith(".lora_A.weight"))
    if not lora_a_keys:
        raise CorpusError("E_INIT_BLEND_EMPTY", "Source adapter safetensors contained zero lora_A keys")

    out_sd: dict[str, Any] = {}
    for ka in lora_a_keys:
        kb = ka[: -len(".lora_A.weight")] + ".lora_B.weight"
        if not all(ka in sd and kb in sd for sd, _, _ in sds):
            raise CorpusError("E_INIT_BLEND_MISMATCH", f"Key {ka}/{kb} missing in one or more source adapters")
        if use_torch:
            pairs = [(sd[ka].float().cpu().numpy(), sd[kb].float().cpu().numpy(), w) for sd, w, _ in sds]
            a_proj, b_proj = svd_rank_r_blend_lora_matrices(pairs, rank=rank)
            out_sd[ka] = torch.from_numpy(a_proj).to(torch.bfloat16).contiguous()
            out_sd[kb] = torch.from_numpy(b_proj).to(torch.bfloat16).contiguous()
        else:
            pairs = [(sd[ka], sd[kb], w) for sd, w, _ in sds]
            a_proj, b_proj = svd_rank_r_blend_lora_matrices(pairs, rank=rank)
            out_sd[ka] = a_proj
            out_sd[kb] = b_proj

    out_dir.mkdir(parents=True, exist_ok=True)
    weights_path = out_dir / "adapter_model.safetensors"
    if use_torch:
        st_save_torch(out_sd, str(weights_path))
    else:
        st_save_np(out_sd, str(weights_path))

    first_cfg = Path(str(blend_specs[0]["path"])) / "adapter_config.json"
    cfg = json.loads(first_cfg.read_text(encoding="utf-8")) if first_cfg.is_file() else {"peft_type": "LORA", "r": rank, "lora_alpha": lora_alpha, "task_type": "CAUSAL_LM"}
    cfg["r"], cfg["lora_alpha"] = rank, lora_alpha
    cfg_path = out_dir / "adapter_config.json"
    _write_json(cfg_path, cfg)
    return {
        "out_dir": str(out_dir), "weights_path": str(weights_path),
        "weights_sha256": _sha256_bytes(weights_path.read_bytes()),
        "config_sha256": _sha256_bytes(cfg_path.read_bytes()),
        "tensor_count": len(out_sd), "dtype": "bfloat16" if use_torch else "float32",
    }


# Functional Core: Fixed-Point-Free Placebo Derangement & Replay Mixing
def build_placebo_derangement(rows: Sequence[Mapping[str, Any]], *, seed: int = 20270101) -> list[dict[str, Any]]:
    """Create a strictly fixed-point-free prompt/target derangement (`target[i] != orig[i]`)."""
    n = len(rows)
    if n < 2:
        raise CorpusError("E_PLACEBO_TOO_FEW_ROWS", f"Need >= 2 verified rows to build a fixed-point-free placebo derangement (got {n})")
    rng = random.Random(seed)
    indices = list(range(n))
    for i in range(n - 1, 0, -1):
        j = rng.randrange(0, i)
        indices[i], indices[j] = indices[j], indices[i]

    deranged: list[dict[str, Any]] = []
    for i, src_row in enumerate(rows):
        tgt_idx = indices[i]
        if str(rows[tgt_idx].get("completion", "")) == str(src_row.get("completion", "")):
            found_alt = False
            for step in range(1, n):
                cand_idx = (tgt_idx + step) % n
                if cand_idx != i and str(rows[cand_idx].get("completion", "")) != str(src_row.get("completion", "")):
                    tgt_idx = cand_idx
                    found_alt = True
                    break
            if not found_alt:
                raise CorpusError("E_PLACEBO_DEGENERATE_TARGETS", f"Cannot build fixed-point-free derangement when all targets equal row {i}")
        rec = dict(src_row)
        rec["completion"] = str(rows[tgt_idx]["completion"])
        rec["placebo_source_task_id"] = str(rows[tgt_idx]["task_id"])
        rec["is_placebo"] = True
        rec["placebo_deranged"] = True
        deranged.append(rec)

    if not verify_fixed_point_free_derangement(rows, deranged):
        raise CorpusError("E_PLACEBO_DERANGEMENT_INVALID", "Derangement failed fixed-point-free check")
    return deranged


def verify_fixed_point_free_derangement(
    original: Sequence[Mapping[str, Any]],
    deranged: Sequence[Mapping[str, Any]],
) -> bool:
    """Verify `len(original) == len(deranged)` and zero index `i` retains its original target."""
    if len(original) != len(deranged) or len(original) < 2:
        return False
    for orig, der in zip(original, deranged):
        if str(orig.get("prompt", "")) != str(der.get("prompt", "")):
            return False
        if str(orig.get("completion", "")) == str(der.get("completion", "")):
            return False
        if str(der.get("placebo_source_task_id", "")) == str(orig.get("task_id", "")):
            return False
    return True


RETENTION_SYSTEM_PROMPT = "Answer accurately and concisely. Follow the requested output format exactly."

V58_DEV_NOBLE_FILES: tuple[str, ...] = (
    "sft_verified_g1.jsonl",
    "in_domain_replay_g1.jsonl",
    "sft_verified_g2.jsonl",
    "in_domain_replay_g2.jsonl",
)


def build_oof36_chat_replay_rows() -> list[dict[str, Any]]:
    """Build `OOF_36` chat replay SFT rows and verify 0% overlap with `HELD_OUT_RETENTION_24`."""
    import edit_curriculum as ec
    import held_out_retention as hor
    import parity_arena_gen as pag

    anchors = ec.build_chat_anchors_36()
    ret24_prompts = {pag.normalize_prompt_hash(t.prompt) for t in hor.build_held_out_retention_24()}
    rows: list[dict[str, Any]] = []
    for item in anchors:
        prompt = str(item["prompt"])
        if pag.normalize_prompt_hash(prompt) in ret24_prompts:
            raise CorpusError("E_OOF36_RETENTION_OVERLAP", f"OOF_36 prompt {item['id']} overlaps HELD_OUT_RETENTION_24")
        expected = item.get("expected_answers") or item.get("expected") or []
        ans = str(expected[0]) if isinstance(expected, list) and expected else str(expected)
        ans = ans.strip()
        if not ans:
            raise CorpusError("E_OOF36_EMPTY_ANSWER", f"OOF_36 anchor {item['id']} has empty expected_answers")
        rows.append({
            "task_id": str(item["id"]), "domain": "oof_36_chat_replay",
            "system_prompt": RETENTION_SYSTEM_PROMPT, "prompt": prompt,
            "completion": ans, "source": "oof_36_chat_replay", "teacher_calls": 0,
        })
    return rows


def build_v58_dev_noble_replay_rows(
    *, exclude_ids: Sequence[str] | set[str] = (), exclude_hashes: Sequence[str] | set[str] = (),
) -> list[dict[str, Any]]:
    """Build verified `v58` DEV Noble-Rust replay rows (0% overlap with `v58_anchors_16` & all EVAL/VAL pools)."""
    import noble_v3_tasks as nvt
    import parity_arena_gen as pag

    v58_dir = _REPO_ROOT / "data" / "evidence" / "nemotron_noblev3_rsi_v58"
    anc_dir = _REPO_ROOT / "data" / "evidence" / "open_ended_rsi_v58" / "anchors"

    forbidden_ids: set[str] = {str(x) for x in exclude_ids if x}
    forbidden_hashes: set[str] = {str(x) for x in exclude_hashes if x}
    for guard_path in (
        anc_dir / "anchor_gen1_tier1.jsonl",
        anc_dir / "anchor_gen2_tier2.jsonl",
        v58_dir / "eval_confirm_manifest.jsonl",
    ):
        if guard_path.is_file():
            for line in guard_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                item = json.loads(line)
                if item.get("task_id"):
                    forbidden_ids.add(str(item["task_id"]))
                if item.get("prompt"):
                    forbidden_hashes.add(pag.normalize_prompt_hash(str(item["prompt"])))

    by_family: dict[str, list[dict[str, Any]]] = {}
    seen_ids: set[str] = set()
    seen_hashes: set[str] = set()

    for fname in V58_DEV_NOBLE_FILES:
        p = v58_dir / fname
        if not p.is_file():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            tid = str(item.get("task_id", "")).strip()
            prompt = str(item.get("prompt", "")).strip()
            comp = str(item.get("completion", "")).strip()
            if not tid or not prompt or not comp:
                continue
            if int(item.get("teacher_calls", 0)) != 0:
                raise CorpusError("E_V58_REPLAY_TEACHER_LEAK", f"v58 DEV replay row {tid} in {fname} has non-zero teacher_calls={item.get('teacher_calls')}")
            phash = pag.normalize_prompt_hash(prompt)
            if tid in forbidden_ids or phash in forbidden_hashes:
                raise CorpusError("E_V58_REPLAY_ANCHOR_OVERLAP", f"v58 DEV replay row {tid} in {fname} overlaps excluded anchors/eval pool")
            if tid in seen_ids or phash in seen_hashes:
                continue
            seen_ids.add(tid)
            seen_hashes.add(phash)
            fam = str(item.get("family", "noble_v58"))
            by_family.setdefault(fam, []).append({
                "task_id": tid, "domain": "v58_dev_noble_replay", "family": fam,
                "system_prompt": nvt.NOBLE_V3_SYSTEM_PROMPT, "prompt": prompt,
                "completion": comp, "source": "b_prev_in_domain_replay", "teacher_calls": 0,
            })

    # Round-robin interleave across families so both Tier-1 and Tier-2 families are balanced in any slice
    interleaved: list[dict[str, Any]] = []
    fam_keys = sorted(by_family.keys())
    idx = 0
    while True:
        added = False
        for fk in fam_keys:
            bucket = by_family[fk]
            if idx < len(bucket):
                interleaved.append(bucket[idx])
                added = True
        if not added:
            break
        idx += 1
    return interleaved


def build_v58_anchor_replay_rows() -> list[dict[str, Any]]:
    """Backward-compatible alias delegating strictly to 0%-overlap `build_v58_dev_noble_replay_rows`."""
    return build_v58_dev_noble_replay_rows()


def mix_replay_corpus(
    verified_dev_rows: Sequence[Mapping[str, Any]],
    *,
    b_prev_replay_rows: Sequence[Mapping[str, Any]],
    oof36_rows: Sequence[Mapping[str, Any]],
    in_domain_ratio: float = 0.30,
    oof_chat_ratio: float = 0.15,
    seed: int = 20270101,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Mix `30%` `B_{k-1}` in-domain replay + `15%` `OOF_36` chat replay proportional to verified DEV size."""
    n_dev = len(verified_dev_rows)
    if n_dev == 0:
        raise CorpusError("E_NO_VERIFIED_DEV_SAMPLES", "Zero verified DEV samples available to build replay mix")

    target_in_dom = max(1, int(math.ceil(n_dev * in_domain_ratio)))
    target_oof = max(1, int(math.ceil(n_dev * oof_chat_ratio)))

    rng = random.Random(seed)
    in_dom_pool = list(b_prev_replay_rows) if b_prev_replay_rows else [dict(r, source="b_prev_in_domain_replay") for r in verified_dev_rows]
    oof_pool = list(oof36_rows)

    selected_in_dom = [dict(in_dom_pool[i % len(in_dom_pool)]) for i in range(target_in_dom)]
    selected_oof = [dict(oof_pool[i % len(oof_pool)]) for i in range(target_oof)]

    combined = selected_in_dom + selected_oof
    rng.shuffle(combined)
    stats = {
        "n_dev_verified": n_dev,
        "n_in_domain_replay": len(selected_in_dom),
        "n_oof36_chat_replay": len(selected_oof),
        "in_domain_ratio_actual": round(len(selected_in_dom) / float(n_dev), 4),
        "oof36_ratio_actual": round(len(selected_oof) / float(n_dev), 4),
        "total_replay_rows": len(combined),
    }
    return combined, stats


def enforce_regime_policy(
    *,
    regime: BootstrapRegime,
    wave: int,
    teacher_calls: int,
    candidate_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Fail-closed enforcement of `AGENTS.md §1` regime & target provenance separation."""
    row_teacher_calls = sum(int(r.get("teacher_calls", 0)) for r in candidate_rows)
    has_teacher_source = any(
        str(r.get("source", "")).strip().lower() in ("gemini_neon", "neon", "neon_repair", "teacher")
        for r in candidate_rows
    )
    total_teacher_calls = max(int(teacher_calls), row_teacher_calls)

    match regime:
        case BootstrapRegime.SLEEP_CONSOLIDATION:
            if total_teacher_calls != 0 or has_teacher_source:
                raise CorpusError("E_TEACHER_CALLS_FORBIDDEN", f"regime=sleep_consolidation requires teacher_calls==0 and zero teacher sources (got teacher_calls={total_teacher_calls}, has_teacher_source={has_teacher_source})")
            return {"regime": regime.value, "is_rsi_claim_eligible": True, "bootstrap_teacher": None, "teacher_calls": 0}
        case BootstrapRegime.TEACHER_BOOTSTRAP_DISTILLATION:
            if wave in (1, 2) and total_teacher_calls <= 0:
                raise CorpusError("E_TEACHER_CALLS_REQUIRED_FOR_DISTILL", f"Wave {wave} teacher_bootstrap_distillation must log explicit teacher_calls > 0")
            return {"regime": regime.value, "is_rsi_claim_eligible": False, "bootstrap_teacher": "gemini_neon", "teacher_calls": total_teacher_calls}


def _validate_last_sixth_lr_scale(scale: float) -> float:
    val = float(scale)
    if val <= 0.0 or val > 1.0:
        raise CorpusError("E_LAST_SIXTH_LR_BOUNDS", f"last_sixth_lr_scale must be in (0, 1], got {val}")
    return val


def build_single_load_trainer_manifest(
    *,
    wave: int,
    regime_meta: Mapping[str, Any],
    base_model_dir: str,
    out_dir: Path,
    sft_bk_path: Path,
    replay_bk_path: Path,
    sft_placebo_path: Path,
    replay_placebo_path: Path,
    init_adapter_dir: str = "",
    init_adapter_blend: Sequence[Mapping[str, Any]] | None = None,
    remote_work_dir: str = "",
    candidate_arm: str = "",
    placebo_arm: str = "",
    max_steps: int = 68,
    replay_every_n_steps: int = 2,
    last_sixth_lr_scale: float = 1.0,
    seed: int = 20270101,
) -> dict[str, Any]:
    """Build single-load multi-job `routed_skill_trainer.py` manifest for `job_bk` + `job_placebo_bk`."""
    import parity_arena_gen as pag

    l6_scale = _validate_last_sixth_lr_scale(last_sixth_lr_scale)
    req_steps = int(max_steps)
    if req_steps < 0:
        raise CorpusError("E_INVALID_MAX_STEPS", f"max_steps must be >= 0 (got {max_steps})")
    if req_steps == 0 and not str(init_adapter_dir or "").strip():
        raise CorpusError("E_ZERO_STEPS_REQUIRES_INIT_ADAPTER", "max_steps == 0 requires init_adapter_dir")
    adapter_bk = str(candidate_arm).strip() or f"B{wave}"
    adapter_placebo = str(placebo_arm).strip() or f"placebo_B{wave}"
    rdir = remote_work_dir.rstrip("/")
    out_adapters = out_dir / "adapters"
    _eff = lambda p: f"{rdir}/{p.name}" if rdir else str(p)
    _eff_ad = lambda nm: f"{rdir}/adapters/{nm}" if rdir else str(out_adapters / nm)
    eff_out_receipt = f"{rdir}/trainer_receipt_w{wave}.json" if rdir else str(out_dir / f"trainer_receipt_w{wave}.json")

    common_init: dict[str, Any] = {}
    if init_adapter_dir:
        common_init["init_adapter_dir"] = init_adapter_dir
    elif init_adapter_blend:
        common_init["init_adapter_blend"] = [{"path": str(sp["path"]), "weight": float(sp["weight"])} for sp in init_adapter_blend]

    job_bk = {
        "job_id": f"job_{adapter_bk.lower()}", "adapter_name": adapter_bk,
        "out_adapter_dir": _eff_ad(adapter_bk), "sft_jsonl": _eff(sft_bk_path), "replay_jsonl": _eff(replay_bk_path),
        "max_steps": int(max_steps), "replay_every_n_steps": int(replay_every_n_steps),
        "learning_rate": 1.5e-4, "last_sixth_lr_scale": l6_scale,
        "seed": int(seed + wave * 101), "placebo_shuffled": False, "promotable": True, **common_init,
    }
    job_placebo = {
        "job_id": f"job_{adapter_placebo.lower()}", "adapter_name": adapter_placebo,
        "out_adapter_dir": _eff_ad(adapter_placebo), "sft_jsonl": _eff(sft_placebo_path), "replay_jsonl": _eff(replay_placebo_path),
        "max_steps": int(max_steps), "replay_every_n_steps": int(replay_every_n_steps),
        "learning_rate": 1.5e-4, "seed": int(seed + wave * 101 + 7),
        "placebo_shuffled": True, "promotable": False, **common_init,
    }
    return {
        "schema": SCHEMA_TRAINER_MANIFEST, "wave": int(wave),
        "regime": str(regime_meta["regime"]), "is_rsi_claim_eligible": bool(regime_meta["is_rsi_claim_eligible"]),
        "bootstrap_teacher": regime_meta["bootstrap_teacher"], "teacher_calls": int(regime_meta["teacher_calls"]),
        "single_load_multi_job": True, "model_arch": MODEL_ARCH_NEMOTRON,
        "base_model_dir": str(base_model_dir), "out_receipt": eff_out_receipt,
        "use_chat_template": True, "system_prompt": pag.ARENA_SYSTEM_PROMPT,
        "lora_rank": 16, "lora_alpha": 32.0, "kl_beta": 0.03, "kl_anchor_init_adapter": True,
        "fail_on_truncate": True, "max_seq_len": 4096, "grad_accum": 2, "max_epochs": 2.5,
        "learning_rate": 1.5e-4, "enable_logit_margin_probe": True,
        "weight_surgery_sweep": True, "surgery_include_extrapolation": False, "jobs": [job_bk, job_placebo],
    }


def build_routed_specialist_trainer_manifest(
    *,
    wave: int,
    regime_meta: Mapping[str, Any],
    base_model_dir: str,
    out_dir: Path,
    slot_files: Mapping[str, Mapping[str, Path]],
    candidate_adapters: Mapping[str, str],
    placebo_adapters: Mapping[str, str],
    parent_slot_init_adapters: Mapping[str, str] | None = None,
    remote_work_dir: str = "",
    slot_steps: Mapping[str, int] | None = None,
    replay_every_n_steps: int = 4,
    orpo_lambda: float = 0.10,
    orpo_beta: float = 0.10,
    last_sixth_lr_scale: float = 1.0,
    seed: int = 20270101,
    slots: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Build single-load routed-specialist manifest (`nemotron_moe_full_mamba_shared`, r=32, 93 modules)."""
    import parity_arena_gen as pag

    l6_scale = _validate_last_sixth_lr_scale(last_sixth_lr_scale)
    active_slots = tuple(slots) if slots else ROUTED_SPECIALIST_SLOTS
    has_parent_init = bool(parent_slot_init_adapters)
    init_by_slot: dict[str, str] = {}
    if has_parent_init and parent_slot_init_adapters is not None:
        for slot in active_slots:
            val = str(parent_slot_init_adapters.get(slot) or (parent_slot_init_adapters.get("pyfix_sys") if slot in ("pyfix", "sysmeta") else "") or "").strip()
            if not val:
                raise CorpusError("E_PARENT_INIT_ADAPTER_MISSING", f"Missing parent init_adapter_dir for slot={slot!r}")
            init_by_slot[slot] = val
    steps_map = dict(ROUTED_SPECIALIST_DEFAULT_STEPS)
    if slot_steps:
        for k, v in slot_steps.items():
            iv = int(v)
            if iv < 0:
                raise CorpusError("E_INVALID_SLOT_STEPS", f"slot_steps[{k!r}] must be >= 0 (got {v})")
            if iv == 0 and not init_by_slot.get(str(k)):
                raise CorpusError("E_ZERO_STEPS_REQUIRES_INIT_ADAPTER", f"slot_steps[{k!r}] == 0 requires warm-start init_adapter_dir")
            steps_map[str(k)] = iv

    rdir = remote_work_dir.rstrip("/")
    eff_out_receipt = f"{rdir}/trainer_receipt_w{wave}.json" if rdir else str(out_dir / f"trainer_receipt_w{wave}.json")
    out_adapters = out_dir / "adapters"
    _eff = lambda p: f"{rdir}/{p.name}" if rdir else str(p)
    _eff_ad = lambda nm: f"{rdir}/adapters/{nm}" if rdir else str(out_adapters / nm)

    jobs: list[dict[str, Any]] = []
    for idx, slot in enumerate(active_slots):
        sf = slot_files[slot]
        c_name, p_name, st = str(candidate_adapters[slot]), str(placebo_adapters[slot]), int(steps_map[slot])
        slot_init = {"init_adapter_dir": init_by_slot[slot]} if has_parent_init else {}
        jobs.append({
            "job_id": f"job_{c_name.lower()}", "adapter_name": c_name, "specialist_slot": slot,
            "out_adapter_dir": _eff_ad(c_name), "sft_jsonl": _eff(sf["sft_bk"]), "replay_jsonl": _eff(sf["replay_bk"]),
            "max_steps": st, "replay_every_n_steps": int(replay_every_n_steps),
            "learning_rate": 2.0e-4, "last_sixth_lr_scale": l6_scale,
            "seed": int(seed + wave * 101 + idx * 17), "placebo_shuffled": False, "promotable": True, **slot_init,
        })
        jobs.append({
            "job_id": f"job_{p_name.lower()}", "adapter_name": p_name, "specialist_slot": slot,
            "out_adapter_dir": _eff_ad(p_name), "sft_jsonl": _eff(sf["sft_placebo"]), "replay_jsonl": _eff(sf["replay_placebo"]),
            "max_steps": st, "replay_every_n_steps": int(replay_every_n_steps),
            "learning_rate": 2.0e-4, "seed": int(seed + wave * 101 + idx * 17 + 7),
            "placebo_shuffled": True, "promotable": False, **slot_init,
        })
    return {
        "schema": SCHEMA_TRAINER_MANIFEST, "wave": int(wave), "routed_specialists": True,
        "regime": str(regime_meta["regime"]), "is_rsi_claim_eligible": bool(regime_meta["is_rsi_claim_eligible"]),
        "bootstrap_teacher": regime_meta["bootstrap_teacher"], "teacher_calls": int(regime_meta["teacher_calls"]),
        "single_load_multi_job": True, "model_arch": MODEL_ARCH_NEMOTRON_FULL,
        "base_model_dir": str(base_model_dir), "out_receipt": eff_out_receipt,
        "use_chat_template": True, "system_prompt": pag.ARENA_SYSTEM_PROMPT,
        "lora_rank": 32, "lora_alpha": 64.0, "kl_beta": 0.03, "kl_anchor_init_adapter": has_parent_init,
        "orpo_lambda": float(orpo_lambda), "orpo_beta": float(orpo_beta), "orpo_fast_2pass": True,
        "fail_on_truncate": True, "max_seq_len": 4096, "grad_accum": 2, "max_epochs": 2.5,
        "learning_rate": 2.0e-4, "enable_logit_margin_probe": True, "weight_surgery_sweep": True,
        "surgery_include_extrapolation": False, "probe_batch_size": 4, "probe_max_pairs": 4, "jobs": jobs,
    }


def _attach_b0_orpo_negatives(
    verified_rows: list[dict[str, Any]],
    b0_rollouts_path: Path,
    *,
    excluded_ids: set[str],
) -> dict[str, int]:
    """Attach failed `B0` DEV rollouts (`teacher_calls == 0`) as `orpo_rejected` on verified DEV rows."""
    if not b0_rollouts_path.is_file():
        return {"loaded": 0, "attached": 0}
    neg_by_tid: dict[str, str] = {}
    loaded = 0
    for row in _load_jsonl(b0_rollouts_path):
        loaded += 1
        tid = str(row.get("task_id", "")).strip()
        if not tid or tid in excluded_ids:
            continue
        pid = str(row.get("pool_id", "")).strip()
        if pid and not pid.startswith("DEV_"):
            raise CorpusError("E_ORPO_NEGATIVE_NON_DEV", f"B0 ORPO negative rollout {tid} came from non-DEV pool {pid!r}")
        if int(row.get("teacher_calls", 0)) != 0:
            raise CorpusError("E_ORPO_NEGATIVE_TEACHER_LEAK", f"B0 DEV negative rollout {tid} must have teacher_calls==0")
        if bool(row.get("passed", False)) or bool(row.get("truncated", False)):
            continue
        c_tok = int(row.get("completion_tokens", 0) or 0)
        if c_tok <= 0 or c_tok > 1280:
            continue
        comp = str(row.get("completion") or "").strip()
        if comp and len(comp) <= 5000:
            neg_by_tid[tid] = comp
    attached = 0
    for rec in verified_rows:
        tid = str(rec["task_id"])
        rej = neg_by_tid.get(tid, "")
        if rej and rej.strip() != str(rec.get("completion", "")).strip() and (len(str(rec.get("prompt", ""))) + len(rej)) <= 9000:
            rec["orpo_rejected"] = rej
            attached += 1
    return {"loaded": loaded, "attached": attached}


def _is_self_win_row(row: Mapping[str, Any]) -> bool:
    src = str(row.get("source", "")).strip()
    return bool(row.get("is_self_win")) or src in ("b1_self_win", "self_play_verified", "self_win_parent") or src.endswith("_self_win")


def _load_and_validate_self_win_rows(
    self_wins_path: Path,
    *,
    dev_by_id: Mapping[str, Mapping[str, Any]],
    excluded_ids: set[str],
    excluded_hashes: set[str],
    excluded_syms: set[str],
) -> list[dict[str, Any]]:
    """Load verified `teacher_calls=0` self-win trajectories with fail-closed 0% VAL/LOCKBOX overlap."""
    import parity_arena_gen as pag

    if not self_wins_path.is_file():
        raise CorpusError("E_SELF_WINS_MISSING", f"Missing --self-wins-jsonl file: {self_wins_path}")
    out: list[dict[str, Any]] = []
    for row in _load_jsonl(self_wins_path):
        if "passed" in row and not bool(row.get("passed")):
            continue
        tid = str(row.get("task_id", "")).strip()
        if int(row.get("teacher_calls", 0)) != 0:
            raise CorpusError("E_SELF_WIN_TEACHER_LEAK", f"Self-win row {tid} has teacher_calls={row.get('teacher_calls')}")
        src_raw = str(row.get("source", "")).strip()
        if src_raw.lower() in ("gemini_neon", "neon", "neon_repair", "teacher"):
            raise CorpusError("E_SELF_WIN_TEACHER_LEAK", f"Self-win row {tid} has teacher source={src_raw!r}")
        pid = str(row.get("pool_id", "")).strip()
        if pid and not pid.startswith("DEV_"):
            raise CorpusError("E_SELF_WIN_EVAL_OVERLAP", f"Self-win row {tid} came from non-DEV pool {pid!r}")
        ref = dev_by_id.get(tid) or row
        raw_prompt = str(ref.get("prompt", ""))
        phash = str(ref.get("normalized_prompt_sha256") or (pag.normalize_prompt_hash(raw_prompt) if raw_prompt else ""))
        syms = [str(s) for s in (ref.get("symbols") or [ref.get("symbol_name", "")]) if s]
        if tid in excluded_ids or (phash and phash in excluded_hashes) or any(s in excluded_syms for s in syms):
            raise CorpusError("E_SELF_WIN_EVAL_OVERLAP", f"Self-win row {tid} overlaps excluded VAL/LOCKBOX pool")
        rec = dict(row)
        rec["teacher_calls"] = 0
        rec["source"] = src_raw if (src_raw in ("b1_self_win", "self_play_verified", "self_win_parent") or src_raw.endswith("_self_win")) else "self_play_verified"
        rec["is_self_win"] = True
        out.append(rec)
    return out


# CLI Subcommands
def cmd_materialize_b0_blend(args: argparse.Namespace) -> int:
    champion_path = Path(args.champion_state)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = build_b0_blend_specs(champion_path, remote_home_override=args.remote_home)

    if args.execute_blend:
        materialized = execute_b0_blend_on_disk(
            manifest["blend_specs"],
            out_dir,
            rank=int(manifest["lora_rank"]),
            lora_alpha=float(manifest["lora_alpha"]),
        )
        if not materialized.get("weights_sha256") or len(str(materialized["weights_sha256"])) != 64:
            raise CorpusError("E_B0_BLEND_SHA_EMPTY", "Materialized adapter_model.safetensors SHA-256 is empty")
        manifest["materialized"] = materialized
        manifest["materialized_sha256"] = materialized["weights_sha256"]
    else:
        manifest["materialized"] = None
        manifest["materialized_sha256"] = manifest["blend_spec_sha256"]

    manifest["passed"] = True
    out_manifest = out_dir / "b0_manifest.json"
    _write_json(out_manifest, manifest)
    print(json.dumps(manifest, sort_keys=True))
    return 0


def cmd_verify_dev_corpus(args: argparse.Namespace) -> int:
    import parity_arena_gen as pag

    regime = BootstrapRegime(args.regime)
    mode = pag.EvalMode(args.mode)
    wave = int(args.wave)
    dev_pool_path = Path(args.dev_pool)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dev_tasks = _load_jsonl(dev_pool_path)
    dev_by_id = {str(t["task_id"]): t for t in dev_tasks}

    # Load excluded VAL / LOCKBOX pools for strict 0% overlap guard
    excluded_ids: set[str] = set()
    excluded_hashes: set[str] = set()
    excluded_syms: set[str] = set()
    ex_files = [
        p for p in (sorted(Path(args.exclude_pools_dir).glob("*.jsonl")) if args.exclude_pools_dir else [])
        if p.resolve() != dev_pool_path.resolve() and (not p.stem.startswith("DEV_") or "HOLD" in p.stem.upper())
    ]
    if (dev_pool_path.parent / "dev_hold.jsonl").is_file() and (dev_pool_path.parent / "dev_hold.jsonl").resolve() != dev_pool_path.resolve():
        ex_files.append(dev_pool_path.parent / "dev_hold.jsonl")
    for p in ex_files:
        for row in _load_jsonl(p):
            excluded_ids.add(str(row.get("task_id", "")))
            excluded_hashes.add(str(row.get("normalized_prompt_sha256") or pag.normalize_prompt_hash(str(row.get("prompt", "")))))
            excluded_syms.update(str(s) for s in (row.get("symbols") or [row.get("symbol_name", "")]) if s)

    self_win_rows: list[dict[str, Any]] = []
    if getattr(args, "self_wins_jsonl", ""):
        self_win_rows = _load_and_validate_self_win_rows(
            Path(args.self_wins_jsonl),
            dev_by_id=dev_by_id,
            excluded_ids=excluded_ids,
            excluded_hashes=excluded_hashes,
            excluded_syms=excluded_syms,
        )

    # Load candidate completions (or generate deterministic cpu_smoke DEV completions if omitted in cpu_smoke)
    if args.candidates and Path(args.candidates).is_file():
        cand_rows = _load_jsonl(Path(args.candidates))
    elif self_win_rows:
        cand_rows = []
    elif mode is pag.EvalMode.CPU_SMOKE:
        cand_rows = []
        for dom in pag.ArenaDomain:
            dom_tasks = [t for t in dev_tasks if t["domain"] == dom.value][:3]
            for idx, t in enumerate(dom_tasks):
                ref = pag.build_reference_solution(t)
                fence = "nssa" if dom is pag.ArenaDomain.LATEST_NOBLE_NSSA_KERNELS else "python"
                src = "b1_self_win" if (wave == 2 and idx % 2 == 0) else ("self_play_verified" if regime is BootstrapRegime.SLEEP_CONSOLIDATION else "gemini_neon")
                cand_rows.append({
                    "task_id": t["task_id"], "domain": t["domain"], "prompt": t["prompt"],
                    "completion": f"```{fence}\n{ref}\n```", "completion_tokens": 180,
                    "max_tokens": int(args.max_tokens), "finish_reason": "stop",
                    "source": src, "teacher_calls": 0 if src in ("b1_self_win", "self_play_verified") else 1,
                })
    else:
        raise CorpusError("E_CANDIDATES_MISSING", "--candidates jsonl is required in spark_gpu mode")

    all_cands = list(self_win_rows) + list(cand_rows)
    row_tcalls = sum(int(r.get("teacher_calls", 0)) for r in all_cands)
    has_teacher_src = any(str(r.get("source", "")).strip().lower() in ("gemini_neon", "neon", "neon_repair", "teacher") for r in all_cands)
    eff_regime = BootstrapRegime.SLEEP_CONSOLIDATION if (self_win_rows and max(int(args.teacher_calls), row_tcalls) == 0 and not has_teacher_src) else regime
    regime_meta = enforce_regime_policy(regime=eff_regime, wave=wave, teacher_calls=int(args.teacher_calls), candidate_rows=all_cands)

    verified_rows: list[dict[str, Any]] = []
    verified_self_win_ids: set[str] = set()
    rejected_by_reason: dict[str, int] = {}
    rejected_detail_samples: list[dict[str, str]] = []

    def _reject(code: str, *, task_id: str = "", domain: str = "", detail: str = "") -> None:
        rejected_by_reason[code] = rejected_by_reason.get(code, 0) + 1
        if detail and len(rejected_detail_samples) < 5:
            rejected_detail_samples.append({"task_id": str(task_id), "domain": str(domain), "error_code": str(code), "detail": str(detail)[:240]})

    for row in all_cands:
        tid = str(row.get("task_id", ""))
        is_sw = _is_self_win_row(row)
        if not is_sw and tid in verified_self_win_ids:
            continue
        task = dev_by_id.get(tid)
        if task is None:
            _reject("E_UNKNOWN_DEV_TASK_ID")
            continue
        comp = str(row.get("completion") or "").strip()
        if not comp:
            _reject("E_EMPTY_SAMPLE")
            continue
        phash = str(task.get("normalized_prompt_sha256") or pag.normalize_prompt_hash(str(task["prompt"])))
        t_syms = [str(s) for s in (task.get("symbols") or [task.get("symbol_name", "")]) if s]
        if tid in excluded_ids or phash in excluded_hashes or any(s in excluded_syms for s in t_syms):
            _reject("E_EVAL_OVERLAP")
            continue
        if "completion_tokens" not in row or row.get("completion_tokens") is None:
            if mode is pag.EvalMode.SPARK_GPU:
                raise CorpusError("E_MISSING_COMPLETION_TOKENS", f"DEV candidate task_id={tid} omitted required `completion_tokens` in spark_gpu mode")
            _reject("E_MISSING_COMPLETION_TOKENS")
            continue
        c_tok, m_tok, f_reason = int(row["completion_tokens"]), int(row.get("max_tokens", args.max_tokens)), str(row.get("finish_reason", "stop"))
        if pag.is_raw_token_truncated(completion_tokens=c_tok, max_tokens=m_tok, finish_reason=f_reason):
            _reject("E_TRUNCATED_SAMPLE")
            continue
        ver = pag.verify_task_completion(task, comp, mode=mode, completion_tokens=c_tok, max_tokens=m_tok, finish_reason=f_reason)
        if not ver["passed"]:
            _reject(str(ver.get("error_code") or "E_VERIFIER_FAILED"), task_id=tid, domain=str(task["domain"]), detail=str(ver.get("detail") or ""))
            continue
        if is_sw:
            verified_self_win_ids.add(tid)
        verified_rows.append({
            "task_id": tid, "domain": str(task["domain"]), "system_prompt": pag.ARENA_SYSTEM_PROMPT,
            "prompt": str(task["prompt"]), "completion": comp, "source": str(row.get("source", "gemini_neon")),
            "teacher_calls": int(row.get("teacher_calls", 0)), "is_self_win": is_sw, "verified": True,
        })

    if len(verified_rows) < 2:
        raise CorpusError("E_INSUFFICIENT_VERIFIED_SAMPLES", f"Only {len(verified_rows)} verified DEV samples survived (need >= 2); rejected={rejected_by_reason}")

    # Mix 30% B_{k-1} in-domain DEV Noble-Rust replay (0% anchor/eval overlap) + 15% OOF_36 chat replay
    if args.b_prev_replay and Path(args.b_prev_replay).is_file():
        b_prev_rows = _load_jsonl(Path(args.b_prev_replay))
    else:
        b_prev_rows = build_v58_dev_noble_replay_rows(exclude_ids=excluded_ids, exclude_hashes=excluded_hashes)
        if not b_prev_rows:
            raise CorpusError("E_V58_REPLAY_EMPTY", "Zero verified v58 DEV Noble-Rust replay rows found in data/evidence/nemotron_noblev3_rsi_v58")
    oof36_rows = build_oof36_chat_replay_rows()

    orpo_stats = {"loaded": 0, "attached": 0}
    if getattr(args, "b0_dev_rollouts", "") and Path(args.b0_dev_rollouts).is_file():
        orpo_stats = _attach_b0_orpo_negatives(verified_rows, Path(args.b0_dev_rollouts), excluded_ids=excluded_ids)

    base_model_dir = str(args.base_model_dir or "").strip() or _default_base_model_dir()
    l6_scale = _validate_last_sixth_lr_scale(float(getattr(args, "last_sixth_lr_scale", 1.0)))
    self_wins = sum(1 for r in verified_rows if _is_self_win_row(r))

    if getattr(args, "routed_specialists", False):
        import domain_specialist_router as dsr

        split_pyfix_sys = bool(getattr(args, "split_pyfix_sys", False))
        active_slots = ROUTED_SPECIALIST_SLOTS_4 if split_pyfix_sys else ROUTED_SPECIALIST_SLOTS
        cand_prefix = str(args.candidate_arm or f"B{wave}").strip()
        pl_prefix = str(args.placebo_arm or f"placebo_B{wave}").strip()
        candidate_adapters = {slot: f"{cand_prefix}_{slot}" for slot in active_slots}
        placebo_adapters = {slot: f"{pl_prefix}_{slot}" for slot in active_slots}
        use_engrams = bool(getattr(args, "engram_ngrams", False))
        router_state = dsr.fit_domain_specialist_router(
            list(verified_rows) + list(b_prev_rows) + list(oof36_rows),
            candidate_adapters=candidate_adapters, placebo_adapters=placebo_adapters,
            frozen_adapter="B0_v58_blend", min_cv_accuracy=0.98, include_engram_ngrams=use_engrams,
            split_pyfix_sys=split_pyfix_sys,
        )
        router_state_path = out_dir / "router_state.json"
        dsr.save_router_state(router_state_path, router_state)

        slot_buckets: dict[str, list[dict[str, Any]]] = {s: [] for s in active_slots}
        for rec in verified_rows:
            slot = router_state["class_to_slot"].get(str(rec["domain"]), "")
            if slot in slot_buckets:
                slot_buckets[slot].append(rec)
        extra_triton_added = 0
        if extra_tr := str(getattr(args, "extra_triton_sft_jsonl", "") or "").strip():
            ep = Path(extra_tr)
            if not ep.is_file():
                raise CorpusError("E_EXTRA_TRITON_MISSING", f"Missing --extra-triton-sft-jsonl: {ep}")
            seen_tr = {str(r.get("task_id", "")) for r in slot_buckets["triton"]}
            for row in _load_jsonl(ep):
                if str(row.get("domain", "")).strip() != "triton_blackwell_kernels":
                    raise CorpusError("E_EXTRA_TRITON_DOMAIN", f"Expected triton_blackwell_kernels, got {row.get('domain')!r}")
                tid, pr, cp = str(row.get("task_id", "")).strip(), str(row.get("prompt", "")).strip(), str(row.get("completion", "")).strip()
                ph = str(row.get("normalized_prompt_sha256") or (pag.normalize_prompt_hash(pr) if pr else ""))
                syms = [str(s) for s in (row.get("symbols") or [row.get("symbol_name", "")]) if s]
                if tid in excluded_ids or (ph and ph in excluded_hashes) or any(s in excluded_syms for s in syms):
                    raise CorpusError("E_EXTRA_TRITON_EVAL_OVERLAP", f"Extra Triton row {tid} overlaps excluded pool")
                if eff_regime is BootstrapRegime.SLEEP_CONSOLIDATION and (int(row.get("teacher_calls", 0)) != 0 or str(row.get("source", "")).strip().lower() in ("gemini_neon", "neon", "neon_repair", "teacher")):
                    raise CorpusError("E_TEACHER_CALLS_FORBIDDEN", f"Extra Triton row {tid} has teacher provenance under sleep_consolidation")
                if tid and pr and cp and tid not in seen_tr:
                    seen_tr.add(tid)
                    slot_buckets["triton"].append(dict(row))
                    extra_triton_added += 1

        slot_files: dict[str, dict[str, Path]] = {}
        slot_counts: dict[str, dict[str, int]] = {}
        for idx, slot in enumerate(active_slots):
            bucket = slot_buckets[slot]
            if len(bucket) < 2:
                raise CorpusError("E_SPECIALIST_BUCKET_TOO_SMALL", f"Routed specialist slot={slot!r} has only {len(bucket)} verified DEV rows (need >= 2)")
            n_oof = max(4, int(math.ceil(len(bucket) * 0.15)))
            rng_s = random.Random(20270101 + wave * 13 + idx * 29)
            rep_s: list[dict[str, Any]] = []
            seen_comp: set[str] = set()
            for off in range(len(oof36_rows)):
                cand_r = dict(oof36_rows[(off + idx * 7) % len(oof36_rows)])
                c_txt = str(cand_r.get("completion", "")).strip()
                if len(rep_s) < n_oof and (c_txt not in seen_comp or len(seen_comp) >= 2):
                    rep_s.append(cand_r)
                    seen_comp.add(c_txt)
                if len(rep_s) >= n_oof:
                    break
            rng_s.shuffle(rep_s)
            pl_sft = build_placebo_derangement(bucket, seed=20270101 + wave * 31 + idx * 19)
            pl_rep = build_placebo_derangement(rep_s, seed=20270101 + wave * 37 + idx * 23)
            f_sft, f_rep = out_dir / f"sft_b{wave}_{slot}.jsonl", out_dir / f"replay_b{wave}_{slot}.jsonl"
            f_pl_sft, f_pl_rep = out_dir / f"sft_placebo_b{wave}_{slot}.jsonl", out_dir / f"replay_placebo_b{wave}_{slot}.jsonl"
            for fp, rows_out in ((f_sft, bucket), (f_rep, rep_s), (f_pl_sft, pl_sft), (f_pl_rep, pl_rep)):
                _write_jsonl(fp, rows_out)
            slot_files[slot] = {"sft_bk": f_sft, "replay_bk": f_rep, "sft_placebo": f_pl_sft, "replay_placebo": f_pl_rep}
            slot_counts[slot] = {"n_pos": len(bucket), "n_replay": len(rep_s), "orpo_attached": sum(1 for r in bucket if r.get("orpo_rejected"))}

        parent_slot_init_adapters: dict[str, str] | None = None
        p_ad_dir = str(getattr(args, "parent_adapters_dir", "") or "").strip().rstrip("/")
        p_router_path = str(getattr(args, "parent_router_state", "") or "").strip()
        if p_router_path and not p_ad_dir:
            raise CorpusError("E_PARENT_ADAPTERS_DIR_REQUIRED", "--parent-router-state requires --parent-adapters-dir")
        if p_ad_dir:
            if p_router_path:
                p_cand = dsr.load_router_state(Path(p_router_path))["candidate_adapters"]
                parent_slot_init_adapters = {s: f"{p_ad_dir}/{str(v).strip()}" for s, v in p_cand.items() if s != "b0_frozen" and str(v).strip()}
            else:
                local_dir = Path(p_ad_dir)
                parent_slot_init_adapters = {}
                for s in active_slots:
                    fb = (s, "pyfix_sys") if s in ("pyfix", "sysmeta") else (s,)
                    found = next((fs for k in fb if (fs := sorted(d.name for d in local_dir.iterdir() if d.is_dir() and d.name.endswith(f"_{k}") and not d.name.startswith("placebo_")))), []) if local_dir.is_dir() else []
                    parent_slot_init_adapters[s] = f"{p_ad_dir}/{found[0] if len(found) == 1 else f'B{max(0, wave - 1)}_{s}'}"
        step_pairs = (("nssa", "steps_nssa"), ("triton", "steps_triton"), ("pyfix", "steps_pyfix"), ("sysmeta", "steps_sysmeta")) if split_pyfix_sys else (("nssa", "steps_nssa"), ("triton", "steps_triton"), ("pyfix_sys", "steps_pyfix"))
        slot_steps = {k: int(v) for k, a in step_pairs if (v := getattr(args, a, None)) is not None}
        trainer_manifest = build_routed_specialist_trainer_manifest(
            wave=wave, regime_meta=regime_meta, base_model_dir=base_model_dir, out_dir=out_dir,
            slot_files=slot_files, candidate_adapters=candidate_adapters, placebo_adapters=placebo_adapters,
            parent_slot_init_adapters=parent_slot_init_adapters,
            remote_work_dir=args.remote_work_dir, slot_steps=slot_steps or None,
            replay_every_n_steps=int(getattr(args, "routed_replay_every_n_steps", 4)),
            orpo_lambda=float(getattr(args, "orpo_lambda", 0.10)), last_sixth_lr_scale=l6_scale, slots=active_slots,
        )
        trainer_manifest_path = out_dir / f"trainer_manifest_w{wave}.json"
        _write_json(trainer_manifest_path, trainer_manifest)
        receipt = {
            "schema": SCHEMA_CORPUS_RECEIPT, "wave": wave, "routed_specialists": True, "split_pyfix_sys": split_pyfix_sys,
            "regime": regime_meta["regime"], "is_rsi_claim_eligible": regime_meta["is_rsi_claim_eligible"],
            "teacher_calls": regime_meta["teacher_calls"], "n_candidates": len(all_cands),
            "n_verified": len(verified_rows), "n_rejected": sum(rejected_by_reason.values()), "extra_triton_sft_added": extra_triton_added,
            "rejected_by_reason": rejected_by_reason, "rejected_detail_samples": rejected_detail_samples,
            "n_self_wins": self_wins, "self_win_fraction": round(self_wins / float(len(verified_rows)), 4),
            "last_sixth_lr_scale": l6_scale, "include_engram_ngrams": bool(router_state.get("include_engram_ngrams", use_engrams)),
            "kl_anchor_init_adapter": bool(trainer_manifest["kl_anchor_init_adapter"]),
            "parent_slot_init_adapters": parent_slot_init_adapters,
            "orpo_negative_stats": orpo_stats, "specialist_buckets": slot_counts,
            "router_state_path": str(router_state_path), "router_sha256": str(router_state["router_sha256"]),
            "router_dev_cv_accuracy": float(router_state["dev_cv_slot_accuracy"]),
            "placebo_derangement_verified": True, "trainer_manifest_path": str(trainer_manifest_path),
            "trainer_manifest_sha256": _sha256_json(trainer_manifest), "remote_work_dir": str(args.remote_work_dir or ""), "passed": True,
        }
        _write_json(out_dir / f"dev_corpus_receipt_w{wave}.json", receipt)
        print(json.dumps(receipt, sort_keys=True))
        return 0

    replay_rows, replay_stats = mix_replay_corpus(
        verified_rows, b_prev_replay_rows=b_prev_rows, oof36_rows=oof36_rows,
        in_domain_ratio=0.30, oof_chat_ratio=0.15, seed=20270101 + wave,
    )
    placebo_sft_rows = build_placebo_derangement(verified_rows, seed=20270101 + wave * 31)
    placebo_replay_rows = build_placebo_derangement(replay_rows, seed=20270101 + wave * 37) if len(replay_rows) >= 2 else list(replay_rows)
    sft_bk_path, replay_bk_path = out_dir / f"sft_b{wave}.jsonl", out_dir / f"replay_b{wave}.jsonl"
    sft_pl_path, replay_pl_path = out_dir / f"sft_placebo_b{wave}.jsonl", out_dir / f"replay_placebo_b{wave}.jsonl"
    for fp, rows_out in ((sft_bk_path, verified_rows), (replay_bk_path, replay_rows), (sft_pl_path, placebo_sft_rows), (replay_pl_path, placebo_replay_rows)):
        _write_jsonl(fp, rows_out)

    init_blend = None
    if not args.b_prev_adapter and args.b0_manifest and Path(args.b0_manifest).is_file():
        init_blend = json.loads(Path(args.b0_manifest).read_text(encoding="utf-8")).get("blend_specs")
    trainer_manifest = build_single_load_trainer_manifest(
        wave=wave, regime_meta=regime_meta, base_model_dir=base_model_dir, out_dir=out_dir,
        sft_bk_path=sft_bk_path, replay_bk_path=replay_bk_path, sft_placebo_path=sft_pl_path, replay_placebo_path=replay_pl_path,
        init_adapter_dir=args.b_prev_adapter, init_adapter_blend=init_blend, remote_work_dir=args.remote_work_dir,
        candidate_arm=args.candidate_arm, placebo_arm=args.placebo_arm, max_steps=int(args.max_steps),
        replay_every_n_steps=int(args.replay_every_n_steps), last_sixth_lr_scale=l6_scale,
    )
    trainer_manifest_path = out_dir / f"trainer_manifest_w{wave}.json"
    _write_json(trainer_manifest_path, trainer_manifest)
    receipt = {
        "schema": SCHEMA_CORPUS_RECEIPT, "wave": wave,
        "regime": regime_meta["regime"], "is_rsi_claim_eligible": regime_meta["is_rsi_claim_eligible"],
        "teacher_calls": regime_meta["teacher_calls"], "n_candidates": len(all_cands),
        "n_verified": len(verified_rows), "n_rejected": sum(rejected_by_reason.values()),
        "rejected_by_reason": rejected_by_reason, "rejected_detail_samples": rejected_detail_samples,
        "n_self_wins": self_wins, "self_win_fraction": round(self_wins / float(len(verified_rows)), 4),
        "last_sixth_lr_scale": l6_scale, "replay_stats": replay_stats, "placebo_derangement_verified": True,
        "trainer_manifest_path": str(trainer_manifest_path), "trainer_manifest_sha256": _sha256_json(trainer_manifest),
        "remote_work_dir": str(args.remote_work_dir or ""), "passed": True,
    }
    _write_json(out_dir / f"dev_corpus_receipt_w{wave}.json", receipt)
    print(json.dumps(receipt, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Regime-Separated Neon-to-Nemotron DEV Corpus & Trainer Manifest Builder")
    sub = p.add_subparsers(dest="cmd", required=True)

    b0 = sub.add_parser("materialize-b0-blend", help="Verify bootstrap_v58_g2 and build B0_v58_blend SVD rank-16 manifest")
    b0.add_argument("--champion-state", default=str(DEFAULT_CHAMPION_STATE_PATH))
    b0.add_argument("--out-dir", required=True)
    b0.add_argument("--remote-home", default="")
    b0.add_argument("--execute-blend", action="store_true", help="Run thin-QR+SVD blend over local safetensors")
    b0.set_defaults(func=cmd_materialize_b0_blend)

    vc = sub.add_parser("verify-dev-corpus", aliases=["build-dev-corpus"], help="Verify DEV completions, mix replay, and build single-load trainer manifest")
    vc.add_argument("--regime", choices=[r.value for r in BootstrapRegime], required=True)
    vc.add_argument("--wave", type=int, required=True)
    vc.add_argument("--dev-pool", required=True)
    vc.add_argument("--candidates", default="")
    vc.add_argument("--self-wins-jsonl", default="", help="Optional verified teacher_calls=0 self-win trajectories JSONL")
    vc.add_argument("--exclude-pools-dir", default="")
    vc.add_argument("--out-dir", required=True)
    vc.add_argument("--b-prev-adapter", default="")
    vc.add_argument("--b0-manifest", default="")
    vc.add_argument("--b-prev-replay", default="")
    vc.add_argument("--base-model-dir", default="")
    vc.add_argument("--remote-work-dir", default="", help="Spark 2 container working dir for trainer manifest paths")
    vc.add_argument("--candidate-arm", default="", help="Override candidate adapter name (default: B<wave>)")
    vc.add_argument("--placebo-arm", default="", help="Override placebo adapter name (default: placebo_B<wave>)")
    vc.add_argument("--mode", choices=["cpu_smoke", "spark_gpu"], default="cpu_smoke")
    vc.add_argument("--teacher-calls", type=int, default=0)
    vc.add_argument("--max-tokens", type=int, default=2560)
    vc.add_argument("--max-steps", type=int, default=68)
    vc.add_argument("--replay-every-n-steps", type=int, default=2)
    vc.add_argument("--routed-specialists", action="store_true", help="Build 6-job routed full-depth LoRA specialist manifest + prompt-only TF-IDF router")
    vc.add_argument("--b0-dev-rollouts", default="", help="Optional B0 DEV_W1 rollouts JSONL for verifier-feedback ORPO negatives")
    vc.add_argument("--routed-replay-every-n-steps", type=int, default=4)
    vc.add_argument("--orpo-lambda", type=float, default=0.10)
    vc.add_argument("--steps-nssa", type=int, default=None, help="Override nssa specialist max_steps (default: 16)")
    vc.add_argument("--steps-triton", type=int, default=None, help="Override triton specialist max_steps (default: 12)")
    vc.add_argument("--steps-pyfix", type=int, default=None, help="Override pyfix_sys (or pyfix in 4-slot) specialist max_steps (default: 14)")
    vc.add_argument("--steps-sysmeta", type=int, default=None, help="Override sysmeta specialist max_steps in --split-pyfix-sys mode (default: 14)")
    vc.add_argument("--split-pyfix-sys", action="store_true", default=False, help="Split pyfix_sys into dedicated pyfix + sysmeta specialists (4-slot)")
    vc.add_argument("--extra-triton-sft-jsonl", default="", help="Optional verified DEV Triton SFT JSONL to pool into triton specialist")
    vc.add_argument("--last-sixth-lr-scale", type=float, default=1.0, help="River-1 last-sixth LR scale in (0, 1] for non-placebo jobs")
    vc.add_argument("--engram-ngrams", action="store_true", default=False, help="Enable SplitMix64 Engram n-grams in domain specialist router")
    vc.add_argument("--parent-adapters-dir", default="", help="Promoted parent adapters dir for Gen-2 per-slot warm-start + KL anchoring")
    vc.add_argument("--parent-router-state", default="", help="Promoted parent router_state.json mapping slots to parent adapter names")
    vc.set_defaults(func=cmd_verify_dev_corpus)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except CorpusError as exc:
        print(json.dumps({"ok": False, "error_code": exc.code, "detail": exc.message}, sort_keys=True))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

"""Regime-Separated Neon-to-Nemotron DEV Corpus & Single-Load Trainer Manifest Builder.

Implements the preregistered Waves 1-3 corpus & adapter-blend contracts
(`docs/prereg/neon-bootstrap-nemotron-parity-v1.md §2-§3`):
  - Strict two-regime separation (`AGENTS.md §1`):
      * `teacher_bootstrap_distillation`: Explicitly opt-in for Waves 1-2 (`teacher_calls > 0`
        counted & logged in every manifest; `is_rsi_claim_eligible = false`).
      * `sleep_consolidation`: Enforces `teacher_calls == 0` FAIL-CLOSED (`E_TEACHER_CALLS_FORBIDDEN`)
        for Wave-3 autonomous RSI. NEVER modifies or weakens `repair_diff_distill.py`!
  - `materialize-b0-blend` (self-contained so it can run directly inside Spark 2 Docker):
      * Verifies genuine Gen-2 promoted champion `bootstrap_v58_g2`
        (`manifest_sha256: 907b7edeb7bb34b4435b883670c3bfbc32ec358d5ba3f9962647b525eacc87a7`),
      * Constructs equal-weight (`0.2`) SVD rank-16 blend of the 5 promoted PEFT adapters
        (`g1_c1`, `g1_c2`, `g1_c3`, `g2_c0`, `g2_c2`) matching
        `routed_skill_trainer.py:_load_blended_init_adapters`,
      * Writes SHA-256-verified `b0_manifest.json` (and `adapter_model.safetensors` +
        `adapter_config.json` when `--execute-blend` is passed).
  - `verify-dev-corpus`:
      * Verifies EVERY candidate DEV completion through `parity_arena_gen.verify_task_completion`,
        rejecting failed, truncated, missing-`completion_tokens` (in `spark_gpu`), empty, or
        VAL/LOCKBOX-overlapping items with exact stats,
      * Mixes in `30%` `B_{k-1}` in-domain replay + `15%` `OOF_36` chat replay (disjoint from
        `HELD_OUT_RETENTION_24`),
      * Builds a single-load multi-job `routed_skill_trainer.py` manifest (`model_arch =
        MODEL_ARCH_NEMOTRON = "nemotron_moe_surgical"`) containing BOTH `job_bk`
        (`kl_anchor_init_adapter=true`, `fail_on_truncate=true`, `max_seq_len=4096`,
        `lora_rank=16`, `lora_alpha=32.0`, `kl_beta=0.03`, `weight_surgery_sweep=true`,
        `enable_logit_margin_probe=true`) AND `job_placebo_bk` (strictly fixed-point-free
        prompt/target derangement!), rewriting container paths via `--remote-work-dir` when set.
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
ROUTED_SPECIALIST_DEFAULT_STEPS: dict[str, int] = {
    "nssa": 16,
    "triton": 12,
    "pyfix_sys": 14,
}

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


# ---------------------------------------------------------------------------
# Functional Core: B0 Equal-Weight SVD Rank-16 Adapter Blend
# ---------------------------------------------------------------------------


def build_b0_blend_specs(
    champion_state_path: Path = DEFAULT_CHAMPION_STATE_PATH,
    *,
    remote_home_override: str = "",
) -> dict[str, Any]:
    """Validate `bootstrap_v58_g2` champion_state.json and construct equal-weight (0.2) blend specs."""
    if not champion_state_path.is_file():
        raise CorpusError("E_CHAMPION_STATE_MISSING", f"Missing champion_state.json at {champion_state_path}")
    state = json.loads(champion_state_path.read_text(encoding="utf-8"))
    epoch_id = str(state.get("epoch_id", ""))
    if epoch_id != EXPECTED_V58_EPOCH_ID:
        raise CorpusError(
            "E_INVALID_WARMSTART_EPOCH",
            f"Refusing warm-start from epoch_id={epoch_id!r}; expected genuine promoted {EXPECTED_V58_EPOCH_ID!r}",
        )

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
            raise CorpusError(
                "E_V58_MANIFEST_SHA_MISMATCH",
                f"Adapter {nm} manifest_sha256={msha!r} != expected {EXPECTED_V58_MANIFEST_SHA256!r}",
            )
        rpath = str(entry.get("remote_path", ""))
        if eff_remote_home and "/nemotron-rsi-work/" in rpath:
            suffix = rpath.split("/nemotron-rsi-work/", 1)[1]
            rpath = f"{eff_remote_home.rstrip('/')}/nemotron-rsi-work/{suffix}"
        blend_specs.append(
            {
                "adapter_name": nm,
                "path": rpath,
                "weight": weight,
                "origin_generation": int(entry.get("origin_generation", 0)),
                "manifest_sha256": msha,
            }
        )

    return {
        "schema": SCHEMA_B0_MANIFEST,
        "adapter_name": "B0_v58_blend",
        "source_epoch_id": epoch_id,
        "source_manifest_sha256": EXPECTED_V58_MANIFEST_SHA256,
        "base_model_id": str(state.get("base_model_id", "nemotron-3.5-lightning-30b-a3b-bf16")),
        "blend_method": "thin_qr_svd_rank16",
        "lora_rank": 16,
        "lora_alpha": 32.0,
        "locked_upper_attention_layers": list(LOCKED_UPPER_ATTN_LAYERS),
        "locked_shared_moe_experts": list(LOCKED_SHARED_MOE_EXPERTS),
        "blend_specs": blend_specs,
        "weight_sum": round(sum(sp["weight"] for sp in blend_specs), 6),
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
    if first_cfg.is_file():
        cfg = json.loads(first_cfg.read_text(encoding="utf-8"))
    else:
        cfg = {
            "peft_type": "LORA",
            "r": rank,
            "lora_alpha": lora_alpha,
            "task_type": "CAUSAL_LM",
        }
    cfg["r"] = rank
    cfg["lora_alpha"] = lora_alpha
    cfg_path = out_dir / "adapter_config.json"
    _write_json(cfg_path, cfg)

    weights_sha = _sha256_bytes(weights_path.read_bytes())
    config_sha = _sha256_bytes(cfg_path.read_bytes())
    return {
        "out_dir": str(out_dir),
        "weights_path": str(weights_path),
        "weights_sha256": weights_sha,
        "config_sha256": config_sha,
        "tensor_count": len(out_sd),
        "dtype": "bfloat16" if use_torch else "float32",
    }


# ---------------------------------------------------------------------------
# Functional Core: Fixed-Point-Free Placebo Derangement & Replay Mixing
# ---------------------------------------------------------------------------


def build_placebo_derangement(
    rows: Sequence[Mapping[str, Any]],
    *,
    seed: int = 20270101,
) -> list[dict[str, Any]]:
    """Create a strictly fixed-point-free prompt/target derangement (`target[i] != orig[i]`)."""
    n = len(rows)
    if n < 2:
        raise CorpusError(
            "E_PLACEBO_TOO_FEW_ROWS",
            f"Need >= 2 verified rows to build a fixed-point-free placebo derangement (got {n})",
        )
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
                raise CorpusError(
                    "E_PLACEBO_DEGENERATE_TARGETS",
                    f"Cannot build fixed-point-free derangement when all targets equal row {i}",
                )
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
        rows.append(
            {
                "task_id": str(item["id"]),
                "domain": "oof_36_chat_replay",
                "system_prompt": RETENTION_SYSTEM_PROMPT,
                "prompt": prompt,
                "completion": ans,
                "source": "oof_36_chat_replay",
                "teacher_calls": 0,
            }
        )
    return rows


def build_v58_dev_noble_replay_rows(
    *,
    exclude_ids: Sequence[str] | set[str] = (),
    exclude_hashes: Sequence[str] | set[str] = (),
) -> list[dict[str, Any]]:
    """Build verified `v58` DEV Noble-Rust replay rows (0% overlap with `v58_anchors_16` & all EVAL/VAL pools).

    Loads strictly DEV verified trajectories from `data/evidence/nemotron_noblev3_rsi_v58/`,
    interleaved round-robin across all Tier-1 and Tier-2 task families so any 30% replay slice
    preserves both Tier-1 and Tier-2 Noble-Rust syntax & contract skills without anchor leakage.
    """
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
                raise CorpusError(
                    "E_V58_REPLAY_TEACHER_LEAK",
                    f"v58 DEV replay row {tid} in {fname} has non-zero teacher_calls={item.get('teacher_calls')}",
                )
            phash = pag.normalize_prompt_hash(prompt)
            if tid in forbidden_ids or phash in forbidden_hashes:
                raise CorpusError(
                    "E_V58_REPLAY_ANCHOR_OVERLAP",
                    f"v58 DEV replay row {tid} in {fname} overlaps excluded anchors/eval pool",
                )
            if tid in seen_ids or phash in seen_hashes:
                continue
            seen_ids.add(tid)
            seen_hashes.add(phash)
            fam = str(item.get("family", "noble_v58"))
            by_family.setdefault(fam, []).append(
                {
                    "task_id": tid,
                    "domain": "v58_dev_noble_replay",
                    "family": fam,
                    "system_prompt": nvt.NOBLE_V3_SYSTEM_PROMPT,
                    "prompt": prompt,
                    "completion": comp,
                    "source": "b_prev_in_domain_replay",
                    "teacher_calls": 0,
                }
            )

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
                raise CorpusError(
                    "E_TEACHER_CALLS_FORBIDDEN",
                    f"regime=sleep_consolidation requires teacher_calls==0 and zero teacher sources "
                    f"(got teacher_calls={total_teacher_calls}, has_teacher_source={has_teacher_source})",
                )
            return {
                "regime": regime.value,
                "is_rsi_claim_eligible": True,
                "bootstrap_teacher": None,
                "teacher_calls": 0,
            }
        case BootstrapRegime.TEACHER_BOOTSTRAP_DISTILLATION:
            if wave in (1, 2) and total_teacher_calls <= 0:
                raise CorpusError(
                    "E_TEACHER_CALLS_REQUIRED_FOR_DISTILL",
                    f"Wave {wave} teacher_bootstrap_distillation must log explicit teacher_calls > 0",
                )
            return {
                "regime": regime.value,
                "is_rsi_claim_eligible": False,
                "bootstrap_teacher": "gemini_neon",
                "teacher_calls": total_teacher_calls,
            }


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
    seed: int = 20270101,
) -> dict[str, Any]:
    """Build single-load multi-job `routed_skill_trainer.py` manifest for `job_bk` + `job_placebo_bk`.

    Uses `MODEL_ARCH_NEMOTRON` (`"nemotron_moe_surgical"`), explicit `use_chat_template=True` +
    serving-aligned `system_prompt`, emits only keys consumed by `routed_skill_trainer.py`,
    honors custom `candidate_arm`/`placebo_arm` names (WB2), budgets `68` steps with
    `replay_every_n_steps=2` (`~5,000s` empirical single-load runtime inside `<= 7,200s` DEV GPU cap),
    and rewrites paths to `remote_work_dir` when set (CB1/CB2/CW1).
    """
    import parity_arena_gen as pag

    adapter_bk = str(candidate_arm).strip() or f"B{wave}"
    adapter_placebo = str(placebo_arm).strip() or f"placebo_B{wave}"

    rdir = remote_work_dir.rstrip("/")
    if rdir:
        eff_sft_bk = f"{rdir}/{sft_bk_path.name}"
        eff_rep_bk = f"{rdir}/{replay_bk_path.name}"
        eff_sft_pl = f"{rdir}/{sft_placebo_path.name}"
        eff_rep_pl = f"{rdir}/{replay_placebo_path.name}"
        eff_out_bk = f"{rdir}/adapters/{adapter_bk}"
        eff_out_pl = f"{rdir}/adapters/{adapter_placebo}"
        eff_out_receipt = f"{rdir}/trainer_receipt_w{wave}.json"
    else:
        out_adapters = out_dir / "adapters"
        eff_sft_bk = str(sft_bk_path)
        eff_rep_bk = str(replay_bk_path)
        eff_sft_pl = str(sft_placebo_path)
        eff_rep_pl = str(replay_placebo_path)
        eff_out_bk = str(out_adapters / adapter_bk)
        eff_out_pl = str(out_adapters / adapter_placebo)
        eff_out_receipt = str(out_dir / f"trainer_receipt_w{wave}.json")

    common_init: dict[str, Any] = {}
    if init_adapter_dir:
        common_init["init_adapter_dir"] = init_adapter_dir
    elif init_adapter_blend:
        common_init["init_adapter_blend"] = [
            {"path": str(sp["path"]), "weight": float(sp["weight"])} for sp in init_adapter_blend
        ]

    job_bk = {
        "job_id": f"job_{adapter_bk.lower()}",
        "adapter_name": adapter_bk,
        "out_adapter_dir": eff_out_bk,
        "sft_jsonl": eff_sft_bk,
        "replay_jsonl": eff_rep_bk,
        "max_steps": int(max_steps),
        "replay_every_n_steps": int(replay_every_n_steps),
        "learning_rate": 1.5e-4,
        "seed": int(seed + wave * 101),
        "placebo_shuffled": False,
        "promotable": True,
        **common_init,
    }
    job_placebo = {
        "job_id": f"job_{adapter_placebo.lower()}",
        "adapter_name": adapter_placebo,
        "out_adapter_dir": eff_out_pl,
        "sft_jsonl": eff_sft_pl,
        "replay_jsonl": eff_rep_pl,
        "max_steps": int(max_steps),
        "replay_every_n_steps": int(replay_every_n_steps),
        "learning_rate": 1.5e-4,
        "seed": int(seed + wave * 101 + 7),
        "placebo_shuffled": True,
        "promotable": False,
        **common_init,
    }

    return {
        "schema": SCHEMA_TRAINER_MANIFEST,
        "wave": int(wave),
        "regime": str(regime_meta["regime"]),
        "is_rsi_claim_eligible": bool(regime_meta["is_rsi_claim_eligible"]),
        "bootstrap_teacher": regime_meta["bootstrap_teacher"],
        "teacher_calls": int(regime_meta["teacher_calls"]),
        "single_load_multi_job": True,
        "model_arch": MODEL_ARCH_NEMOTRON,
        "base_model_dir": str(base_model_dir),
        "out_receipt": eff_out_receipt,
        "use_chat_template": True,
        "system_prompt": pag.ARENA_SYSTEM_PROMPT,
        "lora_rank": 16,
        "lora_alpha": 32.0,
        "kl_beta": 0.03,
        "kl_anchor_init_adapter": True,
        "fail_on_truncate": True,
        "max_seq_len": 4096,
        "grad_accum": 2,
        "max_epochs": 2.5,
        "learning_rate": 1.5e-4,
        "enable_logit_margin_probe": True,
        "weight_surgery_sweep": True,
        "surgery_include_extrapolation": False,
        "jobs": [job_bk, job_placebo],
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
    remote_work_dir: str = "",
    slot_steps: Mapping[str, int] | None = None,
    replay_every_n_steps: int = 4,
    orpo_lambda: float = 0.10,
    orpo_beta: float = 0.10,
    seed: int = 20270101,
) -> dict[str, Any]:
    """Build single-load 6-job routed-specialist manifest (`nemotron_moe_full_mamba_shared`, r=32, 93 modules)."""
    import parity_arena_gen as pag

    steps_map = dict(ROUTED_SPECIALIST_DEFAULT_STEPS)
    if slot_steps:
        for k, v in slot_steps.items():
            steps_map[str(k)] = int(v)

    rdir = remote_work_dir.rstrip("/")
    eff_out_receipt = f"{rdir}/trainer_receipt_w{wave}.json" if rdir else str(out_dir / f"trainer_receipt_w{wave}.json")
    out_adapters = out_dir / "adapters"

    def _eff(p: Path) -> str:
        return f"{rdir}/{p.name}" if rdir else str(p)

    def _eff_ad(name: str) -> str:
        return f"{rdir}/adapters/{name}" if rdir else str(out_adapters / name)

    jobs: list[dict[str, Any]] = []
    for idx, slot in enumerate(ROUTED_SPECIALIST_SLOTS):
        sf = slot_files[slot]
        c_name = str(candidate_adapters[slot])
        p_name = str(placebo_adapters[slot])
        st = int(steps_map[slot])
        jobs.append(
            {
                "job_id": f"job_{c_name.lower()}",
                "adapter_name": c_name,
                "specialist_slot": slot,
                "out_adapter_dir": _eff_ad(c_name),
                "sft_jsonl": _eff(sf["sft_bk"]),
                "replay_jsonl": _eff(sf["replay_bk"]),
                "max_steps": st,
                "replay_every_n_steps": int(replay_every_n_steps),
                "learning_rate": 2.0e-4,
                "seed": int(seed + wave * 101 + idx * 17),
                "placebo_shuffled": False,
                "promotable": True,
            }
        )
        jobs.append(
            {
                "job_id": f"job_{p_name.lower()}",
                "adapter_name": p_name,
                "specialist_slot": slot,
                "out_adapter_dir": _eff_ad(p_name),
                "sft_jsonl": _eff(sf["sft_placebo"]),
                "replay_jsonl": _eff(sf["replay_placebo"]),
                "max_steps": st,
                "replay_every_n_steps": int(replay_every_n_steps),
                "learning_rate": 2.0e-4,
                "seed": int(seed + wave * 101 + idx * 17 + 7),
                "placebo_shuffled": True,
                "promotable": False,
            }
        )

    return {
        "schema": SCHEMA_TRAINER_MANIFEST,
        "wave": int(wave),
        "routed_specialists": True,
        "regime": str(regime_meta["regime"]),
        "is_rsi_claim_eligible": bool(regime_meta["is_rsi_claim_eligible"]),
        "bootstrap_teacher": regime_meta["bootstrap_teacher"],
        "teacher_calls": int(regime_meta["teacher_calls"]),
        "single_load_multi_job": True,
        "model_arch": MODEL_ARCH_NEMOTRON_FULL,
        "base_model_dir": str(base_model_dir),
        "out_receipt": eff_out_receipt,
        "use_chat_template": True,
        "system_prompt": pag.ARENA_SYSTEM_PROMPT,
        "lora_rank": 32,
        "lora_alpha": 64.0,
        "kl_beta": 0.03,
        "kl_anchor_init_adapter": False,
        "orpo_lambda": float(orpo_lambda),
        "orpo_beta": float(orpo_beta),
        "orpo_fast_2pass": True,
        "fail_on_truncate": True,
        "max_seq_len": 4096,
        "grad_accum": 2,
        "max_epochs": 2.5,
        "learning_rate": 2.0e-4,
        "enable_logit_margin_probe": True,
        "weight_surgery_sweep": True,
        "surgery_include_extrapolation": False,
        "probe_batch_size": 4,
        "probe_max_pairs": 4,
        "jobs": jobs,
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
            raise CorpusError(
                "E_ORPO_NEGATIVE_NON_DEV",
                f"B0 ORPO negative rollout {tid} came from non-DEV pool {pid!r}",
            )
        if int(row.get("teacher_calls", 0)) != 0:
            raise CorpusError(
                "E_ORPO_NEGATIVE_TEACHER_LEAK",
                f"B0 DEV negative rollout {tid} must have teacher_calls==0",
            )
        if bool(row.get("passed", False)):
            continue
        if bool(row.get("truncated", False)):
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
        if (
            rej
            and rej.strip() != str(rec.get("completion", "")).strip()
            and (len(str(rec.get("prompt", ""))) + len(rej)) <= 9000
        ):
            rec["orpo_rejected"] = rej
            attached += 1
    return {"loaded": loaded, "attached": attached}


# ---------------------------------------------------------------------------
# CLI Subcommands
# ---------------------------------------------------------------------------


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
    if args.exclude_pools_dir:
        ex_dir = Path(args.exclude_pools_dir)
        for p in sorted(ex_dir.glob("*.jsonl")):
            if p.resolve() == dev_pool_path.resolve():
                continue
            if p.stem.startswith("DEV_"):
                continue
            for row in _load_jsonl(p):
                excluded_ids.add(str(row.get("task_id", "")))
                excluded_hashes.add(
                    str(row.get("normalized_prompt_sha256") or pag.normalize_prompt_hash(str(row.get("prompt", ""))))
                )
                for s in row.get("symbols") or [row.get("symbol_name", "")]:
                    if s:
                        excluded_syms.add(str(s))

    # Load candidate completions (or generate deterministic cpu_smoke DEV completions if omitted in cpu_smoke)
    if args.candidates and Path(args.candidates).is_file():
        cand_rows = _load_jsonl(Path(args.candidates))
    elif mode is pag.EvalMode.CPU_SMOKE:
        cand_rows = []
        for dom in pag.ArenaDomain:
            dom_tasks = [t for t in dev_tasks if t["domain"] == dom.value][:3]
            for idx, t in enumerate(dom_tasks):
                ref = pag.build_reference_solution(t)
                fence = "nssa" if dom is pag.ArenaDomain.LATEST_NOBLE_NSSA_KERNELS else "python"
                src = "b1_self_win" if (wave == 2 and idx % 2 == 0) else (
                    "self_play_verified" if regime is BootstrapRegime.SLEEP_CONSOLIDATION else "gemini_neon"
                )
                t_calls = 0 if src in ("b1_self_win", "self_play_verified") else 1
                cand_rows.append(
                    {
                        "task_id": t["task_id"],
                        "domain": t["domain"],
                        "prompt": t["prompt"],
                        "completion": f"```{fence}\n{ref}\n```",
                        "completion_tokens": 180,
                        "max_tokens": int(args.max_tokens),
                        "finish_reason": "stop",
                        "source": src,
                        "teacher_calls": t_calls,
                    }
                )
    else:
        raise CorpusError("E_CANDIDATES_MISSING", "--candidates jsonl is required in spark_gpu mode")

    regime_meta = enforce_regime_policy(
        regime=regime,
        wave=wave,
        teacher_calls=int(args.teacher_calls),
        candidate_rows=cand_rows,
    )

    verified_rows: list[dict[str, Any]] = []
    rejected_by_reason: dict[str, int] = {}
    rejected_detail_samples: list[dict[str, str]] = []

    def _reject(code: str, *, task_id: str = "", domain: str = "", detail: str = "") -> None:
        rejected_by_reason[code] = rejected_by_reason.get(code, 0) + 1
        if detail and len(rejected_detail_samples) < 5:
            rejected_detail_samples.append(
                {
                    "task_id": str(task_id),
                    "domain": str(domain),
                    "error_code": str(code),
                    "detail": str(detail)[:240],
                }
            )

    for row in cand_rows:
        tid = str(row.get("task_id", ""))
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

        # CW2: In spark_gpu mode, NEVER silently default missing completion_tokens to 0!
        if "completion_tokens" not in row or row.get("completion_tokens") is None:
            if mode is pag.EvalMode.SPARK_GPU:
                raise CorpusError(
                    "E_MISSING_COMPLETION_TOKENS",
                    f"DEV candidate task_id={tid} omitted required `completion_tokens` in spark_gpu mode",
                )
            _reject("E_MISSING_COMPLETION_TOKENS")
            continue

        c_tok = int(row["completion_tokens"])
        m_tok = int(row.get("max_tokens", args.max_tokens))
        f_reason = str(row.get("finish_reason", "stop"))
        if pag.is_raw_token_truncated(completion_tokens=c_tok, max_tokens=m_tok, finish_reason=f_reason):
            _reject("E_TRUNCATED_SAMPLE")
            continue

        ver = pag.verify_task_completion(
            task,
            comp,
            mode=mode,
            completion_tokens=c_tok,
            max_tokens=m_tok,
            finish_reason=f_reason,
        )
        if not ver["passed"]:
            _reject(
                str(ver.get("error_code") or "E_VERIFIER_FAILED"),
                task_id=tid,
                domain=str(task["domain"]),
                detail=str(ver.get("detail") or ""),
            )
            continue

        verified_rows.append(
            {
                "task_id": tid,
                "domain": str(task["domain"]),
                "system_prompt": pag.ARENA_SYSTEM_PROMPT,
                "prompt": str(task["prompt"]),
                "completion": comp,
                "source": str(row.get("source", "gemini_neon")),
                "teacher_calls": int(row.get("teacher_calls", 0)),
                "verified": True,
            }
        )

    if len(verified_rows) < 2:
        raise CorpusError(
            "E_INSUFFICIENT_VERIFIED_SAMPLES",
            f"Only {len(verified_rows)} verified DEV samples survived (need >= 2); rejected={rejected_by_reason}",
        )

    # Mix 30% B_{k-1} in-domain DEV Noble-Rust replay (0% anchor/eval overlap) + 15% OOF_36 chat replay
    if args.b_prev_replay and Path(args.b_prev_replay).is_file():
        b_prev_rows = _load_jsonl(Path(args.b_prev_replay))
    else:
        b_prev_rows = build_v58_dev_noble_replay_rows(
            exclude_ids=excluded_ids,
            exclude_hashes=excluded_hashes,
        )
        if not b_prev_rows:
            raise CorpusError(
                "E_V58_REPLAY_EMPTY",
                "Zero verified v58 DEV Noble-Rust replay rows found in data/evidence/nemotron_noblev3_rsi_v58",
            )
    oof36_rows = build_oof36_chat_replay_rows()

    # Optional B0 DEV failure harvesting for verifier-feedback ORPO (zero teacher calls!)
    orpo_stats = {"loaded": 0, "attached": 0}
    if getattr(args, "b0_dev_rollouts", "") and Path(args.b0_dev_rollouts).is_file():
        orpo_stats = _attach_b0_orpo_negatives(
            verified_rows,
            Path(args.b0_dev_rollouts),
            excluded_ids=excluded_ids,
        )

    base_model_dir = str(args.base_model_dir or "").strip() or _default_base_model_dir()

    if getattr(args, "routed_specialists", False):
        import domain_specialist_router as dsr

        cand_prefix = str(args.candidate_arm or f"B{wave}").strip()
        pl_prefix = str(args.placebo_arm or f"placebo_B{wave}").strip()
        candidate_adapters = {slot: f"{cand_prefix}_{slot}" for slot in ROUTED_SPECIALIST_SLOTS}
        placebo_adapters = {slot: f"{pl_prefix}_{slot}" for slot in ROUTED_SPECIALIST_SLOTS}

        # Fit & cryptographically seal prompt-only DEV TF-IDF router (ZERO VAL/LOCKBOX/anchor data!)
        router_state = dsr.fit_domain_specialist_router(
            list(verified_rows) + list(b_prev_rows) + list(oof36_rows),
            candidate_adapters=candidate_adapters,
            placebo_adapters=placebo_adapters,
            frozen_adapter="B0_v58_blend",
            min_cv_accuracy=0.98,
        )
        router_state_path = out_dir / "router_state.json"
        dsr.save_router_state(router_state_path, router_state)

        slot_buckets: dict[str, list[dict[str, Any]]] = {s: [] for s in ROUTED_SPECIALIST_SLOTS}
        for rec in verified_rows:
            slot = dsr.CLASS_TO_SLOT.get(str(rec["domain"]), "")
            if slot in slot_buckets:
                slot_buckets[slot].append(rec)

        slot_files: dict[str, dict[str, Path]] = {}
        slot_counts: dict[str, dict[str, int]] = {}
        for idx, slot in enumerate(ROUTED_SPECIALIST_SLOTS):
            bucket = slot_buckets[slot]
            if len(bucket) < 2:
                raise CorpusError(
                    "E_SPECIALIST_BUCKET_TOO_SMALL",
                    f"Routed specialist slot={slot!r} has only {len(bucket)} verified DEV rows (need >= 2)",
                )
            # 15% OOF_36 chat replay per specialist (min 4 distinct-target rows for valid derangement; B0_v58_blend stays frozen for v58_anchors_16!)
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

            f_sft = out_dir / f"sft_b{wave}_{slot}.jsonl"
            f_rep = out_dir / f"replay_b{wave}_{slot}.jsonl"
            f_pl_sft = out_dir / f"sft_placebo_b{wave}_{slot}.jsonl"
            f_pl_rep = out_dir / f"replay_placebo_b{wave}_{slot}.jsonl"
            _write_jsonl(f_sft, bucket)
            _write_jsonl(f_rep, rep_s)
            _write_jsonl(f_pl_sft, pl_sft)
            _write_jsonl(f_pl_rep, pl_rep)
            slot_files[slot] = {
                "sft_bk": f_sft,
                "replay_bk": f_rep,
                "sft_placebo": f_pl_sft,
                "replay_placebo": f_pl_rep,
            }
            slot_counts[slot] = {
                "n_pos": len(bucket),
                "n_replay": len(rep_s),
                "orpo_attached": sum(1 for r in bucket if r.get("orpo_rejected")),
            }

        trainer_manifest = build_routed_specialist_trainer_manifest(
            wave=wave,
            regime_meta=regime_meta,
            base_model_dir=base_model_dir,
            out_dir=out_dir,
            slot_files=slot_files,
            candidate_adapters=candidate_adapters,
            placebo_adapters=placebo_adapters,
            remote_work_dir=args.remote_work_dir,
            replay_every_n_steps=int(getattr(args, "routed_replay_every_n_steps", 4)),
            orpo_lambda=float(getattr(args, "orpo_lambda", 0.10)),
        )
        trainer_manifest_path = out_dir / f"trainer_manifest_w{wave}.json"
        _write_json(trainer_manifest_path, trainer_manifest)

        self_wins = sum(1 for r in verified_rows if r["source"] in ("b1_self_win", "self_play_verified"))
        receipt = {
            "schema": SCHEMA_CORPUS_RECEIPT,
            "wave": wave,
            "routed_specialists": True,
            "regime": regime_meta["regime"],
            "is_rsi_claim_eligible": regime_meta["is_rsi_claim_eligible"],
            "teacher_calls": regime_meta["teacher_calls"],
            "n_candidates": len(cand_rows),
            "n_verified": len(verified_rows),
            "n_rejected": sum(rejected_by_reason.values()),
            "rejected_by_reason": rejected_by_reason,
            "rejected_detail_samples": rejected_detail_samples,
            "self_win_fraction": round(self_wins / float(len(verified_rows)), 4),
            "orpo_negative_stats": orpo_stats,
            "specialist_buckets": slot_counts,
            "router_state_path": str(router_state_path),
            "router_sha256": str(router_state["router_sha256"]),
            "router_dev_cv_accuracy": float(router_state["dev_cv_slot_accuracy"]),
            "placebo_derangement_verified": True,
            "trainer_manifest_path": str(trainer_manifest_path),
            "trainer_manifest_sha256": _sha256_json(trainer_manifest),
            "remote_work_dir": str(args.remote_work_dir or ""),
            "passed": True,
        }
        _write_json(out_dir / f"dev_corpus_receipt_w{wave}.json", receipt)
        print(json.dumps(receipt, sort_keys=True))
        return 0

    replay_rows, replay_stats = mix_replay_corpus(
        verified_rows,
        b_prev_replay_rows=b_prev_rows,
        oof36_rows=oof36_rows,
        in_domain_ratio=0.30,
        oof_chat_ratio=0.15,
        seed=20270101 + wave,
    )

    placebo_sft_rows = build_placebo_derangement(verified_rows, seed=20270101 + wave * 31)
    placebo_replay_rows = (
        build_placebo_derangement(replay_rows, seed=20270101 + wave * 37) if len(replay_rows) >= 2 else list(replay_rows)
    )

    sft_bk_path = out_dir / f"sft_b{wave}.jsonl"
    replay_bk_path = out_dir / f"replay_b{wave}.jsonl"
    sft_pl_path = out_dir / f"sft_placebo_b{wave}.jsonl"
    replay_pl_path = out_dir / f"replay_placebo_b{wave}.jsonl"

    _write_jsonl(sft_bk_path, verified_rows)
    _write_jsonl(replay_bk_path, replay_rows)
    _write_jsonl(sft_pl_path, placebo_sft_rows)
    _write_jsonl(replay_pl_path, placebo_replay_rows)

    init_blend = None
    if not args.b_prev_adapter and args.b0_manifest and Path(args.b0_manifest).is_file():
        b0_m = json.loads(Path(args.b0_manifest).read_text(encoding="utf-8"))
        init_blend = b0_m.get("blend_specs")

    base_model_dir = str(args.base_model_dir or "").strip() or _default_base_model_dir()
    trainer_manifest = build_single_load_trainer_manifest(
        wave=wave,
        regime_meta=regime_meta,
        base_model_dir=base_model_dir,
        out_dir=out_dir,
        sft_bk_path=sft_bk_path,
        replay_bk_path=replay_bk_path,
        sft_placebo_path=sft_pl_path,
        replay_placebo_path=replay_pl_path,
        init_adapter_dir=args.b_prev_adapter,
        init_adapter_blend=init_blend,
        remote_work_dir=args.remote_work_dir,
        candidate_arm=args.candidate_arm,
        placebo_arm=args.placebo_arm,
        max_steps=int(args.max_steps),
        replay_every_n_steps=int(args.replay_every_n_steps),
    )
    trainer_manifest_path = out_dir / f"trainer_manifest_w{wave}.json"
    _write_json(trainer_manifest_path, trainer_manifest)

    self_wins = sum(1 for r in verified_rows if r["source"] in ("b1_self_win", "self_play_verified"))
    receipt = {
        "schema": SCHEMA_CORPUS_RECEIPT,
        "wave": wave,
        "regime": regime_meta["regime"],
        "is_rsi_claim_eligible": regime_meta["is_rsi_claim_eligible"],
        "teacher_calls": regime_meta["teacher_calls"],
        "n_candidates": len(cand_rows),
        "n_verified": len(verified_rows),
        "n_rejected": sum(rejected_by_reason.values()),
        "rejected_by_reason": rejected_by_reason,
        "rejected_detail_samples": rejected_detail_samples,
        "self_win_fraction": round(self_wins / float(len(verified_rows)), 4),
        "replay_stats": replay_stats,
        "placebo_derangement_verified": True,
        "trainer_manifest_path": str(trainer_manifest_path),
        "trainer_manifest_sha256": _sha256_json(trainer_manifest),
        "remote_work_dir": str(args.remote_work_dir or ""),
        "passed": True,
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

    vc = sub.add_parser("verify-dev-corpus", help="Verify DEV completions, mix replay, and build single-load trainer manifest")
    vc.add_argument("--regime", choices=[r.value for r in BootstrapRegime], required=True)
    vc.add_argument("--wave", type=int, required=True)
    vc.add_argument("--dev-pool", required=True)
    vc.add_argument("--candidates", default="")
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

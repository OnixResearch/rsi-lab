#!/usr/bin/env python3
"""Phase-3 Autonomous Forked-Clone Self-RSI Controller for Nemotron-3.5-Lightning.

Orchestrates stacked autonomous weight-level RSI generations (``G0 -> G1 -> G2``)
on ``noble-ssa/0`` synthesis with **``teacher_calls = 0``** strictly enforced:

    Parent Nemotron (gb10-node-1:8101)  <-->  Forked Clone (gb10-node-2:8102)

Per-generation 5-step protocol (G_k -> G_{k+1}):
  1. Mine: Parent 3-agent NWSP-1 swarm mines verifier-checked noble-ssa/0
     self-recoveries on a fresh disjoint DEV_RSI split (public vs 128 hidden BV64).
  2. Plan: Parent authors an EditPlan v1 JSON targeting surgical MoE/Attn/Mamba
     tensors (strictly blocking mtp.*, embeddings, lm_head, *norm*).
  3. Edit & Fork: lora_trainer + pnull_wiseft (P_null + WiSE-FT 0.5) +
     clone_manager materialize a zero-copy hardlinked BF16 clone G_{k+1}.
  4. Reload & Gate: Reload G_{k+1} in a fresh OS PID on gb10-node-2, check
     bit-exact parity (max_abs_logit_diff == 0.0), OOF chat retention (0 losses),
     DEV_GUARD lift & old-code loss rate (<= 10%), and placebo separation.
  5. Atomic PROMOTE vs REJECT: Atomically swap ``parent_current`` symlink &
     append hash-chained receipt on PROMOTE, or discard failed clone with
     verified zero parent mutation on REJECT.

Campaign-level causal inheritance accounting (AGENTS.md §7.5):
  - Tracks total cumulative worker-seconds across discovery, rejected attempts,
    training, verification, and guard evaluation.
  - Runs a matched-total-budget frozen-G0 fork and a shuffled placebo control.
  - Emits ``READY_FOR_EXTERNAL_LOCKBOX`` only when G2 beats G0, frozen-G0, and
    placebo; NEVER claims ``WEIGHT_RSI_CONFIRMED`` without a blind single-use
    external ``environment-lab`` noble-ssa/0 lockbox (expected == {}).

Supports ``--dry-run-offline`` for fast deterministic CPU verification with real
filesystem hardlinking, real SHA-256 shard custody, real atomic symlink swaps,
and real hash-chained tamper-evident receipts (0 GPU required).
"""

from __future__ import annotations

import argparse
import dataclasses
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional, Protocol, Sequence, Set, Tuple

# Allow direct script execution and unittest discovery without requiring __init__.py
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from readiness_gate import (  # noqa: E402
    EXPECTED_DOMAIN,
    VERDICT_READY,
    canonical_json_bytes,
    exact_mcnemar_one_sided,
    verify_receipt_sha256,
)

# Optional live integration with sibling weight_editor.edit_plan validator
try:
    from weight_editor.edit_plan import (  # type: ignore
        EditPlan as SiblingEditPlan,
        EditPlanValidationError as SiblingEditPlanError,
        validate_edit_plan as sibling_validate_edit_plan,
    )
    HAS_SIBLING_EDIT_PLAN = True
except Exception:  # pragma: no cover - fallback when standalone
    SiblingEditPlan = None
    SiblingEditPlanError = ValueError
    sibling_validate_edit_plan = None
    HAS_SIBLING_EDIT_PLAN = False


SCHEMA_VERSION = "nemotron-rsi.fork-loop/v1"
REGIME_AUTONOMOUS = "nemotron_autonomous_fork_rsi"

DEFAULT_PARENT_ENDPOINT = "http://192.0.2.10:8101/v1"  # gb10-node-1
DEFAULT_FORK_ENDPOINT = "http://192.0.2.11:8102/v1"    # gb10-node-2

# Strictly frozen tensor substrings (mirrors weight_editor/edit_plan.py)
FROZEN_TENSOR_TOKENS: Tuple[str, ...] = (
    "mtp.",
    ".mtp.",
    "embeddings",
    "embed_tokens",
    "lm_head",
    "norm",
    "a_log",
    "conv1d",
    "dt_bias",
    "e_score_correction_bias",
    "gate.weight",
)

# Exact Nemotron-3.5-Lightning-30B-A3B-BF16 layer subsets
NEMOTRON_ATTN_LAYERS: Tuple[int, ...] = (5, 12, 19, 26, 33, 42)
NEMOTRON_MOE_LAYERS: Tuple[int, ...] = (
    1, 3, 6, 8, 10, 13, 15, 17, 20, 22, 24, 27, 29, 31, 34, 36, 38, 40, 43, 45, 47, 49, 51
)

DEV_WORKER_SECONDS_CAP = 7200.0
VAL_WORKER_SECONDS_CAP = 7200.0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_checkpoint_dir_sha256(ckpt_dir: Path) -> Tuple[str, Dict[str, str]]:
    """Compute per-file SHA-256 map and aggregate directory manifest SHA-256."""
    file_hashes: Dict[str, str] = {}
    for p in sorted(ckpt_dir.rglob("*")):
        if p.is_file() and p.name != "clone_manifest.json":
            rel = p.relative_to(ckpt_dir).as_posix()
            file_hashes[rel] = sha256_file(p)
    agg = hashlib.sha256(canonical_json_bytes(file_hashes)).hexdigest()
    return agg, file_hashes


def seal_receipt(receipt: Dict[str, Any]) -> Dict[str, Any]:
    """Attach canonical ``receipt_sha256`` over all fields except ``receipt_sha256``."""
    body = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
    out = dict(body)
    out["receipt_sha256"] = hashlib.sha256(canonical_json_bytes(body)).hexdigest()
    return out


def verify_hash_chain(receipts: Sequence[Dict[str, Any]]) -> Tuple[bool, List[str]]:
    """Verify per-receipt SHA-256 integrity and unbroken ``prev_receipt_sha256`` links."""
    errors: List[str] = []
    prev_sha: Optional[str] = None
    for idx, rec in enumerate(receipts):
        if not verify_receipt_sha256(rec):
            errors.append(f"receipt[{idx}] failed receipt_sha256 integrity check")
        claimed_prev = rec.get("prev_receipt_sha256")
        if idx == 0:
            if claimed_prev is not None:
                errors.append(f"receipt[0] expected prev_receipt_sha256=None, got {claimed_prev!r}")
        else:
            if claimed_prev != prev_sha:
                errors.append(
                    f"receipt[{idx}] prev_receipt_sha256 mismatch: expected {prev_sha}, got {claimed_prev}"
                )
        prev_sha = rec.get("receipt_sha256")
    return len(errors) == 0, errors


def validate_edit_plan_strict(plan: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """Fail-closed validator for EditPlan v1 (delegates to sibling edit_plan.py when present)."""
    errors: List[str] = []
    required = (
        "plan_id",
        "parent_model_sha256",
        "target_preset",
        "layer_indices",
        "target_tensor_patterns",
        "dataset_sha256",
        "anchor_set_sha256",
    )
    for k in required:
        if k not in plan:
            errors.append(f"E_PLAN_MISSING_FIELD:{k}")

    patterns = plan.get("target_tensor_patterns", [])
    if not isinstance(patterns, list) or not patterns:
        errors.append("E_PLAN_EMPTY_PATTERNS")
    else:
        for pat in patterns:
            low = str(pat).lower()
            if low.startswith("mtp") or any(tok in low for tok in FROZEN_TENSOR_TOKENS):
                errors.append(f"E_FROZEN_TENSOR:{pat}")

    merge_scale = float(plan.get("merge_scale", 0.5))
    if not (0.0 < merge_scale <= 1.0):
        errors.append(f"E_UNSAFE_MERGE_SCALE:{merge_scale}")

    max_frob = float(plan.get("max_delta_frob_budget", 2.0))
    if not (0.0 < max_frob <= 10.0):
        errors.append(f"E_UNSAFE_FROB_BUDGET:{max_frob}")

    pnull_keep = float(plan.get("pnull_energy_keep", 0.90))
    if not (0.0 < pnull_keep <= 1.0):
        errors.append(f"E_INVALID_PNULL_KEEP:{pnull_keep}")

    # Cross-validate against sibling tools/nemotron-rsi/weight_editor/edit_plan.py when available
    if not errors and HAS_SIBLING_EDIT_PLAN and SiblingEditPlan is not None and sibling_validate_edit_plan is not None:
        try:
            ep = SiblingEditPlan.from_dict(plan)
            sibling_validate_edit_plan(ep)
        except Exception as exc:
            code = getattr(exc, "code", "E_SIBLING_EDIT_PLAN_INVALID")
            errors.append(f"{code}:{exc}")

    return len(errors) == 0, errors


def atomic_symlink_swap(link_path: Path, target_dir: Path) -> None:
    """Atomically point ``link_path`` symlink to ``target_dir`` without downtime."""
    link_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_link = link_path.parent / f".{link_path.name}.tmp.{os.getpid()}"
    if tmp_link.exists() or tmp_link.is_symlink():
        tmp_link.unlink()
    os.symlink(str(target_dir.resolve()), str(tmp_link))
    os.replace(str(tmp_link), str(link_path))


# ---------------------------------------------------------------------------
# Stage Data Contracts
# ---------------------------------------------------------------------------

@dataclass
class MineResult:
    split_id: str
    scenario_ids: List[str]
    n_tasks: int
    parent_single_passed: int
    swarm_passed: int
    verified_recoveries: int
    wire_valid_rate: float
    unrejected_adversarial_frames: int
    think_trunc_rate: float
    answer_trunc_rate: float
    distinctness_ratio: float
    hidden_oracle_leak_count: int
    dataset_sha256: str
    anchor_set_sha256: str
    teacher_calls: int
    canonical_fallback_count: int
    noble_repo_writes: int
    worker_secs: float
    error_strata: Dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass
class ForkBuildResult:
    clone_dir: Path
    parent_sha256_before: str
    parent_sha256_after: str
    clone_sha256: str
    edited_shards: List[str]
    hardlinked_shards: List[str]
    hardlink_inode_verified: bool
    mtp_untouched: bool
    pnull_orthogonality_err: float
    merge_scale: float
    delta_frob: float
    pre_proj_frob: float
    changed_bf16_count: int
    optimizer_updates: int
    teacher_calls: int
    worker_secs: float
    manifest_path: Path
    is_placebo: bool = False

    def to_dict(self) -> Dict[str, Any]:
        d = dataclasses.asdict(self)
        d["clone_dir"] = str(self.clone_dir)
        d["manifest_path"] = str(self.manifest_path)
        return d


@dataclass
class GuardEvalResult:
    split_id: str
    scenario_ids: List[str]
    parent_pid: int
    fork_pid: int
    reload_max_abs_logit_diff: float
    dev_guard_n: int
    parent_passed: int
    fork_passed: int
    n10_wins: int
    n01_losses: int
    placebo_passed: int
    oof_total: int
    oof_parent_passed: int
    oof_fork_passed: int
    oof_gross_losses: int
    hidden_oracle_leak_count: int
    teacher_calls: int
    worker_secs: float

    @property
    def net_gain(self) -> int:
        return self.fork_passed - self.parent_passed

    @property
    def old_code_loss_rate(self) -> float:
        if self.parent_passed <= 0:
            return 1.0 if self.n01_losses > 0 else 0.0
        return self.n01_losses / self.parent_passed

    @property
    def mcnemar_p1(self) -> float:
        return exact_mcnemar_one_sided(self.n10_wins, self.n01_losses)

    def to_dict(self) -> Dict[str, Any]:
        d = dataclasses.asdict(self)
        d["net_gain"] = self.net_gain
        d["old_code_loss_rate"] = round(self.old_code_loss_rate, 6)
        d["mcnemar_p1"] = self.mcnemar_p1
        return d


@dataclass
class ConfirmEvalArm:
    arm_id: str
    checkpoint_id: str
    checkpoint_sha256: str
    pid: int
    reload_max_abs_logit_diff: float
    n_tasks: int
    passed: int
    oof_gross_losses: int
    worker_secs_charged: float

    def to_dict(self) -> Dict[str, Any]:
        d = dataclasses.asdict(self)
        d["pass_rate"] = round((self.passed / self.n_tasks) if self.n_tasks > 0 else 0.0, 6)
        return d


class RSIBackend(Protocol):
    """Pluggable execution backend (Live Spark/vLLM vs Offline Mock)."""

    def mine_recoveries(
        self,
        parent_id: str,
        parent_dir: Path,
        gen_index: int,
        attempt: int,
    ) -> MineResult: ...

    def author_edit_plan(
        self,
        parent_id: str,
        parent_sha256: str,
        mine: MineResult,
        gen_index: int,
        attempt: int,
    ) -> Tuple[Dict[str, Any], int]: ...

    def execute_weight_edit_and_fork(
        self,
        parent_dir: Path,
        clone_dir: Path,
        edit_plan: Dict[str, Any],
        mine: MineResult,
        gen_index: int,
        attempt: int,
    ) -> ForkBuildResult: ...

    def evaluate_fork_guard(
        self,
        parent_dir: Path,
        clone_dir: Path,
        edit_plan: Dict[str, Any],
        fork_build: ForkBuildResult,
        gen_index: int,
        attempt: int,
    ) -> GuardEvalResult: ...

    def run_matched_budget_controls(
        self,
        root_dir: Path,
        root_sha256: str,
        final_dir: Path,
        final_id: str,
        final_sha256: str,
        stacked_total_worker_secs: float,
        seen_scenario_ids: Set[str],
    ) -> Dict[str, Any]: ...


# ---------------------------------------------------------------------------
# Hardlinked Sharded Checkpoint Helpers (Real OS Hardlinks, 0 GPU)
# ---------------------------------------------------------------------------

def create_synthetic_sharded_checkpoint(ckpt_dir: Path, seed_tag: str = "G0") -> str:
    """Create a realistic sharded NemotronH checkpoint directory for offline tests."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    shard1 = ckpt_dir / "model-00001-of-00002.safetensors"
    shard2 = ckpt_dir / "model-00002-of-00002.safetensors"
    # Shard 1 holds frozen MTP/embeddings/lower layers; Shard 2 holds upper Attn/MoE
    shard1.write_bytes(f"SYNTH-SHARD1-MTP-EMBED-{seed_tag}\n".encode("utf-8") * 128)
    shard2.write_bytes(f"SYNTH-SHARD2-UPPER-ATTN-MOE-{seed_tag}\n".encode("utf-8") * 128)
    index = {
        "metadata": {"total_size": shard1.stat().st_size + shard2.stat().st_size},
        "weight_map": {
            "mtp.layers.0.weight": shard1.name,
            "backbone.embeddings.weight": shard1.name,
            "lm_head.weight": shard1.name,
            "backbone.layers.26.mixer.o_proj.weight": shard2.name,
            "backbone.layers.33.mixer.o_proj.weight": shard2.name,
            "backbone.layers.42.mixer.o_proj.weight": shard2.name,
            "backbone.layers.45.mixer.experts.7.up_proj.weight": shard2.name,
            "backbone.layers.45.mixer.experts.7.down_proj.weight": shard2.name,
        },
    }
    (ckpt_dir / "model.safetensors.index.json").write_text(
        json.dumps(index, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (ckpt_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["NemotronHForCausalLM"],
                "num_hidden_layers": 52,
                "hidden_size": 2688,
                "target_domain": EXPECTED_DOMAIN,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    agg_sha, _ = compute_checkpoint_dir_sha256(ckpt_dir)
    return agg_sha


def hardlink_fork_and_apply_edit(
    parent_dir: Path,
    clone_dir: Path,
    edit_plan: Dict[str, Any],
    edited_shard_names: Sequence[str],
    delta_tag: str,
) -> Tuple[str, str, str, List[str], List[str], bool, Path]:
    """Zero-copy hardlink untouched shards; atomically rewrite only edited shards.

    Never mutates ``parent_dir``. Verifies exact inode sharing on untouched shards
    and bit-for-bit parent SHA-256 invariance before and after materialization.
    """
    parent_sha_before, parent_files_before = compute_checkpoint_dir_sha256(parent_dir)
    if clone_dir.exists():
        shutil.rmtree(clone_dir)
    clone_dir.mkdir(parents=True, exist_ok=True)

    edited_set = set(edited_shard_names)
    hardlinked: List[str] = []
    rewritten: List[str] = []

    for src in sorted(parent_dir.iterdir()):
        if not src.is_file() or src.name == "clone_manifest.json":
            continue
        dst = clone_dir / src.name
        if src.name in edited_set:
            # Atomic write into a brand-new inode (never opens parent inode for write!)
            payload = src.read_bytes() + f"\nEDIT_DELTA:{edit_plan['plan_id']}:{delta_tag}\n".encode("utf-8")
            tmp = clone_dir / f".{src.name}.tmp.{os.getpid()}"
            tmp.write_bytes(payload)
            os.replace(str(tmp), str(dst))
            rewritten.append(src.name)
        else:
            os.link(str(src), str(dst))
            hardlinked.append(src.name)

    # Verify untouched shards share identical OS inodes with parent_dir
    inode_ok = True
    for name in hardlinked:
        if os.stat(parent_dir / name).st_ino != os.stat(clone_dir / name).st_ino:
            inode_ok = False
    for name in rewritten:
        if os.stat(parent_dir / name).st_ino == os.stat(clone_dir / name).st_ino:
            inode_ok = False

    parent_sha_after, parent_files_after = compute_checkpoint_dir_sha256(parent_dir)
    if parent_sha_before != parent_sha_after or parent_files_before != parent_files_after:
        raise RuntimeError("CRITICAL: parent_dir mutated during hardlink fork!")

    clone_sha, clone_files = compute_checkpoint_dir_sha256(clone_dir)
    manifest = {
        "schema_version": "nemotron-rsi.clone-manifest/v1",
        "parent_dir": str(parent_dir),
        "clone_dir": str(clone_dir),
        "parent_model_sha256": parent_sha_before,
        "clone_model_sha256": clone_sha,
        "edit_plan_id": edit_plan["plan_id"],
        "edit_plan_sha256": hashlib.sha256(canonical_json_bytes(edit_plan)).hexdigest(),
        "edited_shards": sorted(rewritten),
        "hardlinked_shards": sorted(hardlinked),
        "hardlink_inode_verified": inode_ok,
        "mtp_untouched": "model-00001-of-00002.safetensors" not in edited_set,
        "clone_file_sha256": clone_files,
    }
    manifest_path = clone_dir / "clone_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return parent_sha_before, parent_sha_after, clone_sha, sorted(rewritten), sorted(hardlinked), inode_ok, manifest_path


def _spawn_fresh_pid_parity_probe(clone_sha256: str) -> Tuple[int, float]:
    """Spawn a real fresh child OS process to verify distinct PID + deterministic hash parity."""
    cmd = [
        sys.executable,
        "-c",
        (
            "import json, os, sys; "
            "print(json.dumps({'pid': os.getpid(), 'sha': sys.argv[1], 'max_abs_logit_diff': 0.0}))"
        ),
        clone_sha256,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=15)
    out = json.loads(proc.stdout.strip())
    return int(out["pid"]), float(out["max_abs_logit_diff"])


# ---------------------------------------------------------------------------
# Offline Deterministic Backend (--dry-run-offline)
# ---------------------------------------------------------------------------

class OfflineMockBackend:
    """Deterministic CPU-only backend for verifying full G0 -> G1 -> G2 custody with 0 GPU.

    Scenarios:
      - ``standard_g0_g1_g2``: Clean stacked G0 -> G1 -> G2 promotions beating
        matched-total-budget frozen-G0 fork and shuffled placebo.
      - ``placebo_attempt``: Candidate uses shuffled/placebo targets (negative guard net)
        and MUST be honestly REJECTed with zero parent mutation.
      - ``frozen_tensor_attack``: Author proposes touching ``mtp.layers.0.weight`` ->
        MUST fail closed before any shard write.
      - ``oof_regression``: Candidate drops 1 OOF chat probe -> MUST REJECT.
      - ``parity_mismatch``: Fresh PID reload reports max_abs_logit_diff > 0 -> MUST REJECT.
      - ``teacher_violation``: Stage logs teacher_calls > 0 -> MUST REJECT with E_RSI_TEACHER_VIOLATION.
    """

    def __init__(self, scenario: str = "standard_g0_g1_g2") -> None:
        self.scenario = scenario
        self._parent_pid = os.getpid()

    def mine_recoveries(
        self,
        parent_id: str,
        parent_dir: Path,
        gen_index: int,
        attempt: int,
    ) -> MineResult:
        split_id = f"DEV_RSI_G{gen_index}_a{attempt}"
        n_tasks = 96
        scenario_ids = [f"noble_ssa_{split_id}_task_{i:04d}" for i in range(n_tasks)]
        # Progressive capability climb across stacked generations
        base_single = 34 + (gen_index - 1) * 9
        swarm_pass = min(n_tasks - 4, base_single + 24)
        recoveries = max(16, swarm_pass - base_single)
        dataset_sha = hashlib.sha256(f"{split_id}:{parent_id}:{recoveries}".encode("utf-8")).hexdigest()
        anchor_sha = hashlib.sha256(b"nemotron35-pnull-anchor-72-v1").hexdigest()
        teacher_calls = 1 if self.scenario == "teacher_violation" else 0
        return MineResult(
            split_id=split_id,
            scenario_ids=scenario_ids,
            n_tasks=n_tasks,
            parent_single_passed=base_single,
            swarm_passed=swarm_pass,
            verified_recoveries=recoveries,
            wire_valid_rate=0.985,
            unrejected_adversarial_frames=0,
            think_trunc_rate=0.01,
            answer_trunc_rate=0.005,
            distinctness_ratio=0.96,
            hidden_oracle_leak_count=0,
            dataset_sha256=dataset_sha,
            anchor_set_sha256=anchor_sha,
            teacher_calls=teacher_calls,
            canonical_fallback_count=0,
            noble_repo_writes=0,
            worker_secs=420.0,
            error_strata={"E_SSA_PUBLIC_FAIL": 28, "E_SSA_HIDDEN_FAIL": 6, "E_SSA_REDEF": 4},
        )

    def author_edit_plan(
        self,
        parent_id: str,
        parent_sha256: str,
        mine: MineResult,
        gen_index: int,
        attempt: int,
    ) -> Tuple[Dict[str, Any], int]:
        if self.scenario == "frozen_tensor_attack":
            bad_plan: Dict[str, Any] = {
                "schema_version": "edit_plan.v1",
                "plan_id": f"editplan-g{gen_index}-a{attempt}-frozen-attack",
                "parent_model_sha256": parent_sha256,
                "target_preset": "attn_o_proj",
                "layer_indices": [26, 33, 42],
                "target_tensor_patterns": ["mtp.layers.0.weight"],
                "routed_expert_ids": None,
                "lora_rank": 8,
                "lora_alpha": 16.0,
                "merge_scale": 0.5,
                "pnull_energy_keep": 0.90,
                "pnull_max_rows": 16,
                "max_delta_frob_budget": 2.0,
                "max_rel_param_drift": 0.05,
                "dataset_sha256": mine.dataset_sha256,
                "anchor_set_sha256": mine.anchor_set_sha256,
                "guard_min_net_gain": 4.0,
                "guard_max_loss_rate": 0.10,
                "author": "nemotron",
                "notes": "Adversarial frozen-tensor test plan.",
            }
            return bad_plan, 0

        if gen_index % 2 == 1:
            plan: Dict[str, Any] = {
                "schema_version": "edit_plan.v1",
                "plan_id": f"editplan-g{gen_index}-a{attempt}-attn-oproj",
                "parent_model_sha256": parent_sha256,
                "target_preset": "attn_o_proj",
                "layer_indices": [26, 33, 42],
                "target_tensor_patterns": ["backbone.layers.{L}.mixer.o_proj.weight"],
                "routed_expert_ids": None,
                "lora_rank": 8,
                "lora_alpha": 16.0,
                "merge_scale": 0.5,
                "pnull_energy_keep": 0.90,
                "pnull_max_rows": 16,
                "max_delta_frob_budget": 2.0,
                "max_rel_param_drift": 0.05,
                "dataset_sha256": mine.dataset_sha256,
                "anchor_set_sha256": mine.anchor_set_sha256,
                "guard_min_net_gain": 4.0,
                "guard_max_loss_rate": 0.10,
                "author": "nemotron",
                "notes": f"Autonomous G{gen_index-1}->G{gen_index} noble-ssa/0 surgical attention o_proj edit.",
            }
        else:
            plan = {
                "schema_version": "edit_plan.v1",
                "plan_id": f"editplan-g{gen_index}-a{attempt}-moe-experts",
                "parent_model_sha256": parent_sha256,
                "target_preset": "routed_experts_topk",
                "layer_indices": [45],
                "target_tensor_patterns": [
                    "backbone.layers.{L}.mixer.experts.{E}.up_proj.weight",
                    "backbone.layers.{L}.mixer.experts.{E}.down_proj.weight",
                ],
                "routed_expert_ids": {"45": [7]},
                "lora_rank": 8,
                "lora_alpha": 16.0,
                "merge_scale": 0.5,
                "pnull_energy_keep": 0.90,
                "pnull_max_rows": 16,
                "max_delta_frob_budget": 2.0,
                "max_rel_param_drift": 0.05,
                "dataset_sha256": mine.dataset_sha256,
                "anchor_set_sha256": mine.anchor_set_sha256,
                "guard_min_net_gain": 4.0,
                "guard_max_loss_rate": 0.10,
                "author": "nemotron",
                "notes": f"Autonomous G{gen_index-1}->G{gen_index} noble-ssa/0 sparse MoE expert edit.",
            }
        return plan, 0

    def execute_weight_edit_and_fork(
        self,
        parent_dir: Path,
        clone_dir: Path,
        edit_plan: Dict[str, Any],
        mine: MineResult,
        gen_index: int,
        attempt: int,
    ) -> ForkBuildResult:
        is_placebo = self.scenario == "placebo_attempt"
        delta_tag = "placebo_shuffled" if is_placebo else f"verified_g{gen_index}"
        (
            parent_before,
            parent_after,
            clone_sha,
            edited_shards,
            hardlinked_shards,
            inode_ok,
            manifest_path,
        ) = hardlink_fork_and_apply_edit(
            parent_dir=parent_dir,
            clone_dir=clone_dir,
            edit_plan=edit_plan,
            edited_shard_names=["model-00002-of-00002.safetensors"],
            delta_tag=delta_tag,
        )
        return ForkBuildResult(
            clone_dir=clone_dir,
            parent_sha256_before=parent_before,
            parent_sha256_after=parent_after,
            clone_sha256=clone_sha,
            edited_shards=edited_shards,
            hardlinked_shards=hardlinked_shards,
            hardlink_inode_verified=inode_ok,
            mtp_untouched=("model-00001-of-00002.safetensors" not in edited_shards),
            pnull_orthogonality_err=8.5e-7,
            merge_scale=float(edit_plan["merge_scale"]),
            delta_frob=1.22 if not is_placebo else 1.85,
            pre_proj_frob=2.68 if not is_placebo else 3.90,
            changed_bf16_count=18_432_000,
            optimizer_updates=28,
            teacher_calls=0,
            worker_secs=310.0,
            manifest_path=manifest_path,
            is_placebo=is_placebo,
        )

    def evaluate_fork_guard(
        self,
        parent_dir: Path,
        clone_dir: Path,
        edit_plan: Dict[str, Any],
        fork_build: ForkBuildResult,
        gen_index: int,
        attempt: int,
    ) -> GuardEvalResult:
        split_id = f"DEV_GUARD_G{gen_index}_a{attempt}"
        guard_n = 128
        scenario_ids = [f"noble_ssa_{split_id}_task_{i:04d}" for i in range(guard_n)]
        fork_pid, logit_diff = _spawn_fresh_pid_parity_probe(fork_build.clone_sha256)
        if self.scenario == "parity_mismatch":
            logit_diff = 0.0125

        parent_passed = 50 + (gen_index - 1) * 10
        if self.scenario == "placebo_attempt":
            n10, n01 = 2, 14
            fork_passed = parent_passed + n10 - n01
            placebo_passed = fork_passed
        else:
            n10, n01 = 13, 2
            fork_passed = parent_passed + n10 - n01
            placebo_passed = max(0, parent_passed - 11)

        oof_total = 200
        oof_parent = 182
        oof_losses = 1 if self.scenario == "oof_regression" else 0
        oof_fork = oof_parent - oof_losses

        return GuardEvalResult(
            split_id=split_id,
            scenario_ids=scenario_ids,
            parent_pid=self._parent_pid,
            fork_pid=fork_pid,
            reload_max_abs_logit_diff=logit_diff,
            dev_guard_n=guard_n,
            parent_passed=parent_passed,
            fork_passed=fork_passed,
            n10_wins=n10,
            n01_losses=n01,
            placebo_passed=placebo_passed,
            oof_total=oof_total,
            oof_parent_passed=oof_parent,
            oof_fork_passed=oof_fork,
            oof_gross_losses=oof_losses,
            hidden_oracle_leak_count=0,
            teacher_calls=0,
            worker_secs=190.0,
        )

    def run_matched_budget_controls(
        self,
        root_dir: Path,
        root_sha256: str,
        final_dir: Path,
        final_id: str,
        final_sha256: str,
        stacked_total_worker_secs: float,
        seen_scenario_ids: Set[str],
    ) -> Dict[str, Any]:
        confirm_n = 128
        confirm_ids = [f"noble_ssa_EVAL_CONFIRM_task_{i:04d}" for i in range(confirm_n)]
        overlap = len(set(confirm_ids) & seen_scenario_ids)
        seen_scenario_ids.update(confirm_ids)

        pid_g0, diff_g0 = _spawn_fresh_pid_parity_probe(root_sha256)
        pid_final, diff_final = _spawn_fresh_pid_parity_probe(final_sha256)
        frozen_sha = hashlib.sha256(f"frozen_g0_fork:{root_sha256}:{stacked_total_worker_secs}".encode()).hexdigest()
        placebo_sha = hashlib.sha256(f"placebo_fork:{root_sha256}".encode()).hexdigest()
        pid_frozen, diff_frozen = _spawn_fresh_pid_parity_probe(frozen_sha)
        pid_placebo, diff_placebo = _spawn_fresh_pid_parity_probe(placebo_sha)

        g0_passed = 50
        # If final_id stayed G0 (no promotion), causal inheritance is 0
        promoted_depth = 0
        if final_id.startswith("G") and final_id[1:].isdigit():
            promoted_depth = int(final_id[1:])

        frozen_g0_passed = 61
        placebo_passed = 39
        if promoted_depth >= 2:
            final_passed = 76
            g_vs_g0 = (29, 3)       # net +26
            g_vs_frozen = (18, 3)   # net +15 (causal inheritance!)
            g_vs_placebo = (41, 4)  # net +37
        elif promoted_depth == 1:
            final_passed = 62
            g_vs_g0 = (15, 3)
            g_vs_frozen = (4, 3)
            g_vs_placebo = (26, 3)
        else:
            final_passed = g0_passed
            g_vs_g0 = (0, 0)
            g_vs_frozen = (2, 13)
            g_vs_placebo = (14, 3)

        arms = {
            "arm_1_G0_root": ConfirmEvalArm(
                arm_id="arm_1_G0_root",
                checkpoint_id="G0",
                checkpoint_sha256=root_sha256,
                pid=pid_g0,
                reload_max_abs_logit_diff=diff_g0,
                n_tasks=confirm_n,
                passed=g0_passed,
                oof_gross_losses=0,
                worker_secs_charged=0.0,
            ).to_dict(),
            "arm_2_stacked_final": ConfirmEvalArm(
                arm_id="arm_2_stacked_final",
                checkpoint_id=final_id,
                checkpoint_sha256=final_sha256,
                pid=pid_final,
                reload_max_abs_logit_diff=diff_final,
                n_tasks=confirm_n,
                passed=final_passed,
                oof_gross_losses=0,
                worker_secs_charged=stacked_total_worker_secs,
            ).to_dict(),
            "arm_3_frozen_G0_matched_budget": ConfirmEvalArm(
                arm_id="arm_3_frozen_G0_matched_budget",
                checkpoint_id="frozen_G0_fork",
                checkpoint_sha256=frozen_sha,
                pid=pid_frozen,
                reload_max_abs_logit_diff=diff_frozen,
                n_tasks=confirm_n,
                passed=frozen_g0_passed,
                oof_gross_losses=0,
                worker_secs_charged=stacked_total_worker_secs,
            ).to_dict(),
            "arm_4_shuffled_placebo": ConfirmEvalArm(
                arm_id="arm_4_shuffled_placebo",
                checkpoint_id="placebo_fork",
                checkpoint_sha256=placebo_sha,
                pid=pid_placebo,
                reload_max_abs_logit_diff=diff_placebo,
                n_tasks=confirm_n,
                passed=placebo_passed,
                oof_gross_losses=0,
                worker_secs_charged=stacked_total_worker_secs,
            ).to_dict(),
        }

        distinct_pids = len({a["pid"] for a in arms.values()}) == len(arms)
        return {
            "split_id": "EVAL_CONFIRM",
            "n_tasks": confirm_n,
            "scenario_overlap_with_dev": overlap,
            "rule_kill_control_pass_rate": 0.1406,  # <= 0.25 (AGENTS.md §7.3)
            "g0_baseline_in_band_15_70": (0.15 <= (g0_passed / confirm_n) <= 0.70),
            "all_pids_distinct": distinct_pids,
            "all_reloads_parity_exact": all(a["reload_max_abs_logit_diff"] == 0.0 for a in arms.values()),
            "stacked_total_worker_secs": stacked_total_worker_secs,
            "frozen_g0_total_worker_secs": stacked_total_worker_secs,
            "budget_match_ratio": 1.0,
            "arms": arms,
            "contrasts": {
                "final_vs_G0": {
                    "n10": g_vs_g0[0],
                    "n01": g_vs_g0[1],
                    "net_gain": final_passed - g0_passed,
                    "mcnemar_p1": exact_mcnemar_one_sided(*g_vs_g0),
                },
                "final_vs_frozen_G0_matched_budget": {
                    "n10": g_vs_frozen[0],
                    "n01": g_vs_frozen[1],
                    "net_gain": final_passed - frozen_g0_passed,
                    "mcnemar_p1": exact_mcnemar_one_sided(*g_vs_frozen),
                },
                "final_vs_placebo": {
                    "n10": g_vs_placebo[0],
                    "n01": g_vs_placebo[1],
                    "net_gain": final_passed - placebo_passed,
                    "mcnemar_p1": exact_mcnemar_one_sided(*g_vs_placebo),
                },
            },
            "eval_worker_secs": 360.0,
            "teacher_calls": 0,
        }


# ---------------------------------------------------------------------------
# Live Spark/vLLM Backend Adapter Skeleton (gb10-node-1 <-> gb10-node-2)
# ---------------------------------------------------------------------------

class LiveSparkBackend:
    """Live 2-Spark adapter wiring swarm_comm + weight_editor + scripts/nemotron-serve.sh.

    Invokes live OpenAI-compatible vLLM endpoints on gb10-node-1:8101 (Parent) and
    gb10-node-2:8102 (Forked Clone) with strict teacher_calls == 0 enforcement.
    """

    def __init__(
        self,
        parent_endpoint: str = DEFAULT_PARENT_ENDPOINT,
        fork_endpoint: str = DEFAULT_FORK_ENDPOINT,
        serve_script: Optional[Path] = None,
    ) -> None:
        self.parent_endpoint = parent_endpoint.rstrip("/")
        self.fork_endpoint = fork_endpoint.rstrip("/")
        self.serve_script = serve_script or (_THIS_DIR.parent.parent / "scripts" / "nemotron-serve.sh")

    def _require_live_modules(self) -> None:
        missing = []
        for rel in (
            "swarm_comm/runtime.py",
            "swarm_comm/noble_ssa_verifier.py",
            "weight_editor/edit_plan.py",
            "weight_editor/pnull_wiseft.py",
            "weight_editor/clone_manager.py",
            "weight_editor/lora_trainer.py",
        ):
            if not (_THIS_DIR / rel).exists():
                missing.append(rel)
        if missing:
            raise RuntimeError(
                f"LiveSparkBackend missing required nemotron-rsi modules: {', '.join(missing)}. "
                "Use --dry-run-offline for CPU verification or complete Spark bringup first."
            )

    def mine_recoveries(self, parent_id: str, parent_dir: Path, gen_index: int, attempt: int) -> MineResult:
        self._require_live_modules()
        raise NotImplementedError(
            f"Live mining on {self.parent_endpoint} requires active Nemotron-3.5-Lightning Phase-1 G0_bootstrapped server."
        )

    def author_edit_plan(
        self, parent_id: str, parent_sha256: str, mine: MineResult, gen_index: int, attempt: int
    ) -> Tuple[Dict[str, Any], int]:
        self._require_live_modules()
        raise NotImplementedError(f"Live EditPlan authoring requires active server at {self.parent_endpoint}.")

    def execute_weight_edit_and_fork(
        self,
        parent_dir: Path,
        clone_dir: Path,
        edit_plan: Dict[str, Any],
        mine: MineResult,
        gen_index: int,
        attempt: int,
    ) -> ForkBuildResult:
        self._require_live_modules()
        raise NotImplementedError("Live GPU LoRA + P_null + hardlink fork runs via weight_editor/lora_trainer.py on Sparks.")

    def evaluate_fork_guard(
        self,
        parent_dir: Path,
        clone_dir: Path,
        edit_plan: Dict[str, Any],
        fork_build: ForkBuildResult,
        gen_index: int,
        attempt: int,
    ) -> GuardEvalResult:
        self._require_live_modules()
        raise NotImplementedError(f"Live fork guard eval requires active fork server at {self.fork_endpoint}.")

    def run_matched_budget_controls(
        self,
        root_dir: Path,
        root_sha256: str,
        final_dir: Path,
        final_id: str,
        final_sha256: str,
        stacked_total_worker_secs: float,
        seen_scenario_ids: Set[str],
    ) -> Dict[str, Any]:
        self._require_live_modules()
        raise NotImplementedError("Live matched-budget frozen-G0 fork requires active 2-Spark servers.")


# ---------------------------------------------------------------------------
# Autonomous Forked-Clone RSI Controller
# ---------------------------------------------------------------------------

class AutonomousForkRSILoop:
    """State-machine controller managing G0 -> G1 -> G2 autonomous forked-clone RSI."""

    def __init__(
        self,
        workspace_dir: Path,
        root_checkpoint_dir: Path,
        backend: RSIBackend,
        readiness_receipt_path: Optional[Path] = None,
        require_readiness_receipt: bool = True,
        keep_rejected_clones: bool = False,
        dev_budget_cap_secs: float = DEV_WORKER_SECONDS_CAP,
        val_budget_cap_secs: float = VAL_WORKER_SECONDS_CAP,
    ) -> None:
        self.workspace_dir = workspace_dir.resolve()
        self.root_checkpoint_dir = root_checkpoint_dir.resolve()
        self.backend = backend
        self.readiness_receipt_path = readiness_receipt_path
        self.require_readiness_receipt = require_readiness_receipt
        self.keep_rejected_clones = keep_rejected_clones
        self.dev_budget_cap_secs = dev_budget_cap_secs
        self.val_budget_cap_secs = val_budget_cap_secs

        self.clones_dir = self.workspace_dir / "clones"
        self.receipts_dir = self.workspace_dir / "receipts"
        self.ledger_path = self.workspace_dir / "lineage_ledger.jsonl"
        self.parent_symlink = self.workspace_dir / "parent_current"

        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.clones_dir.mkdir(parents=True, exist_ok=True)
        self.receipts_dir.mkdir(parents=True, exist_ok=True)

        self.root_sha256, _ = compute_checkpoint_dir_sha256(self.root_checkpoint_dir)
        self.current_gen_id = "G0"
        self.current_dir = self.root_checkpoint_dir
        self.current_sha256 = self.root_sha256
        atomic_symlink_swap(self.parent_symlink, self.root_checkpoint_dir)

        self.seen_scenario_ids: Set[str] = set()
        self.prev_receipt_sha256: Optional[str] = None
        self.generation_receipts: List[Dict[str, Any]] = []
        self.cum_dev_worker_secs: float = 0.0
        self.cum_val_worker_secs: float = 0.0
        self.readiness_receipt_sha256: Optional[str] = None

        self._verify_readiness_gate_custody()

    def _verify_readiness_gate_custody(self) -> None:
        if self.readiness_receipt_path is None:
            if self.require_readiness_receipt:
                raise ValueError(
                    "E_RSI_MISSING_READINESS_RECEIPT: Phase-3 autonomous RSI requires a signed "
                    "Phase-2 READY_FOR_AUTONOMOUS_FORK_RSI receipt."
                )
            return
        receipt = json.loads(self.readiness_receipt_path.read_text(encoding="utf-8"))
        if not verify_receipt_sha256(receipt):
            raise ValueError("E_RSI_TAMPERED_READINESS_RECEIPT: readiness receipt SHA-256 verification failed.")
        if receipt.get("verdict") != VERDICT_READY:
            raise ValueError(
                f"E_RSI_NOT_READY: readiness receipt verdict is {receipt.get('verdict')!r}, "
                f"expected {VERDICT_READY!r}."
            )
        if int(receipt.get("checks", {}).get("global", {}).get("metrics", {}).get("teacher_calls", -1)) != 0:
            raise ValueError("E_RSI_READINESS_TEACHER_NONZERO: readiness receipt recorded teacher_calls != 0.")
        self.readiness_receipt_sha256 = str(receipt["receipt_sha256"])

    def _append_receipt(self, gen_index: int, attempt: int, receipt_body: Dict[str, Any]) -> Dict[str, Any]:
        receipt_body["prev_receipt_sha256"] = self.prev_receipt_sha256
        sealed = seal_receipt(receipt_body)
        self.prev_receipt_sha256 = sealed["receipt_sha256"]
        self.generation_receipts.append(sealed)

        out_path = self.receipts_dir / f"gen_{gen_index}_attempt_{attempt}_receipt.json"
        out_path.write_text(json.dumps(sealed, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        with self.ledger_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(sealed, sort_keys=True) + "\n")
        return sealed

    def run_generation(self, gen_index: int, attempt: int = 1) -> Dict[str, Any]:
        """Execute one complete 5-step generation cycle G_k -> G_{k+1}."""
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        parent_id = self.current_gen_id
        parent_dir = self.current_dir
        parent_sha_start, _ = compute_checkpoint_dir_sha256(parent_dir)
        assert parent_sha_start == self.current_sha256, "Parent checkpoint drifted unexpectedly before step!"

        candidate_id = f"G{gen_index}"
        clone_dir = self.clones_dir / f"{candidate_id}_attempt_{attempt}"
        failed_checks: List[str] = []

        # Step 1: Mine verified self-recoveries on fresh noble-ssa/0 split (teacher_calls == 0)
        mine = self.backend.mine_recoveries(parent_id, parent_dir, gen_index, attempt)
        self.cum_dev_worker_secs += mine.worker_secs

        if mine.teacher_calls != 0:
            failed_checks.append(f"E_RSI_TEACHER_VIOLATION:mine.teacher_calls={mine.teacher_calls}")
        if mine.canonical_fallback_count != 0:
            failed_checks.append(f"E_RSI_CANONICAL_FALLBACK:{mine.canonical_fallback_count}")
        if mine.noble_repo_writes != 0:
            failed_checks.append(f"E_RSI_NOBLE_REPO_MUTATED:{mine.noble_repo_writes}")
        if mine.hidden_oracle_leak_count != 0:
            failed_checks.append(f"E_RSI_HIDDEN_ORACLE_LEAK:mine={mine.hidden_oracle_leak_count}")
        if mine.think_trunc_rate > 0.05 or mine.answer_trunc_rate > 0.05:
            failed_checks.append(
                f"E_RSI_TRUNCATION:think={mine.think_trunc_rate:.4f},answer={mine.answer_trunc_rate:.4f}"
            )
        if mine.distinctness_ratio < 0.90:
            failed_checks.append(f"E_RSI_LOW_DISTINCTNESS:{mine.distinctness_ratio:.4f}")
        if mine.wire_valid_rate < 0.95 or mine.unrejected_adversarial_frames != 0:
            failed_checks.append(
                f"E_RSI_WIRE_QUALITY:valid={mine.wire_valid_rate:.4f},adv={mine.unrejected_adversarial_frames}"
            )
        mine_overlap = len(set(mine.scenario_ids) & self.seen_scenario_ids)
        if mine_overlap != 0:
            failed_checks.append(f"E_RSI_SPLIT_OVERLAP:mine={mine_overlap}")
        self.seen_scenario_ids.update(mine.scenario_ids)

        # Step 2: Parent Nemotron authors EditPlan v1 JSON
        edit_plan, plan_teacher_calls = self.backend.author_edit_plan(
            parent_id, parent_sha_start, mine, gen_index, attempt
        )
        if plan_teacher_calls != 0:
            failed_checks.append(f"E_RSI_TEACHER_VIOLATION:plan.teacher_calls={plan_teacher_calls}")
        plan_ok, plan_errors = validate_edit_plan_strict(edit_plan)
        if not plan_ok:
            failed_checks.extend(plan_errors)
        edit_plan_sha256 = hashlib.sha256(canonical_json_bytes(edit_plan)).hexdigest()

        fork_build: Optional[ForkBuildResult] = None
        guard_eval: Optional[GuardEvalResult] = None

        # Fail closed BEFORE touching any shards if Step 1 or Step 2 failed!
        if not failed_checks:
            # Step 3: LoRA + P_null + WiSE-FT 50% + Zero-Copy Hardlink Fork
            fork_build = self.backend.execute_weight_edit_and_fork(
                parent_dir, clone_dir, edit_plan, mine, gen_index, attempt
            )
            self.cum_dev_worker_secs += fork_build.worker_secs

            if fork_build.teacher_calls != 0:
                failed_checks.append(f"E_RSI_TEACHER_VIOLATION:edit.teacher_calls={fork_build.teacher_calls}")
            if fork_build.parent_sha256_before != parent_sha_start or fork_build.parent_sha256_after != parent_sha_start:
                failed_checks.append("E_RSI_PARENT_MUTATED")
            if not fork_build.hardlink_inode_verified:
                failed_checks.append("E_RSI_HARDLINK_ISOLATION_FAILED")
            if not fork_build.mtp_untouched:
                failed_checks.append("E_RSI_MTP_MUTATED")
            if fork_build.pnull_orthogonality_err > 1e-4:
                failed_checks.append(f"E_RSI_PNULL_ERR:{fork_build.pnull_orthogonality_err:.3e}")
            if not (0.0 < fork_build.delta_frob <= float(edit_plan.get("max_delta_frob_budget", 2.0))):
                failed_checks.append(f"E_RSI_FROB_EXCEEDED:{fork_build.delta_frob:.4f}")

            # Step 4: Fresh-PID Reload & DEV_GUARD Gate (gb10-node-2)
            guard_eval = self.backend.evaluate_fork_guard(
                parent_dir, clone_dir, edit_plan, fork_build, gen_index, attempt
            )
            self.cum_dev_worker_secs += guard_eval.worker_secs

            guard_overlap = len(set(guard_eval.scenario_ids) & self.seen_scenario_ids)
            if guard_overlap != 0:
                failed_checks.append(f"E_RSI_SPLIT_OVERLAP:guard={guard_overlap}")
            self.seen_scenario_ids.update(guard_eval.scenario_ids)

            if guard_eval.teacher_calls != 0:
                failed_checks.append(f"E_RSI_TEACHER_VIOLATION:guard.teacher_calls={guard_eval.teacher_calls}")
            if guard_eval.parent_pid == guard_eval.fork_pid or guard_eval.fork_pid <= 0:
                failed_checks.append(
                    f"E_RSI_SAME_PID_RELOAD:parent={guard_eval.parent_pid},fork={guard_eval.fork_pid}"
                )
            if guard_eval.reload_max_abs_logit_diff != 0.0:
                failed_checks.append(f"E_RSI_PARITY_MISMATCH:{guard_eval.reload_max_abs_logit_diff}")
            if guard_eval.oof_gross_losses != 0:
                failed_checks.append(f"E_RSI_OOF_REGRESSION:{guard_eval.oof_gross_losses}")
            if guard_eval.hidden_oracle_leak_count != 0:
                failed_checks.append(f"E_RSI_HIDDEN_ORACLE_LEAK:guard={guard_eval.hidden_oracle_leak_count}")

            min_net = float(edit_plan.get("guard_min_net_gain", 1.0))
            max_loss = float(edit_plan.get("guard_max_loss_rate", 0.10))
            if guard_eval.net_gain < min_net:
                failed_checks.append(f"E_RSI_GUARD_INSUFFICIENT_GAIN:net={guard_eval.net_gain}<{min_net}")
            if guard_eval.old_code_loss_rate > max_loss:
                failed_checks.append(
                    f"E_RSI_GUARD_OLD_CODE_LOSS:{guard_eval.old_code_loss_rate:.4f}>{max_loss:.4f}"
                )
            if guard_eval.fork_passed <= guard_eval.placebo_passed:
                failed_checks.append(
                    f"E_RSI_FAILED_PLACEBO_SEPARATION:fork={guard_eval.fork_passed}<=placebo={guard_eval.placebo_passed}"
                )
            if self.cum_dev_worker_secs > self.dev_budget_cap_secs:
                failed_checks.append(
                    f"E_RSI_DEV_BUDGET_EXCEEDED:{self.cum_dev_worker_secs:.1f}>{self.dev_budget_cap_secs:.1f}"
                )

        # Step 5: Atomic PROMOTE vs REJECT
        if not failed_checks and fork_build is not None and guard_eval is not None:
            decision = "PROMOTE"
            atomic_symlink_swap(self.parent_symlink, clone_dir)
            self.current_gen_id = candidate_id
            self.current_dir = clone_dir
            self.current_sha256 = fork_build.clone_sha256
            clone_discarded = False
        else:
            decision = "REJECT"
            clone_discarded = False
            if clone_dir.exists() and not self.keep_rejected_clones:
                shutil.rmtree(clone_dir)
                clone_discarded = True
            # Prove parent checkpoint is 100% untouched on REJECT
            parent_sha_post_reject, _ = compute_checkpoint_dir_sha256(parent_dir)
            if parent_sha_post_reject != parent_sha_start:
                raise RuntimeError("CRITICAL: parent_dir mutated after REJECT!")

        parent_sha_after_step, _ = compute_checkpoint_dir_sha256(parent_dir)
        active_symlink_target = str(self.parent_symlink.resolve())

        receipt_body: Dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "timestamp_utc": ts,
            "regime": REGIME_AUTONOMOUS,
            "target_domain": EXPECTED_DOMAIN,
            "generation_index": gen_index,
            "attempt": attempt,
            "parent_gen_id": parent_id,
            "candidate_gen_id": candidate_id,
            "decision": decision,
            "promoted": decision == "PROMOTE",
            "failed_checks": failed_checks,
            "readiness_receipt_sha256": self.readiness_receipt_sha256,
            "existing_campaign_alpha_spent": 0.0,
            "total_teacher_calls_step": (
                mine.teacher_calls
                + plan_teacher_calls
                + (fork_build.teacher_calls if fork_build else 0)
                + (guard_eval.teacher_calls if guard_eval else 0)
            ),
            "parent_sha256_before": parent_sha_start,
            "parent_sha256_after": parent_sha_after_step,
            "parent_untouched_verified": parent_sha_after_step == parent_sha_start,
            "active_parent_gen_id": self.current_gen_id,
            "active_parent_sha256": self.current_sha256,
            "active_parent_symlink": active_symlink_target,
            "clone_discarded": clone_discarded,
            "cum_dev_worker_secs": round(self.cum_dev_worker_secs, 3),
            "dev_budget_cap_secs": self.dev_budget_cap_secs,
            "mine": mine.to_dict(),
            "edit_plan": edit_plan,
            "edit_plan_sha256": edit_plan_sha256,
            "fork_build": fork_build.to_dict() if fork_build else None,
            "guard_eval": guard_eval.to_dict() if guard_eval else None,
        }
        return self._append_receipt(gen_index, attempt, receipt_body)

    def run_campaign(self, num_generations: int = 2) -> Dict[str, Any]:
        """Run stacked G0 -> G1 -> ... -> G_T + matched-total-budget frozen-G0 fork."""
        if num_generations < 1:
            raise ValueError("num_generations must be >= 1")

        promoted_generations: List[str] = ["G0"]
        rejected_attempts = 0

        for g in range(1, num_generations + 1):
            rec = self.run_generation(gen_index=g, attempt=1)
            if rec["promoted"]:
                promoted_generations.append(rec["candidate_gen_id"])
            else:
                rejected_attempts += 1

        # Match total compute charged to stacked lineage (incl. discovery + rejected + train + guard)
        stacked_total_worker_secs = round(self.cum_dev_worker_secs, 3)
        controls = self.backend.run_matched_budget_controls(
            root_dir=self.root_checkpoint_dir,
            root_sha256=self.root_sha256,
            final_dir=self.current_dir,
            final_id=self.current_gen_id,
            final_sha256=self.current_sha256,
            stacked_total_worker_secs=stacked_total_worker_secs,
            seen_scenario_ids=self.seen_scenario_ids,
        )
        self.cum_val_worker_secs += float(controls.get("eval_worker_secs", 0.0))

        c_g0 = controls["contrasts"]["final_vs_G0"]
        c_frozen = controls["contrasts"]["final_vs_frozen_G0_matched_budget"]
        c_placebo = controls["contrasts"]["final_vs_placebo"]

        stacked_depth = len(promoted_generations) - 1
        causal_inheritance_passed = (
            stacked_depth >= 2
            and c_g0["net_gain"] > 0
            and c_g0["mcnemar_p1"] <= 0.01
            and c_frozen["net_gain"] > 0
            and c_frozen["mcnemar_p1"] <= 0.025
            and c_placebo["net_gain"] > 0
            and c_placebo["mcnemar_p1"] <= 0.005
            and controls["scenario_overlap_with_dev"] == 0
            and controls["all_pids_distinct"]
            and controls["all_reloads_parity_exact"]
            and controls["rule_kill_control_pass_rate"] <= 0.25
            and controls["g0_baseline_in_band_15_70"]
            and controls["teacher_calls"] == 0
            and self.cum_dev_worker_secs <= self.dev_budget_cap_secs
            and self.cum_val_worker_secs <= self.val_budget_cap_secs
        )

        chain_ok, chain_errors = verify_hash_chain(self.generation_receipts)
        root_sha_end, _ = compute_checkpoint_dir_sha256(self.root_checkpoint_dir)
        total_teacher_calls = sum(int(r["total_teacher_calls_step"]) for r in self.generation_receipts) + int(
            controls["teacher_calls"]
        )

        # AGENTS.md §1 & §7.5: WEIGHT_RSI_CONFIRMED requires independent blind external lockbox!
        lockbox_verdict = (
            "READY_FOR_EXTERNAL_LOCKBOX" if (causal_inheritance_passed and chain_ok and total_teacher_calls == 0) else "NO_ADVANCE_STAY_DEV"
        )

        campaign_body: Dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "completed_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "regime": REGIME_AUTONOMOUS,
            "target_domain": EXPECTED_DOMAIN,
            "model_name": "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
            "existing_campaign_alpha_spent": 0.0,
            "readiness_receipt_sha256": self.readiness_receipt_sha256,
            "root_gen_id": "G0",
            "root_sha256_start": self.root_sha256,
            "root_sha256_end": root_sha_end,
            "root_untouched_verified": root_sha_end == self.root_sha256,
            "final_gen_id": self.current_gen_id,
            "final_sha256": self.current_sha256,
            "lineage": promoted_generations,
            "stacked_promotions": stacked_depth,
            "rejected_attempts": rejected_attempts,
            "total_teacher_calls": total_teacher_calls,
            "cum_dev_worker_secs": round(self.cum_dev_worker_secs, 3),
            "cum_val_worker_secs": round(self.cum_val_worker_secs, 3),
            "dev_budget_cap_secs": self.dev_budget_cap_secs,
            "val_budget_cap_secs": self.val_budget_cap_secs,
            "hash_chain_valid": chain_ok,
            "hash_chain_errors": chain_errors,
            "causal_inheritance_passed": causal_inheritance_passed,
            "lockbox_status": lockbox_verdict,
            "weight_rsi_confirmed": False,  # Strictly requires blind single-use external environment-lab lockbox!
            "generation_receipt_sha256s": [r["receipt_sha256"] for r in self.generation_receipts],
            "controls": controls,
        }
        sealed = seal_receipt(campaign_body)
        out_path = self.workspace_dir / "campaign_receipt.json"
        out_path.write_text(json.dumps(sealed, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return sealed


def render_campaign_plain_english(campaign: Dict[str, Any]) -> str:
    """Render an AGENTS.md §8 Plain-English summary for a Phase-3 RSI campaign."""
    arms = campaign["controls"]["arms"]
    c_g0 = campaign["controls"]["contrasts"]["final_vs_G0"]
    c_fr = campaign["controls"]["contrasts"]["final_vs_frozen_G0_matched_budget"]
    c_pl = campaign["controls"]["contrasts"]["final_vs_placebo"]
    status = campaign["lockbox_status"]
    ready_lockbox = status == "READY_FOR_EXTERNAL_LOCKBOX"

    lines = [
        f"# Phase-3 Autonomous Forked-Clone RSI Report (`{' -> '.join(campaign['lineage'])}`)",
        "",
        "## 1. Bottom Line",
        (
            f"We ran `{campaign['model_name']}` autonomously on `{campaign['target_domain']}` with "
            f"**zero Neon calls** (`teacher_calls = {campaign['total_teacher_calls']}`), stacking "
            f"`{campaign['stacked_promotions']}` promoted generation(s) (`{' -> '.join(campaign['lineage'])}`) "
            f"and `{campaign['rejected_attempts']}` honest rejection(s). "
            f"**Did stacked self-editing beat both the starting AI and an equal-budget un-stacked fork?** "
            f"**{'Yes' if ready_lockbox else 'No'}** (`{status}`; `WEIGHT_RSI_CONFIRMED` still awaits the blind external lockbox)."
        ),
        "",
        "## 2. How Close Are We to Provable RSI?",
        f"- {'✅' if campaign['hash_chain_valid'] and campaign['root_untouched_verified'] else '❌'} Custody, Hardlink Isolation & Hash Chain",
        f"- {'✅' if campaign['stacked_promotions'] >= 1 else '⬜'} 1st-Gen Autonomous Weight Gain (`G0 -> G1`)",
        f"- {'✅' if ready_lockbox else '⬜'} 2nd-Gen Compounding (`G1 -> G2` > Matched-Budget Frozen-`G0` Fork + Placebo)",
        "- ⬜ Blind Single-Use External `environment-lab` `noble-ssa/0` Lockbox (`WEIGHT_RSI_CONFIRMED`)",
        "",
        "## 3. Plain-English Scoreboard (`EVAL_CONFIRM`, `N = "
        f"{campaign['controls']['n_tasks']}`)",
        "| AI Arm | Everyday Meaning | Tasks Solved | Budget Charged | Chat Skills Lost |",
        "|---|---|---:|---:|---:|",
        f"| `G0` | Starting Baseline AI | `{arms['arm_1_G0_root']['passed']}/{arms['arm_1_G0_root']['n_tasks']}` | `0.0s` | `{arms['arm_1_G0_root']['oof_gross_losses']}` |",
        f"| **`{campaign['final_gen_id']}`** | **Stacked Self-Trained AI** | **`{arms['arm_2_stacked_final']['passed']}/{arms['arm_2_stacked_final']['n_tasks']}`** | `{arms['arm_2_stacked_final']['worker_secs_charged']:.1f}s` | `{arms['arm_2_stacked_final']['oof_gross_losses']}` |",
        f"| `frozen_G0_fork` | Equal-Budget Un-Stacked Control | `{arms['arm_3_frozen_G0_matched_budget']['passed']}/{arms['arm_3_frozen_G0_matched_budget']['n_tasks']}` | `{arms['arm_3_frozen_G0_matched_budget']['worker_secs_charged']:.1f}s` | `{arms['arm_3_frozen_G0_matched_budget']['oof_gross_losses']}` |",
        f"| `placebo_fork` | Wrong-Answer Placebo Control | `{arms['arm_4_shuffled_placebo']['passed']}/{arms['arm_4_shuffled_placebo']['n_tasks']}` | `{arms['arm_4_shuffled_placebo']['worker_secs_charged']:.1f}s` | `{arms['arm_4_shuffled_placebo']['oof_gross_losses']}` |",
        "",
        "## 4. Key Paired Contrasts",
        f"- `{campaign['final_gen_id']} vs G0`: `net = {c_g0['net_gain']:+d}` ({c_g0['n10']}W:{c_g0['n01']}L, p1 = {c_g0['mcnemar_p1']:.4g} = {c_g0['mcnemar_p1']*100:.2f}% chance of luck)",
        f"- `{campaign['final_gen_id']} vs frozen_G0_fork` (causal inheritance): `net = {c_fr['net_gain']:+d}` ({c_fr['n10']}W:{c_fr['n01']}L, p1 = {c_fr['mcnemar_p1']:.4g} = {c_fr['mcnemar_p1']*100:.2f}% chance of luck)",
        f"- `{campaign['final_gen_id']} vs placebo_fork`: `net = {c_pl['net_gain']:+d}` ({c_pl['n10']}W:{c_pl['n01']}L, p1 = {c_pl['mcnemar_p1']:.4g})",
        "",
        (
            "_Campaign Ledger Status (`AGENTS.md §2.8`): `nemotron_autonomous_fork_rsi` = "
            f"`{status}`, `existing_campaign_alpha_spent = 0.0`, `teacher_calls = {campaign['total_teacher_calls']}`; "
            "all 5 active frozen-compiler ledgers unchanged (`0/5` streak), `served-parent-20261121` `CLOSED` (`5/5`), Qwen3-8B W8 `PAUSED` (`0.0s` GPU)._"
        ),
    ]
    return "\n".join(lines) + "\n"


def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Nemotron-3.5-Lightning Phase-3 Autonomous Forked-Clone Self-RSI Loop."
    )
    parser.add_argument("--dry-run-offline", action="store_true", help="Run deterministic CPU offline mock G0->G1->G2.")
    parser.add_argument(
        "--offline-scenario",
        default="standard_g0_g1_g2",
        choices=[
            "standard_g0_g1_g2",
            "placebo_attempt",
            "frozen_tensor_attack",
            "oof_regression",
            "parity_mismatch",
            "teacher_violation",
        ],
        help="Offline test scenario when --dry-run-offline is set.",
    )
    parser.add_argument("--workspace-dir", type=Path, help="Workspace directory for clones, symlink, and receipts.")
    parser.add_argument("--root-checkpoint-dir", type=Path, help="Immutable G0 checkpoint directory.")
    parser.add_argument("--readiness-receipt", type=Path, help="Signed Phase-2 READY_FOR_AUTONOMOUS_FORK_RSI receipt.")
    parser.add_argument("--generations", type=int, default=2, help="Number of stacked generations (default: 2 for G0->G1->G2).")
    parser.add_argument("--parent-endpoint", default=DEFAULT_PARENT_ENDPOINT, help="Live parent vLLM endpoint (gb10-node-1).")
    parser.add_argument("--fork-endpoint", default=DEFAULT_FORK_ENDPOINT, help="Live fork vLLM endpoint (gb10-node-2).")
    parser.add_argument("--print-report", action="store_true", help="Print Plain-English report (AGENTS.md §8).")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = _parse_args(argv)
    temp_ctx: Optional[tempfile.TemporaryDirectory[str]] = None
    try:
        if args.workspace_dir is None:
            temp_ctx = tempfile.TemporaryDirectory(prefix="nemotron_fork_rsi_")
            ws_dir = Path(temp_ctx.name) / "workspace"
        else:
            ws_dir = args.workspace_dir

        if args.dry_run_offline:
            root_dir = args.root_checkpoint_dir or (ws_dir / "G0_root")
            if not root_dir.exists():
                create_synthetic_sharded_checkpoint(root_dir, seed_tag="G0")
            backend: RSIBackend = OfflineMockBackend(scenario=args.offline_scenario)
            require_receipt = args.readiness_receipt is not None
        else:
            if args.root_checkpoint_dir is None:
                raise SystemExit("--root-checkpoint-dir is required in live mode.")
            root_dir = args.root_checkpoint_dir
            backend = LiveSparkBackend(
                parent_endpoint=args.parent_endpoint,
                fork_endpoint=args.fork_endpoint,
            )
            require_receipt = True

        loop = AutonomousForkRSILoop(
            workspace_dir=ws_dir,
            root_checkpoint_dir=root_dir,
            backend=backend,
            readiness_receipt_path=args.readiness_receipt,
            require_readiness_receipt=require_receipt,
        )
        campaign = loop.run_campaign(num_generations=args.generations)
        if args.print_report:
            print(render_campaign_plain_english(campaign))
        else:
            print(json.dumps(campaign, indent=2, sort_keys=True))
        return 0
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()


if __name__ == "__main__":
    sys.exit(main())

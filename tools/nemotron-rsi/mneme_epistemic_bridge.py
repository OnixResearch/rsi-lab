#!/usr/bin/env python3
"""Mneme Epistemic Loop Bridge for rsi-lab (`mneme@f04cfc29+`).

Turns Mneme from a write-only Vault Note archive into an active epistemic reasoning
layer wired into Lattice DAGs and `MetaImproverProgram` (`M_t`):
  1. Structured `mneme.lab-run.v1` ingestion (`mneme lab ingest` + `mneme lab frontier`)
     strictly from aggregate epoch receipts (ZERO VAL/EVAL/lockbox trajectory inspection).
  2. Quantitative metric-bound verification (`mneme memory check-bounds --strict`).
  3. Pearl Rung 2-3 backdoor/d-separation causal auditing (`mneme memory causal-audit --strict`).
  4. ALBI Horn-clause rule induction (`mneme memory induce-rules`) over multi-epoch
     aggregate outcomes to generate a bounded read-only epistemic brief for `M_t`.
  5. Exact-rational VOI experiment ranking (`mneme memory plan-experiments`).
  6. O(1) Copy-on-Write epistemic branches (`mneme branch create/diff/merge/abort`).
  7. Versioned procedural playbooks (`mneme playbook create/list`).
  8. Declarative AsciiDoc `[mneme]` epistemic block emitter verified by `mneme check --strict`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

DEFAULT_SCOPE = "project:rsi-lab"
DEFAULT_LAB_NAME = "rsi-lab"
DEFAULT_TARGET_REPO = "OnixResearch/rsi-lab"

# Strictly aggregate receipt filenames — NEVER read VAL/EVAL/lockbox trajectory JSONLs.
ALLOWED_AGGREGATE_RECEIPTS = frozenset({
    "epoch_eval_receipt.json",
    "epoch_final_verdict.json",
    "search_frontier_summary.json",
    "train_epoch_receipt.json",
    "meta_eval_receipt.json",
    "propose_frontier_summary.json",
    "frontier_split_summary.json",
    "epoch_merkle_capsule.json",
})


@dataclass(frozen=True)
class EpochAggregate:
    epoch_dir_name: str
    epoch_id: str
    verdict: str
    hold_reason: str
    eval_total: int
    max_trunc_rate: float
    think_hits: int
    anchor_losses: int
    anchor_total: int
    dev_gpu_secs: float
    val_gpu_secs: float
    admitted_new_slots: tuple[int, ...]
    admitted_frozen_slots: tuple[int, ...] | None
    cluster_specialist: bool
    g_next_fix_rows: int
    frozen_fix_rows: int
    vs_parent_w: int
    vs_parent_l: int
    vs_g0_w: int
    vs_g0_l: int
    vs_frozen_w: int
    vs_frozen_l: int
    vs_pl_shuf_w: int
    vs_pl_shuf_l: int
    vs_pl_wrong_w: int
    vs_pl_wrong_l: int
    ca_admit_count: int
    winning_domains: tuple[str, ...]
    early_stop_reason: str | None
    mantle_castore_roots: int
    verdict_blob_blake3: str
    capsule_merkle_blake3: str


def _det_record_id_hex(seed: str) -> str:
    return hashlib.blake2b(seed.encode("utf-8"), digest_size=16).hexdigest()


def _load_json_if_exists(path: pathlib.Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    if path.name not in ALLOWED_AGGREGATE_RECEIPTS:
        raise ValueError(f"refusing non-aggregate file read: {path.name}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return {}
    return data


def load_epoch_aggregate(
    epoch_dir: pathlib.Path,
    history_by_epoch_id: Mapping[str, Mapping[str, Any]] | None = None,
) -> EpochAggregate:
    """Load strictly aggregate metrics from one completed meta_epoch directory."""
    eval_rec = _load_json_if_exists(epoch_dir / "epoch_eval_receipt.json")
    final_rec = _load_json_if_exists(epoch_dir / "epoch_final_verdict.json")
    search_rec = _load_json_if_exists(epoch_dir / "search_frontier_summary.json")
    capsule_rec = _load_json_if_exists(epoch_dir / "epoch_merkle_capsule.json")

    epoch_id = str(
        eval_rec.get("epoch_id")
        or capsule_rec.get("epoch_id")
        or epoch_dir.name
    )
    hist = (history_by_epoch_id or {}).get(epoch_id, {})

    verdict = str(final_rec.get("verdict") or eval_rec.get("pre_lockbox_verdict") or "HOLD")
    hold_reason = str(
        final_rec.get("hold_reason")
        or eval_rec.get("early_stop_reason")
        or eval_rec.get("pre_lockbox_hold_reason")
        or "NONE"
    )
    early_stop = eval_rec.get("early_stop_reason")

    ca_gates = eval_rec.get("ca_paired_gate_receipts") or {}
    contrasts = eval_rec.get("contrasts") or {}

    def _wl(key: str) -> tuple[int, int]:
        src = ca_gates.get(key) or contrasts.get(key) or {}
        return int(src.get("wins", 0)), int(src.get("losses", 0))

    vp_w, vp_l = _wl("vs_parent")
    vg_w, vg_l = _wl("vs_g0")
    vf_w, vf_l = _wl("vs_frozen")
    vs_w, vs_l = _wl("vs_pl_shuf")
    vw_w, vw_l = _wl("vs_pl_wrong")
    ca_admit_count = sum(
        1 for k in ("vs_parent", "vs_g0", "vs_frozen", "vs_pl_shuf", "vs_pl_wrong")
        if bool((ca_gates.get(k) or {}).get("admit", False))
    )

    anchors = eval_rec.get("anchor_results") or []
    anchor_losses = sum(int(a.get("paired_losses", 0)) for a in anchors if isinstance(a, dict))
    anchor_total = sum(int(a.get("total_tasks", 0)) for a in anchors if isinstance(a, dict))

    admitted_new = tuple(int(x) for x in (eval_rec.get("admitted_new_slots") or []))
    raw_frz = eval_rec.get("admitted_frozen_slots")
    admitted_frz = tuple(int(x) for x in raw_frz) if raw_frz is not None else None

    ca_store = final_rec.get("noble_ca_store") or {}
    dev_secs = float(hist.get("dev_gpu_secs", 0.0) or 0.0)
    val_secs = float(eval_rec.get("val_gpu_secs", hist.get("val_gpu_secs", 0.0)) or 0.0)
    eval_total = int(
        eval_rec.get("eval_total")
        or (ca_gates.get("vs_parent") or {}).get("n", 0)
        or 0
    )

    return EpochAggregate(
        epoch_dir_name=epoch_dir.name,
        epoch_id=epoch_id,
        verdict=verdict,
        hold_reason=hold_reason,
        eval_total=eval_total,
        max_trunc_rate=float(eval_rec.get("max_trunc_rate", 0.0) or 0.0),
        think_hits=int(eval_rec.get("think_hits", 0) or 0),
        anchor_losses=anchor_losses,
        anchor_total=anchor_total,
        dev_gpu_secs=dev_secs,
        val_gpu_secs=val_secs,
        admitted_new_slots=admitted_new,
        admitted_frozen_slots=admitted_frz,
        cluster_specialist=bool(eval_rec.get("cluster_specialist", False)),
        g_next_fix_rows=int(search_rec.get("g_next_fix_rows", 0) or 0),
        frozen_fix_rows=int(search_rec.get("frozen_fix_rows", 0) or 0),
        vs_parent_w=vp_w,
        vs_parent_l=vp_l,
        vs_g0_w=vg_w,
        vs_g0_l=vg_l,
        vs_frozen_w=vf_w,
        vs_frozen_l=vf_l,
        vs_pl_shuf_w=vs_w,
        vs_pl_shuf_l=vs_l,
        vs_pl_wrong_w=vw_w,
        vs_pl_wrong_l=vw_l,
        ca_admit_count=ca_admit_count,
        winning_domains=tuple(str(d) for d in (eval_rec.get("winning_domains") or [])),
        early_stop_reason=str(early_stop) if early_stop else None,
        mantle_castore_roots=int(ca_store.get("mantle_castore_roots", 0) or 0),
        verdict_blob_blake3=str(ca_store.get("verdict_blob_blake3", "")),
        capsule_merkle_blake3=str(
            ca_store.get("epoch_merkle_capsule_blake3")
            or capsule_rec.get("capsule_merkle_blake3")
            or ""
        ),
    )


def map_verdict_to_lab_outcome(agg: EpochAggregate) -> str:
    """Map rsi-lab epoch outcome onto mneme.lab-run.v1 LabOutcome vocabulary."""
    if agg.verdict.upper() in ("PROMOTE", "WEIGHT_RSI_CONFIRMED"):
        return "verified"
    if agg.hold_reason == "INSTRUMENT_DEFECT" or agg.anchor_losses > 0:
        return "falsified"
    if agg.hold_reason == "STOP_DEV_NO_REPAIR_GAIN":
        return "inconclusive"
    return "inconclusive"


def build_lab_run_bundle(
    agg: EpochAggregate,
    out_dir: pathlib.Path,
    *,
    target_repo: str = DEFAULT_TARGET_REPO,
    target_rev: str = "HEAD",
    suite_id: str | None = None,
) -> pathlib.Path:
    """Materialize a self-contained `mneme.lab-run.v1` directory with COMPLETE marker."""
    out_dir.mkdir(parents=True, exist_ok=True)
    suite = suite_id or f"open-ended-meta-rsi/{agg.epoch_dir_name}"
    outcome = map_verdict_to_lab_outcome(agg)

    inputs = {
        "schema": "rsi-lab.inputs.v1",
        "suite_id": suite,
        "target_repo": target_repo,
        "target_rev": target_rev,
        "epoch_dir": agg.epoch_dir_name,
        "epoch_id": agg.epoch_id,
        "regime": "sleep_consolidation",
        "teacher_calls": 0,
        "eval_total": agg.eval_total,
    }
    results = {
        "schema": "rsi-lab.report.v1",
        "suite_id": suite,
        "outcome": outcome,
        "verdict": agg.verdict,
        "hold_reason": agg.hold_reason,
        "metrics": {
            "eval_total": agg.eval_total,
            "max_trunc_rate": agg.max_trunc_rate,
            "think_hits": agg.think_hits,
            "anchor_losses": agg.anchor_losses,
            "anchor_total": agg.anchor_total,
            "dev_gpu_secs": agg.dev_gpu_secs,
            "val_gpu_secs": agg.val_gpu_secs,
            "g_next_fix_rows": agg.g_next_fix_rows,
            "frozen_fix_rows": agg.frozen_fix_rows,
            "cluster_specialist": agg.cluster_specialist,
            "admitted_new_slot_count": len(agg.admitted_new_slots),
            "admitted_frozen_slot_count": (
                len(agg.admitted_frozen_slots)
                if agg.admitted_frozen_slots is not None
                else -1
            ),
            "ca_admit_count": agg.ca_admit_count,
            "vs_parent": {"wins": agg.vs_parent_w, "losses": agg.vs_parent_l},
            "vs_g0": {"wins": agg.vs_g0_w, "losses": agg.vs_g0_l},
            "vs_frozen": {"wins": agg.vs_frozen_w, "losses": agg.vs_frozen_l},
            "vs_pl_shuf": {"wins": agg.vs_pl_shuf_w, "losses": agg.vs_pl_shuf_l},
            "vs_pl_wrong": {"wins": agg.vs_pl_wrong_w, "losses": agg.vs_pl_wrong_l},
            "winning_domains": list(agg.winning_domains),
            "mantle_castore_roots": agg.mantle_castore_roots,
        },
        "digests": {
            "verdict_blob_blake3": agg.verdict_blob_blake3,
            "capsule_merkle_blake3": agg.capsule_merkle_blake3,
        },
    }
    summary = (
        f"# {agg.epoch_dir_name} ({agg.epoch_id})\n\n"
        f"- Verdict: `{agg.verdict}` (`{agg.hold_reason}`) -> Mneme lab outcome `{outcome}`\n"
        f"- Contrasts (n={agg.eval_total}): parent `+{agg.vs_parent_w}W:{agg.vs_parent_l}L`, "
        f"frozen `+{agg.vs_frozen_w}W:{agg.vs_frozen_l}L`, "
        f"pl_shuf `+{agg.vs_pl_shuf_w}W:{agg.vs_pl_shuf_l}L`, "
        f"pl_wrong `+{agg.vs_pl_wrong_w}W:{agg.vs_pl_wrong_l}L`, "
        f"CA admits `{agg.ca_admit_count}/5`\n"
        f"- Hygiene: trunc `{agg.max_trunc_rate:.4f}`, think_hits `{agg.think_hits}`, "
        f"anchor_losses `{agg.anchor_losses}/{agg.anchor_total}`\n"
    )
    (out_dir / "inputs.json").write_text(json.dumps(inputs, indent=2, sort_keys=True), encoding="utf-8")
    (out_dir / "results.json").write_text(json.dumps(results, indent=2, sort_keys=True), encoding="utf-8")
    (out_dir / "summary.md").write_text(summary, encoding="utf-8")
    (out_dir / "COMPLETE").write_text("", encoding="utf-8")
    return out_dir


def _run_mneme(
    args: Sequence[str],
    *,
    mneme_bin: str = "mneme",
    allowed_rcs: Sequence[int] = (0,),
) -> tuple[int, str, str]:
    proc = subprocess.run(
        [mneme_bin, *args],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode not in allowed_rcs:
        raise RuntimeError(
            f"mneme {' '.join(args)} failed (rc={proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}"
        )
    return proc.returncode, proc.stdout, proc.stderr


def ingest_epoch_to_mneme(
    agg: EpochAggregate,
    vault_root: pathlib.Path,
    *,
    scope: str = DEFAULT_SCOPE,
    lab: str = DEFAULT_LAB_NAME,
    target_repo: str = DEFAULT_TARGET_REPO,
    target_rev: str = "HEAD",
    flake_lock: pathlib.Path | None = None,
    actor: str = "rsi-epistemic-bridge",
    mneme_bin: str = "mneme",
) -> dict[str, Any]:
    """Atomically & idempotently ingest one EpochAggregate via `mneme lab ingest`."""
    with tempfile.TemporaryDirectory(prefix=f"mneme-lab-{agg.epoch_dir_name}-") as td:
        bundle_dir = build_lab_run_bundle(
            agg,
            pathlib.Path(td) / agg.epoch_dir_name,
            target_repo=target_repo,
            target_rev=target_rev,
        )
        cmd = [
            "lab",
            "ingest",
            "--lab",
            lab,
            "--suite",
            f"open-ended-meta-rsi/{agg.epoch_dir_name}",
            "--target-repo",
            target_repo,
            "--target-rev",
            target_rev,
            "--scope",
            scope,
            "--actor",
            actor,
            "--idempotency-key",
            f"rsi-lab-ingest-{agg.epoch_dir_name}-{agg.epoch_id}",
        ]
        if flake_lock is not None and flake_lock.is_file():
            cmd.extend(["--flake-lock", str(flake_lock)])
        cmd.extend([str(vault_root), str(bundle_dir)])
        _, out, _ = _run_mneme(cmd, mneme_bin=mneme_bin)
        return json.loads(out)


def check_epoch_metric_bounds(
    agg: EpochAggregate,
    vault_root: pathlib.Path,
    *,
    scope: str = DEFAULT_SCOPE,
    max_trunc_cap: float = 0.05,
    max_dev_gpu_secs: float = 7200.0,
    max_val_gpu_secs: float = 7200.0,
    strict: bool = True,
    mneme_bin: str = "mneme",
) -> dict[str, Any]:
    """Run `mneme memory check-bounds` over epoch compute & instrument hygiene caps."""
    ent = agg.epoch_dir_name
    bounds = [
        {
            "record_id": _det_record_id_hex(f"bound:{ent}:max_trunc_rate"),
            "entity": ent,
            "metric": "max_trunc_rate",
            "op": {"op": "le"},
            "threshold": {"mantissa": int(round(max_trunc_cap * 10000)), "scale": 4, "unit": "ratio"},
            "regime": None,
        },
        {
            "record_id": _det_record_id_hex(f"bound:{ent}:dev_gpu_secs"),
            "entity": ent,
            "metric": "dev_gpu_secs",
            "op": {"op": "le"},
            "threshold": {"mantissa": int(round(max_dev_gpu_secs * 100)), "scale": 2, "unit": "s"},
            "regime": None,
        },
        {
            "record_id": _det_record_id_hex(f"bound:{ent}:val_gpu_secs"),
            "entity": ent,
            "metric": "val_gpu_secs",
            "op": {"op": "le"},
            "threshold": {"mantissa": int(round(max_val_gpu_secs * 100)), "scale": 2, "unit": "s"},
            "regime": None,
        },
        {
            "record_id": _det_record_id_hex(f"bound:{ent}:anchor_losses"),
            "entity": ent,
            "metric": "anchor_losses",
            "op": {"op": "le"},
            "threshold": {"mantissa": 0, "scale": 0, "unit": "count"},
            "regime": None,
        },
        {
            "record_id": _det_record_id_hex(f"bound:{ent}:think_hits"),
            "entity": ent,
            "metric": "think_hits",
            "op": {"op": "le"},
            "threshold": {"mantissa": 0, "scale": 0, "unit": "count"},
            "regime": None,
        },
    ]
    observations = [
        {
            "record_id": _det_record_id_hex(f"obs:{ent}:max_trunc_rate"),
            "entity": ent,
            "metric": "max_trunc_rate",
            "observed": {"mantissa": int(round(agg.max_trunc_rate * 10000)), "scale": 4, "unit": "ratio"},
            "regime": None,
            "from_oracle_verdict": True,
        },
        {
            "record_id": _det_record_id_hex(f"obs:{ent}:dev_gpu_secs"),
            "entity": ent,
            "metric": "dev_gpu_secs",
            "observed": {"mantissa": int(round(agg.dev_gpu_secs * 100)), "scale": 2, "unit": "s"},
            "regime": None,
            "from_oracle_verdict": True,
        },
        {
            "record_id": _det_record_id_hex(f"obs:{ent}:val_gpu_secs"),
            "entity": ent,
            "metric": "val_gpu_secs",
            "observed": {"mantissa": int(round(agg.val_gpu_secs * 100)), "scale": 2, "unit": "s"},
            "regime": None,
            "from_oracle_verdict": True,
        },
        {
            "record_id": _det_record_id_hex(f"obs:{ent}:anchor_losses"),
            "entity": ent,
            "metric": "anchor_losses",
            "observed": {"mantissa": agg.anchor_losses, "scale": 0, "unit": "count"},
            "regime": None,
            "from_oracle_verdict": True,
        },
        {
            "record_id": _det_record_id_hex(f"obs:{ent}:think_hits"),
            "entity": ent,
            "metric": "think_hits",
            "observed": {"mantissa": agg.think_hits, "scale": 0, "unit": "count"},
            "regime": None,
            "from_oracle_verdict": True,
        },
    ]
    with tempfile.TemporaryDirectory(prefix="mneme-bounds-") as td:
        bp = pathlib.Path(td) / "bounds.json"
        op = pathlib.Path(td) / "obs.json"
        bp.write_text(json.dumps(bounds), encoding="utf-8")
        op.write_text(json.dumps(observations), encoding="utf-8")
        cmd = [
            "memory",
            "check-bounds",
            "--root",
            str(vault_root),
            "--scope",
            scope,
            "--bounds-json",
            str(bp),
            "--observations-json",
            str(op),
        ]
        if strict:
            cmd.append("--strict")
        rc, out, _ = _run_mneme(cmd, mneme_bin=mneme_bin, allowed_rcs=(0, 2))
        report = json.loads(out)
        report["exit_code"] = rc
        report["passed"] = rc == 0
        return report


def audit_epoch_causality(
    agg: EpochAggregate,
    vault_root: pathlib.Path,
    *,
    scope: str = DEFAULT_SCOPE,
    strict: bool = True,
    mneme_bin: str = "mneme",
) -> dict[str, Any]:
    """Run Pearl Rung 2-3 `mneme memory causal-audit` on `warm_start_g2 -> eval_pass`.

    Detects open backdoor confounds whenever slot cardinality or training steps
    differ between `G_next` and `frozen_G0` (as in `ep28`/`ep30` 1-vs-2 specialist asymmetry).
    """
    symmetric_slots = (
        agg.admitted_frozen_slots is not None
        and len(agg.admitted_new_slots) == len(agg.admitted_frozen_slots)
    )
    graph: dict[str, Any] = {
        "observed": [
            "warm_start_g2",
            "dev_repair_yield",
            "slot_cardinality",
            "eval_pass",
        ],
        "unobserved": [],
        "causes": [
            ["warm_start_g2", "eval_pass"],
            ["dev_repair_yield", "warm_start_g2"],
            ["dev_repair_yield", "slot_cardinality"],
            ["slot_cardinality", "eval_pass"],
        ],
        "confounds": [],
        "unobserved_confounders": [],
        "interventions": [],
        "adjustments": [],
    }
    adjusted = ["slot_cardinality"] if symmetric_slots else []
    with tempfile.TemporaryDirectory(prefix="mneme-causal-") as td:
        gp = pathlib.Path(td) / "graph.json"
        gp.write_text(json.dumps(graph), encoding="utf-8")
        cmd = [
            "memory",
            "causal-audit",
            "--root",
            str(vault_root),
            "--scope",
            scope,
            "--treatment",
            "warm_start_g2",
            "--outcome",
            "eval_pass",
            "--graph-json",
            str(gp),
        ]
        for cov in adjusted:
            cmd.extend(["--adjusted", cov])
        if strict:
            cmd.append("--strict")
        rc, out, _ = _run_mneme(cmd, mneme_bin=mneme_bin, allowed_rcs=(0, 2))
        report = json.loads(out)
        report["exit_code"] = rc
        report["symmetric_slots"] = symmetric_slots
        report["passed"] = rc == 0
        return report


def induce_epistemic_rules(
    epochs: Sequence[EpochAggregate],
    vault_root: pathlib.Path,
    *,
    scope: str = DEFAULT_SCOPE,
    mneme_bin: str = "mneme",
) -> dict[str, Any]:
    """Run Mneme ALBI Horn-clause induction (`mneme memory induce-rules`) over aggregate epochs.

    Returns symbolic rules explaining when `G_next` outperforms matched `frozen_G0`
    so `M_t` (`propose_frontier_strategy` / `plan_training_recipe`) can query
    structured causal memory instead of flat 1-epoch counters.
    """
    positives: list[str] = []
    negatives: list[str] = []
    background: list[str] = []

    for agg in epochs:
        if agg.eval_total <= 0:
            continue
        ep_atom = agg.epoch_dir_name.replace("-", "_")
        if agg.vs_frozen_w > agg.vs_frozen_l:
            positives.append(f"beats_frozen({ep_atom})")
        elif agg.vs_frozen_l > agg.vs_frozen_w:
            negatives.append(f"beats_frozen({ep_atom})")

        if agg.cluster_specialist:
            background.append(f"has_cluster_specialist({ep_atom})")
        else:
            background.append(f"single_shared_adapter({ep_atom})")

        if agg.admitted_frozen_slots is not None and len(agg.admitted_new_slots) >= len(agg.admitted_frozen_slots):
            background.append(f"matched_or_more_slots({ep_atom})")
        else:
            background.append(f"fewer_slots_than_frozen({ep_atom})")

        if agg.g_next_fix_rows >= max(agg.frozen_fix_rows, 1):
            background.append(f"repair_yield_at_least_frozen({ep_atom})")
        else:
            background.append(f"repair_yield_below_frozen({ep_atom})")

        if agg.max_trunc_rate <= 0.05:
            background.append(f"trunc_within_cap({ep_atom})")
        else:
            background.append(f"trunc_exceeded({ep_atom})")

        if agg.vs_parent_w >= 4 and agg.vs_parent_w > agg.vs_parent_l:
            background.append(f"strong_parent_lift({ep_atom})")

    if not positives:
        return {"induced_rules": [], "positives": 0, "negatives": len(negatives), "skipped": "no_positives"}

    with tempfile.TemporaryDirectory(prefix="mneme-albi-") as td:
        ex_path = pathlib.Path(td) / "examples.json"
        ex_path.write_text(
            json.dumps({"positives": positives, "negatives": negatives, "background": background}, indent=2),
            encoding="utf-8",
        )
        _, out, _ = _run_mneme(
            [
                "memory",
                "induce-rules",
                "--scope",
                scope,
                "--examples-json",
                str(ex_path),
                "--max-body-literals",
                "2",
                "--max-rules",
                "6",
                str(vault_root),
            ],
            mneme_bin=mneme_bin,
        )
        data = json.loads(out)
        data["positives_count"] = len(positives)
        data["negatives_count"] = len(negatives)
        data["background_count"] = len(background)
        return data


def plan_crucial_experiments(
    vault_root: pathlib.Path,
    candidates: Sequence[Mapping[str, Any]],
    *,
    scope: str = DEFAULT_SCOPE,
    mneme_bin: str = "mneme",
) -> dict[str, Any]:
    """Rank candidate next-sprint interventions by exact rational VOI (`mneme memory plan-experiments`)."""
    with tempfile.TemporaryDirectory(prefix="mneme-voi-") as td:
        cp = pathlib.Path(td) / "candidates.json"
        cp.write_text(json.dumps(list(candidates), indent=2), encoding="utf-8")
        _, out, _ = _run_mneme(
            [
                "memory",
                "plan-experiments",
                "--root",
                str(vault_root),
                "--scope",
                scope,
                "--candidates-json",
                str(cp),
                "--json",
            ],
            mneme_bin=mneme_bin,
        )
        return json.loads(out)


def branch_create(
    vault_root: pathlib.Path,
    name: str,
    *,
    scope: str = DEFAULT_SCOPE,
    purpose: str = "",
    actor: str = "rsi-epistemic-bridge",
    mneme_bin: str = "mneme",
) -> dict[str, Any]:
    cmd = [
        "branch",
        "create",
        "--workspace",
        str(vault_root),
        "--scope",
        scope,
        "--name",
        name,
        "--actor",
        actor,
        "--json",
    ]
    if purpose:
        cmd.extend(["--purpose", purpose])
    _, out, _ = _run_mneme(cmd, mneme_bin=mneme_bin)
    return json.loads(out)


def branch_diff(
    vault_root: pathlib.Path,
    branch: str,
    *,
    scope: str = DEFAULT_SCOPE,
    mneme_bin: str = "mneme",
) -> dict[str, Any]:
    _, out, _ = _run_mneme(
        [
            "branch",
            "diff",
            "--workspace",
            str(vault_root),
            "--branch",
            branch,
            "--scope",
            scope,
            "--json",
        ],
        mneme_bin=mneme_bin,
    )
    return json.loads(out)


def branch_merge(
    vault_root: pathlib.Path,
    branch: str,
    *,
    scope: str = DEFAULT_SCOPE,
    actor: str = "rsi-epistemic-bridge",
    idempotency_key: str | None = None,
    mneme_bin: str = "mneme",
) -> dict[str, Any]:
    cmd = [
        "branch",
        "merge",
        "--workspace",
        str(vault_root),
        "--branch",
        branch,
        "--scope",
        scope,
        "--actor",
        actor,
        "--json",
    ]
    if idempotency_key:
        cmd.extend(["--idempotency-key", idempotency_key])
    _, out, _ = _run_mneme(cmd, mneme_bin=mneme_bin)
    return json.loads(out)


def branch_abort(
    vault_root: pathlib.Path,
    branch: str,
    *,
    scope: str = DEFAULT_SCOPE,
    reason: str = "HOLD_epoch_no_promotion",
    actor: str = "rsi-epistemic-bridge",
    mneme_bin: str = "mneme",
) -> dict[str, Any]:
    _, out, _ = _run_mneme(
        [
            "branch",
            "abort",
            "--workspace",
            str(vault_root),
            "--branch",
            branch,
            "--scope",
            scope,
            "--actor",
            actor,
            "--reason",
            reason,
            "--json",
        ],
        mneme_bin=mneme_bin,
    )
    return json.loads(out)


def create_playbook(
    vault_root: pathlib.Path,
    *,
    title: str,
    steps: Sequence[str],
    preconditions: Sequence[str] = (),
    trigger_tags: Sequence[str] = (),
    idempotency_key: str | None = None,
    scope: str = DEFAULT_SCOPE,
    actor: str = "rsi-epistemic-bridge",
    mneme_bin: str = "mneme",
) -> dict[str, Any]:
    cmd = [
        "playbook",
        "create",
        "--workspace",
        str(vault_root),
        "--scope",
        scope,
        "--title",
        title,
        "--actor",
        actor,
        "--json",
    ]
    for tag in trigger_tags:
        cmd.extend(["--trigger-tag", tag])
    for pre in preconditions:
        cmd.extend(["--precondition", pre])
    for step in steps:
        cmd.extend(["--step", step])
    if idempotency_key:
        cmd.extend(["--idempotency-key", idempotency_key])
    _, out, _ = _run_mneme(cmd, mneme_bin=mneme_bin)
    return json.loads(out)


def render_epoch_mneme_adoc_block(
    epochs: Sequence[EpochAggregate],
    *,
    scope: str = "project:rsi-lab-epochs",
    source_label: str = "data/evidence/open_ended_rsi_v58/champion_state.json",
) -> str:
    """Emit a zero-write `mneme check --strict`-verifiable AsciiDoc `[mneme]` block."""
    lines = [
        "[mneme]",
        "----",
        f"scope {scope}",
        "",
        "declare functional epoch_verdict",
        "declare functional trunc_hygiene",
        "declare functional anchor_hygiene",
        "declare functional causal_slot_symmetry",
        "",
    ]
    for agg in epochs:
        ident = agg.epoch_dir_name.replace("-", "_")
        verdict_val = f"{agg.verdict.lower()}-{agg.hold_reason.lower()}".replace("_", "-")
        trunc_val = "clean-zero-trunc" if agg.max_trunc_rate <= 0.0 else (
            "within-cap" if agg.max_trunc_rate <= 0.05 else "exceeded-cap"
        )
        anchor_val = "zero-loss" if agg.anchor_losses == 0 else "regressed"
        if agg.eval_total == 0:
            sym_val = "dev-early-stop"
        elif agg.admitted_frozen_slots is not None and len(agg.admitted_new_slots) == len(agg.admitted_frozen_slots):
            sym_val = "matched-slots"
        else:
            sym_val = "unmatched-slots"

        lines.extend([
            f'propose c_{ident}_verdict: {ident} epoch_verdict {verdict_val} source "{source_label}"',
            f'ratify c_{ident}_verdict by rsi-audit because "Recorded aggregate epoch receipt ({agg.epoch_id})"',
            f'propose c_{ident}_trunc: {ident} trunc_hygiene {trunc_val} source "{source_label}"',
            f'ratify c_{ident}_trunc by rsi-audit because "Measured max_trunc_rate={agg.max_trunc_rate:.4f}"',
            f'propose c_{ident}_anchor: {ident} anchor_hygiene {anchor_val} source "{source_label}"',
            f'ratify c_{ident}_anchor by rsi-audit because "Measured anchor_losses={agg.anchor_losses}/{agg.anchor_total}"',
            f'propose c_{ident}_sym: {ident} causal_slot_symmetry {sym_val} source "{source_label}"',
            f'ratify c_{ident}_sym by rsi-audit because "Admitted new={len(agg.admitted_new_slots)} vs frozen={len(agg.admitted_frozen_slots) if agg.admitted_frozen_slots is not None else -1}"',
            "",
        ])
    lines.append('rule clean_evaluated_epoch(E) :- assertion(E, trunc_hygiene, "clean-zero-trunc", A), assertion(E, anchor_hygiene, "zero-loss", B).')
    lines.append("----")
    return "\n".join(lines) + "\n"


RSI_OPERATIONAL_PLAYBOOKS: tuple[dict[str, Any], ...] = (
    {
        "idempotency_key": "rsi-lab-pb-3spark-systemd-custody-v1",
        "title": "3-Spark Meta-RSI Lattice DAG Launch & Custody",
        "trigger_tags": ["file:workflows/open_ended_meta_rsi_3spark.ncl", "predicate:3spark_launch"],
        "preconditions": [
            "All 3 Sparks reachable via spark-e442 ProxyJump and vllm_dsv41 running cleanly",
            "noble-iroh-store.service active on local host",
            "Stage-0 preregistration committed and pushed to origin/main",
        ],
        "steps": [
            "Run lattice lint --strict workflows/open_ended_meta_rsi_3spark.ncl (must report fatal=0, warnings=0)",
            "Import DAG into each epoch data-dir with lattice import --data-dir <WS>/lattice_data before lattice run --allow-local-effects --record-cassette <WS>",
            "Launch via systemd-run --user --wait with MemoryMax=48G, MemorySwapMax=0, explicit Nix python3+rsync PATH, and unconditional EXIT vllm_dsv41 restore trap",
            "Verify ChampionState.load(verify_files=True) and run mneme-epistemic-audit.ncl post-completion",
        ],
    },
    {
        "idempotency_key": "rsi-lab-pb-noble-nssa-custody-v1",
        "title": "Noble Toolchain & noble-rust-to-nssa Binary Custody",
        "trigger_tags": ["file:crates/rsi-noble-core/Cargo.toml", "predicate:noble_upgrade"],
        "preconditions": [
            "Never push local OnixResearch/noble-lang commits without explicit user permission",
            "Verify existing ~/.local/bin/noble-rust-to-nssa SHA-256 before any Noble rebuild",
        ],
        "steps": [
            "Atomically install rebuilt noble binaries (noble, noble-tools, noble-lower, noble-witness-check, noble-iroh-store, noble-pack, noble-exec, noble-execd) via mktemp + mv",
            "Never delete or overwrite ~/.local/bin/noble-rust-to-nssa (pruned upstream in noble@09a813ea)",
            "Restart noble-iroh-store.service and verify rsi-noble-ca store-info returns status=mantle_store_ready",
        ],
    },
    {
        "idempotency_key": "rsi-lab-pb-causal-slot-symmetry-v1",
        "title": "Symmetric DEV Preflight & Causal Audit Gate for G2->G3",
        "trigger_tags": ["file:tools/nemotron-rsi/open_ended_multidomain.py", "predicate:causal_audit"],
        "preconditions": [
            "Unified decode cap 8192 tokens with 4000-char repair prompt cap (0.0% truncation)",
            "Symmetric RSI_MIN_TRAIN_STEPS=9 across G_next, frozen_G0, and placebo_shuffled",
        ],
        "steps": [
            "Ensure both G_next and frozen_G0 pass identical DEV slot preflight rules and verify matched specialist cardinality before claiming G_next vs frozen_G0 effect",
            "Run mneme_epistemic_bridge.py causal-audit --strict and check-bounds --strict on aggregate epoch receipts (zero VAL/EVAL trajectory reads)",
            "Only fire blind external Tier-3 lockbox when ALL 5/5 Berger IUT contrasts pass p < 0.05 with 0 anchor losses",
        ],
    },
)


def load_epistemic_brief_for_meta(
    brief_path: pathlib.Path,
    *,
    max_rules: int = 4,
) -> dict[str, Any]:
    """Return a compact, strictly aggregate Mneme epistemic brief for `M_t` meta-mutation.

    Contains ONLY symbolic ALBI rules, Pearl causal confound status, and VOI top-1
    recommendation — ZERO VAL/EVAL/lockbox trajectory rows.
    """
    if not brief_path.is_file():
        return {}
    try:
        raw = json.loads(brief_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict):
        return {}
    albi = raw.get("albi_rules") or {}
    rules_out: list[str] = []
    for r in (albi.get("proposedRules") or [])[: max(1, int(max_rules))]:
        head = r.get("head") or {}
        h_pred = str(head.get("predicate", "target"))
        body_parts = []
        for lit in r.get("body") or []:
            atom = lit.get("atom") or {}
            pol = "" if lit.get("polarity", "positive") == "positive" else "not "
            body_parts.append(f"{pol}{atom.get('predicate', '?')}(X0)")
        rec = r.get("receipt") or {}
        cov = int(rec.get("positiveCoveragePpm", 0)) / 10000.0
        fals = int(rec.get("negativeFalsified", 0))
        rules_out.append(f"{h_pred}(X0) :- {', '.join(body_parts)} [cov={cov:.0f}%, fals={fals}]")

    causal_notes: list[str] = []
    for rep in (raw.get("causal") or {}).get("reports") or []:
        paths = rep.get("openBackdoorPaths") or []
        if paths:
            causal_notes.append(f"{rep.get('epoch')}: {paths[0].get('rendered', 'confounded')}")

    voi_ranked = (raw.get("voi_plan") or {}).get("rankedExperiments") or []
    top_voi = voi_ranked[0].get("experimentId") if voi_ranked else None

    return {
        "mneme_ingested_epochs": int((raw.get("ingest") or {}).get("ingested", 0)),
        "albi_rules": rules_out,
        "causal_confounds": causal_notes[-3:],
        "top_voi_intervention": top_voi,
    }


def _load_history_map(evidence_root: pathlib.Path) -> dict[str, dict[str, Any]]:
    cs_path = evidence_root / "champion_state.json"
    if not cs_path.is_file():
        return {}
    cs = json.loads(cs_path.read_text(encoding="utf-8"))
    out: dict[str, dict[str, Any]] = {}
    for row in cs.get("history") or []:
        if isinstance(row, dict) and row.get("epoch_id"):
            out[str(row["epoch_id"])] = row
    return out


def discover_epoch_dirs(
    evidence_root: pathlib.Path,
    epoch_names: Sequence[str] | None = None,
) -> list[pathlib.Path]:
    if epoch_names:
        return [evidence_root / name for name in epoch_names if (evidence_root / name).is_dir()]
    return sorted(
        p for p in evidence_root.glob("meta_epoch_*")
        if p.is_dir() and (p / "epoch_eval_receipt.json").is_file()
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mneme Epistemic Loop Bridge for rsi-lab")
    parser.add_argument("--mneme-bin", default=os.environ.get("FLEET_MNEME_BIN", "mneme"))
    parser.add_argument("--vault", default=os.environ.get("RSI_MNEME_VAULT_DIR", str(pathlib.Path.home() / ".local/share/mneme")))
    parser.add_argument("--scope", default=os.environ.get("RSI_MNEME_SCOPE", DEFAULT_SCOPE))
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_bf = sub.add_parser("backfill-epochs", help="Ingest aggregate epoch receipts into Mneme lab store")
    p_bf.add_argument("--evidence-root", required=True)
    p_bf.add_argument("--epochs", nargs="*", default=None)
    p_bf.add_argument("--target-rev", default="auto", help="Git rev or 'auto' (deterministic per-epoch digest for idempotent replay)")
    p_bf.add_argument("--flake-lock", default=None)

    p_cb = sub.add_parser("check-bounds", help="Run mneme memory check-bounds over one or more epochs")
    p_cb.add_argument("--evidence-root", required=True)
    p_cb.add_argument("--epochs", nargs="+", required=True)
    p_cb.add_argument("--strict", action="store_true")

    p_ca = sub.add_parser("causal-audit", help="Run Pearl Rung 2-3 mneme memory causal-audit over one or more epochs")
    p_ca.add_argument("--evidence-root", required=True)
    p_ca.add_argument("--epochs", nargs="+", required=True)
    p_ca.add_argument("--strict", action="store_true")

    p_ir = sub.add_parser("induce-rules", help="Run ALBI mneme memory induce-rules over multi-epoch aggregates")
    p_ir.add_argument("--evidence-root", required=True)
    p_ir.add_argument("--epochs", nargs="*", default=None)

    p_pb = sub.add_parser("sync-playbooks", help="Idempotently publish pinned operational playbooks to Mneme")

    p_blk = sub.add_parser("emit-mneme-block", help="Print verifiable AsciiDoc [mneme] block for given epochs")
    p_blk.add_argument("--evidence-root", required=True)
    p_blk.add_argument("--epochs", nargs="+", required=True)

    p_voi = sub.add_parser("plan-experiments", help="Rank default or JSON candidate interventions by exact rational VOI")
    p_voi.add_argument("--candidates-json", default=None)

    args = parser.parse_args(list(argv) if argv is not None else None)
    vault = pathlib.Path(args.vault)

    if args.cmd == "backfill-epochs":
        ev_root = pathlib.Path(args.evidence_root)
        hmap = _load_history_map(ev_root)
        fl = pathlib.Path(args.flake_lock) if args.flake_lock else None
        results = []
        for ep_dir in discover_epoch_dirs(ev_root, args.epochs):
            agg = load_epoch_aggregate(ep_dir, hmap)
            eff_rev = (
                (agg.verdict_blob_blake3[:12] or agg.epoch_id)
                if args.target_rev == "auto"
                else args.target_rev
            )
            try:
                rep = ingest_epoch_to_mneme(
                    agg,
                    vault,
                    scope=args.scope,
                    target_rev=eff_rev,
                    flake_lock=fl,
                    mneme_bin=args.mneme_bin,
                )
            except RuntimeError as exc:
                if "reused with different command content" in str(exc):
                    rep = {"committed": False, "replayed": True, "records_written": 0, "note": "already_ingested_prior_rev"}
                else:
                    raise
            results.append({
                "epoch": agg.epoch_dir_name,
                "verdict": agg.verdict,
                "hold_reason": agg.hold_reason,
                "lab_outcome": map_verdict_to_lab_outcome(agg),
                "committed": rep.get("committed"),
                "replayed": rep.get("replayed"),
                "records_written": rep.get("records_written"),
            })
        print(json.dumps({"ingested": len(results), "epochs": results}, indent=2))
        return 0

    if args.cmd == "check-bounds":
        ev_root = pathlib.Path(args.evidence_root)
        hmap = _load_history_map(ev_root)
        reports = []
        all_ok = True
        for ep_dir in discover_epoch_dirs(ev_root, args.epochs):
            agg = load_epoch_aggregate(ep_dir, hmap)
            rep = check_epoch_metric_bounds(agg, vault, scope=args.scope, strict=args.strict, mneme_bin=args.mneme_bin)
            reports.append({"epoch": agg.epoch_dir_name, "passed": rep["passed"], "attackCount": rep.get("attackCount", 0), "attacks": rep.get("attacks", [])})
            if not rep["passed"]:
                all_ok = False
        print(json.dumps({"all_passed": all_ok, "reports": reports}, indent=2))
        return 0 if all_ok else 2

    if args.cmd == "causal-audit":
        ev_root = pathlib.Path(args.evidence_root)
        hmap = _load_history_map(ev_root)
        reports = []
        all_ok = True
        for ep_dir in discover_epoch_dirs(ev_root, args.epochs):
            agg = load_epoch_aggregate(ep_dir, hmap)
            rep = audit_epoch_causality(agg, vault, scope=args.scope, strict=args.strict, mneme_bin=args.mneme_bin)
            reports.append({
                "epoch": agg.epoch_dir_name,
                "passed": rep["passed"],
                "symmetric_slots": rep["symmetric_slots"],
                "openBackdoorPaths": rep.get("openBackdoorPaths", []),
                "minimalAdjustmentSets": rep.get("minimalAdjustmentSets", []),
            })
            if not rep["passed"]:
                all_ok = False
        print(json.dumps({"all_passed": all_ok, "reports": reports}, indent=2))
        return 0 if all_ok else 2

    if args.cmd == "induce-rules":
        ev_root = pathlib.Path(args.evidence_root)
        hmap = _load_history_map(ev_root)
        aggs = [load_epoch_aggregate(p, hmap) for p in discover_epoch_dirs(ev_root, args.epochs)]
        rep = induce_epistemic_rules(aggs, vault, scope=args.scope, mneme_bin=args.mneme_bin)
        print(json.dumps(rep, indent=2))
        return 0

    if args.cmd == "sync-playbooks":
        created = []
        for pb in RSI_OPERATIONAL_PLAYBOOKS:
            rep = create_playbook(
                vault,
                title=pb["title"],
                steps=pb["steps"],
                preconditions=pb["preconditions"],
                trigger_tags=pb["trigger_tags"],
                idempotency_key=pb["idempotency_key"],
                scope=args.scope,
                mneme_bin=args.mneme_bin,
            )
            created.append({"title": pb["title"], "playbook_id": rep.get("playbook_id") or rep.get("record_id") or rep.get("id"), "raw": rep})
        print(json.dumps({"synced": len(created), "playbooks": created}, indent=2))
        return 0

    if args.cmd == "emit-mneme-block":
        ev_root = pathlib.Path(args.evidence_root)
        hmap = _load_history_map(ev_root)
        aggs = [load_epoch_aggregate(p, hmap) for p in discover_epoch_dirs(ev_root, args.epochs)]
        print(render_epoch_mneme_adoc_block(aggs))
        return 0

    if args.cmd == "plan-experiments":
        if args.candidates_json:
            cands = json.loads(pathlib.Path(args.candidates_json).read_text(encoding="utf-8"))
        else:
            cands = [
                {
                    "experiment_id": "equalize_dev_repair_budget_g2_vs_frozen",
                    "target_records": [],
                    "oracle_kind": "paired_3spark_eval",
                    "cost_units": 3600,
                    "expected_uncertainty_reduction_milli": 720,
                    "expected_conflict_reduction_milli": 650,
                },
                {
                    "experiment_id": "feed_mneme_albi_rules_into_m3_meta_proposer",
                    "target_records": [],
                    "oracle_kind": "paired_3spark_eval",
                    "cost_units": 3600,
                    "expected_uncertainty_reduction_milli": 840,
                    "expected_conflict_reduction_milli": 500,
                },
                {
                    "experiment_id": "zero_delta_ep32_ep33_replication",
                    "target_records": [],
                    "oracle_kind": "paired_3spark_eval",
                    "cost_units": 7200,
                    "expected_uncertainty_reduction_milli": 450,
                    "expected_conflict_reduction_milli": 300,
                },
            ]
        rep = plan_crucial_experiments(vault, cands, scope=args.scope, mneme_bin=args.mneme_bin)
        print(json.dumps(rep, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())

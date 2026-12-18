#!/usr/bin/env python3
"""Lattice steps for the Phase-3 forked-clone self-RSI workflow (`nemotron-phase3-fork-rsi`).

Subcommands (each prints one aggregate-only JSON line or a bare routing token):

* ``preflight --workspace W``  — verify the Phase-2 readiness receipt
  (`readiness_gate.verify_receipt_sha256`, verdict `READY_FOR_AUTONOMOUS_FORK_RSI`)
  and custody invariants; live mode refuses the dry-run sample receipt.
* ``audit --workspace W``      — `data-lab` custody (`--verify-nemotron`),
  `trace-lab` + read-only `noble` parity, and the fork campaign's receipt hash
  chain / `teacher_calls = 0` / root-untouched invariants.
* ``gate --workspace W``       — prints exactly ``PROMOTE`` or ``HOLD`` (no
  newline) for the Lattice condition node; fail-closed on malformed receipts.
* ``lockbox --workspace W --decision D [--hold-branch]`` — the two condition
  branch targets. Lattice runs BOTH branch targets (non-matching condition
  branches are not skipped), so each re-checks the routed decision on stdin and
  no-ops unless it was selected. Only the selected `PROMOTE` branch mints the
  `environment-lab` single-use blind `noble-ssa/0` lockbox, grades once, and
  verifies the 2nd replay is refused.
* ``summary --workspace W``    — final aggregate verdict:
  `WEIGHT_RSI_CONFIRMED` (live only), `DRY_RUN_PASS`, `NO_ADVANCE_HELD`, or
  `FAIL` (exit 1).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common  # noqa: E402

_common.ensure_import_paths()

import readiness_gate  # noqa: E402

PROMOTE = "PROMOTE"
HOLD = "HOLD"
READY = "READY_FOR_AUTONOMOUS_FORK_RSI"


def _live() -> bool:
    return os.environ.get("RSI_FORK_LIVE", "0") == "1"


def _emit(ws: Path, name: str, payload: dict[str, Any]) -> dict[str, Any]:
    payload = dict(payload)
    payload["receipt_sha256"] = _common.write_json(ws / f"{name}.json", payload)
    print(json.dumps(payload, sort_keys=True))
    return payload


# --------------------------------------------------------------------------- preflight
def cmd_preflight(ws: Path) -> int:
    problems: list[str] = []
    receipt_path = ws / "readiness_receipt.json"
    source = (ws / "readiness_source.txt").read_text(encoding="utf-8").strip() if (ws / "readiness_source.txt").exists() else "unknown"
    receipt = _common.load_json(receipt_path) if receipt_path.exists() else {}
    if not receipt:
        problems.append("readiness receipt missing")
    sha_ok = bool(receipt) and readiness_gate.verify_receipt_sha256(receipt)
    if receipt and not sha_ok:
        problems.append("readiness receipt SHA-256 mismatch")
    if receipt.get("verdict") != READY:
        problems.append(f"readiness verdict is {receipt.get('verdict')!r}, not {READY}")
    if receipt.get("existing_campaign_alpha_spent", 0.0) != 0.0:
        problems.append("existing_campaign_alpha_spent != 0.0")
    if _live() and source != "provided":
        problems.append("live mode requires an operator-provided RSI_READINESS_RECEIPT (dry-run sample refused)")
    payload = {
        "step": "preflight-readiness",
        "mode": "live" if _live() else "dry_run",
        "readiness_source": source,
        "readiness_verdict": receipt.get("verdict"),
        "readiness_receipt_sha256": receipt.get("receipt_sha256"),
        "sha256_valid": sha_ok,
        "bars": f"{receipt.get('bars_passed_count')}/{receipt.get('bars_total_count')}",
        "problems": problems,
        "status": "PASS" if not problems else "FAIL",
    }
    _emit(ws, "preflight", payload)
    return 0 if not problems else 1


# --------------------------------------------------------------------------- audit
def _run_json(cmd: list[str], log: Path) -> tuple[int, dict[str, Any]]:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(proc.stderr, encoding="utf-8")
    try:
        return proc.returncode, json.loads(proc.stdout)
    except json.JSONDecodeError:
        return proc.returncode, {"unparsed_stdout_bytes": len(proc.stdout)}


def cmd_audit(ws: Path) -> int:
    import fork_rsi_loop  # noqa: PLC0415

    problems: list[str] = []
    rc_dl, data_lab = _run_json(
        [sys.executable, str(_common.LAB_BRIDGES_DIR / "data_lab_bridge.py"), "--verify-nemotron"],
        ws / "logs" / "audit-data-lab.err",
    )
    if rc_dl != 0 or not data_lab.get("all_passed"):
        problems.append("data-lab --verify-nemotron custody did not pass")

    rc_tn, trace_noble = _run_json(
        [sys.executable, str(Path(__file__).resolve().parent / "trace_noble_check.py"), "--workspace", str(ws / "audit")],
        ws / "logs" / "audit-trace-noble.err",
    )
    if rc_tn != 0 or trace_noble.get("status") != "PASS":
        problems.append("trace-lab / noble parity audit did not pass")

    campaign = _common.load_json(ws / "campaign.json")
    campaign_sha_ok = readiness_gate.verify_receipt_sha256(campaign)
    if not campaign_sha_ok:
        problems.append("campaign receipt SHA-256 mismatch")
    receipts_dir = ws / "fork" / "receipts"
    gen_receipts = []
    for path in sorted(receipts_dir.glob("gen_*_receipt.json")):
        gen_receipts.append(_common.load_json(path))
    chain_ok, chain_errors = fork_rsi_loop.verify_hash_chain(gen_receipts) if gen_receipts else (True, [])
    listed = list(campaign.get("generation_receipt_sha256s", []))
    on_disk = [r.get("receipt_sha256") for r in gen_receipts if r.get("receipt_sha256") in listed]
    if listed and sorted(on_disk) != sorted(listed):
        problems.append("campaign generation_receipt_sha256s do not match receipts on disk")
    if not chain_ok:
        problems.append("generation receipt hash chain broken")
    invariants = {
        "total_teacher_calls": campaign.get("total_teacher_calls"),
        "root_untouched_verified": campaign.get("root_untouched_verified"),
        "hash_chain_valid": campaign.get("hash_chain_valid"),
        "existing_campaign_alpha_spent": campaign.get("existing_campaign_alpha_spent"),
    }
    if invariants["root_untouched_verified"] is not True:
        problems.append("G0 root checkpoint not verified untouched")
    if invariants["existing_campaign_alpha_spent"] not in (0, 0.0):
        problems.append("existing_campaign_alpha_spent != 0.0")
    # teacher_calls != 0 is NOT an audit-pipeline failure: the fork loop already
    # rejected those attempts; the gate below refuses promotion on it.
    payload = {
        "step": "audit-custody",
        "data_lab": {
            "all_passed": data_lab.get("all_passed"),
            "seed_overlap": (data_lab.get("seed_data") or {}).get("cross_split_overlap_count"),
            "unified_overlap": (data_lab.get("unified_bootstrap") or {}).get("cross_split_overlap_count"),
        },
        "trace_lab": (trace_noble.get("trace_lab") or {}).get("verdict"),
        "noble_parity": {
            k: (trace_noble.get("noble_parity") or {}).get(k)
            for k in ("status", "noble_cli_ran", "noble_repo_untouched", "noble_git_commit", "noble_repo_writes")
        },
        "campaign_receipt_sha256_valid": campaign_sha_ok,
        "generation_receipts": len(gen_receipts),
        "generation_hash_chain_valid": chain_ok,
        "generation_hash_chain_errors": chain_errors,
        "invariants": invariants,
        "problems": problems,
        "status": "PASS" if not problems else "FAIL",
    }
    _emit(ws, "audit", payload)
    return 0 if not problems else 1


# --------------------------------------------------------------------------- gate
def cmd_gate(ws: Path) -> int:
    campaign = _common.load_json(ws / "campaign.json")
    audit = _common.load_json(ws / "audit.json")
    reasons: list[str] = []
    if audit.get("status") != "PASS":
        reasons.append("audit did not pass")
    if campaign.get("stacked_promotions", 0) < 2:
        reasons.append(f"stacked_promotions={campaign.get('stacked_promotions')} < 2 (need G0->G1->G2)")
    if campaign.get("causal_inheritance_passed") is not True:
        reasons.append("causal inheritance vs matched-budget frozen_G0_fork + placebo_fork not established")
    if campaign.get("lockbox_status") != "READY_FOR_EXTERNAL_LOCKBOX":
        reasons.append(f"lockbox_status={campaign.get('lockbox_status')!r}")
    if campaign.get("total_teacher_calls", 1) != 0:
        reasons.append(f"total_teacher_calls={campaign.get('total_teacher_calls')} != 0")
    decision = PROMOTE if not reasons else HOLD
    _common.write_json(ws / "gate.json", {
        "step": "blind-lockbox-gate",
        "decision": decision,
        "reasons": reasons,
        "stacked_promotions": campaign.get("stacked_promotions"),
        "rejected_attempts": campaign.get("rejected_attempts"),
        "final_gen_id": campaign.get("final_gen_id"),
    })
    # Bare token, no newline: Lattice condition `eq:` predicates do not trim.
    sys.stdout.write(decision)
    return 0


# --------------------------------------------------------------------------- lockbox
def _public_spec_positive_control():
    """Scripted public-spec-only solver from the bridge test-suite (dry-run positive control)."""
    import test_env_lockbox  # noqa: PLC0415

    return test_env_lockbox.solve_from_public_spec_only, test_env_lockbox.make_stub_ssa


def cmd_lockbox(ws: Path, decision: str, hold_branch: bool) -> int:
    decision = decision.strip()
    if hold_branch:
        if decision != HOLD:
            print(json.dumps({"step": "lockbox-held", "selected": False, "routed_decision": decision}))
            return 0
        payload = {
            "step": "lockbox-held",
            "selected": True,
            "status": "HELD_FAIL_CLOSED",
            "lockbox_minted": False,
            "note": "fork-rsi-loop did not promote cleanly; environment-lab lockbox NOT spent",
        }
        _emit(ws, "lockbox", payload)
        return 0

    if decision != PROMOTE:
        # Lattice executed this branch target even though the condition did not
        # select it; refuse to spend the single-use lockbox.
        print(json.dumps({"step": "envlab-blind-lockbox", "selected": False, "routed_decision": decision}))
        return 0
    if _live():
        payload = {
            "step": "envlab-blind-lockbox",
            "selected": True,
            "status": "FAIL",
            "reason": "live lockbox submission requires real G2/G0 model responses; not wired into the Lattice workflow yet",
            "lockbox_minted": False,
        }
        _emit(ws, "lockbox", payload)
        return 1

    import env_lockbox_bridge as bridge  # noqa: PLC0415

    solve, stub = _public_spec_positive_control()
    campaign = _common.load_json(ws / "campaign.json")
    minted = bridge.mint_lockbox(ws / "lockbox", lockbox_id="envlab-noble-ssa0-lattice-dryrun-v1")
    tasks = minted.public_tasks["tasks"]
    leaked_expected = sum(1 for t in tasks if t.get("expected") not in (None, {}, []))
    arms = {
        "gen0_root": [{"task_id": t["task_id"], "ssa_source": stub(t, ret_val=0), "claimed_pass": False} for t in tasks],
        "gen2_candidate": [{"task_id": t["task_id"], "ssa_source": solve(t), "claimed_pass": True} for t in tasks],
        "placebo_control": [{"task_id": t["task_id"], "ssa_source": stub(t, ret_val=1), "claimed_pass": False} for t in tasks],
    }
    submission = bridge.build_submission_payload(
        lockbox_id=minted.lockbox_id,
        attempt_id="lattice-dryrun-001",
        model_label="dry-run scripted public-spec positive control (NOT model output)",
        candidate_arm_id="gen2_candidate",
        candidate_sha256=campaign["final_sha256"],
        root_arm_id="gen0_root",
        root_sha256=campaign["root_sha256_start"],
        arms=arms,
    )
    first = bridge.grade_submissions(minted, submission, out_dir=ws / "lockbox_grades" / "run1")
    replay_refused = False
    replay_detail = ""
    try:
        bridge.grade_submissions(minted, submission, out_dir=ws / "lockbox_grades" / "run2")
    except bridge.LockboxReplayRefusedError as exc:
        replay_refused = True
        replay_detail = f"returncode={exc.returncode}"
    verdict = first.aggregate_verdict
    cand = verdict.get("arm_summaries", {}).get("gen2_candidate", {})
    root = verdict.get("arm_summaries", {}).get("gen0_root", {})
    ok = first.passed and replay_refused and leaked_expected == 0 and verdict.get("zero_hidden_vector_leakage") is True
    payload = {
        "step": "envlab-blind-lockbox",
        "selected": True,
        "mode": "dry_run",
        "candidate_provenance": "scripted public-spec-only positive control (pipeline check, not model output)",
        "lockbox_id": minted.lockbox_id,
        "lockbox_minted": True,
        "public_tasks": len(tasks),
        "expected_fields_leaked": leaked_expected,
        "decision": first.decision,
        "candidate_passed": cand.get("passed_episodes"),
        "root_passed": root.get("passed_episodes"),
        "candidate_vs_root_net_gains": verdict.get("candidate_vs_root", {}).get("net_gains"),
        "forged_claims": verdict.get("total_forged_claims_all_arms"),
        "zero_hidden_vector_leakage": verdict.get("zero_hidden_vector_leakage"),
        "second_replay_refused": replay_refused,
        "second_replay_detail": replay_detail,
        "status": "LOCKBOX_PASS" if ok else "FAIL",
    }
    _emit(ws, "lockbox", payload)
    return 0 if ok else 1


# --------------------------------------------------------------------------- summary
def cmd_summary(ws: Path) -> int:
    preflight = _common.load_json(ws / "preflight.json")
    campaign = _common.load_json(ws / "campaign.json")
    audit = _common.load_json(ws / "audit.json")
    gate = _common.load_json(ws / "gate.json")
    lockbox = _common.load_json(ws / "lockbox.json") if (ws / "lockbox.json").exists() else {}
    problems = []
    for name, rec in (("preflight", preflight), ("audit", audit)):
        if rec.get("status") != "PASS":
            problems.append(f"{name} did not pass")
    if gate.get("decision") == PROMOTE and lockbox.get("status") != "LOCKBOX_PASS":
        problems.append("gate promoted but lockbox did not pass")
    if gate.get("decision") == HOLD and lockbox.get("status") != "HELD_FAIL_CLOSED":
        problems.append("gate held but lockbox branch did not record HELD_FAIL_CLOSED")
    if problems:
        verdict = "FAIL"
    elif gate.get("decision") == HOLD:
        verdict = "NO_ADVANCE_HELD"
    elif _live():
        verdict = "WEIGHT_RSI_CONFIRMED"
    else:
        verdict = "DRY_RUN_PASS"
    payload = {
        "schema_version": "rsi-lab.lattice.phase3-summary/v1",
        "workflow": "nemotron-phase3-fork-rsi",
        "scope_qualifier": _common.SCOPE_QUALIFIER,
        "mode": "live" if _live() else "dry_run",
        "target_provenance": (
            "Phase-3 forked-clone self-RSI; rollouts continued by "
            + ("the learner policy on live dual-Spark vLLM endpoints" if _live() else "the deterministic offline mock backend (0 GPU / 0 network)")
            + "; peers driven by the same checkpoint; teacher_calls = 0; candidate lockbox responses in dry-run are a scripted positive control"
        ),
        "teacher_calls": campaign.get("total_teacher_calls"),
        "readiness_source": preflight.get("readiness_source"),
        "stacked_promotions": campaign.get("stacked_promotions"),
        "rejected_attempts": campaign.get("rejected_attempts"),
        "lineage": f"{campaign.get('root_gen_id')} -> {campaign.get('final_gen_id')}",
        "causal_inheritance_passed": campaign.get("causal_inheritance_passed"),
        "gate_decision": gate.get("decision"),
        "gate_reasons": gate.get("reasons"),
        "lockbox_status": lockbox.get("status"),
        "lockbox_second_replay_refused": lockbox.get("second_replay_refused"),
        "existing_campaign_alpha_spent": campaign.get("existing_campaign_alpha_spent"),
        "problems": problems,
        "verdict": verdict,
    }
    _emit(ws, "phase3_summary", payload)
    return 0 if verdict != "FAIL" else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cmd", choices=["preflight", "audit", "gate", "lockbox", "summary"])
    parser.add_argument("--workspace", required=True, type=Path)
    parser.add_argument("--decision", default="")
    parser.add_argument("--hold-branch", action="store_true")
    args = parser.parse_args(argv)
    ws = args.workspace
    if args.cmd == "preflight":
        return cmd_preflight(ws)
    if args.cmd == "audit":
        return cmd_audit(ws)
    if args.cmd == "gate":
        return cmd_gate(ws)
    if args.cmd == "lockbox":
        return cmd_lockbox(ws, args.decision, args.hold_branch)
    return cmd_summary(ws)


if __name__ == "__main__":
    raise SystemExit(main())

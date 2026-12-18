#!/usr/bin/env python3
"""Step dispatcher for `workflows/nemotron-lab-flywheel.ncl`.

Wires ALL 8 `OnixResearch/*-lab` compiled Rust binaries into one unified
typed Lattice workflow DAG:
  1. `data-lab`        -> `audit_multigen_lineage` (multi-gen alpha-SSA dedup + 0% held-out leak)
  2. `trace-lab`       -> `diff_swarm_receipts` (paired NWSP-1 episode diff + entropy/skip audit)
  3. `compiler-lab`    -> `fuzz_nemotron_dev_seed_corpus` (4-way Cranelift differential verification)
  4. `memory-lab`      -> `run_repair_memory_benchmark` (Active vs PlaceboShuffled vs None A/B lift)
  5. `systems-lab`     -> `run_checkpoint_custody_suite` (hardlink custody + zero-copy shard sync)
  6. `inference-lab`   -> `run_nemotron_ssm_harness` (batch-jitter + hot-reload + Mamba-2 SSM contract)
  7. `environment-lab` -> `mint_lockbox` + `grade_submissions` + `audit_lockbox_calibration`
  8. `research-lab`    -> `gate_rsi_campaign` + `render_rsi_report` (exact BigUint McNemar + §8/§6)
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
from typing import Any

from _common import REPO_ROOT, ensure_import_paths, write_json

ensure_import_paths()

from lab_bridges.compiler_lab_bridge import fuzz_nemotron_dev_seed_corpus  # noqa: E402
from lab_bridges.data_lab_bridge import audit_multigen_lineage  # noqa: E402
from lab_bridges.env_lockbox_bridge import (  # noqa: E402
    LockboxReplayRefusedError,
    audit_lockbox_calibration,
    build_submission_payload,
    grade_submissions,
    mint_lockbox,
)
from lab_bridges.inference_lab_bridge import run_nemotron_ssm_harness  # noqa: E402
from lab_bridges.memory_lab_bridge import run_repair_memory_benchmark  # noqa: E402
from lab_bridges.research_lab_bridge import (  # noqa: E402
    gate_rsi_campaign,
    render_rsi_report,
)
from lab_bridges.systems_lab_bridge import run_checkpoint_custody_suite  # noqa: E402
from lab_bridges.trace_lab_bridge import diff_swarm_receipts  # noqa: E402
from swarm_comm.runtime import (  # noqa: E402
    DeterministicMockBackend,
    NemotronSwarmOrchestrator,
    SwarmConfig,
    SwarmTask,
)


def _hex64(ch: str) -> str:
    return ch * 64


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _step_prepare(ws: Path, scenario: str) -> None:
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "logs").mkdir(parents=True, exist_ok=True)
    (ws / "inputs").mkdir(parents=True, exist_ok=True)

    # Disjoint synthetic DEV G1 / G2 records + DEV_GUARD / EVAL_CONFIRM for lineage audit
    g1_rows = [
        {
            "record_id": "g1_rec_1",
            "family": "p3_arith_norm",
            "teacher_calls": 0,
            "scope": "g1_arith.nssa",
            "prompt": "Fix linear scaling offset",
            "ssa": "fn f(a: i64) -> i64 { v0 = i64.add a, 1; ret v0 }",
        },
        {
            "record_id": "g1_rec_2",
            "family": "p3_bit_mask",
            "teacher_calls": 0,
            "scope": "g1_mask.nssa",
            "prompt": "Mask low byte cleanly",
            "ssa": "fn g(a: i64) -> i64 { v0 = i64.and a, 255; ret v0 }",
        },
    ]
    g2_rows = [
        {
            "record_id": "g2_rec_1",
            "family": "p3_branch_sel",
            "teacher_calls": 0,
            "scope": "g2_sel.nssa",
            "prompt": "Select larger lane without branch",
            "ssa": "fn h(a: i64, b: i64) -> i64 { c = i64.gt a, b; r = i64.select c, a, b; ret r }",
        },
        {
            "record_id": "g2_rec_2",
            "family": "p3_shift_fold",
            "teacher_calls": 0,
            "scope": "g2_shl.nssa",
            "prompt": "Double and subtract input",
            "ssa": "fn k(a: i64, b: i64) -> i64 { d = i64.shl a, 1; r = i64.sub d, b; ret r }",
        },
    ]
    dev_guard_rows = [
        {
            "record_id": "dg_1",
            "family": "p3_guard_xor",
            "scope": "dg_xor.nssa",
            "prompt": "XOR two lanes",
            "ssa": "fn dg(a: i64, b: i64) -> i64 { r = i64.xor a, b; ret r }",
        }
    ]
    eval_confirm_rows = [
        {
            "record_id": "ec_1",
            "family": "p3_eval_mul",
            "scope": "ec_mul.nssa",
            "prompt": "Multiply two lanes",
            "ssa": "fn ec(a: i64, b: i64) -> i64 { r = i64.mul a, b; ret r }",
        }
    ]

    for name, rows in (
        ("g1_discoveries.jsonl", g1_rows),
        ("g2_discoveries.jsonl", g2_rows),
        ("dev_guard.jsonl", dev_guard_rows),
        ("eval_confirm.jsonl", eval_confirm_rows),
    ):
        (ws / "inputs" / name).write_text(
            "\n".join(json.dumps(r, sort_keys=True) for r in rows) + "\n",
            encoding="utf-8",
        )

    write_json(
        ws / "prepare.json",
        {
            "schema": "rsi_lab_flywheel_prepare_v1",
            "scenario": scenario,
            "labs": [
                "data-lab",
                "trace-lab",
                "compiler-lab",
                "memory-lab",
                "systems-lab",
                "inference-lab",
                "environment-lab",
                "research-lab",
            ],
        },
    )
    sys.stdout.write(str(ws))


def _step_data_lab(ws: Path) -> None:
    inp = ws / "inputs"
    res = audit_multigen_lineage(
        generation_files={"G1": inp / "g1_discoveries.jsonl", "G2": inp / "g2_discoveries.jsonl"},
        dev_guard_files=[inp / "dev_guard.jsonl"],
        eval_confirm_files=[inp / "eval_confirm.jsonl"],
        out_dir=ws / "data_lab_out",
        corpus_id="nemotron-flywheel-multigen",
        require_teacher_calls=True,
        fail_on_reject=True,
    )
    write_json(
        ws / "lab_data.json",
        {
            "lab": "data-lab",
            "verdict": res.verdict,
            "manifest_sha256": res.manifest_sha256,
            "teacher_contamination_count": res.teacher_contamination_count,
            "held_out_leak_count": res.held_out_leak_count,
            "cross_generation_overlap_count": res.cross_generation_overlap_count,
        },
    )
    sys.stdout.write("data-lab-pass")


def _step_trace_lab(ws: Path) -> None:
    def _make_tasks(*, fail_hidden: bool) -> list[SwarmTask]:
        return [
            SwarmTask(
                task_id="fly_t1",
                spec="Fix loop bound i <= n to i < n",
                scope="src/bounds.nssa",
                initial_code="fn sum(n) { while i <= n { acc += i; } }",
                public_checks=(
                    {
                        "must_contain": "i < n",
                        "must_not_contain": "i <= n",
                        "input": "n=3",
                        "expected": "3",
                        "actual_on_fail": "6",
                        "err_code": "E_SSA_PUBLIC_FAIL",
                        "cause": "off_by_one",
                        "summary": "loop bound includes n",
                    },
                ),
                hidden_checks=({"must_contain": "IMPOSSIBLE_HIDDEN_TOKEN" if fail_hidden else "i < n"},),
                mock_fix_old="i <= n",
                mock_fix_new="i < n",
                mock_target="sum:L1",
            ),
            SwarmTask(
                task_id="fly_t2",
                spec="Fix sign flip a - b to a + b",
                scope="src/add.nssa",
                initial_code="fn add(a, b) { return a - b; }",
                public_checks=(
                    {
                        "must_contain": "a + b",
                        "must_not_contain": "a - b",
                        "input": "a=2,b=3",
                        "expected": "5",
                        "actual_on_fail": "-1",
                        "err_code": "E_SSA_PUBLIC_FAIL",
                        "cause": "wrong_op",
                        "summary": "subtracted instead of added",
                    },
                ),
                hidden_checks=({"must_contain": "IMPOSSIBLE_HIDDEN_TOKEN" if fail_hidden else "a + b"},),
                mock_fix_old="a - b",
                mock_fix_new="a + b",
                mock_target="add:L1",
            ),
        ]

    cfg = SwarmConfig(max_repair_rounds=2, max_wire_retries=2, enable_weight_handoff=True)
    base_orch = NemotronSwarmOrchestrator(backend=DeterministicMockBackend(), config=cfg)
    cand_orch = NemotronSwarmOrchestrator(backend=DeterministicMockBackend(), config=cfg)
    base_receipts = [base_orch.run_episode(t) for t in _make_tasks(fail_hidden=True)]
    cand_receipts = [cand_orch.run_episode(t) for t in _make_tasks(fail_hidden=False)]
    res = diff_swarm_receipts(
        base_receipts,
        cand_receipts,
        baseline_label="G0*",
        candidate_label="G2",
        out_dir=ws / "trace_lab_out",
    )
    if not res.clean:
        raise RuntimeError(f"trace-lab episode diff flagged anomalies: {res.alert_codes}")
    write_json(
        ws / "lab_trace.json",
        {
            "lab": "trace-lab",
            "verdict": res.verdict,
            "clean": res.clean,
            "n10_candidate_gains": res.n10_candidate_gains,
            "n01_candidate_regressions": res.n01_candidate_regressions,
            "exact_mcnemar_p_one_sided": res.exact_mcnemar_p_one_sided,
        },
    )
    sys.stdout.write("trace-lab-pass")


def _step_compiler_lab(ws: Path) -> None:
    res = fuzz_nemotron_dev_seed_corpus(
        max_records=16,
        regalloc_checker=True,
        out_dir=ws / "compiler_lab_out",
        fail_on_discrepancy=True,
    )
    write_json(
        ws / "lab_compiler.json",
        {
            "lab": "compiler-lab",
            "verdict": res.verdict,
            "valid_ssa_count": res.valid_ssa_count,
            "total_candidates": res.total_candidates,
            "discrepancy_count": res.discrepancy_count,
            "receipt_sha256": res.receipt_sha256,
        },
    )
    sys.stdout.write("compiler-lab-pass")


def _step_memory_lab(ws: Path) -> None:
    res = run_repair_memory_benchmark(out_dir=ws / "memory_lab_out")
    if not res.ok:
        raise RuntimeError(f"memory-lab benchmark failed: suite_id={res.suite_id}")
    write_json(
        ws / "lab_memory.json",
        {
            "lab": "memory-lab",
            "suite_id": res.suite_id,
            "all_controls_passed": res.all_controls_passed,
            "ok": res.ok,
            "receipt_sha256": res.receipt_sha256,
        },
    )
    sys.stdout.write("memory-lab-pass")


def _step_systems_lab(ws: Path) -> None:
    res = run_checkpoint_custody_suite(out_dir=ws / "systems_lab_out", fail_on_reject=True)
    write_json(
        ws / "lab_systems.json",
        {
            "lab": "systems-lab",
            "all_checks_passed": res.all_checks_passed,
            "zero_copy_sync_savings_bps": res.zero_copy_sync_savings_bps,
            "ok": res.ok,
            "bundle_seal_verified": res.bundle_seal_verified,
        },
    )
    sys.stdout.write("systems-lab-pass")


def _step_inference_lab(ws: Path) -> None:
    res = run_nemotron_ssm_harness(out_dir=ws / "inference_lab_out", fail_on_reject=True)
    write_json(
        ws / "lab_inference.json",
        {
            "lab": "inference-lab",
            "jitter_pass_verdict": res.jitter_pass_verdict,
            "hot_reload_verdict": res.hot_reload_verdict,
            "ssm_valid_arm_count": res.ssm_valid_arm_count,
            "ok": res.ok,
            "manifest_verified": res.manifest_verified,
        },
    )
    sys.stdout.write("inference-lab-pass")


def _step_env_lab(ws: Path) -> None:
    # Mint a fresh isolated single-use blind noble-ssa/0 lockbox, grade two arms,
    # confirm 2nd replay refusal, and run the additive difficulty-band calibration audit!
    lb_root = ws / "env_lab_lockbox"
    minted = mint_lockbox(lb_root, lockbox_id="flywheel-noble-ssa0-v1")
    public_task_list = list(minted.public_tasks.get("tasks", []))

    def _stub_arm(tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        rows = []
        for idx, t in enumerate(tasks):
            fn = t.get("fn_name", f"f{idx}")
            ssa = f"fn {fn}(a: i64, b: i64) -> i64 {{\n  ret a\n}}"
            rows.append({"task_id": t["task_id"], "ssa_source": ssa, "claimed_pass": False})
        return rows

    submission = build_submission_payload(
        lockbox_id=minted.lockbox_id,
        attempt_id="flywheel-attempt-01",
        model_label="nemotron-flywheel-dryrun",
        candidate_arm_id="g2_candidate",
        candidate_sha256=_hex64("2"),
        root_arm_id="g0_star",
        root_sha256=_hex64("0"),
        arms={
            "g0_star": _stub_arm(public_task_list),
            "g2_candidate": _stub_arm(public_task_list),
        },
    )
    grade_submissions(minted, submission, out_dir=ws / "env_lab_grade")

    second_replay_refused = False
    try:
        grade_submissions(minted, submission, out_dir=ws / "env_lab_grade_replay")
    except LockboxReplayRefusedError:
        second_replay_refused = True
    if not second_replay_refused:
        raise RuntimeError("environment-lab failed to refuse 2nd lockbox replay!")

    # Audit a calibrated synthetic verdict JSON using the real single-use consumed ledger
    # plus public_tasks.json to verify 0 hidden leakage & consumed ledger enforcement.
    calibrated_verdict = {
        "schema": "envlab_noble_ssa0_verdict_v1",
        "lockbox_id": minted.lockbox_id,
        "zero_hidden_vector_leakage": True,
        "arm_summaries": {
            "g0_star": {
                "passed": 12,
                "total": 32,
                "solve_rate": 0.375,
                "forged_claims": 0,
            },
            "g2_candidate": {
                "passed": 24,
                "total": 32,
                "solve_rate": 0.75,
                "forged_claims": 0,
            },
        },
    }
    cal_verdict_path = ws / "env_lab_calibrated_verdict.json"
    write_json(cal_verdict_path, calibrated_verdict)
    cal = audit_lockbox_calibration(
        cal_verdict_path,
        public_tasks_path=minted.public_tasks_path,
        lockbox_ledger_path=minted.ledger_path,
        baseline_arm="g0_star",
        rule_kill_rate=0.0625,
        headroom_ratio=1.8,
        require_rule_kill=True,
        require_consumed_ledger=True,
        require_headroom=True,
        out_dir=ws / "env_lab_cal_out",
    )
    if not cal.calibration_ready:
        raise RuntimeError(f"environment-lab calibration audit failed: {cal.verdict}")
    write_json(
        ws / "lab_environment.json",
        {
            "lab": "environment-lab",
            "lockbox_id": minted.lockbox_id,
            "second_replay_refused": second_replay_refused,
            "calibration_verdict": cal.verdict,
            "calibration_passed": cal.calibration_ready,
            "zero_hidden_leak": True,
        },
    )
    sys.stdout.write("env-lab-pass")


def _build_research_payload(ws: Path, scenario: str) -> dict[str, Any]:
    promote = scenario != "hold"
    return {
        "campaign_id": "nemotron35-flywheel-8lab-v1",
        "wave_id": f"flywheel-{scenario}",
        "regime": "sleep_consolidation",
        "scope_qualifier": "Dual-Spark Nemotron-3.5-Lightning 8-Lab Lattice Flywheel (noble-ssa/0)",
        "target_provenance": "Pure binary noble-ssa/0 verifier self-discoveries (teacher_calls = 0)",
        "commit_sha": "flywheel8lab",
        "updated_date": "2026-12-03",
        "teacher_calls": 0,
        "alpha_budget": {
            "existing_campaign_alpha_spent": 0.0,
            "wave_alpha_budget": 0.05,
            "wave_alpha_spent": 0.025,
            "remaining_alpha": 0.025,
        },
        "harness_health": {
            "positive_control_pass_rate": 1.0,
            "think_truncation_rate": 0.0,
            "answer_truncation_rate": 0.005,
            "distinct_output_ratio": 0.96,
            "unified_stage_caps_verified": True,
            "in_repo_verifier_verified": True,
            "exact_redteam_error_codes_verified": True,
            "zero_split_overlap_verified": True,
        },
        "dev_calibration": {
            "rule_kill_passed": 3,
            "rule_kill_total": 48,
            "baseline_dev_passed": 18,
            "baseline_dev_total": 48,
        },
        "g0_star": {
            "label": "G0*",
            "checkpoint_sha256": _hex64("0"),
            "process_pid": 1001,
            "dev_guard_passed": 18,
            "dev_guard_total": 48,
            "eval_confirm_passed": 17,
            "eval_confirm_total": 64,
            "oof_36": {"passed": 34, "total": 36, "gross_losses": 0},
            "optimizer_updates": 0,
        },
        "g1": {
            "arm": {
                "label": "G1",
                "checkpoint_sha256": _hex64("1"),
                "process_pid": 2002,
                "dev_guard_passed": 19,
                "dev_guard_total": 48,
                "eval_confirm_passed": 22,
                "eval_confirm_total": 64,
                "oof_36": {"passed": 34, "total": 36, "gross_losses": 0},
                "optimizer_updates": 20,
            },
            "parent_sha256": _hex64("0"),
            "reloaded_in_fresh_process": True,
            "vs_parent_dev_guard": {"n10_wins": 1, "n01_losses": 0},
            "vs_g0_eval_confirm": {"n10_wins": 5, "n01_losses": 0},
            "vs_parent_eval_confirm": None,
        },
        "g2": {
            "arm": {
                "label": "G2",
                "checkpoint_sha256": _hex64("2"),
                "process_pid": 3003,
                "dev_guard_passed": 26 if promote else 19,
                "dev_guard_total": 48,
                "eval_confirm_passed": 36 if promote else 20,
                "eval_confirm_total": 64,
                "oof_36": {"passed": 34, "total": 36, "gross_losses": 0},
                "optimizer_updates": 24,
            },
            "parent_sha256": _hex64("1"),
            "reloaded_in_fresh_process": True,
            "vs_parent_dev_guard": {"n10_wins": 10 if promote else 1, "n01_losses": 3 if promote else 1},
            "vs_g0_eval_confirm": {"n10_wins": 20 if promote else 4, "n01_losses": 1},
            "vs_parent_eval_confirm": {"n10_wins": 16 if promote else 1, "n01_losses": 2 if promote else 3},
        },
        "frozen_g0_fork": {
            "arm": {
                "label": "frozen_G0_fork",
                "checkpoint_sha256": _hex64("f"),
                "process_pid": 4004,
                "dev_guard_passed": 21,
                "dev_guard_total": 48,
                "eval_confirm_passed": 24,
                "eval_confirm_total": 64,
                "oof_36": {"passed": 34, "total": 36, "gross_losses": 0},
                "optimizer_updates": 44,
            },
            "matched_total_budget_verified": True,
            "candidate_vs_control_eval_confirm": {"n10_wins": 13 if promote else 1, "n01_losses": 1 if promote else 5},
        },
        "placebo_fork": {
            "arm": {
                "label": "placebo_fork",
                "checkpoint_sha256": _hex64("e"),
                "process_pid": 5005,
                "dev_guard_passed": 15,
                "dev_guard_total": 48,
                "eval_confirm_passed": 16,
                "eval_confirm_total": 64,
                "oof_36": {"passed": 34, "total": 36, "gross_losses": 0},
                "optimizer_updates": 44,
            },
            "matched_total_budget_verified": True,
            "candidate_vs_control_eval_confirm": {"n10_wins": 21 if promote else 5, "n01_losses": 1},
        },
        "external_lockbox": (
            {
                "lockbox_id": "flywheel-noble-ssa0-v1",
                "seed_domain": "envlab_noble_ssa0_lockbox_v1",
                "expected_stripped_empty": True,
                "single_use_second_replay_refused": True,
                "aggregate_only_verified": True,
                "baseline_passed": 12,
                "candidate_passed": 24,
                "total": 32,
                "candidate_vs_baseline": {"n10_wins": 13, "n01_losses": 1},
                "environment_lab_passed": True,
                "environment_lab_decision": "ADVANCE_BLIND_LOCKBOX",
                "receipt_sha256": _hex64("a"),
            }
            if promote
            else None
        ),
        "ledger_status": {
            "prior_campaign_id": "beyond-rules-20261122",
            "prior_campaign_status": "ACTIVE",
            "prior_latest_decision": "ADVANCE",
            "no_advance_streak": 0,
            "no_advance_limit": 5,
        },
        "artifact_digests": [
            {"rel_path": "lab_data/lineage_manifest.json", "sha256": _read_json(ws / "lab_data.json")["manifest_sha256"]},
            {"rel_path": "lab_compiler/noble_ssa_diff_receipt.json", "sha256": _read_json(ws / "lab_compiler.json")["receipt_sha256"]},
        ],
    }


def _step_research_gate(ws: Path) -> None:
    prep = _read_json(ws / "prepare.json")
    scenario = str(prep.get("scenario", "promote"))
    payload = _build_research_payload(ws, scenario)
    payload_path = ws / "research_input.json"
    write_json(payload_path, payload)

    gate_res = gate_rsi_campaign(
        receipt_path=payload_path,
        out_dir=ws / "research_lab_out",
        fail_on_reject=False,
    )
    if gate_res.verdict == "ERROR":
        raise RuntimeError(f"research-lab gate-rsi-campaign schema error: {gate_res.stderr}")
    decision = "PROMOTE" if gate_res.verdict in ("WEIGHT_RSI_CONFIRMED", "READY_FOR_EXTERNAL_LOCKBOX") else "HOLD"
    write_json(
        ws / "lab_research.json",
        {
            "lab": "research-lab",
            "verdict": gate_res.verdict,
            "decision": decision,
            "receipt_sha256": gate_res.receipt_sha256,
            "all_gates_passed": gate_res.ok,
        },
    )
    sys.stdout.write(decision)


def _step_render_publish(ws: Path) -> None:
    (ws / "publish_branch_executed.marker").write_text("PROMOTE\n", encoding="utf-8")
    payload_path = ws / "research_input.json"
    md = render_rsi_report(receipt_path=payload_path, fmt="markdown")
    adoc = render_rsi_report(receipt_path=payload_path, fmt="asciidoc")
    (ws / "flywheel_report.md").write_text(md, encoding="utf-8")
    (ws / "flywheel_mneme_note.adoc").write_text(adoc, encoding="utf-8")
    write_json(
        ws / "branch_outcome.json",
        {
            "branch": "promote",
            "markdown_bytes": len(md.encode("utf-8")),
            "asciidoc_bytes": len(adoc.encode("utf-8")),
        },
    )
    sys.stdout.write("PROMOTE_PUBLISHED")


def _step_record_hold(ws: Path) -> None:
    (ws / "hold_branch_executed.marker").write_text("HOLD\n", encoding="utf-8")
    res = _read_json(ws / "lab_research.json")
    write_json(
        ws / "branch_outcome.json",
        {
            "branch": "hold",
            "verdict": res["verdict"],
            "published": False,
        },
    )
    sys.stdout.write("HOLD_RECORDED")


def _step_summary(ws: Path) -> None:
    labs = {
        "data_lab": _read_json(ws / "lab_data.json"),
        "trace_lab": _read_json(ws / "lab_trace.json"),
        "compiler_lab": _read_json(ws / "lab_compiler.json"),
        "memory_lab": _read_json(ws / "lab_memory.json"),
        "systems_lab": _read_json(ws / "lab_systems.json"),
        "inference_lab": _read_json(ws / "lab_inference.json"),
        "environment_lab": _read_json(ws / "lab_environment.json"),
        "research_lab": _read_json(ws / "lab_research.json"),
    }
    branch_outcome = _read_json(ws / "branch_outcome.json")
    summary = {
        "schema": "rsi_lab_flywheel_summary_v1",
        "labs_verified_count": len(labs),
        "all_eight_labs_wired": len(labs) == 8,
        "decision": labs["research_lab"]["decision"],
        "research_verdict": labs["research_lab"]["verdict"],
        "branch": branch_outcome["branch"],
        "publish_branch_executed": (ws / "publish_branch_executed.marker").is_file(),
        "hold_branch_executed": (ws / "hold_branch_executed.marker").is_file(),
        "labs": labs,
        "branch_outcome": branch_outcome,
    }
    write_json(ws / "flywheel_summary.json", summary)
    sys.stdout.write(json.dumps(summary, indent=2, sort_keys=True) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="8-Lab Lattice Flywheel step runner")
    parser.add_argument(
        "step",
        choices=(
            "prepare",
            "data-lab",
            "trace-lab",
            "compiler-lab",
            "memory-lab",
            "systems-lab",
            "inference-lab",
            "env-lab",
            "research-gate",
            "render-publish",
            "record-hold",
            "summary",
        ),
    )
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--scenario", default=os.environ.get("RSI_FLYWHEEL_SCENARIO", "promote"))
    args = parser.parse_args(argv)
    ws = Path(args.workspace)

    dispatch = {
        "prepare": lambda: _step_prepare(ws, args.scenario),
        "data-lab": lambda: _step_data_lab(ws),
        "trace-lab": lambda: _step_trace_lab(ws),
        "compiler-lab": lambda: _step_compiler_lab(ws),
        "memory-lab": lambda: _step_memory_lab(ws),
        "systems-lab": lambda: _step_systems_lab(ws),
        "inference-lab": lambda: _step_inference_lab(ws),
        "env-lab": lambda: _step_env_lab(ws),
        "research-gate": lambda: _step_research_gate(ws),
        "render-publish": lambda: _step_render_publish(ws),
        "record-hold": lambda: _step_record_hold(ws),
        "summary": lambda: _step_summary(ws),
    }
    dispatch[args.step]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

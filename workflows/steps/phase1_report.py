#!/usr/bin/env python3
"""Lattice step: Phase-1 readiness gate fan-in + summary receipt + §8 scorecard.

Reads the per-node receipts written into the shared Lattice workspace by the
upstream nodes (`build-b2-data`, `data-lab-custody`, `eval-model`,
`trace-and-noble-check`), re-verifies the tamper-evident readiness-gate receipt
emitted by `bootstrap_nemotron.py eval-model --readiness-out` with
`readiness_gate.verify_receipt_sha256`, and emits:

* `<workspace>/phase1_summary.json` — aggregate-only structured summary receipt
* `<workspace>/phase1_scorecard.md` — Plain-English `AGENTS.md §8` scorecard

Pipeline verdict semantics (honest, never inflated):

* `PHASE1_PIPELINE_PASS` — every pipeline node produced a valid receipt
  (custody PASS, trace-lab valid, noble parity not mismatched, readiness
  receipt SHA valid). The *readiness* verdict (`READY_FOR_AUTONOMOUS_FORK_RSI`
  vs `CONTINUE_NEON_BOOTSTRAP`) is reported separately and is NOT promoted.
* `PHASE1_PIPELINE_FAIL` — any receipt missing/invalid (exit 1, fail-closed).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common  # noqa: E402

_common.ensure_import_paths()

import readiness_gate  # noqa: E402


def _bar(ratio: float, width: int = 20) -> str:
    ratio = max(0.0, min(1.0, ratio))
    filled = int(round(ratio * width))
    return "█" * filled + "░" * (width - filled)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", required=True, type=Path)
    args = parser.parse_args(argv)
    ws: Path = args.workspace

    problems: list[str] = []

    def _load(name: str):
        path = ws / name
        if not path.is_file():
            problems.append(f"missing receipt: {name}")
            return {}
        try:
            return _common.load_json(path)
        except json.JSONDecodeError as exc:
            problems.append(f"invalid JSON in {name}: {exc}")
            return {}

    manifest = _load("build_data.json")
    custody = _load("datalab.json")
    evaluation = _load("eval.json")
    readiness = _load("readiness.json")
    trace_noble = _load("trace_noble_check.json")

    readiness_sha_ok = bool(readiness) and readiness_gate.verify_receipt_sha256(readiness)
    if readiness and not readiness_sha_ok:
        problems.append("readiness receipt SHA-256 mismatch (tampered?)")
    if manifest and manifest.get("status") != "OK":
        problems.append("build-data did not report status OK")
    if custody and not (custody.get("ok") and custody.get("cross_split_overlap_count") == 0
                        and custody.get("nwsp_hygiene_violation_count") == 0):
        problems.append("data-lab custody did not PASS with 0 overlap / 0 NWSP-1 violations")
    if trace_noble and trace_noble.get("status") != "PASS":
        problems.append("trace-lab / noble parity check did not PASS")
    if evaluation and evaluation.get("teacher_calls", 0) != 0:
        problems.append("teacher_calls != 0 in eval receipt")

    solo = evaluation.get("solo_ssa", {}) if evaluation else {}
    swarm = evaluation.get("swarm_nwsp1", {}) if evaluation else {}
    oof = evaluation.get("oof_36_retention", {}) if evaluation else {}
    noble = trace_noble.get("noble_parity", {}) if trace_noble else {}
    trace = trace_noble.get("trace_lab", {}) if trace_noble else {}

    pipeline_verdict = "PHASE1_PIPELINE_PASS" if not problems else "PHASE1_PIPELINE_FAIL"
    summary = {
        "schema_version": "rsi-lab.lattice.phase1-summary/v1",
        "workflow": "nemotron-phase1-bootstrap",
        "scope_qualifier": _common.SCOPE_QUALIFIER,
        "target_provenance": (
            "Phase-1 bootstrap eval; rollouts from "
            + ("offline deterministic mock backend (0 GPU / 0 network)" if evaluation.get("dry_run_mock") else "live vLLM endpoint (NEMOTRON_EVAL_ENDPOINT)")
            + "; peers driven by the same checkpoint over NWSP-1; teacher_calls = 0; optimizer_updates = 0"
        ),
        "dry_run_mock": bool(evaluation.get("dry_run_mock", False)),
        "teacher_calls": evaluation.get("teacher_calls", 0),
        "optimizer_updates": 0,
        "noble_repo_writes": noble.get("noble_repo_writes", 0),
        "curriculum_version": manifest.get("curriculum_version"),
        "unified_train_sha256": manifest.get("unified_train_sha256"),
        "data_lab": {
            "verdict": custody.get("verdict"),
            "cross_split_overlap_count": custody.get("cross_split_overlap_count"),
            "nwsp_hygiene_violation_count": custody.get("nwsp_hygiene_violation_count"),
            "manifest_sha256": custody.get("manifest_sha256"),
        },
        "trace_lab": {"verdict": trace.get("verdict"), "valid": trace.get("valid")},
        "noble_parity": {
            "status": noble.get("status"),
            "noble_cli_ran": noble.get("noble_cli_ran"),
            "noble_git_commit": noble.get("noble_git_commit"),
            "noble_repo_untouched": noble.get("noble_repo_untouched"),
        },
        "eval": {
            "label": evaluation.get("label"),
            "model": evaluation.get("model"),
            "receipt_sha256": evaluation.get("receipt_sha256"),
            "solo_pass": solo.get("passed"), "solo_n": solo.get("n_tasks"),
            "swarm_pass": swarm.get("passed"), "swarm_n": swarm.get("n_tasks"),
            "swarm_net_gain": swarm.get("net_gain"), "swarm_mcnemar_p1": swarm.get("mcnemar_p1"),
            "oof_36_passed": oof.get("passed"), "oof_36_total": oof.get("total"),
        },
        "readiness": {
            "verdict": readiness.get("verdict"),
            "bars_passed": readiness.get("bars_passed_count"),
            "bars_total": readiness.get("bars_total_count"),
            "receipt_sha256": readiness.get("receipt_sha256"),
            "sha256_valid": readiness_sha_ok,
            "failed_error_codes": readiness.get("failed_error_codes", []),
        },
        "problems": problems,
        "pipeline_verdict": pipeline_verdict,
    }
    summary_sha = _common.write_json(ws / "phase1_summary.json", summary)

    bars_passed = readiness.get("bars_passed_count") or 0
    bars_total = readiness.get("bars_total_count") or 4
    ready = readiness.get("verdict") == "READY_FOR_AUTONOMOUS_FORK_RSI"
    mode = "OFFLINE DRY-RUN MOCK" if summary["dry_run_mock"] else "LIVE ENDPOINT"
    lines = [
        f"# Phase-1 Bootstrap via Lattice — `{evaluation.get('label', '?')}` [{mode}]",
        "",
        "## 1. Bottom Line",
        "We ran the whole Phase-1 check-up (build the B2 lesson pack, audit it for leaks, quiz the model, "
        "check the team-chat trace and the compiler) as one Lattice workflow. "
        f"**Did the AI get smarter on its own?** **No — this step only checks readiness; it does not self-improve.** "
        f"**Ready to cut the cord?** **{'Yes' if ready else 'Not yet'}** ({bars_passed}/{bars_total} readiness bars). "
        f"**Pipeline health:** {'all nodes passed' if not problems else 'FAILED: ' + '; '.join(problems)}.",
        "",
        "## 2. How Close Are We to Provable RSI?",
        f"- {'✅' if not problems else '🔄'} Pipeline Valid (Lattice DAG, custody, trace, compiler parity)",
        f"- {'✅' if ready else '🔄'} Phase-2 Readiness Gate ({bars_passed}/{bars_total} bars)",
        "- ⬜ 1st-Gen Weight Gain G0→G1",
        "- ⬜ 2nd-Gen Compounding G1→G2",
        "- ⬜ Blind External Lockbox",
        "",
        "## 3. Plain-English Scoreboard",
        "| Everyday Check | Result |",
        "|---|---|",
        f"| Lesson pack leak audit (`data-lab`) | {custody.get('verdict')} — overlap `{custody.get('cross_split_overlap_count')}`, bad wire frames `{custody.get('nwsp_hygiene_violation_count')}` |",
        f"| Solo AI code repair | `{solo.get('passed')}/{solo.get('n_tasks')}` solved |",
        f"| 3-agent team code repair | `{swarm.get('passed')}/{swarm.get('n_tasks')}` solved (net `{swarm.get('net_gain')}` vs solo, p = {swarm.get('mcnemar_p1')} = chance this was luck) |",
        f"| Everyday chat skills kept | `{oof.get('passed')}/{oof.get('total')}` |",
        f"| Team-chat trace checker (`trace-lab`) | {trace.get('verdict')} |",
        f"| Real compiler agrees (`noble-lower`) | {noble.get('status')} (CLI ran: {noble.get('noble_cli_ran')}, repo untouched: {noble.get('noble_repo_untouched')}) |",
        f"| Readiness gate | {readiness.get('verdict')} (receipt untampered: {readiness_sha_ok}) |",
        "",
        "## 4. Visual Bar Chart",
        "```text",
        f"Readiness bars   [{_bar(bars_passed / bars_total if bars_total else 0)}] {bars_passed}/{bars_total}",
        f"Pipeline nodes   [{_bar(1.0 if not problems else 0.5)}] {'5/5' if not problems else 'partial'}",
        "```",
        "",
        "## 5. What We Learned & What Happens Next",
        "- The full Phase-1 pipeline now runs as one typed, reproducible Lattice DAG with per-node receipts.",
        "- Readiness failures are reported verbatim, not hidden: " + (", ".join(readiness.get("failed_error_codes", [])[:4]) or "none") + ".",
        "- Next: keep bootstrapping until the readiness gate says `READY_FOR_AUTONOMOUS_FORK_RSI`, then run the Phase-3 workflow.",
        "",
        "_Campaign Ledger Status (`AGENTS.md §2.8`): `nemotron_autonomous_fork_rsi` Phase-1 via Lattice — no promotion decision made; "
        "`existing_campaign_alpha_spent = 0.0`; no new round, `no_advance_streak` unchanged._",
        "",
    ]
    (ws / "phase1_scorecard.md").write_text("\n".join(lines), encoding="utf-8")

    print(json.dumps({
        "step": "readiness-gate-and-report",
        "pipeline_verdict": pipeline_verdict,
        "readiness_verdict": readiness.get("verdict"),
        "bars": f"{bars_passed}/{bars_total}",
        "dry_run_mock": summary["dry_run_mock"],
        "summary_sha256": summary_sha,
        "problems": problems,
    }, sort_keys=True))
    return 0 if not problems else 1


if __name__ == "__main__":
    raise SystemExit(main())

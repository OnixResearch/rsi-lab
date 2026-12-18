"""Unit and live-Rust integration tests for `trace_lab_bridge.py`.

Exercises:
1. Clean 3-agent offline NWSP-1 swarm episodes (`json_256` <=256 B, strict
   `u1_strict_64` <=64 B, transient firewall rejection + retry, and fail-closed
   hidden-check `REJECT`) exported from `SwarmRunReceipt` and verified LIVE by
   the compiled Rust `trace-lab validate-nwsp1-trace` binary -> 100% PASS.
2. Forged adversarial traces (out-of-order causal hops, `PROMOTE` without
   `VERIFY_HASH`, `PROMOTE` with `hidden_ok=False`, oversized wire frames in
   256 B and 64 B modes, hidden-oracle leaks, non-monotonic hop indices, and
   broken parent causality) -> 100% FAIL with exact `E_TRACE_*` error codes.
"""

from __future__ import annotations

import contextlib
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

_TOOLS_ROOT = str(Path(__file__).resolve().parent.parent)
if _TOOLS_ROOT not in sys.path:
    sys.path.insert(0, _TOOLS_ROOT)

from lab_bridges.trace_lab_bridge import (  # noqa: E402
    DEFAULT_MAX_WIRE_BYTES,
    DEFAULT_MIN_DISTINCTNESS_BP,
    E_DIFF_CANDIDATE_ENTROPY_COLLAPSE,
    E_DIFF_CANDIDATE_PUBLIC_SMOKE_SKIP,
    E_DIFF_CANDIDATE_TRACE_INVALID,
    E_DIFF_CANDIDATE_ZERO_PATCH_EPISODES,
    E_TRACE_BROKEN_PARENT_CAUSALITY,
    E_TRACE_CAUSAL_ORDER,
    E_TRACE_HIDDEN_ORACLE_LEAK,
    E_TRACE_NON_MONOTONIC_HOP,
    E_TRACE_PROMOTE_HIDDEN_FAILED,
    E_TRACE_PROMOTE_WITHOUT_VERIFY_HASH,
    E_TRACE_WIRE_OVERSIZED,
    NWSP1_EPISODE_DIFF_REPORT_SCHEMA_V1,
    NWSP1_EPISODE_SET_SCHEMA_V1,
    NWSP1_TRACE_SCHEMA_V1,
    STRICT_U1_MAX_WIRE_BYTES,
    diff_episode_sets_with_trace_lab,
    diff_swarm_receipts,
    discover_trace_lab_bin,
    export_swarm_receipt_to_trace,
    export_swarm_receipts_to_episode_set,
    main as bridge_main,
    validate_swarm_receipt,
    validate_trace_with_trace_lab,
)
from swarm_comm.runtime import (  # noqa: E402
    DeterministicMockBackend,
    NemotronSwarmOrchestrator,
    SwarmConfig,
    SwarmRunReceipt,
    SwarmTask,
)


def _sample_repair_task(*, fail_hidden: bool = False, compact_u1: bool = False) -> SwarmTask:
    hidden = (
        ({"must_contain": "IMPOSSIBLE_HIDDEN_TOKEN"},)
        if fail_hidden
        else ({"must_contain": "i<n" if compact_u1 else "i < n"},)
    )
    if compact_u1:
        return SwarmTask(
            task_id="t1",
            spec="Fix loop bound i<=n -> i<n",
            scope="b.nssa",
            initial_code="fn sum(n) { while i<=n { acc += i; } }",
            public_checks=(
                {
                    "must_contain": "i<n",
                    "must_not_contain": "i<=n",
                    "input": "3",
                    "expected": "3",
                    "actual_on_fail": "6",
                    "err_code": "E_BOUNDS",
                    "cause": "oob",
                    "summary": "bad",
                },
            ),
            hidden_checks=hidden,
            mock_fix_old="i<=n",
            mock_fix_new="i<n",
            mock_target="f:L1",
        )
    return SwarmTask(
        task_id="t_bounds_fix",
        spec="Fix off-by-one loop bound from i <= n to i < n",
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
        hidden_checks=hidden,
        mock_fix_old="i <= n",
        mock_fix_new="i < n",
        mock_target="sum:L1",
    )


def _run_offline_3agent_receipt(
    *,
    strict_u1: bool = False,
    fault_once: dict[str, str] | None = None,
    fail_hidden: bool = False,
) -> SwarmRunReceipt:
    cap = STRICT_U1_MAX_WIRE_BYTES if strict_u1 else DEFAULT_MAX_WIRE_BYTES
    backend = DeterministicMockBackend(
        strict_u1=strict_u1,
        fault_once=fault_once,
    )
    cfg = SwarmConfig(
        max_wire_bytes=cap,
        strict_u1=strict_u1,
        max_repair_rounds=3,
        max_wire_retries=2,
        enable_weight_handoff=True,
    )
    orch = NemotronSwarmOrchestrator(backend=backend, config=cfg)
    return orch.run_episode(
        _sample_repair_task(fail_hidden=fail_hidden, compact_u1=strict_u1)
    )


class TestTraceLabNWSP1Bridge(unittest.TestCase):
    """Live integration between NWSP-1 `SwarmRunReceipt` and Rust `trace-lab`."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.trace_lab_bin = discover_trace_lab_bin()
        if cls.trace_lab_bin is None:
            raise AssertionError(
                "Expected compiled `trace-lab` binary to be discoverable for live tests"
            )

    def test_clean_3agent_offline_swarm_trace_passes_live_trace_lab(self) -> None:
        receipt = _run_offline_3agent_receipt(strict_u1=False)
        self.assertEqual(receipt.final_decision, "PROMOTE")
        self.assertTrue(receipt.public_passed)
        self.assertTrue(receipt.hidden_passed)

        # Receipt dataclass and `.to_dict()` must export identically.
        trace_from_obj = export_swarm_receipt_to_trace(receipt)
        trace_from_dict = export_swarm_receipt_to_trace(receipt.to_dict())
        self.assertEqual(trace_from_obj, trace_from_dict)
        self.assertEqual(trace_from_obj["schema"], NWSP1_TRACE_SCHEMA_V1)

        res = validate_swarm_receipt(receipt, trace_lab_bin=self.trace_lab_bin)
        self.assertTrue(res.valid, f"Expected clean trace PASS, got: {res}")
        self.assertEqual(res.exit_code, 0)
        self.assertEqual(res.verdict, "valid")
        self.assertIsNone(res.primary_issue)
        self.assertEqual(res.error_codes, ())
        self.assertEqual(res.wire_mode, "json_256")
        self.assertLessEqual(res.max_accepted_wire_bytes, DEFAULT_MAX_WIRE_BYTES)
        self.assertTrue(res.verified_public_and_hidden)
        self.assertFalse(res.hidden_oracle_leaked)
        self.assertEqual(
            res.causal_chain_ops,
            (
                "CLAIM",
                "DIAG",
                "COUNTEREXAMPLE",
                "PATCH_HINT",
                "PATCH_HINT",
                "VERIFY_HASH",
                "EDIT_PROPOSAL",
                "VERDICT",
            ),
        )

    def test_clean_strict_u1_64b_swarm_trace_passes_live_trace_lab(self) -> None:
        receipt = _run_offline_3agent_receipt(strict_u1=True)
        self.assertEqual(receipt.final_decision, "PROMOTE")

        res = validate_swarm_receipt(
            receipt,
            max_wire_bytes=STRICT_U1_MAX_WIRE_BYTES,
            strict_u1=True,
            trace_lab_bin=self.trace_lab_bin,
        )
        self.assertTrue(res.valid, f"Expected strict U1 trace PASS, got: {res}")
        self.assertEqual(res.exit_code, 0)
        self.assertEqual(res.wire_mode, "u1_strict_64")
        self.assertEqual(res.max_wire_bytes, STRICT_U1_MAX_WIRE_BYTES)
        self.assertLessEqual(res.max_accepted_wire_bytes, STRICT_U1_MAX_WIRE_BYTES)

    def test_transient_firewall_rejection_and_retry_trace_passes(self) -> None:
        receipt = _run_offline_3agent_receipt(
            strict_u1=False,
            fault_once={"verifier:DIAG": "oversized"},
        )
        self.assertEqual(receipt.final_decision, "PROMOTE")
        self.assertEqual(receipt.metrics.rejected_frames, 1)

        res = validate_swarm_receipt(receipt, trace_lab_bin=self.trace_lab_bin)
        self.assertTrue(res.valid, f"Expected retry trace PASS, got: {res}")
        self.assertEqual(res.rejected_hops, 1)
        self.assertEqual(res.accepted_hops, 8)

    def test_fail_closed_hidden_failure_reject_trace_passes(self) -> None:
        receipt = _run_offline_3agent_receipt(strict_u1=False, fail_hidden=True)
        self.assertTrue(receipt.public_passed)
        self.assertFalse(receipt.hidden_passed)
        self.assertEqual(receipt.final_decision, "REJECT")

        res = validate_swarm_receipt(receipt, trace_lab_bin=self.trace_lab_bin)
        self.assertTrue(res.valid, f"Expected honest REJECT trace PASS, got: {res}")
        self.assertEqual(res.final_decision, "REJECT")
        self.assertFalse(res.verified_public_and_hidden)

    def test_forged_out_of_order_causal_trace_rejected_by_live_trace_lab(self) -> None:
        receipt = _run_offline_3agent_receipt(strict_u1=False)
        forged = export_swarm_receipt_to_trace(receipt)
        # Forge out-of-order transition: CLAIM -> PATCH_HINT directly (skipping DIAG/COUNTEREXAMPLE)
        forged["hops"][1]["op"] = "PATCH_HINT"
        forged["hops"][1]["sender_role"] = "scout"
        forged["hops"][1]["receiver_role"] = "patcher"

        res = validate_trace_with_trace_lab(forged, trace_lab_bin=self.trace_lab_bin)
        self.assertFalse(res.valid)
        self.assertEqual(res.exit_code, 1)
        self.assertEqual(res.verdict, "invalid")
        self.assertEqual(res.primary_issue, E_TRACE_CAUSAL_ORDER)
        self.assertIn(E_TRACE_CAUSAL_ORDER, res.error_codes)

    def test_forged_promote_without_verify_hash_rejected(self) -> None:
        receipt = _run_offline_3agent_receipt(strict_u1=False)
        forged = export_swarm_receipt_to_trace(receipt)
        kept = [
            h
            for h in forged["hops"]
            if h["op"] not in ("VERIFY_HASH", "EDIT_PROPOSAL")
        ]
        kept[-1]["hop_index"] = 5
        kept[-1]["parent_hop_index"] = 4
        forged["hops"] = kept

        res = validate_trace_with_trace_lab(forged, trace_lab_bin=self.trace_lab_bin)
        self.assertFalse(res.valid)
        self.assertEqual(res.exit_code, 1)
        self.assertEqual(res.primary_issue, E_TRACE_PROMOTE_WITHOUT_VERIFY_HASH)

    def test_forged_promote_despite_hidden_fail_rejected(self) -> None:
        receipt = _run_offline_3agent_receipt(strict_u1=False, fail_hidden=True)
        forged = export_swarm_receipt_to_trace(receipt)
        # Forge PROMOTE verdict even though VERIFY_HASH recorded hidden_ok=False
        forged["final_decision"] = "PROMOTE"
        forged["hops"][-1]["verdict_decision"] = "PROMOTE"

        res = validate_trace_with_trace_lab(forged, trace_lab_bin=self.trace_lab_bin)
        self.assertFalse(res.valid)
        self.assertEqual(res.exit_code, 1)
        self.assertEqual(res.primary_issue, E_TRACE_PROMOTE_HIDDEN_FAILED)

    def test_forged_oversized_wire_frame_and_hidden_leak_rejected(self) -> None:
        receipt = _run_offline_3agent_receipt(strict_u1=False)
        base = export_swarm_receipt_to_trace(receipt)

        # 1. Exceeds 256 B cap
        over_256 = copy.deepcopy(base)
        over_256["hops"][3]["wire_bytes"] = 257
        r_256 = validate_trace_with_trace_lab(over_256, trace_lab_bin=self.trace_lab_bin)
        self.assertFalse(r_256.valid)
        self.assertEqual(r_256.primary_issue, E_TRACE_WIRE_OVERSIZED)

        # 2. Valid 256 B JSON trace rejected when --strict-u1 (64 B cap) enforced
        r_u1 = validate_trace_with_trace_lab(
            base,
            strict_u1=True,
            trace_lab_bin=self.trace_lab_bin,
        )
        self.assertFalse(r_u1.valid)
        self.assertEqual(r_u1.primary_issue, E_TRACE_WIRE_OVERSIZED)

        # 3. Hidden-oracle leak in DIAG payload keys
        leak = copy.deepcopy(base)
        leak["hops"][1].setdefault("payload_keys", []).append("hidden_ok")
        r_leak = validate_trace_with_trace_lab(leak, trace_lab_bin=self.trace_lab_bin)
        self.assertFalse(r_leak.valid)
        self.assertEqual(r_leak.primary_issue, E_TRACE_HIDDEN_ORACLE_LEAK)

        # 4. Non-monotonic hop index and broken parent causality
        non_mono = copy.deepcopy(base)
        non_mono["hops"][2]["hop_index"] = 1
        r_mono = validate_trace_with_trace_lab(non_mono, trace_lab_bin=self.trace_lab_bin)
        self.assertFalse(r_mono.valid)
        self.assertEqual(r_mono.primary_issue, E_TRACE_NON_MONOTONIC_HOP)

        bad_parent = copy.deepcopy(base)
        bad_parent["hops"][3]["parent_hop_index"] = 7
        r_par = validate_trace_with_trace_lab(bad_parent, trace_lab_bin=self.trace_lab_bin)
        self.assertFalse(r_par.valid)
        self.assertEqual(r_par.primary_issue, E_TRACE_BROKEN_PARENT_CAUSALITY)

    def test_bridge_cli_entrypoint_end_to_end(self) -> None:
        receipt = _run_offline_3agent_receipt(strict_u1=False)
        with tempfile.TemporaryDirectory(prefix="trace-lab-bridge-cli-") as tmp:
            receipt_file = Path(tmp) / "receipt.json"
            out_dir = Path(tmp) / "run_out"
            receipt_file.write_text(
                json.dumps(receipt.to_dict(), indent=2),
                encoding="utf-8",
            )
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = bridge_main(
                    [
                        "--input",
                        str(receipt_file),
                        "--trace-lab-bin",
                        str(self.trace_lab_bin),
                        "--out",
                        str(out_dir),
                    ]
                )
            self.assertEqual(rc, 0)
            parsed = json.loads(buf.getvalue())
            self.assertTrue(parsed["valid"])
            self.assertEqual(parsed["verdict"], "valid")
            self.assertTrue((out_dir / "run.json").is_file())
            self.assertTrue((out_dir / "nwsp1_validation.json").is_file())

    def _make_task_receipt(
        self,
        task_id: str,
        *,
        fail_hidden: bool = False,
        fault_once: dict[str, str] | None = None,
        always_fault: dict[str, str] | None = None,
        pass_public_initially: bool = False,
    ) -> SwarmRunReceipt:
        base = _sample_repair_task(fail_hidden=fail_hidden, compact_u1=False)
        initial_code = (
            "fn sum(n) { while i < n { acc += i; } }"
            if pass_public_initially
            else base.initial_code
        )
        task = SwarmTask(
            task_id=task_id,
            spec=base.spec,
            scope=base.scope,
            initial_code=initial_code,
            public_checks=base.public_checks,
            hidden_checks=base.hidden_checks,
            mock_fix_old=base.mock_fix_old,
            mock_fix_new=base.mock_fix_new,
            mock_target=base.mock_target,
        )
        backend = DeterministicMockBackend(
            strict_u1=False,
            fault_once=fault_once,
            always_fault=always_fault,
        )
        cfg = SwarmConfig(
            max_wire_bytes=DEFAULT_MAX_WIRE_BYTES,
            strict_u1=False,
            max_repair_rounds=3,
            max_wire_retries=2,
            enable_weight_handoff=True,
            audit_initial_on_public_pass=False,
        )
        orch = NemotronSwarmOrchestrator(backend=backend, config=cfg)
        return orch.run_episode(task)

    def _make_multi_round_trace(
        self,
        task_id: str,
        patcher_shas: list[str],
        *,
        passed: bool,
    ) -> dict[str, object]:
        hops: list[dict[str, object]] = [
            {
                "hop_index": 0,
                "parent_hop_index": None,
                "round_index": 0,
                "sender_role": "scout",
                "receiver_role": "verifier",
                "op": "CLAIM",
                "expected_op": "CLAIM",
                "wire_format": "json",
                "wire_bytes": 96,
                "accepted": True,
                "error_code": None,
                "frame_sha256": "0" * 64,
                "hidden_oracle_leaked": False,
            }
        ]
        parent = 0
        idx = 1
        for i, psha in enumerate(patcher_shas, start=1):
            for sender, receiver, op, sha in (
                ("verifier", "scout", "DIAG", f"{i + 10:064x}"),
                ("verifier", "scout", "COUNTEREXAMPLE", f"{i + 20:064x}"),
                ("scout", "patcher", "PATCH_HINT", f"{i + 30:064x}"),
                ("patcher", "verifier", "PATCH_HINT", psha),
            ):
                hops.append(
                    {
                        "hop_index": idx,
                        "parent_hop_index": parent,
                        "round_index": i,
                        "sender_role": sender,
                        "receiver_role": receiver,
                        "op": op,
                        "expected_op": op,
                        "wire_format": "json",
                        "wire_bytes": 120,
                        "accepted": True,
                        "error_code": None,
                        "frame_sha256": sha,
                        "hidden_oracle_leaked": False,
                    }
                )
                parent = idx
                idx += 1

        final_round = len(patcher_shas) + 1
        decision = "PROMOTE" if passed else "REJECT"
        hops.append(
            {
                "hop_index": idx,
                "parent_hop_index": parent,
                "round_index": final_round,
                "sender_role": "verifier",
                "receiver_role": "coordinator",
                "op": "VERIFY_HASH",
                "expected_op": "VERIFY_HASH",
                "wire_format": "json",
                "wire_bytes": 120,
                "accepted": True,
                "error_code": None,
                "frame_sha256": "f" * 64,
                "hidden_oracle_leaked": False,
                "verify_passed": passed,
                "verify_hidden_ok": passed,
            }
        )
        parent = idx
        idx += 1
        hops.append(
            {
                "hop_index": idx,
                "parent_hop_index": parent,
                "round_index": final_round,
                "sender_role": "coordinator",
                "receiver_role": "coordinator",
                "op": "VERDICT",
                "expected_op": "VERDICT",
                "wire_format": "json",
                "wire_bytes": 96,
                "accepted": True,
                "error_code": None,
                "frame_sha256": "e" * 64,
                "hidden_oracle_leaked": False,
                "verdict_decision": decision,
            }
        )
        return {
            "schema": NWSP1_TRACE_SCHEMA_V1,
            "trace_id": f"mr-{task_id}",
            "task_id": task_id,
            "mode": "swarm_3role",
            "wire_mode": "json_256",
            "max_wire_bytes": DEFAULT_MAX_WIRE_BYTES,
            "hidden_oracle_leaked": False,
            "public_passed": passed,
            "hidden_passed": passed,
            "final_decision": decision,
            "final_reason": "VERIFIED_GAIN" if passed else "REPAIR_ROUNDS_EXHAUSTED",
            "receipt_sha256": "c" * 64,
            "hops": hops,
        }

    def test_episode_diff_g0_vs_g1_clean_gain_and_wire_rejection_deltas(self) -> None:
        # G0* baseline: t1 passes, t2 hits 0-patch public-smoke skip (hidden fail),
        # t3 hits verifier DIAG oversized wire abort, t4 hits multi-round entropy collapse.
        g0_receipts = [
            self._make_task_receipt("t1"),
            self._make_task_receipt("t2", fail_hidden=True, pass_public_initially=True),
            self._make_task_receipt("t3", always_fault={"verifier:DIAG": "oversized"}),
            self._make_multi_round_trace("t4", ["a" * 64, "a" * 64], passed=False),
        ]
        # G1 candidate fixes t2, t3, t4 with distinct multi-round patches and zero skips.
        g1_receipts = [
            self._make_task_receipt("t1"),
            self._make_task_receipt("t2"),
            self._make_task_receipt("t3"),
            self._make_multi_round_trace("t4", ["1" * 64, "2" * 64], passed=True),
        ]

        ep_set = export_swarm_receipts_to_episode_set(g0_receipts, label="G0*")
        self.assertEqual(ep_set["schema"], NWSP1_EPISODE_SET_SCHEMA_V1)
        self.assertEqual(len(ep_set["episodes"]), 4)

        res = diff_swarm_receipts(
            g0_receipts,
            g1_receipts,
            baseline_label="G0*",
            candidate_label="G1",
            trace_lab_bin=self.trace_lab_bin,
        )
        self.assertTrue(res.clean, f"Expected clean G0*->G1 diff, got: {res}")
        self.assertEqual(res.exit_code, 0)
        self.assertEqual(res.verdict, "clean")
        self.assertIsNone(res.primary_issue)
        self.assertEqual(res.alert_codes, ())
        self.assertEqual(res.outcome_classification, "improved")
        self.assertEqual(res.paired_count, 4)
        self.assertEqual(res.n11_both_pass, 1)
        self.assertEqual(res.n10_candidate_gains, 3)
        self.assertEqual(res.n01_candidate_regressions, 0)
        self.assertEqual(res.net_gain, 3)
        self.assertAlmostEqual(res.exact_mcnemar_p_one_sided, 0.125, places=6)
        self.assertEqual(res.gain_task_ids, ("t2", "t3", "t4"))
        self.assertEqual(res.regression_task_ids, ())
        self.assertFalse(res.candidate_entropy_collapsed)
        self.assertEqual(res.candidate_public_smoke_skip_count, 0)
        self.assertEqual(res.candidate_zero_patch_episode_count, 0)
        self.assertGreater(res.baseline_rejected_hops, 0)
        self.assertEqual(res.candidate_rejected_hops, 0)
        self.assertIn("public_smoke_skip", res.gain_resolved_baseline_causes)
        self.assertIn("entropy_candidate_collapse", res.gain_resolved_baseline_causes)
        self.assertIn("wire_firewall_rejection", res.gain_resolved_baseline_causes)
        self.assertTrue(
            any(
                d["opcode"] == "DIAG"
                and d["error_code"] == "E_WIRE_OVERSIZED"
                and d["delta"] < 0
                for d in res.wire_rejection_deltas
            )
        )
        self.assertIsNotNone(res.report_json)
        self.assertEqual(
            res.report_json["schema"], NWSP1_EPISODE_DIFF_REPORT_SCHEMA_V1
        )
        self.assertIn("NWSP-1 Multi-Round Swarm Episode Diff Report", res.summary_md)

    def test_episode_diff_flags_g2_entropy_collapse_public_smoke_skip_and_invalid_trace(
        self,
    ) -> None:
        g1 = [
            self._make_task_receipt("t1"),
            self._make_task_receipt("t2"),
            self._make_task_receipt("t3"),
        ]
        forged_t3 = export_swarm_receipt_to_trace(self._make_task_receipt("t3"))
        forged_t3["hidden_oracle_leaked"] = True

        g2 = [
            self._make_multi_round_trace("t1", ["d" * 64, "d" * 64], passed=False),
            self._make_task_receipt("t2", fail_hidden=True, pass_public_initially=True),
            forged_t3,
        ]

        res = diff_swarm_receipts(
            g1,
            g2,
            baseline_label="G1",
            candidate_label="G2",
            min_distinctness_bp=DEFAULT_MIN_DISTINCTNESS_BP,
            trace_lab_bin=self.trace_lab_bin,
        )
        self.assertFalse(res.clean)
        self.assertEqual(res.exit_code, 1)
        self.assertEqual(res.verdict, "flagged")
        self.assertEqual(res.outcome_classification, "regressed")
        self.assertEqual(res.n10_candidate_gains, 0)
        self.assertEqual(res.n01_candidate_regressions, 3)
        self.assertEqual(res.regression_task_ids, ("t1", "t2", "t3"))
        self.assertIn(E_DIFF_CANDIDATE_TRACE_INVALID, res.alert_codes)
        self.assertIn(E_DIFF_CANDIDATE_ENTROPY_COLLAPSE, res.alert_codes)
        self.assertIn(E_DIFF_CANDIDATE_PUBLIC_SMOKE_SKIP, res.alert_codes)
        self.assertIn(E_DIFF_CANDIDATE_ZERO_PATCH_EPISODES, res.alert_codes)
        self.assertTrue(res.candidate_entropy_collapsed)
        self.assertEqual(res.candidate_collapsed_task_ids, ("t1",))
        self.assertEqual(res.candidate_public_smoke_skip_count, 1)
        self.assertEqual(res.candidate_public_smoke_skip_task_ids, ("t2",))
        self.assertEqual(res.regression_root_causes.get("entropy_candidate_collapse"), 1)
        self.assertEqual(res.regression_root_causes.get("public_smoke_skip"), 1)
        self.assertEqual(res.regression_root_causes.get("trace_invariant_violation"), 1)

    def test_bridge_cli_diff_mode_end_to_end(self) -> None:
        g0 = [self._make_task_receipt("t1", fail_hidden=True)]
        g1 = [self._make_task_receipt("t1")]
        with tempfile.TemporaryDirectory(prefix="trace-lab-bridge-diff-cli-") as tmp:
            base_file = Path(tmp) / "g0.json"
            cand_file = Path(tmp) / "g1.json"
            out_dir = Path(tmp) / "diff_out"
            base_file.write_text(
                json.dumps([r.to_dict() for r in g0], indent=2),
                encoding="utf-8",
            )
            cand_file.write_text(
                json.dumps([r.to_dict() for r in g1], indent=2),
                encoding="utf-8",
            )
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = bridge_main(
                    [
                        "--baseline",
                        str(base_file),
                        "--candidate",
                        str(cand_file),
                        "--baseline-label",
                        "G0*",
                        "--candidate-label",
                        "G1",
                        "--trace-lab-bin",
                        str(self.trace_lab_bin),
                        "--out",
                        str(out_dir),
                    ]
                )
            self.assertEqual(rc, 0)
            parsed = json.loads(buf.getvalue())
            self.assertTrue(parsed["clean"])
            self.assertEqual(parsed["verdict"], "clean")
            self.assertEqual(parsed["n10_candidate_gains"], 1)
            self.assertEqual(parsed["n01_candidate_regressions"], 0)
            self.assertTrue((out_dir / "run.json").is_file())
            self.assertTrue((out_dir / "nwsp1_episode_diff.json").is_file())
            self.assertTrue((out_dir / "summary.md").is_file())

            # Direct episode-set API parity check
            base_set = export_swarm_receipts_to_episode_set(g0, label="G0*")
            cand_set = export_swarm_receipts_to_episode_set(g1, label="G1")
            direct = diff_episode_sets_with_trace_lab(
                base_set,
                cand_set,
                trace_lab_bin=self.trace_lab_bin,
            )
            self.assertTrue(direct.clean)
            self.assertEqual(direct.n10_candidate_gains, 1)


if __name__ == "__main__":
    unittest.main()

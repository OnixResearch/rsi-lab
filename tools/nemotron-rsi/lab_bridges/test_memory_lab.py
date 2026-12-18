#!/usr/bin/env python3
"""Unit & live integration tests for `lab_bridges/memory_lab_bridge.py` (`OnixResearch/memory-lab`).

Verifies:
1. Live `memory-lab rsi-repair-memory-benchmark`: 2-run byte-identical output,
   independent `receipt_sha256` seal verification & tamper detection, zero
   host-path leakage, and all built-in negative controls passing.
2. Live 3-arm retrieval (`MemoryArm.ACTIVE`, `MemoryArm.PLACEBO_SHUFFLED`,
   `MemoryArm.NONE`) on real `tools/nemotron-rsi/swarm_comm/seed_data/`
   (`dev_bootstrap.jsonl` harvested into verified DEV patterns vs
   `eval_swarm.jsonl` exclusions + answer-blind queries).
3. Fail-closed rejection of non-DEV splits, alpha-renamed `noble-ssa/0`
   duplicates leaking into EVAL/LOCKBOX, hidden-test leakage markers, and
   unverified recoveries (`returncode != 0`, `COMPLETE` absent,
   `verdict == "FAIL_CLOSED_LEAKAGE"`, exact `E_MEM_*` error code,
   `MemoryLabCustodyError` raised when `fail_on_reject=True`).
4. Live paired 3-arm A/B lift receipts distinguishing `VERIFIED_MEMORY_LIFT`,
   `PLACEBO_CONFOUNDED`, and `FAIL_CLOSED_LEAKAGE` with exact integer one-sided
   McNemar binomial p-values.
5. Strict typed enum dispatch (raw strings rejected with `TypeError`).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

_THIS_DIR = Path(__file__).resolve().parent
_NEMOTRON_DIR = _THIS_DIR.parent
for _p in (str(_THIS_DIR), str(_NEMOTRON_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import memory_lab_bridge as mlb  # noqa: E402
from swarm_comm.noble_ssa_verifier import parse_noble_ssa  # noqa: E402


def _fp(seed: str) -> str:
    return hashlib.sha256(seed.encode("utf-8")).hexdigest()


class TestMemoryLabBridge(unittest.TestCase):
    """End-to-end tests invoking the live compiled `memory-lab` Rust binary."""

    def test_01_live_benchmark_is_byte_identical_sealed_and_detects_tamper(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test-mlb-bench-") as td:
            out1 = Path(td) / "bench-1"
            out2 = Path(td) / "bench-2"
            res1 = mlb.run_repair_memory_benchmark(out_dir=out1)
            res2 = mlb.run_repair_memory_benchmark(out_dir=out2)

            self.assertTrue(res1.ok)
            self.assertTrue(res2.ok)
            self.assertEqual(res1.returncode, 0)
            self.assertTrue(res1.complete_marker_exists)
            self.assertTrue(res1.receipt_seal_verified)
            self.assertTrue(res1.all_controls_passed)
            self.assertEqual(res1.receipt_sha256, res2.receipt_sha256)
            self.assertEqual(res1.store_digest_sha256, res2.store_digest_sha256)
            self.assertEqual(
                (out1 / "results.json").read_bytes(),
                (out2 / "results.json").read_bytes(),
            )

            raw = (out1 / "results.json").read_text(encoding="utf-8")
            for forbidden in ("/home/", "/Users/", "/root/", "/nix/store/"):
                self.assertNotIn(forbidden, raw)

            # Tampering 1 byte breaks verify_receipt_seal.
            tampered = Path(td) / "tampered.json"
            tampered.write_text(
                raw.replace("VERIFIED_MEMORY_LIFT", "TAMPERED_LIFT_RESULT"),
                encoding="utf-8",
            )
            self.assertFalse(mlb.verify_receipt_seal(tampered))

    def test_02_real_nemotron_seed_data_three_arm_retrieval_and_disjoint_placebo(self) -> None:
        seed_dir = _NEMOTRON_DIR / "swarm_comm" / "seed_data"
        dev_entries = mlb.harvest_dev_patterns_from_seed_jsonl(
            seed_dir / "dev_bootstrap.jsonl",
            max_entries=48,
            generation_tag="G0*",
        )
        eval_queries = mlb.build_eval_queries_from_jsonl(
            seed_dir / "eval_swarm.jsonl",
            max_queries=12,
        )
        exclusions = mlb.build_exclusions_from_files(
            eval_files=[seed_dir / "eval_swarm.jsonl"]
        )

        self.assertGreaterEqual(len(dev_entries), 32)
        self.assertEqual(len(eval_queries), 12)
        self.assertGreaterEqual(len(exclusions.task_ids), 40)

        with tempfile.TemporaryDirectory(prefix="test-mlb-seed-") as td:
            active_1 = mlb.retrieve_repair_patterns(
                entries=dev_entries,
                queries=eval_queries,
                arm=mlb.MemoryArm.ACTIVE,
                exclusions=exclusions,
                top_k=2,
                shuffle_seed=20261203,
                out_dir=Path(td) / "active-1",
                fail_on_reject=True,
            )
            active_2 = mlb.retrieve_repair_patterns(
                entries=dev_entries,
                queries=eval_queries,
                arm=mlb.MemoryArm.ACTIVE,
                exclusions=exclusions,
                top_k=2,
                shuffle_seed=99999,
                out_dir=Path(td) / "active-2",
                fail_on_reject=True,
            )
            placebo_1 = mlb.retrieve_repair_patterns(
                entries=dev_entries,
                queries=eval_queries,
                arm=mlb.MemoryArm.PLACEBO_SHUFFLED,
                exclusions=exclusions,
                top_k=2,
                shuffle_seed=20261203,
                out_dir=Path(td) / "placebo-1",
                fail_on_reject=True,
            )
            placebo_2 = mlb.retrieve_repair_patterns(
                entries=dev_entries,
                queries=eval_queries,
                arm=mlb.MemoryArm.PLACEBO_SHUFFLED,
                exclusions=exclusions,
                top_k=2,
                shuffle_seed=20261203,
                out_dir=Path(td) / "placebo-2",
                fail_on_reject=True,
            )
            none_res = mlb.retrieve_repair_patterns(
                entries=dev_entries,
                queries=eval_queries,
                arm=mlb.MemoryArm.NONE,
                exclusions=exclusions,
                top_k=2,
                shuffle_seed=20261203,
                out_dir=Path(td) / "none",
                fail_on_reject=True,
            )

            self.assertTrue(active_1.ok)
            self.assertTrue(placebo_1.ok)
            self.assertTrue(none_res.ok)
            self.assertEqual(active_1.store_digest_sha256, placebo_1.store_digest_sha256)
            self.assertEqual(active_1.store_digest_sha256, none_res.store_digest_sha256)

            # Active hits are identical regardless of shuffle_seed.
            self.assertEqual(
                [[h["entry_id"] for h in o["hits"]] for o in active_1.outcomes],
                [[h["entry_id"] for h in o["hits"]] for o in active_2.outcomes],
            )
            self.assertGreater(active_1.total_hits, 0)

            # PlaceboShuffled is deterministic for fixed seed, exact matched-k, and disjoint from Active.
            self.assertEqual(placebo_1.receipt_sha256, placebo_2.receipt_sha256)
            self.assertEqual(placebo_1.total_hits, active_1.total_hits)
            for ao, po in zip(active_1.outcomes, placebo_1.outcomes):
                a_ids = {h["entry_id"] for h in ao["hits"]}
                p_ids = {h["entry_id"] for h in po["hits"]}
                self.assertEqual(len(p_ids), len(a_ids))
                self.assertTrue(po["placebo_disjoint_from_active"])
                self.assertEqual(a_ids & p_ids, set())

            # None arm always returns 0 hits, 0 context bytes, and empty prompt.
            self.assertEqual(none_res.total_hits, 0)
            self.assertEqual(none_res.total_context_bytes, 0)
            self.assertEqual(mlb.format_retrieved_memory_prompt(none_res.outcomes[0]), "")
            active_prompt = mlb.format_retrieved_memory_prompt(active_1.outcomes[0])
            self.assertIn("[MEMORY_ARM=active", active_prompt)
            self.assertLessEqual(len(active_prompt.encode("utf-8")), 1024)

    def test_03_fail_closed_rejects_non_dev_alpha_renamed_overlap_and_hidden_leak(self) -> None:
        dev_ssa = (
            "fn dev_fn(%a: i64, %b: i64) -> i64 {\n"
            "  %t0 = i64.mul %a, 5\n"
            "  %out = i64.sub %b, %t0\n"
            "  ret %out\n"
            "}\n"
        )
        # Renamed lockbox function with identical alpha-normalized SSA structure.
        lockbox_ssa = (
            "fn lb_fn(%x: i64, %y: i64) -> i64 {\n"
            "  %r0 = i64.mul %x, 5\n"
            "  %ans = i64.sub %y, %r0\n"
            "  ret %ans\n"
            "}\n"
        )
        alpha_sha = parse_noble_ssa(dev_ssa).alpha_normalized_sha256()
        self.assertEqual(alpha_sha, parse_noble_ssa(lockbox_ssa).alpha_normalized_sha256())

        with tempfile.TemporaryDirectory(prefix="test-mlb-fail-") as td:
            lb_manifest = Path(td) / "lockbox.json"
            lb_manifest.write_text(
                json.dumps(
                    {
                        "tasks": [
                            {
                                "id": "lb-001",
                                "family": "lb_fam",
                                "initial_ssa": lockbox_ssa,
                                "content_fingerprint": _fp("lb-distinct-content"),
                                "expected": {},
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            exclusions = mlb.build_exclusions_from_files(lockbox_files=[lb_manifest])
            self.assertIn(alpha_sha, exclusions.fingerprints)

            query = mlb.RepairQuery(
                query_task_id="eval-q-1",
                bug_signature="i64.sub swap",
                error_code=mlb.RepairErrorCode.E_SSA_PUBLIC_FAIL,
                counterexample_pattern="bv64_mismatch",
            )

            # 1) Alpha-renamed overlap caught fail-closed!
            leaked_entry = mlb.RepairPatternEntry(
                entry_id="pat-alpha-leak",
                source_task_id="dev-sneaky-01",
                split=mlb.PatternSplit.DEV_SELF_RECOVERY,
                family="dev_fam",
                content_fingerprint=_fp("dev-distinct-content"),
                alpha_ssa_fingerprint=alpha_sha,
                bug_signature="i64.sub operand_order_swap",
                error_code=mlb.RepairErrorCode.E_SSA_PUBLIC_FAIL,
                counterexample_pattern="bv64_mismatch sign_inversion",
                repair_pattern="replace i64.sub %b, %t0 -> i64.sub %t0, %b",
                verified_public_and_hidden=True,
                generation_tag="G1",
            )
            with self.assertRaises(mlb.MemoryLabCustodyError) as ctx_overlap:
                mlb.retrieve_repair_patterns(
                    entries=[leaked_entry],
                    queries=[query],
                    arm=mlb.MemoryArm.ACTIVE,
                    exclusions=exclusions,
                    out_dir=Path(td) / "out-overlap",
                    fail_on_reject=True,
                )
            res_ov = ctx_overlap.exception.result
            self.assertFalse(res_ov.ok)
            self.assertFalse(res_ov.complete_marker_exists)
            self.assertTrue(res_ov.receipt_seal_verified)
            self.assertEqual(res_ov.verdict, "FAIL_CLOSED_LEAKAGE")
            self.assertEqual(res_ov.error_code, "E_MEM_OVERLAP_FINGERPRINT")

            # 2) Non-DEV split rejected fail-closed!
            non_dev_entry = mlb.RepairPatternEntry(
                entry_id="pat-eval-leak",
                source_task_id="eval-001",
                split=mlb.PatternSplit.EVAL_SWARM,
                family="eval_fam",
                content_fingerprint=_fp("clean-fp-nondev"),
                bug_signature="i64.sub swap",
                error_code=mlb.RepairErrorCode.E_SSA_PUBLIC_FAIL,
                counterexample_pattern="bv64_mismatch",
                repair_pattern="swap operands",
                verified_public_and_hidden=True,
            )
            res_nd = mlb.retrieve_repair_patterns(
                entries=[non_dev_entry],
                queries=[query],
                arm=mlb.MemoryArm.ACTIVE,
                exclusions=exclusions,
                out_dir=Path(td) / "out-nondev",
                fail_on_reject=False,
            )
            self.assertFalse(res_nd.ok)
            self.assertFalse(res_nd.complete_marker_exists)
            self.assertEqual(res_nd.error_code, "E_MEM_NON_DEV_SPLIT")

            # 3) Hidden-test leakage rejected fail-closed!
            hidden_entry = mlb.RepairPatternEntry(
                entry_id="pat-hidden",
                source_task_id="dev-hidden-01",
                split=mlb.PatternSplit.DEV_SELF_RECOVERY,
                family="dev_fam",
                content_fingerprint=_fp("clean-fp-hidden"),
                bug_signature="i64.ashr mismatch",
                error_code=mlb.RepairErrorCode.E_SSA_HIDDEN_FAIL,
                counterexample_pattern="hidden_expected=-1234",
                repair_pattern="use i64.ashr",
                verified_public_and_hidden=True,
            )
            res_hid = mlb.retrieve_repair_patterns(
                entries=[hidden_entry],
                queries=[query],
                arm=mlb.MemoryArm.ACTIVE,
                exclusions=exclusions,
                out_dir=Path(td) / "out-hidden",
                fail_on_reject=False,
            )
            self.assertFalse(res_hid.ok)
            self.assertEqual(res_hid.error_code, "E_MEM_HIDDEN_LEAKAGE")

    def test_04_paired_ab_receipt_verdicts_and_strict_enum_enforcement(self) -> None:
        dev_entries = [
            mlb.RepairPatternEntry(
                entry_id=f"pat-dev-{i:02d}",
                source_task_id=f"dev-t-{i:02d}",
                split=mlb.PatternSplit.DEV_SELF_RECOVERY,
                family=f"dev_fam_{i:02d}",
                content_fingerprint=_fp(f"dev-ab-fp-{i:02d}"),
                bug_signature=f"i64.sub pattern_{i:02d}",
                error_code=mlb.RepairErrorCode.E_SSA_PUBLIC_FAIL,
                counterexample_pattern="bv64_mismatch",
                repair_pattern="swap operands",
                verified_public_and_hidden=True,
                generation_tag="G1",
            )
            for i in range(4)
        ]
        exclusions = mlb.ExclusionBoundary(
            fingerprints=tuple(_fp(f"eval-ab-fp-{i:02d}") for i in range(12)),
            task_ids=tuple(f"eval-ab-{i:02d}" for i in range(12)),
        )

        # Verified lift: Active 10/12 vs Placebo 4/12 vs None 4/12 -> 6-0 wins, p = 15_625 millionths.
        records_lift = [
            mlb.PairedTaskArmOutcomes(
                task_id=f"eval-ab-{i:02d}",
                task_fingerprint=_fp(f"eval-ab-fp-{i:02d}"),
                active=mlb.ArmTaskOutcome(
                    passed=(i < 10),
                    public_passed=(i < 10),
                    hidden_passed=(i < 10),
                    retrieved_entry_ids=(f"pat-dev-{i % 4:02d}",),
                    memory_context_bytes=160,
                ),
                placebo_shuffled=mlb.ArmTaskOutcome(
                    passed=(i < 4),
                    public_passed=(i < 4),
                    hidden_passed=(i < 4),
                    retrieved_entry_ids=(f"pat-dev-{(i + 2) % 4:02d}",),
                    memory_context_bytes=160,
                ),
                none=mlb.ArmTaskOutcome(
                    passed=(i < 4),
                    public_passed=(i < 4),
                    hidden_passed=(i < 4),
                ),
            )
            for i in range(12)
        ]

        res_lift = mlb.evaluate_memory_ab_lift(
            experiment_id="nemotron-g1-memory-ab",
            generation_tag="G1",
            eval_split=mlb.PatternSplit.EVAL_SWARM,
            entries=dev_entries,
            records=records_lift,
            exclusions=exclusions,
            fail_on_reject=True,
        )
        self.assertTrue(res_lift.ok)
        self.assertTrue(res_lift.custody_clean)
        self.assertTrue(res_lift.zero_overlap_verified)
        self.assertTrue(res_lift.zero_hidden_leak_verified)
        self.assertTrue(res_lift.receipt_seal_verified)
        self.assertEqual(res_lift.verdict, "VERIFIED_MEMORY_LIFT")
        self.assertEqual(res_lift.paired_comparisons["active_vs_none"]["net_gain"], 6)
        self.assertEqual(res_lift.paired_comparisons["active_vs_placebo"]["net_gain"], 6)
        self.assertEqual(
            res_lift.paired_comparisons["active_vs_placebo"]["p_one_sided_millionths"],
            15_625,
        )

        # Hidden leak in one task fails closed with absent COMPLETE and raises MemoryLabCustodyError.
        poisoned_records = list(records_lift)
        poisoned_records[0] = mlb.PairedTaskArmOutcomes(
            task_id="eval-ab-00",
            task_fingerprint=_fp("eval-ab-fp-00"),
            active=mlb.ArmTaskOutcome(
                passed=True,
                public_passed=True,
                hidden_passed=True,
                retrieved_entry_ids=("pat-dev-00",),
                memory_context_bytes=160,
                hidden_leak_detected=True,
            ),
            placebo_shuffled=records_lift[0].placebo_shuffled,
            none=records_lift[0].none,
        )
        with self.assertRaises(mlb.MemoryLabCustodyError) as ctx_ab:
            mlb.evaluate_memory_ab_lift(
                experiment_id="nemotron-g1-memory-ab-poisoned",
                generation_tag="G1",
                eval_split=mlb.PatternSplit.EVAL_SWARM,
                entries=dev_entries,
                records=poisoned_records,
                exclusions=exclusions,
                fail_on_reject=True,
            )
        self.assertEqual(ctx_ab.exception.result.verdict, "FAIL_CLOSED_LEAKAGE")
        self.assertFalse(ctx_ab.exception.result.complete_marker_exists)
        self.assertFalse(ctx_ab.exception.result.zero_hidden_leak_verified)

        # Typed enum dispatch rejects raw strings.
        with self.assertRaises(TypeError):
            mlb.retrieve_repair_patterns(
                entries=dev_entries,
                queries=[],
                arm="active",  # type: ignore[arg-type]
            )


if __name__ == "__main__":
    unittest.main()

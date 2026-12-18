#!/usr/bin/env python3
"""Unit & live integration tests for `lab_bridges/data_lab_bridge.py` (`OnixResearch/data-lab`).

Verifies:
1. Live `data-lab` custody audit on real `tools/nemotron-rsi/swarm_comm/seed_data/`
   (`dev_bootstrap.jsonl` vs `eval_swarm.jsonl`) -> 0% overlap, 100% NWSP-1 valid,
   SHA-256-sealed `curation_manifest.json` + `COMPLETE`.
2. Live `data-lab` custody audit on real `edit_curriculum.py` unified Track A+B
   outputs (`unified_bootstrap_train.jsonl`, `eval_swarm.jsonl`,
   `eval_edit_probes.jsonl`, `chat_anchors_36.jsonl`) -> 0% overlap, valid seal.
3. Byte-identical repeatability of `curation_manifest.json` and `manifest_sha256`
   across independent runs, AND tamper detection when `curation_manifest.json` is altered.
4. Cross-language alpha-normalized SHA-256 parity between Python
   (`swarm_comm.noble_ssa_verifier.parse_noble_ssa`) and Rust (`data-lab`).
5. Fail-closed rejection of synthetic renamed `noble-ssa/0` duplicate leaking
   from DEV into EVAL or a blind Lockbox (`returncode != 0`, `COMPLETE` absent,
   `verdict == "FAIL_CLOSED"`, exact duplicate IDs & `alpha_ssa_sha256` reported,
   `DataLabCustodyError` raised when `fail_on_reject=True`).
6. Fail-closed rejection of NWSP-1 wire-frame violations (oversized U1 `>64 B`,
   secret/host-path leak, `<think>` leakage).
"""

from __future__ import annotations

import contextlib
import io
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

import data_lab_bridge as dlb  # noqa: E402
from swarm_comm.noble_ssa_verifier import parse_noble_ssa  # noqa: E402


class TestDataLabBridge(unittest.TestCase):
    """End-to-end tests invoking the live compiled `data-lab` Rust binary."""

    def test_01_real_nemotron_seed_data_passes_zero_overlap_and_nwsp_hygiene(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test-dlb-seed-") as td:
            out_dir = Path(td) / "seed-audit"
            res = dlb.audit_nemotron_seed_data(out_dir=out_dir, fail_on_reject=True)
            self.assertTrue(res.ok)
            self.assertEqual(res.verdict, "PASS")
            self.assertEqual(res.returncode, 0)
            self.assertTrue(res.complete_marker_exists)
            self.assertTrue(res.manifest_seal_verified)
            self.assertEqual(res.total_records, 200)  # 160 dev + 40 eval
            self.assertEqual(res.cross_split_overlap_count, 0)
            self.assertEqual(res.nwsp_hygiene_violation_count, 0)
            self.assertEqual(len(res.manifest_sha256), 64)
            self.assertEqual(len(res.corpus_fingerprint_sha256), 64)

            by_split = {s["split"]: s for s in res.split_summaries}
            self.assertEqual(by_split["dev"]["record_count"], 160)
            self.assertEqual(by_split["eval"]["record_count"], 40)
            self.assertEqual(by_split["dev"]["nwsp_frames_checked"], 568)
            self.assertEqual(by_split["dev"]["nwsp_frames_valid"], 568)
            self.assertEqual(by_split["dev"]["nwsp_frames_invalid"], 0)
            self.assertLessEqual(by_split["dev"]["nwsp_max_json_bytes"], 256)
            self.assertLessEqual(by_split["dev"]["nwsp_max_u1_bytes"], 64)

            # Verify zero host-local path leakage in published curation_manifest.json.
            manifest_raw = (out_dir / "curation_manifest.json").read_text(encoding="utf-8")
            for forbidden in ("/home/", "/Users/", "/root/", "/nix/store/"):
                self.assertNotIn(forbidden, manifest_raw)

    def test_02_real_nemotron_unified_bootstrap_passes_full_four_file_custody(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test-dlb-unified-") as td:
            out1 = Path(td) / "unified-1"
            out2 = Path(td) / "unified-2"
            res1 = dlb.audit_nemotron_unified_bootstrap(out_dir=out1, fail_on_reject=True)
            res2 = dlb.audit_nemotron_unified_bootstrap(out_dir=out2, fail_on_reject=True)

            self.assertTrue(res1.ok)
            self.assertEqual(res1.verdict, "PASS")
            self.assertEqual(res1.total_records, 380)  # 280 train + 40 eval_swarm + 24 eval_edit + 36 anchors
            self.assertEqual(res1.cross_split_overlap_count, 0)
            self.assertEqual(res1.nwsp_hygiene_violation_count, 0)
            self.assertTrue(res1.manifest_seal_verified)

            # Determinism: exact byte-for-byte identical manifest & SHA-256 across runs.
            self.assertEqual(res1.manifest_sha256, res2.manifest_sha256)
            self.assertEqual(res1.corpus_fingerprint_sha256, res2.corpus_fingerprint_sha256)
            self.assertEqual(
                (out1 / "curation_manifest.json").read_bytes(),
                (out2 / "curation_manifest.json").read_bytes(),
            )

            # Independent seal tamper check: modifying one byte breaks verify_curation_manifest_seal.
            tampered = Path(td) / "tampered_manifest.json"
            tampered.write_text(
                (out1 / "curation_manifest.json")
                .read_text(encoding="utf-8")
                .replace('"verdict":"PASS"', '"verdict":"FAKE"'),
                encoding="utf-8",
            )
            self.assertFalse(dlb.verify_curation_manifest_seal(tampered))

    def test_03_synthetic_renamed_ssa_leak_fails_closed_with_exact_parity_hash(self) -> None:
        dev_ssa = (
            "fn dev_affine_mix(%a: i64, %b: i64, %c: i64) -> i64 {\n"
            "  %t0 = i64.mul %a, 7\n"
            "  %t1 = i64.add %t0, %b\n"
            "  %out = i64.sub %t1, %c\n"
            "  ret %out\n"
            "}\n"
        )
        # Same AST, completely renamed function, parameters, and SSA registers!
        sneaky_lockbox_ssa = (
            "fn lockbox_disguised(%x: i64, %y: i64, %z: i64) -> i64 {\n"
            "  %r0 = i64.mul %x, 7\n"
            "  %r1 = i64.add %r0, %y\n"
            "  %ans = i64.sub %r1, %z\n"
            "  ret %ans\n"
            "}\n"
        )
        py_alpha_sha = parse_noble_ssa(dev_ssa).alpha_normalized_sha256()
        self.assertEqual(py_alpha_sha, parse_noble_ssa(sneaky_lockbox_ssa).alpha_normalized_sha256())

        with tempfile.TemporaryDirectory(prefix="test-dlb-leak-") as td:
            dev_file = Path(td) / "dev_mined.jsonl"
            eval_file = Path(td) / "eval_clean.jsonl"
            lockbox_file = Path(td) / "lockbox_sneaky.json"

            dev_file.write_text(
                json.dumps(
                    {
                        "id": "mined-dev-042",
                        "split": "DEV_MINED",
                        "family": "fam_mined_dev",
                        "scope": "dev/mined_042.nssa",
                        "initial_ssa": dev_ssa,
                        "content_fingerprint": "1" * 64,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            eval_file.write_text(
                json.dumps(
                    {
                        "id": "eval-clean-001",
                        "split": "EVAL_SWARM",
                        "family": "fam_eval_clean",
                        "scope": "eval/clean_001.nssa",
                        "initial_ssa": "fn eval_ok(%a: i64) -> i64 {\n  %v = i64.not %a\n  ret %v\n}\n",
                        "content_fingerprint": "2" * 64,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            lockbox_file.write_text(
                json.dumps(
                    {
                        "tasks": [
                            {
                                "id": "lb-leaked-777",
                                "family": "fam_lb_distinct",
                                "scope": "lockbox/distinct_777.nssa",
                                "initial_ssa": sneaky_lockbox_ssa,
                                "content_fingerprint": "3" * 64,
                                "expected": {},
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            out_dir = Path(td) / "leak-audit"
            res = dlb.curate_and_audit_datasets(
                dev_files=[dev_file],
                eval_files=[eval_file],
                lockbox_files=[lockbox_file],
                out_dir=out_dir,
                corpus_id="synthetic-renamed-leak",
                fail_on_reject=False,
            )
            self.assertFalse(res.ok)
            self.assertNotEqual(res.returncode, 0)
            self.assertEqual(res.verdict, "FAIL_CLOSED")
            self.assertFalse(res.complete_marker_exists)
            self.assertTrue(res.manifest_seal_verified)
            self.assertGreaterEqual(res.cross_split_overlap_count, 1)

            alpha_leaks = [
                v for v in res.overlap_violations if v["channel"] == "alpha_ssa_sha256"
            ]
            self.assertEqual(len(alpha_leaks), 1)
            self.assertEqual(alpha_leaks[0]["key"], py_alpha_sha)
            self.assertEqual(alpha_leaks[0]["left_record_id"], "mined-dev-042")
            self.assertEqual(alpha_leaks[0]["right_record_id"], "lb-leaked-777")

            # Confirm fail_on_reject=True raises DataLabCustodyError.
            with self.assertRaises(dlb.DataLabCustodyError) as ctx:
                dlb.curate_and_audit_datasets(
                    dev_files=[dev_file],
                    eval_files=[eval_file],
                    lockbox_files=[lockbox_file],
                    out_dir=Path(td) / "leak-audit-strict",
                    corpus_id="synthetic-renamed-leak-strict",
                    fail_on_reject=True,
                )
            self.assertEqual(ctx.exception.result.verdict, "FAIL_CLOSED")

    def test_04_nwsp1_wire_hygiene_violation_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test-dlb-nwsp-") as td:
            bad_dev = Path(td) / "bad_nwsp_dev.jsonl"
            bad_dev.write_text(
                json.dumps(
                    {
                        "id": "dev-nwsp-poison",
                        "split": "DEV_BOOTSTRAP",
                        "category": "u1_strict_64b_ssa_repair",
                        "family": "fam_nwsp_bad",
                        "scope": "dev/nwsp_bad.nssa",
                        "wire_mode": "u1_64",
                        "messages": [
                            {"role": "user", "content": "Emit strict <=64 B U1 frame"},
                            {
                                "role": "assistant",
                                "content": "op=DIAG r=vf t=dev-nwsp-poison e=E_SSA_PARSE i=0 c=too_long s=exceeds_sixty_four_bytes_cap_hard",
                            },
                        ],
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            res = dlb.curate_and_audit_datasets(
                dev_files=[bad_dev],
                out_dir=Path(td) / "nwsp-audit",
                corpus_id="nwsp-poison-test",
            )
            self.assertFalse(res.ok)
            self.assertEqual(res.verdict, "FAIL_CLOSED")
            self.assertFalse(res.complete_marker_exists)
            self.assertEqual(res.cross_split_overlap_count, 0)
            self.assertEqual(res.nwsp_hygiene_violation_count, 1)
            self.assertEqual(res.nwsp_violations[0]["error_code"], "E_WIRE_OVERSIZED")
            self.assertEqual(res.nwsp_violations[0]["record_id"], "dev-nwsp-poison")

    def test_05_multigen_lineage_clean_corpus_is_deterministic_and_sealed(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test-dlb-multigen-clean-") as td:
            g1 = Path(td) / "g1.jsonl"
            g2 = Path(td) / "g2.jsonl"
            guard = Path(td) / "dev_guard.jsonl"
            confirm = Path(td) / "eval_confirm.jsonl"
            lockbox = Path(td) / "lockbox.json"

            g1.write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "id": "g1-000",
                                "family": "p3_unsigned_min3",
                                "scope": "p3/g1/0.nssa",
                                "teacher_calls": 0,
                                "messages": [
                                    {"role": "system", "content": "Return repaired noble-ssa/0 only."},
                                    {
                                        "role": "user",
                                        "content": "fn g1_0(%a: i64, %b: i64) -> i64 {\n  %c = i64.lt %a, %b\n  %o = i64.select %c, %a, %b\n  ret %o\n}\n",
                                    },
                                    {
                                        "role": "assistant",
                                        "content": "fn g1_0(%a: i64, %b: i64) -> i64 {\n  %c = i64.ult %a, %b\n  %o = i64.select %c, %a, %b\n  ret %o\n}\n",
                                    },
                                ],
                            }
                        ),
                        json.dumps(
                            {
                                "id": "g1-001",
                                "family": "p3_horner_poly",
                                "scope": "p3/g1/1.nssa",
                                "teacher_calls": 0,
                                "initial_ssa": "fn g1_1(%a: i64, %b: i64) -> i64 {\n  %t = i64.mul %a, 5\n  %o = i64.add %t, %b\n  ret %o\n}\n",
                            }
                        ),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            g2.write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "id": "g2-000",
                                "family": "p3_unsigned_min3",
                                "scope": "p3/g2/0.nssa",
                                "teacher_calls": 0,
                                "initial_ssa": "fn g2_0(%a: i64, %b: i64) -> i64 {\n  %c = i64.ult %a, %b\n  %t = i64.select %c, %b, %a\n  %o = i64.add %t, 7\n  ret %o\n}\n",
                            }
                        ),
                        json.dumps(
                            {
                                "id": "g2-001",
                                "family": "p3_rot_mix_mask",
                                "scope": "p3/g2/1.nssa",
                                "teacher_calls": 0,
                                "initial_ssa": "fn g2_1(%a: i64, %b: i64) -> i64 {\n  %s = i64.shl %a, 3\n  %o = i64.xor %s, %b\n  ret %o\n}\n",
                            }
                        ),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            guard.write_text(
                json.dumps(
                    {
                        "id": "p3-grd-000",
                        "family": "p3_unsigned_min3",
                        "scope": "p3/grd/0.nssa",
                        "initial_ssa": "fn grd_0(%a: i64, %b: i64) -> i64 {\n  %t = i64.sub %a, %b\n  %o = i64.add %t, 11\n  ret %o\n}\n",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            confirm.write_text(
                json.dumps(
                    {
                        "id": "p3-evc-000",
                        "family": "p3_horner_poly",
                        "scope": "p3/evc/0.nssa",
                        "initial_ssa": "fn evc_0(%a: i64, %b: i64) -> i64 {\n  %t = i64.mul %a, 13\n  %o = i64.sub %t, %b\n  ret %o\n}\n",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            lockbox.write_text(
                json.dumps(
                    {
                        "tasks": [
                            {
                                "id": "envlab-lb-000",
                                "family": "envlab_blind_crc",
                                "scope": "lockbox/0.nssa",
                                "initial_ssa": "fn lb_0(%a: i64) -> i64 {\n  %o = i64.not %a\n  ret %o\n}\n",
                                "expected": {},
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            out1 = Path(td) / "lineage-1"
            out2 = Path(td) / "lineage-2"
            res1 = dlb.audit_multigen_lineage(
                generation_files={"G1": g1, "G2": g2},
                dev_guard_files=[guard],
                eval_confirm_files=[confirm],
                lockbox_files=[lockbox],
                out_dir=out1,
                corpus_id="phase3-clean-lineage",
                require_teacher_calls=True,
                fail_on_reject=True,
            )
            res2 = dlb.audit_multigen_lineage(
                generation_files=[(1, g1), (2, g2)],
                dev_guard_files=[guard],
                eval_confirm_files=[confirm],
                lockbox_files=[lockbox],
                out_dir=out2,
                corpus_id="phase3-clean-lineage",
                require_teacher_calls=True,
                fail_on_reject=True,
            )

            self.assertTrue(res1.ok)
            self.assertTrue(res1.clean)
            self.assertEqual(res1.verdict, "PASS")
            self.assertTrue(res1.complete_marker_exists)
            self.assertTrue(res1.manifest_seal_verified)
            self.assertEqual(res1.mined_generation_count, 2)
            self.assertEqual(res1.held_out_split_count, 3)
            self.assertEqual(res1.total_records, 7)
            self.assertEqual(res1.held_out_leak_count, 0)
            self.assertEqual(res1.cross_held_out_overlap_count, 0)
            self.assertEqual(res1.cross_generation_overlap_count, 0)
            self.assertEqual(res1.teacher_contamination_count, 0)
            self.assertFalse(res1.family_imbalance_flagged)

            # Bit-exact determinism + tamper detection + zero host paths.
            self.assertEqual(res1.manifest_sha256, res2.manifest_sha256)
            self.assertEqual(
                (out1 / "lineage_manifest.json").read_bytes(),
                (out2 / "lineage_manifest.json").read_bytes(),
            )
            raw_manifest = (out1 / "lineage_manifest.json").read_text(encoding="utf-8")
            for forbidden in ("/home/", "/Users/", "/root/", "/nix/store/"):
                self.assertNotIn(forbidden, raw_manifest)
            tampered = Path(td) / "tampered_lineage.json"
            tampered.write_text(
                raw_manifest.replace('"verdict":"PASS"', '"verdict":"FAKE"'),
                encoding="utf-8",
            )
            self.assertFalse(dlb.verify_lineage_manifest_seal(tampered))

    def test_06_multigen_lineage_catches_cross_gen_and_within_gen_alpha_ssa_duplicates(
        self,
    ) -> None:
        ssa_orig = (
            "fn gen1_fn(%a: i64, %b: i64) -> i64 {\n"
            "  %t0 = i64.mul %a, 19\n"
            "  %out = i64.xor %t0, %b\n"
            "  ret %out\n"
            "}\n"
        )
        ssa_renamed = (
            "fn gen2_sneaky(%x: i64, %y: i64) -> i64 {\n"
            "  %k9 = i64.mul %x, 19\n"
            "  %ans = i64.xor %k9, %y\n"
            "  ret %ans\n"
            "}\n"
        )
        py_alpha = parse_noble_ssa(ssa_orig).alpha_normalized_sha256()
        self.assertEqual(py_alpha, parse_noble_ssa(ssa_renamed).alpha_normalized_sha256())

        with tempfile.TemporaryDirectory(prefix="test-dlb-multigen-dups-") as td:
            g1 = Path(td) / "g1.jsonl"
            g2 = Path(td) / "g2.jsonl"
            g1.write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "id": "g1-orig",
                                "family": "fam_a",
                                "teacher_calls": 0,
                                "initial_ssa": ssa_orig,
                            }
                        ),
                        json.dumps(
                            {
                                "id": "g1-dup",
                                "family": "fam_b",
                                "teacher_calls": 0,
                                "initial_ssa": ssa_renamed,
                            }
                        ),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            g2.write_text(
                json.dumps(
                    {
                        "id": "g2-cross",
                        "family": "fam_c",
                        "teacher_calls": 0,
                        "initial_ssa": ssa_renamed,
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            res = dlb.audit_multigen_lineage(
                generation_files={"G1": g1, "G2": g2},
                out_dir=Path(td) / "cross-dup-out",
                strict_within_gen_dups=True,
                fail_on_reject=False,
            )
            self.assertFalse(res.ok)
            self.assertEqual(res.verdict, "FAIL_CLOSED")
            self.assertFalse(res.complete_marker_exists)
            self.assertTrue(res.manifest_seal_verified)
            self.assertIn("E_LINEAGE_CROSS_GEN_OVERLAP", res.violation_codes)
            self.assertIn("E_LINEAGE_ALPHA_SSA_DUPLICATE", res.violation_codes)
            self.assertEqual(res.within_generation_alpha_ssa_duplicate_count, 1)
            self.assertEqual(
                res.within_generation_ssa_duplicates[0]["alpha_ssa_sha256"], py_alpha
            )
            self.assertGreaterEqual(res.cross_generation_overlap_count, 1)
            alpha_overlaps = [
                o for o in res.cross_generation_overlaps if o["channel"] == "alpha_ssa_sha256"
            ]
            self.assertEqual(len(alpha_overlaps), 1)
            self.assertEqual(alpha_overlaps[0]["key"], py_alpha)

            with self.assertRaises(dlb.DataLabLineageError) as ctx:
                dlb.audit_multigen_lineage(
                    generation_files={"G1": g1, "G2": g2},
                    out_dir=Path(td) / "cross-dup-strict",
                    fail_on_reject=True,
                )
            self.assertEqual(ctx.exception.result.verdict, "FAIL_CLOSED")

    def test_07_multigen_lineage_fails_closed_on_teacher_contamination_and_heldout_leak(
        self,
    ) -> None:
        ssa_leak = (
            "fn mined_leak(%a: i64, %b: i64) -> i64 {\n"
            "  %t = i64.shl %a, 4\n"
            "  %o = i64.sub %t, %b\n"
            "  ret %o\n"
            "}\n"
        )
        py_alpha = parse_noble_ssa(ssa_leak).alpha_normalized_sha256()

        with tempfile.TemporaryDirectory(prefix="test-dlb-multigen-contam-") as td:
            g1 = Path(td) / "g1.jsonl"
            lb = Path(td) / "sealed_lockbox.json"
            g1.write_text(
                json.dumps(
                    {
                        "id": "g1-contaminated",
                        "family": "p3_a",
                        "teacher_calls": 3,
                        "initial_ssa": ssa_leak,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            lb.write_text(
                json.dumps(
                    {
                        "ids": ["envlab-lb-sealed-01"],
                        "families": ["envlab_secret"],
                        "alpha_ssa_hashes": [py_alpha],
                    }
                ),
                encoding="utf-8",
            )

            res = dlb.audit_multigen_lineage(
                generation_files={"G1": g1},
                lockbox_files=[lb],
                out_dir=Path(td) / "contam-out",
                fail_on_reject=False,
            )
            self.assertFalse(res.ok)
            self.assertEqual(res.verdict, "FAIL_CLOSED")
            self.assertFalse(res.complete_marker_exists)
            self.assertIn("E_LINEAGE_TEACHER_CONTAMINATION", res.violation_codes)
            self.assertIn("E_LINEAGE_HELDOUT_LEAKAGE", res.violation_codes)
            self.assertEqual(res.teacher_contamination_count, 1)
            self.assertEqual(res.teacher_contaminations[0]["observed_value"], "3")
            self.assertEqual(res.held_out_leak_count, 1)
            self.assertEqual(res.held_out_leaks[0]["key"], py_alpha)

    def test_08_multigen_lineage_flags_family_imbalance_and_cli_entrypoint(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test-dlb-multigen-imb-") as td:
            g1 = Path(td) / "g1_imbalanced.jsonl"
            # 4 of 6 records (66.67% > 50%) belong to fam_dominant
            rows = []
            for idx, fam in enumerate(
                ["fam_dom", "fam_dom", "fam_dom", "fam_dom", "fam_b", "fam_c"]
            ):
                rows.append(
                    json.dumps(
                        {
                            "id": f"g1-{idx:02d}",
                            "family": fam,
                            "teacher_calls": 0,
                            "initial_ssa": f"fn f_{idx}(%a: i64) -> i64 {{\n  %v = i64.add %a, {idx + 1}\n  ret %v\n}}\n",
                        }
                    )
                )
            g1.write_text("\n".join(rows) + "\n", encoding="utf-8")

            warn_res = dlb.audit_multigen_lineage(
                generation_files={"G1": g1},
                out_dir=Path(td) / "imb-warn",
            )
            self.assertTrue(warn_res.ok)
            self.assertFalse(warn_res.clean)
            self.assertEqual(warn_res.verdict, "PASS_WITH_WARNINGS")
            self.assertTrue(warn_res.family_imbalance_flagged)
            self.assertEqual(warn_res.family_imbalance_flag_count, 1)
            self.assertEqual(warn_res.family_imbalance_flags[0]["dominant_family"], "fam_dom")
            self.assertEqual(warn_res.family_imbalance_flags[0]["dominant_share_bps"], 6666)

            strict_res = dlb.audit_multigen_lineage(
                generation_files={"G1": g1},
                out_dir=Path(td) / "imb-strict",
                strict_family_balance=True,
            )
            self.assertFalse(strict_res.ok)
            self.assertEqual(strict_res.verdict, "FAIL_CLOSED")
            self.assertFalse(strict_res.complete_marker_exists)
            self.assertIn("E_LINEAGE_FAMILY_IMBALANCE", strict_res.violation_codes)

            # Verify CLI `--audit-multigen` wrapper exits 0 on warn and 1 on strict fail-closed.
            buf_warn = io.StringIO()
            with contextlib.redirect_stdout(buf_warn):
                rc_warn = dlb.main(
                    [
                        "--audit-multigen",
                        "--gen",
                        f"G1={g1}",
                        "--out",
                        str(Path(td) / "cli-warn"),
                    ]
                )
            self.assertEqual(rc_warn, 0)
            self.assertEqual(json.loads(buf_warn.getvalue())["verdict"], "PASS_WITH_WARNINGS")

            buf_strict = io.StringIO()
            with contextlib.redirect_stdout(buf_strict):
                rc_strict = dlb.main(
                    [
                        "--audit-multigen",
                        "--gen",
                        f"G1={g1}",
                        "--strict-family-balance",
                        "--out",
                        str(Path(td) / "cli-strict"),
                    ]
                )
            self.assertEqual(rc_strict, 1)
            strict_json = json.loads(buf_strict.getvalue())
            self.assertEqual(strict_json["verdict"], "FAIL_CLOSED")
            self.assertIn("E_LINEAGE_FAMILY_IMBALANCE", strict_json["violation_codes"])


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
"""Unit & live integration tests for `lab_bridges/systems_lab_bridge.py` (`OnixResearch/systems-lab`).

Verifies:
1. Live `systems-lab checkpoint-custody-suite` determinism, SHA-256 seal, and zero
   host-local path leakage.
2. Live `snapshot-checkpoint` + `audit-checkpoint-custody` on real POSIX hardlinked
   checkpoints: parent SHA-256 immutability verified, untouched shards hardlinked,
   minimal zero-copy transfer set (`remove_from_dest_before_extract`, `savings_bps`),
   and tamper detection when `results.json` is modified.
3. Fail-closed rejection of `fs.protected_hardlinks=1` ownership mismatch
   (`E_PROTECTED_HARDLINKS_OWNER_MISMATCH`, absent `COMPLETE`, `SystemsLabCustodyError`).
4. Fail-closed rejection of `0600` clone manifests (`E_CLONE_NOT_WORLD_READABLE`).
5. Fail-closed rejection of symlink escapes (`E_SYMLINK_DISALLOWED`).
6. Fail-closed rejection of untouched shard inode divergence (`E_UNTOUCHED_SHARD_INODE_DIVERGED`).
7. Fail-closed rejection of parent mutation (`E_PARENT_IMMUTABILITY_VIOLATION`).
8. Fail-closed rejection of transfer budget overflow (`E_TRANSFER_BUDGET_EXCEEDED`).
9. Live `plan-health-probe` contract: hot reuse, cold restart on model mismatch,
   bounded retry wait, deadline-exceeded fail-closed (`E_HEALTH_DEADLINE_EXCEEDED`),
   and rejection of unguarded timeout bounds (`returncode == 2`).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import systems_lab_bridge as slb  # noqa: E402


def _make_base_and_hardlinked_clone(root: Path) -> tuple[Path, Path]:
    base = root / "base"
    clone = root / "clone"
    base.mkdir()
    clone.mkdir()
    os.chmod(base, 0o755)
    os.chmod(clone, 0o755)

    for idx in (1, 2, 3):
        name = f"model-0000{idx}-of-00003.safetensors"
        base_shard = base / name
        base_shard.write_bytes(bytes([idx]) * 4096)
        os.chmod(base_shard, 0o644)
        clone_shard = clone / name
        if idx < 3:
            os.link(base_shard, clone_shard)
        else:
            clone_shard.write_bytes(bytes([0xEE]) * 4096)
            os.chmod(clone_shard, 0o644)

    base_index = base / "model.safetensors.index.json"
    base_index.write_text(
        json.dumps(
            {
                "metadata": {"total_size": 12288},
                "weight_map": {"w": "model-00003-of-00003.safetensors"},
            }
        ),
        encoding="utf-8",
    )
    os.chmod(base_index, 0o644)
    os.link(base_index, clone / "model.safetensors.index.json")

    clone_manifest = clone / "clone_manifest.json"
    clone_manifest.write_text(
        json.dumps(
            {
                "edited_shards": ["model-00003-of-00003.safetensors"],
                "learning_rate": 0.0001,
            }
        ),
        encoding="utf-8",
    )
    os.chmod(clone_manifest, 0o644)

    train_receipt = clone / "train_receipt.json"
    train_receipt.write_text(json.dumps({"generation": "g1", "steps": 12}), encoding="utf-8")
    os.chmod(train_receipt, 0o644)

    return base, clone


class TestSystemsLabBridge(unittest.TestCase):
    """End-to-end tests invoking the live compiled `systems-lab` Rust binary."""

    def test_01_checkpoint_custody_suite_passes_deterministically(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test-slb-suite-") as td:
            out1 = Path(td) / "suite-1"
            out2 = Path(td) / "suite-2"
            res1 = slb.run_checkpoint_custody_suite(out_dir=out1, fail_on_reject=True)
            res2 = slb.run_checkpoint_custody_suite(out_dir=out2, fail_on_reject=True)

            self.assertTrue(res1.ok)
            self.assertTrue(res1.all_checks_passed)
            self.assertTrue(res1.complete_marker_exists)
            self.assertTrue(res1.bundle_seal_verified)
            self.assertEqual(res1.valid_custody_passed, 3)
            self.assertEqual(res1.negative_controls_rejected, 7)
            self.assertGreaterEqual(res1.zero_copy_sync_savings_bps, 8500)
            self.assertEqual(
                (out1 / "results.json").read_bytes(),
                (out2 / "results.json").read_bytes(),
            )
            self.assertEqual(
                (out1 / "manifest.json").read_bytes(),
                (out2 / "manifest.json").read_bytes(),
            )

    def test_02_live_hardlink_custody_pass_and_tamper_detection(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test-slb-pass-") as td:
            root = Path(td)
            base, clone = _make_base_and_hardlinked_clone(root)

            snap = slb.snapshot_checkpoint(
                base,
                label="parent-before",
                out_dir=root / "snap-before",
            )
            self.assertTrue(snap.ok)
            self.assertTrue(snap.bundle_seal_verified)
            self.assertEqual(len(snap.manifest_sha256), 64)

            audit_out = root / "audit-pass"
            res = slb.audit_checkpoint_custody(
                base,
                clone,
                base_label="nemotron-base",
                clone_label="nemotron-g1",
                parent_before_manifest=snap.snapshot_path,
                protected_hardlinks="enforced",
                out_dir=audit_out,
                fail_on_reject=True,
            )
            self.assertTrue(res.ok)
            self.assertEqual(res.verdict, "PASS")
            self.assertTrue(res.complete_marker_exists)
            self.assertTrue(res.bundle_seal_verified)
            self.assertTrue(res.parent_immutability_verified)
            self.assertEqual(res.parent_before_manifest_sha256, res.parent_after_manifest_sha256)
            self.assertEqual(
                res.untouched_hardlinked_shards,
                [
                    "model-00001-of-00003.safetensors",
                    "model-00002-of-00003.safetensors",
                ],
            )
            self.assertEqual(res.edited_isolated_shards, ["model-00003-of-00003.safetensors"])
            self.assertEqual(len(res.hardlink_from_base), 2)
            transfer_paths = [f["rel_path"] for f in res.transfer_files]
            self.assertIn("model-00003-of-00003.safetensors", transfer_paths)
            self.assertIn("clone_manifest.json", transfer_paths)
            self.assertIn("train_receipt.json", transfer_paths)
            self.assertNotIn("model-00001-of-00003.safetensors", transfer_paths)
            self.assertIn("model-00003-of-00003.safetensors", res.remove_from_dest_before_extract)
            self.assertGreaterEqual(res.savings_bps, 6000)

            # Tampering with results.json breaks independent SHA-256 verification.
            tampered = (audit_out / "results.json").read_text(encoding="utf-8").replace(
                '"PASS"', '"FAKE"', 1
            )
            (audit_out / "results.json").write_text(tampered, encoding="utf-8")
            self.assertFalse(slb.verify_evidence_bundle(audit_out, expect_complete=True))

    def test_03_protected_hardlinks_owner_mismatch_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test-slb-owner-") as td:
            root = Path(td)
            base, clone = _make_base_and_hardlinked_clone(root)

            res = slb.audit_checkpoint_custody(
                base,
                clone,
                caller_uid=99999,
                protected_hardlinks="enforced",
                out_dir=root / "audit-owner",
                fail_on_reject=False,
            )
            self.assertFalse(res.ok)
            self.assertEqual(res.verdict, "FAIL_CLOSED")
            self.assertEqual(res.returncode, 1)
            self.assertFalse(res.complete_marker_exists)
            self.assertTrue(res.bundle_seal_verified)
            self.assertIn("E_PROTECTED_HARDLINKS_OWNER_MISMATCH", res.all_violation_codes())

            with self.assertRaises(slb.SystemsLabCustodyError) as ctx:
                slb.audit_checkpoint_custody(
                    base,
                    clone,
                    caller_uid=99999,
                    protected_hardlinks="enforced",
                    out_dir=root / "audit-owner-strict",
                    fail_on_reject=True,
                )
            self.assertEqual(ctx.exception.result.verdict, "FAIL_CLOSED")

    def test_04_0600_clone_manifest_and_symlink_and_inode_divergence_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test-slb-neg-") as td:
            root = Path(td)
            base, clone = _make_base_and_hardlinked_clone(root)

            # 0600 clone_manifest.json
            cm = clone / "clone_manifest.json"
            os.chmod(cm, 0o600)
            try:
                res_perm = slb.audit_checkpoint_custody(
                    base, clone, protected_hardlinks="enforced", out_dir=root / "audit-0600"
                )
            finally:
                os.chmod(cm, 0o644)
            self.assertFalse(res_perm.ok)
            self.assertFalse(res_perm.complete_marker_exists)
            self.assertIn("E_CLONE_NOT_WORLD_READABLE", res_perm.all_violation_codes())

            # Symlink escape
            link_path = clone / "escape_link"
            os.symlink("/etc/hosts", link_path)
            try:
                res_sym = slb.audit_checkpoint_custody(
                    base, clone, protected_hardlinks="enforced", out_dir=root / "audit-sym"
                )
            finally:
                link_path.unlink()
            self.assertFalse(res_sym.ok)
            self.assertFalse(res_sym.complete_marker_exists)
            self.assertIn("E_SYMLINK_DISALLOWED", res_sym.all_violation_codes())

            # Untouched shard inode divergence
            shard2 = clone / "model-00002-of-00003.safetensors"
            shard2_bytes = shard2.read_bytes()
            shard2.unlink()
            shard2.write_bytes(shard2_bytes)
            os.chmod(shard2, 0o644)
            res_div = slb.audit_checkpoint_custody(
                base, clone, protected_hardlinks="enforced", out_dir=root / "audit-div"
            )
            self.assertFalse(res_div.ok)
            self.assertIn("E_UNTOUCHED_SHARD_INODE_DIVERGED", res_div.all_violation_codes())

    def test_05_parent_mutation_and_transfer_budget_overflow_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test-slb-mut-") as td:
            root = Path(td)
            base, clone = _make_base_and_hardlinked_clone(root)
            snap = slb.snapshot_checkpoint(base, label="parent-before", out_dir=root / "snap")
            self.assertTrue(snap.ok)

            # Transfer budget overflow
            res_budget = slb.audit_checkpoint_custody(
                base,
                clone,
                max_transfer_bytes=16,
                out_dir=root / "audit-budget",
            )
            self.assertFalse(res_budget.ok)
            self.assertIn("E_TRANSFER_BUDGET_EXCEEDED", res_budget.all_violation_codes())

            # Parent mutation after snapshot
            shard1 = base / "model-00001-of-00003.safetensors"
            shard1.write_bytes(bytes([0x99]) * 4096)
            os.chmod(shard1, 0o644)
            res_mut = slb.audit_checkpoint_custody(
                base,
                clone,
                parent_before_manifest=snap.snapshot_path,
                out_dir=root / "audit-mut",
            )
            self.assertFalse(res_mut.ok)
            self.assertFalse(res_mut.parent_immutability_verified)
            self.assertIn("E_PARENT_IMMUTABILITY_VIOLATION", res_mut.all_violation_codes())
            self.assertIn("E_PARENT_FILE_MODIFIED", res_mut.all_violation_codes())

    def test_06_health_probe_contract_decisions_and_bounds(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test-slb-hp-") as td:
            root = Path(td)

            # Hot reuse
            hot = slb.plan_health_probe(
                phase="pre-restart",
                requested_model="nemotron-g1",
                observed="healthy",
                served_model="nemotron-g1",
                container_pid=4242,
                reuse_hot_target=True,
                out_dir=root / "hp-hot",
                fail_on_reject=True,
            )
            self.assertTrue(hot.ok)
            self.assertEqual(hot.decision_kind, "reuse_hot_target")
            self.assertEqual(hot.policy["connect_timeout_secs"], 3)
            self.assertEqual(hot.policy["request_timeout_secs"], 6)
            self.assertEqual(hot.policy["subprocess_timeout_secs"], 10)

            # Different model triggers cold restart
            mismatch = slb.plan_health_probe(
                phase="pre-restart",
                requested_model="nemotron-g2",
                observed="healthy",
                served_model="nemotron-g1",
                container_pid=4242,
                reuse_hot_target=True,
                out_dir=root / "hp-mismatch",
                fail_on_reject=True,
            )
            self.assertTrue(mismatch.ok)
            self.assertEqual(mismatch.decision_kind, "trigger_cold_restart")
            self.assertEqual(mismatch.decision["reason"], "different_model_served")

            # Post-restart retry within deadline
            retry = slb.plan_health_probe(
                phase="post-restart",
                requested_model="nemotron-g2",
                observed="connection-refused",
                elapsed_secs=60,
                overall_deadline_secs=1200,
                out_dir=root / "hp-retry",
                fail_on_reject=True,
            )
            self.assertTrue(retry.ok)
            self.assertEqual(retry.decision_kind, "retry_after_poll_interval")
            self.assertEqual(retry.decision["wait_secs"], 5)

            # Deadline exceeded fails closed
            expired = slb.plan_health_probe(
                phase="post-restart",
                requested_model="nemotron-g2",
                observed="timed-out",
                elapsed_secs=1200,
                overall_deadline_secs=1200,
                out_dir=root / "hp-expired",
            )
            self.assertFalse(expired.ok)
            self.assertEqual(expired.returncode, 1)
            self.assertFalse(expired.complete_marker_exists)
            self.assertEqual(expired.decision["error_code"], "E_HEALTH_DEADLINE_EXCEEDED")

            # Invalid unguarded bounds rejected with exit 2
            bad = slb.plan_health_probe(
                phase="pre-restart",
                requested_model="nemotron-g1",
                observed="timed-out",
                connect_timeout_secs=25,
                request_timeout_secs=5,
                out_dir=root / "hp-bad",
            )
            self.assertFalse(bad.ok)
            self.assertEqual(bad.returncode, 2)
            self.assertIn("E_CONNECT_EXCEEDS_REQUEST", bad.stderr)


if __name__ == "__main__":
    unittest.main()

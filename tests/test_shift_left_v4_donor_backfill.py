"""Unit tests for 100x RSI v4 (Shift-Left Edition) Track V6: Historical Shadow Donor Backfill."""

from __future__ import annotations

import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "tools" / "nemotron-rsi"))

import shadow_donor_pool as sdp


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows),
        encoding="utf-8",
    )


def _make_epoch(
    root: Path,
    ep_num: int,
    *,
    wins: int,
    losses: int,
    p1: float | None,
    anchor_losses: int = 0,
    max_trunc_rate: float = 0.0,
    new_adapters: list[dict[str, object]] | None = None,
    early_stop_reason: str | None = None,
    winning_domains: list[str] | None = None,
    slot_sft_rows: dict[int, list[dict[str, object]]] | None = None,
    frontier_dev_rows: list[dict[str, object]] | None = None,
) -> Path:
    ep_dir = root / f"meta_epoch_{ep_num:03d}"
    ep_dir.mkdir(parents=True, exist_ok=True)
    eval_rcpt: dict[str, object] = {
        "contrasts": {"vs_parent": {"wins": wins, "losses": losses}},
        "anchor_results": [
            {"suite_id": "anchor_gen1", "paired_losses": anchor_losses, "paired_wins": 0},
        ],
        "max_trunc_rate": max_trunc_rate,
        "new_adapters": list(new_adapters or []),
        "winning_domains": list(winning_domains or ["SHOULD_NEVER_BE_READ_FROM_EVAL"]),
    }
    if early_stop_reason is not None:
        eval_rcpt["early_stop_reason"] = early_stop_reason
    _write_json(ep_dir / "epoch_eval_receipt.json", eval_rcpt)

    verdict: dict[str, object] = {
        "verdict": "HOLD",
        "hold_reason": early_stop_reason or "LOW_FRONTIER_SOLVE",
        "details": {
            "p_values": ({} if p1 is None else {"vs_parent": p1}),
        },
    }
    _write_json(ep_dir / "epoch_final_verdict.json", verdict)

    if frontier_dev_rows is not None:
        _write_jsonl(ep_dir / "frontier_dev.jsonl", frontier_dev_rows)
    if slot_sft_rows is not None:
        for slot_id, rows in slot_sft_rows.items():
            _write_jsonl(ep_dir / f"sft_g_next_s{int(slot_id)}.jsonl", rows)
    return ep_dir


class TestShiftLeftV4HistoricalDonorBackfill(unittest.TestCase):
    def test_synthetic_multi_epoch_gates_forbidden_paths_max_epoch_remote_and_dev_only(self) -> None:
        with tempfile.TemporaryDirectory(prefix="v4-donor-backfill-") as td:
            root = Path(td)

            # ep10: strong HOLD (+6W:1L, p1=0.0625, 0 anchor losses, trunc=0.02) -> ADMIT
            # Includes one clean adapter + two forbidden adapters (lockbox remote_path, placebo name)
            _make_epoch(
                root,
                10,
                wins=6,
                losses=1,
                p1=0.0625,
                anchor_losses=0,
                max_trunc_rate=0.02,
                winning_domains=["poisoned_eval_winning_domain"],
                new_adapters=[
                    {
                        "adapter_name": "g3_ep10_s8",
                        "remote_path": "/rem/open_ended_adapters/ep10/g3_ep10_s8",
                        "slot_ids": [8],
                        "weights_sha256": "1" * 64,
                    },
                    {
                        "adapter_name": "g3_ep10_s9",
                        "remote_path": "/rem/lockbox/ep10/g3_ep10_s9",
                        "slot_ids": [9],
                        "weights_sha256": "2" * 64,
                    },
                    {
                        "adapter_name": "g3_ep10_placebo_s10",
                        "remote_path": "/rem/open_ended_adapters/ep10/g3_ep10_placebo_s10",
                        "slot_ids": [10],
                        "weights_sha256": "3" * 64,
                    },
                ],
                slot_sft_rows={
                    8: [
                        {
                            "task_id": "dev_ep10_t1",
                            "family_id": "fam_ep10_wire",
                            "prompt": "Unpack stride-4 wire_frame TLV record with wal checksum",
                            "completion": "pub fn k() { let _ = x.wrapping_mul(3u64); }",
                        }
                    ]
                },
                frontier_dev_rows=[
                    {
                        "task_id": "dev_ep10_t1",
                        "family_id": "fam_ep10_wire",
                        "domain": "wire_frame_codec",
                        "prompt": "Unpack stride-4 wire_frame TLV record with wal checksum",
                    },
                    {
                        "task_id": "dev_ep10_other",
                        "family_id": "fam_ep10_other",
                        "domain": "bitvec_index_scan",
                        "prompt": "bitmap popcount probe",
                    },
                ],
            )

            # ep11: anchor loss >= 1 -> REJECT_ANCHOR_LOSS
            _make_epoch(
                root,
                11,
                wins=8,
                losses=0,
                p1=0.003906,
                anchor_losses=1,
                max_trunc_rate=0.0,
                new_adapters=[
                    {
                        "adapter_name": "g3_ep11_s8",
                        "remote_path": "/rem/open_ended_adapters/ep11/g3_ep11_s8",
                        "slot_ids": [8],
                        "weights_sha256": "4" * 64,
                    }
                ],
            )

            # ep12: high truncation > 0.05 -> REJECT_TRUNCATION_CAP
            _make_epoch(
                root,
                12,
                wins=8,
                losses=0,
                p1=0.003906,
                anchor_losses=0,
                max_trunc_rate=0.0556,
                new_adapters=[
                    {
                        "adapter_name": "g3_ep12_s8",
                        "remote_path": "/rem/open_ended_adapters/ep12/g3_ep12_s8",
                        "slot_ids": [8],
                        "weights_sha256": "5" * 64,
                    }
                ],
            )

            # ep13: weak p1 >= 0.10 -> REJECT_P1_THRESHOLD
            _make_epoch(
                root,
                13,
                wins=5,
                losses=1,
                p1=0.109375,
                anchor_losses=0,
                max_trunc_rate=0.0,
                new_adapters=[
                    {
                        "adapter_name": "g3_ep13_s8",
                        "remote_path": "/rem/open_ended_adapters/ep13/g3_ep13_s8",
                        "slot_ids": [8],
                        "weights_sha256": "6" * 64,
                    }
                ],
            )

            # ep14: STOP_DEV_* early stop -> SKIP_EARLY_STOP_DEV
            _make_epoch(
                root,
                14,
                wins=8,
                losses=0,
                p1=0.003906,
                anchor_losses=0,
                max_trunc_rate=0.0,
                early_stop_reason="STOP_DEV_NO_REPAIR_GAIN",
                new_adapters=[
                    {
                        "adapter_name": "g3_ep14_s8",
                        "remote_path": "/rem/open_ended_adapters/ep14/g3_ep14_s8",
                        "slot_ids": [8],
                        "weights_sha256": "7" * 64,
                    }
                ],
            )

            # ep15: missing verdict file -> SKIP_MISSING_RECEIPT
            (root / "meta_epoch_015").mkdir()
            _write_json(root / "meta_epoch_015" / "epoch_eval_receipt.json", {"contrasts": {}})

            # ep16: p1 absent in verdict -> exact one-sided binomial computed (7W:0L -> p1=0.0078125)
            # Has 2 adapters: s8 exists remotely (no slot sft -> falls back to frontier_dev.jsonl),
            # s9 missing remotely -> skipped_missing_remote
            _make_epoch(
                root,
                16,
                wins=7,
                losses=0,
                p1=None,
                anchor_losses=0,
                max_trunc_rate=0.0,
                winning_domains=["must_not_use_eval_winning_domain"],
                new_adapters=[
                    {
                        "adapter_name": "g3_ep16_s8",
                        "remote_path": "/rem/open_ended_adapters/ep16/g3_ep16_s8",
                        "slot_ids": [8],
                        "weights_sha256": "8" * 64,
                    },
                    {
                        "adapter_name": "g3_ep16_s9_missing",
                        "remote_path": "/rem/open_ended_adapters/ep16/g3_ep16_s9_missing",
                        "slot_ids": [9],
                        "weights_sha256": "9" * 64,
                    },
                ],
                frontier_dev_rows=[
                    {
                        "task_id": "dev_ep16_t1",
                        "domain": "fixed_point_dsp",
                        "prompt": "Compute q8.8 saturating clamp filter with @ct branchless wrapping_sub(m)",
                    }
                ],
            )

            # ep20: beyond max_epoch_num=16 -> MUST NOT be scanned
            _make_epoch(
                root,
                20,
                wins=10,
                losses=0,
                p1=0.000977,
                anchor_losses=0,
                max_trunc_rate=0.0,
                new_adapters=[
                    {
                        "adapter_name": "g3_ep20_s8",
                        "remote_path": "/rem/open_ended_adapters/ep20/g3_ep20_s8",
                        "slot_ids": [8],
                        "weights_sha256": "a" * 64,
                    }
                ],
            )

            def fake_verify_remote(rem_path: str) -> bool:
                return not rem_path.endswith("g3_ep16_s9_missing")

            entries, summary = sdp.scan_historical_shadow_donors(
                root,
                max_epoch_num=16,
                verify_remote_fn=fake_verify_remote,
            )

            self.assertEqual([e.adapter_name for e in entries], ["g3_ep10_s8", "g3_ep16_s8"])
            self.assertEqual(summary["scanned_epochs"], 7)  # ep10..ep16 (ep20 excluded)
            self.assertEqual(summary["qualifying_epochs"], 2)  # ep10, ep16
            self.assertEqual(summary["admitted_count"], 2)
            self.assertEqual(summary["skipped_missing_remote"], 1)
            self.assertEqual(summary["rejected_forbidden"], 2)
            self.assertEqual(
                summary["rejected_gate_reasons"],
                {
                    "REJECT_ANCHOR_LOSS": 1,
                    "REJECT_P1_THRESHOLD": 1,
                    "REJECT_TRUNCATION_CAP": 1,
                    "SKIP_EARLY_STOP_DEV": 1,
                    "SKIP_MISSING_RECEIPT": 1,
                },
            )

            # Verify DEV-only per-slot extraction ignored `winning_domains`
            e10, e16 = entries
            self.assertEqual(e10.source_epoch, "meta_epoch_010")
            self.assertEqual(e10.domain, "wire_frame_codec")
            self.assertIn("stride_unpack", e10.structural_features)
            self.assertIn("wal_checksum", e10.structural_features)
            self.assertIn("wrapping_mul_fold", e10.structural_features)
            self.assertNotIn("bitvec_probe", e10.structural_features)

            # Verify ep16 fell back to frontier_dev.jsonl when sft_g_next_s8.jsonl absent,
            # and computed exact binomial p1 = 1 / 128 = 0.0078125 -> 0.007812/0.007813
            self.assertEqual(e16.source_epoch, "meta_epoch_016")
            self.assertEqual(e16.domain, "fixed_point_dsp")
            self.assertAlmostEqual(e16.vs_parent_p1, 0.0078125, places=5)
            self.assertIn("saturating_clamp", e16.structural_features)
            self.assertIn("ct_branchless_mask", e16.structural_features)

            # Verify summary contains NO host-local paths
            summary_json = json.dumps(summary)
            self.assertNotIn(str(root), summary_json)
            self.assertNotIn("/rem/", summary_json)

    def test_cli_seed_dry_run_write_and_single_batched_ssh_check(self) -> None:
        with tempfile.TemporaryDirectory(prefix="v4-donor-cli-") as td:
            root = Path(td)
            pool_path = root / "custom_pool.json"
            _make_epoch(
                root,
                44,
                wins=8,
                losses=0,
                p1=0.003906,
                new_adapters=[
                    {
                        "adapter_name": "g3_ep44_s8",
                        "remote_path": "/rem/adapters/ep44/g3_ep44_s8",
                        "slot_ids": [8],
                        "weights_sha256": "b" * 64,
                    },
                    {
                        "adapter_name": "g3_ep44_s9",
                        "remote_path": "/rem/adapters/ep44/g3_ep44_s9",
                        "slot_ids": [9],
                        "weights_sha256": "c" * 64,
                    },
                ],
                slot_sft_rows={
                    8: [{"domain": "fixed_point_dsp", "prompt": "q8.8 saturating clamp", "completion": ""}],
                    9: [{"domain": "ct_crypto_fold", "prompt": "@ct branchless wrapping_sub(1)", "completion": ""}],
                },
            )

            # 1) --dry-run does not create pool file
            buf = io.StringIO()
            with mock.patch("sys.stdout", buf):
                rc = sdp.main(
                    [
                        "seed",
                        "--evidence-root",
                        str(root),
                        "--pool-path",
                        str(pool_path),
                        "--dry-run",
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertFalse(pool_path.exists())
            out = json.loads(buf.getvalue())
            self.assertTrue(out["dry_run"])
            self.assertFalse(out["wrote_pool"])
            self.assertEqual(out["admitted_count"], 2)

            # 2) --check-spark2 executes ONE batched SSH call and atomically saves surviving donors
            fake_proc = subprocess.CompletedProcess(
                args=["ssh"],
                returncode=0,
                stdout="OK:0\nMISS:1\n",
                stderr="",
            )
            buf2 = io.StringIO()
            with (
                mock.patch("subprocess.run", return_value=fake_proc) as mock_run,
                mock.patch("sys.stdout", buf2),
            ):
                rc2 = sdp.main(
                    [
                        "seed",
                        "--evidence-root",
                        str(root),
                        "--pool-path",
                        str(pool_path),
                        "--max-epoch",
                        "50",
                        "--check-spark2",
                    ]
                )
            self.assertEqual(rc2, 0)
            self.assertEqual(mock_run.call_count, 1)
            ssh_argv = mock_run.call_args.args[0]
            self.assertEqual(ssh_argv[0], "ssh")
            self.assertIn("-J", ssh_argv)
            remote_cmd = ssh_argv[-1]
            self.assertIn("/rem/adapters/ep44/g3_ep44_s8/adapter_model.safetensors", remote_cmd)
            self.assertIn("/rem/adapters/ep44/g3_ep44_s9/adapter_model.safetensors", remote_cmd)

            self.assertTrue(pool_path.is_file())
            loaded = sdp.load_shadow_donor_pool(pool_path)
            self.assertEqual([d.adapter_name for d in loaded], ["g3_ep44_s8"])
            out2 = json.loads(buf2.getvalue())
            self.assertTrue(out2["checked_spark2"])
            self.assertTrue(out2["wrote_pool"])
            self.assertEqual(out2["admitted_count"], 1)
            self.assertEqual(out2["skipped_missing_remote"], 1)

    def test_real_v58_evidence_root_dry_run_clean_and_deterministic(self) -> None:
        v58_root = REPO_ROOT / "data" / "evidence" / "open_ended_rsi_v58"
        if not v58_root.is_dir():
            self.skipTest("real open_ended_rsi_v58 evidence root not present on disk")

        entries_1, summary_1 = sdp.scan_historical_shadow_donors(v58_root, max_epoch_num=50)
        entries_2, summary_2 = sdp.scan_historical_shadow_donors(v58_root, max_epoch_num=50)

        self.assertEqual(entries_1, entries_2)
        self.assertEqual(summary_1, summary_2)
        self.assertGreater(summary_1["scanned_epochs"], 0)
        self.assertEqual(summary_1["admitted_count"], len(entries_1))
        self.assertEqual(summary_1["rejected_forbidden"], 0)

        # Ensure zero lockbox / placebo entries ever slip in and every entry passes fail-closed validators
        for entry in entries_1:
            sdp.validate_donor_adapter_name(entry.adapter_name)
            sdp.validate_donor_remote_path(entry.remote_path, adapter_name=entry.adapter_name)
            self.assertNotIn("lockbox", entry.adapter_name.lower())
            self.assertNotIn("placebo", entry.adapter_name.lower())
            self.assertEqual(entry.anchor_losses, 0)
            self.assertGreater(entry.vs_parent_wins, entry.vs_parent_losses)
            self.assertLess(entry.vs_parent_p1, sdp.SHADOW_MAX_P1)
            self.assertTrue(entry.domain)

        # Ensure audit_summary contains zero host-local paths
        summary_text = json.dumps(summary_1)
        self.assertNotIn("/home/", summary_text)
        self.assertNotIn(str(v58_root), summary_text)


if __name__ == "__main__":
    unittest.main()

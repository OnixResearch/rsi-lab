#!/usr/bin/env python3
"""Unit & Rust compiler-lab differential verification for `phase3b_synthesis_tasks.py`."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

_THIS_DIR = Path(__file__).resolve().parent
for _p in (str(_THIS_DIR), str(_THIS_DIR / "lab_bridges")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from lab_bridges.compiler_lab_bridge import score_noble_ssa  # noqa: E402
import phase3b_synthesis_tasks as p3b  # noqa: E402
from swarm_comm.noble_ssa_verifier import verify_noble_ssa  # noqa: E402


class TestPhase3bSynthesisTasks(unittest.TestCase):
    def test_all_240_tasks_reference_pass_and_stubs_fail(self) -> None:
        splits = [
            p3b.build_p3b_dev_rsi_g1(64),
            p3b.build_p3b_dev_rsi_g2(64),
            p3b.build_p3b_dev_guard(48),
            p3b.build_p3b_eval_confirm(64),
        ]
        seen_ids: set[str] = set()
        seen_fns: set[str] = set()
        seen_fps: set[str] = set()
        seen_specs: set[tuple[str, int, str]] = set()
        for sp in splits:
            for t in sp:
                self.assertNotIn(t.task_id, seen_ids)
                self.assertNotIn(t.fn_name, seen_fns)
                self.assertNotIn(t.content_fingerprint, seen_fps)
                spec_key = (t.family, t.tier, t.spec_text)
                self.assertNotIn(spec_key, seen_specs, f"Duplicate semantic spec across splits: {t.task_id} {spec_key}")
                seen_ids.add(t.task_id)
                seen_fns.add(t.fn_name)
                seen_fps.add(t.content_fingerprint)
                seen_specs.add(spec_key)

                # Reference positive control MUST pass all 128 BV64 vectors
                vr = verify_noble_ssa(
                    t.case.fixed_ssa,
                    t.case.spec_fn,
                    expected_params=t.num_params,
                    public_vectors=t.pub_vecs,
                    hidden_vectors=t.hid_vecs,
                )
                self.assertTrue(vr.ok, f"Reference failed on {t.task_id} ({t.family} t{t.tier}): {vr}")

                # Initial stub MUST fail public smoke checks
                vs = verify_noble_ssa(
                    t.case.buggy_ssa,
                    t.case.spec_fn,
                    expected_params=t.num_params,
                    public_vectors=t.pub_vecs,
                    hidden_vectors=t.hid_vecs,
                )
                self.assertFalse(vs.ok, f"Stub unexpectedly passed on {t.task_id}!")
                self.assertLess(vs.public_passed, vs.public_total, f"Stub unexpectedly passed public smoke on {t.task_id}!")

                # Solo prompt must NEVER leak starter code or reference code
                prompt = t.format_solo_prompt()
                self.assertIn(t.signature, prompt)
                self.assertNotIn("Initial buggy", prompt)

        self.assertEqual(len(seen_specs), 240)
        # Verify Tier-1 and Tier-2 are balanced inside EVERY single family on DEV_GUARD and EVAL_CONFIRM
        for sp, expected_per_fam_tier in ((splits[2], 3), (splits[3], 4)):
            counts: dict[tuple[str, int], int] = {}
            for t in sp:
                counts[(t.family, t.tier)] = counts.get((t.family, t.tier), 0) + 1
            for fam in p3b.P3B_FAMILIES:
                self.assertEqual(counts.get((fam, 1), 0), expected_per_fam_tier, f"Imbalanced T1 on {fam}")
                self.assertEqual(counts.get((fam, 2), 0), expected_per_fam_tier, f"Imbalanced T2 on {fam}")

    def test_rule_kill_control_is_under_25_percent(self) -> None:
        kc_guard = p3b.run_rule_kill_control(p3b.build_p3b_dev_guard(48))
        kc_eval = p3b.run_rule_kill_control(p3b.build_p3b_eval_confirm(64))
        self.assertTrue(kc_guard["rule_kill_ok"], kc_guard)
        self.assertTrue(kc_eval["rule_kill_ok"], kc_eval)
        self.assertEqual(kc_guard["passed"], 0)
        self.assertEqual(kc_eval["passed"], 0)

    def test_rust_compiler_lab_4way_cranelift_parity_all_16_family_tiers(self) -> None:
        """Verify all 8 families x {Tier 1, Tier 2} pass compiled Rust `compiler-lab noble-ssa-score`."""
        for fam in p3b.P3B_FAMILIES:
            for tier in (1, 2):
                _, _, _, case = p3b.build_p3b_synth_case(fam, 17, tier=tier)
                res = score_noble_ssa(case.fixed_ssa, regalloc_checker=True)
                self.assertTrue(res.ok, f"compiler-lab rejected {fam} tier {tier}: {res.stderr}")
                self.assertEqual(res.discrepancy_count, 0, f"Cranelift discrepancy on {fam} tier {tier}!")


if __name__ == "__main__":
    unittest.main()

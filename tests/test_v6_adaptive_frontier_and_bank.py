"""Unit tests for 100x RSI + Meta-RSI v6 Pillars F2, F3, and F6:
  - v6_adaptive_frontier.py (complexity rotation, DEV-only domain yield weights, temp floor, Phase-2 allocator)
  - v6_dev_skill_bank.py (verified DEV skill bank, domain-matched selection, all-task compiler-trap ORPO miner)
  - shadow_donor_pool.py (backward-compatible clean 3W:0L zero-anchor-loss donor admission)
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "tools" / "nemotron-rsi"))

import shadow_donor_pool as sdp
import v6_adaptive_frontier as v6f
import v6_dev_skill_bank as v6b


DOMAINS: tuple[str, ...] = (
    "ct_crypto_fold",
    "wire_frame_codec",
    "fixed_point_dsp",
    "atomic_wal_state",
    "bitvec_index_scan",
    "graph_queue_sched",
)


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows),
        encoding="utf-8",
    )


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


class TestV6AdaptiveFrontier(unittest.TestCase):
    def test_choose_v6_complexity_tier_balanced_rotation(self) -> None:
        observed = [v6f.choose_v6_complexity_tier(i) for i in range(9)]
        self.assertEqual(
            observed,
            [
                "clean_goldilocks",
                "skill_library",
                "tier3_compositional",
                "clean_goldilocks",
                "skill_library",
                "tier3_compositional",
                "clean_goldilocks",
                "skill_library",
                "tier3_compositional",
            ],
        )

    def test_resolve_v6_frontier_temp_default_off_and_clamped_on(self) -> None:
        # Strictly unchanged when v6_enabled=False
        self.assertEqual(v6f.resolve_v6_frontier_temp(0.77, v6_enabled=False), 0.77)
        self.assertEqual(v6f.resolve_v6_frontier_temp(0.50, v6_enabled=False), 0.50)
        self.assertEqual(v6f.resolve_v6_frontier_temp(0.95, v6_enabled=False), 0.95)
        # Clamped to >= floor_temp when v6_enabled=True
        self.assertEqual(v6f.resolve_v6_frontier_temp(0.77, v6_enabled=True), 0.88)
        self.assertEqual(v6f.resolve_v6_frontier_temp(0.88, v6_enabled=True), 0.88)
        self.assertEqual(v6f.resolve_v6_frontier_temp(0.96, v6_enabled=True), 0.96)
        self.assertEqual(v6f.resolve_v6_frontier_temp(0.72, v6_enabled=True, floor_temp=0.90), 0.90)

    def test_compute_dev_domain_weights_uniform_when_empty(self) -> None:
        with tempfile.TemporaryDirectory(prefix="v6-dom-empty-") as td:
            weights = v6f.compute_dev_domain_weights(
                Path(td),
                allowed_domains=DOMAINS,
            )
            self.assertEqual(weights, {d: 1.0 for d in DOMAINS})

    def test_compute_dev_domain_weights_bayesian_bounds_lookback_exclude_and_leak_guard(self) -> None:
        with tempfile.TemporaryDirectory(prefix="v6-dom-wts-") as td:
            root = Path(td)

            # Old epoch (ep1): outside lookback=2 if ep2 and ep3 exist -> should be ignored
            _write_jsonl(
                root / "meta_epoch_001" / "frontier_dev.jsonl",
                [{"task_id": f"ep1_dsp_{i}", "family_id": "fam_ep1_dsp", "domain": "fixed_point_dsp"} for i in range(10)],
            )
            _write_jsonl(
                root / "meta_epoch_001" / "sft_g_next.jsonl",
                [{"task_id": f"ep1_dsp_{i}", "family_id": "fam_ep1_dsp"} for i in range(10)],
            )

            # ep2: wire_frame_codec solves 6/8 (high yield), fixed_point_dsp solves 0/8 (low yield)
            ep2_dev = [
                {"task_id": f"ep2_wire_{i}", "family_id": "fam_ep2_wire", "domain": "wire_frame_codec"}
                for i in range(8)
            ] + [
                {"task_id": f"ep2_dsp_{i}", "family_id": "fam_ep2_dsp", "domain": "fixed_point_dsp"}
                for i in range(8)
            ]
            ep2_sft = [
                {"task_id": f"ep2_wire_{i}", "family_id": "fam_ep2_wire"} for i in range(6)
            ] + [
                # Poisoned non-DEV rows inside sft_g_next.jsonl must be rejected fail-closed!
                {"task_id": "ep2_dsp_eval_0", "domain": "fixed_point_dsp", "split": "eval"},
                {"task_id": "lockbox_ep2_dsp_1", "domain": "fixed_point_dsp", "split": "dev"},
                {"task_id": "val_ep2_dsp_2", "domain": "fixed_point_dsp", "split": "val"},
                {"task_id": "anchor_ep2_dsp_3", "domain": "fixed_point_dsp", "split": "dev"},
            ]
            _write_jsonl(root / "meta_epoch_002" / "frontier_dev.jsonl", ep2_dev)
            _write_jsonl(root / "meta_epoch_002" / "sft_g_next.jsonl", ep2_sft)

            # Poisoned EVAL/lockbox files in ep2 MUST NEVER be read
            for forbidden in ("frontier_eval.jsonl", "lockbox_eval.jsonl", "heldout_anchor_specs.jsonl"):
                _write_jsonl(
                    root / "meta_epoch_002" / forbidden,
                    [{"task_id": f"poison_{i}", "domain": "fixed_point_dsp"} for i in range(50)],
                )

            # ep3: graph_queue_sched solves 4/8, bitvec_index_scan solves 2/8
            ep3_dev = [
                {"task_id": f"ep3_graph_{i}", "family_id": "fam_ep3_graph", "domain": "graph_queue_sched"}
                for i in range(8)
            ] + [
                {"task_id": f"ep3_bit_{i}", "family_id": "fam_ep3_bit", "domain": "bitvec_index_scan"}
                for i in range(8)
            ]
            ep3_sft = [
                {"task_id": f"ep3_graph_{i}", "family_id": "fam_ep3_graph"} for i in range(4)
            ] + [
                {"task_id": f"ep3_bit_{i}", "family_id": "fam_ep3_bit"} for i in range(2)
            ]
            _write_jsonl(root / "meta_epoch_003" / "frontier_dev.jsonl", ep3_dev)
            _write_jsonl(root / "meta_epoch_003" / "sft_g_next.jsonl", ep3_sft)

            # ep4: current epoch -> excluded via exclude_epoch
            _write_jsonl(
                root / "meta_epoch_004" / "frontier_dev.jsonl",
                [{"task_id": f"ep4_dsp_{i}", "domain": "fixed_point_dsp"} for i in range(20)],
            )
            _write_jsonl(
                root / "meta_epoch_004" / "sft_g_next.jsonl",
                [{"task_id": f"ep4_dsp_{i}", "domain": "fixed_point_dsp"} for i in range(20)],
            )

            w1 = v6f.compute_dev_domain_weights(
                root,
                allowed_domains=DOMAINS,
                exclude_epoch="meta_epoch_004",
                lookback_epochs=2,
                min_weight=0.6,
                max_weight=2.0,
            )
            w2 = v6f.compute_dev_domain_weights(
                root,
                allowed_domains=DOMAINS,
                exclude_epoch="meta_epoch_004",
                lookback_epochs=2,
                min_weight=0.6,
                max_weight=2.0,
            )
            self.assertEqual(w1, w2)
            self.assertEqual(set(w1.keys()), set(DOMAINS))
            for val in w1.values():
                self.assertGreaterEqual(val, 0.6)
                self.assertLessEqual(val, 2.0)
            self.assertAlmostEqual(sum(w1.values()) / len(w1), 1.0, places=3)

            # Ordering check: wire_frame_codec (6/8) > graph_queue_sched (4/8) > bitvec (2/8) > fixed_point_dsp (0/8)
            self.assertGreater(w1["wire_frame_codec"], w1["graph_queue_sched"])
            self.assertGreater(w1["graph_queue_sched"], w1["bitvec_index_scan"])
            self.assertGreater(w1["bitvec_index_scan"], w1["fixed_point_dsp"])
            self.assertAlmostEqual(w1["fixed_point_dsp"], 0.6, places=4)

    def test_plan_adaptive_phase2_turns_priority_and_budget_conservation(self) -> None:
        self.assertEqual(v6f.plan_adaptive_phase2_turns([]), {})

        # 6 misses, base_budget=6 -> total cap = 36 calls
        # Phase 1 uses: 1 (solved) + 3 (hopeless) + 3 + 3 + 3 + 3 = 16 -> remaining = 20
        phase1 = [
            {"task_id": "t_solved", "solved": True, "attempts_count": 1, "best_cases_passed": 6, "any_compiled_eval": True},
            {"task_id": "t_hopeless", "solved": False, "attempts_count": 3, "best_cases_passed": 0, "any_compiled_eval": False},
            {"task_id": "t_comp_b", "solved": False, "attempts_count": 3, "best_cases_passed": 0, "any_compiled_eval": True},
            {"task_id": "t_comp_a", "solved": False, "attempts_count": 3, "best_cases_passed": 0, "any_compiled_eval": True},
            {"task_id": "t_partial_2", "solved": False, "attempts_count": 3, "best_cases_passed": 2, "any_compiled_eval": True},
            {"task_id": "t_partial_4", "solved": False, "attempts_count": 3, "best_cases_passed": 4, "any_compiled_eval": True},
        ]
        # Tight max_total=8 (max_extra=5), 4 promising tasks -> 4 * 5 = 20 == remaining!
        plan = v6f.plan_adaptive_phase2_turns(
            phase1,
            phase1_turns=3,
            base_budget_per_miss=6,
            max_total_turns_per_task=8,
        )
        self.assertEqual(plan["t_solved"], 0)
        self.assertEqual(plan["t_hopeless"], 0)
        self.assertEqual(plan["t_partial_4"], 5)
        self.assertEqual(plan["t_partial_2"], 5)
        self.assertEqual(plan["t_comp_a"], 5)
        self.assertEqual(plan["t_comp_b"], 5)

        # Tighter budget: base_budget_per_miss=4 -> total cap = 24, phase1 = 16 -> remaining = 8
        # Priority: t_partial_4 (5), t_partial_2 (3), t_comp_a (0), t_comp_b (0)
        tight = v6f.plan_adaptive_phase2_turns(
            phase1,
            phase1_turns=3,
            base_budget_per_miss=4,
            max_total_turns_per_task=8,
        )
        self.assertEqual(tight["t_solved"], 0)
        self.assertEqual(tight["t_hopeless"], 0)
        self.assertEqual(tight["t_partial_4"], 5)
        self.assertEqual(tight["t_partial_2"], 3)
        self.assertEqual(tight["t_comp_a"], 0)
        self.assertEqual(tight["t_comp_b"], 0)
        self.assertEqual(sum(r["attempts_count"] + tight[r["task_id"]] for r in phase1), 24)

        # Tie-breaking on task_id when best_cases_passed and any_compiled_eval match:
        # base_budget=4 with only 1 solved (1) + 2 hopeless (6) + 2 compiled (6) -> total cap=20, used=13, rem=7
        tie_phase1 = [
            {"task_id": "t_comp_z", "solved": False, "attempts_count": 3, "best_cases_passed": 0, "any_compiled_eval": True},
            {"task_id": "t_comp_a", "solved": False, "attempts_count": 3, "best_cases_passed": 0, "any_compiled_eval": True},
            {"task_id": "t_hopeless_1", "solved": False, "attempts_count": 3, "best_cases_passed": 0, "any_compiled_eval": False},
            {"task_id": "t_hopeless_2", "solved": False, "attempts_count": 3, "best_cases_passed": 0, "any_compiled_eval": False},
            {"task_id": "t_solved_1", "solved": True, "attempts_count": 1, "best_cases_passed": 6, "any_compiled_eval": True},
        ]
        tie_plan = v6f.plan_adaptive_phase2_turns(
            tie_phase1,
            phase1_turns=3,
            base_budget_per_miss=4,
            max_total_turns_per_task=8,
        )
        self.assertEqual(tie_plan["t_comp_a"], 5)
        self.assertEqual(tie_plan["t_comp_z"], 2)
        self.assertEqual(tie_plan["t_hopeless_1"], 0)
        self.assertEqual(tie_plan["t_hopeless_2"], 0)
        self.assertEqual(tie_plan["t_solved_1"], 0)

        # Property-based randomized budget conservation & permutation invariance proof (100 trials)
        rng = random.Random(20261231)
        for trial in range(100):
            n_misses = rng.randint(1, 24)
            p1_turns = rng.randint(1, 4)
            base_b = rng.randint(p1_turns, p1_turns + 5)
            max_tot = rng.randint(p1_turns, base_b + 4)
            rows = []
            for idx in range(n_misses):
                solved = rng.random() < 0.2
                att = rng.randint(1, p1_turns) if solved else p1_turns
                comp = True if solved else (rng.random() < 0.5)
                passed = 6 if solved else (rng.randint(0, 5) if comp else 0)
                rows.append(
                    {
                        "task_id": f"trial{trial:03d}_t{idx:02d}",
                        "solved": solved,
                        "attempts_count": att,
                        "best_cases_passed": passed,
                        "any_compiled_eval": comp,
                    }
                )
            p_a = v6f.plan_adaptive_phase2_turns(
                rows,
                phase1_turns=p1_turns,
                base_budget_per_miss=base_b,
                max_total_turns_per_task=max_tot,
            )
            shuffled = list(rows)
            rng.shuffle(shuffled)
            p_b = v6f.plan_adaptive_phase2_turns(
                shuffled,
                phase1_turns=p1_turns,
                base_budget_per_miss=base_b,
                max_total_turns_per_task=max_tot,
            )
            self.assertEqual(p_a, p_b)
            total_used = sum(r["attempts_count"] + p_a[r["task_id"]] for r in rows)
            self.assertLessEqual(total_used, n_misses * base_b)
            for r in rows:
                extra = p_a[r["task_id"]]
                self.assertGreaterEqual(extra, 0)
                self.assertLessEqual(extra, max_tot - p1_turns)
                if r["solved"] or (r["best_cases_passed"] == 0 and not r["any_compiled_eval"]):
                    self.assertEqual(extra, 0)


class TestV6DevSkillBankAndTrapMiner(unittest.TestCase):
    def test_build_verified_dev_skill_bank_leak_rejection_dedup_and_exclusions(self) -> None:
        with tempfile.TemporaryDirectory(prefix="v6-dev-bank-") as td:
            root = Path(td)
            excl_prompt = "Excluded spec prompt for stride unpack"
            excl_spec_sha = hashlib.sha256(excl_prompt.encode("utf-8")).hexdigest()

            # ep01: clean DEV row + duplicate completion + legitimate `_val_v00` validate kernel name
            _write_jsonl(
                root / "meta_epoch_001" / "frontier_dev.jsonl",
                [
                    {
                        "task_id": "sp_ep001_001_noble_ep1_graph_v00",
                        "family_id": "fam_ep1_graph",
                        "domain": "graph_queue_sched",
                        "spec_sha256": "spec_ep1_graph_sha",
                    },
                    {
                        "task_id": "sp_ep018_011_noble_ep18_wire_f_11_val_v00",
                        "family_id": "sp_ep018_011_noble_ep18_wire_f_11_val",
                        "domain": "wire_frame_codec",
                        "spec_sha256": "spec_ep1_validate_sha",
                    },
                ],
            )
            _write_jsonl(
                root / "meta_epoch_001" / "sft_g_next.jsonl",
                [
                    {
                        "task_id": "sp_ep001_001_noble_ep1_graph_v00",
                        "family_id": "fam_ep1_graph",
                        "modality": "noble_v3",
                        "prompt": "Schedule priority jobs descriptors with token bucket",
                        "completion": "```rust\npub fn f1(jobs: &[u8]) -> i64 { 1i64 }\n```",
                    },
                    {
                        # Duplicate completion SHA -> must be deduplicated
                        "task_id": "sp_ep001_002_dup_comp",
                        "family_id": "fam_ep1_dup",
                        "modality": "noble_v3",
                        "prompt": "Different prompt same completion",
                        "completion": "```rust\npub fn f1(jobs: &[u8]) -> i64 { 1i64 }\n```",
                    },
                    {
                        # Legitimate Noble validate kernel suffix `_val_v00`
                        "task_id": "sp_ep018_011_noble_ep18_wire_f_11_val_v00",
                        "family_id": "sp_ep018_011_noble_ep18_wire_f_11_val",
                        "modality": "noble_v3",
                        "prompt": "Validate stride-4 wire_frame TLV record with checksum",
                        "completion": "```rust\npub fn f_val(frame: &[u8]) -> i64 { 2i64 }\n```",
                    },
                ],
            )

            # ep02: mix of clean + poisoned splits/ids + wrong modality + empty fields + excluded fam/spec
            _write_jsonl(
                root / "meta_epoch_002" / "frontier_dev.jsonl",
                [
                    {
                        "task_id": "sp_ep002_001_noble_ep2_wire_v00",
                        "family_id": "fam_ep2_wire",
                        "domain": "wire_frame_codec",
                        "spec_sha256": "spec_ep2_wire_sha",
                    },
                ],
            )
            _write_jsonl(
                root / "meta_epoch_002" / "sft_g_next.jsonl",
                [
                    {
                        "task_id": "sp_ep002_001_noble_ep2_wire_v00",
                        "family_id": "fam_ep2_wire",
                        "modality": "noble_v3",
                        "prompt": "Unpack stride-4 TLV frame payload tag with wrapping_mul",
                        "completion": "```rust\npub fn f2(frame: &[u8]) -> i64 { 3i64 }\n```",
                        "is_fix": True,
                    },
                    # Poisoned splits / task_ids -> ALL MUST BE REJECTED
                    {
                        "task_id": "dev_poison_eval_split",
                        "modality": "noble_v3",
                        "split": "eval",
                        "prompt": "p",
                        "completion": "```rust\npub fn e1() -> i64 { 1 }\n```",
                    },
                    {
                        "task_id": "dev_poison_val_split",
                        "modality": "noble_v3",
                        "split": "val",
                        "prompt": "p",
                        "completion": "```rust\npub fn e2() -> i64 { 2 }\n```",
                    },
                    {
                        "task_id": "dev_poison_lockbox_split",
                        "modality": "noble_v3",
                        "split": "lockbox",
                        "prompt": "p",
                        "completion": "```rust\npub fn e3() -> i64 { 3 }\n```",
                    },
                    {
                        "task_id": "dev_poison_anchor_split",
                        "modality": "noble_v3",
                        "split": "anchor",
                        "prompt": "p",
                        "completion": "```rust\npub fn e4() -> i64 { 4 }\n```",
                    },
                    {
                        "task_id": "dev_poison_heldout_split",
                        "modality": "noble_v3",
                        "split": "heldout",
                        "prompt": "p",
                        "completion": "```rust\npub fn e5() -> i64 { 5 }\n```",
                    },
                    {
                        "task_id": "eval_task_01",
                        "modality": "noble_v3",
                        "prompt": "p",
                        "completion": "```rust\npub fn e6() -> i64 { 6 }\n```",
                    },
                    {
                        "task_id": "val_task_01",
                        "modality": "noble_v3",
                        "prompt": "p",
                        "completion": "```rust\npub fn e7() -> i64 { 7 }\n```",
                    },
                    {
                        "task_id": "lockbox_task_01",
                        "modality": "noble_v3",
                        "prompt": "p",
                        "completion": "```rust\npub fn e8() -> i64 { 8 }\n```",
                    },
                    {
                        "task_id": "anchor_task_01",
                        "modality": "noble_v3",
                        "prompt": "p",
                        "completion": "```rust\npub fn e9() -> i64 { 9 }\n```",
                    },
                    {
                        "task_id": "heldout_task_01",
                        "modality": "noble_v3",
                        "prompt": "p",
                        "completion": "```rust\npub fn e10() -> i64 { 10 }\n```",
                    },
                    # Wrong modality / empty prompt / empty completion / excluded family & spec
                    {
                        "task_id": "py_task_01",
                        "modality": "python_algo_verified",
                        "prompt": "Write python",
                        "completion": "```python\ndef f(): return 1\n```",
                    },
                    {
                        "task_id": "empty_comp_01",
                        "modality": "noble_v3",
                        "prompt": "Has prompt",
                        "completion": "",
                    },
                    {
                        "task_id": "excl_fam_task",
                        "family_id": "fam_excluded",
                        "modality": "noble_v3",
                        "prompt": "Excluded family prompt",
                        "completion": "```rust\npub fn ef() -> i64 { 11 }\n```",
                    },
                    {
                        "task_id": "excl_spec_task",
                        "family_id": "fam_ok",
                        "modality": "noble_v3",
                        "prompt": excl_prompt,
                        "completion": "```rust\npub fn es() -> i64 { 12 }\n```",
                    },
                ],
            )
            # Poisoned EVAL file in ep02 must NEVER be opened
            _write_jsonl(
                root / "meta_epoch_002" / "frontier_eval.jsonl",
                [{"task_id": "never_read_eval", "modality": "noble_v3", "prompt": "x", "completion": "y"}],
            )

            # ep03: excluded via exclude_epoch
            _write_jsonl(
                root / "meta_epoch_003" / "sft_g_next.jsonl",
                [
                    {
                        "task_id": "ep3_current_task",
                        "family_id": "fam_ep3",
                        "modality": "noble_v3",
                        "prompt": "Current epoch task",
                        "completion": "```rust\npub fn f3() -> i64 { 13 }\n```",
                    }
                ],
            )

            bank = v6b.build_verified_dev_skill_bank(
                root,
                exclude_epoch="meta_epoch_003",
                exclude_family_ids={"fam_excluded"},
                exclude_spec_sha256s={excl_spec_sha},
                max_epochs_back=12,
                max_total_rows=200,
            )

            # Expect newest-first order: ep02 row, then ep01's 2 unique rows
            self.assertEqual(
                [r["task_id"] for r in bank],
                [
                    "sp_ep002_001_noble_ep2_wire_v00",
                    "sp_ep001_001_noble_ep1_graph_v00",
                    "sp_ep018_011_noble_ep18_wire_f_11_val_v00",
                ],
            )
            self.assertEqual(bank[0]["domain"], "wire_frame_codec")
            self.assertEqual(bank[1]["domain"], "graph_queue_sched")
            self.assertEqual(bank[2]["domain"], "wire_frame_codec")
            for row in bank:
                self.assertEqual(row["source_type"], "prior_dev_learner_continued")
                self.assertEqual(row["modality"], "noble_v3")
                self.assertEqual(row["split"], "dev")

    def test_select_domain_matched_bank_rows_ranking_dedup_and_weight(self) -> None:
        slot_rows = [
            {
                "task_id": "cur_wire_01",
                "family_id": "fam_cur_wire",
                "domain": "wire_frame_codec",
                "prompt": "Unpack stride-4 wire_frame TLV tag payload checksum",
                "completion": "```rust\npub fn cur(frame: &[u8]) -> i64 { let off = (i * 4u64) & 60u64; 0 }\n```",
            }
        ]
        bank_rows = [
            {
                # Overlapping family_id -> must be excluded
                "task_id": "prior_overlap_fam",
                "family_id": "fam_cur_wire",
                "domain": "wire_frame_codec",
                "modality": "noble_v3",
                "prompt": "Unpack stride-4 wire_frame TLV tag payload checksum",
                "completion": "```rust\npub fn dup_fam() -> i64 { 1 }\n```",
            },
            {
                # Orthogonal domain
                "task_id": "prior_dsp_01",
                "family_id": "fam_prior_dsp",
                "domain": "fixed_point_dsp",
                "modality": "noble_v3",
                "prompt": "Q8.8 fixed-point saturating clamp filter samples",
                "completion": "```rust\npub fn dsp() -> i64 { 2 }\n```",
            },
            {
                # Same domain, lower lexical overlap
                "task_id": "prior_wire_low",
                "family_id": "fam_prior_wire_low",
                "domain": "wire_frame_codec",
                "modality": "noble_v3",
                "prompt": "Header parser byte count",
                "completion": "```rust\npub fn wire_low() -> i64 { 3 }\n```",
            },
            {
                # Same domain, highest lexical + structural overlap
                "task_id": "prior_wire_high",
                "family_id": "fam_prior_wire_high",
                "domain": "wire_frame_codec",
                "modality": "noble_v3",
                "prompt": "Unpack stride-4 wire_frame TLV record tag payload checksum",
                "completion": "```rust\npub fn wire_hi(frame: &[u8]) -> i64 { let off = (i * 4u64) & 60u64; 4 }\n```",
            },
            {
                # Poisoned eval row passed directly -> fail-closed rejected
                "task_id": "eval_poison_01",
                "family_id": "fam_eval",
                "domain": "wire_frame_codec",
                "modality": "noble_v3",
                "split": "eval",
                "prompt": "Unpack stride-4 wire_frame TLV tag payload checksum",
                "completion": "```rust\npub fn bad() -> i64 { 5 }\n```",
            },
        ]

        selected = v6b.select_domain_matched_bank_rows(
            slot_rows,
            bank_rows,
            slot_domain="wire_frame_codec",
            max_add=2,
        )
        self.assertEqual([r["task_id"] for r in selected], ["prior_wire_high", "prior_wire_low"])
        for row in selected:
            self.assertEqual(row["sample_weight"], 0.75)
            self.assertEqual(row["source_type"], "prior_dev_learner_continued")
            self.assertNotEqual(row["family_id"], "fam_cur_wire")

    def test_mine_all_task_compiler_trap_pairs_including_unsolved_tasks_and_leak_guard(self) -> None:
        traces = [
            # 1) Unsolved DEV task (never reached 6/6) with BOTH E_R2N_* static fail AND E_EVAL_* compiled attempt!
            {
                "task_id": "dev_unsolved_trap_01",
                "domain": "wire_frame_codec",
                "split": "dev",
                "prompt": "Implement wire parser kernel",
                "attempts": [
                    {
                        "turn": 0,
                        "passed": False,
                        "error_code": "E_R2N_UNSUPPORTED_EXPR",
                        "code": "pub fn f(x: &[u8]) -> i64 { x.len() as i64 }",
                    },
                    {
                        "turn": 2,
                        "passed": False,
                        "error_code": "E_EVAL_WRONG_RETURN",
                        "cases_passed": 2,
                        "code": "/// @pre readable_const 0 32\npub fn f(x: &[u8], n: u64) -> i64 { n as i64 }",
                    },
                ],
            },
            # 2) Solved DEV task with E_STATIC_* fail and ok pass
            {
                "task_id": "dev_solved_trap_02",
                "domain": "ct_crypto_fold",
                "split": "dev",
                "prompt": "Implement @ct fold kernel",
                "attempts": [
                    {
                        "turn": 0,
                        "passed": False,
                        "error_code": "E_STATIC_CT_BRANCH",
                        "code": "pub fn g(a: u64) -> i64 { if a > 0 { 1 } else { 0 } }",
                    },
                    {
                        "turn": 1,
                        "passed": True,
                        "error_code": "",
                        "cases_passed": 6,
                        "code": "/// @ct\npub fn g(a: u64) -> i64 { (a & 1u64) as i64 }",
                    },
                ],
            },
            # 3) Task with E_TYPE_* and E_PROP_* static failures + E_EVAL_* compiled attempt
            {
                "task_id": "dev_type_trap_03",
                "domain": "bitvec_index_scan",
                "split": "dev",
                "prompt": "Implement bitvec probe",
                "attempts": [
                    {
                        "turn": 0,
                        "passed": False,
                        "error_code": "E_PROP_FORBIDDEN_LOOP",
                        "code": "pub fn h(n: u64) -> i64 { while n > 0 {} 0 }",
                    },
                    {
                        "turn": 1,
                        "passed": False,
                        "error_code": "E_TYPE_MISMATCH",
                        "code": "pub fn h(n: u64) -> i64 { let x: u64 = 1i64; x as i64 }",
                    },
                    {
                        "turn": 2,
                        "passed": False,
                        "error_code": "E_EVAL_WRONG_RETURN",
                        "cases_passed": 4,
                        "code": "pub fn h(n: u64) -> i64 { (n >> 1u64) as i64 }",
                    },
                ],
            },
            # 4) Only static fails (no compiled attempt) -> skipped
            {
                "task_id": "dev_static_only",
                "domain": "fixed_point_dsp",
                "split": "dev",
                "prompt": "Only static",
                "attempts": [
                    {"turn": 0, "passed": False, "error_code": "E_R2N_PARSE", "code": "pub fn z() {}"},
                    {"turn": 1, "passed": False, "error_code": "E_TYPE_BAD", "code": "pub fn z() -> u64 { 0 }"},
                ],
            },
            # 5) Poisoned EVAL / lockbox traces -> fail-closed rejected
            {
                "task_id": "dev_eval_leak",
                "domain": "wire_frame_codec",
                "split": "eval",
                "prompt": "Eval leak prompt",
                "attempts": [
                    {"turn": 0, "passed": False, "error_code": "E_R2N_BAD", "code": "pub fn b1() -> i64 { 0 }"},
                    {"turn": 1, "passed": True, "error_code": "", "code": "pub fn b1() -> i64 { 1 }"},
                ],
            },
            {
                "task_id": "lockbox_leak_01",
                "domain": "wire_frame_codec",
                "split": "dev",
                "prompt": "Lockbox leak prompt",
                "attempts": [
                    {"turn": 0, "passed": False, "error_code": "E_R2N_BAD", "code": "pub fn b2() -> i64 { 0 }"},
                    {"turn": 1, "passed": True, "error_code": "", "code": "pub fn b2() -> i64 { 1 }"},
                ],
            },
        ]

        pairs = v6b.mine_all_task_compiler_trap_pairs(traces, max_pairs=16)
        # Sorted: full pass first (dev_solved_trap_02), then highest cases_passed E_EVAL_ (dev_type_trap_03: 4, dev_unsolved_trap_01: 2)
        self.assertEqual(
            [p["task_id"] for p in pairs],
            ["dev_solved_trap_02", "dev_type_trap_03", "dev_unsolved_trap_01"],
        )
        for p in pairs:
            # All values strictly strings, properly rust-fenced
            for k, v in p.items():
                self.assertIsInstance(k, str)
                self.assertIsInstance(v, str)
            self.assertTrue(p["chosen"].startswith("```rust\n"))
            self.assertTrue(p["chosen"].endswith("\n```"))
            self.assertTrue(p["rejected"].startswith("```rust\n"))
            self.assertTrue(p["rejected"].endswith("\n```"))
            self.assertEqual(p["completion"], p["chosen"])
            self.assertEqual(p["orpo_rejected"], p["rejected"])
            self.assertNotEqual(p["chosen"], p["rejected"])
            self.assertEqual(p["source_type"], "compiler_trap_contrastive")

        # Verify unsolved task mined E_EVAL_* vs E_R2N_* and latest static fail picked for dev_type_trap_03
        by_tid = {p["task_id"]: p for p in pairs}
        self.assertEqual(by_tid["dev_unsolved_trap_01"]["chosen_status"], "E_EVAL_WRONG_RETURN")
        self.assertEqual(by_tid["dev_unsolved_trap_01"]["rejected_error_code"], "E_R2N_UNSUPPORTED_EXPR")
        self.assertEqual(by_tid["dev_type_trap_03"]["rejected_error_code"], "E_TYPE_MISMATCH")

        # Respects max_pairs cap deterministically
        capped = v6b.mine_all_task_compiler_trap_pairs(traces, max_pairs=2)
        self.assertEqual([p["task_id"] for p in capped], ["dev_solved_trap_02", "dev_type_trap_03"])


class TestV6ShadowDonorAdmissionAndRealV58Scan(unittest.TestCase):
    def test_evaluate_shadow_donor_admission_backward_compat_and_v6_clean_zero_loss(self) -> None:
        # Backward compat (default allow_clean_zero_loss_min_wins=None): 3W:0L (p1=0.125) is REJECTED
        ok_default, reason_default = sdp.evaluate_shadow_donor_admission(
            vs_parent_wins=3,
            vs_parent_losses=0,
            vs_parent_p1=0.125,
            anchor_losses=0,
            max_trunc_rate=0.0,
        )
        self.assertFalse(ok_default)
        self.assertEqual(reason_default, "REJECT_P1_THRESHOLD")

        # v6 clean zero-loss admission (allow_clean_zero_loss_min_wins=3): 3W:0L -> ADMITTED!
        ok_v6, reason_v6 = sdp.evaluate_shadow_donor_admission(
            vs_parent_wins=3,
            vs_parent_losses=0,
            vs_parent_p1=0.125,
            anchor_losses=0,
            max_trunc_rate=0.0,
            allow_clean_zero_loss_min_wins=3,
        )
        self.assertTrue(ok_v6)
        self.assertEqual(reason_v6, "ADMIT_SHADOW_DEV_DONOR_CLEAN_ZERO_LOSS")

        # Still strictly rejects 2W:0L, any loss (3W:1L, 5W:1L), anchor loss > 0, trunc > 0.05
        for kwargs, expected_reason in (
            (
                {"vs_parent_wins": 2, "vs_parent_losses": 0, "vs_parent_p1": 0.25, "anchor_losses": 0, "max_trunc_rate": 0.0},
                "REJECT_P1_THRESHOLD",
            ),
            (
                {"vs_parent_wins": 3, "vs_parent_losses": 1, "vs_parent_p1": 0.3125, "anchor_losses": 0, "max_trunc_rate": 0.0},
                "REJECT_P1_THRESHOLD",
            ),
            (
                {"vs_parent_wins": 5, "vs_parent_losses": 1, "vs_parent_p1": 0.109375, "anchor_losses": 0, "max_trunc_rate": 0.0},
                "REJECT_P1_THRESHOLD",
            ),
            (
                {"vs_parent_wins": 3, "vs_parent_losses": 0, "vs_parent_p1": 0.125, "anchor_losses": 1, "max_trunc_rate": 0.0},
                "REJECT_ANCHOR_LOSS",
            ),
            (
                {"vs_parent_wins": 3, "vs_parent_losses": 0, "vs_parent_p1": 0.125, "anchor_losses": 0, "max_trunc_rate": 0.06},
                "REJECT_TRUNCATION_CAP",
            ),
        ):
            ok_bad, reason_bad = sdp.evaluate_shadow_donor_admission(
                **kwargs,
                allow_clean_zero_loss_min_wins=3,
            )
            self.assertFalse(ok_bad, f"Expected reject for {kwargs}")
            self.assertEqual(reason_bad, expected_reason)

        # Standard p1 < 0.10 path still returns classic ADMIT_SHADOW_DEV_DONOR
        ok_std, reason_std = sdp.evaluate_shadow_donor_admission(
            vs_parent_wins=4,
            vs_parent_losses=0,
            vs_parent_p1=0.0625,
            anchor_losses=0,
            max_trunc_rate=0.0,
            allow_clean_zero_loss_min_wins=3,
        )
        self.assertTrue(ok_std)
        self.assertEqual(reason_std, "ADMIT_SHADOW_DEV_DONOR")

    def test_real_v58_read_only_bank_domain_weights_and_ep56_clean_donor(self) -> None:
        v58_root = REPO_ROOT / "data" / "evidence" / "open_ended_rsi_v58"
        if not v58_root.is_dir():
            self.skipTest("real open_ended_rsi_v58 evidence root not present on disk")

        # 1) Real DEV-only domain weights
        w1 = v6f.compute_dev_domain_weights(
            v58_root,
            allowed_domains=DOMAINS,
            lookback_epochs=8,
            min_weight=0.6,
            max_weight=2.0,
        )
        w2 = v6f.compute_dev_domain_weights(
            v58_root,
            allowed_domains=DOMAINS,
            lookback_epochs=8,
            min_weight=0.6,
            max_weight=2.0,
        )
        self.assertEqual(w1, w2)
        self.assertEqual(set(w1.keys()), set(DOMAINS))
        for val in w1.values():
            self.assertGreaterEqual(val, 0.6)
            self.assertLessEqual(val, 2.0)
        self.assertAlmostEqual(sum(w1.values()) / len(w1), 1.0, places=3)
        # Verify non-trivial differentiation (not flat 1.0)
        self.assertGreater(max(w1.values()) - min(w1.values()), 0.25)

        # 2) Real DEV-only verified skill bank
        bank = v6b.build_verified_dev_skill_bank(
            v58_root,
            max_epochs_back=12,
            max_total_rows=200,
        )
        self.assertGreater(len(bank), 10)
        seen_tids: set[str] = set()
        seen_comp_shas: set[str] = set()
        for row in bank:
            self.assertEqual(row["modality"], "noble_v3")
            self.assertEqual(row["source_type"], "prior_dev_learner_continued")
            self.assertTrue(row["prompt"])
            self.assertTrue(row["completion"])
            tid_low = row["task_id"].lower()
            self.assertNotIn("lockbox", tid_low)
            self.assertNotIn("heldout", tid_low)
            self.assertNotIn("anchor", tid_low)
            self.assertNotIn("eval", tid_low)
            self.assertNotIn(row["task_id"], seen_tids)
            self.assertNotIn(row["completion_sha256"], seen_comp_shas)
            seen_tids.add(row["task_id"])
            seen_comp_shas.add(row["completion_sha256"])

        # 3) Real historical shadow donor scan: default excludes ep56 3W:0L, v6=3 admits g3_epoch_047_g3_s8!
        entries_default, _sum_default = sdp.scan_historical_shadow_donors(v58_root, max_epoch_num=57)
        entries_v6, sum_v6 = sdp.scan_historical_shadow_donors(
            v58_root,
            max_epoch_num=57,
            allow_clean_zero_loss_min_wins=3,
        )
        default_names = {e.adapter_name for e in entries_default}
        v6_names = {e.adapter_name for e in entries_v6}
        self.assertNotIn("g3_epoch_047_g3_s8", default_names)
        self.assertIn("g3_epoch_047_g3_s8", v6_names)
        self.assertTrue(default_names.issubset(v6_names))

        ep56_entry = next(e for e in entries_v6 if e.adapter_name == "g3_epoch_047_g3_s8")
        self.assertEqual(ep56_entry.source_epoch, "meta_epoch_056")
        self.assertEqual(ep56_entry.vs_parent_wins, 3)
        self.assertEqual(ep56_entry.vs_parent_losses, 0)
        self.assertEqual(ep56_entry.anchor_losses, 0)
        self.assertEqual(ep56_entry.domain, "graph_queue_sched")
        self.assertNotIn(str(Path.home()), json.dumps(sum_v6))


if __name__ == "__main__":
    unittest.main()

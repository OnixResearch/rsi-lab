"""Unit tests for `100x RSI v4 (Shift-Left Edition)` pure-FCIS Frontier & Search helpers.

Covers Tracks V1, V2, and V4 in `tools/nemotron-rsi/shift_left_verifier.py`:
  - V1: `should_stop_propose_loop` + `resolve_target_noble_verified`
  - V2: `evaluate_post_triage_goldilocks_gate`
  - V4: `triage_turn0_cache_key`, `build_triage_turn0_cache`, `lookup_triage_turn0_hit`
  - V4: `resolve_search_endpoints`
  - V4: `resolve_meta_repair_min_gen`
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import sys
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "nemotron-rsi"))

import shift_left_verifier as slv  # noqa: E402


class V1PureNobleProposeEarlyStopTests(unittest.TestCase):
    def test_v4_refuses_early_stop_when_python_rows_dominate(self) -> None:
        # 14 Python families + 4 Noble families = 18 total >= target_total (12),
        # but only 4 Noble < target_noble (12).
        rows = (
            [{"task_id": f"py_{i}", "modality": "python_algo_verified"} for i in range(14)]
            + [{"task_id": f"nb_{i}", "modality": "noble_v3"} for i in range(4)]
        )
        # Under v4, multidomain MUST NOT stop early when Python rows push total >= target_total.
        self.assertFalse(
            slv.should_stop_propose_loop(
                rows,
                target_noble=12,
                target_total=12,
                multidomain=True,
                v4_enabled=True,
            )
        )
        # Exact legacy parity when v4_enabled=False and multidomain=True: stops because total >= 12.
        self.assertTrue(
            slv.should_stop_propose_loop(
                rows,
                target_noble=12,
                target_total=12,
                multidomain=True,
                v4_enabled=False,
            )
        )

    def test_v4_stops_once_pure_noble_reaches_target_including_default_modality(self) -> None:
        # 11 explicit noble_v3 + 1 missing modality (defaults to noble_v3) + 8 Python = 12 Noble.
        rows = (
            [{"task_id": f"py_{i}", "modality": "python_algo_verified"} for i in range(8)]
            + [{"task_id": f"nb_{i}", "modality": "noble_v3"} for i in range(11)]
            + [{"task_id": "nb_default_mod"}]
        )
        self.assertTrue(
            slv.should_stop_propose_loop(
                rows,
                target_noble=12,
                target_total=25,
                multidomain=True,
                v4_enabled=True,
            )
        )
        # Non-multidomain also requires pure-Noble count >= target_noble even with v4_enabled=False.
        short_rows = (
            [{"task_id": f"py_{i}", "modality": "python_algo_verified"} for i in range(10)]
            + [{"task_id": f"nb_{i}", "modality": "noble_v3"} for i in range(5)]
        )
        self.assertFalse(
            slv.should_stop_propose_loop(
                short_rows,
                target_noble=12,
                target_total=12,
                multidomain=False,
                v4_enabled=False,
            )
        )

    def test_resolve_target_noble_verified_clamping_and_env(self) -> None:
        self.assertEqual(slv.resolve_target_noble_verified(v4_enabled=True, env_val=""), 12)
        self.assertEqual(slv.resolve_target_noble_verified(v4_enabled=False, env_val="", default_legacy=8), 8)
        self.assertEqual(slv.resolve_target_noble_verified(v4_enabled=True, env_val="16"), 16)
        self.assertEqual(slv.resolve_target_noble_verified(v4_enabled=True, env_val="1"), 3)
        self.assertEqual(slv.resolve_target_noble_verified(v4_enabled=True, env_val="-10"), 3)
        self.assertEqual(slv.resolve_target_noble_verified(v4_enabled=True, env_val="99"), 24)
        self.assertEqual(slv.resolve_target_noble_verified(v4_enabled=True, env_val="not_a_num"), 12)
        self.assertEqual(slv.resolve_target_noble_verified(v4_enabled=False, env_val="bad", default_legacy=9), 9)
        self.assertEqual(slv.resolve_target_noble_verified(v4_enabled=False, env_val="", default_legacy=100), 24)

        with mock.patch.dict(os.environ, {"RSI_TARGET_NOBLE_VERIFIED": "18"}, clear=False):
            self.assertEqual(slv.resolve_target_noble_verified(v4_enabled=True), 18)
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("RSI_TARGET_NOBLE_VERIFIED", None)
            self.assertEqual(slv.resolve_target_noble_verified(v4_enabled=True), 12)


class V2PostTriageDeadFrontierGateTests(unittest.TestCase):
    def test_ep52_dead_frontier_triggers_stop_dev_dead_frontier(self) -> None:
        ep52_summary = {
            "enabled": True,
            "pre_expansion_triage": True,
            "probed_families": 4,
            "goldilocks_hits_count": 0,
            "probes": [
                {"probe_index": 0, "family_id": "ep52_f0", "probe_total": 2, "turn0_hits": 0, "compile_ok_count": 0},
                {"probe_index": 1, "family_id": "ep52_f1", "probe_total": 2, "turn0_hits": 0, "compile_ok_count": 1},
                {"probe_index": 2, "family_id": "ep52_f2", "probe_total": 2, "turn0_hits": 0, "compile_ok_count": 0},
                {"probe_index": 3, "family_id": "ep52_f3", "probe_total": 2, "turn0_hits": 0, "compile_ok_count": 0},
            ],
        }
        decision, info = slv.evaluate_post_triage_goldilocks_gate(ep52_summary)
        self.assertEqual(decision, "STOP_DEV_DEAD_FRONTIER")
        self.assertEqual(info["reason"], "zero_goldilocks_and_low_compile")
        self.assertEqual(info["goldilocks_hits_count"], 0)
        self.assertEqual(info["total_compile_ok"], 1)
        self.assertEqual(info["probed_families"], 4)

    def test_ep51_viable_frontier_triggers_run_search(self) -> None:
        ep51_gold_summary = {
            "enabled": True,
            "pre_expansion_triage": True,
            "probed_families": 6,
            "goldilocks_hits_count": 2,
            "probes": [
                {"probe_index": 0, "family_id": "ep51_f0", "probe_total": 2, "turn0_hits": 1, "compile_ok_count": 1},
                {"probe_index": 1, "family_id": "ep51_f1", "probe_total": 2, "turn0_hits": 1, "compile_ok_count": 2},
                {"probe_index": 2, "family_id": "ep51_f2", "probe_total": 2, "turn0_hits": 0, "compile_ok_count": 0},
            ],
        }
        decision, info = slv.evaluate_post_triage_goldilocks_gate(ep51_gold_summary)
        self.assertEqual(decision, "RUN_SEARCH")
        self.assertEqual(info["goldilocks_hits_count"], 2)
        self.assertEqual(info["total_compile_ok"], 3)

        # Zero Goldilocks hits, but total_compile_ok >= 2 still clears the gate for repair search!
        compile_viable_summary = {
            "enabled": True,
            "goldilocks_hits_count": 0,
            "probes": [
                {"probe_index": 0, "family_id": "c0", "probe_total": 2, "turn0_hits": 0, "compile_ok_count": 1},
                {"probe_index": 1, "family_id": "c1", "probe_total": 2, "turn0_hits": 0, "compile_ok_count": 1},
            ],
        }
        decision2, info2 = slv.evaluate_post_triage_goldilocks_gate(compile_viable_summary)
        self.assertEqual(decision2, "RUN_SEARCH")
        self.assertEqual(info2["reason"], "compile_ok_viable")
        self.assertEqual(info2["total_compile_ok"], 2)

    def test_gate_bypass_when_disabled_none_or_allow_dead_search(self) -> None:
        dead_summary = {
            "enabled": True,
            "goldilocks_hits_count": 0,
            "probes": [{"probe_index": 0, "compile_ok_count": 0}],
        }
        dec_bypass, info_bypass = slv.evaluate_post_triage_goldilocks_gate(
            dead_summary,
            allow_dead_search=True,
        )
        self.assertEqual(dec_bypass, "RUN_SEARCH")
        self.assertEqual(info_bypass["reason"], "gate_bypassed_or_disabled")

        dec_none, info_none = slv.evaluate_post_triage_goldilocks_gate(None)
        self.assertEqual(dec_none, "RUN_SEARCH")
        self.assertEqual(info_none["reason"], "gate_bypassed_or_disabled")

        dec_off, info_off = slv.evaluate_post_triage_goldilocks_gate(
            {"enabled": False, "goldilocks_hits_count": 0, "probes": []},
        )
        self.assertEqual(dec_off, "RUN_SEARCH")
        self.assertEqual(info_off["reason"], "gate_bypassed_or_disabled")


class V4TriageTurn0CacheTests(unittest.TestCase):
    def test_exact_match_hit_and_causal_refusal_on_g2_adapter_seed_prompt_temp(self) -> None:
        prompt = "Implement `pub fn ct_fold(a: u64, b: u64) -> i64` in Noble Rust subset."
        base_model = "nemotron-3-nano-30b-base"
        g2_adapter = "skill_slot_03_g2"
        dev_tid = "sp_ep053_002_ct_fold_v00"

        records = [
            {
                "task_id": dev_tid,
                "model_name": base_model,
                "prompt_text": prompt,
                "seed": 20286501,
                "temperature": 0.0,
                "ok0": False,
                "err0": "E_EVAL_WRONG_RETURN:case 0",
                "raw_text": "```rust\npub fn ct_fold(a: u64, b: u64) -> i64 { return 0; }\n```",
            }
        ]
        cache = slv.build_triage_turn0_cache(records)
        self.assertEqual(len(cache), 1)

        expected_key = slv.triage_turn0_cache_key(
            task_id=dev_tid,
            model_name=base_model,
            prompt_text=prompt,
            seed=20286501,
            temperature=0.0,
        )
        self.assertIn(expected_key, cache)
        expected_prompt_sha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()

        # Exact match on base_model_id (e.g., frozen_G0 or base fallback) -> HIT!
        hit = slv.lookup_triage_turn0_hit(
            cache,
            task_id=dev_tid,
            model_name=base_model,
            prompt_text=prompt,
            seed=20286501,
            temperature=0.0,
        )
        self.assertIsNotNone(hit)
        assert hit is not None
        self.assertFalse(hit["ok0"])
        self.assertEqual(hit["err0"], "E_EVAL_WRONG_RETURN:case 0")
        self.assertEqual(hit["model_name"], base_model)
        self.assertEqual(hit["task_id"], dev_tid)
        self.assertEqual(hit["seed"], 20286501)
        self.assertEqual(hit["prompt_sha256"], expected_prompt_sha)
        self.assertIn("ct_fold", hit["raw_text"])

        # G2-routed G_next arm MUST NEVER hit a G0_raw cached triage record!
        self.assertIsNone(
            slv.lookup_triage_turn0_hit(
                cache,
                task_id=dev_tid,
                model_name=g2_adapter,
                prompt_text=prompt,
                seed=20286501,
                temperature=0.0,
            )
        )
        # Seed mismatch -> MISS
        self.assertIsNone(
            slv.lookup_triage_turn0_hit(
                cache,
                task_id=dev_tid,
                model_name=base_model,
                prompt_text=prompt,
                seed=20286502,
                temperature=0.0,
            )
        )
        # Prompt mismatch -> MISS
        self.assertIsNone(
            slv.lookup_triage_turn0_hit(
                cache,
                task_id=dev_tid,
                model_name=base_model,
                prompt_text=prompt + " ",
                seed=20286501,
                temperature=0.0,
            )
        )
        # Non-zero temperature -> MISS
        self.assertIsNone(
            slv.lookup_triage_turn0_hit(
                cache,
                task_id=dev_tid,
                model_name=base_model,
                prompt_text=prompt,
                seed=20286501,
                temperature=0.25,
            )
        )

    def test_cache_fails_closed_on_eval_val_lockbox_anchor_ids_without_false_positives(self) -> None:
        prompt = "Implement `pub fn interval_clamp(x: i64) -> i64`."
        base_model = "nemotron-3-nano-30b-base"
        forbidden_ids = [
            "eval_tier1_16_00",
            "frontier_eval_003",
            "sp_ep053_val_001",
            "val0_noble_task",
            "lockbox_ep53_000",
            "myLockboxSample",
            "anchor_gen1_tier1_02",
            "held_out_noble_01",
        ]
        # Benign DEV task IDs containing "val" inside words ("interval", "validate") MUST be allowed!
        benign_dev_ids = [
            "sp_ep053_001_interval_clamp_v00",
            "sp_ep053_002_validate_frame_v01",
        ]
        records = [
            {
                "task_id": tid,
                "model_name": base_model,
                "prompt_text": prompt,
                "seed": 100 + i,
                "temperature": 0.0,
                "ok0": True,
                "err0": "OK",
                "raw_text": "pub fn f() {}",
            }
            for i, tid in enumerate(forbidden_ids + benign_dev_ids)
        ]
        # Also test explicit non-DEV `split` field and non-zero temperature rejection during build.
        records.append(
            {
                "task_id": "sp_ep053_009_clean_id_v00",
                "split": "eval",
                "model_name": base_model,
                "prompt_text": prompt,
                "seed": 999,
                "temperature": 0.0,
                "ok0": True,
                "err0": "OK",
                "raw_text": "pub fn f() {}",
            }
        )
        records.append(
            {
                "task_id": "sp_ep053_010_clean_id_v00",
                "model_name": base_model,
                "prompt_text": prompt,
                "seed": 1000,
                "temperature": 0.65,
                "ok0": True,
                "err0": "OK",
                "raw_text": "pub fn f() {}",
            }
        )

        cache = slv.build_triage_turn0_cache(records)
        self.assertEqual(len(cache), len(benign_dev_ids))

        for i, tid in enumerate(forbidden_ids):
            self.assertIsNone(
                slv.lookup_triage_turn0_hit(
                    cache,
                    task_id=tid,
                    model_name=base_model,
                    prompt_text=prompt,
                    seed=100 + i,
                    temperature=0.0,
                )
            )
            # Even if someone manually poisons the cache dict with a forbidden task_id, lookup MUST refuse!
            poison_key = slv.triage_turn0_cache_key(
                task_id=tid,
                model_name=base_model,
                prompt_text=prompt,
                seed=100 + i,
                temperature=0.0,
            )
            poisoned_cache = {
                poison_key: {
                    "ok0": True,
                    "err0": "OK",
                    "raw_text": "poison",
                    "model_name": base_model,
                    "task_id": tid,
                    "seed": 100 + i,
                    "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                }
            }
            self.assertIsNone(
                slv.lookup_triage_turn0_hit(
                    poisoned_cache,
                    task_id=tid,
                    model_name=base_model,
                    prompt_text=prompt,
                    seed=100 + i,
                    temperature=0.0,
                )
            )

        offset = len(forbidden_ids)
        for j, tid in enumerate(benign_dev_ids):
            hit = slv.lookup_triage_turn0_hit(
                cache,
                task_id=tid,
                model_name=base_model,
                prompt_text=prompt,
                seed=100 + offset + j,
                temperature=0.0,
            )
            self.assertIsNotNone(hit, msg=f"Benign DEV task_id {tid} should not be false-positived")


class V4DualSparkEndpointsAndMetaRepairGenTests(unittest.TestCase):
    def test_resolve_search_endpoints_config_env_fallback_and_dedup(self) -> None:
        # 1. Uses run_config peer_endpoint when peer_host is present.
        eps = slv.resolve_search_endpoints(
            "http://gb10-node-1:8000",
            {"peer_host": "gb10-node-3", "peer_endpoint": "http://gb10-node-3:8000"},
            env_peer_endpoint="http://gb10-node-2:8000",
        )
        self.assertEqual(eps, ["http://gb10-node-1:8000", "http://gb10-node-3:8000"])

        # 2. Falls back to env_peer_endpoint when run_config lacks peer_host.
        eps_fallback = slv.resolve_search_endpoints(
            "http://gb10-node-1:8000",
            {"peer_endpoint": "http://gb10-node-3:8000"},
            env_peer_endpoint="http://gb10-node-2:8000",
        )
        self.assertEqual(eps_fallback, ["http://gb10-node-1:8000", "http://gb10-node-2:8000"])

        # 3. Falls back to os.environ["RSI_PEER_ENDPOINT"] when env_peer_endpoint is None.
        with mock.patch.dict(os.environ, {"RSI_PEER_ENDPOINT": "http://gb10-node-3:8000"}, clear=False):
            eps_env = slv.resolve_search_endpoints("http://gb10-node-1:8000", {})
            self.assertEqual(eps_env, ["http://gb10-node-1:8000", "http://gb10-node-3:8000"])

        # 4. Deduplicates identical primary/peer (including trailing slash differences).
        eps_dedup = slv.resolve_search_endpoints(
            "http://gb10-node-1:8000",
            {"peer_host": "gb10-node-1", "peer_endpoint": "http://gb10-node-1:8000/"},
            env_peer_endpoint="http://gb10-node-1:8000",
        )
        self.assertEqual(eps_dedup, ["http://gb10-node-1:8000"])

        # 5. If run_config peer duplicates primary, falls back to distinct env_peer_endpoint!
        eps_dup_fallback = slv.resolve_search_endpoints(
            "http://gb10-node-1:8000",
            {"peer_host": "gb10-node-1", "peer_endpoint": "http://gb10-node-1:8000"},
            env_peer_endpoint="http://gb10-node-3:8000",
        )
        self.assertEqual(eps_dup_fallback, ["http://gb10-node-1:8000", "http://gb10-node-3:8000"])

    def test_resolve_meta_repair_min_gen_v4_vs_legacy_and_overrides(self) -> None:
        # V4 activates undefeated M_3 symmetrically (min_gen == 3); v1/v2/v3 keep exact parity (4).
        self.assertEqual(slv.resolve_meta_repair_min_gen(v4_enabled=True, env_val=""), 3)
        self.assertEqual(slv.resolve_meta_repair_min_gen(v4_enabled=False, env_val=""), 4)

        # Valid positive int override wins in both modes.
        self.assertEqual(slv.resolve_meta_repair_min_gen(v4_enabled=True, env_val="5"), 5)
        self.assertEqual(slv.resolve_meta_repair_min_gen(v4_enabled=False, env_val="2"), 2)

        # Zero, negative, or non-integer env_val falls back cleanly.
        self.assertEqual(slv.resolve_meta_repair_min_gen(v4_enabled=True, env_val="0"), 3)
        self.assertEqual(slv.resolve_meta_repair_min_gen(v4_enabled=True, env_val="-3"), 3)
        self.assertEqual(slv.resolve_meta_repair_min_gen(v4_enabled=False, env_val="invalid"), 4)

        # Reads RSI_META_REPAIR_MIN_GEN when env_val is None.
        with mock.patch.dict(os.environ, {"RSI_META_REPAIR_MIN_GEN": "6"}, clear=False):
            self.assertEqual(slv.resolve_meta_repair_min_gen(v4_enabled=True), 6)
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("RSI_META_REPAIR_MIN_GEN", None)
            self.assertEqual(slv.resolve_meta_repair_min_gen(v4_enabled=True), 3)
            self.assertEqual(slv.resolve_meta_repair_min_gen(v4_enabled=False), 4)


if __name__ == "__main__":
    unittest.main()

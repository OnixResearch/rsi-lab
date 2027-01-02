"""Unit tests for 100x RSI v3 (Shift-Left Edition): Shadow Donor Pool, In-VRAM Probe & Weight Surgery."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

try:
    import numpy as np
except ImportError:  # pragma: no cover - bare host python without numpy
    np = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "tools" / "nemotron-rsi"))

import compositional_skill_lib as csl
from logit_margin_probe import LogitProbeSummary, ProbeVerdict
if np is not None:
    import lora_weight_surgery as lws
else:
    lws = None  # type: ignore[assignment]
import routed_skill_router as rsr
import routed_skill_trainer as rst
import shadow_donor_pool as sdp


def _make_donor(
    name: str,
    *,
    epoch: str = "meta_epoch_046",
    domain: str = "wire_frame_codec",
    feats: tuple[str, ...] = ("stride_unpack", "wal_checksum"),
    wins: int = 6,
    losses: int = 1,
    p1: float = 0.0625,
    anchors: int = 0,
) -> sdp.ShadowDonorEntry:
    return sdp.ShadowDonorEntry(
        adapter_name=name,
        remote_path=f"/rem/shadow/{epoch}/{name}",
        source_epoch=epoch,
        domain=domain,
        vs_parent_wins=wins,
        vs_parent_losses=losses,
        vs_parent_p1=p1,
        anchor_losses=anchors,
        weights_sha256="a" * 64,
        structural_features=feats,
    )


def _fake_probe_summary(
    verdict: ProbeVerdict,
    mean_delta: float,
    *,
    improved: int = 4,
    antipattern_inflations: int = 0,
) -> LogitProbeSummary:
    return LogitProbeSummary(
        verdict=verdict,
        pair_count=6,
        mean_parent_margin=0.1,
        mean_child_margin=0.1 + mean_delta,
        mean_delta_margin=mean_delta,
        improved_pairs=improved,
        antipattern_inflations=antipattern_inflations,
        items=(),
    )


class TestShiftLeftV3ShadowDonorPool(unittest.TestCase):
    def test_shadow_donor_admission_rules(self) -> None:
        ok, reason = sdp.evaluate_shadow_donor_admission(
            vs_parent_wins=6,
            vs_parent_losses=1,
            vs_parent_p1=0.0625,
            anchor_losses=0,
            max_trunc_rate=0.04,
        )
        self.assertTrue(ok)
        self.assertEqual(reason, "ADMIT_SHADOW_DEV_DONOR")

        # Boundary: exact 0.05 truncation rate allowed, > 0.05 rejected
        ok_edge, _ = sdp.evaluate_shadow_donor_admission(
            vs_parent_wins=4,
            vs_parent_losses=0,
            vs_parent_p1=0.099,
            anchor_losses=0,
            max_trunc_rate=0.05,
        )
        self.assertTrue(ok_edge)

        # Reject anchor loss
        ok_anc, r_anc = sdp.evaluate_shadow_donor_admission(
            vs_parent_wins=8,
            vs_parent_losses=0,
            vs_parent_p1=0.01,
            anchor_losses=1,
            max_trunc_rate=0.0,
        )
        self.assertFalse(ok_anc)
        self.assertEqual(r_anc, "REJECT_ANCHOR_LOSS")

        # Reject truncation > 0.05
        ok_tr, r_tr = sdp.evaluate_shadow_donor_admission(
            vs_parent_wins=8,
            vs_parent_losses=0,
            vs_parent_p1=0.01,
            anchor_losses=0,
            max_trunc_rate=0.06,
        )
        self.assertFalse(ok_tr)
        self.assertEqual(r_tr, "REJECT_TRUNCATION_CAP")

        # Reject non-positive paired delta
        ok_tie, r_tie = sdp.evaluate_shadow_donor_admission(
            vs_parent_wins=3,
            vs_parent_losses=3,
            vs_parent_p1=0.05,
            anchor_losses=0,
            max_trunc_rate=0.0,
        )
        self.assertFalse(ok_tie)
        self.assertEqual(r_tie, "REJECT_NON_POSITIVE_PAIR_DELTA")

        # Reject p1 >= 0.10
        ok_p1, r_p1 = sdp.evaluate_shadow_donor_admission(
            vs_parent_wins=5,
            vs_parent_losses=1,
            vs_parent_p1=0.10,
            anchor_losses=0,
            max_trunc_rate=0.0,
        )
        self.assertFalse(ok_p1)
        self.assertEqual(r_p1, "REJECT_P1_THRESHOLD")

    def test_shadow_donor_pool_atomic_save_load_cap_and_forbidden_names(self) -> None:
        with tempfile.TemporaryDirectory(prefix="shadow-donor-") as td:
            pool_path = Path(td) / "shadow_donor_pool.json"
            self.assertEqual(sdp.load_shadow_donor_pool(pool_path), [])

            # Save 15 distinct entries -> capped to 12 newest distinct adapters
            entries = [_make_donor(f"g3_ep{30 + i}_c0", epoch=f"meta_epoch_{30 + i:03d}") for i in range(15)]
            sdp.save_shadow_donor_pool(pool_path, entries)
            loaded = sdp.load_shadow_donor_pool(pool_path)
            self.assertEqual(len(loaded), 12)
            self.assertEqual([e.adapter_name for e in loaded], [f"g3_ep{33 + i}_c0" for i in range(12)])
            raw_doc = json.loads(pool_path.read_text(encoding="utf-8"))
            self.assertTrue(raw_doc["read_only_warmstart_only"])
            self.assertTrue(raw_doc["never_mutates_champion_generation"])

            # Fail-closed refuse placebo and lockbox names on save
            for bad_name in ("g3_placebo_c0", "LOCKBOX_specialist_1", "ep49_Placebo_shuf"):
                with self.assertRaises(sdp.ShadowDonorPoolError) as ctx:
                    sdp.save_shadow_donor_pool(pool_path, [_make_donor(bad_name)])
                self.assertEqual(ctx.exception.code, "E_SHADOW_DONOR_FORBIDDEN_NAME")

            # Fail-closed refuse tampered JSON containing lockbox/placebo on load
            bad_path = Path(td) / "tampered_pool.json"
            bad_path.write_text(
                json.dumps({"entries": [_make_donor("g3_ep46_c0").to_dict() | {"adapter_name": "lockbox_leak"}]}),
                encoding="utf-8",
            )
            with self.assertRaises(sdp.ShadowDonorPoolError) as ctx:
                sdp.load_shadow_donor_pool(bad_path)
            self.assertEqual(ctx.exception.code, "E_SHADOW_DONOR_FORBIDDEN_NAME")

    def test_virtual_slot_warmstart_blending_activates_hierarchical_blend_and_diagnostics(self) -> None:
        # Base v58 router has only slot 0 (`g1_c1`: ct_branchless_mask + wrapping_mul_fold) and
        # slot 1 (`g2_c1`: bitvec_probe). A new ep46 shadow donor learned `stride_unpack + wal_checksum`.
        base_router = rsr.UnsupervisedSkillRouter(
            k=2,
            idf={"alpha": 2.0, "beta": 2.0, "gamma": 2.0, "delta": 2.0},
            centroids=[{"alpha": 1.0}, {"beta": 1.0}],
            threshold_tau=0.25,
            adapter_names={0: "g1_c1", 1: "g2_c1"},
        )
        base_avail = {"g1_c1": "/rem/v58/g1_c1", "g2_c1": "/rem/v58/g2_c1"}
        base_parent_names = {0: "g1_c1", 1: "g2_c1"}
        base_slot_feats = {
            0: frozenset({"ct_branchless_mask", "wrapping_mul_fold"}),
            1: frozenset({"bitvec_probe"}),
        }
        donors = [
            _make_donor(
                "ep46_wire_wal_s0",
                epoch="meta_epoch_046",
                domain="wire_frame_codec",
                feats=("stride_unpack", "wal_checksum"),
            ),
            _make_donor(
                "ep49_dsp_s0",
                epoch="meta_epoch_049",
                domain="fixed_point_dsp",
                feats=("saturating_clamp",),
            ),
        ]

        merged_avail, donor_parent_names, merged_feats, ext_prior_k = sdp.merge_donor_candidates_for_warmstart(
            base_avail,
            base_slot_feats,
            donors,
            prior_k=2,
            base_parent_adapter_names=base_parent_names,
        )
        self.assertEqual(ext_prior_k, 4)
        self.assertEqual(donor_parent_names[2], "ep46_wire_wal_s0")
        self.assertEqual(donor_parent_names[3], "ep49_dsp_s0")
        self.assertIn("ep46_wire_wal_s0", merged_avail)
        self.assertEqual(merged_feats[2], frozenset({"stride_unpack", "wal_checksum"}))

        ext_router = sdp.DonorExtendedRouter(
            base_router,
            donors,
            prior_k=2,
            skip_adapter_names=frozenset(base_avail.keys()),
        )
        comp_prompt = (
            "for i in 0u64..len unpack stride frame record with @ct branchless wrapping_sub(eq_bit) "
            "and wrapping_mul rolling wal checksum"
        )
        rows = [{"task_id": "t_comp", "prompt": comp_prompt}]

        # Without shadow donors, only `g1_c1` matches -> single_parent (no blend!)
        plan_base = csl.plan_hierarchical_warmstart_blend(
            rows,
            exp_router=base_router,
            prior_k=2,
            parent_adapter_names=base_parent_names,
            avail_map=base_avail,
            raw_prompt_by_tid={"t_comp": comp_prompt},
            min_cos=0.18,
            second_min_cos=0.18,
            max_parents=2,
            use_structural_sim=True,
            prior_slot_features=base_slot_feats,
        )
        self.assertEqual(plan_base.mode, "single_parent")

        # With shadow donor virtual slots merged -> activates 2-parent SVD `hierarchical_blend`!
        plan_merged = csl.plan_hierarchical_warmstart_blend(
            rows,
            exp_router=ext_router,
            prior_k=ext_prior_k,
            parent_adapter_names=donor_parent_names,
            avail_map=merged_avail,
            raw_prompt_by_tid={"t_comp": comp_prompt},
            min_cos=0.18,
            second_min_cos=0.18,
            max_parents=2,
            use_structural_sim=True,
            prior_slot_features=merged_feats,
        )
        self.assertEqual(plan_merged.mode, "hierarchical_blend")
        self.assertEqual(len(plan_merged.parents), 2)
        parent_ads = {p[0] for p in plan_merged.parents}
        self.assertEqual(parent_ads, {"g1_c1", "ep46_wire_wal_s0"})
        self.assertAlmostEqual(sum(p[2] for p in plan_merged.parents), 1.0, places=5)

        # Calibration diagnostics return top-3 ranked parents with exact fields
        ranked = sdp.compute_ranked_parent_cosines(
            rows,
            exp_router=ext_router,
            prior_k=ext_prior_k,
            parent_adapter_names=donor_parent_names,
            avail_map=merged_avail,
            raw_prompt_by_tid={"t_comp": comp_prompt},
            use_structural_sim=True,
            prior_slot_features=merged_feats,
            top_k=3,
        )
        self.assertEqual(len(ranked), 3)
        for item in ranked:
            self.assertEqual(set(item.keys()), {"adapter", "score", "lexical_cos", "structural_jaccard"})
        self.assertEqual({ranked[0]["adapter"], ranked[1]["adapter"]}, {"g1_c1", "ep46_wire_wal_s0"})
        self.assertGreaterEqual(ranked[0]["score"], ranked[1]["score"])
        self.assertGreater(ranked[1]["score"], ranked[2]["score"])


class TestShiftLeftV3TrainerAndSurgery(unittest.TestCase):
    @unittest.skipIf(np is None, "requires numpy (runs in Spark/trainer/nix Python environments)")
    def test_build_weight_surgery_candidates_all_four_finite_exact_shapes_and_rank(self) -> None:
        rng = np.random.default_rng(20261231)
        r, d_in, d_out = 8, 32, 24
        mod = "base_model.model.backbone.layers.26.mixer.q_proj"

        # Construct realistic init and trained LoRA tensors
        init_a = rng.normal(0.0, 0.1, size=(r, d_in))
        init_b = rng.normal(0.0, 0.1, size=(d_out, r))
        # Trained adds a structured update + small tail singular noise
        delta_u, _ = np.linalg.qr(rng.normal(size=(d_out, r)))
        delta_v, _ = np.linalg.qr(rng.normal(size=(d_in, r)))
        s_vals = np.array([2.0, 1.2, 0.6, 0.15, 0.05, 0.02, 0.01, 0.005])
        tr_a = (np.sqrt(s_vals)[:, None] * delta_v.T) + 0.3 * init_a
        tr_b = (delta_u * np.sqrt(s_vals)[None, :]) + 0.3 * init_b

        init_sd = {f"{mod}.lora_A.weight": init_a, f"{mod}.lora_B.weight": init_b}
        trained_sd = {f"{mod}.lora_A.weight": tr_a, f"{mod}.lora_B.weight": tr_b}

        cands = rst.build_weight_surgery_candidates(init_sd, trained_sd)
        names = [name for name, _ in cands]
        self.assertEqual(names, ["raw_trained", "scale_0.75", "ortho_stack_b1.0", "svd_denoise_0.92"])

        cand_map = dict(cands)
        for name, sd in cands:
            a = sd[f"{mod}.lora_A.weight"]
            b = sd[f"{mod}.lora_B.weight"]
            self.assertEqual(a.shape, (r, d_in), msg=f"{name} lora_A shape mismatch")
            self.assertEqual(b.shape, (d_out, r), msg=f"{name} lora_B shape mismatch")
            self.assertTrue(np.all(np.isfinite(a)), msg=f"{name} lora_A non-finite")
            self.assertTrue(np.all(np.isfinite(b)), msg=f"{name} lora_B non-finite")

        # Verify `scale_0.75` projects warm-start delta (0.25 * W_init + 0.75 * W_raw) and scales 0.75 * W_raw on cold-start
        dw_init = init_b @ init_a
        dw_raw = cand_map["raw_trained"][f"{mod}.lora_B.weight"] @ cand_map["raw_trained"][f"{mod}.lora_A.weight"]
        dw_scale = cand_map["scale_0.75"][f"{mod}.lora_B.weight"] @ cand_map["scale_0.75"][f"{mod}.lora_A.weight"]
        u_t, s_t, vt_t = np.linalg.svd(0.25 * dw_init + 0.75 * dw_raw, full_matrices=False)
        np.testing.assert_allclose(dw_scale, (u_t[:, :r] * s_t[:r]) @ vt_t[:r, :], rtol=1e-9, atol=1e-9)
        cands_none = dict(rst.build_weight_surgery_candidates(None, trained_sd))
        np.testing.assert_allclose(
            cands_none["scale_0.75"][f"{mod}.lora_B.weight"] @ cands_none["scale_0.75"][f"{mod}.lora_A.weight"],
            0.75 * dw_raw, rtol=1e-10, atol=1e-10,
        )

        # Verify `svd_denoise_0.92` retains >= 92% of squared spectral energy while denoising tail
        _, s_raw, _ = lws.low_rank_svd(tr_a, tr_b)
        _, s_den, _ = lws.low_rank_svd(
            cand_map["svd_denoise_0.92"][f"{mod}.lora_A.weight"],
            cand_map["svd_denoise_0.92"][f"{mod}.lora_B.weight"],
        )
        energy_ratio = float(np.sum(s_den * s_den)) / float(np.sum(s_raw * s_raw))
        self.assertGreaterEqual(energy_ratio, 0.92)
        self.assertLessEqual(energy_ratio, 1.0 + 1e-9)

        # When init_sd is None or all-zero B, `ortho_stack_b1.0` MUST be omitted (3 candidates)
        zero_init = {f"{mod}.lora_A.weight": init_a, f"{mod}.lora_B.weight": np.zeros_like(init_b)}
        self.assertEqual(
            [n for n, _ in rst.build_weight_surgery_candidates(None, trained_sd)],
            ["raw_trained", "scale_0.75", "svd_denoise_0.92"],
        )
        self.assertEqual(
            [n for n, _ in rst.build_weight_surgery_candidates(zero_init, trained_sd)],
            ["raw_trained", "scale_0.75", "svd_denoise_0.92"],
        )

    def test_select_best_weight_surgery_candidate_avoids_poisoned(self) -> None:
        cands = [
            ("raw_trained", _fake_probe_summary(ProbeVerdict.REJECT_POISONED, 0.45, antipattern_inflations=1)),
            ("scale_0.75", _fake_probe_summary(ProbeVerdict.PASS, 0.12, antipattern_inflations=0)),
            ("ortho_stack_b1.0", _fake_probe_summary(ProbeVerdict.PASS, 0.28, antipattern_inflations=0)),
            ("svd_denoise_0.92", _fake_probe_summary(ProbeVerdict.PASS, 0.21, antipattern_inflations=0)),
        ]
        best_name, best_summ, reason = rst.select_best_weight_surgery_candidate(cands)
        self.assertEqual(best_name, "ortho_stack_b1.0")
        self.assertEqual(best_summ.antipattern_inflations, 0)
        self.assertEqual(reason, "selected_highest_margin_non_poisoned")

    def test_build_dev_logit_probe_pairs_caps_at_six_plus_two_antipatterns(self) -> None:
        pos_rows = [
            {
                "task_id": f"dev_t{i}",
                "prompt": f"Implement kernel {i}",
                "completion": f"```rust\npub fn f{i}(x: u64) -> i64 {{ (x & 7u64) as i64 }}\n```",
                "orpo_rejected": f"pub fn f{i}(x: u64) -> i64 {{ (x.wrapping_and(7u64)) as i64 }}",
            }
            for i in range(9)
        ]
        pairs = rst.build_dev_logit_probe_pairs(pos_rows, max_task_pairs=6)
        self.assertEqual(len(pairs), 8)
        task_pairs = [p for p in pairs if not p.is_antipattern]
        anti_pairs = [p for p in pairs if p.is_antipattern]
        self.assertEqual(len(task_pairs), 6)
        self.assertEqual(len(anti_pairs), 2)
        self.assertTrue(task_pairs[0].bad_completion.startswith("```rust\n"))
        self.assertIn("for i in 0u64..n", anti_pairs[0].good_completion)
        self.assertIn("while i < n", anti_pairs[0].bad_completion)
        self.assertIn("a & m", anti_pairs[1].good_completion)
        self.assertIn("a.wrapping_and(m)", anti_pairs[1].bad_completion)

    def test_pre_eval_gate_verdict_and_placebo_isolation(self) -> None:
        poisoned_g = {
            "adapter_name": "g3_s0",
            "skipped": False,
            "placebo_shuffled": False,
            "logit_margin_probe": {"verdict": "PROBE_REJECT_POISONED"},
        }
        weak_g = {
            "adapter_name": "g3_s1",
            "skipped": False,
            "placebo_shuffled": False,
            "logit_margin_probe": {"verdict": "PROBE_WEAK_MARGIN"},
        }
        pass_g = {
            "adapter_name": "g3_s2",
            "skipped": False,
            "placebo_shuffled": False,
            "logit_margin_probe": {"verdict": "PROBE_PASS"},
        }
        placebo_job = {
            "adapter_name": "g3_placebo_s0",
            "skipped": False,
            "placebo_shuffled": True,
            "logit_margin_probe": None,
        }
        frozen_job = {
            "adapter_name": "frozen_g0_s0",
            "skipped": False,
            "placebo_shuffled": False,
            "logit_margin_probe": {"verdict": "PROBE_PASS"},
        }

        # Disabled probe -> ALWAYS PROCEED_EVAL
        self.assertEqual(
            rst.compute_pre_eval_gate_verdict([poisoned_g], enable_logit_margin_probe=False),
            "PROCEED_EVAL",
        )

        # Enabled + ALL non-placebo g* poisoned -> STOP_DEV_POISONED_OR_WEAK
        # (even if placebo or frozen_g0 exists!)
        self.assertEqual(
            rst.compute_pre_eval_gate_verdict(
                [poisoned_g, placebo_job, frozen_job],
                enable_logit_margin_probe=True,
                strict_weak_kill=False,
            ),
            "STOP_DEV_POISONED_OR_WEAK",
        )

        # Enabled + one poisoned + one weak (strict_weak_kill=False) -> PROCEED_EVAL
        self.assertEqual(
            rst.compute_pre_eval_gate_verdict(
                [poisoned_g, weak_g],
                enable_logit_margin_probe=True,
                strict_weak_kill=False,
            ),
            "PROCEED_EVAL",
        )

        # Enabled + one poisoned + one weak (strict_weak_kill=True) -> STOP_DEV_POISONED_OR_WEAK
        self.assertEqual(
            rst.compute_pre_eval_gate_verdict(
                [poisoned_g, weak_g, placebo_job],
                enable_logit_margin_probe=True,
                strict_weak_kill=True,
            ),
            "STOP_DEV_POISONED_OR_WEAK",
        )

        # Enabled + at least one g* passes -> PROCEED_EVAL (even with strict_weak_kill=True)
        self.assertEqual(
            rst.compute_pre_eval_gate_verdict(
                [poisoned_g, pass_g, placebo_job],
                enable_logit_margin_probe=True,
                strict_weak_kill=True,
            ),
            "PROCEED_EVAL",
        )

        # Placebo-only poisoned MUST NOT trigger STOP!
        self.assertEqual(
            rst.compute_pre_eval_gate_verdict(
                [
                    {
                        "adapter_name": "g3_s0",
                        "skipped": False,
                        "placebo_shuffled": True,
                        "logit_margin_probe": {"verdict": "PROBE_REJECT_POISONED"},
                    }
                ],
                enable_logit_margin_probe=True,
                strict_weak_kill=True,
            ),
            "PROCEED_EVAL",
        )

    def test_trainer_capabilities_advertise_v3_features(self) -> None:
        self.assertIn("logit_margin_probe_in_vram", rst.TRAINER_CAPABILITIES)
        self.assertIn("weight_surgery_margin_sweep", rst.TRAINER_CAPABILITIES)

    def test_stage0_b2_b4_w2_fixes_atomic_donors_leak_guards_and_spectral_metrics(self) -> None:
        # B4: full remote_path leak guard rejects `/rem/lockbox/g3_s0`, `/rem/eval/g3_s0`, `/rem/val/g3_s0`
        for bad_path in (
            "/rem/lockbox/g3_s0",
            "/rem/eval/g3_s0",
            "/rem/anchor/g3_s0",
            "/rem/val/g3_s0",
            "/rem/placebo/g3_s0",
        ):
            with self.assertRaises(sdp.ShadowDonorPoolError):
                sdp.validate_donor_remote_path(bad_path, adapter_name="g3_s0")
        # Clean path (including `_val_v00`) passes
        self.assertEqual(
            sdp.validate_donor_remote_path("/rem/open_ended_meta_epoch_051/g3_s0"),
            "/rem/open_ended_meta_epoch_051/g3_s0",
        )

        # B4: build_dev_logit_probe_pairs fails closed on non-DEV split/task_id/data_path
        with self.assertRaises(rst.RoutedSkillTrainError):
            rst.build_dev_logit_probe_pairs(
                [{"task_id": "t0", "split": "eval", "prompt": "p", "completion": "c", "orpo_rejected": "r"}]
            )
        with self.assertRaises(rst.RoutedSkillTrainError):
            rst.build_dev_logit_probe_pairs(
                [{"task_id": "noble_lockbox_01", "prompt": "p", "completion": "c", "orpo_rejected": "r"}]
            )
        with self.assertRaises(rst.RoutedSkillTrainError):
            rst.build_dev_logit_probe_pairs([], data_path="/rem/data/frontier_eval.jsonl")

        # B2: atomic build_warmstart_view_with_donors never misaligns when donor collides with base_avail_map
        class _DummyRouter:
            k = 1
            centroids = [{"bitvec": 1.0}]

            def embed(self, text: str) -> dict[str, float]:
                return {tok: 1.0 for tok in text.lower().split()}

            def raw_scores(self, prompt: str) -> tuple[float, ...]:
                return (0.5,)

        colliding_donor = sdp.ShadowDonorEntry(
            adapter_name="g2_s0",
            remote_path="/rem/ep10/g2_s0",
            source_epoch="meta_epoch_010",
            domain="bitvec",
            vs_parent_wins=5,
            vs_parent_losses=0,
            vs_parent_p1=0.03,
            anchor_losses=0,
            weights_sha256="aa",
            structural_features=("op:xor",),
        )
        fresh_donor = sdp.ShadowDonorEntry(
            adapter_name="g3_ep49_s1",
            remote_path="/rem/ep49/g3_ep49_s1",
            source_epoch="meta_epoch_049",
            domain="crypto",
            vs_parent_wins=6,
            vs_parent_losses=1,
            vs_parent_p1=0.06,
            anchor_losses=0,
            weights_sha256="bb",
            structural_features=("op:rotl",),
        )
        m_avail, m_names, m_feats, ext_k, ext_rtr = sdp.build_warmstart_view_with_donors(
            _DummyRouter(),
            {"g2_s0": "/rem/base/g2_s0"},
            {0: frozenset({"op:and"})},
            [colliding_donor, fresh_donor],
            prior_k=1,
            base_parent_adapter_names={0: "g2_s0"},
        )
        self.assertEqual(ext_k, 2)
        self.assertEqual(ext_rtr.k, 2)
        self.assertEqual(len(ext_rtr.centroids), 2)
        self.assertEqual(m_names[1], "g3_ep49_s1")
        self.assertIn("g3_ep49_s1", m_avail)
        self.assertIn("op:rotl", m_feats[1])
        self.assertGreater(ext_rtr.raw_scores("crypto op:rotl")[1], 0.0)

        # W2: build_weight_surgery_candidates populates spectral diagnostics when metrics_out is given
        rng = np.random.default_rng(77)
        mod = "base_model.model.layers.0.mixer.in_proj"
        init_sd = {
            f"{mod}.lora_A.weight": rng.normal(scale=0.1, size=(4, 16)),
            f"{mod}.lora_B.weight": rng.normal(scale=0.1, size=(12, 4)),
        }
        trained_sd = {
            f"{mod}.lora_A.weight": rng.normal(scale=0.1, size=(4, 16)),
            f"{mod}.lora_B.weight": rng.normal(scale=0.1, size=(12, 4)),
        }
        smetrics: dict[str, dict[str, object]] = {}
        rst.build_weight_surgery_candidates(init_sd, trained_sd, metrics_out=smetrics)
        for cname in ("raw_trained", "scale_0.75", "ortho_stack_b1.0", "svd_denoise_0.92"):
            self.assertIn(cname, smetrics)
            for mk in ("orth_fraction", "rank_energy_retained", "dw_cosine"):
                self.assertTrue(np.isfinite(float(smetrics[cname][mk])))

        # Stage-0 R1: verify run_manifest passes defined `pos_path` (not undefined `data_path`) to build_dev_logit_probe_pairs
        import inspect

        rm_src = inspect.getsource(rst._ResidentTrainerSession.run_manifest)
        self.assertIn("data_path=pos_path", rm_src)
        self.assertNotIn("data_path=data_path", rm_src)


if __name__ == "__main__":
    unittest.main()

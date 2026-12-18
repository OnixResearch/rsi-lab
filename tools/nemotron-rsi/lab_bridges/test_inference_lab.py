#!/usr/bin/env python3
"""Unit & live integration tests for `lab_bridges/inference_lab_bridge.py` (`OnixResearch/inference-lab`).

Verifies:
1. Default `inference-lab nemotron-ssm-rsi` bounded contract harness:
   - Two-run byte-identical output determinism,
   - Independent Python-side SHA-256 `manifest.json` verification & tamper detection,
   - Zero host-local path leakage in published artifacts,
   - All 10 executable negative controls fail closed.
2. Live deterministic batch-jitter audit (`1, 4, 8`):
   - Clean deterministic parity passes with `recommended_max_concurrency == 8`,
   - Exact Spark vLLM `r32` Solo 8x regression (`14/24` at B1 -> `9/24` at B8) fails
     closed with exit code `3`, exact `E_JITTER_PASS_RATE_DROP`, caps
     `recommended_max_concurrency == 4`, and raises `InferenceLabGateError` when
     `fail_on_reject=True`.
3. Live `< 10s` delta hot-reload latency benchmark contract:
   - In-process delta swap (`~3.1s`) vs cold reload (`~78s`) passes with `> 20x` speedup
     and retains timed-out trials in `planned_trials`/`failed_trials`,
   - Slow delta swap (`>= 10s`) fails closed with `E_RELOAD_EXCEEDS_10S_TARGET`,
   - Weight digest mismatch and stale incarnation fail closed with exact error codes.
4. Live `Nemotron-Latent-v1` Mamba-2 SSM-state snapshot/inject contract:
   - All 4 arms (`none`, `active_transfer`, `placebo_norm_matched`, `counterfactual_swap`)
     validate cleanly on Nemotron Mamba-2 layers `[44, 46, 48, 50]`,
   - `placebo_norm_matched` preserves L2 norm within `<= 1e-4` while collapsing cosine,
   - Attention layer (`5`) rejected with `E_SSM_NON_MAMBA_LAYER`,
   - Fixed-point counterfactual swap rejected with `E_SSM_COUNTERFACTUAL_FIXED_POINT`,
   - Out-of-bounds gain (`alpha > 1.0`) rejected with `E_SSM_EXCESSIVE_INJECTION_GAIN`.
5. Offline `dry_run=True` mode works without spawning any binary or touching Spark GPUs.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import inference_lab_bridge as ilb  # noqa: E402


def _make_spark_r32_jitter_observations(*, corrupt_b8: bool) -> list[dict[str, object]]:
    obs: list[dict[str, object]] = []
    for i in range(24):
        task_id = f"r32-solo-{i:02d}"
        b1_pass = i < 14
        b4_pass = i < 14
        b8_pass = (i < 9) if corrupt_b8 else b1_pass
        base_hash = hashlib.sha256(f"b1:{task_id}:{b1_pass}".encode("utf-8")).hexdigest()
        b8_hash = (
            base_hash
            if b8_pass == b1_pass
            else hashlib.sha256(f"b8-jitter:{task_id}:{b8_pass}".encode("utf-8")).hexdigest()
        )
        obs.append(
            {
                "task_id": task_id,
                "batch_size": 1,
                "output_sha256": base_hash,
                "passed": b1_pass,
                "max_abs_logit_diff_vs_b1": 0.0,
                "first_divergent_token_idx": None,
            }
        )
        obs.append(
            {
                "task_id": task_id,
                "batch_size": 4,
                "output_sha256": base_hash,
                "passed": b4_pass,
                "max_abs_logit_diff_vs_b1": 0.0015,
                "first_divergent_token_idx": None,
            }
        )
        obs.append(
            {
                "task_id": task_id,
                "batch_size": 8,
                "output_sha256": b8_hash,
                "passed": b8_pass,
                "max_abs_logit_diff_vs_b1": 0.003 if b8_pass == b1_pass else 0.088,
                "first_divergent_token_idx": None if b8_pass == b1_pass else 53,
            }
        )
    return obs


def _make_ssm_snapshot(
    snapshot_id: str,
    episode_id: str,
    layers: tuple[int, ...],
    *,
    filler_tokens: int = 32,
    phase: float = 0.0,
) -> dict[str, object]:
    layer_objs = []
    for layer_idx in layers:
        vals = [
            round(math.sin((i + 1) * 0.37 + layer_idx * 0.13 + phase), 6)
            for i in range(32)
        ]
        layer_objs.append(
            {
                "layer_idx": layer_idx,
                "num_heads": 2,
                "head_dim": 4,
                "state_dim": 4,
                "dtype": "float16",
                "values": vals,
            }
        )
    return {
        "snapshot_id": snapshot_id,
        "episode_id": episode_id,
        "model_digest": "sha256:nemotron-3.5-lightning-30b-a3b-bf16",
        "filler_tokens": filler_tokens,
        "layers": layer_objs,
    }


class TestInferenceLabBridge(unittest.TestCase):
    """End-to-end tests invoking the live compiled `inference-lab` Rust binary."""

    def test_01_default_harness_determinism_manifest_and_zero_host_leaks(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test-ilb-default-") as td:
            out1 = Path(td) / "run-1"
            out2 = Path(td) / "run-2"
            res1 = ilb.run_nemotron_ssm_harness(out_dir=out1, fail_on_reject=True)
            res2 = ilb.run_nemotron_ssm_harness(out_dir=out2, fail_on_reject=True)

            self.assertTrue(res1.ok)
            self.assertEqual(res1.returncode, 0)
            self.assertTrue(res1.complete_marker_exists)
            self.assertTrue(res1.manifest_verified)
            self.assertEqual(res1.execution_class, "bounded_contract_harness")
            self.assertEqual(res1.jitter_pass_verdict, "PASS_DETERMINISTIC")
            self.assertEqual(res1.jitter_spark_r32_verdict, "FAIL_BATCH_JITTER_DIVERGENCE")
            self.assertEqual(res1.hot_reload_verdict, "PASS_UNDER_TARGET")
            self.assertEqual(res1.ssm_valid_arm_count, 6)
            self.assertEqual(res1.negative_controls_total, 15)
            self.assertEqual(res1.negative_controls_rejected, 15)

            for fname in ("inputs.json", "results.json", "summary.md", "manifest.json", "COMPLETE"):
                b1 = (out1 / fname).read_bytes()
                b2 = (out2 / fname).read_bytes()
                self.assertEqual(b1, b2, f"{fname} differed between runs")
                if fname != "COMPLETE":
                    txt = b1.decode("utf-8")
                    for forbidden in ("/home/", "/Users/", "/root/", "/nix/store/"):
                        self.assertNotIn(forbidden, txt)

            # Removing results.json from manifest.json MUST fail closed!
            m_data = json.loads((out1 / "manifest.json").read_text(encoding="utf-8"))
            m_data["files"] = [e for e in m_data["files"] if e.get("name") != "results.json"]
            (out1 / "manifest.json").write_text(json.dumps(m_data, indent=2), encoding="utf-8")
            self.assertFalse(ilb.verify_manifest_sha256(out1))

            # Tampering one byte in results.json breaks independent manifest verification.
            (out2 / "results.json").write_text(
                (out2 / "results.json").read_text(encoding="utf-8") + " ",
                encoding="utf-8",
            )
            self.assertFalse(ilb.verify_manifest_sha256(out2))

    def test_02_batch_jitter_audit_passes_clean_and_catches_spark_r32_8x_regression(self) -> None:
        clean_obs = _make_spark_r32_jitter_observations(corrupt_b8=False)
        clean_res = ilb.audit_batch_jitter(
            clean_obs,
            run_id="clean-parity-24",
            mamba_ssm_cache_dtype="float32",
            fail_on_reject=True,
        )
        self.assertTrue(clean_res.ok)
        self.assertEqual(clean_res.verdict, "PASS_DETERMINISTIC")
        self.assertEqual(clean_res.recommended_max_concurrency, 8)
        self.assertEqual(clean_res.b1_pass_count, 14)
        self.assertEqual(clean_res.b1_total_tasks, 24)
        self.assertEqual(clean_res.error_codes, ())
        self.assertEqual(len(clean_res.audit_digest_sha256), 64)

        # Live Spark r32 Solo 14/24 -> 9/24 at 8x concurrency MUST fail closed!
        reg_obs = _make_spark_r32_jitter_observations(corrupt_b8=True)
        reg_res = ilb.audit_batch_jitter(
            reg_obs,
            run_id="spark-r32-8x-regression",
            mamba_ssm_cache_dtype="float16",
            fail_on_reject=False,
        )
        self.assertFalse(reg_res.ok)
        self.assertEqual(reg_res.returncode, ilb.EXIT_CODE_GATE_REJECTED)
        self.assertEqual(reg_res.verdict, "FAIL_BATCH_JITTER_DIVERGENCE")
        self.assertEqual(reg_res.recommended_max_concurrency, 4)
        self.assertIn(ilb.E_JITTER_PASS_RATE_DROP, reg_res.error_codes)
        self.assertIn(ilb.E_JITTER_TOKEN_DIVERGENCE, reg_res.error_codes)
        self.assertIn(ilb.E_JITTER_LOGIT_MAX_ABS_EXCEEDED, reg_res.error_codes)
        self.assertTrue(reg_res.manifest_verified)

        b8_tier = next(t for t in reg_res.tiers if t["batch_size"] == 8)
        self.assertEqual(b8_tier["passed_tasks"], 9)
        self.assertEqual(b8_tier["b1_pass_tier_fail_regressions"], 5)

        with self.assertRaises(ilb.InferenceLabGateError) as ctx:
            ilb.audit_batch_jitter(reg_obs, run_id="spark-r32-strict", fail_on_reject=True)
        self.assertEqual(ctx.exception.result.recommended_max_concurrency, 4)

    def test_03_delta_hot_reload_contract_under_10s_and_fail_closed_controls(self) -> None:
        digest = "sha256:child-g1-mamba-out-v1"
        base_trials = [
            {
                "trial_id": "cold-1",
                "mode": "cold_container_reload",
                "outcome": "accepted",
                "delta_bytes": 60_000_000_000,
                "edited_shard_count": 14,
                "total_shard_count": 14,
                "sync_ms": 0.0,
                "apply_ms": 68_000.0,
                "health_probe_ms": 9_500.0,
                "total_wall_ms": 77_500.0,
                "expected_weight_digest": digest,
                "observed_weight_digest": digest,
                "incarnation_changed": True,
                "post_swap_probe_ok": True,
            },
            {
                "trial_id": "delta-1",
                "mode": "in_process_delta_swap",
                "outcome": "accepted",
                "delta_bytes": 67_108_864,
                "edited_shard_count": 2,
                "total_shard_count": 14,
                "sync_ms": 420.0,
                "apply_ms": 2_050.0,
                "health_probe_ms": 650.0,
                "total_wall_ms": 3_120.0,
                "expected_weight_digest": digest,
                "observed_weight_digest": digest,
                "incarnation_changed": True,
                "post_swap_probe_ok": True,
            },
            {
                "trial_id": "delta-timeout-retained",
                "mode": "in_process_delta_swap",
                "outcome": "timeout",
                "delta_bytes": 67_108_864,
                "edited_shard_count": 2,
                "total_shard_count": 14,
                "sync_ms": 800.0,
                "apply_ms": 11_000.0,
                "health_probe_ms": 0.0,
                "total_wall_ms": 11_800.0,
                "expected_weight_digest": digest,
                "observed_weight_digest": digest,
                "incarnation_changed": False,
                "post_swap_probe_ok": False,
            },
        ]

        pass_res = ilb.benchmark_delta_hot_reload(base_trials, fail_on_reject=True)
        self.assertTrue(pass_res.ok)
        self.assertEqual(pass_res.verdict, "PASS_UNDER_TARGET")
        self.assertIsNotNone(pass_res.delta_swap_p95_ms)
        self.assertLess(pass_res.delta_swap_p95_ms or 99_999.0, 10_000.0)
        self.assertGreater(pass_res.speedup_vs_cold or 0.0, 20.0)
        delta_mode = next(
            m for m in pass_res.mode_summaries if m["mode"] == "in_process_delta_swap"
        )
        self.assertEqual(delta_mode["planned_trials"], 2)
        self.assertEqual(delta_mode["accepted_trials"], 1)
        self.assertEqual(delta_mode["failed_trials"], 1)

        # Negative control 1: >= 10s fails SLA
        slow_trials = [dict(t) for t in base_trials]
        slow_trials[1]["apply_ms"] = 10_500.0
        slow_trials[1]["total_wall_ms"] = 11_600.0
        slow_res = ilb.benchmark_delta_hot_reload(slow_trials)
        self.assertFalse(slow_res.ok)
        self.assertEqual(slow_res.returncode, ilb.EXIT_CODE_GATE_REJECTED)
        self.assertIn(ilb.E_RELOAD_EXCEEDS_10S_TARGET, slow_res.error_codes)

        # Negative control 2: stale incarnation + digest mismatch
        stale_trials = [dict(t) for t in base_trials]
        stale_trials[1]["incarnation_changed"] = False
        stale_trials[1]["observed_weight_digest"] = "sha256:stale-parent"
        stale_res = ilb.benchmark_delta_hot_reload(stale_trials)
        self.assertFalse(stale_res.ok)
        self.assertEqual(stale_res.verdict, "FAIL_PARITY_OR_CUSTODY")
        self.assertIn(ilb.E_RELOAD_STALE_INCARNATION, stale_res.error_codes)
        self.assertIn(ilb.E_RELOAD_WEIGHT_DIGEST_MISMATCH, stale_res.error_codes)

    def test_04_mamba2_ssm_state_arms_norm_match_and_topology_guards(self) -> None:
        mamba_layers = (44, 46, 48, 50)
        sender_ep1 = _make_ssm_snapshot("s-ep1", "ep-001", mamba_layers, phase=0.1)
        sender_ep2 = _make_ssm_snapshot("s-ep2", "ep-002", mamba_layers, phase=2.4)
        recv_ep1 = _make_ssm_snapshot("r-ep1", "ep-001", mamba_layers, filler_tokens=128, phase=1.1)

        # Active transfer
        active = ilb.validate_mamba2_ssm_state(
            sender_ep1, recv_ep1, arm="active_transfer", alpha=0.5, fail_on_reject=True
        )
        self.assertTrue(active.ok)
        self.assertEqual(active.verdict, "VALID")
        self.assertEqual(active.filler_tokens, 128)
        self.assertGreater(active.mean_sender_vs_injected_cosine, 0.999)
        self.assertEqual(active.total_wire_bytes, 4 * 32 * 2)  # 4 layers * 32 elems * fp16 (2B)

        # Norm-matched placebo shuffle
        placebo = ilb.validate_mamba2_ssm_state(
            sender_ep1,
            recv_ep1,
            arm="placebo_norm_matched",
            alpha=0.5,
            placebo_seed=123,
            fail_on_reject=True,
        )
        self.assertTrue(placebo.ok)
        self.assertLessEqual(placebo.max_norm_match_abs_err, 1e-4)
        self.assertLess(abs(placebo.mean_sender_vs_injected_cosine), 0.4)

        # Counterfactual swap (distinct episode_id)
        cf = ilb.validate_mamba2_ssm_state(
            sender_ep2, recv_ep1, arm="counterfactual_swap", alpha=0.5, fail_on_reject=True
        )
        self.assertTrue(cf.ok)

        # None arm (zero wire bytes)
        none_res = ilb.validate_mamba2_ssm_state(
            sender_ep1, recv_ep1, arm="none", alpha=0.5, fail_on_reject=True
        )
        self.assertTrue(none_res.ok)
        self.assertEqual(none_res.total_wire_bytes, 0)

        # Fail-closed NC1: Attention layer 5 rejected
        bad_attn_s = _make_ssm_snapshot("s-attn", "ep-001", (5, 44), phase=0.2)
        bad_attn_r = _make_ssm_snapshot("r-attn", "ep-001", (5, 44), phase=0.8)
        attn_res = ilb.validate_mamba2_ssm_state(bad_attn_s, bad_attn_r, arm="active_transfer")
        self.assertFalse(attn_res.ok)
        self.assertEqual(attn_res.returncode, ilb.EXIT_CODE_GATE_REJECTED)
        self.assertIn(ilb.E_SSM_NON_MAMBA_LAYER, attn_res.error_codes)

        # Fail-closed NC2: Counterfactual fixed point rejected
        cf_bad = ilb.validate_mamba2_ssm_state(
            sender_ep1, recv_ep1, arm="counterfactual_swap", alpha=0.5
        )
        self.assertFalse(cf_bad.ok)
        self.assertIn(ilb.E_SSM_COUNTERFACTUAL_FIXED_POINT, cf_bad.error_codes)

        # Fail-closed NC3: Excessive gain alpha > 1.0 rejected
        gain_bad = ilb.validate_mamba2_ssm_state(
            sender_ep1, recv_ep1, arm="active_transfer", alpha=1.25
        )
        self.assertFalse(gain_bad.ok)
        self.assertIn(ilb.E_SSM_EXCESSIVE_INJECTION_GAIN, gain_bad.error_codes)

    def test_05_offline_dry_run_mode_plans_commands_without_spawning_binary(self) -> None:
        h_dry = ilb.run_nemotron_ssm_harness(
            dry_run=True, inference_lab_bin="/nonexistent/inference-lab"
        )
        self.assertTrue(h_dry.ok)
        self.assertTrue(h_dry.dry_run)
        self.assertEqual(h_dry.planned_command[1], "nemotron-ssm-rsi")

        j_dry = ilb.audit_batch_jitter(
            _make_spark_r32_jitter_observations(corrupt_b8=False),
            dry_run=True,
            inference_lab_bin="/nonexistent/inference-lab",
        )
        self.assertTrue(j_dry.ok)
        self.assertTrue(j_dry.dry_run)
        self.assertIn("--audit-batch-jitter", j_dry.planned_command)

        r_dry = ilb.benchmark_delta_hot_reload(
            [], dry_run=True, inference_lab_bin="/nonexistent/inference-lab"
        )
        self.assertTrue(r_dry.ok)
        self.assertTrue(r_dry.dry_run)
        self.assertIn("--bench-hot-reload", r_dry.planned_command)

        s_dry = ilb.validate_mamba2_ssm_state(
            _make_ssm_snapshot("s", "ep1", (44,)),
            _make_ssm_snapshot("r", "ep1", (44,)),
            arm="placebo_norm_matched",
            dry_run=True,
            inference_lab_bin="/nonexistent/inference-lab",
        )
        self.assertTrue(s_dry.ok)
        self.assertTrue(s_dry.dry_run)
        self.assertIn("--validate-ssm-state", s_dry.planned_command)

        with self.assertRaises(ValueError):
            ilb.validate_mamba2_ssm_state(
                _make_ssm_snapshot("s", "ep1", (44,)),
                _make_ssm_snapshot("r", "ep1", (44,)),
                arm="invalid_arm",
                dry_run=True,
            )

    def test_06_v2_rising_tide_ssm_fixes_fullscale_t0_stratification_and_wire_parity(self) -> None:
        model_sha = "sha256:" + hashlib.sha256(b"nemotron-3.5-lightning-pinned").hexdigest()
        sender_raw = hashlib.sha256(b"scout-23l-bf16-raw").hexdigest()
        placebo_raw = hashlib.sha256(b"placebo-23l-bf16-raw").hexdigest()
        recv_raw = hashlib.sha256(b"patcher-t0-zero-raw").hexdigest()
        filler_sha = hashlib.sha256(b"filler-corpus-f32").hexdigest()
        conv_sha = hashlib.sha256(b"conv-state-zeroed").hexdigest()

        # 1. Full-scale 23-layer Nemotron-3.5 (64x64x128 = 524,288 elems/layer) + PrePrefillT0 zero receiver
        s_layers = []
        r_layers = []
        p_ok_layers = []
        p_bad_layers = []
        for l_idx in ilb.NEMOTRON_MAMBA2_LAYERS:
            h_norms = [round(1.0 + h * 0.5 + l_idx * 0.05, 6) for h in range(64)]
            s_layers.append(
                {
                    "layer_idx": l_idx,
                    "num_heads": 64,
                    "head_dim": 64,
                    "state_dim": 128,
                    "dtype": "bfloat16",
                    "per_head_l2_norms": h_norms,
                    "raw_tensor_sha256": hashlib.sha256(f"s-{l_idx}".encode()).hexdigest(),
                }
            )
            r_layers.append(
                {
                    "layer_idx": l_idx,
                    "num_heads": 64,
                    "head_dim": 64,
                    "state_dim": 128,
                    "dtype": "bfloat16",
                    "per_head_l2_norms": [0.0] * 64,
                    "raw_tensor_sha256": hashlib.sha256(f"r-{l_idx}".encode()).hexdigest(),
                }
            )
            p_ok_layers.append(
                {
                    "layer_idx": l_idx,
                    "num_heads": 64,
                    "head_dim": 64,
                    "state_dim": 128,
                    "dtype": "bfloat16",
                    "per_head_l2_norms": [round(n * 1.004, 6) for n in h_norms],
                    "raw_tensor_sha256": hashlib.sha256(f"pok-{l_idx}".encode()).hexdigest(),
                }
            )
            p_bad_layers.append(
                {
                    "layer_idx": l_idx,
                    "num_heads": 64,
                    "head_dim": 64,
                    "state_dim": 128,
                    "dtype": "bfloat16",
                    "per_head_l2_norms": [round(n * 1.03, 6) for n in h_norms],
                    "raw_tensor_sha256": hashlib.sha256(f"pbad-{l_idx}".encode()).hexdigest(),
                }
            )

        sender_full = {
            "snapshot_id": "s-23l",
            "episode_id": "ep-101",
            "family_id": "p3_arith",
            "model_digest": model_sha,
            "filler_tokens": 0,
            "raw_tensor_sha256": sender_raw,
            "conv_state_sha256": conv_sha,
            "layers": s_layers,
        }
        recv_t0 = {
            "snapshot_id": "r-23l-t0",
            "episode_id": "ep-101",
            "family_id": "p3_arith",
            "model_digest": model_sha,
            "filler_tokens": 32,
            "filler_corpus_sha256": filler_sha,
            "raw_tensor_sha256": recv_raw,
            "conv_state_sha256": conv_sha,
            "layers": r_layers,
        }
        placebo_ok = {
            "snapshot_id": "p-23l-ok",
            "episode_id": "ep-101",
            "family_id": "p3_arith",
            "model_digest": model_sha,
            "filler_tokens": 0,
            "raw_tensor_sha256": placebo_raw,
            "conv_state_sha256": conv_sha,
            "layers": p_ok_layers,
        }
        placebo_bad = {
            **placebo_ok,
            "snapshot_id": "p-23l-bad",
            "raw_tensor_sha256": hashlib.sha256(b"p-bad-raw").hexdigest(),
            "layers": p_bad_layers,
        }

        res_ok = ilb.validate_mamba2_ssm_state(
            sender_full,
            recv_t0,
            arm="placebo_norm_matched",
            alpha=1.0,
            conv_state_policy="zero_scout_leak",
            injection_point="pre_prefill_t0",
            strict_digest=True,
            injected_snapshot=placebo_ok,
            fail_on_reject=True,
        )
        self.assertTrue(res_ok.ok)
        self.assertEqual(len(res_ok.layer_metrics), 23)
        self.assertEqual(res_ok.total_wire_bytes, 23 * 64 * 64 * 128 * 2)
        self.assertEqual(res_ok.conv_state_policy, "zero_scout_leak")
        self.assertEqual(res_ok.injection_point, "pre_prefill_t0")
        self.assertEqual(res_ok.raw_tensor_sha256, placebo_raw)
        self.assertLessEqual(res_ok.max_head_norm_match_rel_err, 1e-2)

        # 3% per-head drift exceeds BF16 relative tol -> E_SSM_NORM_MISMATCH
        res_drift = ilb.validate_mamba2_ssm_state(
            sender_full,
            recv_t0,
            arm="placebo_norm_matched",
            alpha=1.0,
            conv_state_policy="zero_scout_leak",
            injection_point="pre_prefill_t0",
            strict_digest=True,
            injected_snapshot=placebo_bad,
        )
        self.assertFalse(res_drift.ok)
        self.assertIn(ilb.E_SSM_NORM_MISMATCH, res_drift.error_codes)

        # Zero-norm incoming Scout sender still rejected even at pre_prefill_t0
        res_zero_scout = ilb.validate_mamba2_ssm_state(
            recv_t0,
            recv_t0,
            arm="active_transfer",
            alpha=1.0,
            injection_point="pre_prefill_t0",
            strict_digest=True,
        )
        self.assertFalse(res_zero_scout.ok)
        self.assertIn(ilb.E_SSM_ZERO_NORM_STATE, res_zero_scout.error_codes)

        # Placeholder model_digest rejected in strict_digest=True mode
        bad_digest_sender = {
            **sender_full,
            "model_digest": "sha256:nemotron-3.5-lightning-30b-a3b-bf16",
        }
        res_bad_dig = ilb.validate_mamba2_ssm_state(
            bad_digest_sender,
            recv_t0,
            arm="active_transfer",
            alpha=1.0,
            injection_point="pre_prefill_t0",
            strict_digest=True,
        )
        self.assertFalse(res_bad_dig.ok)
        self.assertIn(ilb.E_SSM_INVALID_DIGEST, res_bad_dig.error_codes)

        # Cross-family counterfactual swap rejected with E_SSM_COUNTERFACTUAL_FAMILY_MISMATCH
        cross_fam_sender = {**sender_full, "episode_id": "ep-202", "family_id": "p3_bit_mask"}
        res_cf_bad = ilb.validate_mamba2_ssm_state(
            cross_fam_sender,
            recv_t0,
            arm="counterfactual_swap",
            alpha=1.0,
            injection_point="pre_prefill_t0",
            strict_digest=True,
            require_same_family_counterfactual=True,
        )
        self.assertFalse(res_cf_bad.ok)
        self.assertIn(ilb.E_SSM_COUNTERFACTUAL_FAMILY_MISMATCH, res_cf_bad.error_codes)

        # equal_bandwidth_text within/over 256 B wire budget & blend_with_zeros
        ebt_ok = ilb.validate_mamba2_ssm_state(
            sender_full,
            recv_t0,
            arm="equal_bandwidth_text",
            alpha=0.0,
            injection_point="pre_prefill_t0",
            max_wire_bytes=256,
            wire_bytes_override=192,
            strict_digest=True,
            fail_on_reject=True,
        )
        self.assertTrue(ebt_ok.ok)
        self.assertEqual(ebt_ok.total_wire_bytes, 192)

        ebt_over = ilb.validate_mamba2_ssm_state(
            sender_full,
            recv_t0,
            arm="equal_bandwidth_text",
            alpha=0.0,
            injection_point="pre_prefill_t0",
            max_wire_bytes=256,
            wire_bytes_override=300,
            strict_digest=True,
        )
        self.assertFalse(ebt_over.ok)
        self.assertIn(ilb.E_SSM_WIRE_BUDGET_EXCEEDED, ebt_over.error_codes)

        # blend_with_zeros on dense snapshot halves receiver norm with zero wire bytes
        s_small = _make_ssm_snapshot("s-bwz", "ep-1", (44, 48), phase=0.2)
        r_small = _make_ssm_snapshot("r-bwz", "ep-1", (44, 48), phase=1.0)
        bwz = ilb.validate_mamba2_ssm_state(
            s_small,
            r_small,
            arm="blend_with_zeros",
            alpha=0.5,
            max_wire_bytes=0,
            fail_on_reject=True,
        )
        self.assertTrue(bwz.ok)
        self.assertEqual(bwz.total_wire_bytes, 0)
        self.assertAlmostEqual(
            bwz.layer_metrics[0]["receiver_post_l2_norm"],
            0.5 * bwz.layer_metrics[0]["receiver_pre_l2_norm"],
            places=6,
        )

        # Signed receipt digest changes when conv_state_policy changes
        ebt_matched = ilb.validate_mamba2_ssm_state(
            sender_full,
            recv_t0,
            arm="equal_bandwidth_text",
            alpha=0.0,
            conv_state_policy="matched_all_arms",
            injection_point="pre_prefill_t0",
            max_wire_bytes=256,
            wire_bytes_override=192,
            strict_digest=True,
            fail_on_reject=True,
        )
        self.assertNotEqual(ebt_ok.receipt_digest_sha256, ebt_matched.receipt_digest_sha256)


if __name__ == "__main__":
    unittest.main()

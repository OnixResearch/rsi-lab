"""Unit & mathematical invariant tests for `weight_space_rsi.py` (0-gradient closed-form edits)."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools" / "nemotron-rsi"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import ca_activation_bank as cab  # noqa: E402
import inkling_weight_space_stage as iws  # noqa: E402
import iroh_ca_mesh as icm  # noqa: E402
import noble_v3_tier3_tasks as nv3_t3  # noqa: E402
import weight_space_rsi as wsr  # noqa: E402


class TestWeightSpaceRsi(unittest.TestCase):
    def test_closed_form_nullspace_suppression_and_exact_orthogonal_control(self) -> None:
        rng = np.random.default_rng(20261227)
        d_in, d_out = 64, 48
        # Build mutually orthogonal subspaces for positive vs nullspace anchor states
        q, _ = np.linalg.qr(rng.standard_normal((d_in, 16)))
        pos_basis = q[:, :8]
        zero_basis = q[:, 8:16]

        x_pos = rng.standard_normal((40, 8)) @ pos_basis.T
        x_zero = rng.standard_normal((40, 8)) @ zero_basis.T
        # True rank-1 steering target on positive states
        u_true = rng.standard_normal(d_out)
        u_true /= np.linalg.norm(u_true)
        v_true = pos_basis[:, 0]
        dy_pos = np.outer(x_pos @ v_true, u_true) * 2.5

        ed = wsr.solve_closed_form_weight_edit(
            layer_key="language_model.layers.11.attn.wo_ud",
            x_pos=x_pos,
            dy_pos=dy_pos,
            x_zero=x_zero,
            rank=1,
            lam=1e-3,
            zero_weight=10.0,
        )
        # Positive alignment near 1.0, nullspace leak near 0.0!
        self.assertGreater(ed.metrics["pos_mean_cos"], 0.99)
        self.assertLess(ed.metrics["zero_over_pos_leak"], 1e-4)
        self.assertGreater(ed.metrics["sv_energy_frac"], 0.99)
        # Exact norm-matched orthogonal causal control invariants!
        self.assertAlmostEqual(ed.metrics["norm_ratio"], 1.0, places=5)
        self.assertLess(abs(ed.metrics["cos_ec"]), 1e-5)
        # Every single input x MUST get the exact same output norm under treatment vs control!
        dw_t = ed.delta_w()
        dw_c = ed.delta_w_control()
        x_probe = rng.standard_normal((12, d_in))
        nrm_t = np.linalg.norm(x_probe @ dw_t.T, axis=1)
        nrm_c = np.linalg.norm(x_probe @ dw_c.T, axis=1)
        np.testing.assert_allclose(nrm_t, nrm_c, rtol=1e-4, atol=1e-5)

    def test_export_and_publish_to_iroh_ca_store_roundtrip(self) -> None:
        rng = np.random.default_rng(777)
        x_pos = rng.standard_normal((24, 32))
        dy_pos = rng.standard_normal((24, 24))
        x_zero = rng.standard_normal((24, 32))
        edits = [
            wsr.solve_closed_form_weight_edit(
                layer_key=f"language_model.layers.{layer}.attn.wo_ud",
                x_pos=x_pos,
                dy_pos=dy_pos,
                x_zero=x_zero,
                rank=2,
                lam=0.05,
                zero_weight=1.0,
                control_seed=1000 + layer,
            )
            for layer in (0, 11, 12, 16, 17)
        ]
        with tempfile.TemporaryDirectory(prefix="ws_export_") as td:
            td_p = Path(td)
            rcpt = wsr.export_weight_space_lora_pair(
                edits=edits,
                out_dir=td_p / "pair",
                adapter_name="inkling_ws_test_g1",
            )
            self.assertEqual(rcpt["optimizer_updates"], 0)
            self.assertEqual(rcpt["layer_count"], 5)
            self.assertNotEqual(rcpt["treatment_weights_sha256"], rcpt["control_weights_sha256"])

            # Publish treatment & control directly to Noble Mantle Iroh CA Store and verify round-trip!
            ca_sd = td_p / "ca_state"
            pkg_t = icm.publish_lora_adapter_dir_to_ca(
                rcpt["treatment_dir"],
                adapter_name="inkling_ws_test_g1",
                state_dir=ca_sd,
            )
            pkg_c = icm.publish_lora_adapter_dir_to_ca(
                rcpt["control_dir"],
                adapter_name="inkling_ws_test_g1_ctrl",
                state_dir=ca_sd,
            )
            self.assertTrue(pkg_t["package_manifest_blake3"])
            self.assertTrue(pkg_c["package_manifest_blake3"])
            rest = icm.materialize_lora_adapter_from_ca(
                pkg_t["package_manifest_blake3"],
                td_p / "restored",
                state_dir=ca_sd,
            )
            self.assertIn("adapter_model.safetensors", rest["restored_files"])
            self.assertIn("adapter_config.json", rest["restored_files"])

    def test_v2_audit_fix_non_empty_pair_filter_and_multirank_steering(self) -> None:
        # Audit Fix #1: Reject empty/truncated/identical Turn-0 pairs
        ok1, r1 = iws._is_valid_contrastive_pair(
            g0_truncated=True, gr_truncated=False, code0="pub fn foo() -> i64 { return 0i64; }", coder="pub fn foo() -> i64 { return 1i64; }"
        )
        self.assertFalse(ok1)
        self.assertEqual(r1, "dropped_turn0_truncated")

        ok2, r2 = iws._is_valid_contrastive_pair(
            g0_truncated=False, gr_truncated=False, code0="", coder="pub fn foo() -> i64 { return 1i64; }"
        )
        self.assertFalse(ok2)
        self.assertEqual(r2, "dropped_turn0_empty_code")

        ok3, r3 = iws._is_valid_contrastive_pair(
            g0_truncated=False, gr_truncated=False, code0="pub fn foo() -> i64 { return 0i64; }", coder="pub fn foo() -> i64 { return 1i64; }"
        )
        self.assertTrue(ok3)
        self.assertEqual(r3, "ok")

        # Audit Fix #2: Multi-pair aligned deltas produce full rank (r_eff == 4, NOT rank-1 collapse)
        rng = np.random.default_rng(12345)
        x_pos = rng.standard_normal((64, 48))
        y_fix = rng.standard_normal((64, 32))
        y_rej = rng.standard_normal((64, 32))
        shift = np.mean(y_fix, axis=0, keepdims=True) - np.mean(y_rej, axis=0, keepdims=True)
        dy_pos = 0.5 * (y_fix - y_rej) + 0.5 * shift
        ed = wsr.solve_closed_form_weight_edit(
            layer_key="model.llm.layers.11.attn.wo_ud",
            x_pos=x_pos,
            dy_pos=dy_pos,
            rank=4,
            lam=0.05,
        )
        self.assertEqual(ed.metrics["r_eff"], 4.0)
        sv = np.linalg.svd(ed.delta_w(), compute_uv=False)[:4]
        self.assertGreater(sv[3] / sv[0], 0.1)

    def test_v2_tier3_split_disjoint_and_positive_control(self) -> None:
        dev, ev = nv3_t3.build_tier3_split(base_seed=2026122799, dev_per_family=1, eval_per_family=1)
        self.assertEqual(len(dev), 6)
        self.assertEqual(len(ev), 6)
        self.assertEqual(len({r["prompt_sha256"] for r in dev} & {r["prompt_sha256"] for r in ev}), 0)
        self.assertEqual(len({r["task_id"] for r in dev} & {r["task_id"] for r in ev}), 0)
        noble_bin = Path.home() / ".local" / "bin" / "noble-rust-to-nssa"
        if noble_bin.is_file():
            for row in dev:
                ok, err, _ = iws._eval_task(row, f"```rust\n{row['ref_code']}\n```", noble_bin=str(noble_bin))
                self.assertTrue(ok, f"Tier-3 positive control failed on {row['task_id']}: {err}")

    def test_ca_activation_feature_bank_and_cpu_sweep(self) -> None:
        rng = np.random.default_rng(999)
        with tempfile.TemporaryDirectory(prefix="ca_act_bank_") as td:
            td_p = Path(td)
            bank = cab.CaActivationFeatureBank(index_path=td_p / "idx.json", state_dir=td_p / "ca_state")
            k = cab.feature_cache_key(
                model_id="inkling-2-mini",
                layer_id=11,
                pass_idx=1,
                spec_sha256="abc123",
                comp_sha256="def456",
                max_comp_tokens=192,
            )
            self.assertIsNone(bank.get(k))
            x = rng.standard_normal((32, 48)).astype(np.float32)
            y = rng.standard_normal((32, 32)).astype(np.float32)
            h = bank.put(k, x, y, meta={"task_id": "t_test"})
            self.assertTrue(h)
            got = bank.get(k)
            self.assertIsNotNone(got)
            x2, y2 = got  # type: ignore[misc]
            np.testing.assert_allclose(x2, x, atol=2e-2, rtol=2e-2)
            np.testing.assert_allclose(y2, y, atol=2e-2, rtol=2e-2)
            self.assertEqual(bank.stats()["hits"], 1)

            # Verify zero-GPU CPU sweep over multiple (rank, lam, zero_weight, scale) configs
            sweep = cab.sweep_closed_form_configs_cpu(
                x_pos_by_layer={11: x},
                dy_pos_by_layer={11: y},
                x_zero_by_layer={11: rng.standard_normal((32, 48)).astype(np.float32)},
                ranks=(2, 4),
                lams=(0.05,),
                zero_weights=(1.0, 2.0),
                scales=(0.25, 0.5),
            )
            self.assertEqual(len(sweep), 8)
            self.assertLessEqual(sweep[0]["max_zero_leak"], sweep[-1]["max_zero_leak"])

    def test_ca_eval_memo_cache_key_lookup_and_record_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ca_memo_") as td:
            memo = icm.CaEvalMemoCache(state_dir=Path(td))
            task = {"task_id": "t3_test_00", "modality": "noble_v3", "fn_name": "f", "hidden_cases": [{"args": [], "expected_ret": 1}]}
            mkey = icm.CaEvalMemoKey(
                base_model_id="inkling-2-mini-thinkingless:effort=minimal",
                adapter_weights_digest="base:inkling-2-mini-thinkingless",
                formatted_prompt="sys\n\nusr",
                seed=123,
                max_tokens=8192,
                verifier_version="noble_v3_tier3_v2",
                task_cases_digest=icm.compute_task_cases_digest(task, use_hidden=True),
            )
            self.assertIsNone(memo.lookup(mkey, temperature=0.0))
            memo.record(mkey, temperature=0.0, ok=True, is_trunc=False, think_hits=0, response_text="```rust\n```", error_code="OK")
            memo.flush()
            hit = memo.lookup(mkey, temperature=0.0)
            self.assertIsNotNone(hit)
            assert hit is not None
            self.assertTrue(hit["ok"])
            self.assertFalse(hit["is_trunc"])
            # Fail-closed: non-zero temperature NEVER hits memo cache
            self.assertIsNone(memo.lookup(mkey, temperature=0.25))

    def test_3spark_dag_unified_decode_cap(self) -> None:
        import re

        ncl = (REPO_ROOT / "workflows" / "inkling2_weight_space_rsi_3spark.ncl").read_text(encoding="utf-8")
        defaults = set(re.findall(r"RSI_WS_MAX_TOKENS:-(\d+)", ncl))
        self.assertEqual(defaults, {"8192"}, f"Expected single unified decode cap default, got {defaults}")


if __name__ == "__main__":
    unittest.main()

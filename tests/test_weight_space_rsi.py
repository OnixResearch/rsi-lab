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

import iroh_ca_mesh as icm  # noqa: E402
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


if __name__ == "__main__":
    unittest.main()

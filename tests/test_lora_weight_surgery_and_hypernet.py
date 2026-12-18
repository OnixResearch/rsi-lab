"""Unit tests for zero-loss algebraic LoRA weight surgery & zero-teacher residual LoRA hypernetwork."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

try:
    import numpy as np
except ImportError:  # pragma: no cover - bare host python without numpy
    np = None  # type: ignore[assignment]

_TOOLS_DIR = Path(__file__).resolve().parents[1] / "tools" / "nemotron-rsi"
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

if np is not None:
    import lora_hypernet as lh  # noqa: E402
    import lora_weight_surgery as lws  # noqa: E402


def _rand_lora(rng: "np.random.Generator", out_d: int, in_d: int, r: int, scale: float = 0.05) -> tuple["np.ndarray", "np.ndarray"]:
    a = rng.normal(0.0, scale, size=(r, in_d))
    b = rng.normal(0.0, scale, size=(out_d, r))
    return a, b


@unittest.skipIf(np is None, "requires numpy (runs in Spark/trainer/nix Python environments)")
class TestLoraWeightSurgeryAndHypernet(unittest.TestCase):
    def test_qr_low_rank_svd_matches_dense_svd_exactly(self) -> None:
        rng = np.random.default_rng(101)
        a, b = _rand_lora(rng, 96, 128, 8)
        dense = b @ a
        u, s, vt = lws.low_rank_svd(a, b)
        recon = (u * s[None, :]) @ vt
        self.assertLess(float(np.max(np.abs(dense - recon))), 1e-11)
        self.assertAlmostEqual(
            lws.low_rank_inner_product(a, b, a, b),
            float(np.sum(dense * dense)),
            places=10,
        )

    def test_orthogonal_stack_zero_leakage_and_preserves_g1(self) -> None:
        rng = np.random.default_rng(202)
        # Construct rank-4 G1 and rank-8 G2 = G1 + conflicting + orthogonal update
        a1, b1 = _rand_lora(rng, 64, 96, 4, scale=0.1)
        dw1 = b1 @ a1
        # Add both an update aligned with G1 and an orthogonal update
        a_add, b_add = _rand_lora(rng, 64, 96, 4, scale=0.08)
        dw2 = dw1 * 0.7 + (b_add @ a_add)
        u2, s2, vt2 = np.linalg.svd(dw2, full_matrices=False)
        a2, b2 = lws.factor_svd_to_lora(u2, s2, vt2, out_rank=8)

        a_out, b_out, m = lws.orthogonal_stack_pair(
            a1,
            b1,
            a2,
            b2,
            module_key="layers.23.self_attn.q_proj",
            out_rank=8,
            ortho_beta=1.0,
            g1_protect_energy=0.999,
            svd_keep_energy=1.0,
            residual_scale=1.5,
            max_g1_protect_rank=4,
        )
        # Strict zero leakage onto G1's right singular subspace!
        self.assertLess(m.orth_leakage_ratio, 1e-10)
        self.assertGreater(m.rank_energy_retained, 0.9999)

        # Verify exact preservation of G1's output on G1's right singular vectors V1!
        u1, s1, vt1 = lws.low_rank_svd(a1, b1)
        dw_out = b_out @ a_out
        # On input vectors x in row-space(G1), dw_out @ x MUST equal dw1 @ x!
        diff_on_g1_subspace = float(np.linalg.norm((dw_out - dw1) @ vt1[:4].T))
        self.assertLess(diff_on_g1_subspace, 1e-10)

    def test_geometry_is_invariant_to_lora_rebasis(self) -> None:
        rng = np.random.default_rng(303)
        a1, b1 = _rand_lora(rng, 48, 64, 6)
        # Invertible change-of-basis G in GL(6): B1 G @ G^-1 A1 == B1 @ A1
        g = rng.normal(0.0, 1.0, size=(6, 6)) + 3.0 * np.eye(6)
        a1_re = np.linalg.solve(g, a1)
        b1_re = b1 @ g
        sd1 = {"m0.lora_A.weight": a1, "m0.lora_B.weight": b1}
        sd2 = {"m0.lora_A.weight": a1_re, "m0.lora_B.weight": b1_re}
        geo = lws.compute_adapter_geometry(sd1, sd2)
        self.assertAlmostEqual(geo.dw_cosine, 1.0, places=6)
        self.assertLess(geo.delta_norm, 1e-10)

    def test_hypernet_exact_memorization_composition_ood_shrink_and_teacher_gate(self) -> None:
        rng = np.random.default_rng(404)
        e0 = np.array([1.0, 0.0, 0.0, 0.0])
        e1 = np.array([0.0, 1.0, 0.0, 0.0])
        a0, b0 = _rand_lora(rng, 40, 56, 4, scale=0.1)
        a1, b1 = _rand_lora(rng, 40, 56, 4, scale=0.1)
        sd0 = {"m0.lora_A.weight": a0, "m0.lora_B.weight": b0}
        sd1 = {"m0.lora_A.weight": a1, "m0.lora_B.weight": b1}

        # Teacher contamination fails closed
        with self.assertRaises(lh.HypernetError) as ctx:
            lh.ResidualLoRAHypernet(
                entries=[lh.SkillBasisEntry("s0", e0, sd0, teacher_calls=1)]
            )
        self.assertEqual(ctx.exception.code, "E_TEACHER_CONTAMINATION")

        net = lh.ResidualLoRAHypernet(
            entries=[
                lh.SkillBasisEntry("s0", e0, sd0, teacher_calls=0),
                lh.SkillBasisEntry("s1", e1, sd1, teacher_calls=0),
            ],
            ridge_lambda=1e-6,
            ood_threshold_tau=0.25,
            ood_ramp_width=0.15,
        )

        # 1. Exact zero-loss memorization at basis skill centroid e0
        syn0, rcpt0 = net.synthesize_lora(e0, out_rank=4)
        self.assertFalse(rcpt0.ood_shrunk)
        self.assertEqual(rcpt0.teacher_calls, 0)
        geo0 = lws.compute_adapter_geometry(sd0, syn0)
        self.assertGreater(geo0.dw_cosine, 0.99999)

        # 2. Smooth 50/50 composition for novel hybrid query (e0 + e1) / sqrt(2)
        syn_mix, rcpt_mix = net.synthesize_lora(e0 + e1, out_rank=8)
        self.assertFalse(rcpt_mix.ood_shrunk)
        self.assertAlmostEqual(rcpt_mix.basis_weights["s0"], rcpt_mix.basis_weights["s1"], places=4)
        self.assertGreater(rcpt_mix.mean_energy_retained, 0.9999)
        self.assertGreater(rcpt_mix.synthesized_frob_norm, 0.0)

        # 3. Strict OOD shrinkage to exact zero delta (both orthogonal AND zero-overlap vocabulary!)
        for q_ood in (np.array([0.0, 0.0, 1.0, 0.0]), np.zeros(4)):
            syn_ood, rcpt_ood = net.synthesize_lora(q_ood, out_rank=4)
            self.assertTrue(rcpt_ood.ood_shrunk)
            self.assertEqual(rcpt_ood.synthesized_frob_norm, 0.0)
            self.assertEqual(float(np.linalg.norm(syn_ood["m0.lora_B.weight"])), 0.0)


if __name__ == "__main__":
    unittest.main()

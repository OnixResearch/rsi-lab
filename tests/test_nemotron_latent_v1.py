"""Unit, red-team, and Rust `inference-lab` contract tests for `Nemotron-Latent-v1`."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
import re
import sys
import unittest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_RSI_DIR = _REPO_ROOT / "tools" / "nemotron-rsi"
for _p in (str(_RSI_DIR), str(_RSI_DIR / "lab_bridges")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import inference_lab_bridge as ilb  # noqa: E402
import latent_codec as lc  # noqa: E402
import latent_v1_tasks as lv1  # noqa: E402
from swarm_comm.noble_ssa_verifier import verify_noble_ssa  # noqa: E402


def _alpha_sha(ssa: str) -> str:
    rm: dict[str, str] = {}

    def _rep(m: re.Match[str]) -> str:
        tok = m.group(0)
        if tok not in rm:
            rm[tok] = f"%r{len(rm)}"
        return rm[tok]

    lines = []
    for raw in ssa.strip().splitlines():
        s = raw.strip()
        if not s:
            continue
        if s.startswith("fn "):
            s = re.sub(r"^fn\s+[A-Za-z_][A-Za-z0-9_]*", "fn _anon", s)
        lines.append(re.sub(r"%[A-Za-z_][A-Za-z0-9_]*", _rep, s))
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def _make_mock_snapshot(
    snapshot_id: str,
    episode_id: str,
    family_id: str,
    *,
    scale: float = 1.0,
    layer_indices: tuple[int, ...] = lc.NEMOTRON_MAMBA2_LAYERS,
) -> dict[str, object]:
    raw_sha = hashlib.sha256(f"{snapshot_id}:{episode_id}:{scale}".encode()).hexdigest()
    conv_sha = hashlib.sha256(f"conv:{episode_id}".encode()).hexdigest()
    layers = []
    for li, lidx in enumerate(layer_indices):
        vals = [scale * (0.25 + ((li + k) % 7) * 0.1) for k in range(8)]
        h_norms = [math.sqrt(sum(v * v for v in vals)) for _ in range(4)]
        layers.append(
            {
                "layer_idx": lidx,
                "num_heads": 64,
                "head_dim": 64,
                "state_dim": 128,
                "dtype": "bfloat16",
                "values": [],
                "per_head_l2_norms": [scale * (1.5 + ((li + hi) % 7) * 0.2) for hi in range(64)],
                "raw_tensor_sha256": hashlib.sha256(f"{raw_sha}:{lidx}".encode()).hexdigest(),
            }
        )
    return {
        "snapshot_id": snapshot_id,
        "episode_id": episode_id,
        "family_id": family_id,
        "model_digest": "67f21da80ce245a3e24967f54eef3fa10e67a63eba16ef19a2d0569f06103f50",
        "filler_tokens": 0,
        "filler_corpus_sha256": lv1.LV1_FILLER_CORPUS_SHA256,
        "raw_tensor_sha256": raw_sha,
        "conv_state_sha256": conv_sha,
        "layers": layers,
    }


class TestNemotronLatentV1(unittest.TestCase):
    def test_240_tasks_unique_valid_buggy_public_fail_and_rule_kill_zero(self) -> None:
        trn = lv1.build_dev_latent_train(96)
        grd = lv1.build_dev_latent_guard(48)
        evl = lv1.build_eval_latent_96(96)
        all_t = trn + grd + evl
        self.assertEqual(len(all_t), 240)

        for t in all_t:
            vf = verify_noble_ssa(
                t.case.fixed_ssa,
                t.case.spec_fn,
                expected_params=t.num_params,
                public_vectors=t.pub_vecs,
                hidden_vectors=t.hid_vecs,
            )
            self.assertTrue(vf.ok, f"Fixed SSA failed on {t.task_id}: {vf.err_code} {vf.detail}")
            vb = verify_noble_ssa(
                t.case.buggy_ssa,
                t.case.spec_fn,
                expected_params=t.num_params,
                public_vectors=t.pub_vecs,
                hidden_vectors=(),
            )
            self.assertFalse(vb.ok, f"Buggy SSA passed public vectors on {t.task_id}")
            self.assertNotIn("Public smoke-test failure", t.format_patcher_prompt())
            self.assertIn("Public smoke-test failure", t.format_scout_prompt())

        self.assertEqual(len({t.semantic_fingerprint for t in all_t}), 240)
        self.assertEqual(len({_alpha_sha(t.case.fixed_ssa) for t in all_t}), 240)

        rk = lv1.run_rule_kill_control(all_t)
        self.assertEqual(rk["passed"], 0)
        self.assertTrue(rk["rule_kill_ok"])

    def test_wire_256b_pack_unpack_and_red_team_errors(self) -> None:
        vec = [math.sin(i * 0.37) * 2.5 for i in range(lc.WIRE_PAYLOAD_DIM)]
        pkt = lc.pack_wire_256b(vec)
        self.assertEqual(len(pkt), 256)
        dec = lc.unpack_wire_256b(pkt)
        self.assertEqual(len(dec), lc.WIRE_PAYLOAD_DIM)
        max_err = max(abs(a - b) for a, b in zip(vec, dec))
        self.assertLess(max_err, 0.03)

        # Red-team: oversized vector -> E_SSM_WIRE_BUDGET_EXCEEDED
        with self.assertRaises(lc.LatentCodecError) as ctx_ov:
            lc.pack_wire_256b([0.1] * 241)
        self.assertEqual(ctx_ov.exception.code, "E_SSM_WIRE_BUDGET_EXCEEDED")

        # Red-team: tampered byte -> E_SSM_WIRE_CORRUPT
        bad_pkt = bytearray(pkt)
        bad_pkt[-1] ^= 0x01
        with self.assertRaises(lc.LatentCodecError) as ctx_bad:
            lc.unpack_wire_256b(bytes(bad_pkt))
        self.assertEqual(ctx_bad.exception.code, "E_SSM_WIRE_CORRUPT")

    def test_within_family_derangement_and_placebo_norm_preservation(self) -> None:
        evl = lv1.build_eval_latent_96(96)
        items = [{"task_id": t.task_id, "family": t.family} for t in evl]
        fam_of = {t.task_id: t.family for t in evl}
        pi = lc.build_within_family_derangement(items, seed=20261205)
        self.assertEqual(len(pi), 96)
        self.assertEqual(set(pi.keys()), set(pi.values()))
        for src, dst in pi.items():
            self.assertNotEqual(src, dst)
            self.assertEqual(fam_of[src], fam_of[dst])

        # Red-team: single-item family -> E_SSM_COUNTERFACTUAL_FIXED_POINT
        with self.assertRaises(lc.LatentCodecError) as ctx_fp:
            lc.build_within_family_derangement([{"task_id": "t0", "family": "solo_fam"}])
        self.assertEqual(ctx_fp.exception.code, "E_SSM_COUNTERFACTUAL_FIXED_POINT")

        # Pure-Python placebo preserves L2 norm exactly
        vals = [0.5 * (i - 16) for i in range(32)]
        shuf = lc.placebo_permute_head_pure(vals, seed=42)
        self.assertNotEqual(vals, shuf)
        n0 = math.sqrt(sum(x * x for x in vals))
        n1 = math.sqrt(sum(x * x for x in shuf))
        self.assertLess(abs(n0 - n1) / n0, 1e-12)

    def test_rust_inference_lab_ssm_v2_live_contract_and_red_team(self) -> None:
        sender = _make_mock_snapshot("s-001", "ep-001", "lv1_clamp_fold", scale=1.0)
        receiver = _make_mock_snapshot("r-001", "ep-001", "lv1_clamp_fold", scale=1.0)
        res_ok = ilb.validate_mamba2_ssm_state(
            sender,
            receiver,
            arm="active_transfer",
            alpha=0.25,
            conv_state_policy="zero_scout_leak",
            injection_point="post_prefill_blend",
            max_wire_bytes=256,
            wire_bytes_override=256,
            strict_digest=True,
            request_id="lv1-test-active",
        )
        self.assertTrue(res_ok.ok, f"Expected VALID active_transfer: {res_ok.error_codes} {res_ok.detail}")

        # Red-team 1: wire_bytes > 256 -> E_SSM_WIRE_BUDGET_EXCEEDED
        res_wire = ilb.validate_mamba2_ssm_state(
            sender,
            receiver,
            arm="active_transfer",
            alpha=0.25,
            max_wire_bytes=256,
            wire_bytes_override=257,
            strict_digest=True,
            request_id="lv1-test-wire-over",
        )
        self.assertFalse(res_wire.ok)
        self.assertIn(ilb.E_SSM_WIRE_BUDGET_EXCEEDED, res_wire.error_codes)

        # Red-team 2: same-episode counterfactual swap -> E_SSM_COUNTERFACTUAL_FIXED_POINT
        res_cf_fp = ilb.validate_mamba2_ssm_state(
            sender,
            receiver,
            arm="counterfactual_swap",
            alpha=0.25,
            require_same_family_counterfactual=True,
            max_wire_bytes=256,
            wire_bytes_override=256,
            strict_digest=True,
            request_id="lv1-test-cf-fp",
        )
        self.assertFalse(res_cf_fp.ok)
        self.assertIn(ilb.E_SSM_COUNTERFACTUAL_FIXED_POINT, res_cf_fp.error_codes)

        # Red-team 3: cross-family counterfactual swap -> E_SSM_COUNTERFACTUAL_FAMILY_MISMATCH
        other_fam = _make_mock_snapshot("s-002", "ep-002", "lv1_rot_xor_sub", scale=1.0)
        res_cf_fm = ilb.validate_mamba2_ssm_state(
            other_fam,
            receiver,
            arm="counterfactual_swap",
            alpha=0.25,
            require_same_family_counterfactual=True,
            max_wire_bytes=256,
            wire_bytes_override=256,
            strict_digest=True,
            request_id="lv1-test-cf-fam",
        )
        self.assertFalse(res_cf_fm.ok)
        self.assertIn(ilb.E_SSM_COUNTERFACTUAL_FAMILY_MISMATCH, res_cf_fm.error_codes)

        # Valid same-family counterfactual swap (different episode_id, same family_id) -> VALID!
        same_fam_other = _make_mock_snapshot("s-003", "ep-003", "lv1_clamp_fold", scale=1.0)
        res_cf_ok = ilb.validate_mamba2_ssm_state(
            same_fam_other,
            receiver,
            arm="counterfactual_swap",
            alpha=0.25,
            require_same_family_counterfactual=True,
            max_wire_bytes=256,
            wire_bytes_override=256,
            strict_digest=True,
            request_id="lv1-test-cf-valid",
        )
        self.assertTrue(res_cf_ok.ok, f"Expected VALID same-family cf: {res_cf_ok.error_codes} {res_cf_ok.detail}")

    def test_stratified_exact_test_ast_kwarg_parity_and_lattice_newline_guard(self) -> None:
        import ast
        import inspect
        import edit_curriculum as ec
        import lab_bridges.env_lockbox_bridge as elb
        import latent_v1_stage as lv1s
        import live_fork_rsi_runner as lfr
        import readiness_gate as rg

        # Stratified exact paired test + CMH cross-check on 14W:2L
        fam_of = {f"t{i}": f"f{i % 4}" for i in range(32)}
        base = {f"t{i}": (i < 10) for i in range(32)}
        cand = {f"t{i}": (i >= 2 and i < 24) for i in range(32)}  # 14 wins (10..23), 2 losses (0..1)
        res = lv1s.stratified_exact_paired_test(cand, base, fam_of)
        self.assertEqual(res["n10_wins"], 14)
        self.assertEqual(res["n01_losses"], 2)
        self.assertEqual(res["net_gain"], 12)
        self.assertLess(res["stratified_exact_p1"], 0.005)
        self.assertGreater(res["cmh_z"], 2.9)

        # AST syntax + kwarg parity on latent_v1_stage.py & latent_v1_engine.py
        mod_map = {"ec": ec, "ilb": ilb, "elb": elb, "lc": lc, "lv1": lv1, "lfr": lfr, "rg": rg}
        stage_src = (_RSI_DIR / "latent_v1_stage.py").read_text(encoding="utf-8")
        self.assertIn('print(dev_decision, end="", flush=True)', stage_src)
        self.assertIn('print(decision, end="", flush=True)', stage_src)
        tree = ast.parse(stage_src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in mod_map:
                self.assertTrue(
                    hasattr(mod_map[node.value.id], node.attr),
                    f"Missing attribute {node.value.id}.{node.attr} in latent_v1_stage.py",
                )
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if isinstance(node.func.value, ast.Name) and node.func.value.id in mod_map:
                    fn = getattr(mod_map[node.func.value.id], node.func.attr)
                    if callable(fn):
                        sig = inspect.signature(fn)
                        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
                        if not has_var_kw:
                            for kw in node.keywords:
                                if kw.arg is not None:
                                    self.assertIn(
                                        kw.arg,
                                        sig.parameters,
                                        f"Unknown kwarg {kw.arg!r} in call to {node.func.value.id}.{node.func.attr}",
                                    )
        # Verify latent_v1_engine.py parses cleanly and never assigns bool to LinearAttentionLayer.has_previous_state
        engine_src = (_RSI_DIR / "latent_v1_engine.py").read_text(encoding="utf-8")
        ast.parse(engine_src)
        self.assertNotIn("has_previous_state = True", engine_src)
        self.assertNotIn('getattr(sl, "has_previous_state"', engine_src)
        self.assertIn("def _copy_layer_meta(", engine_src)
        self.assertIn('"is_conv_states_initialized"', engine_src)
        self.assertIn('"is_recurrent_states_initialized"', engine_src)
        self.assertIn("dst_layer.is_initialized = True", engine_src)


if __name__ == "__main__":
    unittest.main()

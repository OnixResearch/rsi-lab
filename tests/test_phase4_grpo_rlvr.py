"""Unit, red-team, mathematical, and AST-parity tests for Phase-4 (`Nemotron-GRPO-v1`)."""

from __future__ import annotations

import ast
import hashlib
import inspect
from pathlib import Path
import re
import sys
import unittest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_RSI_DIR = _REPO_ROOT / "tools" / "nemotron-rsi"
for _p in (str(_RSI_DIR), str(_RSI_DIR / "lab_bridges"), str(_RSI_DIR / "weight_editor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import bootstrap_nemotron as bn  # noqa: E402
import edit_curriculum as ec  # noqa: E402
import grpo_trainer as gt  # noqa: E402
import held_out_retention as hor  # noqa: E402
import lab_bridges.env_lockbox_bridge as elb  # noqa: E402
import live_fork_rsi_runner as lfr  # noqa: E402
import phase3c_synthesis_tasks as p3c  # noqa: E402
import phase3d_synthesis_tasks as p3d  # noqa: E402
import phase4_grpo_stage as p4s  # noqa: E402
import phase4_rlvr_tasks as p4  # noqa: E402
import readiness_gate as rg  # noqa: E402
from lora_trainer import TrainerError  # noqa: E402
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


class TestPhase4GrpoRlvr(unittest.TestCase):
    def test_phase4_256_unique_zero_overlap_and_rule_kill(self) -> None:
        g1 = p4.build_p4_dev_grpo_g1(40)
        g2 = p4.build_p4_dev_grpo_g2(40)
        grd = p4.build_p4_dev_guard(48)
        evc = p4.build_p4_eval_confirm(128)
        all_tasks = g1 + g2 + grd + evc
        self.assertEqual(len(all_tasks), 256)

        for t in all_tasks:
            v = verify_noble_ssa(
                t.case.fixed_ssa,
                t.case.spec_fn,
                expected_params=t.num_params,
                public_vectors=t.pub_vecs,
                hidden_vectors=t.hid_vecs,
            )
            self.assertTrue(v.ok, f"Positive control failed on {t.task_id}: {v.err_code} {v.detail}")

        fps = {t.semantic_fingerprint for t in all_tasks}
        digests = {_alpha_sha(t.case.fixed_ssa) for t in all_tasks}
        self.assertEqual(len(fps), 256)
        self.assertEqual(len(digests), 256)

        self.assertTrue(set(p4.P4_OOF_FAMILIES).isdisjoint(set(p4.P4_FAMILIES)))
        self.assertTrue(set(p4.P4_ALL_FAMILIES).isdisjoint(set(p3d.P3D_ALL_FAMILIES)))
        self.assertTrue(set(p4.P4_ALL_FAMILIES).isdisjoint(set(p3c.P3C_FAMILIES)))
        p3_digests = {
            _alpha_sha(t.case.fixed_ssa)
            for t in (
                p3c.build_p3c_dev_rsi_g1(48)
                + p3c.build_p3c_dev_rsi_g2(48)
                + p3c.build_p3c_dev_guard(48)
                + p3c.build_p3c_eval_confirm(64)
                + p3d.build_p3d_dev_rsi_g1(96)
                + p3d.build_p3d_dev_rsi_g2(96)
                + p3d.build_p3d_dev_guard(48)
                + p3d.build_p3d_eval_confirm(128)
            )
        }
        self.assertTrue(digests.isdisjoint(p3_digests))

        oof_set = set(p4.P4_OOF_FAMILIES)
        self.assertEqual(sum(1 for t in evc if t.family in oof_set), 32)
        self.assertEqual(sum(1 for t in evc if t.family not in oof_set), 96)

        rk = p4.run_rule_kill_control(all_tasks)
        self.assertEqual(rk["passed"], 0)
        self.assertTrue(rk["rule_kill_ok"])

    def test_grpo_advantage_filtering_and_red_team_errors(self) -> None:
        recs = [
            {"group_id": "g_mix", "reward": 1.0, "finish_reason": "stop"},
            {"group_id": "g_mix", "reward": 0.0, "finish_reason": "stop"},
            {"group_id": "g_mix", "reward": 1.0, "finish_reason": "stop"},
            {"group_id": "g_mix", "reward": 0.0, "finish_reason": "stop"},
            {"group_id": "g_mix", "reward": 0.0, "finish_reason": "length"},
            {"group_id": "g_all_pass", "reward": 1.0, "finish_reason": "stop"},
            {"group_id": "g_all_pass", "reward": 1.0, "finish_reason": "stop"},
            {"group_id": "g_all_fail", "reward": 0.0, "finish_reason": "stop"},
            {"group_id": "g_all_fail", "reward": 0.0, "finish_reason": "stop"},
        ]
        kept, stats = gt.filter_and_attach_grpo_advantages(recs)
        self.assertEqual(stats["excluded_length_rollouts"], 1)
        self.assertEqual(stats["mixed_variance_groups"], 1)
        self.assertEqual(stats["all_pass_groups"], 1)
        self.assertEqual(stats["all_fail_groups"], 1)
        self.assertEqual(len(kept), 4)
        self.assertLess(abs(sum(r["advantage"] for r in kept)), 1e-6)
        self.assertGreater(kept[0]["advantage"], 0.99)
        self.assertLess(kept[1]["advantage"], -0.99)

        with self.assertRaises(TrainerError) as ctx_nb:
            gt.filter_and_attach_grpo_advantages([{"group_id": "g1", "reward": 0.5, "finish_reason": "stop"}])
        self.assertEqual(ctx_nb.exception.code, "E_GRPO_NON_BINARY_REWARD")

        with self.assertRaises(TrainerError) as ctx_ins:
            gt.validate_arm_rollout_count(kept, grad_accum=6, arm_id="frozen_g0_grpo")
        self.assertEqual(ctx_ins.exception.code, "E_GRPO_INSUFFICIENT_ROLLOUTS")

    def test_decoupled_is_grpo_surrogate_and_schulman_kl(self) -> None:
        lp_ref = [-0.5, -1.2, -0.3, -2.0]
        total, pg, kl = gt.compute_grpo_scalar_surrogate_and_kl(lp_ref, lp_ref, advantage=1.5)
        self.assertLess(abs(kl), 1e-12)
        self.assertLess(abs(pg - (-1.5)), 1e-12)
        self.assertLess(abs(total - (-1.5)), 1e-12)

        lp_beh = [-3.0, -3.0, -3.0, -3.0]
        total_is, pg_is, kl_is = gt.compute_grpo_scalar_surrogate_and_kl(
            lp_ref, lp_ref, advantage=1.0, logp_beh=lp_beh, is_weight_cap=2.0
        )
        self.assertLess(abs(kl_is), 1e-12)
        self.assertLess(abs(pg_is - (-2.0)), 1e-12)
        self.assertLess(abs(total_is - (-2.0)), 1e-12)

        lp_new = [-0.2, -0.9, -0.1, -1.5]
        _, _, kl_pos = gt.compute_grpo_scalar_surrogate_and_kl(lp_new, lp_ref, advantage=-1.0)
        self.assertGreater(kl_pos, 0.0)

        with self.assertRaises(TrainerError) as ctx_sh:
            gt.compute_grpo_scalar_surrogate_and_kl(lp_new, lp_ref[:-1], advantage=1.0)
        self.assertEqual(ctx_sh.exception.code, "E_GRPO_SHAPE_MISMATCH")

    def test_unbiased_uniform_reward_placebo_zero_mean_corr_and_red_team(self) -> None:
        mixed: list[dict[str, object]] = []
        for g in range(10):
            for k in range(6):
                mixed.append({
                    "group_id": f"g{g}",
                    "task_id": f"g{g}",
                    "reward": 1.0 if k < (1 + (g % 4)) else 0.0,
                    "advantage": 0.0,
                })

        corrs = []
        for s in range(200):
            out, meta = gt.build_reward_shuffled_placebo_rollouts(mixed, seed=1000 + s, min_mixed_groups=4)
            self.assertEqual(len(out), len(mixed))
            corrs.append(float(meta["realized_pearson_corr"]))
        mean_corr = sum(corrs) / len(corrs)
        self.assertLess(abs(mean_corr), 0.04, f"Expected unbiased E[corr] ~= 0.0, got {mean_corr:.4f}")

        with self.assertRaises(TrainerError) as ctx_pl:
            gt.build_reward_shuffled_placebo_rollouts(mixed[:12], seed=1, min_mixed_groups=4)
        self.assertEqual(ctx_pl.exception.code, "E_PLACEBO_NO_VARIANCE")

    def test_phase4_single_cap_and_ast_kwarg_parity(self) -> None:
        self.assertEqual(p4.P4_UNIFIED_MAX_TOKENS, 768)
        self.assertFalse(p4.P4_UNIFIED_ENABLE_THINKING)
        self.assertEqual(p4.P4_NEMOTRON_THINK_OPEN_ID, 12)
        self.assertEqual(p4.P4_NEMOTRON_THINK_CLOSE_ID, 13)
        self.assertEqual(p4s.DEFAULT_EXACT_S1, 24)
        self.assertEqual(p4s.DEFAULT_EXACT_S2, 20)

        mod_map = {
            "bn": bn,
            "ec": ec,
            "elb": elb,
            "gt": gt,
            "hor": hor,
            "lfr": lfr,
            "p4": p4,
            "rg": rg,
        }
        src = (_RSI_DIR / "phase4_grpo_stage.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in mod_map:
                mod = mod_map[node.value.id]
                self.assertTrue(
                    hasattr(mod, node.attr), f"Missing attribute {node.value.id}.{node.attr} in phase4_grpo_stage.py"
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

    def test_trainer_merge_and_budget_kwarg_parity_plus_pure_e2e(self) -> None:
        import clone_manager as cm
        import pnull_wiseft as pw

        # AST kwarg-parity audit on BOTH grpo_trainer.py and lora_trainer.py against real helper signatures!
        fn_map = {
            "build_pca_basis_from_gram": pw.build_pca_basis_from_gram,
            "wiseft_merge_bf16": pw.wiseft_merge_bf16,
            "summarize_and_check_budgets": pw.summarize_and_check_budgets,
            "apply_shard_edits": cm.apply_shard_edits,
        }
        for fname in ("grpo_trainer.py", "lora_trainer.py"):
            tree = ast.parse((_RSI_DIR / "weight_editor" / fname).read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in fn_map:
                    sig = inspect.signature(fn_map[node.func.id])
                    for kw in node.keywords:
                        if kw.arg is not None:
                            self.assertIn(
                                kw.arg,
                                sig.parameters,
                                f"{fname}: unknown kwarg {kw.arg!r} in call to {node.func.id}",
                            )

        # End-to-end pure-backend PCA basis -> wiseft_merge_bf16 -> summarize_and_check_budgets check
        gram = [[2.0, 0.5, 0.0], [0.5, 1.5, 0.1], [0.0, 0.1, 0.5]]
        b_res = pw.build_pca_basis_from_gram(gram, energy_keep=0.9, max_rows=2, backend="pure")
        w_base = [[1.0, -0.5, 0.25], [0.5, 0.75, -0.25]]
        delta_w = [[0.01, -0.02, 0.03], [-0.01, 0.02, -0.01]]
        w_new, stats = pw.wiseft_merge_bf16(
            w_base, delta_w, basis=b_res, merge_scale=1.0, tensor_name="test.weight", max_rel_param_drift=0.5, backend="pure"
        )
        summary = pw.summarize_and_check_budgets([stats], max_delta_frob_budget=10.0, max_rel_param_drift=0.5)
        self.assertEqual(len(w_new), 2)
        self.assertGreater(summary["total_delta_frob"], 0.0)

    def test_lattice_decision_stdout_has_no_trailing_newline(self) -> None:
        # Regression guard: Lattice `eq:PROMOTE` / `eq:HOLD` compares raw stdout without stripping `\n`.
        for fname in ("phase3c_stage.py", "phase3d_stage.py", "phase4_grpo_stage.py"):
            src = (_RSI_DIR / fname).read_text(encoding="utf-8")
            self.assertIn('print(decision, end="", flush=True)', src, f"{fname} must emit decision without trailing newline")
            self.assertNotIn("print(decision, flush=True)", src, f"{fname} emits trailing newline breaking Lattice eq:")


if __name__ == "__main__":
    unittest.main()

"""Unit, red-team, Dr. GRPO math, and AST kwarg parity tests for `Nemotron-Think-RLVR-v1` (Phase-5)."""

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
from lora_trainer import TrainerError  # noqa: E402
import phase5_think_stage as p5s  # noqa: E402
import phase5_think_tasks as p5  # noqa: E402
import readiness_gate as rg  # noqa: E402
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


class TestPhase5ThinkRlvr(unittest.TestCase):
    def test_192_tasks_unique_valid_zero_overlap_and_rule_kill(self) -> None:
        g1 = p5.build_p5_dev_grpo_g1(32)
        g2 = p5.build_p5_dev_grpo_g2(32)
        grd = p5.build_p5_dev_guard(32)
        evl = p5.build_p5_eval_confirm(96)
        all_t = g1 + g2 + grd + evl
        self.assertEqual(len(all_t), 192)

        dev_fams = {t.family for t in (g1 + g2 + grd)}
        self.assertTrue(dev_fams.isdisjoint(set(p5.P5_OOF_FAMILIES)))
        eval_oof = [t for t in evl if t.family in set(p5.P5_OOF_FAMILIES)]
        self.assertEqual(len(eval_oof), 24)

        for t in all_t:
            v = verify_noble_ssa(
                t.case.fixed_ssa,
                t.case.spec_fn,
                expected_params=t.num_params,
                public_vectors=t.pub_vecs,
                hidden_vectors=t.hid_vecs,
            )
            self.assertTrue(v.ok, f"Fixed SSA failed on {t.task_id}: {v.err_code} {v.detail}")

        self.assertEqual(len({t.semantic_fingerprint for t in all_t}), 192)
        self.assertEqual(len({_alpha_sha(t.case.fixed_ssa) for t in all_t}), 192)

        rk = p5.run_rule_kill_control(all_t)
        self.assertEqual(rk["passed"], 0)
        self.assertTrue(rk["rule_kill_ok"])

    def test_plan_cot_extractor_red_team_cases(self) -> None:
        # 1. Commented fn sketch inside // PLAN must NOT shadow real emitted fn
        raw1 = (
            "// Draft: fn foo(%a: i64) -> i64 { ret %bad }\n"
            "// Step 1: add 1\n"
            "fn foo(%a: i64) -> i64 {\n"
            "  %t0 = i64.add %a, 1\n"
            "  ret %t0\n"
            "}\n"
        )
        ext1 = p5.extract_plan_cot_ssa(raw1)
        self.assertNotIn("%bad", ext1)
        self.assertIn("%t0 = i64.add %a, 1", ext1)

        # 2. Dual code fences (plan fence + final fn fence) -> takes LAST fn fence
        raw2 = (
            "```text\n// PLAN: compute a + b\n```\n"
            "```ssa\nfn bar(%a: i64, %b: i64) -> i64 {\n  %s = i64.add %a, %b\n  ret %s\n}\n```"
        )
        ext2 = p5.extract_plan_cot_ssa(raw2)
        self.assertTrue(ext2.startswith("fn bar("))

        # 3. Self-correction draft fn + final fn -> takes LAST fn block
        raw3 = (
            "fn baz(%a: i64) -> i64 {\n  ret %wrong\n}\n"
            "// Wait, fix:\n"
            "fn baz(%a: i64) -> i64 {\n  %r = i64.neg %a\n  ret %r\n}\n"
        )
        ext3 = p5.extract_plan_cot_ssa(raw3)
        self.assertNotIn("%wrong", ext3)
        self.assertIn("i64.neg %a", ext3)

    def test_dr_grpo_matched_denominator_unweighted_kl_and_placebo_corr_red_team(self) -> None:
        # M2: Dr. GRPO std-free advantages (1/6 group must NOT explode to +2.236)
        adv_dr = gt.compute_group_advantages([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], std_normalize=False)
        self.assertAlmostEqual(adv_dr[0], 5.0 / 6.0, places=6)
        self.assertAlmostEqual(sum(adv_dr), 0.0, places=9)

        # M2 & M6: Effective per-token KL/PG ratio is strictly length-invariant AND KL is unweighted by w_is!
        lp_ref = [-1.0] * 10
        lp_new = [-1.2] * 10
        lp_beh = [-3.0] * 10  # triggers w_is = 2.0 cap
        _, pg_s, kl_s = gt.compute_grpo_scalar_surrogate_and_kl(
            lp_new, lp_ref, advantage=0.5, logp_beh=lp_beh, kl_beta=0.015, is_weight_cap=2.0, dr_grpo_norm_len=384.0
        )
        _, pg_l, kl_l = gt.compute_grpo_scalar_surrogate_and_kl(
            lp_new * 4, lp_ref * 4, advantage=0.5, logp_beh=lp_beh * 4, kl_beta=0.015, is_weight_cap=2.0, dr_grpo_norm_len=384.0
        )
        # Scaling length 4x scales BOTH pg and kl by exact 4.0x (zero length hacking!)
        self.assertAlmostEqual(pg_l / pg_s, 4.0, places=9)
        self.assertAlmostEqual(kl_l / kl_s, 4.0, places=9)
        # KL must be identical with vs without logp_beh (M6 unweighted KL!)
        _, _, kl_on = gt.compute_grpo_scalar_surrogate_and_kl(
            lp_new, lp_ref, advantage=0.5, logp_beh=None, kl_beta=0.015, dr_grpo_norm_len=384.0
        )
        self.assertAlmostEqual(kl_s, kl_on, places=12)

        # M5: Deterministic placebo correlation guard + exact E_PLACEBO_CORR_EXCEEDED red-team
        mixed = []
        for g in range(8):
            for k in range(6):
                mixed.append({"group_id": f"g{g}", "task_id": f"g{g}", "reward": 1.0 if k < 2 else 0.0, "advantage": 0.0})
        out, meta = gt.build_reward_shuffled_placebo_rollouts(
            mixed, seed=20261206, min_mixed_groups=4, std_normalize=False, max_abs_corr=0.15, max_seed_tries=32
        )
        self.assertEqual(len(out), 48)
        self.assertLessEqual(abs(float(meta["realized_advantage_pearson_corr"])), 0.15)

        with self.assertRaises(TrainerError) as ctx:
            gt.build_reward_shuffled_placebo_rollouts(
                mixed, seed=20261206, min_mixed_groups=4, std_normalize=False, max_abs_corr=-0.1, max_seed_tries=2
            )
        self.assertEqual(ctx.exception.code, "E_PLACEBO_CORR_EXCEEDED")

    def test_ast_kwarg_parity_and_lattice_newline_guards(self) -> None:
        mod_map = {"bn": bn, "ec": ec, "elb": elb, "gt": gt, "hor": hor, "lfr": lfr, "p5": p5, "rg": rg}
        src = (_RSI_DIR / "phase5_think_stage.py").read_text(encoding="utf-8")
        self.assertIn('print(decision, end="", flush=True)', src)
        self.assertIn('"return_token_ids": True', src)
        self.assertIn("p5.P5_UNIFIED_MAX_TOKENS", src)
        self.assertIn("extract_plan_cot_ssa", src)

        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in mod_map:
                self.assertTrue(
                    hasattr(mod_map[node.value.id], node.attr),
                    f"Missing attribute {node.value.id}.{node.attr} in phase5_think_stage.py",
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


if __name__ == "__main__":
    unittest.main()

"""Unit and red-team tests for Multi-Domain Parameterized Skill-Family Open-Ended RSI."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools" / "nemotron-rsi"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import open_ended_multidomain as oem  # noqa: E402


class TestOpenEndedMultidomain(unittest.TestCase):
    def test_red_team_python_ast_rejects_unsafe_imports_calls_and_dunders(self) -> None:
        bad = [
            ("import os\ndef solve(data, a, b): return 0\n", "E_PY_FORBIDDEN_IMPORT"),
            ("from subprocess import run\ndef solve(data, a, b): return 0\n", "E_PY_FORBIDDEN_IMPORT"),
            ("def solve(data, a, b): return eval('1+1')\n", "E_PY_FORBIDDEN_CALL"),
            ("def solve(data, a, b): return ().__class__\n", "E_PY_DUNDER_ATTR"),
            ("def helper(x): return x\n", "E_PY_MISSING_SOLVE_FN"),
        ]
        for src, code in bad:
            ok, err = oem.validate_python_algo_ast(src)
            self.assertFalse(ok, msg=f"expected fail for {code}")
            self.assertTrue(err.startswith(code), msg=f"got {err}, expected {code}")

    def test_parse_and_expand_python_family_verifies_6_variants_and_rejects_trivial(self) -> None:
        # Genuine parameter-sensitive algorithmic family (weighted DP / rolling mix)
        good_raw = (
            "<think>Drafting algorithm...</think>\n"
            "SPEC: Given integer list data and parameters param_a and param_b, iterate over each value x "
            "at index i, compute step = (x * (param_a + (i % 3))) ^ (acc // 2), accumulate modulo "
            "(1000003 + param_b * 17), and return the final integer accumulator.\n"
            "```python\n"
            "def solve(data, param_a, param_b):\n"
            "    mod = 1000003 + param_b * 17\n"
            "    acc = param_a * 7 + param_b\n"
            "    for i, x in enumerate(data):\n"
            "        step = (x * (param_a + (i % 3))) ^ (acc >> 1)\n"
            "        acc = (acc + step + i * param_b) % mod\n"
            "    return int(acc)\n"
            "```\n"
        )
        variants, err = oem.parse_and_expand_python_family(
            good_raw,
            domain="py_dynamic_programming",
            family_id="ep8_py_dp_01",
            seed=20285001,
            n_variants=6,
        )
        self.assertEqual(err, "OK")
        self.assertEqual(len(variants), 6)
        # Re-verify variant 0 passes sandbox against its own labeled test cases
        v0 = variants[0]
        res = oem.run_python_algo_in_sandbox(
            source=v0.reference_code,
            cases=v0.cases_json,
            param_a=v0.param_a,
            param_b=v0.param_b,
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["cases_passed"], 12)

        # Split into 3 DEV / 2 EVAL / 1 ANCHOR with zero task_id overlap
        dev, ev, anc = oem.split_family_variants_disjoint([[v.to_dict() for v in variants]])
        self.assertEqual((len(dev), len(ev), len(anc)), (3, 2, 1))
        ids = [r["task_id"] for r in dev + ev + anc]
        self.assertEqual(len(ids), len(set(ids)))

        # Anti-triviality: constant output rejected fail-closed!
        const_raw = (
            "SPEC: Return a fixed constant integer independent of the data list and parameters for testing.\n"
            "```python\n"
            "def solve(data, param_a, param_b):\n"
            "    return 42\n"
            "```\n"
        )
        v_bad, err_bad = oem.parse_and_expand_python_family(
            const_raw, domain="py_bitvec_codec", family_id="bad_const", seed=1
        )
        self.assertEqual(v_bad, [])
        self.assertEqual(err_bad, "E_PY_TRIVIAL_CONST_OUTPUT")

        # Parameter-insensitivity: ignores param_a & param_b -> rejected fail-closed!
        insens_raw = (
            "SPEC: Return the sum of all elements in the input data list ignoring both parameters completely.\n"
            "```python\n"
            "def solve(data, param_a, param_b):\n"
            "    return sum(data)\n"
            "```\n"
        )
        v_ins, err_ins = oem.parse_and_expand_python_family(
            insens_raw, domain="py_bitvec_codec", family_id="bad_insens", seed=2
        )
        self.assertEqual(v_ins, [])
        self.assertEqual(err_ins, "E_PY_PARAM_INSENSITIVE")

    def test_expand_noble_family_variants_and_prior_safe_thresholds(self) -> None:
        base_rs = (
            "/// @pre readable_const 0 32\n"
            "/// @pre arg_bounds 1 0 32\n"
            "pub fn noble_fam_01(buf: &[u8], len: u64) -> i64 {\n"
            "    let P_A: u64 = 17u64;\n"
            "    let P_B: u64 = 5u64;\n"
            "    let mut acc: u64 = P_A;\n"
            "    for i in 0u64..len {\n"
            "        acc = acc.wrapping_mul(P_B).wrapping_add(buf[i & 31u64] as u64);\n"
            "    }\n"
            "    return acc as i64;\n"
            "}\n"
        )
        vars_out = oem.expand_noble_family_variants(
            base_spec="Fold len bytes with P_A=17u64 and P_B=5u64.",
            base_source=base_rs,
            base_fn_name="noble_fam_01",
            param_pairs=[(11, 3), (29, 7), (43, 13)],
        )
        self.assertEqual(len(vars_out), 3)
        self.assertIn("let P_A: u64 = 29u64;", vars_out[1]["source"])
        self.assertIn("let P_B: u64 = 7u64;", vars_out[1]["source"])
        # Regression: SPEC must NEVER contradict variant P_A/P_B values!
        self.assertNotIn("P_A=17u64", vars_out[1]["spec"])
        self.assertNotIn("P_B=5u64", vars_out[1]["spec"])
        self.assertIn("P_A=29u64", vars_out[1]["spec"])
        self.assertIn("P_B=7u64", vars_out[1]["spec"])

        # Prior-safe slot thresholds prevent new slots 8..10 from poaching prior prompts!
        prior_scores = [
            [0.80, 0.20, 0.10, 0.05, 0.05, 0.05, 0.05, 0.05, 0.42, 0.15],
            [0.10, 0.75, 0.10, 0.05, 0.05, 0.05, 0.05, 0.05, 0.35, 0.51],
        ]
        taus = oem.compute_prior_safe_slot_thresholds(
            prior_score_rows=prior_scores, k_before=8, k_after=10, base_tau=0.22, margin=0.03
        )
        self.assertEqual(taus[8], 0.45)
        self.assertEqual(taus[9], 0.54)

    def test_router_slot_thresholds_protect_prior_slots_and_roundtrip_json(self) -> None:
        import routed_skill_router as rsr

        r = rsr.UnsupervisedSkillRouter(
            k=3,
            idf={"alpha": 2.0, "beta": 2.0, "gamma": 2.0},
            centroids=[{"alpha": 1.0}, {"beta": 1.0}, {"alpha": 0.6, "gamma": 0.8}],
            threshold_tau=0.2,
            admitted_clusters=[0, 1, 2],
            adapter_names={0: "g1_a", 1: "g2_b", 2: "g3_new"},
            normalize_centroids=False,
        )
        # Protect new slot 2 with high prior-safe threshold 0.90
        r_safe = r.with_slot_thresholds({2: 0.90})
        # Prompt matching prior slot 0 ("alpha") should NEVER route to slot 2!
        dec_prior = r_safe.route("alpha")
        self.assertEqual(dec_prior.cluster_id, 0)
        self.assertEqual(dec_prior.adapter_name, "g1_a")
        # Round-trip serialization preserves slot_thresholds
        r_reloaded = rsr.UnsupervisedSkillRouter.from_dict(r_safe.to_dict())
        self.assertEqual(r_reloaded.slot_thresholds, {2: 0.90})
        # With empty slot_thresholds, JSON omits key for backward compatibility
        self.assertNotIn("slot_thresholds", r.to_dict())

    def test_cross_family_deranged_placebo_never_leaks_same_family_variants(self) -> None:
        rows = [
            {"task_id": "famA_v00", "modality": "noble_v3", "domain": "wire", "prompt": "p0", "completion": "cA0"},
            {"task_id": "famA_v01", "modality": "noble_v3", "domain": "wire", "prompt": "p1", "completion": "cA1"},
            {"task_id": "famA_v02", "modality": "noble_v3", "domain": "wire", "prompt": "p2", "completion": "cA2"},
            {"task_id": "famB_v00", "modality": "python_algo_verified", "domain": "dp", "prompt": "p3", "completion": "cB0"},
            {"task_id": "famB_v01", "modality": "python_algo_verified", "domain": "dp", "prompt": "p4", "completion": "cB1"},
        ]
        pl = oem.build_cross_family_deranged_placebo(rows)
        self.assertEqual(len(pl), len(rows))
        for item in pl:
            self.assertNotEqual(item["family_id"], item["donor_family_id"])
            if item["family_id"] == "famA":
                self.assertTrue(item["completion"].startswith("cB"))
            else:
                self.assertTrue(item["completion"].startswith("cA"))

    def test_dev_slot_preflight_prefers_zero_loss_winners_and_rejects_regressors(self) -> None:
        # Case 1: prefer strict zero-loss winners (`wins > 0 and losses == 0`) over noisy slots
        stats1 = {
            8: {"n": 6, "wins": 2, "losses": 0},
            9: {"n": 6, "wins": 2, "losses": 1},
            10: {"n": 6, "wins": 0, "losses": 2},
            11: {"n": 6, "wins": 1, "losses": 0},
        }
        self.assertEqual(oem.select_admitted_slots_from_dev_preflight(stats1), [8, 11])
        # Case 2: if no zero-loss winner, admit strictly net-positive slots (`wins > losses`)
        stats2 = {
            8: {"n": 6, "wins": 3, "losses": 1},
            9: {"n": 6, "wins": 1, "losses": 1},
            10: {"n": 6, "wins": 0, "losses": 1},
        }
        self.assertEqual(oem.select_admitted_slots_from_dev_preflight(stats2), [8])
        # Case 3: if all regress (`losses > 0` and `wins <= losses`), admit NONE (fail-closed!)
        stats3 = {
            8: {"n": 6, "wins": 0, "losses": 1},
            9: {"n": 6, "wins": 1, "losses": 2},
        }
        self.assertEqual(oem.select_admitted_slots_from_dev_preflight(stats3), [])

    def test_train_eval_prompt_and_fence_parity(self) -> None:
        import open_ended_rsi_stage as oers

        raw_p = "SPEC: compute shortest path"
        p_py = oers._format_frontier_user_prompt(raw_p, "python_algo_verified")
        self.assertIn("Python algorithm engineer", p_py)
        # Idempotent if formatted twice
        self.assertEqual(oers._format_frontier_user_prompt(p_py, "python_algo_verified"), p_py)
        c_py = oers._format_fenced_completion("def solve(data, a, b):\n    return 0", "python_algo_verified")
        self.assertTrue(c_py.startswith("```python\n"))
        self.assertTrue(c_py.endswith("\n```"))
        c_rs = oers._format_fenced_completion("pub fn f() -> i64 { 0 }", "noble_v3")
        self.assertTrue(c_rs.startswith("```rust\n"))


if __name__ == "__main__":
    unittest.main()

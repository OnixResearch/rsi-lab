"""Unit tests for 100x RSI v5 (Breakthrough Edition): Zero-Gradient `scale_1.25` Weight Surgery Extrapolation."""

from __future__ import annotations

import ast
import builtins
import inspect
from pathlib import Path
import sys
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "tools" / "nemotron-rsi"))

from logit_margin_probe import LogitProbePair, ProbeVerdict
import routed_skill_trainer as rst


def _make_probe_pairs() -> list[LogitProbePair]:
    return [
        LogitProbePair("dev_t0", "prompt_0", "good_0", "bad_0", is_antipattern=False),
        LogitProbePair("dev_t1", "prompt_1", "good_1", "bad_1", is_antipattern=False),
        LogitProbePair("dev_t2", "prompt_2", "good_2", "bad_2", is_antipattern=False),
        LogitProbePair("anti_for_while", "anti_p0", "anti_good_0", "anti_bad_0", is_antipattern=True),
        LogitProbePair("anti_bitand", "anti_p1", "anti_good_1", "anti_bad_1", is_antipattern=True),
    ]


def _make_synthetic_states(seed: int = 20261231) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], list[str], int, int, int]:
    rng = np.random.default_rng(seed)
    r, d_in, d_out = 8, 32, 24
    mods = [
        "base_model.model.backbone.layers.26.mixer.q_proj",
        "base_model.model.backbone.layers.27.mixer.shared_experts.up_proj",
    ]
    init_sd: dict[str, np.ndarray] = {}
    trained_sd: dict[str, np.ndarray] = {}
    for mod in mods:
        init_a = rng.normal(0.0, 0.1, size=(r, d_in))
        init_b = rng.normal(0.0, 0.1, size=(d_out, r))
        delta_u, _ = np.linalg.qr(rng.normal(size=(d_out, r)))
        delta_v, _ = np.linalg.qr(rng.normal(size=(d_in, r)))
        s_vals = np.array([2.0, 1.2, 0.6, 0.15, 0.05, 0.02, 0.01, 0.005])
        tr_a = (np.sqrt(s_vals)[:, None] * delta_v.T) + 0.25 * init_a
        tr_b = (delta_u * np.sqrt(s_vals)[None, :]) + 0.25 * init_b
        init_sd[f"{mod}.lora_A.weight"] = init_a
        init_sd[f"{mod}.lora_B.weight"] = init_b
        trained_sd[f"{mod}.lora_A.weight"] = tr_a
        trained_sd[f"{mod}.lora_B.weight"] = tr_b
    return init_sd, trained_sd, mods, r, d_in, d_out


class TestV5TrainerSurgeryExtrapolation(unittest.TestCase):
    def test_build_weight_surgery_candidates_default_and_extrapolation_counts_exact_dw_and_metrics(self) -> None:
        init_sd, trained_sd, mods, r, d_in, d_out = _make_synthetic_states()
        zero_init = {
            k: (np.zeros_like(v) if k.endswith(".lora_B.weight") else v.copy())
            for k, v in init_sd.items()
        }

        # Default (include_extrapolation=False): exact 4 (with init) / 3 (without init or zero init)
        metrics_default_init: dict[str, dict[str, object]] = {}
        cands_default_init = rst.build_weight_surgery_candidates(
            init_sd,
            trained_sd,
            metrics_out=metrics_default_init,
            include_extrapolation=False,
        )
        self.assertEqual(
            [n for n, _ in cands_default_init],
            ["raw_trained", "scale_0.75", "ortho_stack_b1.0", "svd_denoise_0.92"],
        )
        self.assertEqual(len(cands_default_init), 4)
        self.assertNotIn("scale_1.25", metrics_default_init)

        cands_default_none = rst.build_weight_surgery_candidates(None, trained_sd, include_extrapolation=False)
        self.assertEqual(
            [n for n, _ in cands_default_none],
            ["raw_trained", "scale_0.75", "svd_denoise_0.92"],
        )
        self.assertEqual(len(cands_default_none), 3)

        cands_default_zero = rst.build_weight_surgery_candidates(zero_init, trained_sd, include_extrapolation=False)
        self.assertEqual([n for n, _ in cands_default_zero], ["raw_trained", "scale_0.75", "svd_denoise_0.92"])

        # Enabled (include_extrapolation=True): exact 5 (with init) / 4 (without init or zero init)
        metrics_ext_init: dict[str, dict[str, object]] = {}
        cands_ext_init = rst.build_weight_surgery_candidates(
            init_sd,
            trained_sd,
            metrics_out=metrics_ext_init,
            include_extrapolation=True,
        )
        self.assertEqual(
            [n for n, _ in cands_ext_init],
            ["raw_trained", "scale_0.75", "scale_1.25", "ortho_stack_b1.0", "svd_denoise_0.92"],
        )
        self.assertEqual(len(cands_ext_init), 5)

        metrics_ext_none: dict[str, dict[str, object]] = {}
        cands_ext_none = rst.build_weight_surgery_candidates(
            None,
            trained_sd,
            metrics_out=metrics_ext_none,
            include_extrapolation=True,
        )
        self.assertEqual(
            [n for n, _ in cands_ext_none],
            ["raw_trained", "scale_0.75", "scale_1.25", "svd_denoise_0.92"],
        )
        self.assertEqual(len(cands_ext_none), 4)

        cands_ext_zero = rst.build_weight_surgery_candidates(zero_init, trained_sd, include_extrapolation=True)
        self.assertEqual(
            [n for n, _ in cands_ext_zero],
            ["raw_trained", "scale_0.75", "scale_1.25", "svd_denoise_0.92"],
        )

        # Verify cold-start exact 1.25 * dW_raw AND warm-start delta projection (-0.25 * W_init + 1.25 * W_raw)
        cand_none = dict(cands_ext_none)
        cand_init = dict(cands_ext_init)
        for mod in mods:
            ka, kb = f"{mod}.lora_A.weight", f"{mod}.lora_B.weight"
            a_raw, b_raw = cand_none["raw_trained"][ka], cand_none["raw_trained"][kb]
            a_125, b_125 = cand_none["scale_1.25"][ka], cand_none["scale_1.25"][kb]
            self.assertEqual(a_125.shape, (r, d_in))
            self.assertEqual(b_125.shape, (d_out, r))
            self.assertTrue(np.all(np.isfinite(a_125)) and np.all(np.isfinite(b_125)))
            np.testing.assert_allclose(a_125, a_raw, rtol=0.0, atol=0.0)
            np.testing.assert_allclose(b_125, 1.25 * b_raw, rtol=1e-12, atol=1e-12)
            dw_raw = b_raw @ a_raw
            np.testing.assert_allclose(b_125 @ a_125, 1.25 * dw_raw, rtol=1e-10, atol=1e-10)
            dw_init = init_sd[kb] @ init_sd[ka]
            u_t, s_t, vt_t = np.linalg.svd(-0.25 * dw_init + 1.25 * dw_raw, full_matrices=False)
            dw_125_init = cand_init["scale_1.25"][kb] @ cand_init["scale_1.25"][ka]
            np.testing.assert_allclose(dw_125_init, (u_t[:, :r] * s_t[:r]) @ vt_t[:r, :], rtol=1e-9, atol=1e-9)

        expected_s125_metrics = {
            "orth_fraction": 1.0,
            "rank_energy_retained": 1.0,
            "dw_cosine": 1.0,
            "modules_count": len(mods),
        }
        self.assertEqual(metrics_ext_init["scale_1.25"], expected_s125_metrics)
        self.assertEqual(metrics_ext_none["scale_1.25"], expected_s125_metrics)

        # Keyword-only parameter contract check
        sig = inspect.signature(rst.build_weight_surgery_candidates)
        param = sig.parameters["include_extrapolation"]
        self.assertEqual(param.kind, inspect.Parameter.KEYWORD_ONLY)
        self.assertIs(param.default, False)

    def test_antipattern_first_picks_scale_125_when_clean_and_stronger_margin(self) -> None:
        pairs = _make_probe_pairs()
        parent_scores = {
            ("prompt_0", "good_0"): -1.0,
            ("prompt_0", "bad_0"): -1.0,
            ("prompt_1", "good_1"): -1.0,
            ("prompt_1", "bad_1"): -1.0,
            ("prompt_2", "good_2"): -1.0,
            ("prompt_2", "bad_2"): -1.0,
            ("anti_p0", "anti_good_0"): -0.5,
            ("anti_p0", "anti_bad_0"): -2.0,
            ("anti_p1", "anti_good_1"): -0.5,
            ("anti_p1", "anti_bad_1"): -2.0,
        }
        cand_table: dict[str, dict[tuple[str, str], float]] = {
            "raw_trained": parent_scores
            | {
                ("anti_p0", "anti_bad_0"): -2.02,
                ("anti_p1", "anti_bad_1"): -2.01,
                ("prompt_0", "good_0"): -0.80,
                ("prompt_1", "good_1"): -0.80,
                ("prompt_2", "good_2"): -0.80,
            },
            "scale_0.75": parent_scores
            | {
                ("anti_p0", "anti_bad_0"): -2.01,
                ("anti_p1", "anti_bad_1"): -2.00,
                ("prompt_0", "good_0"): -0.86,
                ("prompt_1", "good_1"): -0.86,
                ("prompt_2", "good_2"): -0.86,
            },
            "scale_1.25": parent_scores
            | {
                ("anti_p0", "anti_bad_0"): -1.96,  # +0.04 <= 0.15 -> clean!
                ("anti_p1", "anti_bad_1"): -1.98,  # +0.02 <= 0.15 -> clean!
                ("prompt_0", "good_0"): -0.72,     # +0.28 task margin -> WINNER!
                ("prompt_1", "good_1"): -0.72,
                ("prompt_2", "good_2"): -0.72,
            },
            "ortho_stack_b1.0": parent_scores
            | {
                ("anti_p0", "anti_bad_0"): -2.03,
                ("anti_p1", "anti_bad_1"): -2.02,
                ("prompt_0", "good_0"): -0.82,
                ("prompt_1", "good_1"): -0.82,
                ("prompt_2", "good_2"): -0.82,
            },
            "svd_denoise_0.92": parent_scores
            | {
                ("anti_p0", "anti_bad_0"): -2.01,
                ("anti_p1", "anti_bad_1"): -2.01,
                ("prompt_0", "good_0"): -0.84,
                ("prompt_1", "good_1"): -0.84,
                ("prompt_2", "good_2"): -0.84,
            },
        }

        def _score(cname: str, keys: list[tuple[str, str]] | tuple[tuple[str, str], ...]) -> dict[tuple[str, str], float]:
            return {k: cand_table[cname][k] for k in keys}

        res = rst.evaluate_surgery_candidates_antipattern_first(
            ["raw_trained", "scale_0.75", "scale_1.25", "ortho_stack_b1.0", "svd_denoise_0.92"],
            pairs,
            parent_scores,
            _score,
            min_mean_delta_margin=0.02,
            max_antipattern_logp_shift=0.15,
        )

        self.assertEqual(res.best_name, "scale_1.25")
        self.assertEqual(res.selection_reason, "selected_highest_margin_non_poisoned")
        self.assertFalse(res.all_early_pruned_fallback)
        self.assertEqual(res.best_summary.antipattern_inflations, 0)
        self.assertEqual(res.best_summary.verdict, ProbeVerdict.PASS)
        self.assertEqual(res.best_summary.pair_count, 5)
        self.assertEqual({n: ep for n, _, ep in res.candidate_results}["scale_1.25"], False)

    def test_antipattern_first_immediately_early_prunes_scale_125_on_antipattern_inflation(self) -> None:
        pairs = _make_probe_pairs()
        parent_scores = {
            ("prompt_0", "good_0"): -1.0,
            ("prompt_0", "bad_0"): -1.0,
            ("prompt_1", "good_1"): -1.0,
            ("prompt_1", "bad_1"): -1.0,
            ("prompt_2", "good_2"): -1.0,
            ("prompt_2", "bad_2"): -1.0,
            ("anti_p0", "anti_good_0"): -0.5,
            ("anti_p0", "anti_bad_0"): -2.0,
            ("anti_p1", "anti_good_1"): -0.5,
            ("anti_p1", "anti_bad_1"): -2.0,
        }
        cand_table: dict[str, dict[tuple[str, str], float]] = {
            "raw_trained": parent_scores
            | {
                ("anti_p0", "anti_bad_0"): -1.95,
                ("anti_p1", "anti_bad_1"): -1.98,
                ("prompt_0", "good_0"): -0.75,
                ("prompt_1", "good_1"): -0.75,
                ("prompt_2", "good_2"): -0.75,
            },
            "scale_0.75": parent_scores
            | {
                ("anti_p0", "anti_bad_0"): -2.02,
                ("anti_p1", "anti_bad_1"): -2.01,
                ("prompt_0", "good_0"): -0.85,
                ("prompt_1", "good_1"): -0.85,
                ("prompt_2", "good_2"): -0.85,
            },
            "scale_1.25": parent_scores
            | {
                ("anti_p0", "anti_bad_0"): -1.70,  # +0.30 > 0.15 -> MUST early-prune immediately!
                ("anti_p1", "anti_bad_1"): -1.99,
                ("prompt_0", "good_0"): -0.05,     # huge tempting task margin must NEVER be scored!
                ("prompt_1", "good_1"): -0.05,
                ("prompt_2", "good_2"): -0.05,
            },
            "ortho_stack_b1.0": parent_scores
            | {
                ("anti_p0", "anti_bad_0"): -2.05,
                ("anti_p1", "anti_bad_1"): -2.00,
                ("prompt_0", "good_0"): -0.82,
                ("prompt_1", "good_1"): -0.82,
                ("prompt_2", "good_2"): -0.82,
            },
            "svd_denoise_0.92": parent_scores
            | {
                ("anti_p0", "anti_bad_0"): -2.00,
                ("anti_p1", "anti_bad_1"): -2.00,
                ("prompt_0", "good_0"): -0.83,
                ("prompt_1", "good_1"): -0.83,
                ("prompt_2", "good_2"): -0.83,
            },
        }
        calls: list[tuple[str, list[tuple[str, str]]]] = []

        def _score(cname: str, keys: list[tuple[str, str]] | tuple[tuple[str, str], ...]) -> dict[tuple[str, str], float]:
            key_list = list(keys)
            calls.append((cname, key_list))
            return {k: cand_table[cname][k] for k in key_list}

        res = rst.evaluate_surgery_candidates_antipattern_first(
            ["raw_trained", "scale_0.75", "scale_1.25", "ortho_stack_b1.0", "svd_denoise_0.92"],
            pairs,
            parent_scores,
            _score,
            min_mean_delta_margin=0.02,
            max_antipattern_logp_shift=0.15,
        )

        self.assertEqual(res.best_name, "raw_trained")
        self.assertEqual(res.selection_reason, "selected_highest_margin_non_poisoned")
        self.assertFalse(res.all_early_pruned_fallback)
        self.assertEqual(res.best_summary.antipattern_inflations, 0)

        pruned_map = {n: ep for n, _, ep in res.candidate_results}
        self.assertTrue(pruned_map["scale_1.25"])
        self.assertFalse(pruned_map["raw_trained"])

        # Verify task_pairs were NEVER scored for early-pruned scale_1.25
        task_prompts = {"prompt_0", "prompt_1", "prompt_2"}
        scale_125_calls = [klist for cn, klist in calls if cn == "scale_1.25"]
        self.assertEqual(len(scale_125_calls), 1)
        self.assertTrue(all(p.startswith("anti_") for p, _ in scale_125_calls[0]))
        self.assertFalse(any(p in task_prompts for klist in scale_125_calls for p, _ in klist))


class TestV5CapabilitiesManifestWiringAndStaticHygiene(unittest.TestCase):
    def test_trainer_capabilities_include_extrapolation_125(self) -> None:
        self.assertIn("weight_surgery_extrapolation_125", rst.TRAINER_CAPABILITIES)
        self.assertIn("antipattern_early_prune_surgery", rst.TRAINER_CAPABILITIES)

    def test_run_manifest_wires_surgery_extrapolation_and_keeps_placebo_isolated(self) -> None:
        rm_src = inspect.getsource(rst._ResidentTrainerSession.run_manifest)
        self.assertIn('surgery_include_extrapolation = bool(manifest.get("surgery_include_extrapolation", False))', rm_src)
        self.assertIn("eff_include_extrap = bool(surgery_include_extrapolation)", rm_src)
        self.assertIn("include_extrapolation=eff_include_extrap", rm_src)
        self.assertIn('"surgery_include_extrapolation": surgery_include_extrapolation', rm_src)
        self.assertIn("run_probe_or_sweep = (enable_logit_margin_probe or weight_surgery_sweep) and (not placebo_shuf)", rm_src)

    def test_routed_skill_trainer_has_zero_undefined_names(self) -> None:
        src_path = REPO_ROOT / "tools" / "nemotron-rsi" / "routed_skill_trainer.py"
        tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
        builtin_names = set(dir(builtins)) | {"__file__", "__name__", "__doc__", "__package__"}
        undefined: list[tuple[int, str]] = []

        def _collect_targets(node: ast.AST, out: set[str]) -> None:
            if isinstance(node, ast.Name):
                out.add(node.id)
            elif isinstance(node, (ast.Tuple, ast.List)):
                for elt in node.elts:
                    _collect_targets(elt, out)
            elif isinstance(node, ast.Starred):
                _collect_targets(node.value, out)

        def _local_bindings(stmts: list[ast.stmt]) -> set[str]:
            bound: set[str] = set()
            for st in stmts:
                for sub in ast.walk(st):
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        if sub is not st:
                            continue
                        bound.add(sub.name)
                    elif isinstance(sub, ast.Import):
                        for alias in sub.names:
                            bound.add(alias.asname or alias.name.split(".")[0])
                    elif isinstance(sub, ast.ImportFrom):
                        for alias in sub.names:
                            bound.add(alias.asname or alias.name)
                    elif isinstance(sub, ast.Assign):
                        for t in sub.targets:
                            _collect_targets(t, bound)
                    elif isinstance(sub, ast.AnnAssign):
                        _collect_targets(sub.target, bound)
                    elif isinstance(sub, ast.AugAssign):
                        _collect_targets(sub.target, bound)
                    elif isinstance(sub, (ast.For, ast.AsyncFor)):
                        _collect_targets(sub.target, bound)
                    elif isinstance(sub, (ast.With, ast.AsyncWith)):
                        for item in sub.items:
                            if item.optional_vars is not None:
                                _collect_targets(item.optional_vars, bound)
                    elif isinstance(sub, ast.ExceptHandler) and sub.name:
                        bound.add(sub.name)
                    elif isinstance(sub, ast.NamedExpr):
                        _collect_targets(sub.target, bound)
            return bound

        def _check_expr(expr: ast.AST | None, env: set[str]) -> None:
            if expr is None:
                return
            if isinstance(expr, ast.Name):
                if isinstance(expr.ctx, ast.Load) and expr.id not in env:
                    undefined.append((expr.lineno, expr.id))
                return
            if isinstance(expr, ast.Lambda):
                args = {a.arg for a in expr.args.posonlyargs + expr.args.args + expr.args.kwonlyargs}
                if expr.args.vararg:
                    args.add(expr.args.vararg.arg)
                if expr.args.kwarg:
                    args.add(expr.args.kwarg.arg)
                for d in expr.args.defaults + expr.args.kw_defaults:
                    _check_expr(d, env)
                _check_expr(expr.body, env | args)
                return
            if isinstance(expr, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
                comp_env = set(env)
                for gen in expr.generators:
                    _check_expr(gen.iter, comp_env)
                    _collect_targets(gen.target, comp_env)
                    for cond in gen.ifs:
                        _check_expr(cond, comp_env)
                if isinstance(expr, ast.DictComp):
                    _check_expr(expr.key, comp_env)
                    _check_expr(expr.value, comp_env)
                else:
                    _check_expr(expr.elt, comp_env)
                return
            for child in ast.iter_child_nodes(expr):
                _check_expr(child, env)

        def _check_block(stmts: list[ast.stmt], outer_env: set[str], *, is_class: bool = False) -> None:
            block_env = set(outer_env) | _local_bindings(stmts)
            for st in stmts:
                if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    for dec in st.decorator_list:
                        _check_expr(dec, block_env)
                    for d in st.args.defaults + st.args.kw_defaults:
                        _check_expr(d, block_env)
                    fn_args = {a.arg for a in st.args.posonlyargs + st.args.args + st.args.kwonlyargs}
                    if st.args.vararg:
                        fn_args.add(st.args.vararg.arg)
                    if st.args.kwarg:
                        fn_args.add(st.args.kwarg.arg)
                    base_env = outer_env if is_class else block_env
                    _check_block(st.body, base_env | fn_args)
                elif isinstance(st, ast.ClassDef):
                    for dec in st.decorator_list:
                        _check_expr(dec, block_env)
                    for base in st.bases:
                        _check_expr(base, block_env)
                    _check_block(st.body, block_env, is_class=True)
                elif isinstance(st, (ast.If, ast.While)):
                    _check_expr(st.test, block_env)
                    _check_block(st.body, block_env)
                    _check_block(st.orelse, block_env)
                elif isinstance(st, (ast.For, ast.AsyncFor)):
                    _check_expr(st.iter, block_env)
                    _check_block(st.body, block_env)
                    _check_block(st.orelse, block_env)
                elif isinstance(st, (ast.With, ast.AsyncWith)):
                    for item in st.items:
                        _check_expr(item.context_expr, block_env)
                    _check_block(st.body, block_env)
                elif isinstance(st, ast.Try):
                    _check_block(st.body, block_env)
                    for h in st.handlers:
                        _check_expr(h.type, block_env)
                        h_env = block_env | ({h.name} if h.name else set())
                        _check_block(h.body, h_env)
                    _check_block(st.orelse, block_env)
                    _check_block(st.finalbody, block_env)
                elif isinstance(st, (ast.Import, ast.ImportFrom)):
                    continue
                elif isinstance(st, ast.AnnAssign):
                    _check_expr(st.value, block_env)
                else:
                    _check_expr(st, block_env)

        _check_block(tree.body, builtin_names)
        self.assertEqual(undefined, [], msg=f"Undefined names in routed_skill_trainer.py: {undefined}")


if __name__ == "__main__":
    unittest.main()

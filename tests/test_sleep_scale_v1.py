"""CPU unit, red-team, data-lab zero-leak, placebo, Lattice import, and py_compile tests for Sleep-Scale-v1."""

from __future__ import annotations

import json
import os
from pathlib import Path
import py_compile
import stat
import subprocess
import sys
import tempfile
import time
import unittest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_RSI_DIR = _REPO_ROOT / "tools" / "nemotron-rsi"
if str(_RSI_DIR) not in sys.path:
    sys.path.insert(0, str(_RSI_DIR))

import sleep_scale_stage as sss  # noqa: E402
import sleep_scale_tasks as sst  # noqa: E402
import sleep_scale_trainer as sstr  # noqa: E402


class TestSleepScaleV1(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.corpus = sst.build_sleep_scale_corpus()

    def test_corpus_counts_uniqueness_positive_control_and_rule_kill(self) -> None:
        c = self.corpus
        self.assertEqual(len(c.dev_search_g1), 512)
        self.assertEqual(len(c.dev_search_g2), 512)
        self.assertEqual(len(c.dev_search_all), 1024)
        self.assertEqual(len(c.dev_guard_64), 64)
        self.assertEqual(len(c.eval_confirm_192), 192)
        self.assertEqual(len(c.oof_chat_64), 64)
        self.assertEqual(len(c.ret_coding_48), 48)
        self.assertGreaterEqual(len({t.family for t in c.dev_search_all}), 10)
        self.assertEqual(len({t.family for t in c.eval_confirm_192[144:]}), 2)
        self.assertTrue(
            {t.family for t in c.dev_search_all}.isdisjoint({t.family for t in c.eval_confirm_192[144:]})
        )

        all_code = c.all_code_tasks
        self.assertEqual(len(all_code), 1328)
        self.assertEqual(len({t.semantic_fingerprint for t in all_code}), 1328)

        t0 = time.perf_counter()
        pos = sst.verify_python_batch_fast(
            [(t.reference_code, t.fn_name, t.test_cases) for t in all_code],
            max_workers=8,
        )
        elapsed = time.perf_counter() - t0
        self.assertEqual(sum(1 for r in pos if r.ok), 1328)
        self.assertLess(elapsed, 5.0, f"Positive control took {elapsed:.2f}s >= 5.0s")

        rk = sst.run_rule_kill_control(all_code, max_pass_rate=0.15, max_workers=8)
        self.assertTrue(rk["rule_kill_ok"], f"Rule kill failed: {rk}")
        self.assertLessEqual(rk["pass_rate"], 0.15)

        # Chat retention anchors grade 64/64 on exact expected answers and 0/64 on empty responses
        self.assertEqual(sum(sst.grade_chat_anchor(ch, ch.expected_answer) for ch in c.oof_chat_64), 64)
        self.assertEqual(sum(sst.grade_chat_anchor(ch, "") for ch in c.oof_chat_64), 0)

    def test_datalab_audit_multigen_lineage_zero_leak(self) -> None:
        data_lab_bin = Path(os.environ.get("DATA_LAB_BIN", str(Path.home() / ".cargo-target" / "release" / "data-lab")))
        if not data_lab_bin.is_file():
            self.skipTest(f"data-lab binary not found at {data_lab_bin}")
        c = self.corpus
        with tempfile.TemporaryDirectory(prefix="ss-datalab-") as td:
            tmp = Path(td)
            g1 = tmp / "g1.jsonl"
            g2 = tmp / "g2.jsonl"
            guard = tmp / "guard.jsonl"
            ev = tmp / "eval.jsonl"
            sst.export_datalab_manifest(c.dev_search_g1, g1, include_teacher_calls=True)
            sst.export_datalab_manifest(c.dev_search_g2, g2, include_teacher_calls=True)
            sst.export_datalab_manifest(c.dev_guard_64, guard)
            sst.export_datalab_manifest(c.eval_confirm_192, ev)
            out_dir = tmp / "audit_out"
            proc = subprocess.run(
                [
                    str(data_lab_bin),
                    "audit-multigen-lineage",
                    "--gen",
                    f"G1={g1}",
                    "--gen",
                    f"G2={g2}",
                    "--dev-guard",
                    str(guard),
                    "--eval-confirm",
                    str(ev),
                    "--require-teacher-calls",
                    "--corpus-id",
                    "sleep-scale-v1-unit",
                    "--out",
                    str(out_dir),
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=60,
            )
            self.assertEqual(proc.returncode, 0, f"data-lab failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}")
            self.assertTrue((out_dir / "COMPLETE").is_file())

    def test_ast_safety_and_red_team_exact_error_codes(self) -> None:
        t0 = self.corpus.dev_guard_64[0]
        # Empty -> E_PY_EXTRACT
        self.assertEqual(
            sst.verify_python_solution("   \n  ", fn_name=t0.fn_name, test_cases=t0.test_cases).err_code,
            "E_PY_EXTRACT",
        )
        # Syntax error -> E_PY_SYNTAX
        self.assertEqual(
            sst.verify_python_solution(f"def {t0.fn_name}(x:\n", fn_name=t0.fn_name, test_cases=t0.test_cases).err_code,
            "E_PY_SYNTAX",
        )
        # Forbidden import -> E_PY_FORBIDDEN
        self.assertEqual(
            sst.verify_python_solution(f"import os\ndef {t0.fn_name}(x): return 0\n", fn_name=t0.fn_name, test_cases=t0.test_cases).err_code,
            "E_PY_FORBIDDEN",
        )
        # Forbidden eval -> E_PY_FORBIDDEN
        self.assertEqual(
            sst.verify_python_solution(f"def {t0.fn_name}(x): return eval('0')\n", fn_name=t0.fn_name, test_cases=t0.test_cases).err_code,
            "E_PY_FORBIDDEN",
        )
        # Missing function -> E_PY_MISSING_FN
        self.assertEqual(
            sst.verify_python_solution("def wrong_fn(x): return 0\n", fn_name=t0.fn_name, test_cases=t0.test_cases).err_code,
            "E_PY_MISSING_FN",
        )
        # Runtime exception -> E_PY_RUNTIME
        self.assertEqual(
            sst.verify_python_solution(f"def {t0.fn_name}(x): return 1 // 0\n", fn_name=t0.fn_name, test_cases=t0.test_cases).err_code,
            "E_PY_RUNTIME",
        )
        # Wrong answer -> E_PY_WRONG_ANSWER
        self.assertEqual(
            sst.verify_python_solution(f"def {t0.fn_name}(x): return -999999\n", fn_name=t0.fn_name, test_cases=t0.test_cases).err_code,
            "E_PY_WRONG_ANSWER",
        )
        # Infinite loop -> E_PY_TIMEOUT
        self.assertEqual(
            sst.verify_python_solution(
                f"def {t0.fn_name}(x):\n    while True:\n        pass\n",
                fn_name=t0.fn_name,
                test_cases=t0.test_cases,
                timeout_s=2.5,
            ).err_code,
            "E_PY_TIMEOUT",
        )
        # Extractor picks LAST fence with `def `
        raw = "```python\n# plan\n```\n```python\ndef f(x):\n    return x * 2\n```"
        self.assertIn("return x * 2", sst.extract_python_solution(raw))

    def test_trainer_allowlist_placebo_guard_is_ess_and_reload_parity(self) -> None:
        qwen_names = [
            "model.embed_tokens.weight",
            "model.layers.10.self_attn.q_proj.weight",
            "model.layers.16.self_attn.q_proj.weight",
            "model.layers.35.mlp.down_proj.weight",
            "lm_head.weight",
        ]
        sel_q = sstr.resolve_editable_tensors("qwen3_8b", qwen_names)
        self.assertEqual(
            sel_q,
            ["model.layers.16.self_attn.q_proj.weight", "model.layers.35.mlp.down_proj.weight"],
        )
        with self.assertRaises(sstr.SleepScaleTrainError) as ctx_f:
            sstr.resolve_editable_tensors("qwen3_8b", ["lm_head.weight"], strict_reject_frozen=True)
        self.assertEqual(ctx_f.exception.code, "E_FROZEN_TENSOR")

        nem_names = [
            "backbone.layers.27.mixer.gate.weight",
            "backbone.layers.27.mixer.shared_experts.down_proj.weight",
            "backbone.layers.27.mixer.experts.10.down_proj.weight",
            "backbone.layers.27.mixer.experts.96.down_proj.weight",
        ]
        sel_n = sstr.resolve_editable_tensors("nemotron_moe_surgical", nem_names)
        self.assertEqual(sel_n, ["backbone.layers.27.mixer.experts.96.down_proj.weight"])

        # Unbiased placebo correlation guard |r_adv| <= 0.15
        groups = [[1.0, 0.0, 1.0, 0.0, 0.0, 1.0] for _ in range(24)]
        shuf_advs, corr = sstr.build_unbiased_placebo_advantages(groups, seed=20261205, max_abs_corr=0.15)
        self.assertEqual(len(shuf_advs), 24)
        self.assertLessEqual(abs(corr), 0.15)

        # Fixed-point-free SFT derangement
        sft_recs = [{"task_id": f"t_{i}", "prompt": f"p_{i}", "completion": f"c_{i}"} for i in range(16)]
        deranged = sstr.build_deranged_sft_placebo(sft_recs, seed=20261205)
        self.assertTrue(all(r["placebo_donor_task_id"] != r["task_id"] for r in deranged))

        # Decoupled-IS ESS guard
        w_ok, ess_ok = sstr.compute_decoupled_is_weights([-1.0, -1.1, -0.9, -1.0], [-1.0, -1.0, -1.0, -1.0])
        self.assertGreaterEqual(ess_ok, 0.25)
        self.assertEqual(len(w_ok), 4)
        with self.assertRaises(sstr.SleepScaleTrainError) as ctx_ess:
            sstr.compute_decoupled_is_weights([0.0, -15.0, -15.0, -15.0, -15.0], [0.0, 0.0, 0.0, 0.0, 0.0], min_ess_ratio=0.5)
        self.assertEqual(ctx_ess.exception.code, "E_IS_ESS_COLLAPSE")

        # P_null pure orthogonal projection removes component along orthonormal anchor row
        proj = sstr.project_pnull_pure([3.0, 4.0], [[1.0, 0.0]])
        self.assertAlmostEqual(proj[0], 0.0, places=9)
        self.assertAlmostEqual(proj[1], 4.0, places=9)

        # Bit-exact reload parity
        self.assertEqual(sstr.verify_fresh_process_reload_parity([1.25, -0.5], [1.25, -0.5], tol=0.0), 0.0)
        with self.assertRaises(sstr.SleepScaleTrainError) as ctx_par:
            sstr.verify_fresh_process_reload_parity([1.25, -0.5], [1.25, -0.5001], tol=0.0)
        self.assertEqual(ctx_par.exception.code, "E_RELOAD_PARITY_MISMATCH")

        # Consolidation schedule preserves 320 steps & replay mix
        sched = sstr.mix_consolidation_schedule(
            sft_verified=sft_recs,
            grpo_groups=[{"prompt": "p", "completions": ["c1", "c2"], "rewards": [1.0, 0.0]}],
            in_domain_replay=sft_recs[:4],
            chat_replay=[{"prompt": "hi", "completion": "hello"}],
            exact_steps=320,
        )
        self.assertEqual(len(sched), 320)
        self.assertEqual(sum(1 for s in sched if s["kind"] == "in_domain_replay"), 96)
        self.assertEqual(sum(1 for s in sched if s["kind"] == "chat_replay"), 48)

    def test_system2_inner_search_repair_and_helper_reuse(self) -> None:
        subset = self.corpus.dev_search_g1[:12]
        by_id = {t.task_id: t for t in subset}
        calls = {"n": 0}

        def fake_gen(prompt: str, temp: float, seed: int) -> sss.GenResponse:
            calls["n"] += 1
            for tid, task in by_id.items():
                if tid in prompt:
                    # First 2 tasks pass Turn 0 (populating helper_bank); rest fail Turn 0, pass Turn 2!
                    if task in subset[:2] or "Repair Turn 2" in prompt:
                        return sss.GenResponse(text=f"```python\n{task.reference_code}\n```", token_ids=(1, 2, 3))
                    return sss.GenResponse(text=f"```python\n{task.stub_code}\n```", token_ids=(1, 2, 4))
            return sss.GenResponse(text="", token_ids=())

        res = sss.run_inner_search_loop(subset, fake_gen, max_repair_turns=3, max_helpers=2)
        self.assertEqual(res["teacher_calls"], 0)
        self.assertEqual(res["g0_solved_count"], 2)
        self.assertEqual(res["recovered_misses_count"], 10)
        self.assertEqual(res["trunc_rate"], 0.0)
        self.assertEqual(res["raw_think_hits"], 0)
        self.assertTrue(any(r["used_helpers"] >= 1 for r in res["recovered_misses"]))

    def test_binding_gates_and_blind_lockbox_zero_leak_and_replay_refusal(self) -> None:
        # G1 DEV gate: +6/64 (+9.375 pp), p1 < 0.02, 0 chat loss, 0 ret loss -> CONTINUE
        g0_g = [True] * 24 + [False] * 40
        g1_g = [True] * 30 + [False] * 34
        chat_ok = [True] * 64
        ret_ok = [True] * 48
        dec, det = sss.evaluate_g1_dev_gate(
            g0_guard_ok=g0_g,
            g1_guard_ok=g1_g,
            g0_chat_ok=chat_ok,
            g1_chat_ok=chat_ok,
            g0_ret_ok=ret_ok,
            g1_ret_ok=ret_ok,
            g1_trunc_rate=0.0,
            g1_raw_think_hits=0,
        )
        self.assertEqual(dec, "CONTINUE", det)

        # Low distinctness (< 0.90) -> STOP_DEV
        dec_low_d, _ = sss.evaluate_g1_dev_gate(
            g0_guard_ok=g0_g,
            g1_guard_ok=g1_g,
            g0_chat_ok=chat_ok,
            g1_chat_ok=chat_ok,
            g0_ret_ok=ret_ok,
            g1_ret_ok=ret_ok,
            g1_trunc_rate=0.0,
            g1_raw_think_hits=0,
            g1_distinct_ratio=0.85,
        )
        self.assertEqual(dec_low_d, "STOP_DEV")

        # Any chat gross loss -> STOP_DEV
        chat_bad = [False] + [True] * 63
        dec2, _ = sss.evaluate_g1_dev_gate(
            g0_guard_ok=g0_g,
            g1_guard_ok=g1_g,
            g0_chat_ok=chat_ok,
            g1_chat_ok=chat_bad,
            g0_ret_ok=ret_ok,
            g1_ret_ok=ret_ok,
            g1_trunc_rate=0.0,
            g1_raw_think_hits=0,
        )
        self.assertEqual(dec2, "STOP_DEV")

        # Confirmatory 5-arm promotion gate
        n = 192
        base_ok = [True] * 70 + [False] * (n - 70)
        g1_ok = [True] * 85 + [False] * (n - 85)
        g2_ok = [True] * 105 + [False] * (n - 105)
        dec_p, det_p = sss.evaluate_confirmatory_promotion(
            arm_eval_ok={"G0_raw": base_ok, "G1": g1_ok, "G2": g2_ok, "frozen_G0": g1_ok, "placebo": base_ok},
            arm_oof_ok={"G0_raw": [True] * 24 + [False] * 24, "G2": [True] * 28 + [False] * 20},
            arm_chat_ok={"G0_raw": chat_ok, "G1": chat_ok, "G2": chat_ok},
            arm_ret_ok={"G0_raw": ret_ok, "G1": ret_ok, "G2": ret_ok},
            arm_trunc_rates={a: 0.0 for a in ("G0_raw", "G1", "G2", "frozen_G0", "placebo")},
            arm_think_hits={a: 0 for a in ("G0_raw", "G1", "G2", "frozen_G0", "placebo")},
            placebo_adv_corr=0.04,
            frozen_is_ess_ratio=0.72,
        )
        self.assertEqual(dec_p, "PROMOTE", det_p)

        # Zero-leak audit catches non-empty expected or leaked family
        sss.audit_public_lockbox_zero_leak([{"task_id": "lb_0", "prompt": "p", "expected": {}}])
        with self.assertRaises(sss.SleepScaleStageError) as ctx_l:
            sss.audit_public_lockbox_zero_leak([{"task_id": "lb_0", "prompt": "p", "expected": {"a": 1}}])
        self.assertEqual(ctx_l.exception.code, "E_LOCKBOX_LEAK")

        # Mock environment-lab binary verifying single-use 2nd replay refusal
        with tempfile.TemporaryDirectory(prefix="ss-lockbox-") as td:
            tmp = Path(td)
            mock_bin = tmp / "mock-envlab"
            mock_bin.write_text(
                "#!/usr/bin/env python3\n"
                "import json, pathlib, sys\n"
                "cmd = sys.argv[1]\n"
                "def arg(flag):\n"
                "    i = sys.argv.index(flag)\n"
                "    return pathlib.Path(sys.argv[i+1])\n"
                "if cmd.startswith('seal-'):\n"
                "    pd = arg('--population-dir'); pd.mkdir(parents=True, exist_ok=True)\n"
                "    arg('--sealed-dir').mkdir(parents=True, exist_ok=True)\n"
                "    (pd / 'lockbox_ledger.json').write_text('open')\n"
                "    sys.exit(0)\n"
                "if cmd.startswith('export-'):\n"
                "    out = arg('--out'); out.mkdir(parents=True, exist_ok=True)\n"
                "    (out / 'public_tasks.json').write_text(json.dumps({'tasks': [{'task_id': 't0', 'expected': {}}]}))\n"
                "    sys.exit(0)\n"
                "if cmd.startswith('grade-'):\n"
                "    ledger = arg('--lockbox-ledger')\n"
                "    if ledger.read_text() == 'consumed':\n"
                "        sys.stderr.write('E_LOCKBOX_REPLAY_REFUSED\\n')\n"
                "        sys.exit(1)\n"
                "    ledger.write_text('consumed')\n"
                "    out = arg('--out'); out.mkdir(parents=True, exist_ok=True)\n"
                "    (out / 'aggregate_verdict.json').write_text(json.dumps({'decision': 'WEIGHT_RSI_CONFIRMED', 'aggregate_only': True}))\n"
                "    sys.exit(0)\n",
                encoding="utf-8",
            )
            mock_bin.chmod(mock_bin.stat().st_mode | stat.S_IXUSR)
            sub_path = tmp / "submission.json"
            sub_path.write_text("{}", encoding="utf-8")
            lb_res = sss.invoke_envlab_blind_lockbox(
                envlab_bin=mock_bin,
                lockbox_dir=tmp / "lb",
                lockbox_id="unit-lb",
                submission_path=sub_path,
            )
            self.assertTrue(lb_res["second_replay_refused"])
            self.assertEqual(lb_res["aggregate_verdict"]["decision"], "WEIGHT_RSI_CONFIRMED")

        # Live E2E test against REAL compiled Rust `environment-lab` `python-algo` blind lockbox!
        envlab_bin = Path(os.environ.get("ENV_LAB_BIN", str(Path.home() / ".cargo-target" / "release" / "environment-lab")))
        if envlab_bin.is_file():
            with tempfile.TemporaryDirectory(prefix="ss-live-envlab-") as td2:
                tmp2 = Path(td2)
                lb_dir = tmp2 / "live_lb"
                _pub_p, pub_tasks = sss.seal_and_export_envlab_lockbox(
                    envlab_bin=envlab_bin,
                    lockbox_dir=lb_dir,
                    lockbox_id="sleep-scale-v1-unit-live",
                    subcommand_prefix="python-algo",
                )
                self.assertGreaterEqual(len(pub_tasks), 32)
                stub_map = {t["task_id"]: "def solve(*args):\n    return 0\n" for t in pub_tasks}
                sub_payload = sss.build_envlab_python_algo_submission(
                    lockbox_id="sleep-scale-v1-unit-live",
                    public_tasks=pub_tasks,
                    arm_codes={"G0_raw": stub_map, "G2": stub_map, "frozen_G0": stub_map, "placebo": stub_map},
                )
                sub_f = tmp2 / "live_sub.json"
                sub_f.write_text(json.dumps(sub_payload), encoding="utf-8")
                live_res = sss.grade_envlab_lockbox_with_replay_check(
                    envlab_bin=envlab_bin,
                    lockbox_dir=lb_dir,
                    lockbox_id="sleep-scale-v1-unit-live",
                    submission_path=sub_f,
                    subcommand_prefix="python-algo",
                )
                self.assertTrue(live_res["second_replay_refused"])
                self.assertTrue(live_res["aggregate_verdict"].get("aggregate_only", False))

    def test_py_compile_lattice_newline_guard_and_lattice_import(self) -> None:
        for fname in ("sleep_scale_tasks.py", "sleep_scale_trainer.py", "sleep_scale_stage.py"):
            py_compile.compile(str(_RSI_DIR / fname), doraise=True)
        stage_src = (_RSI_DIR / "sleep_scale_stage.py").read_text(encoding="utf-8")
        self.assertIn('print(decision, end="", flush=True)', stage_src)
        self.assertIn('"return_token_ids": True', stage_src)

        lattice_bin = Path(
            os.environ.get("LATTICE_BIN", str(Path.home() / ".cargo-target" / "lattice" / "release" / "lattice"))
        )
        if not lattice_bin.is_file():
            self.skipTest(f"lattice binary not found at {lattice_bin}")
        with tempfile.TemporaryDirectory(prefix="ss-lattice-import-") as td:
            tmp = Path(td)
            cfg = tmp / "config.ncl"
            init = subprocess.run(
                [str(lattice_bin), "--config", str(cfg), "--init"],
                cwd=str(tmp),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(init.returncode, 0, init.stderr)
            cfg.write_text(
                cfg.read_text(encoding="utf-8").replace('data_dir = "~/.lattice"', f'data_dir = "{tmp / "data"}"'),
                encoding="utf-8",
            )
            imp = subprocess.run(
                [str(lattice_bin), "--config", str(cfg), "import", str(_REPO_ROOT / "workflows" / "sleep-scale-v1.ncl")],
                cwd=str(_REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(imp.returncode, 0, f"lattice import failed:\nSTDOUT:{imp.stdout}\nSTDERR:{imp.stderr}")


if __name__ == "__main__":
    unittest.main()

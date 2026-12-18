"""Unit tests for Sprint 67 (`Qwen4-RoutedSkill-RSI-v1`) architecture parameterization & fail-closed contracts."""

from __future__ import annotations

import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

_TOOLS_DIR = Path(__file__).resolve().parents[1] / "tools" / "nemotron-rsi"
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import routed_skill_router as rsr  # noqa: E402
import routed_skill_trainer as rst  # noqa: E402
import routed_skill_v4_stage as rs4  # noqa: E402
import sleep_scale_stage as sss  # noqa: E402
import sleep_scale_tasks as sst  # noqa: E402


def _synthetic_qwen4_param_names() -> list[str]:
    names: list[str] = [
        "model.language_model.embed_tokens.weight",
        "model.visual.patch_embed.proj.weight",
        "model.language_model.layers.2.ple.ngram_embedding.weight",
        "lm_head.weight",
    ]
    full_attn = {3, 7, 11, 15, 19, 23, 27, 31, 35, 39}
    for layer in range(40):
        if layer in full_attn:
            for p in ("q_proj", "k_proj", "v_proj", "o_proj"):
                names.append(f"model.language_model.layers.{layer}.self_attn.{p}.weight")
        else:
            for p in ("in_proj_qkv", "out_proj"):
                names.append(f"model.language_model.layers.{layer}.linear_attn.{p}.weight")
        for p in ("gate_proj", "up_proj", "down_proj"):
            names.append(f"model.language_model.layers.{layer}.mlp.shared_expert.{p}.weight")
        # Frozen FP8 routed experts must NEVER be selected
        names.append(f"model.language_model.layers.{layer}.mlp.experts.gate_up_proj")
        names.append(f"model.language_model.layers.{layer}.mlp.experts.down_proj")
    return names


class TestQwen4RoutedSkillContracts(unittest.TestCase):
    def test_think_token_ids_explicit_dispatch_and_fail_closed(self) -> None:
        self.assertEqual(sss.think_token_ids_for_arch("qwen4_moe_fp8"), frozenset({248068, 248069}))
        self.assertEqual(sss.think_token_ids_for_arch("nemotron_moe_surgical"), frozenset({12, 13}))
        self.assertEqual(sss.think_token_ids_for_arch("qwen3_8b"), frozenset({151667, 151668}))
        with self.assertRaises(sss.SleepScaleStageError) as ctx:
            sss.think_token_ids_for_arch("unknown_arch")
        self.assertEqual(ctx.exception.code, "E_UNSUPPORTED_MODEL_ARCH")

        # Qwen4 catches 248068/248069 and does NOT false-positive on Nemotron's 12/13
        self.assertEqual(sss.check_raw_think_token_ids([12, 13, 151667, 42], model_arch="qwen4_moe_fp8"), 0)
        self.assertEqual(sss.check_raw_think_token_ids([100, 248068, 248069, 200], model_arch="qwen4_moe_fp8"), 2)

    def test_vllm_generate_applies_qwen4_think_logit_bias(self) -> None:
        captured: dict[str, object] = {}

        class _FakeResp:
            def __enter__(self) -> "_FakeResp":
                return self

            def __exit__(self, *args: object) -> None:
                return None

            def read(self) -> bytes:
                return json.dumps(
                    {
                        "choices": [
                            {
                                "message": {"content": "```python\ndef f(x):\n    return x\n```"},
                                "token_ids": [10, 20, 30],
                                "finish_reason": "stop",
                            }
                        ]
                    }
                ).encode("utf-8")

        def _fake_urlopen(req: object, timeout: float = 900.0) -> _FakeResp:
            captured["payload"] = json.loads(req.data.decode("utf-8"))  # type: ignore[attr-defined]
            captured["timeout"] = timeout
            return _FakeResp()

        with mock.patch("urllib.request.urlopen", side_effect=_fake_urlopen):
            resp = sss._vllm_generate(
                "http://127.0.0.1:8101/v1",
                "qwen4-35b-a3b-fp8",
                "Write f(x)",
                temperature=0.0,
                seed=42,
                model_arch="qwen4_moe_fp8",
            )
        self.assertEqual(resp.finish_reason, "stop")
        self.assertEqual(resp.token_ids, (10, 20, 30))
        payload = captured["payload"]
        assert isinstance(payload, dict)
        self.assertEqual(payload["model"], "qwen4-35b-a3b-fp8")
        self.assertEqual(payload["max_tokens"], sst.SS_UNIFIED_MAX_TOKENS)
        self.assertEqual(payload["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(payload["logit_bias"], {"248068": -100.0, "248069": -100.0})
        self.assertTrue(payload["return_token_ids"])

    def test_qwen4_locked_peft_targets_exact_68_bf16_modules(self) -> None:
        pnames = _synthetic_qwen4_param_names()
        targets = rst.resolve_locked_peft_targets(pnames, model_arch=rst.MODEL_ARCH_QWEN4)
        self.assertEqual(len(targets), 68)
        attn_t = [t for t in targets if ".self_attn." in t]
        shared_t = [t for t in targets if ".mlp.shared_expert." in t]
        self.assertEqual(len(attn_t), 20)
        self.assertEqual(len(shared_t), 48)
        # Strictly upper layers only; zero linear_attn, routed experts, visual, or PLE
        for t in targets:
            self.assertNotIn("linear_attn", t)
            self.assertNotIn("mlp.experts", t)
            self.assertNotIn("visual", t)
            self.assertNotIn("ngram_embedding", t)
            layer_num = int(t.split(".")[3])
            if ".self_attn." in t:
                self.assertIn(layer_num, rst.QWEN4_LOCKED_ATTN_LAYERS)
            else:
                self.assertIn(layer_num, rst.QWEN4_LOCKED_SHARED_MOE_LAYERS)

        shared_only = rst.resolve_locked_peft_targets(pnames, shared_experts_only=True, model_arch=rst.MODEL_ARCH_QWEN4)
        self.assertEqual(len(shared_only), 48)
        self.assertEqual(
            rst.target_modules_for_arch(rst.MODEL_ARCH_QWEN4),
            ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
        )
        self.assertEqual(
            rst.target_modules_for_arch(rst.MODEL_ARCH_QWEN4, shared_experts_only=True),
            ("gate_proj", "up_proj", "down_proj"),
        )
        with self.assertRaises(rst.RoutedSkillTrainError) as ctx:
            rst.resolve_locked_peft_targets(pnames, model_arch="bad_arch")
        self.assertEqual(ctx.exception.code, "E_UNSUPPORTED_MODEL_ARCH")

    def test_v4_stage_run_config_helpers_and_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            # Legacy workspace without new keys stays 100% backward-compatible with Nemotron
            (ws / "run_config.json").write_text(json.dumps({"wave": "Nemotron-RoutedSkill-RSI-v32"}), encoding="utf-8")
            self.assertEqual(rs4._model_arch(ws), "nemotron_moe_surgical")
            self.assertEqual(rs4._base_model_id(ws), rs4.BASE_MODEL_ID_DEFAULT)
            self.assertEqual(rs4._base_model_dir(ws), rs4.BASE_MODEL_DIR_DEFAULT)

            # Qwen4 workspace config threads cleanly
            (ws / "run_config.json").write_text(
                json.dumps(
                    {
                        "wave": "Qwen4-RoutedSkill-RSI-v1",
                        "model_arch": "qwen4_moe_fp8",
                        "base_model_id": "qwen4-35b-a3b-fp8",
                        "base_model_dir": "/workspace/models/qwen4-35b-a3b-fp8",
                        "trainer_image": "qwen4-rsi-trainer:5.27.0",
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(rs4._model_arch(ws), "qwen4_moe_fp8")
            self.assertEqual(rs4._base_model_id(ws), "qwen4-35b-a3b-fp8")
            self.assertEqual(rs4._base_model_dir(ws), "/workspace/models/qwen4-35b-a3b-fp8")
            self.assertEqual(rs4._trainer_image(ws), "qwen4-rsi-trainer:5.27.0")

            # Bad model_arch fails closed
            (ws / "run_config.json").write_text(json.dumps({"model_arch": "bogus"}), encoding="utf-8")
            with self.assertRaises(sss.SleepScaleStageError) as ctx:
                rs4._model_arch(ws)
            self.assertEqual(ctx.exception.code, "E_UNSUPPORTED_MODEL_ARCH")

    def test_eval_split_routed_dedup_b1_qwen4_think_detection(self) -> None:
        task = sst.SleepScaleTask(
            task_id="q4_t0",
            split_id="eval_tier2",
            family="rs4_t2_bitpack_acc_nibble",
            domain="bitvec64",
            tier="tier2",
            fn_name="solve_x",
            signature="def solve_x(n: int) -> int:",
            problem_statement="Return n + 1.",
            public_examples=(((1,), 2),),
            test_cases=(((1,), 2), ((5,), 6)),
            reference_code="def solve_x(n: int) -> int:\n    return n + 1\n",
            stub_code="def solve_x(n: int) -> int:\n    return 0\n",
            semantic_fingerprint="fp_q4_t0",
        )
        router = mock.MagicMock(spec=rsr.UnsupervisedSkillRouter)
        router.route.return_value = rsr.RouteDecision(
            cluster_id=0, max_cosine=0.95, all_cosines=(0.95, 0.1, 0.1, 0.1), adapter_name="g2_c0"
        )
        g0_base = {"ok": [False], "trunc_flags": [False], "think_counts": [0]}

        def _fake_gen(endpoint: str, mid: str, prompt: str, *, temperature: float, seed: int, model_arch: str) -> sss.GenResponse:
            self.assertEqual(model_arch, "qwen4_moe_fp8")
            self.assertEqual(mid, "g2_c0")
            return sss.GenResponse(
                text="```python\ndef solve_x(n: int) -> int:\n    return n + 1\n```",
                token_ids=(12, 13, 248068, 99),
                finish_reason="stop",
            )

        with mock.patch.object(sss, "_vllm_generate", side_effect=_fake_gen):
            res = rs4._eval_split_routed_dedup_b1(
                "http://127.0.0.1:8101/v1",
                "qwen4-35b-a3b-fp8",
                [task],
                router=router,
                cyclic_shift_admitted=False,
                seed=123,
                g0_base_eval=g0_base,
                model_arch="qwen4_moe_fp8",
            )
        self.assertEqual(res["passed"], 1)
        # Only 248068 counts as a raw think hit under qwen4_moe_fp8 (not 12/13)
        self.assertEqual(res["raw_think_hits"], 1)

    def test_helper_snippet_cap_and_lockbox_reserve_and_cold_boot_guard(self) -> None:
        task = sst.SleepScaleTask(
            task_id="q4_cap",
            split_id="dev_search_g1",
            family="ss_py_dp_forbid_run",
            domain="python",
            tier="tier1",
            fn_name="solve_x",
            signature="def solve_x(n: int) -> int:",
            problem_statement="Return n + 1.",
            public_examples=(((1,), 2),),
            test_cases=(((1,), 2),),
            reference_code="def solve_x(n: int) -> int:\n    return n + 1\n",
            stub_code="def solve_x(n: int) -> int:\n    return 0\n",
            semantic_fingerprint="fp_q4_cap",
        )
        vr = sst.PyVerifyResult(ok=False, err_code="E_WRONG_ANSWER", passed_cases=0, total_cases=1, first_failure_feedback="X" * 5000)
        prompt = task.format_repair_prompt(
            prior_code="A" * 10000,
            verify_result=vr,
            turn_idx=1,
            helper_snippets=("H1_" + "B" * 10000, "H2_" + "C" * 10000),
        )
        # 2 helpers (<= 3600) + prior_code (<= 4000) + feedback (<= 1200) + boilerplate stays well under 11,500 chars (~2.9k tok)
        self.assertLess(len(prompt), 11500)
        self.assertGreaterEqual(rs4.LOCKBOX_RESERVE_SECS, 2500.0)
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            (ws / "run_config.json").write_text(
                json.dumps({"model_arch": "qwen4_moe_fp8", "hot_lora_parent": False}),
                encoding="utf-8",
            )
            with self.assertRaises(rsr.RoutedSkillError) as ctx:
                rs4._serve_adapters(ws, {}, base_model_dir="/workspace/models/qwen4-35b-a3b-fp8", max_loras=4)
            self.assertEqual(ctx.exception.code, "E_UNSUPPORTED_COLD_BOOT_ARCH")

    def test_canonicalize_sft_code_strips_repair_prose_preserves_raw_hygiene(self) -> None:
        task = sst.SleepScaleTask(
            task_id="q4_canon",
            split_id="dev_search_g1",
            family="ss_py_sliding_subarray_mod",
            domain="python",
            tier="tier1",
            fn_name="solve_x",
            signature="def solve_x(n: int) -> int:",
            problem_statement="Return n + 1.",
            public_examples=(((1,), 2),),
            test_cases=(((1,), 2), ((4,), 5)),
            reference_code="def solve_x(n: int) -> int:\n    return n + 1\n",
            stub_code="def solve_x(n: int) -> int:\n    return 0\n",
            semantic_fingerprint="fp_q4_canon",
        )
        calls = {"n": 0}

        def _gen(_prompt: str, _temp: float, _sd: int) -> sss.GenResponse:
            calls["n"] += 1
            if calls["n"] == 1:
                return sss.GenResponse(text="```python\ndef solve_x(n: int) -> int:\n    return n\n```", token_ids=(1, 2))
            return sss.GenResponse(
                text="Looking at the failed case, my previous code was off by 1.\n```python\ndef solve_x(n: int) -> int:\n    return n + 1\n```",
                token_ids=(248068, 3, 4),
            )

        res = sss.run_inner_search_loop(
            [task],
            _gen,
            max_repair_turns=2,
            repair_temp=1.25,
            model_arch="qwen4_moe_fp8",
            seed=7,
            canonicalize_completion_code=True,
        )
        self.assertEqual(res["recovered_misses_count"], 1)
        rec = res["recovered_misses"][0]
        self.assertEqual(rec["teacher_calls"], 0)
        self.assertTrue(rec["completion"].startswith("```python\ndef solve_x"))
        self.assertNotIn("Looking at the failed case", rec["completion"])
        # Raw think ID check still runs on raw token IDs!
        self.assertEqual(res["raw_think_hits"], 1)

    def test_tokenize_training_pair_qwen4_uses_chat_template_and_eos(self) -> None:
        calls: list[dict[str, object]] = []

        class _FakeTensor:
            def __init__(self, vals: list[int]) -> None:
                self.vals = vals
                self.shape = (1, len(vals))

        class _FakeTok:
            eos_token = "<|im_end|>"

            def apply_chat_template(
                self,
                msgs: list[dict[str, str]],
                *,
                tokenize: bool = False,
                add_generation_prompt: bool = True,
                enable_thinking: bool = False,
            ) -> str:
                calls.append(
                    {
                        "msgs": msgs,
                        "tokenize": tokenize,
                        "add_generation_prompt": add_generation_prompt,
                        "enable_thinking": enable_thinking,
                    }
                )
                return f"<|im_start|>system\n{msgs[0]['content']}<|im_end|>\n<|im_start|>user\n{msgs[1]['content']}<|im_end|>\n<|im_start|>assistant\n<think></think>"

            def __call__(
                self,
                text: str,
                *,
                return_tensors: str = "pt",
                add_special_tokens: bool = True,
                truncation: bool = True,
                max_length: int = 2048,
            ) -> dict[str, _FakeTensor]:
                calls.append({"text": text, "add_special_tokens": add_special_tokens, "max_length": max_length})
                return {"input_ids": _FakeTensor(list(range(len(text))))}

        tok = _FakeTok()
        full_ids, p_len = rst.tokenize_training_pair(
            tok,
            "Write f(x)",
            "```python\ndef f(x):\n    return x\n```",
            max_seq_len=2048,
            model_arch=rst.MODEL_ARCH_QWEN4,
            system_prompt=sst.SS_SYSTEM_PROMPT,
        )
        self.assertEqual(calls[0]["enable_thinking"], False)
        self.assertEqual(calls[0]["add_generation_prompt"], True)
        self.assertEqual(calls[0]["msgs"][0]["role"], "system")
        self.assertEqual(calls[0]["msgs"][1]["content"], "Write f(x)")
        self.assertEqual(calls[1]["add_special_tokens"], False)
        self.assertEqual(calls[2]["add_special_tokens"], False)
        self.assertTrue(str(calls[2]["text"]).endswith("<|im_end|>"))
        self.assertGreater(full_ids.shape[1], p_len)

        # Nemotron stays backward-compatible (no apply_chat_template call)
        calls.clear()
        full_n, p_len_n = rst.tokenize_training_pair(
            tok,
            "Write f(x)",
            "```python\ndef f(x):\n    return x\n```",
            max_seq_len=2048,
            model_arch=rst.MODEL_ARCH_NEMOTRON,
        )
        self.assertEqual(len(calls), 2)
        self.assertGreater(full_n.shape[1], p_len_n)

    def test_fleet_serve_targets_single_and_dual_spark(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            (ws / "run_config.json").write_text(json.dumps({"hot_lora_parent": True}), encoding="utf-8")
            self.assertEqual(rs4._eval_endpoints(ws), [rs4.PARENT_ENDPOINT_DEFAULT])
            self.assertEqual(len(rs4._serve_targets(ws)), 1)

            (ws / "run_config.json").write_text(
                json.dumps(
                    {
                        "hot_lora_parent": True,
                        "peer_endpoint": "http://192.0.2.12:8101/v1",
                        "peer_host": "user@192.0.2.12",
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(
                rs4._eval_endpoints(ws),
                [rs4.PARENT_ENDPOINT_DEFAULT, "http://192.0.2.12:8101/v1"],
            )
            targets = rs4._serve_targets(ws)
            self.assertEqual(len(targets), 2)
            self.assertEqual(targets[1].ssh_host, "user@192.0.2.12")
            self.assertEqual(targets[1].endpoint, "http://192.0.2.12:8101/v1")

    def test_t2_to_t3_ladder_builds_disjoint_tier2_tier3_splits(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            (ws / "run_config.json").write_text(
                json.dumps(
                    {
                        "base_seed": 2027030899,
                        "tier2_set": "v7",
                        "ladder": "t2_to_t3",
                        "g1_per_family": 4,
                        "g2_per_family": 4,
                        "cg1_per_family": 2,
                        "cg2_per_family": 2,
                        "guard_per_family": 2,
                        "guard_tier": 1,
                        "eval_t2_per_family": 2,
                    }
                ),
                encoding="utf-8",
            )
            corpus = rs4._load_corpus_for_ws(ws)
            g1_fams = {t.family for t in corpus.dev_search_g1_64}
            g2_fams = {t.family for t in corpus.dev_search_g2_40}
            self.assertEqual(g1_fams, set(rs4.t4.RS7_TIER2_FAMILIES))
            self.assertEqual(
                g2_fams,
                {
                    "rs33_t3_bitpack_keysched",
                    "rs33_t3_parity_heat_dijkstra",
                    "rs33_t3_sliding_triphase_pos",
                    "rs33_t3_dp_quad_triphase",
                },
            )
            self.assertEqual(len(corpus.dev_search_g1_64), 16)
            self.assertEqual(len(corpus.dev_search_g2_40), 16)
            # Zero overlap between Tier-2 and Tier-3 splits
            fps1 = {t.semantic_fingerprint for t in corpus.dev_search_g1_64}
            fps2 = {t.semantic_fingerprint for t in corpus.dev_search_g2_40}
            self.assertEqual(len(fps1 & fps2), 0)
            # Bad ladder fails closed
            (ws / "run_config.json").write_text(json.dumps({"ladder": "bad_ladder"}), encoding="utf-8")
            with self.assertRaises(rsr.RoutedSkillError) as ctx:
                rs4._load_corpus_for_ws(ws)
            self.assertEqual(ctx.exception.code, "E_UNSUPPORTED_LADDER")

    def test_t3_to_t4_ladder_and_60pct_high_mastery_rule(self) -> None:
        # 8/12 = 66.7% >= 60% with 2 fixes now qualifies for an admitted G1 parent (fixes v8 c3 skip).
        self.assertTrue(
            rs4.stage_b_cluster_has_sufficient_fixes(n_fixes=2, n_turn0=8, n_total=12, g1_admitted=True)
        )
        self.assertFalse(
            rs4.stage_b_cluster_has_sufficient_fixes(n_fixes=2, n_turn0=7, n_total=12, g1_admitted=True)
        )
        # Under --stage-b-pos-all-solved, 1 Turn-0 + 2 fixes = 3 total verified solves qualifies (matches frozen_G0 >= 3 bar).
        self.assertTrue(
            rs4.stage_b_cluster_has_sufficient_fixes(
                n_fixes=2, n_turn0=1, n_total=10, g1_admitted=True, pos_all_solved=True
            )
        )
        self.assertFalse(
            rs4.stage_b_cluster_has_sufficient_fixes(
                n_fixes=1, n_turn0=2, n_total=10, g1_admitted=True, pos_all_solved=True
            )
        )
        self.assertFalse(
            rs4.stage_b_cluster_has_sufficient_fixes(
                n_fixes=2, n_turn0=1, n_total=10, g1_admitted=False, pos_all_solved=True
            )
        )
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            (ws / "run_config.json").write_text(
                json.dumps(
                    {
                        "base_seed": 2027030999,
                        "tier2_set": "v7",
                        "ladder": "t3_to_t4",
                        "g1_per_family": 4,
                        "g2_per_family": 4,
                        "cg1_per_family": 2,
                        "cg2_per_family": 2,
                        "guard_per_family": 2,
                        "guard_tier": 1,
                        "eval_t2_per_family": 2,
                    }
                ),
                encoding="utf-8",
            )
            corpus = rs4._load_corpus_for_ws(ws)
            g1_fams = {t.family for t in corpus.dev_search_g1_64}
            g2_fams = {t.family for t in corpus.dev_search_g2_40}
            self.assertEqual(
                g1_fams,
                {
                    "rs33_t3_bitpack_keysched",
                    "rs33_t3_parity_heat_dijkstra",
                    "rs33_t3_sliding_triphase_pos",
                    "rs33_t3_dp_quad_triphase",
                },
            )
            self.assertEqual(
                g2_fams,
                {
                    "rs69_t4_bitpack_sbox_cbc",
                    "rs69_t4_parity_heat_cooldown",
                    "rs69_t4_sliding_quadphase_budget",
                    "rs69_t4_dp_mod_skip_quad",
                },
            )
            fps1 = {t.semantic_fingerprint for t in corpus.dev_search_g1_64}
            fps2 = {t.semantic_fingerprint for t in corpus.dev_search_g2_40}
            self.assertEqual(len(fps1 & fps2), 0)


if __name__ == "__main__":
    unittest.main()

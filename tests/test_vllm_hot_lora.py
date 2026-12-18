"""Unit tests for native vLLM runtime LoRA hot-swapping & cross-host SHA-256 sync (Option 2)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

_TOOLS_DIR = Path(__file__).resolve().parent.parent / "tools" / "nemotron-rsi"
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import routed_skill_v4_stage as s4  # noqa: E402
import vllm_hot_lora as vhl  # noqa: E402


class TestVllmHotLoraCore(unittest.TestCase):
    def test_validate_adapter_path_accepts_under_root(self) -> None:
        p = vhl.validate_adapter_path("/workspace/nemotron-rsi-work/routed_skill_v17/adapters/g1/g1_c0")
        self.assertEqual(p, "/workspace/nemotron-rsi-work/routed_skill_v17/adapters/g1/g1_c0")

    def test_validate_adapter_path_rejects_traversal_and_outside_root(self) -> None:
        for bad in (
            "",
            "relative/path",
            "/etc/passwd",
            "/workspace/nemotron-rsi-work",
            "/workspace/nemotron-rsi-work/../models/secret",
        ):
            with self.assertRaises(vhl.HotLoraError) as ctx:
                vhl.validate_adapter_path(bad)
            self.assertEqual(ctx.exception.code, "E_LORA_PATH_INVALID")

    def test_plan_hot_swap_unloads_all_stale_non_base_models(self) -> None:
        plan = vhl.plan_hot_swap(
            current_models=["nemotron-base", "old_g1_c0", "g1_c1"],
            desired_adapters={
                "g1_c1": "/workspace/nemotron-rsi-work/v17/adapters/g1/g1_c1",
                "g1_c0": "/workspace/nemotron-rsi-work/v17/adapters/g1/g1_c0",
            },
            base_model_id="nemotron-base",
            max_loras=16,
            unload_stale=True,
        )
        self.assertEqual(plan.to_unload, ("g1_c1", "old_g1_c0"))
        self.assertEqual(
            plan.to_load,
            (
                ("g1_c0", "/workspace/nemotron-rsi-work/v17/adapters/g1/g1_c0"),
                ("g1_c1", "/workspace/nemotron-rsi-work/v17/adapters/g1/g1_c1"),
            ),
        )
        self.assertEqual(plan.expected_final_models, frozenset({"nemotron-base", "g1_c0", "g1_c1"}))

    def test_plan_hot_swap_enforces_max_loras_capacity(self) -> None:
        desired = {
            f"a{i}": f"/workspace/nemotron-rsi-work/v17/adapters/g2/a{i}"
            for i in range(17)
        }
        with self.assertRaises(vhl.HotLoraError) as ctx:
            vhl.plan_hot_swap(
                current_models=["nemotron-base"],
                desired_adapters=desired,
                base_model_id="nemotron-base",
                max_loras=16,
            )
        self.assertEqual(ctx.exception.code, "E_VLLM_HOT_LORA_CAPACITY")

    def test_plan_hot_swap_fails_closed_when_base_missing(self) -> None:
        with self.assertRaises(vhl.HotLoraError) as ctx:
            vhl.plan_hot_swap(
                current_models=["wrong-model"],
                desired_adapters={},
                base_model_id="nemotron-base",
            )
        self.assertEqual(ctx.exception.code, "E_VLLM_HOT_LORA_VERIFY_FAIL")

    def test_verify_sync_manifests_exact_and_mismatch(self) -> None:
        h1 = "a" * 64
        h2 = "b" * 64
        good = {"adapter_config.json": h1, "adapter_model.safetensors": h2}
        self.assertEqual(vhl.verify_sync_manifests("g1_c0", good, dict(good)), good)

        bad = {"adapter_config.json": h1, "adapter_model.safetensors": "c" * 64}
        with self.assertRaises(vhl.HotLoraError) as ctx:
            vhl.verify_sync_manifests("g1_c0", good, bad)
        self.assertEqual(ctx.exception.code, "E_LORA_SYNC_SHA_MISMATCH")

    def test_parse_sha256sum_output(self) -> None:
        h1 = "0" * 64
        h2 = "f" * 64
        parsed = vhl.parse_sha256sum_output(f"{h1}  adapter_config.json\n{h2} *dir/adapter_model.safetensors\n")
        self.assertEqual(parsed, {"adapter_config.json": h1, "adapter_model.safetensors": h2})

    def test_sync_and_hot_swap_unloads_before_sync_and_resets_prefix_cache(self) -> None:
        live = {"nemotron-base", "stale_v16"}
        events: list[str] = []
        h1 = "1" * 64
        h2 = "2" * 64
        sha_out = f"{h1}  adapter_config.json\n{h2}  adapter_model.safetensors\n"

        def fake_ssh(host: str, cmd: str, timeout_s: int) -> str:
            self.assertIn("sha256sum", cmd)
            events.append(f"sha:{host}")
            return sha_out

        def fake_pipe(src: str, dst: str, adir: str, files: tuple[str, ...], timeout_s: int) -> None:
            # B1 invariant: stale LoRA MUST already be unloaded before any file bytes are synced!
            self.assertEqual(live, {"nemotron-base"})
            events.append(f"pipe:{adir}")

        def fake_http(method: str, url: str, payload: dict | None, timeout_s: float) -> tuple[int, str]:
            events.append(f"{method}:{url.split(':8101')[-1]}")
            if method == "GET" and url.endswith("/models"):
                return 200, json.dumps({"data": [{"id": m} for m in sorted(live)]})
            if method == "POST" and url.endswith("/unload_lora_adapter"):
                assert payload is not None
                live.remove(payload["lora_name"])
                return 200, "Success"
            if method == "POST" and url.endswith("/load_lora_adapter"):
                assert payload is not None
                self.assertFalse(payload["load_inplace"])
                live.add(payload["lora_name"])
                return 200, "Success"
            if method == "POST" and url.endswith("/reset_prefix_cache"):
                return 200, ""
            return 404, "not found"

        rcpt = vhl.sync_and_hot_swap(
            "http://192.0.2.10:8101/v1",
            {"g1_c0": "/workspace/nemotron-rsi-work/v17/adapters/g1/g1_c0"},
            base_model_id="nemotron-base",
            src_host="user@192.0.2.11",
            dst_host="user@192.0.2.10",
            max_loras=16,
            ssh_fn=fake_ssh,
            pipe_fn=fake_pipe,
            http_fn=fake_http,
        )
        self.assertEqual(rcpt["cold_boot_secs"], 0.0)
        self.assertTrue(rcpt["sha256_all_verified"])
        self.assertEqual(rcpt["pre_unload"]["unloaded"], ["stale_v16"])
        self.assertEqual(rcpt["swap"]["loaded"], ["g1_c0"])
        self.assertEqual(rcpt["swap"]["prefix_cache_reset"], "ok")
        self.assertEqual(rcpt["swap"]["live_models"], ["g1_c0", "nemotron-base"])
        self.assertLess(events.index("POST:/v1/unload_lora_adapter"), events.index("pipe:/workspace/nemotron-rsi-work/v17/adapters/g1/g1_c0"))
        self.assertLess(events.index("pipe:/workspace/nemotron-rsi-work/v17/adapters/g1/g1_c0"), events.index("POST:/v1/load_lora_adapter"))
        self.assertLess(events.index("POST:/v1/load_lora_adapter"), events.index("POST:/reset_prefix_cache"))

    def test_routed_skill_v4_endpoint_selection_respects_hot_lora_flag(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            (ws / "run_config.json").write_text(json.dumps({"hot_lora_parent": False}), encoding="utf-8")
            self.assertFalse(s4._use_hot_lora_parent(ws))
            self.assertEqual(s4._eval_endpoint(ws), s4.FORK_ENDPOINT_DEFAULT)

            (ws / "run_config.json").write_text(json.dumps({"hot_lora_parent": True}), encoding="utf-8")
            self.assertTrue(s4._use_hot_lora_parent(ws))
            self.assertEqual(s4._eval_endpoint(ws), s4.PARENT_ENDPOINT_DEFAULT)

    def test_trainer_max_seq_len_exceeds_unified_completion_cap_plus_prompt(self) -> None:
        import sleep_scale_tasks as sst

        self.assertGreaterEqual(s4.TRAINER_MAX_SEQ_LEN, sst.SS_UNIFIED_MAX_TOKENS + 1536)

    def test_interleave_stage_b_replay_starts_with_tier1_and_preserves_all(self) -> None:
        import routed_skill_trainer as rst

        t1 = [{"prompt": "p", "completion": f"t1_{i}", "id": f"t1_{i}"} for i in range(3)]
        t2 = [{"prompt": "p", "completion": f"t2_{i}", "id": f"t2_{i}"} for i in range(2)]
        out = s4.interleave_stage_b_replay(t1, t2)
        self.assertEqual([r["id"] for r in out], ["t1_0", "t2_0", "t1_1", "t2_1", "t1_2"])
        self.assertEqual([r["id"] for r in s4.interleave_stage_b_replay([], t2)], ["t2_0", "t2_1"])
        self.assertEqual([r["id"] for r in s4.interleave_stage_b_replay(t1, [])], ["t1_0", "t1_1", "t1_2"])

        pos = [{"prompt": "p", "completion": f"pos_{i}", "id": f"pos_{i}"} for i in range(4)]
        batches, _ = rst.build_cluster_schedule(
            recovered_misses=pos,
            in_cluster_replay=out,
            exact_steps=4,
            grad_accum=2,
            seed=42,
            placebo_shuffled=False,
            preserve_replay_order=True,
        )
        self.assertEqual([b[1]["id"] for b in batches], ["t1_0", "t2_0", "t1_1", "t2_1"])

        out_2to1 = s4.interleave_stage_b_replay(t1, t2, t1_per_cycle=2)
        self.assertEqual([r["id"] for r in out_2to1], ["t1_0", "t1_1", "t2_0", "t1_2", "t2_1"])
        batches_2to1, _ = rst.build_cluster_schedule(
            recovered_misses=pos,
            in_cluster_replay=out_2to1,
            exact_steps=4,
            grad_accum=2,
            seed=42,
            placebo_shuffled=False,
            preserve_replay_order=True,
        )
        self.assertEqual([b[1]["id"] for b in batches_2to1], ["t1_0", "t1_1", "t2_0", "t1_2"])

    def test_eval_split_routed_dedup_b1_caches_base_only_and_fails_closed_on_drift(self) -> None:
        from types import SimpleNamespace
        from unittest import mock
        import routed_skill_router as rsr
        import sleep_scale_stage as sss
        import sleep_scale_tasks as sst

        class _FakeTask:
            def __init__(self, idx: int) -> None:
                self.idx = idx
                self.fn_name = "f"
                self.test_cases = ()
            def format_prompt(self) -> str:
                return f"p_{self.idx}"

        class _FakeRouter:
            def __init__(self, mapping: dict[str, tuple[int | None, str]]) -> None:
                self.mapping = mapping
            def route(self, prompt: str, cyclic_shift_admitted: bool = False) -> rsr.RouteDecision:
                cid, aname = self.mapping[prompt]
                return rsr.RouteDecision(cid, 1.0, (), aname)

        tasks = [_FakeTask(i) for i in range(6)]
        g0_eval = {"ok": [False] * 6, "trunc_flags": [False] * 6, "think_counts": [0] * 6}
        calls: list[tuple[str, int]] = []

        def _fake_gen(ep, mid, prompt, temperature, seed, model_arch):
            idx = int(prompt.split("_")[1])
            calls.append((mid, idx))
            return sss.GenResponse(text=f"ok:{mid}:{idx}", token_ids=(1, 2), finish_reason="stop")

        def _fake_verify(pairs, max_workers=8):
            return [SimpleNamespace(ok=p[0].startswith("ok:g1_c") or p[0].startswith("ok:g2_c")) for p in pairs]

        cache: dict[tuple[str, int], tuple[bool, bool, int]] = {}
        # Tasks 0..3 are unrouted base_model (deduped with probe_max=2), tasks 4..5 are LoRA-routed (always live!)
        r_g1 = _FakeRouter({f"p_{i}": (None, "base_model") if i < 4 else (0, "g1_c0") for i in range(6)})
        r_g2 = _FakeRouter({f"p_{i}": (None, "base_model") if i < 4 else (0, "g1_c0") for i in range(6)})

        with mock.patch.object(sss, "_vllm_generate", side_effect=_fake_gen), \
             mock.patch.object(sst, "verify_python_batch_fast", side_effect=_fake_verify), \
             mock.patch.object(sss, "check_raw_think_token_ids", return_value=0):
            res_g1 = s4._eval_split_routed_dedup_b1(
                "http://mock", "base", tasks, router=r_g1, cyclic_shift_admitted=False, seed=100,
                g0_base_eval=g0_eval, probe_max=2, label="g1", eval_cache=cache,
            )
            # 2 base_model probes (0, 1) + 2 live LoRA calls (4, 5); tasks 2, 3 reused from base_model cache
            self.assertEqual(calls, [("base", 0), ("base", 1), ("g1_c0", 4), ("g1_c0", 5)])
            self.assertEqual(res_g1["cached_reused_n"], 2)
            self.assertEqual(res_g1["passed"], 2)

            calls.clear()
            res_g2 = s4._eval_split_routed_dedup_b1(
                "http://mock", "base", tasks, router=r_g2, cyclic_shift_admitted=False, seed=100,
                g0_base_eval=g0_eval, probe_max=2, label="g2", eval_cache=cache,
            )
            # LoRA calls (g1_c0 on 4, 5) MUST STILL RUN LIVE on GPU (never cached across arms!)
            self.assertEqual(calls, [("base", 0), ("base", 1), ("g1_c0", 4), ("g1_c0", 5)])
            self.assertEqual(res_g2["cached_reused_n"], 2)
            self.assertEqual(res_g2["passed"], 2)

            # Fail closed on parity drift in a cached base_model probe!
            with mock.patch.object(sst, "verify_python_batch_fast", return_value=[SimpleNamespace(ok=True) for _ in range(4)]):
                with self.assertRaises(rsr.RoutedSkillError) as ctx:
                    s4._eval_split_routed_dedup_b1(
                        "http://mock", "base", tasks, router=r_g2, cyclic_shift_admitted=False, seed=100,
                        g0_base_eval=g0_eval, probe_max=2, label="g2_drift", eval_cache=cache,
                    )
                self.assertEqual(ctx.exception.code, "E_SAME_SERVER_PARITY_DRIFT")


if __name__ == "__main__":
    unittest.main()

# SPDX-License-Identifier: MIT OR Apache-2.0
"""Offline CPU-only unit & CLI tests for `tools/nemotron-rsi/trainer_preflight.py`."""

from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any, Mapping
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools" / "nemotron-rsi"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import routed_skill_trainer as rst  # noqa: E402
import trainer_preflight as tp  # noqa: E402

PREFLIGHT_SCRIPT = TOOLS_DIR / "trainer_preflight.py"
TRAINER_SOURCE_PATH = TOOLS_DIR / "routed_skill_trainer.py"


class _FakeCUDA:
    def __init__(self, peak_vram_gb: float, *, available: bool = True) -> None:
        self._peak_bytes = int(peak_vram_gb * (1024.0**3))
        self._available = available

    def is_available(self) -> bool:
        return self._available

    def synchronize(self) -> None:
        return None

    def empty_cache(self) -> None:
        return None

    def max_memory_allocated(self) -> int:
        return self._peak_bytes


class _FakeTensor:
    def __init__(self, arr: np.ndarray) -> None:
        self._arr = np.asarray(arr)
        self.shape = self._arr.shape

    def to(self, _device: Any) -> _FakeTensor:
        return self

    def cpu(self) -> _FakeTensor:
        return self

    def numel(self) -> int:
        return int(self._arr.size)


class _FakeTorch:
    def __init__(self, peak_vram_gb: float) -> None:
        self.cuda = _FakeCUDA(peak_vram_gb)

    def no_grad(self) -> Any:
        class _Ctx:
            def __enter__(self) -> None:
                return None

            def __exit__(self, *_args: Any) -> None:
                return None

        return _Ctx()


class _FakeTokenizer:
    def apply_chat_template(
        self,
        msgs: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> str:
        _ = (tokenize, add_generation_prompt, enable_thinking)
        return "\n".join(f"{m['role']}: {m['content']}" for m in msgs) + "\nassistant: "

    @property
    def eos_token(self) -> str:
        return "<|im_end|>"

    def __call__(
        self,
        text: str,
        *,
        return_tensors: str = "pt",
        add_special_tokens: bool = True,
        truncation: bool = True,
        max_length: int = 4096,
    ) -> dict[str, _FakeTensor]:
        _ = (return_tensors, add_special_tokens, truncation)
        n_tok = min(max_length, max(4, len(text.split()) + 2))
        return {"input_ids": _FakeTensor(np.arange(n_tok, dtype=np.int64).reshape(1, n_tok))}


class _FakeModel:
    device = "cpu"

    def eval(self) -> None:
        return None


class _FakeResidentSession:
    """Offline stand-in for `routed_skill_trainer._ResidentTrainerSession`."""

    def __init__(
        self,
        *,
        load_secs: float,
        raw_step_secs: float,
        peak_vram_gb: float,
        orpo_pairs_used: int = 2,
        raise_on_run: Exception | None = None,
    ) -> None:
        self.load_secs = float(load_secs)
        self._raw_step_secs = float(raw_step_secs)
        self._orpo_pairs_used = int(orpo_pairs_used)
        self._raise_on_run = raise_on_run
        self._torch = _FakeTorch(peak_vram_gb)
        self.tokenizer = _FakeTokenizer()
        self.model = _FakeModel()
        self.ref_cache: dict[str, Any] = {}
        self.lora_enabled = True
        self.ran_manifest: dict[str, Any] | None = None

    def _set_lora_enabled(self, flag: bool) -> None:
        self.lora_enabled = bool(flag)

    def _seq_logprobs(self, input_ids: _FakeTensor, comp_start: int) -> _FakeTensor:
        n_comp = max(1, int(input_ids.shape[1]) - max(0, int(comp_start) - 1) - 1)
        return _FakeTensor(np.full((1, n_comp), -0.5, dtype=np.float32))

    def run_manifest(self, manifest: Mapping[str, Any], *, include_load_secs: bool = False) -> dict[str, Any]:
        _ = include_load_secs
        self.ran_manifest = dict(manifest)
        if self._raise_on_run is not None:
            raise self._raise_on_run
        return {
            "step0_max_lp_diff": 0.0,
            "jobs": [
                {
                    "adapter_name": manifest["jobs"][0]["adapter_name"],
                    "skipped": False,
                    "executed_steps": 1,
                    "elapsed_secs": self._raw_step_secs,
                    "orpo_pairs_used": self._orpo_pairs_used,
                }
            ],
        }


class TestProjectTrainingBudget(unittest.TestCase):
    def test_pass_nominal_and_wave1c_16_12_14(self) -> None:
        # Wave 1c routed specialists: slots 16/12/14 -> 42 candidate (ORPO) + 42 placebo = 84 total steps
        cand_steps = 16 + 12 + 14
        total_steps = 2 * cand_steps
        res = tp.project_training_budget(
            load_secs=400.0,
            ref_pass_secs=2.3,
            measured_step_secs=28.1,
            n_unique_ref_rows=184,
            total_steps=total_steps,
            orpo_active_steps=cand_steps,
            orpo_step_overhead_factor=0.65,
            surgery_sweep_secs=120.0,
            node6_timeout_secs=6000.0,
            dev_cap_secs=7200.0,
            node5_est_secs=850.0,
            peak_vram_gb=86.5,
            max_vram_gb=110.0,
            safety_margin=0.90,
        )
        self.assertEqual(res["verdict"], tp.PreflightVerdict.PASS.value)
        self.assertEqual(res["error_codes"], [])
        self.assertAlmostEqual(res["effective_steps"], 111.3, places=3)
        self.assertAlmostEqual(res["projected_node6_secs"], 4070.73, places=2)
        self.assertAlmostEqual(res["projected_dev_secs"], 4920.73, places=2)
        self.assertGreater(res["margin_node6_secs"], 1300.0)
        self.assertGreater(res["margin_dev_secs"], 1500.0)
        self.assertAlmostEqual(res["vram_headroom_gb"], 23.5, places=3)

    def test_fail_timeout_risk_wave1c_40_36_44(self) -> None:
        # Oversized schedule: slots 40/36/44 -> 120 candidate (ORPO) + 120 placebo = 240 total steps
        cand_steps = 40 + 36 + 44
        total_steps = 2 * cand_steps
        res = tp.project_training_budget(
            load_secs=400.0,
            ref_pass_secs=2.3,
            measured_step_secs=28.1,
            n_unique_ref_rows=184,
            total_steps=total_steps,
            orpo_active_steps=cand_steps,
            orpo_step_overhead_factor=0.65,
            surgery_sweep_secs=120.0,
            node6_timeout_secs=6000.0,
            dev_cap_secs=7200.0,
            node5_est_secs=850.0,
            peak_vram_gb=86.5,
            max_vram_gb=110.0,
            safety_margin=0.90,
        )
        self.assertEqual(res["verdict"], tp.PreflightVerdict.FAIL_TIMEOUT_RISK.value)
        self.assertIn("E_NODE6_TIMEOUT_RISK", res["error_codes"])
        self.assertIn("E_DEV_CAP_TIMEOUT_RISK", res["error_codes"])
        self.assertLess(res["margin_node6_secs"], 0.0)
        self.assertLess(res["margin_dev_secs"], 0.0)
        self.assertGreater(res["vram_headroom_gb"], 0.0)

    def test_fail_timeout_risk_node6_only(self) -> None:
        # Exceeds Node 6 safety cap (5400s), but total DEV (5550 + 200 = 5750s) is under DEV safety cap (6480s)
        res = tp.project_training_budget(
            load_secs=400.0,
            ref_pass_secs=2.0,
            measured_step_secs=50.0,
            n_unique_ref_rows=100,
            total_steps=100,
            orpo_active_steps=0,
            surgery_sweep_secs=120.0,
            node6_timeout_secs=6000.0,
            dev_cap_secs=7200.0,
            node5_est_secs=200.0,
            peak_vram_gb=80.0,
            max_vram_gb=110.0,
            safety_margin=0.90,
        )
        self.assertEqual(res["verdict"], tp.PreflightVerdict.FAIL_TIMEOUT_RISK.value)
        self.assertEqual(res["error_codes"], ["E_NODE6_TIMEOUT_RISK"])
        self.assertLess(res["margin_node6_secs"], 0.0)
        self.assertGreater(res["margin_dev_secs"], 0.0)

    def test_fail_timeout_risk_dev_cap_only(self) -> None:
        # Node 6 (5000s <= 5400s) passes, but high Node 5 estimate pushes DEV (6600s > 6480s) over DEV safety cap
        res = tp.project_training_budget(
            load_secs=400.0,
            ref_pass_secs=2.0,
            measured_step_secs=42.8,
            n_unique_ref_rows=100,
            total_steps=100,
            orpo_active_steps=0,
            surgery_sweep_secs=120.0,
            node6_timeout_secs=6000.0,
            dev_cap_secs=7200.0,
            node5_est_secs=1600.0,
            peak_vram_gb=80.0,
            max_vram_gb=110.0,
            safety_margin=0.90,
        )
        self.assertEqual(res["verdict"], tp.PreflightVerdict.FAIL_TIMEOUT_RISK.value)
        self.assertEqual(res["error_codes"], ["E_DEV_CAP_TIMEOUT_RISK"])
        self.assertGreater(res["margin_node6_secs"], 0.0)
        self.assertLess(res["margin_dev_secs"], 0.0)

    def test_fail_vram_risk(self) -> None:
        res = tp.project_training_budget(
            load_secs=400.0,
            ref_pass_secs=2.3,
            measured_step_secs=28.1,
            n_unique_ref_rows=100,
            total_steps=40,
            orpo_active_steps=20,
            peak_vram_gb=114.2,
            max_vram_gb=110.0,
        )
        self.assertEqual(res["verdict"], tp.PreflightVerdict.FAIL_VRAM_RISK.value)
        self.assertEqual(res["error_codes"], ["E_VRAM_LIMIT_EXCEEDED"])
        self.assertAlmostEqual(res["vram_headroom_gb"], -4.2, places=3)

    def test_invalid_inputs_fail_closed(self) -> None:
        with self.assertRaises(tp.TrainerPreflightError) as ctx1:
            tp.project_training_budget(
                load_secs=400.0,
                ref_pass_secs=2.0,
                measured_step_secs=25.0,
                n_unique_ref_rows=50,
                total_steps=20,
                orpo_active_steps=25,
            )
        self.assertEqual(ctx1.exception.code, "E_INVALID_BUDGET_INPUT")

        with self.assertRaises(tp.TrainerPreflightError) as ctx2:
            tp.project_training_budget(
                load_secs=400.0,
                ref_pass_secs=2.0,
                measured_step_secs=-1.0,
                n_unique_ref_rows=50,
                total_steps=20,
                orpo_active_steps=10,
            )
        self.assertEqual(ctx2.exception.code, "E_INVALID_BUDGET_INPUT")


class TestSelectLongestPreflightRows(unittest.TestCase):
    def test_prefers_longest_orpo_rejected_rows_over_longer_non_orpo(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test_preflight_rows_") as td:
            p1 = Path(td) / "slot_a.jsonl"
            p2 = Path(td) / "slot_b.jsonl"
            rows_a = [
                {
                    "task_id": "dev_huge_no_orpo",
                    "prompt": "P" * 5000,
                    "completion": "C" * 5000,
                },
                {
                    "task_id": "dev_orpo_short",
                    "prompt": "P" * 200,
                    "completion": "```rust\nfn ok() {}\n```",
                    "orpo_rejected": "fn bad() {}",
                },
                {
                    "task_id": "dev_orpo_degenerate_same",
                    "prompt": "P" * 4000,
                    "completion": "same_code_here",
                    "orpo_rejected": "same_code_here",
                },
            ]
            rows_b = [
                {
                    "task_id": "dev_orpo_longest_1",
                    "prompt": "P" * 900,
                    "completion": "```rust\n" + ("x" * 1200) + "\n```",
                    "orpo_rejected": "y" * 1600,
                },
                {
                    "task_id": "dev_orpo_longest_2",
                    "prompt": "P" * 800,
                    "completion": "```rust\n" + ("a" * 1100) + "\n```",
                    "orpo_rejected": "b" * 1000,
                },
            ]
            p1.write_text("\n".join(json.dumps(r) for r in rows_a) + "\n", encoding="utf-8")
            p2.write_text("\n".join(json.dumps(r) for r in rows_b) + "\n", encoding="utf-8")

            selected = tp.select_longest_preflight_rows([p1, p2], n_rows=2)
            self.assertEqual([r["task_id"] for r in selected], ["dev_orpo_longest_1", "dev_orpo_longest_2"])

            # Asking for 4 rows picks all 3 valid ORPO rows first, then the huge non-ORPO row
            selected_4 = tp.select_longest_preflight_rows([p1, p2], n_rows=4)
            self.assertEqual(
                [r["task_id"] for r in selected_4],
                ["dev_orpo_longest_1", "dev_orpo_longest_2", "dev_orpo_short", "dev_huge_no_orpo"],
            )

    def test_refuses_non_dev_split(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test_preflight_leak_") as td:
            p = Path(td) / "bad.jsonl"
            p.write_text(
                json.dumps({"task_id": "t1", "split": "lockbox", "prompt": "p", "completion": "c"}) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(tp.TrainerPreflightError) as ctx:
                tp.select_longest_preflight_rows([p], n_rows=2)
            self.assertEqual(ctx.exception.code, "E_PREFLIGHT_FORBIDDEN_SPLIT")


class TestNemotronMambaLoRAWrapperContract(unittest.TestCase):
    def test_real_routed_skill_trainer_wrapper_contract_passes(self) -> None:
        res = tp.audit_nemotron_mamba_lora_wrapper_contract()
        self.assertEqual(res["verdict"], tp.PreflightVerdict.PASS.value, msg=json.dumps(res, indent=2))
        self.assertTrue(res["passed"])
        self.assertEqual(res["error_codes"], [])
        self.assertEqual(res["model_arch"], rst.MODEL_ARCH_NEMOTRON_FULL)
        self.assertEqual(res["step0_max_abs_diff"], 0.0)
        self.assertLess(res["effective_weight_max_abs_diff"], 1e-5)
        self.assertGreater(res["mamba_lora_a_grad_norm"], 1e-3)
        self.assertGreater(res["mamba_lora_b_grad_norm"], 1e-3)
        self.assertLessEqual(res["finite_diff_max_rel_err"], 2.5e-2)
        self.assertGreaterEqual(res["finite_diff_coords_checked"], 12)
        self.assertTrue(all(res["checks"].values()))

        # Confirm exact target matching and decoy skipping
        matched = set(res["matched_modules"])
        self.assertIn("backbone.layers.0.mixer.out_proj", matched)
        self.assertIn("backbone.layers.2.mixer.out_proj", matched)
        self.assertIn("backbone.layers.1.mixer.shared_experts.up_proj", matched)
        self.assertIn("backbone.layers.1.mixer.shared_experts.down_proj", matched)
        self.assertIn("backbone.layers.5.mixer.q_proj", matched)
        self.assertIn("backbone.layers.5.mixer.o_proj", matched)
        for m in matched:
            self.assertNotIn("in_proj", m)
            self.assertNotIn(".experts.", m)
            self.assertFalse(m.startswith("mtp."))

    def test_negative_control_missing_weight_property_fails_closed(self) -> None:
        src = TRAINER_SOURCE_PATH.read_text(encoding="utf-8")
        # Strip `@property def weight(self) ...` from _PEFTLoRALinear
        mutated, count = re.subn(
            r"            @property\n            def weight\(self\) -> Any:.*?            @property\n            def bias",
            "            @property\n            def bias",
            src,
            count=1,
            flags=re.DOTALL,
        )
        self.assertEqual(count, 1, "Failed to mutate `_PEFTLoRALinear.weight` in negative-control test")

        res = tp.audit_nemotron_mamba_lora_wrapper_contract(trainer_source=mutated)
        self.assertEqual(res["verdict"], tp.PreflightVerdict.FAIL_CONTRACT_DEFECT.value)
        self.assertFalse(res["passed"])
        self.assertIn("E_WRAPPER_MISSING_WEIGHT_PROPERTY", res["error_codes"])
        self.assertFalse(res["checks"]["wrapper_properties"])

    def test_negative_control_weight_ignores_lora_b_fails_closed(self) -> None:
        src = TRAINER_SOURCE_PATH.read_text(encoding="utf-8")
        # Replace `weight` body so it always returns `self.base.weight` (ignoring lora_b / lora_a)
        mutated, count = re.subn(
            r"            @property\n            def weight\(self\) -> Any:.*?            @property\n            def bias",
            "            @property\n            def weight(self) -> Any:\n                return self.base.weight\n\n            @property\n            def bias",
            src,
            count=1,
            flags=re.DOTALL,
        )
        self.assertEqual(count, 1, "Failed to mutate `_PEFTLoRALinear.weight` body in negative-control test")

        res = tp.audit_nemotron_mamba_lora_wrapper_contract(trainer_source=mutated)
        self.assertEqual(res["verdict"], tp.PreflightVerdict.FAIL_CONTRACT_DEFECT.value)
        self.assertFalse(res["passed"])
        self.assertIn("E_WEIGHT_PROPERTY_IGNORES_LORA", res["error_codes"])
        self.assertIn("E_MAMBA_DIRECT_WEIGHT_GRAD_DEFECT", res["error_codes"])
        self.assertFalse(res["checks"]["effective_weight"])
        self.assertFalse(res["checks"]["mamba_weight_grad_check"])

    def test_negative_control_weight_detaches_delta_breaks_autograd(self) -> None:
        src = TRAINER_SOURCE_PATH.read_text(encoding="utf-8")
        mutated = src.replace(
            "return self.base.weight + delta.to(device=self.base.weight.device, dtype=self.base.weight.dtype)",
            "return self.base.weight + delta.detach().to(device=self.base.weight.device, dtype=self.base.weight.dtype)",
            1,
        )
        self.assertNotEqual(mutated, src)

        res = tp.audit_nemotron_mamba_lora_wrapper_contract(trainer_source=mutated)
        self.assertEqual(res["verdict"], tp.PreflightVerdict.FAIL_CONTRACT_DEFECT.value)
        self.assertFalse(res["passed"])
        self.assertIn("E_MAMBA_DIRECT_WEIGHT_GRAD_DEFECT", res["error_codes"])
        self.assertFalse(res["checks"]["mamba_weight_grad_check"])


class TestRunPreflight1StepOffline(unittest.TestCase):
    def _write_wave1c_manifest(self, root: Path, slot_steps: Mapping[str, int]) -> Path:
        root.mkdir(parents=True, exist_ok=True)
        jobs: list[dict[str, Any]] = []
        for idx, (slot, steps) in enumerate(slot_steps.items()):
            sft_p = root / f"sft_{slot}.jsonl"
            rep_p = root / f"rep_{slot}.jsonl"
            pos_rows = [
                {
                    "task_id": f"{slot}_pos_{i}",
                    "prompt": f"Solve {slot} task {i}: " + ("code " * (40 + i)),
                    "completion": f"```rust\nfn {slot}_{i}() -> u64 {{ {i} }}\n```",
                    "orpo_rejected": f"fn bad_{slot}_{i}() -> u64 {{ {i + 1} }}",
                }
                for i in range(60)
            ]
            rep_rows = [
                {
                    "task_id": f"{slot}_rep_{i}",
                    "prompt": f"Replay {slot} {i}",
                    "completion": f"```rust\nfn rep_{i}() {{}}\n```",
                }
                for i in range(8)
            ]
            sft_p.write_text("\n".join(json.dumps(r) for r in pos_rows) + "\n", encoding="utf-8")
            rep_p.write_text("\n".join(json.dumps(r) for r in rep_rows) + "\n", encoding="utf-8")
            jobs.append(
                {
                    "adapter_name": f"B1_{slot}",
                    "out_adapter_dir": str(root / "adapters" / f"B1_{slot}"),
                    "sft_jsonl": str(sft_p),
                    "replay_jsonl": str(rep_p),
                    "max_steps": int(steps),
                    "placebo_shuffled": False,
                    "seed": 100 + idx,
                }
            )
            jobs.append(
                {
                    "adapter_name": f"placebo_B1_{slot}",
                    "out_adapter_dir": str(root / "adapters" / f"placebo_B1_{slot}"),
                    "sft_jsonl": str(sft_p),
                    "replay_jsonl": str(rep_p),
                    "max_steps": int(steps),
                    "placebo_shuffled": True,
                    "seed": 200 + idx,
                }
            )
        manifest = {
            "model_arch": rst.MODEL_ARCH_NEMOTRON_FULL,
            "base_model_dir": str(root / "fake_model"),
            "out_receipt": str(root / "train_receipt.json"),
            "use_chat_template": True,
            "system_prompt": "You are a code synthesis specialist.",
            "lora_rank": 32,
            "lora_alpha": 64.0,
            "orpo_lambda": 0.10,
            "orpo_beta": 0.10,
            "grad_accum": 2,
            "max_epochs": 2.5,
            "max_seq_len": 4096,
            "weight_surgery_sweep": True,
            "enable_logit_margin_probe": True,
            "jobs": jobs,
        }
        mpath = root / "manifest.json"
        mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return mpath

    def test_preflight_1step_pass_and_fail_timeout_and_oom(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test_preflight_1step_") as td:
            root = Path(td)
            # 1. Wave 1c (16/12/14) PASS with realistic 1-step ORPO measurement (28.1 * 1.65 = 46.365s)
            m_pass = self._write_wave1c_manifest(root / "w1c_pass", {"noble": 16, "triton": 12, "pyfix_sys": 14})
            out_pass = root / "rcpt_pass.json"
            fake_sess = _FakeResidentSession(load_secs=400.0, raw_step_secs=46.365, peak_vram_gb=88.0, orpo_pairs_used=2)
            rc = tp.run_preflight_1step_for_manifest(
                m_pass,
                out_pass,
                session_factory=lambda **_kw: fake_sess,
            )
            self.assertEqual(rc, 0)
            rcpt = json.loads(out_pass.read_text(encoding="utf-8"))
            self.assertEqual(rcpt["verdict"], tp.PreflightVerdict.PASS.value)
            self.assertEqual(rcpt["workload"]["total_steps"], 84)
            self.assertEqual(rcpt["workload"]["orpo_active_steps"], 42)
            self.assertAlmostEqual(rcpt["measured"]["measured_step_secs"], 28.1, places=2)
            self.assertEqual(len(fake_sess.ref_cache), 2)
            self.assertEqual(fake_sess.ran_manifest["jobs"][0]["max_steps"], 1)

            # 2. Oversized (40/36/44) FAIL_TIMEOUT_RISK -> exit code 2
            m_fail = self._write_wave1c_manifest(root / "w1c_fail", {"noble": 40, "triton": 36, "pyfix_sys": 44})
            out_fail = root / "rcpt_fail.json"
            rc2 = tp.run_preflight_1step_for_manifest(
                m_fail,
                out_fail,
                session_factory=lambda **_kw: _FakeResidentSession(
                    load_secs=400.0, raw_step_secs=46.365, peak_vram_gb=88.0, orpo_pairs_used=2
                ),
            )
            self.assertEqual(rc2, 2)
            rcpt2 = json.loads(out_fail.read_text(encoding="utf-8"))
            self.assertEqual(rcpt2["verdict"], tp.PreflightVerdict.FAIL_TIMEOUT_RISK.value)

            # 3. Simulated CUDA OOM -> FAIL_VRAM_RISK + exit code 2
            out_oom = root / "rcpt_oom.json"
            rc3 = tp.run_preflight_1step_for_manifest(
                m_pass,
                out_oom,
                session_factory=lambda **_kw: _FakeResidentSession(
                    load_secs=400.0,
                    raw_step_secs=46.365,
                    peak_vram_gb=120.0,
                    raise_on_run=RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB"),
                ),
            )
            self.assertEqual(rc3, 2)
            rcpt3 = json.loads(out_oom.read_text(encoding="utf-8"))
            self.assertEqual(rcpt3["verdict"], tp.PreflightVerdict.FAIL_VRAM_RISK.value)
            self.assertIn("E_CUDA_OOM", rcpt3["error_codes"])


class TestCLISubcommands(unittest.TestCase):
    def _run_cli(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(PREFLIGHT_SCRIPT), *args],
            capture_output=True,
            text=True,
            check=False,
        )

    def test_cli_verify_wrapper_contract_exits_0(self) -> None:
        proc = self._run_cli("verify-wrapper-contract")
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["verdict"], tp.PreflightVerdict.PASS.value)
        self.assertTrue(payload["passed"])

    def test_cli_check_budget_pass_and_fail_exit_codes(self) -> None:
        # PASS: Wave 1c 16/12/14
        proc_ok = self._run_cli(
            "check-budget",
            "--load-secs", "400",
            "--ref-pass-secs", "2.3",
            "--measured-step-secs", "28.1",
            "--n-unique-ref-rows", "184",
            "--total-steps", "84",
            "--orpo-active-steps", "42",
            "--peak-vram-gb", "86.5",
        )
        self.assertEqual(proc_ok.returncode, 0, msg=proc_ok.stderr)
        self.assertEqual(json.loads(proc_ok.stdout)["verdict"], tp.PreflightVerdict.PASS.value)

        # FAIL_TIMEOUT_RISK: 40/36/44
        proc_to = self._run_cli(
            "check-budget",
            "--load-secs", "400",
            "--ref-pass-secs", "2.3",
            "--measured-step-secs", "28.1",
            "--n-unique-ref-rows", "184",
            "--total-steps", "240",
            "--orpo-active-steps", "120",
            "--peak-vram-gb", "86.5",
        )
        self.assertNotEqual(proc_to.returncode, 0)
        self.assertEqual(proc_to.returncode, 2)
        self.assertEqual(json.loads(proc_to.stdout)["verdict"], tp.PreflightVerdict.FAIL_TIMEOUT_RISK.value)

        # FAIL_VRAM_RISK
        proc_vram = self._run_cli(
            "check-budget",
            "--load-secs", "400",
            "--ref-pass-secs", "2.3",
            "--measured-step-secs", "28.1",
            "--n-unique-ref-rows", "100",
            "--total-steps", "40",
            "--orpo-active-steps", "20",
            "--peak-vram-gb", "118.0",
        )
        self.assertEqual(proc_vram.returncode, 2)
        self.assertEqual(json.loads(proc_vram.stdout)["verdict"], tp.PreflightVerdict.FAIL_VRAM_RISK.value)

        # Invalid args -> fail-closed exit code 2
        proc_inv = self._run_cli(
            "check-budget",
            "--load-secs", "400",
            "--ref-pass-secs", "2.3",
            "--measured-step-secs", "28.1",
            "--n-unique-ref-rows", "100",
            "--total-steps", "10",
            "--orpo-active-steps", "20",
        )
        self.assertEqual(proc_inv.returncode, 2)
        self.assertEqual(json.loads(proc_inv.stdout)["verdict"], tp.PreflightVerdict.FAIL_CONTRACT_DEFECT.value)


if __name__ == "__main__":
    unittest.main(verbosity=2)

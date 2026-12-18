"""Unit & live Noble v3 compiler regression tests for Sprint 76 (`Nemotron-NobleV3-RSI`)."""

from __future__ import annotations

import random
import sys
from pathlib import Path

_RSI_DIR = Path(__file__).resolve().parents[1] / "tools" / "nemotron-rsi"
if str(_RSI_DIR) not in sys.path:
    sys.path.insert(0, str(_RSI_DIR))

import noble_v3_tasks as nt  # noqa: E402
import routed_skill_v2_stage as v2  # noqa: E402
import sleep_scale_tasks as sst  # noqa: E402


def test_noble_binary_present() -> None:
    assert nt.NOBLE_BIN.is_file(), f"Missing {nt.NOBLE_BIN} (install from OnixResearch/noble-lang)"


def test_all_8_noble_families_positive_and_stub_kill() -> None:
    rng = random.Random(20280101)
    t1_sample = []
    t2_sample = []
    seen_fps: set[str] = set()
    for fam, builder in nt.NOBLE_ALL_BUILDERS.items():
        tier = 1 if "_t1_" in fam else 2
        tasks = [builder(rng, f"ut_{fam}_{i}", "test", tier) for i in range(4)]
        for t in tasks:
            assert t.semantic_fingerprint not in seen_fps, f"duplicate fingerprint in {fam}"
            seen_fps.add(t.semantic_fingerprint)
            assert sst.system_prompt_for_prompt(t.format_prompt()) == nt.NOBLE_V3_SYSTEM_PROMPT
        if tier == 1:
            t1_sample.extend(tasks[:1])
        else:
            t2_sample.extend(tasks[:1])
        pos = sst.verify_tasks_batch_fast([(t.format_reference_completion(), t) for t in tasks], max_workers=8)
        stub = sst.verify_tasks_batch_fast([(f"```rust\n{t.stub_code}\n```", t) for t in tasks], max_workers=8)
        assert all(r.ok for r in pos), f"{fam} positive control failed: {[(r.err_code, r.first_failure_feedback) for r in pos if not r.ok]}"
        assert not any(r.ok for r in stub), f"{fam} stub unexpectedly passed"
    assert v2.check_wrapper_boilerplate_parity(t1_sample, t2_sample)


def test_red_team_ct_signed_shr_and_atomic_rollback_rejected() -> None:
    # 1. Constant-time secret-dependent branch rejected with E_R2N_CT_SECRET_BRANCH
    t_ct = nt.NOBLE_T2_BUILDERS["noble_t2_ct_tag_select"](random.Random(1), "rt_ct", "test", 2)
    leaky = t_ct.reference_code.replace(
        "let nz: u64 = (diff | 0u64.wrapping_sub(diff)) >> 63u64;",
        "let mut nz: u64 = 0u64;\n    if diff != 0u64 { nz = 1u64; }",
    )
    r_ct = nt.verify_noble_solution(f"```rust\n{leaky}\n```", noble_spec=t_ct.noble_spec)
    assert not r_ct.ok and "CT" in r_ct.err_code

    # 2. Signed i64 >> k rejected fail-closed
    t_q16 = nt.NOBLE_T2_BUILDERS["noble_t2_q16_gemv_relu"](random.Random(2), "rt_q16", "test", 2)
    bad_shr = t_q16.reference_code.replace(
        "let lsr: u64 = (scaled as u64) >> 16u64;",
        "let lsr: u64 = (scaled >> 16u64) as u64;",
    )
    r_q16 = nt.verify_noble_solution(f"```rust\n{bad_shr}\n```", noble_spec=t_q16.noble_spec)
    assert not r_q16.ok and "SIGNED_SHR" in r_q16.err_code

    # 3. Non-atomic buffer mutation before rollback rejected with E_EVAL_WRONG_BUFFER
    t_slab = nt.NOBLE_T2_BUILDERS["noble_t2_slab_batch"](random.Random(3), "rt_slab", "test", 2)
    mut_early = t_slab.reference_code.replace(
        "if va < amt.wrapping_add(",
        "write_u64_le(state, 0u64, b0.wrapping_add(1u64));\n            if va < amt.wrapping_add(",
        1,
    )
    r_slab = nt.verify_noble_solution(f"```rust\n{mut_early}\n```", noble_spec=t_slab.noble_spec)
    assert not r_slab.ok and r_slab.err_code == "E_EVAL_WRONG_BUFFER"
    assert "failing_case_args=" in r_slab.first_failure_feedback


def test_nemotron_trainer_chat_template_alignment() -> None:
    import routed_skill_trainer as rst  # noqa: PLC0415

    class _FakeIds:
        def __init__(self, n: int) -> None:
            self.shape = (1, n)

    class _FakeTok:
        eos_token = "<|im_end|>"

        def __init__(self) -> None:
            self.calls: list[dict[str, object]] = []

        def apply_chat_template(self, msgs, *, tokenize=False, add_generation_prompt=True, enable_thinking=False):
            self.calls.append({"msgs": msgs, "tokenize": tokenize, "add_gen": add_generation_prompt, "think": enable_thinking})
            return f"<|im_start|>system\n{msgs[0]['content']}<|im_end|>\n<|im_start|>user\n{msgs[1]['content']}<|im_end|>\n<|im_start|>assistant\n<think></think>"

        def __call__(self, text: str, **kwargs):
            return {"input_ids": _FakeIds(len(text))}

    tok = _FakeTok()
    full_ids, p_len = rst.tokenize_training_pair(
        tok,
        "USR_PROMPT",
        "```rust\npub fn f() -> i64 { return 0i64; }\n```",
        max_seq_len=4096,
        model_arch=rst.MODEL_ARCH_NEMOTRON,
        system_prompt=nt.NOBLE_V3_SYSTEM_PROMPT,
        use_chat_template=True,
    )
    assert len(tok.calls) == 1
    assert tok.calls[0]["think"] is False
    assert tok.calls[0]["msgs"][0]["content"] == nt.NOBLE_V3_SYSTEM_PROMPT
    assert full_ids.shape[1] > p_len


def test_blind_lockbox_cli_accepts_noble_nssa_t2() -> None:
    import subprocess

    script = _RSI_DIR / "routed_skill_v4_stage.py"
    # Verify argparse accepts `--lockbox-prefix noble-nssa-t2 --cohorts 5` without invalid-choice error
    proc = subprocess.run(
        [sys.executable, str(script), "blind-lockbox", "--ws-dir", "/tmp/nonexistent_noble_lb_test", "--lockbox-prefix", "noble-nssa-t2", "--cohorts", "5"],
        text=True,
        capture_output=True,
        check=False,
    )
    assert "invalid choice" not in (proc.stderr or ""), proc.stderr
    assert proc.returncode != 2, proc.stderr

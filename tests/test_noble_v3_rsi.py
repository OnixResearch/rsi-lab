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


def test_noble_turn2_keeps_verifier_feedback_and_helpers_unless_stuck() -> None:
    import sleep_scale_stage as sss  # noqa: PLC0415

    rng = random.Random(20280415)
    t_seed = nt.NOBLE_T1_BUILDERS["noble_t1_ct_fold"](rng, "t_seed", "dev", 1)
    t_fix = nt.NOBLE_T1_BUILDERS["noble_t1_ct_fold"](rng, "t_fix", "dev", 1)
    t_stuck = nt.NOBLE_T1_BUILDERS["noble_t1_ct_fold"](rng, "t_stuck", "dev", 1)

    seen_prompts: dict[str, list[str]] = {"t_fix": [], "t_stuck": []}

    def _fake_gen(prompt: str, temp: float, seed_val: int) -> sss.GenResponse:
        # Turn 0: t_seed solves immediately (seeds helper_bank); t_fix and t_stuck fail.
        if t_seed.problem_statement in prompt:
            return sss.GenResponse(text=t_seed.format_reference_completion(), finish_reason="stop", token_ids=())
        if t_fix.problem_statement in prompt:
            seen_prompts["t_fix"].append(prompt)
            n = len(seen_prompts["t_fix"])
            if n == 1:
                return sss.GenResponse(text=f"```rust\n{t_fix.stub_code}\n```", finish_reason="stop", token_ids=())
            if n == 2:
                # Non-identical failing attempt -> NOT stuck on Turn 2
                alt_bad = t_fix.stub_code.replace("0i64", "1i64")
                return sss.GenResponse(text=f"```rust\n{alt_bad}\n```", finish_reason="stop", token_ids=())
            return sss.GenResponse(text=t_fix.format_reference_completion(), finish_reason="stop", token_ids=())
        if t_stuck.problem_statement in prompt:
            seen_prompts["t_stuck"].append(prompt)
            n = len(seen_prompts["t_stuck"])
            if n <= 2:
                # Identical failing attempt on Turn 0 and Turn 1 -> stuck=True on Turn 2
                return sss.GenResponse(text=f"```rust\n{t_stuck.stub_code}\n```", finish_reason="stop", token_ids=())
            return sss.GenResponse(text=t_stuck.format_reference_completion(), finish_reason="stop", token_ids=())
        raise AssertionError("unexpected prompt")

    res = sss.run_inner_search_loop(
        tasks=[t_seed, t_fix, t_stuck],
        generate_fn=_fake_gen,
        max_repair_turns=2,
        repair_temp=0.80,
        seed=42,
    )
    assert res["g0_solved_count"] == 1
    assert res["recovered_misses_count"] == 2
    assert len(seen_prompts["t_fix"]) == 3
    assert len(seen_prompts["t_stuck"]) == 3
    # Non-stuck Turn 2 for t_fix MUST receive BOTH prior attempt/verifier feedback AND helper_bank
    t_fix_turn2 = seen_prompts["t_fix"][2]
    assert "--- Repair Turn 2 ---" in t_fix_turn2 and "Noble compiler / @ct / interpreter feedback:" in t_fix_turn2
    assert t_seed.reference_code.splitlines()[1].strip() in t_fix_turn2
    # Stuck Turn 2 for t_stuck MUST drop prior_code anchoring while STILL preserving helper_bank
    t_stuck_turn2 = seen_prompts["t_stuck"][2]
    assert "--- Repair Turn 2 ---" not in t_stuck_turn2
    assert t_seed.reference_code.splitlines()[1].strip() in t_stuck_turn2


def test_trainer_daemon_cli_and_atomic_json(tmp_path: Path | None = None) -> None:
    import tempfile
    import routed_skill_trainer as rst  # noqa: PLC0415

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "ready.json"
        rst._atomic_write_json(p, {"status": "ready", "load_secs": 0.0})
        assert p.is_file() and not (Path(td) / "ready.json.tmp").exists()
        assert rst.MAX_REF_CACHE_ENTRIES == 512
        try:
            rst.main(["--daemon-dir", td])
            raise AssertionError("expected E_DAEMON_ARGS when --base-model-dir omitted")
        except rst.RoutedSkillTrainError as exc:
            assert exc.code == "E_DAEMON_ARGS"


def test_surprise_token_weighting_focuses_on_hard_g0_errors() -> None:
    import routed_skill_trainer as rst  # noqa: PLC0415

    # alpha=0.0 is exact uniform weighting
    assert rst.compute_surprise_token_weights([-0.01, -4.6], alpha=0.0) == [1.0, 1.0]
    # Default calibrated dynamic range (floor=0.25, cap=4.0 -> <=16x ratio) boosts hard G0 error tokens without starving syntax
    ws = rst.compute_surprise_token_weights([-0.01] * 99 + [-4.6], alpha=1.0)
    assert abs(sum(ws) / len(ws) - 1.0) < 1e-9
    assert 10.0 < (ws[-1] / ws[0]) <= 16.0
    # Explicit wide bounds remain supported when requested
    ws_wide = rst.compute_surprise_token_weights([-0.01] * 99 + [-4.6], alpha=2.0, floor=0.05, cap=8.0)
    assert abs(sum(ws_wide) / len(ws_wide) - 1.0) < 1e-9
    assert ws_wide[-1] > 50.0 * ws_wide[0]
    # Invalid bounds fail closed
    try:
        rst.compute_surprise_token_weights([-0.1], alpha=1.0, floor=0.0, cap=4.0)
        raise AssertionError("expected E_SURPRISE_WEIGHT_BOUNDS for floor=0")
    except rst.RoutedSkillTrainError as exc:
        assert exc.code == "E_SURPRISE_WEIGHT_BOUNDS"


def test_should_admit_g1_cluster_rejects_zero_gain_below_ceiling() -> None:
    import routed_skill_v4_stage as v4  # noqa: PLC0415

    # Unsaturated cluster (G0=3/6=50% < 75%) with 0W:0L is rejected when ceiling_pass_rate=0.75
    adm, reason, rec = v4.should_admit_g1_cluster(
        g0_ok=[True, True, True, False, False, False],
        g1_ok=[True, True, True, False, False, False],
        final_loss=0.03,
        max_train_loss=0.25,
        ceiling_pass_rate=0.75,
    )
    assert not adm and reason == "zero_gain_below_ceiling" and rec["net"] == 0
    # Near-ceiling cluster (G0=5/6=83.3% >= 75%) with 0W:0L IS admitted to preserve mastery for G2 inheritance
    adm_c, reason_c, _ = v4.should_admit_g1_cluster(
        g0_ok=[True, True, True, True, True, False],
        g1_ok=[True, True, True, True, True, False],
        final_loss=0.02,
        max_train_loss=0.25,
        ceiling_pass_rate=0.75,
    )
    assert adm_c and reason_c is None
    # Strict positive gain (0/6 -> 5/6) is always admitted regardless of G0 baseline
    adm_g, reason_g, rec_g = v4.should_admit_g1_cluster(
        g0_ok=[False] * 6,
        g1_ok=[True, True, True, True, True, False],
        final_loss=0.05,
        max_train_loss=0.25,
        ceiling_pass_rate=0.75,
    )
    assert adm_g and reason_g is None and rec_g["net"] == 5


def test_strip_dead_shadowed_for_inits_removes_dead_and_preserves_live() -> None:
    dead_code = """pub fn f(io: &[u8], rlen: u64) -> i64 {
    let mut acc: u64 = 0u64;
    let mut j: u64 = 0u64;
    for j in 0..rlen {
        acc = acc.wrapping_add(io[j & 127u64] as u64);
    }
    return acc as i64;
}"""
    cleaned = nt.strip_dead_shadowed_for_inits(dead_code)
    assert "let mut j" not in cleaned
    assert "for j in 0..rlen {" in cleaned
    assert "let mut acc: u64 = 0u64;" in cleaned

    live_code = """pub fn g(rlen: u64) -> i64 {
    let mut j: u64 = 42u64;
    for j in 0..rlen {
        let _x: u64 = j;
    }
    return j as i64;
}"""
    preserved = nt.strip_dead_shadowed_for_inits(live_code)
    assert "let mut j: u64 = 42u64;" in preserved

    rhs_ref_code = """pub fn h(n: u64) -> i64 {
    let mut j: u64 = n;
    for j in 0..j {
        let _x: u64 = j;
    }
    return 0i64;
}"""
    preserved_rhs = nt.strip_dead_shadowed_for_inits(rhs_ref_code)
    assert "let mut j: u64 = n;" in preserved_rhs


def test_should_admit_g1_cluster_uses_certified_noble_ca_store_when_installed() -> None:
    import routed_skill_v4_stage as v4  # noqa: PLC0415

    adm, reason, rec = v4.should_admit_g1_cluster(
        g0_ok=[True, True, False, False, False, False],
        g1_ok=[True, True, True, True, True, False],
        final_loss=0.03,
        max_train_loss=0.25,
        ceiling_pass_rate=0.75,
    )
    assert adm and reason is None and rec["wins"] == 3 and rec["losses"] == 0
    if v4._resolve_rsi_noble_ca_bin() is not None:
        ng = rec["noble_paired_gate"]
        assert ng["execution_mode"] == "certified_triple_kernel_noble_ca_store"
        assert ng["kernel"] == "rsi_paired_gate"
        assert len(ng["receipt_blake3"]) == 64



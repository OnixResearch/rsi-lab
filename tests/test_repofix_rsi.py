"""Regression and unit tests for Sprint 75 Multi-File Stateful Python Repo Bug-Fix RSI."""

from __future__ import annotations

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "nemotron-rsi"))

import repofix_tasks as rt  # noqa: E402
import routed_skill_router as rsr  # noqa: E402
import routed_skill_v2_stage as v2  # noqa: E402
import routed_skill_v4_stage as v4  # noqa: E402
import routed_skill_v4_tasks as t4  # noqa: E402
import sleep_scale_tasks as sst  # noqa: E402


def test_repofix_positive_and_rule_kill_all_8_families() -> None:
    rng = random.Random(20261217)
    tasks = [
        fn(rng, f"{fam}_{i}", "dev", 1 if fam in rt.REPO_T1_BUILDERS else 2)
        for fam, fn in rt.REPO_ALL_BUILDERS.items()
        for i in range(2)
    ]
    pos = sst.verify_tasks_batch_fast([(t.format_reference_completion(), t) for t in tasks])
    assert all(r.ok for r in pos), [(t.family, r.err_code, r.first_failure_feedback) for t, r in zip(tasks, pos) if not r.ok]

    rk = sst.run_rule_kill_control(tasks)
    assert rk["passed"] == 0
    assert rk["pass_rate"] == 0.0
    assert rk["rule_kill_ok"] is True


def test_parse_repo_patch_tolerates_angle_drift_and_rejects_redteam() -> None:
    editable = ("ledger_pkg/policy.py", "ledger_pkg/ops.py")
    base_names = ("ledger_pkg/models.py", "ledger_pkg/policy.py", "ledger_pkg/ops.py", "ledger_pkg/runner.py")

    # Tolerates 1..5 angle brackets, markdown fences, and echoed read-only files
    noisy = (
        "<<<FILE: ledger_pkg/models.py>>>\n# ignored readonly\n<<<END_FILE>>\n"
        "<<<FILE: ledger_pkg/policy.py>>>\n```python\nX = 1\n```\n<<<END_FILE>\n"
        "<<<FILE: ledger_pkg/ops.py>>>>\nY = 2\n<<<END_FILE>>>>>\n"
    )
    parsed, err = rt.parse_repo_patch(noisy, editable, base_file_names=base_names)
    assert err == "E_NONE"
    assert parsed == {"ledger_pkg/policy.py": "X = 1\n", "ledger_pkg/ops.py": "Y = 2\n"}

    # Rejects path traversal, unknown files, missing files
    bad_trav, err_trav = rt.parse_repo_patch("<<<FILE: ../evil.py>>>\nX=1\n<<<END_FILE>>>", editable)
    assert bad_trav is None and err_trav == "E_REPO_PATH_TRAVERSAL"

    bad_unk, err_unk = rt.parse_repo_patch("<<<FILE: ledger_pkg/other.py>>>\nX=1\n<<<END_FILE>>>", editable)
    assert bad_unk is None and err_unk.startswith("E_REPO_UNKNOWN_FILE:")

    bad_miss, err_miss = rt.parse_repo_patch("<<<FILE: ledger_pkg/policy.py>>>\nX=1\n<<<END_FILE>>>", editable)
    assert bad_miss is None and "ledger_pkg/ops.py" in err_miss


def test_audit_repo_patch_ast_blocks_unsafe_imports_and_calls() -> None:
    ok_safe, err_safe, _ = rt.audit_repo_patch_ast(
        {"ledger_pkg/ops.py": "from .models import Account\nimport math\ndef f(x: int) -> int:\n    return math.gcd(x, 6)\n"},
        "ledger_pkg",
    )
    assert ok_safe and err_safe == "E_NONE"

    ok_os, err_os, _ = rt.audit_repo_patch_ast({"ledger_pkg/ops.py": "import os\n"}, "ledger_pkg")
    assert not ok_os and err_os == "E_PY_FORBIDDEN_IMPORT:os"

    ok_eval, err_eval, _ = rt.audit_repo_patch_ast({"ledger_pkg/ops.py": "x = eval('1')\n"}, "ledger_pkg")
    assert not ok_eval and err_eval == "E_PY_FORBIDDEN_CALL:eval"


def test_repofix_v4_corpus_zero_overlap_and_router_alignment() -> None:
    corpus = t4.build_routed_skill_v4_corpus(
        base_seed=2026121700,
        prior_manifests=(),
        tier1_families=rt.REPO_T1_FAMILIES,
        tier2_families=rt.REPO_T2_FAMILIES,
        g1_per_family=6,
        g2_per_family=6,
        cg1_per_family=2,
        cg2_per_family=2,
        guard_per_family=4,
        guard_tier=1,
        eval_t2_per_family=6,
    )
    assert v2.check_wrapper_boilerplate_parity(corpus.dev_search_g1_64, corpus.dev_search_g2_40)

    # Zero semantic fingerprint overlap across DEV vs EVAL splits
    dev_fps = {
        t.semantic_fingerprint
        for t in (
            corpus.dev_search_g1_64
            + corpus.dev_search_g2_40
            + corpus.dev_cluster_gate_g1_16
            + corpus.dev_cluster_gate_g2_16
            + corpus.dev_guard_32
        )
    }
    eval_fps = {t.semantic_fingerprint for t in corpus.eval_confirm_80}
    assert dev_fps.isdisjoint(eval_fps)

    # Zero-label router purity == 1.000 and 1-to-1 T1 <-> T2 cluster alignment
    router = rsr.UnsupervisedSkillRouter.fit(
        dev_prompts=[t.format_prompt() for t in corpus.dev_search_g1_64],
        ood_cal_prompts=corpus.dev_ood_cal_prompts,
        k=4,
        seed=20261217,
    )
    t1_map = {}
    for t in corpus.dev_guard_32:
        t1_map.setdefault(t.repo_spec.package_name, set()).add(router.route(t.format_prompt()).cluster_id)
    t2_map = {}
    for t in corpus.eval_tier2_48:
        t2_map.setdefault(t.repo_spec.package_name, set()).add(router.route(t.format_prompt()).cluster_id)
    assert all(len(v) == 1 and None not in v for v in t1_map.values())
    assert t1_map == t2_map
    assert sum(1 for t in corpus.oof_chat_64 if router.route(t.prompt).cluster_id is not None) == 0
    assert sum(1 for t in corpus.ret_coding_48 if router.route(t.format_prompt()).cluster_id is not None) == 0


def test_system_prompt_canonicalization_and_lockbox_helpers() -> None:
    rng = random.Random(7)
    t_repo = rt.REPO_T2_BUILDERS["repo_t2_ledger_savepoints"](rng, "t_r", "dev", 2)
    assert sst.system_prompt_for_prompt(t_repo.format_prompt()) == rt.REPOFIX_SYSTEM_PROMPT
    assert sst.system_prompt_for_prompt("def solve(x: int) -> int:") == sst.SS_SYSTEM_PROMPT

    code, canon = t_repo.canonicalize_verified_output("DIAGNOSIS: fixed!\n" + t_repo.reference_code)
    assert code == canon
    assert "DIAGNOSIS:" not in canon
    assert canon.startswith("<<<FILE: ledger_pkg/policy.py>>>")

    lb_prompt = v4.format_envlab_lockbox_prompt({"task_id": "pyrepo-t2-c0-e00", "is_repo_task": True, "prompt": "Repository Bug-Fix Task: test"})
    assert lb_prompt == "Task ID: pyrepo-t2-c0-e00\nRepository Bug-Fix Task: test"
    assert v4.lockbox_reserve_secs_for_cohorts(6) == 1875.0
    assert v4.lockbox_reserve_secs_for_cohorts(None) == 2500.0


def test_prepare_corpus_repo_ladder_and_zero_alpha_ssa_dups(tmp_path: Path) -> None:
    import hashlib

    ws_dir = tmp_path / "ws"
    rc = v4.main(
        [
            "prepare-corpus",
            "--ws-dir",
            str(ws_dir),
            "--base-seed",
            "2027121700",
            "--wave-name",
            "Nemotron-RepoFix-RSI-v1-Test",
            "--remote-tag",
            "repofix_test",
            "--ladder",
            "repo_t1_to_t2",
            "--g1-per-family",
            "6",
            "--g2-per-family",
            "6",
            "--cg1-per-family",
            "2",
            "--cg2-per-family",
            "2",
            "--guard-per-family",
            "4",
            "--guard-tier",
            "1",
            "--eval-t2-per-family",
            "4",
            "--same-server-baseline",
            "--hot-lora-parent",
            "--canonicalize-sft-code",
        ]
    )
    assert rc == 0

    corpus = v4._load_corpus_for_ws(ws_dir)
    all_repo_tasks = (
        list(corpus.dev_search_g1_64)
        + list(corpus.dev_search_g2_40)
        + list(corpus.dev_cluster_gate_g1_16)
        + list(corpus.dev_cluster_gate_g2_16)
        + list(corpus.dev_guard_32)
        + list(corpus.eval_tier2_48)
        + list(corpus.eval_tier1_16)
    )
    code_hashes = [hashlib.sha256(t.reference_code.encode("utf-8")).hexdigest() for t in all_repo_tasks]
    assert len(code_hashes) == len(set(code_hashes)), "Found duplicate alpha_ssa_sha256 across repo tasks"

    # Verify min_t2_difficulty=0.05 allows hard 12.5% T2 G0_raw without false STOP_DEV
    dec, det = v2.evaluate_g1_v2_dev_gate(
        g0_guard_ok=[True] * 16 + [False] * 16,
        g1_guard_ok=[True] * 24 + [False] * 8,
        g0_tier2_gate_ok=[True] * 2 + [False] * 14,
        g0_chat_ok=[True] * 64,
        g1_chat_ok=[True] * 64,
        g0_ret_ok=[True] * 48,
        g1_ret_ok=[True] * 48,
        admitted_clusters=[0, 1, 2],
        guard_routed_rate=1.0,
        g1_trunc_rate=0.0,
        g1_raw_think_hits=0,
        g1_distinct_ratio=1.0,
        g1_reload_max_diff=0.0,
        min_t2_difficulty=0.05,
    )
    assert dec == "CONTINUE", det
    assert det["difficulty_ok"] is True

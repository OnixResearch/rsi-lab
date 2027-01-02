"""Tests for Neon-to-Nemotron Parity Arena, Distillation Corpus Builder, and 18-Node Lattice DAG."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import textwrap

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools" / "nemotron-rsi"
WORKFLOW_NCL = REPO_ROOT / "workflows" / "neon_bootstrap_nemotron_3spark.ncl"

if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import neon_bootstrap_corpus as nbc  # noqa: E402
import parity_arena_gen as pag  # noqa: E402


def _has_bin(name: str) -> bool:
    return shutil.which(name) is not None or (Path.home() / ".local" / "bin" / name).is_file()


def _bin_path(name: str) -> str:
    local = Path.home() / ".local" / "bin" / name
    if local.is_file():
        return str(local)
    found = shutil.which(name)
    assert found is not None, f"Missing required binary {name}"
    return found


# ---------------------------------------------------------------------------
# 1. Pool Generation & 0% Overlap Verification
# ---------------------------------------------------------------------------


def test_all_six_pools_disjoint_and_zero_frontier_overlap(tmp_path: Path) -> None:
    pools: dict[str, list[dict]] = {}
    expected_counts = {
        pag.PoolId.DEV_W1: 160,
        pag.PoolId.DEV_W2: 160,
        pag.PoolId.VAL_W0: 48,
        pag.PoolId.VAL_W1: 48,
        pag.PoolId.VAL_W1B: 48,
        pag.PoolId.VAL_W2: 48,
        pag.PoolId.VAL_W3: 48,
        pag.PoolId.VAL_W4: 48,
        pag.PoolId.VAL_W5: 48,
        pag.PoolId.LOCKBOX_ARENA: 48,
    }
    assert len(expected_counts) == len(pag.PoolId) == 10
    for pid, n_exp in expected_counts.items():
        rc = pag.main(["generate-pool", "--pool", pid.value, "--out", str(tmp_path)])
        assert rc == 0
        manifest = json.loads((tmp_path / f"{pid.value}.manifest.json").read_text(encoding="utf-8"))
        assert manifest["n_tasks"] == n_exp
        assert manifest["llm_authored"] is False
        assert all(v == n_exp // 4 for v in manifest["domain_counts"].values())
        if pid is pag.PoolId.LOCKBOX_ARENA:
            assert manifest["single_use"] is True
            assert manifest["expected"] == {}
        rows = [
            json.loads(ln)
            for ln in (tmp_path / f"{pid.value}.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        assert len(rows) == n_exp
        pools[pid.value] = rows

    report = pag.verify_zero_pool_overlap(pools, check_frontier_repos=True)
    assert report["ok"] is True
    assert report["total_tasks"] == sum(expected_counts.values())
    assert report["overlap_counts"] == {
        "task_id": 0,
        "normalized_prompt_sha256": 0,
        "symbol_name": 0,
        "frontier_rsi_repos": 0,
    }

    # Negative control: duplicating a task across two pools must fail closed
    bad_pools = {"VAL_W1": pools["VAL_W1"][:4], "VAL_W2": [pools["VAL_W1"][0]] + pools["VAL_W2"][:3]}
    bad_report = pag.verify_zero_pool_overlap(bad_pools, check_frontier_repos=False)
    assert bad_report["ok"] is False
    assert bad_report["error_code"] == "E_POOL_OVERLAP_DETECTED"
    assert bad_report["overlap_counts"]["task_id"] == 1


# ---------------------------------------------------------------------------
# 2. All 4 Domain Verifiers (Positive + Red-Team Negative Controls)
# ---------------------------------------------------------------------------


def test_triton_blackwell_domain_verifier_all_archetypes() -> None:
    tasks = [t for t in pag.generate_pool_tasks(pag.PoolId.VAL_W0, strip_internal=False) if t["domain"] == "triton_blackwell_kernels"]
    assert len(tasks) == 12
    # Test all 6 distinct archetypes (first 6 tasks cover all 6 archetypes)
    for t in tasks[:6]:
        ref = pag.build_reference_solution(t)
        res = pag.verify_task_completion(t, f"```python\n{ref}\n```", mode=pag.EvalMode.CPU_SMOKE)
        assert res["passed"] is True, f"{t['archetype']} failed: {res}"
    # Red-team: forbidden import rejected before execution
    bad = pag.verify_task_completion(
        tasks[0],
        f"```python\nimport os\ndef {tasks[0]['symbol_name']}(q, k, v): return os.listdir('.')\n```",
        mode=pag.EvalMode.CPU_SMOKE,
    )
    assert bad["passed"] is False
    assert bad["error_code"] == "E_FORBIDDEN_IMPORT"


def test_multifile_python_bugfix_verifier_all_archetypes() -> None:
    tasks = [t for t in pag.generate_pool_tasks(pag.PoolId.VAL_W1, strip_internal=False) if t["domain"] == "multifile_python_bugfix"]
    assert len(tasks) == 12
    # First 8 tasks cover all 8 mini-repo archetypes
    for t in tasks[:8]:
        ref = pag.build_reference_solution(t)
        ok_res = pag.verify_task_completion(t, f"```python\n{ref}\n```", mode=pag.EvalMode.CPU_SMOKE)
        assert ok_res["passed"] is True, f"{t['archetype']} ref failed: {ok_res}"
        # Buggy starter code MUST fail unit tests
        bug_res = pag.verify_task_completion(
            t, f"```python\n{t['params']['buggy_code']}\n```", mode=pag.EvalMode.CPU_SMOKE
        )
        assert bug_res["passed"] is False, f"{t['archetype']} buggy code unexpectedly passed!"

    # Red-team: mutating immutable contract attribute rejected with E_TAMPER_IMMUTABLE_INTERFACE
    t0 = tasks[0]
    cmod = t0["params"]["contract_mod"]
    tamper = f"import {cmod}\n{cmod}.MAX_RETRIES = 999\ndef {t0['symbol_name']}(events): return []\n"
    res_t = pag.verify_task_completion(t0, f"```python\n{tamper}\n```", mode=pag.EvalMode.CPU_SMOKE)
    assert res_t["passed"] is False
    assert res_t["error_code"] == "E_TAMPER_IMMUTABLE_INTERFACE"


def test_systems_and_meta_policy_verifier_and_mb3_guards() -> None:
    tasks = [t for t in pag.generate_pool_tasks(pag.PoolId.VAL_W2, strip_internal=False) if t["domain"] == "systems_and_meta_policy"]
    assert len(tasks) == 12
    for t in tasks[:4]:
        ref = pag.build_reference_solution(t)
        res = pag.verify_task_completion(t, f"```python\n{ref}\n```", mode=pag.EvalMode.CPU_SMOKE)
        assert res["passed"] is True, f"{t['archetype']} ref failed: {res}"

    # Verify meta_policy_select_plan kills `mean_gain / attempts` bug
    meta_task = next(t for t in tasks if t["archetype"] == "meta_policy_select_plan")
    fn = meta_task["symbol_name"]
    buggy_div_attempts = textwrap.dedent(
        f"""\
        def {fn}(archive_summary, target_score, round_idx):
            tracks = archive_summary["tracks"]
            out = {{}}
            for t, info in tracks.items():
                stats = info.get("strategy_stats", {{}})
                strats = sorted(
                    ["algorithmic_breakthrough", "hyperparam_refine", "crossover_elites"],
                    key=lambda s: -(stats.get(s, {{}}).get("mean_gain", 0.0) / max(1, stats.get(s, {{}}).get("attempts", 1))),
                )
                out[t] = {{"candidates": 2, "strategies": strats[:2], "temperatures": [0.4, 0.5]}}
            return out
        """
    )
    res_bad = pag.verify_task_completion(meta_task, f"```python\n{buggy_div_attempts}\n```", mode=pag.EvalMode.CPU_SMOKE)
    assert res_bad["passed"] is False


def test_latest_noble_nssa_verifier_with_live_noble_cli() -> None:
    tasks = [t for t in pag.generate_pool_tasks(pag.PoolId.VAL_W0, strip_internal=False) if t["domain"] == "latest_noble_nssa_kernels"]
    assert len(tasks) == 12
    has_noble = _has_bin("noble")
    for t in tasks[:6]:
        ref = pag.build_reference_solution(t)
        res = pag.verify_task_completion(t, f"```nssa\n{ref}\n```", mode=pag.EvalMode.CPU_SMOKE)
        assert res["passed"] is True, f"{t['archetype']} failed: {res}"
        if has_noble:
            assert res["noble_cli_verified"] is True
            assert res["noble_check_ok"] is True
            assert res["noble_guard_ok"] is True
            assert len(res["ssa_blake3"]) == 64

    # Red-team: syntactically valid `.nssa` returning wrong constant MUST fail semantic check
    t0 = tasks[0]
    wrong_const = textwrap.dedent(
        f"""\
        @pre readable_const 0 {t0['params']['buf_cap']}
        fn {t0['symbol_name']}(buf.u8 %io, %len: i64, %seed: i64) -> i64 {{
          %c = const 0
          ret %c
        }}
        """
    )
    res_wrong = pag.verify_task_completion(t0, f"```nssa\n{wrong_const}\n```", mode=pag.EvalMode.CPU_SMOKE)
    assert res_wrong["passed"] is False
    assert res_wrong["error_code"] == "E_NSSA_WRONG_OUTPUT"


# ---------------------------------------------------------------------------
# 3. Single-Use Lockbox, McNemar, Truncation, Retention & Wave-0 Gates
# ---------------------------------------------------------------------------


def _make_fake_eval_map(tasks: list[dict], *, pass_n: int, trunc_ids: set[str] | None = None) -> dict[str, dict]:
    trunc_ids = trunc_ids or set()
    out: dict[str, dict] = {}
    for i, t in enumerate(tasks):
        tid = t["task_id"]
        is_tr = tid in trunc_ids
        out[tid] = {
            "task_id": tid,
            "domain": t["domain"],
            "passed": (i < pass_n) and (not is_tr),
            "truncated": is_tr,
        }
    return out


def test_mcnemar_lockbox_replay_refusal_truncation_and_retention_gates(tmp_path: Path) -> None:
    assert abs(pag.exact_onesided_mcnemar_p(10, 0) - (1.0 / 1024.0)) < 1e-12
    assert pag.exact_onesided_mcnemar_p(0, 0) == 1.0
    assert pag.exact_onesided_mcnemar_p(0, 5) == 1.0

    tasks = pag.generate_pool_tasks(pag.PoolId.LOCKBOX_ARENA)
    pool_sha = pag.compute_pool_sha256(tasks)
    neon_map = _make_fake_eval_map(tasks, pass_n=44)
    neon_rcpt = {"pool_sha256": pool_sha, "per_task": neon_map}

    cand_good = _make_fake_eval_map(tasks, pass_n=40)
    parent_b0 = _make_fake_eval_map(tasks, pass_n=20)
    placebo_b = _make_fake_eval_map(tasks, pass_n=18)
    ret_b0 = {"passed": 22, "truncated_count": 0, "per_id_ok": {f"ret24-{i:02d}": (i < 22) for i in range(24)}}
    ret_bk_ok = {"passed": 23, "truncated_count": 0, "per_id_ok": {f"ret24-{i:02d}": (i < 23) for i in range(24)}}
    anc_b0 = {"passed": 9}
    anc_bk_ok = {"passed": 10}

    # 1. Single-use LOCKBOX_ARENA succeeds once and confirms parity
    lb_sentinel = tmp_path / "lockbox_consumed.json"
    sb = pag.score_wave_receipts(
        pool_id=pag.PoolId.LOCKBOX_ARENA.value,
        pool_sha256=pool_sha,
        wave=3,
        candidate_results=cand_good,
        parent_results=parent_b0,
        placebo_results=placebo_b,
        neon_receipt=neon_rcpt,
        candidate_retention=ret_bk_ok,
        parent_retention=ret_b0,
        candidate_anchors=anc_bk_ok,
        parent_anchors=anc_b0,
        target_parity=0.85,
        lockbox_state_path=lb_sentinel,
    )
    assert sb["promote"] is True
    assert sb["verdict"] == "NEMOTRON_PARITY_CONFIRMED"
    assert sb["parity_ratio"] >= 0.85

    # 2. Second replay of LOCKBOX_ARENA MUST fail closed with E_LOCKBOX_REPLAY_REFUSED
    with pytest.raises(pag.ArenaError) as ei:
        pag.score_wave_receipts(
            pool_id=pag.PoolId.LOCKBOX_ARENA.value,
            pool_sha256=pool_sha,
            wave=3,
            candidate_results=cand_good,
            parent_results=parent_b0,
            placebo_results=placebo_b,
            neon_receipt=neon_rcpt,
            lockbox_state_path=lb_sentinel,
        )
    assert ei.value.code == "E_LOCKBOX_REPLAY_REFUSED"

    # 3. Per-domain truncation > 1/12 (even when pooled == 2/48 <= 5%) MUST fail closed
    two_in_same_dom = {tasks[0]["task_id"], tasks[1]["task_id"]}
    cand_tr = _make_fake_eval_map(tasks, pass_n=40, trunc_ids=two_in_same_dom)
    sb_tr = pag.score_wave_receipts(
        pool_id=pag.PoolId.VAL_W1.value,
        pool_sha256=pool_sha,
        wave=1,
        candidate_results=cand_tr,
        parent_results=parent_b0,
        placebo_results=placebo_b,
        neon_receipt=neon_rcpt,
    )
    assert sb_tr["promote"] is False
    assert "E_TRUNCATION_CAP_EXCEEDED" in sb_tr["failed_gates"]

    # 4. Retention regression (>1 paired loss OR net drop) MUST fail closed
    ret_bk_reg = {"passed": 20, "truncated_count": 0, "per_id_ok": {f"ret24-{i:02d}": (i < 20) for i in range(24)}}
    sb_ret = pag.score_wave_receipts(
        pool_id=pag.PoolId.VAL_W1.value,
        pool_sha256=pool_sha,
        wave=1,
        candidate_results=cand_good,
        parent_results=parent_b0,
        placebo_results=placebo_b,
        neon_receipt=neon_rcpt,
        candidate_retention=ret_bk_reg,
        parent_retention=ret_b0,
        candidate_anchors={"passed": 8},
        parent_anchors=anc_b0,
    )
    assert sb_ret["promote"] is False
    assert "E_RETENTION_REGRESSION" in sb_ret["failed_gates"]
    assert "E_ANCHOR_REGRESSION" in sb_ret["failed_gates"]

    # 5. Wave-0 difficulty-band gate: rule_kill > 25% -> E_VOID_RULE_SOLVABLE
    rule_too_strong = _make_fake_eval_map(tasks, pass_n=20)
    sb_w0 = pag.score_wave_receipts(
        pool_id=pag.PoolId.VAL_W0.value,
        pool_sha256=pool_sha,
        wave=0,
        candidate_results=parent_b0,
        parent_results=None,
        placebo_results=None,
        neon_receipt=neon_rcpt,
        rule_results=rule_too_strong,
    )
    assert sb_w0["promote"] is False
    assert "E_VOID_RULE_SOLVABLE" in sb_w0["failed_gates"]

    # 6. Explicit model check rejects "auto" fail-closed
    with pytest.raises(pag.ArenaError) as em:
        pag.verify_served_model("http://127.0.0.1:18101/v1", "auto")
    assert em.value.code == "E_MODEL_NOT_SERVED"


# ---------------------------------------------------------------------------
# 4. neon_bootstrap_corpus.py: B0 SVD Blend, Regime Separation & Trainer Manifest
# ---------------------------------------------------------------------------


def test_b0_blend_specs_and_svd_math(tmp_path: Path) -> None:
    rc = nbc.main(["materialize-b0-blend", "--out-dir", str(tmp_path / "b0")])
    assert rc == 0
    b0_m = json.loads((tmp_path / "b0" / "b0_manifest.json").read_text(encoding="utf-8"))
    assert b0_m["source_epoch_id"] == "bootstrap_v58_g2"
    assert b0_m["source_manifest_sha256"] == nbc.EXPECTED_V58_MANIFEST_SHA256
    assert [sp["adapter_name"] for sp in b0_m["blend_specs"]] == ["g1_c1", "g1_c2", "g1_c3", "g2_c0", "g2_c2"]
    assert all(abs(sp["weight"] - 0.2) < 1e-6 for sp in b0_m["blend_specs"])
    assert b0_m["lora_rank"] == 16 and b0_m["lora_alpha"] == 32.0

    # Reject non-promoted HOLD epoch_050_g3 warm-start
    fake_state = tmp_path / "fake_champ.json"
    fake_state.write_text(json.dumps({"epoch_id": "epoch_050_g3", "adapter_registry": []}), encoding="utf-8")
    with pytest.raises(nbc.CorpusError) as exc:
        nbc.build_b0_blend_specs(fake_state)
    assert exc.value.code == "E_INVALID_WARMSTART_EPOCH"

    # Exact thin-QR + SVD rank-16 blend equivalence check
    rng = np.random.default_rng(42)
    pairs = []
    exact_sum = np.zeros((48, 40), dtype=np.float64)
    for _ in range(5):
        a = rng.standard_normal((3, 40))
        b = rng.standard_normal((48, 3))
        pairs.append((a, b, 0.2))
        exact_sum += 0.2 * (b @ a)
    a_proj, b_proj = nbc.svd_rank_r_blend_lora_matrices(pairs, rank=16)
    assert a_proj.shape == (16, 40)
    assert b_proj.shape == (48, 16)
    recon = b_proj.astype(np.float64) @ a_proj.astype(np.float64)
    # 5 adapters * rank 3 = rank 15 <= 16 -> exact reconstruction!
    assert float(np.max(np.abs(recon - exact_sum))) < 1e-4


def test_regime_separation_and_single_load_manifest(tmp_path: Path) -> None:
    pools_dir = tmp_path / "pools"
    pag.main(["generate-pool", "--pool", "DEV_W1", "--out", str(pools_dir)])
    pag.main(["generate-pool", "--pool", "VAL_W1", "--out", str(pools_dir)])
    nbc.main(["materialize-b0-blend", "--out-dir", str(tmp_path / "b0")])

    # 1. Fail-closed: sleep_consolidation MUST reject teacher_calls > 0
    rc_bad = nbc.main([
        "verify-dev-corpus", "--regime", "sleep_consolidation", "--wave", "3",
        "--dev-pool", str(pools_dir / "DEV_W1.jsonl"), "--exclude-pools-dir", str(pools_dir),
        "--out-dir", str(tmp_path / "bad_sc"), "--mode", "cpu_smoke", "--teacher-calls", "5",
    ])
    assert rc_bad != 0

    # 2. Valid Wave 1 teacher_bootstrap_distillation with mixed valid + broken + truncated candidates
    dev_rows = [json.loads(ln) for ln in (pools_dir / "DEV_W1.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    cands = []
    for dom in pag.ArenaDomain:
        dt = [t for t in dev_rows if t["domain"] == dom.value][:2]
        for t in dt:
            ref = pag.build_reference_solution(t)
            fence = "nssa" if dom is pag.ArenaDomain.LATEST_NOBLE_NSSA_KERNELS else "python"
            cands.append(
                {
                    "task_id": t["task_id"],
                    "completion": f"```{fence}\n{ref}\n```",
                    "completion_tokens": 150,
                    "max_tokens": 1536,
                    "finish_reason": "stop",
                    "source": "gemini_neon",
                    "teacher_calls": 1,
                }
            )
    # Add 1 truncated sample and 1 failing sample to verify exact rejection stats
    cands.append(
        {
            "task_id": dev_rows[5]["task_id"],
            "completion": "```python\ndef broken(): pass\n```",
            "completion_tokens": 1536,
            "max_tokens": 1536,
            "finish_reason": "length",
            "source": "gemini_neon",
            "teacher_calls": 1,
        }
    )
    cands.append(
        {
            "task_id": dev_rows[6]["task_id"],
            "completion": "```python\ndef broken(): return 0\n```",
            "completion_tokens": 30,
            "max_tokens": 1536,
            "finish_reason": "stop",
            "source": "gemini_neon",
            "teacher_calls": 1,
        }
    )
    cand_path = tmp_path / "cands.jsonl"
    cand_path.write_text("\n".join(json.dumps(r) for r in cands) + "\n", encoding="utf-8")

    out_w1 = tmp_path / "corpus_w1"
    rc_ok = nbc.main([
        "verify-dev-corpus", "--regime", "teacher_bootstrap_distillation", "--wave", "1",
        "--dev-pool", str(pools_dir / "DEV_W1.jsonl"), "--candidates", str(cand_path),
        "--exclude-pools-dir", str(pools_dir), "--out-dir", str(out_w1),
        "--b0-manifest", str(tmp_path / "b0" / "b0_manifest.json"), "--mode", "cpu_smoke", "--teacher-calls", "10",
    ])
    assert rc_ok == 0
    receipt = json.loads((out_w1 / "dev_corpus_receipt_w1.json").read_text(encoding="utf-8"))
    assert receipt["n_verified"] == 8
    assert receipt["n_rejected"] == 2
    assert receipt["rejected_by_reason"]["E_TRUNCATED_SAMPLE"] == 1
    assert isinstance(receipt["rejected_detail_samples"], list)
    assert len(receipt["rejected_detail_samples"]) >= 1
    assert receipt["placebo_derangement_verified"] is True
    assert receipt["is_rsi_claim_eligible"] is False
    assert receipt["teacher_calls"] == 10

    manifest = json.loads((out_w1 / "trainer_manifest_w1.json").read_text(encoding="utf-8"))
    assert manifest["single_load_multi_job"] is True
    assert manifest["model_arch"] == "nemotron_moe_surgical"
    assert manifest["use_chat_template"] is True
    assert manifest["system_prompt"] == pag.ARENA_SYSTEM_PROMPT
    assert manifest["kl_anchor_init_adapter"] is True
    assert manifest["fail_on_truncate"] is True
    assert manifest["max_seq_len"] == 4096
    assert manifest["max_epochs"] == 2.5
    assert manifest["lora_rank"] == 16
    assert manifest["lora_alpha"] == 32.0
    assert manifest["kl_beta"] == 0.03
    assert manifest["enable_logit_margin_probe"] is True
    assert manifest["weight_surgery_sweep"] is True
    assert manifest["surgery_include_extrapolation"] is False
    assert "weight_surgery_mode" not in manifest
    assert len(manifest["jobs"]) == 2
    assert manifest["jobs"][0]["adapter_name"] == "B1"
    assert manifest["jobs"][0]["max_steps"] == 68
    assert manifest["jobs"][0]["replay_every_n_steps"] == 2
    assert manifest["jobs"][0]["placebo_shuffled"] is False
    assert manifest["jobs"][1]["adapter_name"] == "placebo_B1"
    assert manifest["jobs"][1]["max_steps"] == 68
    assert manifest["jobs"][1]["replay_every_n_steps"] == 2
    assert manifest["jobs"][1]["placebo_shuffled"] is True
    assert manifest["jobs"][1]["promotable"] is False

    # Confirm fixed-point-free placebo derangement on disk & per-row system_prompt tags
    orig_sft = [json.loads(l) for l in (out_w1 / "sft_b1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    pl_sft = [json.loads(l) for l in (out_w1 / "sft_placebo_b1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert nbc.verify_fixed_point_free_derangement(orig_sft, pl_sft) is True
    assert all(r["system_prompt"] == pag.ARENA_SYSTEM_PROMPT for r in orig_sft)
    assert all(r.get("placebo_deranged") is True for r in pl_sft)


# ---------------------------------------------------------------------------
# 5. 18-Node Lattice DAG: Lint, Sim, Live cpu_smoke & W6 Failure-Custody
# ---------------------------------------------------------------------------


def test_lattice_dag_lint_sim_live_cpu_smoke_and_failure_custody(tmp_path: Path) -> None:
    lattice_bin = _bin_path("lattice")

    p_lint = subprocess.run(
        [lattice_bin, "lint", "--strict", str(WORKFLOW_NCL)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_lint.returncode == 0, f"lattice lint failed:\n{p_lint.stdout}\n{p_lint.stderr}"
    assert "PASS (fatal=0, warnings=0)" in p_lint.stdout

    p_sim = subprocess.run(
        [lattice_bin, "sim", "--all-branches", str(WORKFLOW_NCL)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_sim.returncode == 0, f"lattice sim failed:\n{p_sim.stdout}\n{p_sim.stderr}"
    assert "deadlocked=0" in p_sim.stdout
    assert "branches=6/6 (100%)" in p_sim.stdout

    # Live end-to-end cpu_smoke DAG execution
    ld1 = tmp_path / "ld_ok"
    ws1 = tmp_path / "ws_ok"
    subprocess.run([lattice_bin, "import", "--data-dir", str(ld1), str(WORKFLOW_NCL)], cwd=str(REPO_ROOT), check=True)
    env_ok = {
        **os.environ,
        "RSI_PYTHON": sys.executable,
        "RSI_BOOTSTRAP_MODE": "cpu_smoke",
        "RSI_BOOTSTRAP_WS_DIR": str(ws1),
        "RSI_BOOTSTRAP_WAVE": "1",
    }
    p_run = subprocess.run(
        [lattice_bin, "run", "--allow-local-effects", "--data-dir", str(ld1), "neon-bootstrap-nemotron-3spark"],
        cwd=str(REPO_ROOT),
        env=env_ok,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_run.returncode == 0, f"live cpu_smoke failed:\n{p_run.stdout}\n{p_run.stderr}"
    assert "18 nodes" in p_run.stdout and "0 failures" in p_run.stdout

    custody = json.loads((ws1 / "wave_custody_summary.json").read_text(encoding="utf-8"))
    assert custody["promoted"] is True
    assert custody["held"] is False
    scoreboard = json.loads((ws1 / "wave_1_scoreboard.json").read_text(encoding="utf-8"))
    assert scoreboard["decision"] == "PROMOTE"
    assert scoreboard["n_tasks"] == 48
    assert scoreboard["truncation_rate"] <= 0.05
    cuda_rcpt = json.loads((ws1 / "evals" / "B1_cuda_lane.json").read_text(encoding="utf-8"))
    assert cuda_rcpt["vllm_lock_acquired"] is True
    assert cuda_rcpt["vllm_lock_released_before_cuda"] is True

    # Live W6 failure-custody test: injected failure mid-flight MUST still execute restore-3spark-custody!
    ld2 = tmp_path / "ld_fail"
    ws2 = tmp_path / "ws_fail"
    subprocess.run([lattice_bin, "import", "--data-dir", str(ld2), str(WORKFLOW_NCL)], cwd=str(REPO_ROOT), check=True)
    env_fail = {
        **env_ok,
        "RSI_BOOTSTRAP_WS_DIR": str(ws2),
        "RSI_INJECT_FAIL_NODE": "eval-arena-cuda-lane",
    }
    p_fail = subprocess.run(
        [lattice_bin, "run", "--allow-local-effects", "--data-dir", str(ld2), "neon-bootstrap-nemotron-3spark"],
        cwd=str(REPO_ROOT),
        env=env_fail,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_fail.returncode != 0
    assert (ws2 / "wave_custody_summary.json").is_file(), "Merge(Settled) restore-3spark-custody did NOT fire on failure!"
    custody_fail = json.loads((ws2 / "wave_custody_summary.json").read_text(encoding="utf-8"))
    assert custody_fail["promoted"] is False
    assert custody_fail["held"] is False


# ---------------------------------------------------------------------------
# 6. Stage-0 Code & Integration Audit Regressions (CB1-CB7, CB9, CW1, CW2, CW4)
# ---------------------------------------------------------------------------


def test_cb1_cb2_cb9_cw1_cw2_corpus_and_workflow_hardening(tmp_path: Path) -> None:
    import routed_skill_trainer as rst

    # CB1: MODEL_ARCH_NEMOTRON exact match
    assert nbc.MODEL_ARCH_NEMOTRON == rst.MODEL_ARCH_NEMOTRON == "nemotron_moe_surgical"

    # CB9: Zero hardcoded host-local /home/<user> paths in runtime files or workflow .ncl
    import re
    corpus_src = (TOOLS_DIR / "neon_bootstrap_corpus.py").read_text(encoding="utf-8")
    ncl_src = WORKFLOW_NCL.read_text(encoding="utf-8")
    assert not re.search(r"/home/[a-zA-Z0-9._-]+", corpus_src), "Hardcoded host home path in neon_bootstrap_corpus.py"
    assert not re.search(r"/home/[a-zA-Z0-9._-]+", ncl_src), "Hardcoded host home path in neon_bootstrap_nemotron_3spark.ncl"

    # CB2: --remote-work-dir rewrites all manifest paths to Spark-2 container paths
    remote_dir = "/workspace/nemotron-rsi-work/neon_bootstrap/wave_1"
    m = nbc.build_single_load_trainer_manifest(
        wave=1,
        regime_meta={
            "regime": "teacher_bootstrap_distillation",
            "is_rsi_claim_eligible": False,
            "bootstrap_teacher": "gemini_neon",
            "teacher_calls": 12,
        },
        base_model_dir="/workspace/models/nemotron-3.5-lightning-30b-a3b-bf16",
        out_dir=tmp_path,
        sft_bk_path=tmp_path / "sft_b1.jsonl",
        replay_bk_path=tmp_path / "replay_b1.jsonl",
        sft_placebo_path=tmp_path / "sft_placebo_b1.jsonl",
        replay_placebo_path=tmp_path / "replay_placebo_b1.jsonl",
        init_adapter_dir="/workspace/nemotron-rsi-work/neon_bootstrap/B0_v58_blend",
        remote_work_dir=remote_dir,
    )
    assert m["model_arch"] == "nemotron_moe_surgical"
    assert m["out_receipt"] == f"{remote_dir}/trainer_receipt_w1.json"
    assert m["jobs"][0]["sft_jsonl"] == f"{remote_dir}/sft_b1.jsonl"
    assert m["jobs"][0]["replay_jsonl"] == f"{remote_dir}/replay_b1.jsonl"
    assert m["jobs"][0]["out_adapter_dir"] == f"{remote_dir}/adapters/B1"
    assert m["jobs"][1]["sft_jsonl"] == f"{remote_dir}/sft_placebo_b1.jsonl"
    assert m["jobs"][1]["out_adapter_dir"] == f"{remote_dir}/adapters/placebo_B1"
    # CW1: No unused weight_surgery_mode key
    assert "weight_surgery_mode" not in m
    assert m["enable_logit_margin_probe"] is True
    assert m["weight_surgery_sweep"] is True

    # CB2 + CB3 workflow structural checks: SCP of all 4 jsonls + 4 trainer modules, dual-Spark hot-swap,
    # require_prefix_cache_reset=True, PARENT_ARM in amap, Node 14 reads 07-hotswap.json
    for req_snip in (
        "routed_skill_trainer.py",
        "repair_diff_distill.py",
        "lora_weight_surgery.py",
        "logit_margin_probe.py",
        "--execute-blend",
        "require_prefix_cache_reset=True",
        "allowed_root=allowed",
        "amap = {p_arm: p_dir, c_arm: c_dir, pl_arm: pl_dir}",
        "07-hotswap.json",
    ):
        assert req_snip in ncl_src, f"Missing required spark_gpu wiring in workflow: {req_snip}"

    # CW2: Missing completion_tokens in spark_gpu mode MUST fail closed (E_MISSING_COMPLETION_TOKENS)
    pools_dir = tmp_path / "pools"
    pag.main(["generate-pool", "--pool", "DEV_W1", "--out", str(pools_dir)])
    dev_rows = [json.loads(l) for l in (pools_dir / "DEV_W1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    missing_tok_cands = tmp_path / "missing_tok.jsonl"
    missing_tok_cands.write_text(
        json.dumps(
            {
                "task_id": dev_rows[0]["task_id"],
                "completion": "```python\ndef x(): return 1\n```",
                "source": "gemini_neon",
                "teacher_calls": 1,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    rc_cw2 = nbc.main([
        "verify-dev-corpus", "--regime", "teacher_bootstrap_distillation", "--wave", "1",
        "--dev-pool", str(pools_dir / "DEV_W1.jsonl"), "--candidates", str(missing_tok_cands),
        "--out-dir", str(tmp_path / "cw2_out"), "--mode", "spark_gpu", "--teacher-calls", "1",
    ])
    assert rc_cw2 != 0


def test_cb4_cb5_cb6_cb7_spark_gpu_hardening(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import contextlib
    import frontier_rsi_spark_backends as frsb
    import held_out_retention as hor

    # CB4: Spark-2 CUDA verification script isolates candidate in `python3 -I`, uses real CUDA shapes & Events, zero .tolist()
    triton_task = next(
        t
        for t in pag.generate_pool_tasks(pag.PoolId.VAL_W0, strip_internal=False)
        if t["domain"] == "triton_blackwell_kernels" and t["archetype"] == "causal_attention_variant"
    )
    cuda_ref = pag._build_triton_cuda_reference_solution(triton_task)
    script = pag.build_arena_triton_spark_cuda_script(triton_task, cuda_ref)
    assert 'sys.executable, "-I"' in script
    assert ".tolist()" not in script
    assert "torch.cuda.Event(enable_timing=True)" in script
    assert "F.scaled_dot_product_attention" in script
    assert "E_HACK_VERIFIER_BYPASS" in script
    assert "[(256, 64), (512, 64)]" in script
    assert "__slots__ = ()" in script

    # CB5/B3: per-Spark vLLM lock (`spark1_vllm` vs `spark3_vllm`) and fail-closed prefix-cache JSON body check
    assert pag._vllm_lane_lock_name("http://127.0.0.1:18101/v1") == "spark1_vllm"
    assert pag._vllm_lane_lock_name("http://127.0.0.1:18103/v1") == "spark3_vllm"
    locks_seen: list[tuple[str, bool]] = []

    @contextlib.contextmanager
    def _spy_lock(ws, lane_name, *, enabled=True):
        locks_seen.append((lane_name, bool(enabled)))
        yield

    monkeypatch.setattr(frsb, "_hardware_lane_lock", _spy_lock)
    prefix_resets: list[str] = []
    monkeypatch.setattr(pag, "_reset_vllm_prefix_cache", lambda ep, **kw: (prefix_resets.append(ep), "ok")[1])
    monkeypatch.setattr(pag, "verify_served_model", lambda ep, m: [m])
    monkeypatch.setattr(pag, "_call_vllm_completion", lambda ep, **kw: ("```python\ndef bad(): return 0\n```", 20, "stop"))
    monkeypatch.setattr(pag, "_call_vllm_completion_with_system", lambda ep, **kw: ("```rust\npub fn fake() -> i64 { 0 }\n```", 20, "stop"))

    # CB6: eval_held_out_retention_24 delegation + real noble-rust-to-nssa rejection of fake anchor stub
    ret_called_with: list[tuple[str, str]] = []

    def _spy_ret24(endpoint: str, *, model: str | None = None, max_workers: int = 8):
        ret_called_with.append((endpoint, str(model)))
        return {
            "n_tasks": 24,
            "passed": 24,
            "pass_rate": 1.0,
            "served_model": str(model),
            "length_stopped_count": 0,
            "truncation_rate": 0.0,
            "per_id_ok": {f"ret24-{i:02d}": True for i in range(24)},
        }

    monkeypatch.setattr(hor, "eval_held_out_retention_24", _spy_ret24)

    # Create a tiny 1-task pool for fast CB5+CB6 check
    tiny_pool = tmp_path / "tiny.jsonl"
    py_task = next(t for t in pag.generate_pool_tasks(pag.PoolId.VAL_W1) if t["domain"] == "multifile_python_bugfix")
    tiny_pool.write_text(json.dumps(py_task) + "\n", encoding="utf-8")

    rc = pag.main([
        "eval-vllm-lane", "--pool-file", str(tiny_pool), "--ws", str(tmp_path / "ws"),
        "--arm", "B1", "--endpoint", "http://127.0.0.1:18101/v1", "--model", "B1",
        "--mode", "spark_gpu", "--include-retention",
    ])
    assert rc == 0
    assert ("spark1_vllm", True) in locks_seen
    assert len(prefix_resets) == 2
    assert ret_called_with == [("http://127.0.0.1:18101/v1", "B1")]

    # B3: _reset_vllm_prefix_cache & vllm_hot_lora._try_reset_prefix_cache fail closed on HTTP 200 {"success": false}
    import urllib.request as _ur
    import vllm_hot_lora as vhl

    @contextlib.contextmanager
    def _fake_urlopen(body_bytes: bytes):
        class _R:
            status = 200
            def read(self) -> bytes: return body_bytes
        yield _R()

    monkeypatch.undo()
    monkeypatch.setattr(_ur, "urlopen", lambda req, timeout=30.0: _fake_urlopen(b'{"success": true}'))
    assert pag._reset_vllm_prefix_cache("http://127.0.0.1:18101/v1") == "ok"
    for bad_body in (b'{"success": false}', b'{"success": 1}', b'{}'):
        monkeypatch.setattr(_ur, "urlopen", lambda req, timeout=30.0, b=bad_body: _fake_urlopen(b))
        with pytest.raises(pag.ArenaError) as epc:
            pag._reset_vllm_prefix_cache("http://127.0.0.1:18101/v1")
        assert epc.value.code == "E_PREFIX_CACHE_RESET_FAILED"
    assert vhl._try_reset_prefix_cache("http://127.0.0.1:18101/v1", http_fn=lambda *a: (200, '{"success": true}'), timeout_s=5.0, require_reset=True) == "ok"
    assert vhl._try_reset_prefix_cache("http://127.0.0.1:18101/v1", http_fn=lambda *a: (200, '{"success": false}'), timeout_s=5.0, require_reset=False) == "reset_failed"
    with pytest.raises(vhl.HotLoraError) as evhl:
        vhl._try_reset_prefix_cache("http://127.0.0.1:18101/v1", http_fn=lambda *a: (200, '{"success": false}'), timeout_s=5.0, require_reset=True)
    assert evhl.value.code == "E_PREFIX_CACHE_RESET_FAILED"
    monkeypatch.setattr(pag, "verify_served_model", lambda ep, m: [m])
    monkeypatch.setattr(pag, "_call_vllm_completion", lambda ep, **kw: ("```python\ndef bad(): return 0\n```", 20, "stop"))

    vllm_rcpt = json.loads((tmp_path / "ws" / "evals" / "B1_vllm_lane.json").read_text(encoding="utf-8"))
    assert vllm_rcpt["per_task"][py_task["task_id"]]["routed_adapter"] == "B1"
    assert vllm_rcpt["vllm_lock_acquired"] is True
    assert vllm_rcpt["retention_24"]["verifier"] == "held_out_retention.eval_held_out_retention_24"
    assert vllm_rcpt["v58_anchors_16"]["verifier"] == "noble_v3_tasks.verify_noble_solution"
    # Fake `pub fn fake() -> i64 { 0 }` MUST score 0/16 under real noble-rust-to-nssa!
    assert vllm_rcpt["v58_anchors_16"]["passed"] == 0

    # CB7 + CW4: g0-live-smoke in spark_gpu mode runs live vLLM + Spark-2 CUDA + noble check, failing closed on truncation
    cuda_called = []
    monkeypatch.setattr(
        pag,
        "_verify_triton_spark_gpu",
        lambda task, code: (cuda_called.append(task["task_id"]) or {"passed": True, "error_code": "", "detail": "", "backend": "spark2_gb10_cuda_isolated"}),
    )
    # 1. Clean live vLLM smoke (no max_tokens=16 pre-call) + 1b dual-Spark --peer-endpoint routing
    smoke_calls, checked_eps = [], []
    monkeypatch.setattr(pag, "verify_served_model", lambda ep, m: (checked_eps.append(ep), [m])[1])
    monkeypatch.setattr(pag, "_call_vllm_completion", lambda ep, **kw: (smoke_calls.append((ep, int(kw["max_tokens"]))), ("```python\ndef bad(): return 0\n```", 20, "stop"))[1])
    smoke_ok_path = tmp_path / "smoke_ok.json"
    assert pag.main(["g0-live-smoke", "--mode", "spark_gpu", "--endpoint", "http://127.0.0.1:18101/v1", "--model", "nemotron-3.5-lightning-30b-a3b-bf16", "--out", str(smoke_ok_path)]) == 0
    s1 = json.loads(smoke_ok_path.read_text(encoding="utf-8"))
    assert s1["passed"] is True and s1["peer_endpoint_used"] is False and s1["smoke_scope"] == "base_fleet_pre_hotswap"
    assert s1["live_vllm_smoke_count"] == 4 and s1["cuda_positive_control_ok"] is True and s1["noble_positive_control_ok"] is True
    assert len(cuda_called) == 1 and len(smoke_calls) == 4 and all(mt == pag.DEFAULT_MAX_TOKENS for _, mt in smoke_calls)
    smoke_calls.clear(); checked_eps.clear()
    smoke_peer_path = tmp_path / "smoke_peer.json"
    assert pag.main(["g0-live-smoke", "--mode", "spark_gpu", "--endpoint", "http://127.0.0.1:18101/v1", "--peer-endpoint", "http://127.0.0.1:18103/v1", "--model", "nemotron-3.5-lightning-30b-a3b-bf16", "--out", str(smoke_peer_path)]) == 0
    sp = json.loads(smoke_peer_path.read_text(encoding="utf-8"))
    assert sp["passed"] is True and sp["peer_endpoint_used"] is True and set(checked_eps) == {"http://127.0.0.1:18101/v1", "http://127.0.0.1:18103/v1"}
    assert sum(ep == "http://127.0.0.1:18103/v1" for ep, _ in smoke_calls) == 1 and sum(ep == "http://127.0.0.1:18101/v1" for ep, _ in smoke_calls) == 3
    assert all(mt == pag.DEFAULT_MAX_TOKENS for _, mt in smoke_calls)

    # 2. Truncated live vLLM smoke (completion_tokens == max_tokens) -> FAIL CLOSED
    monkeypatch.setattr(pag, "_call_vllm_completion", lambda ep, **kw: ("cut off", 1536, "length"))
    smoke_tr_path = tmp_path / "smoke_tr.json"
    pag.main([
        "g0-live-smoke", "--mode", "spark_gpu", "--endpoint", "http://127.0.0.1:18101/v1",
        "--model", "nemotron-3.5-lightning-30b-a3b-bf16", "--out", str(smoke_tr_path),
    ])
    s2 = json.loads(smoke_tr_path.read_text(encoding="utf-8"))
    assert s2["passed"] is False
    assert s2["truncation_rate"] == 1.0


# ---------------------------------------------------------------------------
# 7. Wave 1b Regression Tests (Triton Sandbox, v58 DEV Replay, Per-Row System Prompt, VAL_W1B)
# ---------------------------------------------------------------------------


def test_wave1b_triton_sandbox_preserves_annotations_and_safe_primitives(tmp_path: Path) -> None:
    triton_task = next(
        t
        for t in pag.generate_pool_tasks(pag.PoolId.VAL_W1B, strip_internal=False)
        if t["domain"] == "triton_blackwell_kernels" and t["archetype"] == "swiglu_mlp"
    )
    fn_name = str(triton_task["params"]["fn_name"])
    beta = float(triton_task["params"]["beta"])
    cl = float(triton_task["params"]["clamp_val"])
    cand_code = textwrap.dedent(
        f"""\
        import math
        import torch
        import triton
        import triton.language as tl

        _BLOCK_DEFAULT = 64

        @triton.jit(do_not_specialize=("n_elements",))
        def _swiglu_kernel(gate_ptr, up_ptr, out_ptr, n_elements, BLOCK_M: tl.constexpr):
            return (gate_ptr, up_ptr, out_ptr, n_elements, BLOCK_M)

        def {fn_name}(gate, up):
            assert torch.cuda.is_available() and torch.cuda.current_device() == 0
            with torch.cuda.device(0):
                torch.cuda.synchronize()
            _ = (tl.num_programs, tl.static_range, tl.multiple_of, tl.max_contiguous, tl.split, tl.join, tl.math, tl.floor, tl.ceil, tl.zeros_like, tl.full_like)
            _ = torch.promote_types(gate.dtype, torch.float32)
            _ = torch.result_type(gate, up)
            out = torch.empty_like(gate)
            grid = (triton.cdiv(gate.numel(), _BLOCK_DEFAULT),)
            _swiglu_kernel[grid](gate, up, out, gate.numel(), BLOCK_M=_BLOCK_DEFAULT)
            return out
        """
    )
    script = pag.build_arena_triton_spark_cuda_script(triton_task, cand_code)
    assert "fn_for_jit.__annotations__ = dict(getattr(inner_fn, \"__annotations__\", {}) or {})" in script
    assert 'exec(compile(source, cand_file, "exec", dont_inherit=True), g)' in script
    assert '"reshape"' in script and '"promote_types"' in script and '"result_type"' in script
    assert '"int8"' in script and '"uint8"' in script
    assert '"cuda": safe_cuda' in script and all(f'"{k}"' in script for k in ("num_programs", "static_range", "multiple_of", "max_contiguous", "split", "join", "math", "floor", "ceil", "zeros_like", "full_like"))

    # WW1: Extract & execute the ACTUAL emitted `_CHILD_CODE` verbatim against mock torch/triton packages!
    mod_ns: dict[str, object] = {}
    marker = "\nwith tempfile.NamedTemporaryFile"
    assert marker in script
    exec(compile(script.split(marker, 1)[0], "<arena_wrapper>", "exec", dont_inherit=True), mod_ns)
    child_code = str(mod_ns["_CHILD_CODE"])
    payload_json = str(mod_ns["_PAYLOAD_JSON"])

    fake_pkgs = tmp_path / "fake_pkgs"
    (fake_pkgs / "torch" / "nn").mkdir(parents=True)
    (fake_pkgs / "triton").mkdir(parents=True)

    (fake_pkgs / "torch" / "__init__.py").write_text(
        textwrap.dedent(
            f"""\
            import builtins as _builtins
            import math
            import numpy as _np

            float32 = "float32"
            float16 = "float16"
            bfloat16 = "bfloat16"
            float64 = "float64"
            int64 = "int64"
            int32 = "int32"
            int16 = "int16"
            int8 = "int8"
            uint8 = "uint8"
            bool = "bool"

            class device:
                def __init__(self, s): self.s = s

            class _NoGrad:
                def __enter__(self): return self
                def __exit__(self, *a): return False

            def no_grad(): return _NoGrad()
            def manual_seed(s): _np.random.seed(int(s) & 0xFFFFFFFF)

            class Tensor:
                def __init__(self, arr, dtype="float32"):
                    self._a = _np.asarray(arr, dtype=_np.float32)
                    self.dtype = dtype
                    self.is_cuda = True
                    self.device = device("cuda:0")
                @property
                def shape(self): return self._a.shape
                def numel(self): return int(self._a.size)
                def clone(self): return Tensor(self._a.copy(), self.dtype)
                def to(self, dtype): return Tensor(self._a.copy(), dtype)
                def abs(self): return Tensor(_np.abs(self._a), self.dtype)
                def max(self): return Tensor(_np.array(float(_np.max(self._a))), self.dtype)
                def item(self): return float(self._a.reshape(-1)[0])
                def all(self): return _builtins.bool(_np.all(self._a))
                def __sub__(self, o): return Tensor(self._a - (o._a if isinstance(o, Tensor) else o))
                def __mul__(self, o): return Tensor(self._a * (o._a if isinstance(o, Tensor) else o))
                def __rmul__(self, o): return Tensor((o._a if isinstance(o, Tensor) else o) * self._a)
                def __add__(self, o): return Tensor(self._a + (o._a if isinstance(o, Tensor) else o))
                def __gt__(self, o): return Tensor((self._a > o).astype(_np.float32))
                def __setitem__(self, k, v): self._a[k] = v

            def randn(*shape, device=None, dtype="float32"): return Tensor(_np.random.randn(*shape), dtype)
            def rand(*shape, device=None, dtype="float32"): return Tensor(_np.random.rand(*shape), dtype)
            def empty_like(t): return Tensor(_np.zeros_like(t._a), t.dtype)
            def equal(a, b): return _builtins.bool(_np.array_equal(a._a, b._a))
            def isfinite(a): return Tensor(_np.isfinite(a._a).astype(_np.float32))
            def sigmoid(a): return Tensor(1.0 / (1.0 + _np.exp(-a._a)), a.dtype)
            def clamp(a, min=None, max=None): return Tensor(_np.clip(a._a, min, max), a.dtype)
            def promote_types(a, b): return float32
            def result_type(a, b): return float32
            def sum(a, dim=-1, keepdim=False): return Tensor(_np.sum(a._a, axis=dim, keepdims=keepdim), a.dtype)
            def rsqrt(a): return Tensor(1.0 / _np.sqrt(a._a), a.dtype)

            class _Event:
                def __init__(self, enable_timing=True): pass
                def record(self): pass
                def elapsed_time(self, other): return 1.0

            class _CudaDevCtx:
                def __enter__(self): return self
                def __exit__(self, *a): return False

            class _Cuda:
                is_available = staticmethod(lambda: True)
                current_device = staticmethod(lambda: 0)
                device_count = staticmethod(lambda: 1)
                device = staticmethod(lambda i: _CudaDevCtx())
                get_device_name = staticmethod(lambda i: "Mock-GB10-Blackwell")
                current_stream = staticmethod(lambda: object())
                get_device_capability = staticmethod(lambda i=0: (12, 1))
                get_device_properties = staticmethod(lambda i=0: object())
                memory_snapshot = staticmethod(lambda: "UNSAFE_SNAPSHOT")
                manual_seed_all = staticmethod(lambda s: None)
                synchronize = staticmethod(lambda: None)
                Event = _Event

            cuda = _Cuda()
            """
        ),
        encoding="utf-8",
    )
    (fake_pkgs / "torch" / "nn" / "__init__.py").write_text("", encoding="utf-8")
    (fake_pkgs / "torch" / "nn" / "functional.py").write_text("", encoding="utf-8")

    (fake_pkgs / "triton" / "language.py").write_text(
        textwrap.dedent(
            """\
            class constexpr: pass
            program_id, num_programs, arange, static_range = (lambda x: 0), (lambda x: 1), (lambda a, b: []), range
            multiple_of = max_contiguous = join = full_like = lambda x, v: x
            load, store, reshape, split, floor, ceil, zeros_like = (lambda *a, **kw: 0), (lambda *a, **kw: None), (lambda x, s: x), (lambda x: x), (lambda x: x), (lambda x: x), (lambda x: x)
            math, float32, int64 = object(), "f32", "i64"
            """
        ),
        encoding="utf-8",
    )
    (fake_pkgs / "triton" / "__init__.py").write_text(
        textwrap.dedent(
            f"""\
            import numpy as _np
            from . import language

            def cdiv(a, b): return (int(a) + int(b) - 1) // int(b)
            def next_power_of_2(n):
                p = 1
                while p < int(n): p <<= 1
                return p

            def jit(fn, **kw):
                # Enforce exact Triton 3.x compiler contract on the sandboxed FunctionType!
                assert fn.__annotations__.get("BLOCK_M") is language.constexpr, f"Lost tl.constexpr: {{fn.__annotations__}}"
                assert fn.__globals__.get("tl") is language, "tl not bound to real triton.language"
                assert fn.__globals__.get("_BLOCK_DEFAULT") == 64, "Single-namespace module constant missing"
                assert kw.get("do_not_specialize") == ("n_elements",), f"safe jit_kwargs dropped: {{kw}}"

                class _Launcher:
                    def __getitem__(self, grid):
                        def _run(gate, up, out, n_elements, BLOCK_M=64):
                            sig = 1.0 / (1.0 + _np.exp(-({beta}) * gate._a))
                            out._a[:] = _np.clip((gate._a * sig) * up._a, -({cl}), ({cl}))
                        return _run
                return _Launcher()
            """
        ),
        encoding="utf-8",
    )

    child_file = tmp_path / "run_actual_child.py"
    child_file.write_text(
        f"import sys\nsys.path.insert(0, {str(fake_pkgs)!r})\n{child_code}",
        encoding="utf-8",
    )
    env = {**os.environ, "ARENA_CUDA_PAYLOAD": payload_json}
    proc = subprocess.run([sys.executable, str(child_file)], env=env, capture_output=True, text=True, timeout=30, check=False)
    assert proc.returncode == 0, f"Actual _CHILD_CODE failed: stdout={proc.stdout} stderr={proc.stderr}"
    res = json.loads(proc.stdout.strip().splitlines()[-1])
    assert res["ok"] is True, f"Expected ok=True from actual _CHILD_CODE, got {res}"
    assert res["triton_available"] is True
    assert res["triton_used"] is True
    assert res["max_abs_err"] <= 1e-3

    # Negative controls: forbidden imports, unsafe torch.cuda attrs, and proxy mutation MUST fail closed
    base_payload = json.loads(payload_json)
    for bad_src, exp_substr in (("import os", "E_FORBIDDEN_IMPORT"), ("import subprocess", "E_FORBIDDEN_IMPORT"), ("import torch\n_ = torch.cuda.memory_snapshot", "memory_snapshot"), ("import torch\ntorch.cuda.evil = 1", "immutable proxy")):
        bp = subprocess.run([sys.executable, str(child_file)], env={**os.environ, "ARENA_CUDA_PAYLOAD": json.dumps({**base_payload, "source": bad_src})}, capture_output=True, text=True, timeout=30, check=False)
        bres = json.loads(bp.stdout.strip().splitlines()[-1])
        assert bp.returncode == 0 and bres["ok"] is False and exp_substr in bres["detail"], f"Expected {exp_substr!r} in {bres}"


def test_wave1b_custom_arm_names_and_wave_tag_isolation(tmp_path: Path) -> None:
    # WB1 + WB2 + WW3: custom candidate/placebo arms match trainer manifest + workflow WAVE_TAG & B0 reuse check
    m = nbc.build_single_load_trainer_manifest(
        wave=1,
        regime_meta={
            "regime": "teacher_bootstrap_distillation",
            "is_rsi_claim_eligible": False,
            "bootstrap_teacher": "gemini_neon",
            "teacher_calls": 160,
        },
        base_model_dir="/workspace/models/nemotron",
        out_dir=tmp_path,
        sft_bk_path=tmp_path / "sft_b1.jsonl",
        replay_bk_path=tmp_path / "replay_b1.jsonl",
        sft_placebo_path=tmp_path / "sft_placebo_b1.jsonl",
        replay_placebo_path=tmp_path / "replay_placebo_b1.jsonl",
        init_adapter_dir="/workspace/nemotron-rsi-work/neon_bootstrap/B0_v58_blend",
        remote_work_dir="/workspace/nemotron-rsi-work/neon_bootstrap/wave_1b",
        candidate_arm="B1b",
        placebo_arm="placebo_B1b",
    )
    assert m["jobs"][0]["adapter_name"] == "B1b"
    assert m["jobs"][0]["out_adapter_dir"] == "/workspace/nemotron-rsi-work/neon_bootstrap/wave_1b/adapters/B1b"
    assert m["jobs"][0]["max_steps"] == 68
    assert m["jobs"][0]["replay_every_n_steps"] == 2
    assert m["jobs"][1]["adapter_name"] == "placebo_B1b"
    assert m["jobs"][1]["out_adapter_dir"] == "/workspace/nemotron-rsi-work/neon_bootstrap/wave_1b/adapters/placebo_B1b"
    assert m["jobs"][1]["max_steps"] == 68
    assert m["jobs"][1]["replay_every_n_steps"] == 2

    ncl_src = WORKFLOW_NCL.read_text(encoding="utf-8")
    for req in (
        'WAVE_TAG=\\"${RSI_WAVE_TAG:-wave_$WAVE}\\"',
        "REUSED_VERIFIED_B0_BLEND",
        '--candidate-arm \\"$CAND_ARM\\" --placebo-arm \\"$PLACEBO_ARM\\"',
        '--max-steps \\"${RSI_MAX_STEPS:-68}\\"',
        '--replay-every-n-steps \\"${RSI_REPLAY_EVERY_N_STEPS:-2}\\"',
        "--name nemotron-trainer-daemon",
        "L.shell 6 6000",
        "ServerAliveInterval=30",
        "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
        "python3 -u",
        'trainer_receipt_w$WAVE.json\\" && "',
    ):
        assert req in ncl_src, f"Missing WB1/WB2/WW3 wiring in workflow: {req}"


def test_wave1b_v58_dev_noble_replay_zero_anchor_overlap_and_per_row_system_prompt() -> None:
    import noble_v3_tasks as nvt
    import routed_skill_trainer as rst

    rows = nbc.build_v58_dev_noble_replay_rows()
    assert len(rows) >= 40, f"Expected >= 40 verified v58 DEV Noble-Rust replay rows, got {len(rows)}"

    # Confirm ALL 7 Tier-1 & Tier-2 families are represented and interleaved early
    families = {r["family"] for r in rows}
    assert any(f.startswith("noble_t1_") for f in families)
    assert any(f.startswith("noble_t2_") for f in families)
    assert len(families) >= 6
    early_families = {r["family"] for r in rows[:14]}
    assert any(f.startswith("noble_t1_") for f in early_families)
    assert any(f.startswith("noble_t2_") for f in early_families)

    # Confirm 0% overlap with v58_anchors_16 and eval_confirm_manifest.jsonl
    anchors = pag._load_v58_anchors_16()
    anchor_ids = {str(a["task_id"]) for a in anchors}
    anchor_hashes = {pag.normalize_prompt_hash(str(a["prompt"])) for a in anchors}
    eval_confirm = REPO_ROOT / "data" / "evidence" / "nemotron_noblev3_rsi_v58" / "eval_confirm_manifest.jsonl"
    if eval_confirm.is_file():
        for ln in eval_confirm.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                er = json.loads(ln)
                anchor_ids.add(str(er.get("task_id", "")))
                anchor_hashes.add(pag.normalize_prompt_hash(str(er.get("prompt", ""))))

    for r in rows:
        assert r["task_id"] not in anchor_ids
        assert pag.normalize_prompt_hash(r["prompt"]) not in anchor_hashes
        assert r["teacher_calls"] == 0
        assert r["system_prompt"] == nvt.NOBLE_V3_SYSTEM_PROMPT
        assert r["source"] == "b_prev_in_domain_replay"

    # Negative control: overlapping exclude_ids MUST fail closed with E_V58_REPLAY_ANCHOR_OVERLAP
    with pytest.raises(nbc.CorpusError) as exc_ov:
        nbc.build_v58_dev_noble_replay_rows(exclude_ids={rows[0]["task_id"]})
    assert exc_ov.value.code == "E_V58_REPLAY_ANCHOR_OVERLAP"

    # OOF_36 replay rows carry exact RETENTION_SYSTEM_PROMPT and non-empty expected_answers completions
    oof_rows = nbc.build_oof36_chat_replay_rows()
    assert len(oof_rows) == 36
    assert all(r["system_prompt"] == nbc.RETENTION_SYSTEM_PROMPT for r in oof_rows)
    assert all(bool(str(r["completion"]).strip()) for r in oof_rows)

    # Per-row system_prompt resolver in routed_skill_trainer.py honors override, empty string, and fallback
    assert rst._resolve_row_system_prompt({"system_prompt": nvt.NOBLE_V3_SYSTEM_PROMPT}, pag.ARENA_SYSTEM_PROMPT) == nvt.NOBLE_V3_SYSTEM_PROMPT
    assert rst._resolve_row_system_prompt({"system_prompt": ""}, pag.ARENA_SYSTEM_PROMPT) == ""
    assert rst._resolve_row_system_prompt({"prompt": "hi"}, pag.ARENA_SYSTEM_PROMPT) == pag.ARENA_SYSTEM_PROMPT


# ---------------------------------------------------------------------------
# 8. Wave 1c Routed Domain Specialists + 93-Module Full-Depth LoRA + ORPO
# ---------------------------------------------------------------------------


def test_wave1c_full_depth_93_module_peft_targets() -> None:
    import routed_skill_trainer as rst

    # Synthesize exact 52-layer Nemotron-3.5-Lightning-30B-A3B parameter names (plus mtp.* & packed in_proj distractors)
    param_names: list[str] = ["mtp.layers.0.mixer.q_proj.weight"]
    for i in sorted(rst.FULL_NEMOTRON_ATTN_LAYERS):
        for p in ("q_proj", "k_proj", "v_proj", "o_proj"):
            param_names.append(f"backbone.layers.{i}.mixer.{p}.weight")
    for i in sorted(rst.FULL_NEMOTRON_SHARED_MOE_LAYERS):
        for p in ("up_proj", "down_proj"):
            param_names.append(f"backbone.layers.{i}.mixer.shared_experts.{p}.weight")
        param_names.append(f"backbone.layers.{i}.mixer.experts.0.up_proj.weight")
    for i in sorted(rst.FULL_NEMOTRON_MAMBA_LAYERS):
        param_names.append(f"backbone.layers.{i}.mixer.in_proj.weight")
        param_names.append(f"backbone.layers.{i}.mixer.out_proj.weight")

    targets_full = rst.resolve_locked_peft_targets(param_names, model_arch=rst.MODEL_ARCH_NEMOTRON_FULL)
    assert len(targets_full) == 93, f"Expected exact 93 unpacked modules, got {len(targets_full)}"
    assert not any("in_proj" in t for t in targets_full)
    assert not any("mtp." in t for t in targets_full)
    assert not any(".experts." in t for t in targets_full)
    assert sum(1 for t in targets_full if t.endswith(".out_proj")) == 23
    assert "out_proj" in rst.target_modules_for_arch(rst.MODEL_ARCH_NEMOTRON_FULL)

    # Original surgical arch stays 100% backward compatible (36 modules, zero out_proj)
    targets_surg = rst.resolve_locked_peft_targets(param_names, model_arch=rst.MODEL_ARCH_NEMOTRON)
    assert len(targets_surg) == 36
    assert "out_proj" not in rst.target_modules_for_arch(rst.MODEL_ARCH_NEMOTRON)


def test_wave1c_prompt_only_router_cv_integrity_and_zero_oracle_generalization(tmp_path: Path) -> None:
    import domain_specialist_router as dsr
    import held_out_retention as hor

    dev_rows = pag.generate_pool_tasks(pag.PoolId.DEV_W1)
    v58_rows = nbc.build_v58_dev_noble_replay_rows()
    oof_rows = nbc.build_oof36_chat_replay_rows()
    state = dsr.fit_domain_specialist_router(
        list(dev_rows) + list(v58_rows) + list(oof_rows),
        candidate_adapters={"nssa": "B1_nssa", "triton": "B1_triton", "pyfix_sys": "B1_pyfix_sys"},
        placebo_adapters={"nssa": "placebo_B1_nssa", "triton": "placebo_B1_triton", "pyfix_sys": "placebo_B1_pyfix_sys"},
        frozen_adapter="B0_v58_blend",
        min_cv_accuracy=0.98,
    )
    assert state["dev_cv_slot_accuracy"] >= 0.99
    assert len(state["router_sha256"]) == 64

    rp = tmp_path / "router_state.json"
    dsr.save_router_state(rp, state)
    loaded = dsr.load_router_state(rp)
    assert loaded["router_sha256"] == state["router_sha256"]

    # Tampering router_state.json MUST fail closed with E_ROUTER_SHA_MISMATCH
    bad_state = dict(loaded)
    bad_state["frozen_adapter"] = "TAMPERED"
    bad_rp = tmp_path / "bad_router.json"
    bad_rp.write_text(json.dumps(bad_state), encoding="utf-8")
    with pytest.raises(dsr.RouterError) as ei:
        dsr.load_router_state(bad_rp)
    assert ei.value.code == "E_ROUTER_SHA_MISMATCH"

    # W1: Stripping `Task ID:`/`Domain:` headers leaves zero header tokens in prompt features
    toks_hdr = dsr.tokenize_prompt_features("Task ID: arena_vw2_nssa_001\nDomain: latest_noble_nssa_kernels\nfn foo(buf.u8 %io) -> i64")
    assert "latest_noble_nssa_kernels" not in toks_hdr and "domain" not in toks_hdr
    assert "buf.u8" in toks_hdr

    # W6: Missing any of the 6 DEV domain classes (e.g. omitting v58_dev_noble_replay) MUST fail closed
    with pytest.raises(dsr.RouterError) as ei_cls:
        dsr.fit_domain_specialist_router(
            list(dev_rows) + list(oof_rows),
            candidate_adapters={"nssa": "B1_nssa", "triton": "B1_triton", "pyfix_sys": "B1_pyfix_sys"},
            placebo_adapters={"nssa": "placebo_B1_nssa", "triton": "placebo_B1_triton", "pyfix_sys": "placebo_B1_pyfix_sys"},
        )
    assert ei_cls.value.code == "E_ROUTER_MISSING_CLASSES"

    # Unseen VAL_W2 prompt-only routing accuracy == 100%, symmetric candidate & placebo
    val_w2 = pag.generate_pool_tasks(pag.PoolId.VAL_W2)
    for t in val_w2:
        exp_slot = dsr.CLASS_TO_SLOT[t["domain"]]
        dc = dsr.route_prompt(loaded, t["prompt"], role="candidate")
        dp = dsr.route_prompt(loaded, t["prompt"], role="placebo")
        assert dc["slot"] == exp_slot and dp["slot"] == exp_slot
        assert dc["adapter_name"] == f"B1_{exp_slot}"
        assert dp["adapter_name"] == f"placebo_B1_{exp_slot}"

    # Unseen HELD_OUT_RETENTION_24 & v58_anchors_16 route cleanly to frozen B0_v58_blend from prompt text alone
    for t in hor.build_held_out_retention_24():
        assert dsr.route_prompt(loaded, t.prompt, role="candidate")["adapter_name"] == "B0_v58_blend"
    for a in pag._load_v58_anchors_16():
        assert dsr.route_prompt(loaded, a["prompt"], role="candidate")["adapter_name"] == "B0_v58_blend"


def test_wave1c_routed_corpus_orpo_harvest_guard_and_live_dag_cpu_smoke(tmp_path: Path) -> None:
    pools_dir = tmp_path / "pools"
    pag.main(["generate-pool", "--pool", "DEV_W1", "--out", str(pools_dir)])
    pag.main(["generate-pool", "--pool", "VAL_W2", "--out", str(pools_dir)])

    # 1. harvest-b0-dev-negatives MUST fail closed on any non-DEV pool (E_HARVEST_NON_DEV_FORBIDDEN)
    rc_bad = pag.main(["harvest-b0-dev-negatives", "--pool-file", str(pools_dir / "VAL_W2.jsonl"), "--out", str(tmp_path / "bad_harvest.jsonl"), "--mode", "cpu_smoke"])
    assert rc_bad != 0

    # 2. Valid DEV_W1 harvest produces teacher_calls=0 failures and attaches ORPO negatives
    harvest_p = tmp_path / "b0_dev_rollouts.jsonl"
    rc_ok = pag.main(["harvest-b0-dev-negatives", "--pool-file", str(pools_dir / "DEV_W1.jsonl"), "--out", str(harvest_p), "--mode", "cpu_smoke"])
    assert rc_ok == 0
    h_rows = [json.loads(l) for l in harvest_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(h_rows) == 160
    assert all(r["teacher_calls"] == 0 for r in h_rows)
    assert any(not r["passed"] for r in h_rows)

    # Reject ORPO negative with teacher_calls > 0 OR non-DEV pool_id (W5)
    leak_p = tmp_path / "leak_harvest.jsonl"
    bad_row = dict(h_rows[0], teacher_calls=1, passed=False)
    leak_p.write_text(json.dumps(bad_row) + "\n", encoding="utf-8")
    with pytest.raises(nbc.CorpusError) as exc_lk:
        nbc._attach_b0_orpo_negatives([{"task_id": bad_row["task_id"], "prompt": "p", "completion": "c"}], leak_p, excluded_ids=set())
    assert exc_lk.value.code == "E_ORPO_NEGATIVE_TEACHER_LEAK"

    non_dev_p = tmp_path / "non_dev_harvest.jsonl"
    bad_pool_row = dict(h_rows[0], pool_id="VAL_W2", teacher_calls=0, passed=False)
    non_dev_p.write_text(json.dumps(bad_pool_row) + "\n", encoding="utf-8")
    with pytest.raises(nbc.CorpusError) as exc_nd:
        nbc._attach_b0_orpo_negatives([{"task_id": bad_pool_row["task_id"], "prompt": "p", "completion": "c"}], non_dev_p, excluded_ids=set())
    assert exc_nd.value.code == "E_ORPO_NEGATIVE_NON_DEV"

    # 3. Live 18-node Lattice DAG cpu_smoke execution with RSI_ROUTED_SPECIALISTS=1 on VAL_W2!
    lattice_bin = _bin_path("lattice")
    ld = tmp_path / "ld_routed"
    ws = tmp_path / "ws_routed"
    subprocess.run([lattice_bin, "import", "--data-dir", str(ld), str(WORKFLOW_NCL)], cwd=str(REPO_ROOT), check=True)
    env_r = {
        **os.environ,
        "RSI_PYTHON": sys.executable,
        "RSI_BOOTSTRAP_MODE": "cpu_smoke",
        "RSI_BOOTSTRAP_WS_DIR": str(ws),
        "RSI_BOOTSTRAP_WAVE": "1",
        "RSI_EVAL_POOL_ID": "VAL_W2",
        "RSI_ROUTED_SPECIALISTS": "1",
    }
    p_run = subprocess.run(
        [lattice_bin, "run", "--allow-local-effects", "--data-dir", str(ld), "neon-bootstrap-nemotron-3spark"],
        cwd=str(REPO_ROOT),
        env=env_r,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_run.returncode == 0, f"Routed cpu_smoke failed:\n{p_run.stdout}\n{p_run.stderr}"
    assert "18 nodes" in p_run.stdout and "0 failures" in p_run.stdout

    manifest = json.loads((ws / "corpus_w1" / "trainer_manifest_w1.json").read_text(encoding="utf-8"))
    assert manifest["routed_specialists"] is True
    assert manifest["model_arch"] == "nemotron_moe_full_mamba_shared"
    assert manifest["lora_rank"] == 32 and manifest["lora_alpha"] == 64.0
    assert manifest["orpo_lambda"] == 0.10 and manifest["kl_anchor_init_adapter"] is False
    assert manifest["probe_batch_size"] == 4 and manifest["probe_max_pairs"] == 4
    assert len(manifest["jobs"]) == 6
    assert [j["adapter_name"] for j in manifest["jobs"]] == [
        "B1_nssa",
        "placebo_B1_nssa",
        "B1_triton",
        "placebo_B1_triton",
        "B1_pyfix_sys",
        "placebo_B1_pyfix_sys",
    ]
    assert [j["max_steps"] for j in manifest["jobs"]] == [16, 16, 12, 12, 14, 14]

    hs = json.loads((ws / "07-hotswap.json").read_text(encoding="utf-8"))
    assert len(hs["loaded"]) == 7

    vllm_b1 = json.loads((ws / "evals" / "B1_vllm_lane.json").read_text(encoding="utf-8"))
    assert len(vllm_b1["router_sha256"]) == 64
    assert vllm_b1["router_role"] == "candidate"
    assert vllm_b1["route_counts"]["B1_nssa"] == 12
    assert vllm_b1["route_counts"]["B1_pyfix_sys"] == 24
    assert vllm_b1["v58_anchors_16"]["route_counts"]["B0_v58_blend"] == 16

    cuda_b1 = json.loads((ws / "evals" / "B1_cuda_lane.json").read_text(encoding="utf-8"))
    assert cuda_b1["route_counts"]["B1_triton"] == 12

    lineage = json.loads((ws / "wave_lineage_receipt.json").read_text(encoding="utf-8"))
    assert lineage["routed_specialists"] is True
    assert len(lineage["adapter_sha256"]) == 64


def test_river1_cleanroom_adaptations_sinkhorn_engram_and_mamba_outproj_weight() -> None:
    import domain_specialist_router as dsr
    import held_out_retention as hor
    import lora_weight_surgery as lws

    # 1. Clean-room DS-mHC 20-iter Sinkhorn-Knopp Birkhoff polytope invariants
    raw_m = np.array([[2.0, 0.5, 0.1], [0.2, 3.0, 0.8], [0.4, 0.1, 1.5]], dtype=np.float64)
    ds = lws.sinkhorn_doubly_stochastic(raw_m, iters=20)
    assert float(np.max(np.abs(ds.sum(axis=1) - 1.0))) < 1e-5
    assert float(np.max(np.abs(ds.sum(axis=0) - 1.0))) < 1e-5
    assert float(np.linalg.norm(ds, ord=2)) <= 1.0 + 1e-5

    # 2. Doubly-stochastic spectral LoRA merge: redundant duplicate pair gets down-weighted vs unique orthogonal adapter
    rng = np.random.default_rng(7)
    a_dup = rng.standard_normal((4, 32))
    b_dup = rng.standard_normal((48, 4))
    a_uniq = rng.standard_normal((4, 32))
    b_uniq = rng.standard_normal((48, 4))
    a_m, b_m, diag = lws.sinkhorn_svd_merge_adapters(
        [(a_dup, b_dup), (a_dup.copy(), b_dup.copy()), (a_uniq, b_uniq)],
        out_rank=8,
        sinkhorn_iters=20,
        post_softcap=3.0,
    )
    assert a_m.shape == (8, 32) and b_m.shape == (48, 8)
    assert diag["max_row_col_err"] < 1e-5
    assert abs(sum(diag["effective_weights"]) - 1.0) < 1e-5
    assert diag["effective_weights"][2] > diag["effective_weights"][0]

    # 3. Zero-VRAM SplitMix64 Engram n-gram features preserve 100% prompt-only routing on unseen VAL_W2 & Ret24
    dev_rows = pag.generate_pool_tasks(pag.PoolId.DEV_W1)
    v58_rows = nbc.build_v58_dev_noble_replay_rows()
    oof_rows = nbc.build_oof36_chat_replay_rows()
    eng_state = dsr.fit_domain_specialist_router(
        list(dev_rows) + list(v58_rows) + list(oof_rows),
        candidate_adapters={"nssa": "B1_nssa", "triton": "B1_triton", "pyfix_sys": "B1_pyfix_sys"},
        placebo_adapters={"nssa": "placebo_B1_nssa", "triton": "placebo_B1_triton", "pyfix_sys": "placebo_B1_pyfix_sys"},
        include_engram_ngrams=True,
    )
    assert eng_state["include_engram_ngrams"] is True
    assert eng_state["dev_cv_slot_accuracy"] >= 0.99
    for t in pag.generate_pool_tasks(pag.PoolId.VAL_W2):
        assert dsr.route_prompt(eng_state, t["prompt"], role="candidate")["slot"] == dsr.CLASS_TO_SLOT[t["domain"]]
    for t in hor.build_held_out_retention_24():
        assert dsr.route_prompt(eng_state, t.prompt, role="candidate")["adapter_name"] == "B0_v58_blend"

    # 4. Trainer source exposes `.weight` & `.bias` effective-weight properties for fused Mamba-2 `out_proj`
    trainer_src = (TOOLS_DIR / "routed_skill_trainer.py").read_text(encoding="utf-8")
    assert "def weight(self)" in trainer_src and "def bias(self)" in trainer_src
    assert "last_sixth_lr_scale" in trainer_src


# ---------------------------------------------------------------------------
# 9. Wave 2 Multi-Epoch Curricula, Self-Win Consolidation, _PEFTLoRALinear Cast & Sharding
# ---------------------------------------------------------------------------


def test_wave2_per_bucket_steps_last_sixth_engram_and_self_wins(tmp_path: Path) -> None:
    pools_dir = tmp_path / "pools"
    pag.main(["generate-pool", "--pool", "DEV_W2", "--out", str(pools_dir)])
    pag.main(["generate-pool", "--pool", "VAL_W2", "--out", str(pools_dir)])
    dev_rows = [json.loads(l) for l in (pools_dir / "DEV_W2.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    val_rows = [json.loads(l) for l in (pools_dir / "VAL_W2.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    # 1. Per-bucket --steps-nssa/triton/pyfix + --last-sixth-lr-scale + --engram-ngrams via build-dev-corpus alias
    out_w2 = tmp_path / "corpus_w2"
    rc = nbc.main([
        "build-dev-corpus", "--regime", "teacher_bootstrap_distillation", "--wave", "2",
        "--dev-pool", str(pools_dir / "DEV_W2.jsonl"), "--exclude-pools-dir", str(pools_dir),
        "--out-dir", str(out_w2), "--mode", "cpu_smoke", "--teacher-calls", "6",
        "--routed-specialists", "--steps-nssa", "46", "--steps-triton", "46", "--steps-pyfix", "14",
        "--last-sixth-lr-scale", "0.25", "--engram-ngrams",
    ])
    assert rc == 0
    m = json.loads((out_w2 / "trainer_manifest_w2.json").read_text(encoding="utf-8"))
    r = json.loads((out_w2 / "dev_corpus_receipt_w2.json").read_text(encoding="utf-8"))
    rs = json.loads((out_w2 / "router_state.json").read_text(encoding="utf-8"))
    assert [j["max_steps"] for j in m["jobs"]] == [46, 46, 46, 46, 14, 14]
    for j in m["jobs"]:
        if j["placebo_shuffled"]:
            assert "last_sixth_lr_scale" not in j
        else:
            assert abs(float(j["last_sixth_lr_scale"]) - 0.25) < 1e-9
    assert r["include_engram_ngrams"] is True and rs["include_engram_ngrams"] is True
    assert abs(float(r["last_sixth_lr_scale"]) - 0.25) < 1e-9

    # 2. Pure teacher_calls=0 --self-wins-jsonl promotes regime -> sleep_consolidation & is_rsi_claim_eligible=True
    sw_rows = []
    for dom in pag.ArenaDomain:
        for t in [x for x in dev_rows if x["domain"] == dom.value][:3]:
            fence = "nssa" if dom is pag.ArenaDomain.LATEST_NOBLE_NSSA_KERNELS else "python"
            sw_rows.append({
                "task_id": t["task_id"], "pool_id": "DEV_W2", "passed": True, "teacher_calls": 0,
                "source": "b1_self_win", "completion": f"```{fence}\n{pag.build_reference_solution(t)}\n```",
                "completion_tokens": 140, "max_tokens": 2560, "finish_reason": "stop",
            })
    sw_path = tmp_path / "self_wins.jsonl"
    sw_path.write_text("\n".join(json.dumps(x) for x in sw_rows) + "\n", encoding="utf-8")
    out_sw = tmp_path / "corpus_sw"
    rc_sw = nbc.main([
        "verify-dev-corpus", "--regime", "teacher_bootstrap_distillation", "--wave", "2",
        "--dev-pool", str(pools_dir / "DEV_W2.jsonl"), "--exclude-pools-dir", str(pools_dir),
        "--self-wins-jsonl", str(sw_path), "--out-dir", str(out_sw),
        "--mode", "cpu_smoke", "--teacher-calls", "0", "--routed-specialists",
    ])
    assert rc_sw == 0
    r_sw = json.loads((out_sw / "dev_corpus_receipt_w2.json").read_text(encoding="utf-8"))
    m_sw = json.loads((out_sw / "trainer_manifest_w2.json").read_text(encoding="utf-8"))
    assert r_sw["regime"] == "sleep_consolidation" and r_sw["is_rsi_claim_eligible"] is True
    assert r_sw["teacher_calls"] == 0 and r_sw["self_win_fraction"] == 1.0
    assert m_sw["regime"] == "sleep_consolidation" and m_sw["is_rsi_claim_eligible"] is True
    assert [j["max_steps"] for j in m_sw["jobs"]] == [16, 16, 12, 12, 14, 14]

    # 3. Fail-closed: VAL overlap or teacher_calls > 0 inside --self-wins-jsonl MUST fail closed
    bad_val_sw = tmp_path / "bad_val_sw.jsonl"
    bad_val_sw.write_text(json.dumps({"task_id": val_rows[0]["task_id"], "passed": True, "teacher_calls": 0, "completion": "x"}) + "\n", encoding="utf-8")
    assert nbc.main(["verify-dev-corpus", "--regime", "sleep_consolidation", "--wave", "2", "--dev-pool", str(pools_dir / "DEV_W2.jsonl"), "--exclude-pools-dir", str(pools_dir), "--self-wins-jsonl", str(bad_val_sw), "--out-dir", str(tmp_path / "bad1"), "--mode", "cpu_smoke"]) != 0
    bad_tc_sw = tmp_path / "bad_tc_sw.jsonl"
    bad_tc_sw.write_text(json.dumps(dict(sw_rows[0], teacher_calls=1)) + "\n", encoding="utf-8")
    assert nbc.main(["verify-dev-corpus", "--regime", "sleep_consolidation", "--wave", "2", "--dev-pool", str(pools_dir / "DEV_W2.jsonl"), "--exclude-pools-dir", str(pools_dir), "--self-wins-jsonl", str(bad_tc_sw), "--out-dir", str(tmp_path / "bad2"), "--mode", "cpu_smoke"]) != 0


def test_peft_lora_linear_weight_device_dtype_alignment_and_last_sixth_groups() -> None:
    import ast
    import contextlib
    import math
    import types
    import routed_skill_trainer as rst

    # Extract REAL `_PEFTLoRALinear` class AST from routed_skill_trainer.py
    src = (TOOLS_DIR / "routed_skill_trainer.py").read_text(encoding="utf-8")
    cls_ast = next(n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.ClassDef) and n.name == "_PEFTLoRALinear")
    mod_ast = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), cls_ast], type_ignores=[])
    ast.fix_missing_locations(mod_ast)

    # 1. Cross-device & mixed-dtype check (works on CPU-only hosts without torch)
    to_calls: list[tuple[object, object]] = []

    class _FakeT:
        def __init__(self, arr: np.ndarray, device: str = "cpu", dtype: str = "float32") -> None:
            self.arr, self.device, self.dtype = np.asarray(arr, dtype=np.float32), device, dtype
        @property
        def shape(self) -> tuple[int, ...]: return self.arr.shape
        def to(self, target=None, *, device=None, dtype=None) -> "_FakeT":
            to_calls.append((device, dtype))
            return _FakeT(self.arr.copy(), device=device or (target if isinstance(target, str) and ":" in target else self.device), dtype=dtype or self.dtype)
        def copy_(self, o: "_FakeT") -> "_FakeT": self.arr[:] = o.arr; return self
        def zero_(self) -> "_FakeT": self.arr.fill(0.0); return self
        def __matmul__(self, o: "_FakeT") -> "_FakeT": return _FakeT(self.arr @ o.arr, device=self.device, dtype=self.dtype)
        def __mul__(self, s: float) -> "_FakeT": return _FakeT(self.arr * float(s), device=self.device, dtype=self.dtype)
        def __add__(self, o: "_FakeT") -> "_FakeT":
            assert self.device == o.device and self.dtype == o.dtype, f"Mismatch: {(self.device, self.dtype)} vs {(o.device, o.dtype)}"
            return _FakeT(self.arr + o.arr, device=self.device, dtype=self.dtype)

    class _FakeGen:
        def manual_seed(self, s: int) -> "_FakeGen": return self
    fake_torch = types.SimpleNamespace(
        float32="float32", bfloat16="bfloat16", Generator=lambda device="cpu": _FakeGen(),
        empty=lambda shape, device="cpu", dtype="float32": _FakeT(np.zeros(shape, np.float32), device, dtype),
        zeros=lambda shape, device="cpu", dtype="float32": _FakeT(np.zeros(shape, np.float32), device, dtype),
        no_grad=contextlib.nullcontext,
    )
    fake_nn = types.SimpleNamespace(Module=object, Parameter=lambda t: t, init=types.SimpleNamespace(kaiming_uniform_=lambda t, **kw: t))
    ns: dict[str, object] = {"Any": object, "math": math, "torch": fake_torch, "nn": fake_nn, "F": types.SimpleNamespace()}
    exec(compile(mod_ast, "<_PEFTLoRALinear>", "exec"), ns)
    PeftCls = ns["_PEFTLoRALinear"]

    base = types.SimpleNamespace(weight=_FakeT(np.ones((4, 3), np.float32), device="cuda:1", dtype="bfloat16"))
    wr = PeftCls(base, r=2, alpha_scale=2.0)
    wr.lora_a = _FakeT(np.full((2, 3), 0.5, np.float32), device="cpu", dtype="float32")
    wr.lora_b = _FakeT(np.full((4, 2), 0.25, np.float32), device="cpu", dtype="float32")
    eff_w = wr.weight
    assert eff_w.device == "cuda:1" and eff_w.dtype == "bfloat16"
    assert ("cuda:1", "bfloat16") in to_calls
    assert float(np.max(np.abs(eff_w.arr - 1.5))) < 1e-6
    wr.lora_enabled = False
    assert wr.weight is base.weight

    # 2. Real PyTorch CPU float32/bfloat16 + autograd test when torch is installed
    try:
        import torch  # type: ignore[import-not-found]
        import torch.nn as nn  # type: ignore[import-not-found]
        import torch.nn.functional as F  # type: ignore[import-not-found]
    except ImportError:
        torch = None  # type: ignore[assignment]
    if torch is not None:
        ns_t: dict[str, object] = {"Any": object, "math": math, "torch": torch, "nn": nn, "F": F}
        exec(compile(mod_ast, "<_PEFTLoRALinear_torch>", "exec"), ns_t)
        lin = nn.Linear(4, 6, bias=False).to(dtype=torch.bfloat16)
        wr_t = ns_t["_PEFTLoRALinear"](lin, r=2, alpha_scale=2.0)
        with torch.no_grad():
            wr_t.lora_b.fill_(0.25)
        w_eff = wr_t.weight
        assert w_eff.dtype == torch.bfloat16 and w_eff.device == lin.weight.device
        w_eff.float().sum().backward()
        assert wr_t.lora_a.grad is not None and wr_t.lora_b.grad is not None

    # 3. build_last_sixth_param_groups routes layers >= 43 to scaled group
    wmap = {
        "backbone.layers.20.mixer.out_proj": types.SimpleNamespace(lora_a="a20", lora_b="b20"),
        "backbone.layers.45.mixer.shared_experts.up_proj": types.SimpleNamespace(lora_a="a45", lora_b="b45"),
    }
    _, g_scaled = rst.build_last_sixth_param_groups(wmap, model_arch=rst.MODEL_ARCH_NEMOTRON_FULL, job_lr=2e-4, last_sixth_lr_scale=0.25)
    assert len(g_scaled) == 2 and g_scaled[0]["lr"] == 2e-4 and abs(g_scaled[1]["lr"] - 5e-5) < 1e-12
    _, g_unit = rst.build_last_sixth_param_groups(wmap, model_arch=rst.MODEL_ARCH_NEMOTRON_FULL, job_lr=2e-4, last_sixth_lr_scale=1.0)
    assert len(g_unit) == 1 and len(g_unit[0]["params"]) == 4
    with pytest.raises(rst.RoutedSkillTrainError) as ei_l6:
        rst.build_last_sixth_param_groups(wmap, model_arch=rst.MODEL_ARCH_NEMOTRON_FULL, job_lr=2e-4, last_sixth_lr_scale=0.0)
    assert ei_l6.value.code == "E_LAST_SIXTH_LR_BOUNDS"


def test_manifest_job_sharding_disjoint_exhaustive_and_receipt_merge(tmp_path: Path) -> None:
    import routed_skill_trainer as rst

    jobs = [{"adapter_name": nm} for nm in ("B1_nssa", "placebo_B1_nssa", "B1_triton", "placebo_B1_triton", "B1_pyfix_sys", "placebo_B1_pyfix_sys")]
    for sc in (1, 2, 3, 4):
        seen: list[str] = []
        for si in range(sc):
            part = rst.select_manifest_job_shard(jobs, shard_index=si, shard_count=sc)
            seen.extend(j["adapter_name"] for _, j in part)
        assert len(seen) == len(jobs) and set(seen) == {j["adapter_name"] for j in jobs}

    s0 = [j["adapter_name"] for _, j in rst.select_manifest_job_shard(jobs, shard_index=0, shard_count=2)]
    s1 = [j["adapter_name"] for _, j in rst.select_manifest_job_shard(jobs, shard_index=1, shard_count=2)]
    assert s0 == ["B1_nssa", "B1_triton", "B1_pyfix_sys"]
    assert s1 == ["placebo_B1_nssa", "placebo_B1_triton", "placebo_B1_pyfix_sys"]

    with pytest.raises(rst.RoutedSkillTrainError) as ei_bad:
        rst.select_manifest_job_shard(jobs, shard_index=2, shard_count=2)
    assert ei_bad.value.code == "E_INVALID_SHARD_ARGS"

    out_rcpt = tmp_path / "trainer_receipt_w2.json"
    for si, names in ((0, s0), (1, s1)):
        sh_p = rst.shard_receipt_path(out_rcpt, si, 2)
        sh_p.write_text(json.dumps({
            "schema": "nemotron_routed_skill.train_receipt.v1", "model_arch": rst.MODEL_ARCH_NEMOTRON_FULL,
            "lora_rank": 32, "lora_alpha": 64.0, "shard_index": si, "shard_count": 2,
            "load_secs": 20.0 + si, "total_train_steps": 30 + si, "total_train_secs": 100.0,
            "total_elapsed_secs": 125.0 + si, "enable_logit_margin_probe": False, "strict_weak_kill": False,
            "jobs": [{"adapter_name": nm, "manifest_job_index": [x["adapter_name"] for x in jobs].index(nm), "skipped": False} for nm in names],
        }), encoding="utf-8")
    assert rst.main(["--merge-shard-receipts", str(out_rcpt), "--shard-count", "2"]) == 0
    merged = json.loads(out_rcpt.read_text(encoding="utf-8"))
    assert merged["merged_shards"] is True and merged["total_train_steps"] == 61 and merged["total_elapsed_secs"] == 126.0
    assert [j["adapter_name"] for j in merged["jobs"]] == [j["adapter_name"] for j in jobs]

    # Missing shard fails closed
    rst.shard_receipt_path(out_rcpt, 1, 2).unlink()
    with pytest.raises(rst.RoutedSkillTrainError) as ei_inc:
        rst.main(["--merge-shard-receipts", str(out_rcpt), "--shard-count", "2"])
    assert ei_inc.value.code == "E_MERGE_INCOMPLETE_SHARDS"


def test_wave2_parent_warmstart_manifest_and_routed_self_win_harvest(tmp_path: Path) -> None:
    import domain_specialist_router as dsr

    pools_dir = tmp_path / "pools"
    pag.main(["generate-pool", "--pool", "DEV_W2", "--out", str(pools_dir)])
    pag.main(["generate-pool", "--pool", "VAL_W4", "--out", str(pools_dir)])
    dev_rows = pag.generate_pool_tasks(pag.PoolId.DEV_W2)
    p_router = dsr.fit_domain_specialist_router(
        list(dev_rows) + list(nbc.build_v58_dev_noble_replay_rows()) + list(nbc.build_oof36_chat_replay_rows()),
        candidate_adapters={"nssa": "B1d_nssa", "triton": "B1d_triton", "pyfix_sys": "B1d_pyfix_sys"},
        placebo_adapters={"nssa": "placebo_B1d_nssa", "triton": "placebo_B1d_triton", "pyfix_sys": "placebo_B1d_pyfix_sys"},
        frozen_adapter="B0_v58_blend",
        include_engram_ngrams=True,
    )
    p_router_path = dsr.save_router_state(tmp_path / "parent_router_state.json", p_router)

    # 1. Routed parent DEV_W2 harvest emits teacher_calls=0 verified self-wins AND all rollouts (ORPO negatives)
    rollouts_p, sw_p = tmp_path / "b1d_dev_rollouts.jsonl", tmp_path / "b1d_self_wins.jsonl"
    assert pag.main([
        "harvest-b0-dev-negatives", "--pool-file", str(pools_dir / "DEV_W2.jsonl"),
        "--out", str(rollouts_p), "--self-wins-out", str(sw_p),
        "--router-state", str(p_router_path), "--router-role", "candidate", "--mode", "cpu_smoke",
    ]) == 0
    all_rows = [json.loads(l) for l in rollouts_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    sw_rows = [json.loads(l) for l in sw_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(all_rows) == 160 and 0 < len(sw_rows) < 160
    assert any(not r["passed"] for r in all_rows) and all(r["teacher_calls"] == 0 for r in all_rows)
    assert {r["routed_adapter"] for r in sw_rows} == {"B1d_nssa", "B1d_triton", "B1d_pyfix_sys"}
    for r in sw_rows:
        assert r["verified"] is True and r["source"] == "self_win_parent" and r["teacher_calls"] == 0
        assert r["prompt"] and r["completion"] and r["domain"] and r["task_id"]

    # 2. Gen-2 warm-start verify-dev-corpus consumes self-wins + parent router & sets init_adapter_dir + kl_anchor on all 6 jobs
    parent_ad_dir = "/workspace/nemotron-rsi-work/neon_bootstrap/wave_1d_routed/adapters"
    out_w2 = tmp_path / "corpus_w2_warm"
    assert nbc.main([
        "verify-dev-corpus", "--regime", "sleep_consolidation", "--wave", "2",
        "--dev-pool", str(pools_dir / "DEV_W2.jsonl"), "--exclude-pools-dir", str(pools_dir),
        "--self-wins-jsonl", str(sw_p), "--b0-dev-rollouts", str(rollouts_p),
        "--out-dir", str(out_w2), "--mode", "cpu_smoke", "--teacher-calls", "0", "--routed-specialists",
        "--parent-adapters-dir", parent_ad_dir, "--parent-router-state", str(p_router_path),
    ]) == 0
    m = json.loads((out_w2 / "trainer_manifest_w2.json").read_text(encoding="utf-8"))
    rcpt = json.loads((out_w2 / "dev_corpus_receipt_w2.json").read_text(encoding="utf-8"))
    assert m["regime"] == "sleep_consolidation" and m["is_rsi_claim_eligible"] is True
    assert m["kl_anchor_init_adapter"] is True and rcpt["kl_anchor_init_adapter"] is True
    assert len(m["jobs"]) == 6
    expected_init = {"nssa": f"{parent_ad_dir}/B1d_nssa", "triton": f"{parent_ad_dir}/B1d_triton", "pyfix_sys": f"{parent_ad_dir}/B1d_pyfix_sys"}
    for j in m["jobs"]:
        assert j["init_adapter_dir"] == expected_init[j["specialist_slot"]]

    # 3. Fail-closed: missing slot in parent_slot_init_adapters or missing --parent-adapters-dir rejected
    with pytest.raises(nbc.CorpusError) as ei_miss:
        nbc.build_routed_specialist_trainer_manifest(
            wave=2, regime_meta={"regime": "sleep_consolidation", "is_rsi_claim_eligible": True, "bootstrap_teacher": None, "teacher_calls": 0},
            base_model_dir="/m", out_dir=tmp_path,
            slot_files={s: {"sft_bk": tmp_path / "a", "replay_bk": tmp_path / "b", "sft_placebo": tmp_path / "c", "replay_placebo": tmp_path / "d"} for s in nbc.ROUTED_SPECIALIST_SLOTS},
            candidate_adapters={s: f"B2_{s}" for s in nbc.ROUTED_SPECIALIST_SLOTS}, placebo_adapters={s: f"placebo_B2_{s}" for s in nbc.ROUTED_SPECIALIST_SLOTS},
            parent_slot_init_adapters={"nssa": "/p/B1d_nssa"},
        )
    assert ei_miss.value.code == "E_PARENT_INIT_ADAPTER_MISSING"
    assert nbc.main([
        "verify-dev-corpus", "--regime", "sleep_consolidation", "--wave", "2",
        "--dev-pool", str(pools_dir / "DEV_W2.jsonl"), "--self-wins-jsonl", str(sw_p),
        "--out-dir", str(tmp_path / "bad_p"), "--mode", "cpu_smoke", "--routed-specialists",
        "--parent-router-state", str(p_router_path),
    ]) != 0


def test_val_w5_pool_and_identical_sha_vllm_dedup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import contextlib, domain_specialist_router as dsr, frontier_rsi_spark_backends as frsb
    w5 = pag.generate_pool_tasks(pag.PoolId.VAL_W5)
    assert len(w5) == 48 and all(sum(t["domain"] == d.value for t in w5) == 12 for d in pag.ArenaDomain)
    ov = pag.verify_zero_pool_overlap({"VAL_W5": w5, "VAL_W4": pag.generate_pool_tasks(pag.PoolId.VAL_W4), "DEV_W2": pag.generate_pool_tasks(pag.PoolId.DEV_W2), "LOCKBOX_ARENA": pag.generate_pool_tasks(pag.PoolId.LOCKBOX_ARENA)}, check_frontier_repos=True)
    assert ov["ok"] is True and ov["total_tasks"] == 304 and all(v == 0 for v in ov["overlap_counts"].values())
    t_nssa, t_py, t_sys = [next(t for t in w5 if t["domain"] == d) for d in ("latest_noble_nssa_kernels", "multifile_python_bugfix", "systems_and_meta_policy")]
    pool_p, hs_p, ref_p, r_p = tmp_path / "w5_sub.jsonl", tmp_path / "hs.json", tmp_path / "ref.json", tmp_path / "router.json"
    pool_p.write_text("\n".join(json.dumps(t) for t in (t_nssa, t_py, t_sys)) + "\n", encoding="utf-8")
    r_p.write_text("{}", encoding="utf-8")
    sha_eq, sha_a, sha_b = "a" * 64, "b" * 64, "c" * 64
    hs_p.write_text(json.dumps({"verified_adapter_sha256s": {"B1d_nssa": sha_eq, "B2c_nssa": sha_eq, "B1d_py": sha_a, "B2c_py": sha_b, "B1d_short": "short", "B2c_short": "short"}}), encoding="utf-8")
    ref_p.write_text(json.dumps({"per_task": {t["task_id"]: {"task_id": t["task_id"], "domain": t["domain"], "passed": True, "truncated": False, "routed_adapter": rad} for t, rad in ((t_nssa, "B1d_nssa"), (t_py, "B1d_py"), (t_sys, "B1d_short"))}}), encoding="utf-8")
    pmap, live_calls = {t_nssa["prompt"]: "B2c_nssa", t_py["prompt"]: "B2c_py", t_sys["prompt"]: "B2c_short"}, []
    for obj, attr, fn in (
        (frsb, "_hardware_lane_lock", lambda *a, **kw: contextlib.nullcontext()),
        (dsr, "load_router_state", lambda p: {"router_sha256": "f" * 64}),
        (dsr, "required_adapters_for_role", lambda st, role="candidate": list(pmap.values())),
        (dsr, "route_prompt", lambda st, pr, role="candidate": {"adapter_name": pmap[pr]}),
        (pag, "verify_served_model", lambda ep, m: [m]), (pag, "_reset_vllm_prefix_cache", lambda ep, **kw: "ok"),
        (pag, "_call_vllm_completion", lambda ep, **kw: (live_calls.append(kw["model"]), ("```python\ndef bad(): return 0\n```", 12, "stop"))[1]),
    ):
        monkeypatch.setattr(obj, attr, fn)
    assert pag.main(["eval-vllm-lane", "--pool-file", str(pool_p), "--ws", str(tmp_path / "ws"), "--arm", "B2c", "--model", "B2c", "--router-state", str(r_p), "--mode", "spark_gpu", "--dedup-from-receipt", str(ref_p), "--hotswap-receipt", str(hs_p)]) == 0
    rcpt = json.loads((tmp_path / "ws" / "evals" / "B2c_vllm_lane.json").read_text(encoding="utf-8"))
    assert rcpt["deduped_identical_sha_count"] == 1 and sorted(live_calls) == ["B2c_py", "B2c_short"]
    d_ent, py_ent = rcpt["per_task"][t_nssa["task_id"]], rcpt["per_task"][t_py["task_id"]]
    assert d_ent["passed"] is True and d_ent["routed_adapter"] == "B2c_nssa" and d_ent["deduped_from_identical_sha"] is True and d_ent["adapter_sha256"] == sha_eq
    assert py_ent["passed"] is False and py_ent["routed_adapter"] == "B2c_py" and "deduped_from_identical_sha" not in py_ent

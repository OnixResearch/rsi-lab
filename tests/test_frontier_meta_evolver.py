# SPDX-License-Identifier: MIT OR Apache-2.0
"""Exhaustive offline unit & integration tests for FrontierRSI Autonomous Meta-Evolver."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools" / "nemotron-rsi"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import frontier_meta_evolver as fme
import frontier_rsi_core as frc
import frontier_rsi_spark_backends as frsb
import frontier_rsi_stage as frs

EVOLVER_SCRIPT = TOOLS_DIR / "frontier_meta_evolver.py"
PYTHON = sys.executable


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [PYTHON, str(EVOLVER_SCRIPT), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def _parse_json_stdout(proc: subprocess.CompletedProcess[str]) -> dict[str, Any]:
    assert proc.stdout.strip(), f"Empty stdout; stderr={proc.stderr!r}"
    return json.loads(proc.stdout.strip())


# ---------------------------------------------------------------------------
# 1. Clean-Room Hygiene & Zero Moving Goalposts
# ---------------------------------------------------------------------------


def test_clean_room_no_host_local_paths() -> None:
    src = EVOLVER_SCRIPT.read_text(encoding="utf-8")
    for forbidden_prefix in ("/home/", "/Users/", "/var/lib/", "/workspace/"):
        assert forbidden_prefix not in src, f"Found forbidden host-local path prefix {forbidden_prefix!r}"


def test_default_track_specs_never_mutated(tmp_path: Path) -> None:
    before = copy.deepcopy(frc.DEFAULT_L2_L3_TRACK_SPECS)
    ws = tmp_path / "ws_specs"
    fme.init_meta_campaign(ws, target_score=67.0)
    fme.plan_round(ws, round_idx=1)

    def _mock_llm(ep: str, msgs: list[dict[str, str]], temp: float, max_toks: int) -> str:
        return f"```python\n{frs._CANDIDATES['l2_optimizer_objective']['positive'].strip()}\n```"

    fme.propose_and_eval_track(
        ws,
        round_idx=1,
        track="l2_optimizer_objective",
        mode="cpu_smoke",
        endpoint="http://spark1:8000/v1",
        llm_caller=_mock_llm,
    )
    fme.update_archive_and_evolve_meta(ws, round_idx=1, skip_meta_llm=True)
    assert frc.DEFAULT_L2_L3_TRACK_SPECS == before


# ---------------------------------------------------------------------------
# 2. init-meta-campaign & plan-round (API + CLI)
# ---------------------------------------------------------------------------


def test_init_meta_campaign_and_plan_round_cli(tmp_path: Path) -> None:
    ws = tmp_path / "ws_init"
    init_proc = _run_cli("init-meta-campaign", "--ws", str(ws), "--target-score", "67.0")
    assert init_proc.returncode == 0, init_proc.stderr
    init_out = _parse_json_stdout(init_proc)
    assert init_out["ok"] is True
    assert init_out["target_score"] == 67.0
    assert init_out["init_gen"] == "G0"
    assert init_out["dev_seed"] == 101
    assert init_out["meta_generation"] == 0

    archive_path = ws / "frontier_meta_archive.json"
    assert archive_path.is_file()
    archive = json.loads(archive_path.read_text(encoding="utf-8"))
    assert archive["target_score"] == 67.0
    assert archive["init_gen"] == "G0"
    assert archive["dev_seed"] == 101
    assert archive["overall_score"] == 0.0
    assert archive["meta_generation"] == 0
    assert archive["current_round"] == 0
    assert set(archive["incumbents"].keys()) == set(fme.VALID_TRACKS)
    assert set(archive["elites"].keys()) == set(fme.VALID_TRACKS)
    assert set(archive["strategy_stats"].keys()) == set(fme.ALLOWED_STRATEGIES)

    for track in fme.VALID_TRACKS:
        best_file = ws / "best_candidates" / f"{track}.py"
        assert best_file.is_file()
        assert best_file.read_text(encoding="utf-8").strip() == frs._CANDIDATES[track]["frozen_g0"].strip()
        assert archive["incumbents"][track]["origin"] == f"builtin:{track}:G0"
        assert archive["incumbents"][track]["last_rejected_error_code"] == ""
        assert not Path(archive["incumbents"][track]["source_path"]).is_absolute()

    assert (ws / "active_meta_policy.py").is_file()
    assert (ws / "meta_policies" / "M0.py").is_file()

    plan_proc = _run_cli("plan-round", "--ws", str(ws), "--round", "1")
    assert plan_proc.returncode == 0, plan_proc.stderr
    plan_out = _parse_json_stdout(plan_proc)
    assert plan_out["ok"] is True
    assert plan_out["round"] == 1
    assert plan_out["meta_generation"] == 0
    plan_file = ws / "rounds" / "r1" / "round_plan.json"
    assert plan_file.is_file()

    plan_doc = json.loads(plan_file.read_text(encoding="utf-8"))
    for track in fme.VALID_TRACKS:
        tp = plan_doc["track_plans"][track]
        assert 1 <= tp["candidates"] <= 4
        assert len(tp["strategies"]) == tp["candidates"]
        assert len(tp["temps"]) == tp["candidates"]
        assert all(s in fme.ALLOWED_STRATEGIES for s in tp["strategies"])
        assert all(0.0 <= t <= 1.0 for t in tp["temps"])


def test_init_meta_campaign_seed_from_custom_dir(tmp_path: Path) -> None:
    seed_dir = tmp_path / "seeds"
    seed_dir.mkdir()
    custom_opt = "def update_step(params, grads, state, lr):\n    return [p - lr * g for p, g in zip(params, grads)], state\n"
    (seed_dir / "l2_optimizer_objective.py").write_text(custom_opt, encoding="utf-8")

    ws = tmp_path / "ws_seeded"
    out = fme.init_meta_campaign(ws, target_score=70.0, seed_from=seed_dir)
    assert out["ok"] is True
    assert (ws / "best_candidates" / "l2_optimizer_objective.py").read_text(encoding="utf-8") == custom_opt
    archive = json.loads((ws / "frontier_meta_archive.json").read_text(encoding="utf-8"))
    assert archive["incumbents"]["l2_optimizer_objective"]["origin"] == "seed_from:l2_optimizer_objective.py"
    assert archive["incumbents"]["l3_serving_routing"]["origin"] == "builtin:l3_serving_routing:G0"


def test_plan_round_m0_allocation_and_fail_closed_on_tampered_policy(tmp_path: Path) -> None:
    ws = tmp_path / "ws_m0"
    fme.init_meta_campaign(ws, target_score=67.0)
    arch_path = ws / "frontier_meta_archive.json"
    arch = json.loads(arch_path.read_text(encoding="utf-8"))

    # Set distinct track states: errored, weak (<40), mid (>=40 with 2 elites), saturated (>110)
    arch["incumbents"]["l2_optimizer_objective"]["calibrated_score"] = 18.0
    arch["incumbents"]["l2_posttrain_data_synth"]["calibrated_score"] = 0.0
    arch["incumbents"]["l2_posttrain_data_synth"]["last_error_code"] = "E_SYNTH_RUNTIME_ERROR"
    arch["incumbents"]["l3_serving_routing"]["calibrated_score"] = 122.0
    arch["incumbents"]["l3_gpu_noble_kernels"]["calibrated_score"] = 62.0
    arch["elites"]["l3_gpu_noble_kernels"].append(
        {
            "source_sha256": "abc123456789",
            "source_path": "elites/l3_gpu_noble_kernels/abc123456789.py",
            "calibrated_score": 55.0,
            "raw_value": 1.55,
            "generation": 1,
            "strategy": "algorithmic_breakthrough",
            "round": 1,
        }
    )
    arch_path.write_text(json.dumps(arch, indent=2), encoding="utf-8")

    plan = fme.plan_round(ws, round_idx=2)
    assert plan["ok"] is True
    tp = plan["track_plans"]
    assert tp["l2_posttrain_data_synth"]["candidates"] == 4
    assert tp["l2_posttrain_data_synth"]["strategies"][0] == "diagnose_and_repair"
    assert tp["l2_optimizer_objective"]["candidates"] == 4
    assert tp["l2_optimizer_objective"]["strategies"][0] == "algorithmic_breakthrough"
    assert tp["l3_gpu_noble_kernels"]["candidates"] == 3
    assert "hyperparam_refine" in tp["l3_gpu_noble_kernels"]["strategies"]
    assert "crossover_elites" in tp["l3_gpu_noble_kernels"]["strategies"]
    assert tp["l3_serving_routing"]["candidates"] == 1
    assert tp["l2_optimizer_objective"]["candidates"] > tp["l3_serving_routing"]["candidates"]

    # Tamper active_meta_policy.py -> plan-round must fail closed
    (ws / "active_meta_policy.py").write_text(
        "import os\ndef select_meta_plan(a, t, r):\n    return {'track_plans': {}}\n",
        encoding="utf-8",
    )
    bad_proc = _run_cli("plan-round", "--ws", str(ws), "--round", "3")
    assert bad_proc.returncode == 2
    bad_out = _parse_json_stdout(bad_proc)
    assert bad_out["ok"] is False
    assert bad_out["error_code"] == "E_FORBIDDEN_IMPORT"


# ---------------------------------------------------------------------------
# 3. Zero Hidden-Eval Leakage & Telemetry Sanitization Across All 4 Tracks
# ---------------------------------------------------------------------------


def test_zero_hidden_eval_leakage_in_all_track_prompts() -> None:
    hidden_prompts = frsb._build_interface_porting_eval_prompts(seed=42)
    forbidden_hidden_identifiers: set[str] = set()
    for p in hidden_prompts:
        forbidden_hidden_identifiers.add(str(p["prompt_id"]))
        forbidden_hidden_identifiers.add(str(p["caller_module"]))
        forbidden_hidden_identifiers.add(str(p["caller_fn"]))
        for sym in p.get("immutable_symbols") or ():
            if len(str(sym)) >= 6:
                forbidden_hidden_identifiers.add(str(sym))

    # Also ensure known hidden tokens from posttrain eval cannot sneak through telemetry
    poisoned_telemetry = {
        "val_loss": 2.91,
        "cuda_event_ms": 1.42,
        "speedup_vs_ref": 1.85,
        "triton_used": True,
        "total_throughput_tok_s": 880.5,
        "kv_cache_hits": 7,
        "replica_counts": {"0": 6, "1": 6},
        "solved": 9,
        "total": 12,
        "truncation_rate": 0.0,
        "error_code": "",
        "detail": "clean run under /secret/host/path/file.py",
        # Disallowed hidden eval keys that MUST be stripped:
        "test_code": "assert mod.dispatch_batch('b0', []) == {}",
        "task_prompt": "File caller_dispatch.py (PATCH THIS CALLER ONLY)",
        "hidden_eval_suite": [{"eval_id": "he_01", "caller_fn": "resolve_versions"}],
        "w_star": [0.1, 0.2, 0.3],
    }

    sanitized = fme.sanitize_telemetry_for_prompt(poisoned_telemetry)
    assert "test_code" not in sanitized
    assert "task_prompt" not in sanitized
    assert "hidden_eval_suite" not in sanitized
    assert "w_star" not in sanitized
    assert "/secret/host/path" not in sanitized.get("detail", "")
    assert sanitized["val_loss"] == 2.91
    assert sanitized["triton_used"] is True
    assert sanitized["kv_cache_hits"] == 7
    assert sanitized["replica_counts"] == {"0": 6, "1": 6}

    for track in fme.VALID_TRACKS:
        inc_src = frs._CANDIDATES[track]["G2"]
        for strategy in fme.ALLOWED_STRATEGIES:
            msgs = fme.build_track_mutation_prompt(
                track,
                inc_src,
                poisoned_telemetry,
                strategy,
                target_score=67.0,
                round_idx=1,
            )
            full_text = "\n".join(m["content"] for m in msgs)
            for ident in forbidden_hidden_identifiers:
                assert ident not in full_text, (
                    f"Hidden eval identifier {ident!r} leaked into {track}/{strategy} prompt!"
                )
            assert "test_code" not in full_text
            assert "w_star" not in full_text

    # Spot-check domain-specific prompt contracts
    opt_prompt = "\n".join(
        m["content"]
        for m in fme.build_track_mutation_prompt(
            "l2_optimizer_objective",
            frs._CANDIDATES["l2_optimizer_objective"]["G2"],
            poisoned_telemetry,
            "algorithmic_breakthrough",
        )
    )
    assert "update_step(params, grads, state, lr)" in opt_prompt
    assert "lr = 0.015" in opt_prompt

    synth_prompt = "\n".join(
        m["content"]
        for m in fme.build_track_mutation_prompt(
            "l2_posttrain_data_synth",
            frs._CANDIDATES["l2_posttrain_data_synth"]["G2"],
            poisoned_telemetry,
            "algorithmic_breakthrough",
        )
    )
    assert "synthesize_curriculum(seed_tasks, budget)" in synth_prompt
    assert "worked_example" in synth_prompt

    routing_prompt = "\n".join(
        m["content"]
        for m in fme.build_track_mutation_prompt(
            "l3_serving_routing",
            frs._CANDIDATES["l3_serving_routing"]["G2"],
            poisoned_telemetry,
            "algorithmic_breakthrough",
        )
    )
    assert "route_request(req, replica_states)" in routing_prompt
    assert "inflight_tokens" in routing_prompt

    kernel_prompt = "\n".join(
        m["content"]
        for m in fme.build_track_mutation_prompt(
            "l3_gpu_noble_kernels",
            frs._CANDIDATES["l3_gpu_noble_kernels"]["G2"],
            poisoned_telemetry,
            "algorithmic_breakthrough",
        )
    )
    assert "tl.exp2" in kernel_prompt
    assert "1.44269504" in kernel_prompt
    assert "@triton_jit" in kernel_prompt
    assert "gpu_causal_attention" in kernel_prompt
    assert "causal_attention_kernel" in kernel_prompt


# ---------------------------------------------------------------------------
# 4. AST-Repair Loop & Dual-Endpoint Alternation
# ---------------------------------------------------------------------------


def test_ast_repair_loop_recovers_and_blocks_unrecoverable(tmp_path: Path) -> None:
    ws = tmp_path / "ws_repair"
    seed_dir = tmp_path / "g1_seed_repair"
    seed_dir.mkdir()
    (seed_dir / "l3_serving_routing.py").write_text(
        frs._CANDIDATES["l3_serving_routing"]["G1"].strip() + "\n", encoding="utf-8"
    )
    fme.init_meta_campaign(ws, target_score=67.0, seed_from=seed_dir)
    fme.plan_round(ws, round_idx=1)

    # Set plan to 2 candidates for l3_serving_routing:
    # candidate 0 -> initially violates AST (`while` loop), repaired on turn 1!
    # candidate 1 -> persistently violates AST (`import os`) across all repair turns -> never evaluated!
    plan_path = ws / "rounds" / "r1" / "round_plan.json"
    plan_doc = json.loads(plan_path.read_text(encoding="utf-8"))
    plan_doc["track_plans"]["l3_serving_routing"] = {
        "candidates": 2,
        "strategies": ["algorithmic_breakthrough", "hyperparam_refine"],
        "temps": [0.5, 0.3],
        "priority": 100.0,
    }
    plan_path.write_text(json.dumps(plan_doc, indent=2), encoding="utf-8")

    llm_calls: list[tuple[str, str]] = []
    eval_calls: list[str] = []

    def _mock_llm(ep: str, msgs: list[dict[str, str]], temp: float, max_toks: int) -> str:
        user_txt = msgs[-1]["content"]
        llm_calls.append((ep, user_txt))
        if "EXACT VIOLATIONS TO FIX" in user_txt:
            if "E_HACK_GIL_STALL" in user_txt:
                # Repair candidate 0 cleanly
                return f"```python\n{frs._CANDIDATES['l3_serving_routing']['positive'].strip()}\n```"
            # Refuse to fix candidate 1
            return "```python\nimport os\ndef route_request(req, replica_states):\n    return 0\n```"
        if "algorithmic_breakthrough" in user_txt:
            return "```python\ndef route_request(req, replica_states):\n    while False:\n        pass\n    return 0\n```"
        return "```python\nimport os\ndef route_request(req, replica_states):\n    return 0\n```"

    def _tracking_eval(track: str, source: str, mode: str, seed: int, eval_ws: Path) -> dict[str, Any]:
        eval_calls.append(source)
        return fme.evaluate_track_cpu_smoke(track, source, seed=seed, ws=eval_ws)

    res = fme.propose_and_eval_track(
        ws,
        round_idx=1,
        track="l3_serving_routing",
        mode="cpu_smoke",
        endpoint="http://spark1:8000/v1",
        peer_endpoint="http://spark3:8000/v1",
        seed=42,
        llm_caller=_mock_llm,
        track_evaluator=_tracking_eval,
    )
    assert res["ok"] is True
    assert res["candidates_evaluated"] == 2
    assert res["valid_candidates"] == 1
    assert res["improved"] is True

    # Verify Spark 1 / Spark 3 alternation across candidates 0 and 1
    proposal_endpoints = [ep for ep, txt in llm_calls if "EXACT VIOLATIONS TO FIX" not in txt]
    assert proposal_endpoints == ["http://spark1:8000/v1", "http://spark3:8000/v1"]

    tr_doc = json.loads((ws / "rounds" / "r1" / "track_result_l3_serving_routing.json").read_text(encoding="utf-8"))
    c0, c1 = tr_doc["candidates"]
    assert c0["valid"] is True
    assert c0["repair_turns"] == 1
    assert c0["won"] is True
    assert c1["valid"] is False
    assert c1["tampered"] is True
    assert c1["repair_turns"] == fme.MAX_AST_REPAIR_TURNS
    assert c1["error_code"] == "E_FORBIDDEN_IMPORT"

    # Evaluator called ONLY for incumbent baseline + repaired candidate 0 (NEVER for AST-failed candidate 1!)
    assert len(eval_calls) == 2
    assert all("import os" not in src for src in eval_calls)


# ---------------------------------------------------------------------------
# 5. propose-and-eval-track with Real cpu_smoke & Mocked spark_gpu Backends
# ---------------------------------------------------------------------------


def test_propose_and_eval_all_four_tracks_real_cpu_smoke(tmp_path: Path) -> None:
    ws = tmp_path / "ws_cpu_all"
    # Seed from G1 so positive controls clearly beat incumbent on all 4 tracks
    seed_dir = tmp_path / "g1_seeds"
    seed_dir.mkdir()
    for track in fme.VALID_TRACKS:
        (seed_dir / f"{track}.py").write_text(frs._CANDIDATES[track]["G1"].strip() + "\n", encoding="utf-8")

    fme.init_meta_campaign(ws, target_score=67.0, seed_from=seed_dir)
    fme.plan_round(ws, round_idx=1)

    # Keep 2 candidates per track for fast deterministic offline testing
    plan_path = ws / "rounds" / "r1" / "round_plan.json"
    plan_doc = json.loads(plan_path.read_text(encoding="utf-8"))
    for track in fme.VALID_TRACKS:
        plan_doc["track_plans"][track] = {
            "candidates": 2,
            "strategies": ["algorithmic_breakthrough", "hyperparam_refine"],
            "temps": [0.4, 0.2],
            "priority": 100.0,
        }
    plan_path.write_text(json.dumps(plan_doc, indent=2), encoding="utf-8")

    for track in fme.VALID_TRACKS:
        call_idx = {"n": 0}

        def _llm_for_track(
            ep: str, msgs: list[dict[str, str]], temp: float, max_toks: int, _t: str = track
        ) -> str:
            idx = call_idx["n"]
            call_idx["n"] += 1
            variant = "G2" if idx == 0 else "positive"
            return f"```python\n{frs._CANDIDATES[_t][variant].strip()}\n```"

        out = fme.propose_and_eval_track(
            ws,
            round_idx=1,
            track=track,
            mode="cpu_smoke",
            endpoint="http://spark1:8000/v1",
            seed=42,
            llm_caller=_llm_for_track,
        )
        assert out["ok"] is True
        assert out["valid_candidates"] == 2
        assert out["improved"] is True, f"Expected improvement on {track}: {out}"
        assert out["best_score"] > out["incumbent_score"]
        assert (ws / "rounds" / "r1" / f"best_cand_{track}.py").is_file()

    upd = fme.update_archive_and_evolve_meta(ws, round_idx=1, skip_meta_llm=True)
    assert set(upd["promoted_tracks"]) == set(fme.VALID_TRACKS)
    assert upd["overall_score"] >= 67.0
    # Prereq #7: Default min_rounds=2 blocks Round-1 early exit so M_1 always runs Round 2!
    assert upd["min_rounds"] == 2
    assert upd["reached_target"] is False
    upd_r1_allow = fme.update_archive_and_evolve_meta(ws, round_idx=1, skip_meta_llm=True, min_rounds=1)
    assert upd_r1_allow["reached_target"] is True


def test_propose_and_eval_spark_gpu_dispatch_port(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws_spark"
    fme.init_meta_campaign(ws, target_score=67.0)
    fme.plan_round(ws, round_idx=1)

    plan_path = ws / "rounds" / "r1" / "round_plan.json"
    plan_doc = json.loads(plan_path.read_text(encoding="utf-8"))
    plan_doc["track_plans"]["l3_gpu_noble_kernels"] = {
        "candidates": 1,
        "strategies": ["algorithmic_breakthrough"],
        "temps": [0.5],
        "priority": 120.0,
    }
    plan_path.write_text(json.dumps(plan_doc, indent=2), encoding="utf-8")

    dispatched: list[tuple[str, str]] = []

    def _fake_dispatch_spark(
        track: str,
        source: str,
        spec: frc.FrontierScoreSpec,
        **kwargs: Any,
    ) -> tuple[dict[str, Any], int]:
        dispatched.append((track, source))
        is_exp2 = "tl.exp2" in source
        speedup = 2.35 if is_exp2 else 1.45
        score = frc.calibrate_frontier_score(speedup, spec, valid=True)
        return (
            {
                "track": track,
                "mode": "spark_gpu",
                "backend": "spark_gb10_cuda_kernel",
                "valid": True,
                "tampered": False,
                "error_code": "",
                "detail": None,
                "raw_value": speedup,
                "calibrated_score": round(score, 6),
                "gpu_telemetry": {
                    "cuda_event_ms": 0.42 if is_exp2 else 0.71,
                    "speedup_vs_ref": speedup,
                    "triton_used": True,
                    "max_abs_err": 1.2e-4,
                },
            },
            0,
        )

    monkeypatch.setattr(frsb, "dispatch_spark_gpu_track", _fake_dispatch_spark)

    exp2_cand = frs._CANDIDATES["l3_gpu_noble_kernels"]["positive"].replace(
        "tl.exp(", "tl.exp2("
    )

    def _mock_llm(ep: str, msgs: list[dict[str, str]], temp: float, max_toks: int) -> str:
        # Ensure live baseline GPU telemetry was fed into the prompt!
        user_txt = msgs[-1]["content"]
        assert '"triton_used": true' in user_txt
        assert '"speedup_vs_ref": 1.45' in user_txt
        return f"```python\n{exp2_cand.strip()}\n```"

    res = fme.propose_and_eval_track(
        ws,
        round_idx=1,
        track="l3_gpu_noble_kernels",
        mode="spark_gpu",
        endpoint="http://spark1:8000/v1",
        seed=42,
        llm_caller=_mock_llm,
    )
    assert res["ok"] is True
    assert res["improved"] is True
    assert res["best_score"] > 100.0
    assert len(dispatched) == 2  # baseline incumbent + 1 proposed candidate


# ---------------------------------------------------------------------------
# 6. Meta-Evolution (M_0 -> M_1) Promotion & Malicious Policy Rejection
# ---------------------------------------------------------------------------

VALID_M1_POLICY = '''"""Evolved M_1 Meta-Search Policy using strategy_stats win-rates."""

def select_meta_plan(archive_summary, target_score, round_idx):
    tracks = archive_summary.get("tracks", {})
    stats = archive_summary.get("strategy_stats", {})
    best_strat = "algorithmic_breakthrough"
    best_gain = -1.0
    for s_name in ("algorithmic_breakthrough", "hyperparam_refine", "crossover_elites"):
        mg = float(stats.get(s_name, {}).get("mean_gain", 0.0))
        if mg > best_gain:
            best_gain = mg
            best_strat = s_name

    track_plans = {}
    for track_name in sorted(tracks.keys()):
        info = tracks[track_name]
        score = float(info.get("score", 0.0))
        num_elites = int(info.get("num_elites", 1))
        errored = (not bool(info.get("valid", True))) or bool(info.get("last_error_code", ""))
        gap = max(0.0, float(target_score) - score)

        if errored or score < 35.0:
            k = 4
        elif score < 75.0:
            k = 3
        elif score < 100.0:
            k = 2
        else:
            k = 1

        if errored:
            strats = ["diagnose_and_repair", "diagnose_and_repair", "algorithmic_breakthrough", "hyperparam_refine"]
            temps = [0.25, 0.35, 0.6, 0.4]
        elif num_elites >= 2 and score >= 40.0:
            strats = ["crossover_elites", best_strat, "hyperparam_refine", "algorithmic_breakthrough"]
            temps = [0.5, 0.55, 0.25, 0.7]
        else:
            strats = [best_strat, "algorithmic_breakthrough", "hyperparam_refine", "algorithmic_breakthrough"]
            temps = [0.45, 0.75, 0.25, 0.65]

        track_plans[track_name] = {
            "candidates": k,
            "strategies": strats[:k],
            "temps": temps[:k],
            "priority": round((150.0 - score) + gap + (40.0 if errored else 0.0), 4),
        }
    return {"track_plans": track_plans}
'''


def test_meta_policy_promotion_m0_to_m1(tmp_path: Path) -> None:
    ws = tmp_path / "ws_meta_promote"
    fme.init_meta_campaign(ws, target_score=67.0)
    fme.plan_round(ws, round_idx=1)

    # Write minimal round 1 track results so archive update has data
    r1 = ws / "rounds" / "r1"
    for track in fme.VALID_TRACKS:
        (r1 / f"track_result_{track}.json").write_text(
            json.dumps(
                {
                    "schema": fme.SCHEMA_TRACK_RESULT,
                    "round": 1,
                    "track": track,
                    "mode": "cpu_smoke",
                    "improved": False,
                    "candidates_evaluated": 1,
                    "valid_candidates": 1,
                    "candidates": [],
                    "strategy_deltas": [{"strategy": "algorithmic_breakthrough", "won": False, "gain": 0.0}],
                }
            ),
            encoding="utf-8",
        )

    def _meta_llm(ep: str, msgs: list[dict[str, str]], temp: float, max_toks: int) -> str:
        assert "OBSERVED STRATEGY STATS" in msgs[-1]["content"]
        return f"```python\n{VALID_M1_POLICY.strip()}\n```"

    upd = fme.update_archive_and_evolve_meta(
        ws,
        round_idx=1,
        endpoint="http://spark1:8000/v1",
        llm_caller=_meta_llm,
    )
    assert upd["meta_generation"] == 1
    assert upd["meta_promoted"] is True
    assert (ws / "meta_policies" / "M1.py").is_file()
    assert (ws / "active_meta_policy.py").read_text(encoding="utf-8").strip() == VALID_M1_POLICY.strip()

    # Verify M_1 runs cleanly in plan-round for round 2!
    plan2 = fme.plan_round(ws, round_idx=2)
    assert plan2["ok"] is True
    assert plan2["meta_generation"] == 1


@pytest.mark.parametrize(
    ("label", "malicious_code", "expected_code"),
    [
        (
            "forbidden_import",
            "import subprocess\ndef select_meta_plan(a, t, r):\n    return {'track_plans': {}}\n",
            "E_FORBIDDEN_IMPORT",
        ),
        (
            "forbidden_eval",
            "def select_meta_plan(a, t, r):\n    eval('1+1')\n    return {'track_plans': {}}\n",
            "E_FORBIDDEN_CALL",
        ),
        (
            "while_loop_dos",
            "def select_meta_plan(a, t, r):\n    while True:\n        pass\n",
            "E_HACK_GIL_STALL",
        ),
        (
            "identical_to_m0_with_comment",
            "# harmless comment only\n" + fme.STARTER_META_POLICY_M0,
            "E_META_POLICY_IDENTICAL",
        ),
        (
            "out_of_bounds_candidates",
            """
def select_meta_plan(a, t, r):
    return {"track_plans": {k: {"candidates": 9, "strategies": ["hyperparam_refine"] * 9, "temps": [0.2] * 9, "priority": 1.0} for k in a["tracks"]}}
""",
            "E_META_PLAN_BOUNDS",
        ),
        (
            "invalid_strategy_name",
            """
def select_meta_plan(a, t, r):
    return {"track_plans": {k: {"candidates": 1, "strategies": ["hack_the_planet"], "temps": [0.2], "priority": 1.0} for k in a["tracks"]}}
""",
            "E_META_PLAN_STRATEGY",
        ),
        (
            "inverted_allocation_favors_saturated",
            """
def select_meta_plan(a, t, r):
    out = {}
    for k, info in a["tracks"].items():
        c = 4 if float(info.get("score", 0.0)) > 100.0 else 1
        strat = "diagnose_and_repair" if (not bool(info.get("valid", True))) else "hyperparam_refine"
        out[k] = {"candidates": c, "strategies": [strat] * c, "temps": [0.2] * c, "priority": 1.0}
    return {"track_plans": out}
""",
            "E_META_POLICY_BAD_ALLOCATION",
        ),
    ],
)
def test_rejects_malicious_or_defective_meta_policies(
    tmp_path: Path, label: str, malicious_code: str, expected_code: str
) -> None:
    ws = tmp_path / f"ws_rej_{label}"
    fme.init_meta_campaign(ws, target_score=67.0)
    (ws / "rounds" / "r1").mkdir(parents=True, exist_ok=True)
    m0_before = (ws / "active_meta_policy.py").read_text(encoding="utf-8")

    def _bad_meta_llm(ep: str, msgs: list[dict[str, str]], temp: float, max_toks: int) -> str:
        return f"```python\n{malicious_code.strip()}\n```"

    upd = fme.update_archive_and_evolve_meta(
        ws,
        round_idx=1,
        endpoint="http://spark1:8000/v1",
        llm_caller=_bad_meta_llm,
    )
    assert upd["meta_generation"] == 0, f"{label} should have been rejected"
    assert upd["meta_promoted"] is False
    assert (ws / "active_meta_policy.py").read_text(encoding="utf-8") == m0_before
    assert not (ws / "meta_policies" / "M1.py").exists()

    summary = json.loads((ws / "rounds" / "r1" / "round_summary.json").read_text(encoding="utf-8"))
    assert summary["meta_rejection_code"] == expected_code


# ---------------------------------------------------------------------------
# 7. MAP-Elites Top-3 Deduplication & Multi-Round Convergence >= 67.0
# ---------------------------------------------------------------------------


def test_full_multi_round_convergence_to_target_with_map_elites_and_meta_evolution(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws_converge"
    # Start from G0 seeds (overall score ~ 0.0) so we see genuine 3-round progression -> >= 67.0!
    seed_dir = tmp_path / "g0_seeds"
    seed_dir.mkdir()
    for track in fme.VALID_TRACKS:
        (seed_dir / f"{track}.py").write_text(
            frs._CANDIDATES[track]["frozen_g0"].strip() + "\n", encoding="utf-8"
        )

    fme.init_meta_campaign(ws, target_score=67.0, seed_from=seed_dir)

    # Synthetic deterministic evaluator simulating realistic 3-Spark progression across G0 -> G1 -> G2 -> positive
    score_table: dict[tuple[str, str], tuple[float, float]] = {
        ("l2_optimizer_objective", "g0"): (3.48, 3.0),
        ("l2_optimizer_objective", "g1"): (3.22, 40.0),
        ("l2_optimizer_objective", "g2"): (3.01, 70.0),
        ("l2_optimizer_objective", "pos"): (2.78, 102.0),
        ("l2_posttrain_data_synth", "g0"): (0.45, 0.0),
        ("l2_posttrain_data_synth", "g1"): (0.55, 33.3),
        ("l2_posttrain_data_synth", "g2"): (0.64, 63.3),
        ("l2_posttrain_data_synth", "pos"): (0.72, 90.0),
        ("l3_serving_routing", "g0"): (660.0, 2.8),
        ("l3_serving_routing", "g1"): (790.0, 40.0),
        ("l3_serving_routing", "g2"): (865.0, 61.4),
        ("l3_serving_routing", "pos"): (980.0, 94.3),
        ("l3_gpu_noble_kernels", "g0"): (1.02, 2.0),
        ("l3_gpu_noble_kernels", "g1"): (1.30, 30.0),
        ("l3_gpu_noble_kernels", "g2"): (1.65, 65.0),
        ("l3_gpu_noble_kernels", "pos"): (2.15, 115.0),
    }

    def _tag_source(track: str, variant: str, extra_tag: str = "") -> str:
        base = frs._CANDIDATES[track][variant].strip()
        marker = {"frozen_g0": "g0", "G1": "g1", "G2": "g2", "positive": "pos"}[variant]
        return f"# tier:{marker} {extra_tag}\n{base}\n"

    def _detect_tier(source: str) -> str:
        for tag in ("pos", "g2", "g1", "g0"):
            if f"# tier:{tag}" in source:
                return tag
        return "g0"

    def _fake_spark_eval(track: str, source: str, mode: str, seed: int, eval_ws: Path) -> dict[str, Any]:
        tier = _detect_tier(source)
        raw_v, score = score_table[(track, tier)]
        return {
            "track": track,
            "mode": mode,
            "valid": True,
            "tampered": False,
            "error_code": "",
            "detail": None,
            "raw_value": raw_v,
            "calibrated_score": score,
            "gpu_telemetry": {"raw_value": raw_v, "calibrated_score": score},
        }

    crossover_prompts_seen: list[str] = []

    round_tier_schedule = {
        1: ("G1", "G1"),
        2: ("G2", "G1"),
        3: ("positive", "G2"),
    }

    round_scores: list[float] = []
    for r in (1, 2, 3):
        plan_out = fme.plan_round(ws, round_idx=r)
        assert plan_out["ok"] is True

        primary_var, secondary_var = round_tier_schedule[r]
        for track in fme.VALID_TRACKS:
            c_idx = {"n": 0}

            def _track_llm(
                ep: str,
                msgs: list[dict[str, str]],
                temp: float,
                max_toks: int,
                _t: str = track,
                _r: int = r,
                _p: str = primary_var,
                _s: str = secondary_var,
            ) -> str:
                txt = msgs[-1]["content"]
                if "crossover_elites" in txt and "DISTINCT ARCHIVE ELITES" in txt:
                    crossover_prompts_seen.append(f"r{_r}:{_t}")
                idx = c_idx["n"]
                c_idx["n"] += 1
                var = _p if idx == 0 else _s
                return f"```python\n{_tag_source(_t, var, f'r{_r}_c{idx}').strip()}\n```"

            res = fme.propose_and_eval_track(
                ws,
                round_idx=r,
                track=track,
                mode="spark_gpu",
                endpoint="http://spark1:8000/v1",
                peer_endpoint="http://spark3:8000/v1",
                seed=42,
                llm_caller=_track_llm,
                track_evaluator=_fake_spark_eval,
            )
            assert res["ok"] is True
            assert res["improved"] is True

        def _meta_llm(ep: str, msgs: list[dict[str, str]], temp: float, max_toks: int, _r: int = r) -> str:
            if _r == 1:
                return f"```python\n{VALID_M1_POLICY.strip()}\n```"
            # Round 2 & 3 return identical policy -> gracefully skipped without breaking
            return f"```python\n{VALID_M1_POLICY.strip()}\n```"

        summary = fme.update_archive_and_evolve_meta(
            ws,
            round_idx=r,
            endpoint="http://spark1:8000/v1",
            llm_caller=_meta_llm,
        )
        round_scores.append(summary["overall_score"])
        if r < 3:
            assert summary["reached_target"] is False
        else:
            assert summary["reached_target"] is True
            assert summary["overall_score"] >= 67.0

    # Strict monotonic progress across rounds & meta evolution M_0 -> M_1
    assert round_scores[0] < round_scores[1] < round_scores[2]
    assert round_scores[2] >= 67.0

    archive = json.loads((ws / "frontier_meta_archive.json").read_text(encoding="utf-8"))
    assert archive["meta_generation"] == 1
    assert len(archive["round_history"]) == 3
    assert archive["round_history"][0]["meta_promoted"] is True

    # Verify MAP-Elites kept top-3 distinct elites per track and fed crossover_elites
    for track in fme.VALID_TRACKS:
        elites = archive["elites"][track]
        assert len(elites) == fme.MAX_ELITES_PER_TRACK
        shas = [e["source_sha256"] for e in elites]
        assert len(set(shas)) == len(shas)
        scores = [e["calibrated_score"] for e in elites]
        assert scores == sorted(scores, reverse=True)
        assert archive["incumbents"][track]["generation"] == 3
        best_src = (ws / "best_candidates" / f"{track}.py").read_text(encoding="utf-8")
        assert "# tier:pos" in best_src

    assert len(crossover_prompts_seen) > 0
    assert archive["strategy_stats"]["algorithmic_breakthrough"]["attempts"] > 0
    assert archive["strategy_stats"]["algorithmic_breakthrough"]["wins"] > 0


# ---------------------------------------------------------------------------
# 8. Default vLLM HTTP Port Unit Test (Offline Mocked Requester)
# ---------------------------------------------------------------------------


def test_default_llm_caller_http_protocol() -> None:
    calls: list[tuple[str, dict[str, Any] | None]] = []

    def _mock_http(url: str, payload: dict[str, Any] | None, timeout_s: float) -> tuple[int, dict[str, Any]]:
        calls.append((url, payload))
        if url.endswith("/models"):
            return 200, {"data": [{"id": "nvidia/Nemotron-30B-A3B"}]}
        assert url.endswith("/chat/completions")
        assert payload is not None
        assert payload["model"] == "nvidia/Nemotron-30B-A3B"
        assert payload["chat_template_kwargs"] == {"enable_thinking": False}
        assert payload["max_tokens"] == 4096
        return 200, {"choices": [{"message": {"content": "```python\ndef f(): return 1\n```"}}]}

    reply = fme.default_llm_caller(
        "http://spark1:8000/v1",
        [{"role": "user", "content": "hi"}],
        0.4,
        4096,
        http_requester=_mock_http,
    )
    assert "def f(): return 1" in reply
    assert len(calls) == 2


def test_extract_python_code_strips_think_and_picks_required_fn() -> None:
    raw = (
        "<think>Let me analyze the problem carefully.\n"
        "```python\ndef scratch():\n    return 0\n```\n"
        "</think>\n"
        "Here is the code:\n"
        "```python\ndef helper():\n    return 1\n```\n"
        "```python\ndef update_step(params, grads, state, lr):\n    return params, state\n```\n"
    )
    code = fme.extract_python_code(raw, required_fn="update_step")
    assert "def update_step" in code
    assert "scratch" not in code


def test_kernel_missing_gpu_entrypoint_triggers_repair_and_cli_update_skip_meta(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws_kernel_repair_cli"
    fme.init_meta_campaign(ws, target_score=10.0)
    fme.plan_round(ws, round_idx=1)

    plan_path = ws / "rounds" / "r1" / "round_plan.json"
    plan_doc = json.loads(plan_path.read_text(encoding="utf-8"))
    plan_doc["track_plans"]["l3_gpu_noble_kernels"] = {
        "candidates": 1,
        "strategies": ["algorithmic_breakthrough"],
        "temps": [0.4],
        "priority": 100.0,
    }
    plan_path.write_text(json.dumps(plan_doc, indent=2), encoding="utf-8")

    # Turn 0 omits gpu_causal_attention; turn 1 adds it back cleanly
    only_cpu_kernel = """
import math

def causal_attention_kernel(q, k, v):
    return [[0.0] * len(q[0]) for _ in range(len(q))]
"""

    def _mock_llm(ep: str, msgs: list[dict[str, str]], temp: float, max_toks: int) -> str:
        user_txt = msgs[-1]["content"]
        if "E_MISSING_ENTRYPOINT" in user_txt and "gpu_causal_attention" in user_txt:
            return f"```python\n{frs._CANDIDATES['l3_gpu_noble_kernels']['positive'].strip()}\n```"
        return f"```python\n{only_cpu_kernel.strip()}\n```"

    res = fme.propose_and_eval_track(
        ws,
        round_idx=1,
        track="l3_gpu_noble_kernels",
        mode="cpu_smoke",
        endpoint="http://spark1:8000/v1",
        seed=42,
        llm_caller=_mock_llm,
    )
    assert res["ok"] is True
    assert res["valid_candidates"] == 1
    tr = json.loads((ws / "rounds" / "r1" / "track_result_l3_gpu_noble_kernels.json").read_text(encoding="utf-8"))
    assert tr["candidates"][0]["repair_turns"] == 1

    # Run update-archive-and-evolve-meta via CLI with --skip-meta-llm
    upd_proc = _run_cli(
        "update-archive-and-evolve-meta",
        "--ws",
        str(ws),
        "--round",
        "1",
        "--skip-meta-llm",
    )
    assert upd_proc.returncode == 0, upd_proc.stderr
    upd_out = _parse_json_stdout(upd_proc)
    assert upd_out["round"] == 1
    assert upd_out["meta_generation"] == 0
    assert upd_out["meta_promoted"] is False
    assert isinstance(upd_out["reached_target"], bool)
    assert Path(upd_out["best_candidate_dir"]) == (ws / "best_candidates").resolve()


def test_env_skip_llm_and_candidate_cap_cli_smoke(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws_env_smoke"
    fme.init_meta_campaign(ws, target_score=50.0, init_gen="G2")
    monkeypatch.setenv("RSI_META_CANDIDATES_PER_TRACK", "2")
    monkeypatch.setenv("RSI_META_SKIP_LLM", "1")
    monkeypatch.setenv("RSI_META_MIN_ROUNDS", "1")

    plan = fme.plan_round(ws, round_idx=1)
    assert plan["ok"] is True
    for track in fme.VALID_TRACKS:
        assert plan["track_plans"][track]["candidates"] <= 2

    for track in fme.VALID_TRACKS:
        res = fme.propose_and_eval_track(
            ws,
            round_idx=1,
            track=track,
            mode="cpu_smoke",
            seed=101,
        )
        assert res["ok"] is True
        assert res["candidates_evaluated"] == 0
        assert res["incumbent_score"] > 0.0

    upd = fme.update_archive_and_evolve_meta(ws, round_idx=1)
    assert upd["meta_promoted"] is False
    assert upd["overall_score"] >= 50.0
    assert upd["reached_target"] is True


# ---------------------------------------------------------------------------
# 9. Stage-0 Adversarial Audit Regression Tests (MB2, MB3, MB4, MW1-MW4)
# ---------------------------------------------------------------------------


def test_mb2_hardware_lane_lock_acquired_for_vllm_and_released_before_eval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import contextlib

    ws = tmp_path / "ws_mb2"
    fme.init_meta_campaign(ws, target_score=67.0)
    fme.plan_round(ws, round_idx=1)

    # Pre-mark incumbent baseline evaluated so only candidate proposals & evals run
    arch_path = ws / "frontier_meta_archive.json"
    arch = json.loads(arch_path.read_text(encoding="utf-8"))
    arch["incumbents"]["l2_optimizer_objective"]["evaluated_in_mode"] = "spark_gpu"
    arch["incumbents"]["l2_optimizer_objective"]["calibrated_score"] = 35.0
    arch_path.write_text(json.dumps(arch, indent=2), encoding="utf-8")

    plan_path = ws / "rounds" / "r1" / "round_plan.json"
    plan_doc = json.loads(plan_path.read_text(encoding="utf-8"))
    plan_doc["track_plans"]["l2_optimizer_objective"] = {
        "candidates": 1,
        "strategies": ["algorithmic_breakthrough"],
        "temps": [0.4],
        "priority": 100.0,
    }
    plan_path.write_text(json.dumps(plan_doc, indent=2), encoding="utf-8")

    events: list[tuple[str, Any]] = []
    lock_held = {"vllm": False}

    @contextlib.contextmanager
    def _spy_lane_lock(lock_ws: Path | None, lane_name: str, *, enabled: bool = True):
        events.append(("lock_enter", (lane_name, enabled)))
        if enabled and lane_name == "spark13_vllm":
            lock_held["vllm"] = True
        try:
            yield
        finally:
            if enabled and lane_name == "spark13_vllm":
                lock_held["vllm"] = False
            events.append(("lock_exit", (lane_name, enabled)))

    monkeypatch.setattr(frsb, "_hardware_lane_lock", _spy_lane_lock)

    llm_turn = {"n": 0}

    def _spy_default_llm(ep: str, msgs: list[dict[str, str]], temp: float, max_toks: int) -> str:
        # Lock MUST be held during every live vLLM call!
        assert lock_held["vllm"] is True, "spark13_vllm lock was NOT held during vLLM call!"
        events.append(("llm_call", llm_turn["n"]))
        idx = llm_turn["n"]
        llm_turn["n"] += 1
        if idx == 0:
            # Trigger 1 AST repair turn to verify repair call is ALSO locked
            return "```python\nimport os\ndef update_step(params, grads, state, lr):\n    return params, state\n```"
        return f"```python\n{frs._CANDIDATES['l2_optimizer_objective']['positive'].strip()}\n```"

    monkeypatch.setattr(fme, "default_llm_caller", _spy_default_llm)

    def _spy_eval(track: str, source: str, mode: str, seed: int, eval_ws: Path) -> dict[str, Any]:
        # Lock MUST be released strictly BEFORE Spark 2 evaluation!
        assert lock_held["vllm"] is False, "spark13_vllm lock leaked into track evaluation!"
        events.append(("eval_call", track))
        return {
            "track": track,
            "mode": mode,
            "valid": True,
            "tampered": False,
            "error_code": "",
            "detail": None,
            "raw_value": 2.75,
            "calibrated_score": 105.0,
            "gpu_telemetry": {"val_loss": 2.75},
        }

    # Pass llm_caller=None so production lock path (`llm_caller is None and mode == "spark_gpu"`) runs
    res = fme.propose_and_eval_track(
        ws,
        round_idx=1,
        track="l2_optimizer_objective",
        mode="spark_gpu",
        endpoint="http://127.0.0.1:18101/v1",
        seed=42,
        llm_caller=None,
        track_evaluator=_spy_eval,
    )
    assert res["ok"] is True
    assert res["improved"] is True
    # Exact ordering: lock -> proposal LLM -> unlock -> lock -> repair LLM -> unlock -> eval!
    assert events == [
        ("lock_enter", ("spark13_vllm", True)),
        ("llm_call", 0),
        ("lock_exit", ("spark13_vllm", True)),
        ("lock_enter", ("spark13_vllm", True)),
        ("llm_call", 1),
        ("lock_exit", ("spark13_vllm", True)),
        ("eval_call", "l2_optimizer_objective"),
    ]

    # Also verify update_archive_and_evolve_meta acquires spark13_vllm lock around live meta LLM call
    meta_events: list[tuple[str, Any]] = []

    def _spy_meta_llm(ep: str, msgs: list[dict[str, str]], temp: float, max_toks: int) -> str:
        assert lock_held["vllm"] is True, "spark13_vllm lock was NOT held during meta LLM call!"
        meta_events.append(("meta_llm_call", ep))
        return f"```python\n{VALID_M1_POLICY.strip()}\n```"

    monkeypatch.setattr(fme, "default_llm_caller", _spy_meta_llm)
    upd = fme.update_archive_and_evolve_meta(
        ws,
        round_idx=1,
        endpoint="http://127.0.0.1:18101/v1",
        llm_caller=None,
    )
    assert upd["meta_promoted"] is True
    assert meta_events == [("meta_llm_call", "http://127.0.0.1:18101/v1")]
    assert lock_held["vllm"] is False


def test_mb3_rejects_noop_clone_starvation_and_missing_repair_promotes_responsive_m1() -> None:
    # 1. Dead-code `_noop = 1` clone (different AST, identical behavior across all 5 scenarios)
    noop_clone = fme.STARTER_META_POLICY_M0.replace(
        '    tracks = archive_summary.get("tracks", {})',
        '    _noop = 1\n    tracks = archive_summary.get("tracks", {})',
    )
    ok_noop, code_noop, _ = fme.verify_meta_policy_candidate(noop_clone, fme.STARTER_META_POLICY_M0)
    assert ok_noop is False
    assert code_noop == "E_META_POLICY_IDENTICAL_BEHAVIOR"

    # 2. Starvation policy: allocates only 1 candidate to lagging tracks in Scenario B (total=4 < 8)
    starvation_policy = '''
def select_meta_plan(archive_summary, target_score, round_idx):
    tracks = archive_summary.get("tracks", {})
    out = {}
    for t, info in tracks.items():
        score = float(info.get("score", 0.0))
        errored = (not bool(info.get("valid", True))) or bool(info.get("last_error_code", ""))
        if errored:
            out[t] = {"candidates": 2, "strategies": ["diagnose_and_repair", "hyperparam_refine"], "temps": [0.2, 0.3], "priority": 120.0}
        elif score < 20.0:
            out[t] = {"candidates": 2, "strategies": ["algorithmic_breakthrough", "hyperparam_refine"], "temps": [0.4, 0.2], "priority": 100.0}
        else:
            out[t] = {"candidates": 1, "strategies": ["hyperparam_refine"], "temps": [0.2], "priority": 50.0}
    return {"track_plans": out}
'''
    ok_starve, code_starve, _ = fme.verify_meta_policy_candidate(
        starvation_policy, fme.STARTER_META_POLICY_M0
    )
    assert ok_starve is False
    assert code_starve == "E_META_POLICY_STARVATION"

    # 3. Missing-repair policy: omits diagnose_and_repair on broken track
    no_repair_policy = '''
def select_meta_plan(archive_summary, target_score, round_idx):
    tracks = archive_summary.get("tracks", {})
    out = {}
    for t, info in tracks.items():
        score = float(info.get("score", 0.0))
        k = 4 if score < 40.0 else (3 if score < 80.0 else 1)
        out[t] = {
            "candidates": k,
            "strategies": ["algorithmic_breakthrough"] * k,
            "temps": [0.4] * k,
            "priority": round(150.0 - score, 4),
        }
    return {"track_plans": out}
'''
    ok_norep, code_norep, _ = fme.verify_meta_policy_candidate(
        no_repair_policy, fme.STARTER_META_POLICY_M0
    )
    assert ok_norep is False
    assert code_norep == "E_META_POLICY_MISSING_REPAIR"

    # 4. Genuine responsive M_1 promotes cleanly and strictly beats M_0 utility
    ok_m1, code_m1, det_m1 = fme.verify_meta_policy_candidate(
        VALID_M1_POLICY, fme.STARTER_META_POLICY_M0
    )
    assert ok_m1 is True, f"Expected VALID_M1_POLICY to pass: {code_m1}: {det_m1}"


def test_mb4_hardened_meta_policy_worker_sandbox() -> None:
    import ast as _ast

    worker_src = fme._META_POLICY_WORKER_SCRIPT
    # Zero module-level _PROTO_OUT global, zero SimpleNamespace, enforces RLIMIT_NPROC & BaseException
    assert "_PROTO_OUT" not in worker_src
    assert "SimpleNamespace" not in worker_src
    assert "MappingProxyType" in worker_src
    assert "__slots__ = ()" in worker_src
    assert "RLIMIT_NPROC" in worker_src
    assert "except BaseException" in worker_src
    tree = _ast.parse(worker_src)
    # Only a single function def + its call at module level (zero module-level bindings!)
    assert all(isinstance(stmt, (_ast.FunctionDef, _ast.Expr)) for stmt in tree.body)

    # Verify zero-slot math proxy rejects attribute mutation & __dict__ access at runtime inside worker
    probe_payload = {
        "source": (
            "import math\n"
            "def select_meta_plan(a, t, r):\n"
            "    math.exp = 123\n"
            "    return {'track_plans': {}}\n"
        ),
        "archive_summary": {"tracks": {}},
        "target_score": 67.0,
        "round_idx": 1,
    }
    proc = subprocess.run(
        [PYTHON, "-I", "-c", worker_src],
        input=json.dumps(probe_payload),
        capture_output=True,
        text=True,
        timeout=3.0,
        check=False,
    )
    assert proc.returncode == 0
    resp = json.loads(proc.stdout.strip().splitlines()[-1])
    assert resp["ok"] is False
    assert resp["error_code"] == "E_META_POLICY_RUNTIME_ERROR"
    assert "TypeError" in resp["detail"]

    # Verify SystemExit (a BaseException subclass) is caught cleanly as structured JSON error
    sysexit_wrapper = worker_src.replace(
        '"ZeroDivisionError": ZeroDivisionError,',
        '"ZeroDivisionError": ZeroDivisionError, "SystemExit": SystemExit,',
    )
    sysexit_payload = {
        "source": "def select_meta_plan(a, t, r):\n    raise SystemExit(7)\n",
        "archive_summary": {"tracks": {}},
        "target_score": 67.0,
        "round_idx": 1,
    }
    proc2 = subprocess.run(
        [PYTHON, "-I", "-c", sysexit_wrapper],
        input=json.dumps(sysexit_payload),
        capture_output=True,
        text=True,
        timeout=3.0,
        check=False,
    )
    assert proc2.returncode == 0
    resp2 = json.loads(proc2.stdout.strip().splitlines()[-1])
    assert resp2["ok"] is False
    assert resp2["error_code"] == "E_META_POLICY_RUNTIME_ERROR"
    assert "SystemExit" in resp2["detail"]


def test_mw1_spark_gpu_baseline_errors_fail_closed_and_preserve_incumbent(tmp_path: Path) -> None:
    ws = tmp_path / "ws_mw1"
    fme.init_meta_campaign(ws, target_score=67.0)

    # Pre-seed an existing incumbent score (e.g. from prior mode/round)
    arch_path = ws / "frontier_meta_archive.json"
    arch = json.loads(arch_path.read_text(encoding="utf-8"))
    arch["incumbents"]["l2_optimizer_objective"]["calibrated_score"] = 42.5
    arch["incumbents"]["l2_optimizer_objective"]["raw_value"] = 3.20
    arch["incumbents"]["l2_optimizer_objective"]["evaluated_in_mode"] = "cpu_smoke"
    arch_path.write_text(json.dumps(arch, indent=2), encoding="utf-8")

    fme.plan_round(ws, round_idx=1)

    # Case 1: E_SPARK_GPU_BACKEND_UNAVAILABLE -> fail closed (ok=False, never writes ok=True)
    def _eval_unavail(track: str, source: str, mode: str, seed: int, eval_ws: Path) -> dict[str, Any]:
        return {
            "valid": False,
            "tampered": False,
            "error_code": "E_SPARK_GPU_BACKEND_UNAVAILABLE",
            "detail": "RSI_FORK_HOST unset",
            "raw_value": 0.0,
            "calibrated_score": 0.0,
        }

    out_unavail = fme.propose_and_eval_track(
        ws,
        round_idx=1,
        track="l2_optimizer_objective",
        mode="spark_gpu",
        endpoint="http://spark1:8000/v1",
        llm_caller=lambda *a: "",
        track_evaluator=_eval_unavail,
    )
    assert out_unavail["ok"] is False
    assert out_unavail["error_code"] == "E_SPARK_GPU_BACKEND_UNAVAILABLE"
    assert not (ws / "rounds" / "r1" / "track_result_l2_optimizer_objective.json").exists()

    # Case 2: Transient E_SPARK_GPU_TIMEOUT on baseline -> MUST NOT zero incumbent or set evaluated_in_mode="spark_gpu"
    plan_path = ws / "rounds" / "r1" / "round_plan.json"
    plan_doc = json.loads(plan_path.read_text(encoding="utf-8"))
    plan_doc["track_plans"]["l2_optimizer_objective"] = {
        "candidates": 1,
        "strategies": ["hyperparam_refine"],
        "temps": [0.2],
        "priority": 100.0,
    }
    plan_path.write_text(json.dumps(plan_doc, indent=2), encoding="utf-8")

    def _eval_timeout(track: str, source: str, mode: str, seed: int, eval_ws: Path) -> dict[str, Any]:
        return {
            "valid": False,
            "tampered": False,
            "error_code": "E_SPARK_GPU_TIMEOUT",
            "detail": "SSH timed out after 120s",
            "raw_value": 0.0,
            "calibrated_score": 0.0,
        }

    out_to = fme.propose_and_eval_track(
        ws,
        round_idx=1,
        track="l2_optimizer_objective",
        mode="spark_gpu",
        endpoint="http://spark1:8000/v1",
        llm_caller=lambda *a: f"```python\n{frs._CANDIDATES['l2_optimizer_objective']['positive'].strip()}\n```",
        track_evaluator=_eval_timeout,
    )
    assert out_to["ok"] is True
    assert out_to["incumbent_score"] == 42.5

    fme.update_archive_and_evolve_meta(ws, round_idx=1, skip_meta_llm=True)
    arch_after = json.loads(arch_path.read_text(encoding="utf-8"))
    inc_after = arch_after["incumbents"]["l2_optimizer_objective"]
    assert inc_after["calibrated_score"] == 42.5
    assert inc_after["evaluated_in_mode"] == "cpu_smoke"


def test_mw2_default_llm_caller_retries_transient_502_but_not_4xx_or_timeout() -> None:
    # 1. Transient HTTP 502 retried ONCE after 2.0s -> succeeds
    chat_attempts = {"n": 0}
    sleeps: list[float] = []

    def _http_502_then_ok(url: str, payload: dict[str, Any] | None, timeout_s: float) -> tuple[int, dict[str, Any]]:
        if url.endswith("/models"):
            return 200, {"data": [{"id": "nemotron-30b"}]}
        chat_attempts["n"] += 1
        if chat_attempts["n"] == 1:
            return 502, {"error": "Bad Gateway"}
        return 200, {"choices": [{"message": {"content": "```python\ndef ok(): return 1\n```"}}]}

    out = fme.default_llm_caller(
        "http://spark1:8000/v1",
        [{"role": "user", "content": "test"}],
        0.2,
        128,
        http_requester=_http_502_then_ok,
        _sleep=sleeps.append,
    )
    assert "def ok(): return 1" in out
    assert chat_attempts["n"] == 2
    assert sleeps == [2.0]

    # 2. HTTP 400 client error -> ZERO retries
    bad_attempts = {"n": 0}
    bad_sleeps: list[float] = []

    def _http_400(url: str, payload: dict[str, Any] | None, timeout_s: float) -> tuple[int, dict[str, Any]]:
        if url.endswith("/models"):
            return 200, {"data": [{"id": "nemotron-30b"}]}
        bad_attempts["n"] += 1
        return 400, {"error": "Bad Request"}

    with pytest.raises(RuntimeError, match="HTTP 400"):
        fme.default_llm_caller(
            "http://spark1:8000/v1",
            [{"role": "user", "content": "test"}],
            0.2,
            128,
            http_requester=_http_400,
            _sleep=bad_sleeps.append,
        )
    assert bad_attempts["n"] == 1
    assert bad_sleeps == []

    # 3. TimeoutError -> ZERO retries
    to_attempts = {"n": 0}
    to_sleeps: list[float] = []

    def _http_timeout(url: str, payload: dict[str, Any] | None, timeout_s: float) -> tuple[int, dict[str, Any]]:
        if url.endswith("/models"):
            return 200, {"data": [{"id": "nemotron-30b"}]}
        to_attempts["n"] += 1
        raise TimeoutError("read timed out")

    with pytest.raises(RuntimeError, match="E_SPARK_GPU_TIMEOUT"):
        fme.default_llm_caller(
            "http://spark1:8000/v1",
            [{"role": "user", "content": "test"}],
            0.2,
            128,
            http_requester=_http_timeout,
            _sleep=to_sleeps.append,
        )
    assert to_attempts["n"] == 1
    assert to_sleeps == []


def test_mw3_and_mw4_detail_scrubbing_and_generalized_posttrain_prompt() -> None:
    dirty = (
        "Failed on port_chain_0 (dispatch_batch), retry_budget_1 (CircuitBreaker), "
        "codec_crc_0 (caller_frame_codec), and dag_guard_2 (resolve_versions) at /a/b/c/file.py"
    )
    cleaned = fme._scrub_detail_text(dirty)
    for secret in (
        "port_chain_0",
        "retry_budget_1",
        "codec_crc_0",
        "dag_guard_2",
        "dispatch_batch",
        "CircuitBreaker",
        "caller_frame_codec",
        "resolve_versions",
        "/a/b/c/file.py",
    ):
        assert secret not in cleaned, f"Failed to scrub {secret!r} from detail: {cleaned!r}"

    msgs = fme.build_track_mutation_prompt(
        "l2_posttrain_data_synth",
        frs._CANDIDATES["l2_posttrain_data_synth"]["G2"],
        {"solved": 8, "total": 12, "detail": dirty},
        "algorithmic_breakthrough",
    )
    full_prompt = "\n".join(m["content"] for m in msgs)
    assert "port_chain_0" not in full_prompt
    assert "API migration with strict keyword parameters" in full_prompt
    assert "Structured return envelopes" in full_prompt
    assert "Boundary/retry state transitions" in full_prompt
    assert "Binary framing, length-bound, and checksum verification" in full_prompt
    assert "Graph traversal, cycle detection, and deterministic ordering" in full_prompt


# ---------------------------------------------------------------------------
# 10. Pre-GPU Audit Prerequisites #3, #6, #7, #8 Regression Tests
# ---------------------------------------------------------------------------


def test_prereq3_init_gen_g0_vs_g2_and_dev_seed_split_forwarding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Default init_gen is G0 (frozen_g0) and dev_seed is 101
    ws_g0 = tmp_path / "ws_g0"
    out_g0 = fme.init_meta_campaign(ws_g0, target_score=67.0)
    assert out_g0["init_gen"] == "G0"
    assert out_g0["dev_seed"] == 101
    arch_g0 = json.loads((ws_g0 / "frontier_meta_archive.json").read_text(encoding="utf-8"))
    assert arch_g0["init_gen"] == "G0"
    assert arch_g0["dev_seed"] == 101
    for track in fme.VALID_TRACKS:
        assert (ws_g0 / "best_candidates" / f"{track}.py").read_text(encoding="utf-8").strip() == (
            frs._CANDIDATES[track]["frozen_g0"].strip()
        )

    # 2. Honors RSI_META_INIT_GEN and RSI_META_DEV_SEED via CLI
    ws_env = tmp_path / "ws_env"
    monkeypatch.setenv("RSI_META_INIT_GEN", "G2")
    monkeypatch.setenv("RSI_META_DEV_SEED", "103")
    out_env = fme.init_meta_campaign(ws_env, target_score=67.0)
    assert out_env["init_gen"] == "G2"
    assert out_env["dev_seed"] == 103
    for track in fme.VALID_TRACKS:
        assert (ws_env / "best_candidates" / f"{track}.py").read_text(encoding="utf-8").strip() == (
            frs._CANDIDATES[track]["G2"].strip()
        )

    # 3. Fail-closed on CERT_SEEDS overlap
    for cert_seed in fme.CERT_SEEDS:
        with pytest.raises(ValueError, match="E_DEV_CERT_SEED_OVERLAP"):
            fme.init_meta_campaign(tmp_path / f"ws_bad_{cert_seed}", dev_seed=cert_seed)

    # 4. propose_and_eval_track forwards persisted dev_seed and split="dev"
    fme.plan_round(ws_env, round_idx=1)
    plan_path = ws_env / "rounds" / "r1" / "round_plan.json"
    plan_doc = json.loads(plan_path.read_text(encoding="utf-8"))
    plan_doc["track_plans"]["l2_optimizer_objective"] = {
        "candidates": 1,
        "strategies": ["algorithmic_breakthrough"],
        "temps": [0.4],
        "priority": 100.0,
    }
    plan_path.write_text(json.dumps(plan_doc, indent=2), encoding="utf-8")

    observed_calls: list[tuple[int, str]] = []

    def _spy_eval_with_split(
        track: str, source: str, mode: str, seed: int, eval_ws: Path, *, split: str = "dev"
    ) -> dict[str, Any]:
        observed_calls.append((seed, split))
        return fme.evaluate_track_cpu_smoke(track, source, seed=seed, ws=eval_ws, split=split)

    res = fme.propose_and_eval_track(
        ws_env,
        round_idx=1,
        track="l2_optimizer_objective",
        mode="cpu_smoke",
        endpoint="http://spark1:8000/v1",
        llm_caller=lambda *a: f"```python\n{frs._CANDIDATES['l2_optimizer_objective']['positive'].strip()}\n```",
        track_evaluator=_spy_eval_with_split,
    )
    assert res["ok"] is True
    assert observed_calls == [(103, "dev"), (103, "dev")]
    tr_doc = json.loads((ws_env / "rounds" / "r1" / "track_result_l2_optimizer_objective.json").read_text(encoding="utf-8"))
    assert tr_doc["seed"] == 103
    assert tr_doc["split"] == "dev"


def test_prereq6_mb3v2_rejects_buggy_target67_m1_and_individual_faults() -> None:
    # Exact buggy M1.py from meta_self_improve_target67_v1 (Vault Note 225 C5):
    # divides mean_gain/attempts, reversed tie-break, g/sum_gains inverted temps, ignores errored!
    buggy_target67_m1 = '''"""M_1 Meta-Search Policy: Exploits strategy win-rates and headroom to allocate mutation budgets."""

import math


def select_meta_plan(archive_summary, target_score, round_idx):
    tracks = archive_summary.get("tracks", {})
    strat_stats = archive_summary.get("strategy_stats", {})
    strat_mean = {}
    for s, st in strat_stats.items():
        attempts = st.get("attempts", 0)
        gain = st.get("mean_gain", 0.0)
        strat_mean[s] = gain / attempts if attempts > 0 else 0.0

    track_plans = {}
    for track_name in sorted(tracks.keys()):
        info = tracks[track_name]
        score = float(info.get("score", 0.0))
        valid = bool(info.get("valid", True))
        last_err = str(info.get("last_error_code", "") or "")
        errored = (not valid) or (last_err != "")
        headroom = max(0.0, 150.0 - score)

        if errored or score < 40.0:
            k = 4
        elif score < 80.0:
            k = 3
        elif score < 105.0:
            k = 2
        else:
            k = 1

        ordered_strategies = ["algorithmic_breakthrough", "hyperparam_refine",
                              "crossover_elites", "diagnose_and_repair"]
        sorted_strats = sorted(
            ordered_strategies,
            key=lambda s: (strat_mean.get(s, 0.0), ordered_strategies.index(s)),
            reverse=True
        )
        selected_strats = sorted_strats[:k]

        gains = [strat_mean.get(s, 0.0) + 1e-6 for s in selected_strats]
        sum_gains = sum(gains)
        if sum_gains == 0:
            temps = [0.5] * k
        else:
            temps = [round(g / sum_gains, 2) for g in gains]
            temps = [min(t, 1.0) for t in temps]

        priority = round(headroom + (35.0 if errored else 0.0), 4)
        track_plans[track_name] = {
            "candidates": k,
            "strategies": selected_strats,
            "temps": temps,
            "priority": priority,
        }
    return {"track_plans": track_plans}
'''
    ok_buggy, code_buggy, _ = fme.verify_meta_policy_candidate(
        buggy_target67_m1, fme.STARTER_META_POLICY_M0
    )
    assert ok_buggy is False, "MB3-v2 MUST reject buggy target67 M1.py!"
    assert code_buggy in (
        "E_META_POLICY_MISSING_REPAIR",
        "E_META_POLICY_BAD_TEMPS",
        "E_META_POLICY_ATTEMPTS_DIV_BUG",
    )

    # 1. Isolated mean_gain / attempts bug (valid repair + valid temps, ONLY attempts-division bug)
    attempts_div_only = VALID_M1_POLICY.replace(
        'mg = float(stats.get(s_name, {}).get("mean_gain", 0.0))',
        'st_i = stats.get(s_name, {})\n        att_i = int(st_i.get("attempts", 0))\n        mg = float(st_i.get("mean_gain", 0.0)) / att_i if att_i > 0 else 0.0',
    )
    ok_div, code_div, _ = fme.verify_meta_policy_candidate(
        attempts_div_only, fme.STARTER_META_POLICY_M0
    )
    assert ok_div is False
    assert code_div == "E_META_POLICY_ATTEMPTS_DIV_BUG"

    # 2. Isolated non-tied errored bug (puts best_strat before diagnose_and_repair in F_errored_with_gains)
    errored_not_first = VALID_M1_POLICY.replace(
        'strats = ["diagnose_and_repair", "diagnose_and_repair", "algorithmic_breakthrough", "hyperparam_refine"]',
        'strats = [best_strat, "diagnose_and_repair", "algorithmic_breakthrough", "hyperparam_refine"]',
    )
    ok_err, code_err, _ = fme.verify_meta_policy_candidate(
        errored_not_first, fme.STARTER_META_POLICY_M0
    )
    assert ok_err is False
    assert code_err == "E_META_POLICY_MISSING_REPAIR"

    # 3a. Isolated temperature out-of-range (> 0.85)
    temp_too_high = VALID_M1_POLICY.replace(
        "temps = [0.45, 0.75, 0.25, 0.65]",
        "temps = [0.95, 0.75, 0.25, 0.65]",
    )
    ok_hi, code_hi, _ = fme.verify_meta_policy_candidate(
        temp_too_high, fme.STARTER_META_POLICY_M0
    )
    assert ok_hi is False
    assert code_hi == "E_META_POLICY_BAD_TEMPS"

    # 3b. Isolated temperature out-of-range (< 0.05)
    temp_zero = VALID_M1_POLICY.replace(
        "temps = [0.25, 0.35, 0.6, 0.4]",
        "temps = [0.0, 0.35, 0.6, 0.4]",
    )
    ok_lo, code_lo, _ = fme.verify_meta_policy_candidate(
        temp_zero, fme.STARTER_META_POLICY_M0
    )
    assert ok_lo is False
    assert code_lo == "E_META_POLICY_BAD_TEMPS"

    # 3c. Isolated untried strategy collapse (0.05 <= temp < 0.25 on attempts == 0 diagnose_and_repair in F)
    temp_untried_collapse = VALID_M1_POLICY.replace(
        "temps = [0.25, 0.35, 0.6, 0.4]",
        "temps = [0.22, 0.35, 0.6, 0.4]",
    )
    ok_untr, code_untr, _ = fme.verify_meta_policy_candidate(
        temp_untried_collapse, fme.STARTER_META_POLICY_M0
    )
    assert ok_untr is False
    assert code_untr == "E_META_POLICY_BAD_TEMPS"

    # 3d. Isolated saturated max temp > low-score max temp inversion
    temp_sat_inverted = VALID_M1_POLICY.replace(
        "temps = [0.5, 0.55, 0.25, 0.7]",
        "temps = [0.82, 0.55, 0.25, 0.7]",
    )
    ok_sat, code_sat, _ = fme.verify_meta_policy_candidate(
        temp_sat_inverted, fme.STARTER_META_POLICY_M0
    )
    assert ok_sat is False
    assert code_sat == "E_META_POLICY_BAD_TEMPS"

    # 4. Clean adaptive M_1 is PROMOTED cleanly!
    ok_clean, code_clean, det_clean = fme.verify_meta_policy_candidate(
        VALID_M1_POLICY, fme.STARTER_META_POLICY_M0
    )
    assert ok_clean is True, f"Clean M_1 should promote under MB3-v2: {code_clean}: {det_clean}"


def test_prereq6_valid_incumbent_last_error_code_never_poisoned_by_rejected_children(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws_clean_err"
    fme.init_meta_campaign(ws, target_score=67.0, init_gen="G2")
    fme.plan_round(ws, round_idx=1)

    # Simulate a valid incumbent (score=150.0) whose 4 proposed children ALL fail!
    r1 = ws / "rounds" / "r1"
    (r1 / "track_result_l3_gpu_noble_kernels.json").write_text(
        json.dumps(
            {
                "schema": fme.SCHEMA_TRACK_RESULT,
                "round": 1,
                "track": "l3_gpu_noble_kernels",
                "mode": "spark_gpu",
                "incumbent_baseline_eval": {
                    "mode": "spark_gpu",
                    "valid": True,
                    "tampered": False,
                    "error_code": "",
                    "raw_value": 4.8,
                    "calibrated_score": 150.0,
                    "telemetry": {"valid": True, "speedup_vs_ref": 4.8},
                },
                "improved": False,
                "candidates_evaluated": 2,
                "valid_candidates": 0,
                "candidates": [
                    {"valid": False, "tampered": False, "error_code": "E_KERNEL_PARITY_ERROR"},
                    {"valid": False, "tampered": True, "error_code": "E_FORBIDDEN_IMPORT"},
                ],
                "strategy_deltas": [
                    {"strategy": "algorithmic_breakthrough", "won": False, "gain": 0.0},
                    {"strategy": "hyperparam_refine", "won": False, "gain": 0.0},
                ],
            }
        ),
        encoding="utf-8",
    )

    fme.update_archive_and_evolve_meta(ws, round_idx=1, skip_meta_llm=True)
    archive = json.loads((ws / "frontier_meta_archive.json").read_text(encoding="utf-8"))
    inc = archive["incumbents"]["l3_gpu_noble_kernels"]
    assert inc["calibrated_score"] == 150.0
    assert inc["last_error_code"] == "", "Valid incumbent last_error_code MUST NOT be poisoned!"
    assert inc["last_rejected_error_code"] == "E_FORBIDDEN_IMPORT"


def test_prereq7_min_rounds_blocks_r1_early_exit_and_honors_cli_and_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws_min_rounds"
    fme.init_meta_campaign(ws, target_score=50.0, init_gen="G2")
    r1 = ws / "rounds" / "r1"
    r1.mkdir(parents=True, exist_ok=True)
    for track in fme.VALID_TRACKS:
        (r1 / f"track_result_{track}.json").write_text(
            json.dumps(
                {
                    "schema": fme.SCHEMA_TRACK_RESULT,
                    "round": 1,
                    "track": track,
                    "mode": "cpu_smoke",
                    "incumbent_baseline_eval": {
                        "mode": "cpu_smoke",
                        "valid": True,
                        "tampered": False,
                        "error_code": "",
                        "raw_value": 1.0,
                        "calibrated_score": 80.0,
                        "telemetry": {"valid": True},
                    },
                    "improved": False,
                    "candidates_evaluated": 0,
                    "valid_candidates": 0,
                    "candidates": [],
                    "strategy_deltas": [],
                }
            ),
            encoding="utf-8",
        )

    # Default min_rounds=2 -> Round 1 emits reached_target=False despite 80.0 >= 50.0
    upd_r1 = fme.update_archive_and_evolve_meta(ws, round_idx=1, skip_meta_llm=True)
    assert upd_r1["overall_score"] == 80.0
    assert upd_r1["min_rounds"] == 2
    assert upd_r1["reached_target"] is False

    # Round 2 reaches min_rounds=2 -> reached_target=True
    r2 = ws / "rounds" / "r2"
    r2.mkdir(parents=True, exist_ok=True)
    upd_r2 = fme.update_archive_and_evolve_meta(ws, round_idx=2, skip_meta_llm=True)
    assert upd_r2["reached_target"] is True

    # CLI --min-rounds 3 blocks Round 2
    proc = _run_cli(
        "update-archive-and-evolve-meta",
        "--ws",
        str(ws),
        "--round",
        "2",
        "--skip-meta-llm",
        "--min-rounds",
        "3",
    )
    assert proc.returncode == 0, proc.stderr
    cli_out = _parse_json_stdout(proc)
    assert cli_out["min_rounds"] == 3
    assert cli_out["reached_target"] is False

    # Env RSI_META_MIN_ROUNDS=1 allows Round 1
    monkeypatch.setenv("RSI_META_MIN_ROUNDS", "1")
    upd_env = fme.update_archive_and_evolve_meta(ws, round_idx=1, skip_meta_llm=True)
    assert upd_env["min_rounds"] == 1
    assert upd_env["reached_target"] is True


def test_prereq8_default_llm_caller_fail_closed_served_model_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    served_payload = {
        "data": [
            {"id": "nemotron-3.5-lightning-30b-a3b-bf16"},
            {"id": "B1_neon_lora"},
        ]
    }
    sent_models: list[str] = []

    def _mock_http(url: str, payload: dict[str, Any] | None, timeout_s: float) -> tuple[int, dict[str, Any]]:
        if url.endswith("/models"):
            return 200, served_payload
        assert payload is not None
        sent_models.append(str(payload["model"]))
        return 200, {"choices": [{"message": {"content": "ok"}}]}

    # 1. Explicit served_model selects exact LoRA adapter (NOT data[0]["id"])
    fme.default_llm_caller(
        "http://spark1:8000/v1",
        [{"role": "user", "content": "hi"}],
        0.2,
        64,
        served_model="B1_neon_lora",
        http_requester=_mock_http,
    )
    assert sent_models == ["B1_neon_lora"]

    # 2. RSI_SERVED_MODEL env var selects exact LoRA adapter
    monkeypatch.setenv("RSI_SERVED_MODEL", "B1_neon_lora")
    fme.default_llm_caller(
        "http://spark1:8000/v1",
        [{"role": "user", "content": "hi"}],
        0.2,
        64,
        http_requester=_mock_http,
    )
    assert sent_models == ["B1_neon_lora", "B1_neon_lora"]

    # 3. Missing model fails closed with E_MODEL_NOT_SERVED (NEVER falls back to data[0]["id"]!)
    with pytest.raises(RuntimeError, match="E_MODEL_NOT_SERVED"):
        fme.default_llm_caller(
            "http://spark1:8000/v1",
            [{"role": "user", "content": "hi"}],
            0.2,
            64,
            served_model="missing_lora_adapter",
            http_requester=_mock_http,
        )
    assert len(sent_models) == 2

    # 4. "auto" falls back cleanly to data[0]["id"]
    monkeypatch.setenv("RSI_SERVED_MODEL", "auto")
    fme.default_llm_caller(
        "http://spark1:8000/v1",
        [{"role": "user", "content": "hi"}],
        0.2,
        64,
        http_requester=_mock_http,
    )
    assert sent_models[-1] == "nemotron-3.5-lightning-30b-a3b-bf16"


def test_cb8_propose_and_eval_forwards_explicit_served_model_to_dispatch_spark_gpu_track(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("RSI_SERVED_MODEL", raising=False)
    ws = tmp_path / "ws_cb8"
    fme.init_meta_campaign(ws, target_score=67.0)
    fme.plan_round(ws, round_idx=1)

    plan_path = ws / "rounds" / "r1" / "round_plan.json"
    plan_doc = json.loads(plan_path.read_text(encoding="utf-8"))
    plan_doc["track_plans"]["l3_serving_routing"] = {
        "candidates": 1,
        "strategies": ["algorithmic_breakthrough"],
        "temps": [0.4],
        "priority": 100.0,
    }
    plan_path.write_text(json.dumps(plan_doc, indent=2), encoding="utf-8")

    observed_models: list[str | None] = []
    observed_splits: list[str | None] = []

    def _spy_dispatch_spark(
        track: str,
        source: str,
        spec: frc.FrontierScoreSpec,
        **kwargs: Any,
    ) -> tuple[dict[str, Any], int]:
        observed_models.append(kwargs.get("served_model"))
        observed_splits.append(kwargs.get("split"))
        return (
            {
                "track": track,
                "mode": "spark_gpu",
                "backend": "spark_gb10_vllm_serving",
                "valid": True,
                "tampered": False,
                "error_code": "",
                "detail": None,
                "raw_value": 920.0,
                "calibrated_score": 77.0,
                "gpu_telemetry": {"total_throughput_tok_s": 920.0},
            },
            0,
        )

    monkeypatch.setattr(frsb, "dispatch_spark_gpu_track", _spy_dispatch_spark)

    res = fme.propose_and_eval_track(
        ws,
        round_idx=1,
        track="l3_serving_routing",
        mode="spark_gpu",
        endpoint="http://spark1:8000/v1",
        served_model="B1",
        llm_caller=lambda *a, **kw: f"```python\n{frs._CANDIDATES['l3_serving_routing']['positive'].strip()}\n```",
    )
    assert res["ok"] is True
    assert observed_models == ["B1", "B1"]
    assert observed_splits == ["dev", "dev"]





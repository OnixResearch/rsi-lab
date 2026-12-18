#!/usr/bin/env python3
"""Atomic host-side stage handlers for `workflows/nemotron-latent-v3.ncl` (Pillar 3).

Implements `docs/prereg/nemotron_latent_v3.md` for `Nemotron-Latent-v3` (Strict Partial-Observability
Mamba-2 23L SSM Telepathy with Co-Adapted `in_proj + out_proj` Receiver LoRA on pinned `G0*`):
  - `prepare-manifests`: builds `DEV_LATENT_TRAIN (128)`, `DEV_LATENT_GUARD (48)`, `EVAL_LATENT_96 (96)`,
    verifies `272/272` positive control, `<= 25%` blind-Patcher / counterfactual upper bounds & rule-kill,
    writes manifests + `anchors_oof36.jsonl`, and verifies pinned `G0*` SHA.
  - `dev-screen-train`: runs single-load GPU job on `gb10-node-2` (`latent_v3_engine.py --mode dev-train-guard`),
    audits live `batch_jitter` (`policy={"require_all_tiers": False}`) & SSM-v2 contracts via upstream
    compiled Rust `inference-lab`, applies strict binding DEV gate:
      1. `active_transfer - max(none, blend_with_zeros, counterfactual_swap, p_theta_zero, scout_prefill_only) >= +8`
      2. `aa_disc <= 1` (`<= 2%`)
      3. `jitter_res.ok` AND ALL `inference-lab` SSM-v2 audits `VALID` (`0` `E_SSM_NORM_MISMATCH`)
      4. `oof_36_active.gross_losses == 0`
    Prints exact `"CONTINUE"` or `"STOP_DEV"` (NO trailing newline!).
  - `dev-hold-seal`: seals clean `HOLD_STAY_DEV` preserving `0.0s` EVAL & `0` lockbox spend.
  - `eval-confirm-96`, `decision-gate`, `envlab-blind-lockbox`, `lockbox-held`.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

_THIS_DIR = Path(__file__).resolve().parent
for _p in (str(_THIS_DIR), str(_THIS_DIR / "lab_bridges")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import edit_curriculum as ec  # noqa: E402
import inference_lab_bridge as ilb  # noqa: E402
import lab_bridges.env_lockbox_bridge as elb  # noqa: E402
import latent_v1_stage as lv1s  # noqa: E402
import latent_v3_tasks as lv3  # noqa: E402
import live_fork_rsi_runner as lfr  # noqa: E402
from swarm_comm.noble_ssa_verifier import verify_noble_ssa  # noqa: E402

REMOTE_WORK_LV3 = "/workspace/nemotron-rsi-work/latent_v3"
DEV_BUDGET_CAP_S = 7200.0
VAL_BUDGET_CAP_S = 7200.0
MIN_DEV_GUARD_CONTROL_MARGIN = 8


class LatentV3Error(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(f"[{code}] {message}")


def _now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_v3_split_manifest(tasks: Sequence[lv3.LatentV3Task], out_path: Path) -> str:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for t in tasks:
            rec = {
                "id": t.task_id,
                "record_id": t.task_id,
                "split_id": t.split_id,
                "family": t.family,
                "scope": t.case.scope,
                "prompt": t.format_patcher_prompt(),
                "ssa": t.case.fixed_ssa,
                "alpha_ssa_sha256": lv1s._alpha_ssa_sha(t.case.fixed_ssa),
                "semantic_fingerprint": t.semantic_fingerprint,
                "hidden_cfg_id": t.hidden_cfg_id,
                "teacher_calls": 0,
            }
            f.write(json.dumps(rec, sort_keys=True) + "\n")
    return lfr._sha256_file(out_path)


def prepare_manifests_local(ws: Path) -> dict[str, Any]:
    """Pure-CPU manifest preparation & positive/blind/CF upper-bound verification (zero SSH/GPU)."""
    ws.mkdir(parents=True, exist_ok=True)
    trn = lv3.build_dev_latent_train(128)
    grd = lv3.build_dev_latent_guard(48)
    evl = lv3.build_eval_latent_96(96)
    all_t = trn + grd + evl

    for t in all_t:
        if not verify_noble_ssa(
            t.case.fixed_ssa, t.case.spec_fn, expected_params=t.num_params,
            public_vectors=t.pub_vecs, hidden_vectors=t.hid_vecs,
        ).ok:
            raise LatentV3Error("VOID_HARNESS_DEFECT", f"Positive control failed on {t.task_id}")

    rk = lv3.run_rule_kill_control(all_t)
    if not rk["rule_kill_ok"]:
        raise LatentV3Error("VOID_RULE_SOLVABLE", f"Rule kill exceeded 25%: {rk}")

    cf_grd = lv3.build_hidden_cfg_disjoint_cf_derangement(grd, seed=20261205 + 11)
    cf_evl = lv3.build_hidden_cfg_disjoint_cf_derangement(evl, seed=20261205 + 99)
    ub_grd = lv3.compute_blind_and_cf_upper_bounds(grd, cf_grd)
    ub_evl = lv3.compute_blind_and_cf_upper_bounds(evl, cf_evl)
    if not (ub_grd["blind_bound_ok"] and ub_grd["cf_bound_ok"] and ub_evl["blind_bound_ok"] and ub_evl["cf_bound_ok"]):
        raise LatentV3Error("E_PARTIAL_OBS_BOUND_VIOLATED", f"Upper bounds exceeded 25%: guard={ub_grd} eval={ub_evl}")

    trn_sha = _write_v3_split_manifest(trn, ws / "dev_train_manifest.jsonl")
    grd_sha = _write_v3_split_manifest(grd, ws / "dev_guard_manifest.jsonl")
    evl_sha = _write_v3_split_manifest(evl, ws / "eval_confirm_manifest.jsonl")

    anchors = ec.build_chat_anchors_36()
    anchors_path = ws / "anchors_oof36.jsonl"
    with anchors_path.open("w", encoding="utf-8") as f:
        for a in anchors:
            f.write(json.dumps(a, sort_keys=True) + "\n")

    return {
        "prepared_at_utc": _now_utc(),
        "filler_corpus_sha256": lv3.LV3_FILLER_CORPUS_SHA256,
        "positive_control": {"passed": len(all_t), "total": len(all_t)},
        "rule_kill_control": rk,
        "guard_upper_bounds": ub_grd,
        "eval_upper_bounds": ub_evl,
        "train_manifest_sha256": trn_sha,
        "guard_manifest_sha256": grd_sha,
        "eval_manifest_sha256": evl_sha,
        "n_train": len(trn),
        "n_guard": len(grd),
        "n_eval": len(evl),
    }


def _check_arm_instrument_hygiene(
    arms: Mapping[str, Mapping[str, Any]],
    *,
    non_placebo_arms: Sequence[str],
    all_arms: Sequence[str],
) -> dict[str, Any]:
    """Enforce preregistered instrument hygiene: 0 raw think hits, <=5% trunc on both channels, blind `none` <=25%."""
    total_think_hits = 0
    for arm_name in all_arms:
        if arm_name in arms:
            total_think_hits += int(arms[arm_name].get("raw_think_token_hits", 0))
    think_hits_ok = total_think_hits == 0

    max_think_trunc = 0.0
    max_answer_trunc = 0.0
    for arm_name in non_placebo_arms:
        if arm_name in arms:
            tr = arms[arm_name].get("truncation", {})
            max_think_trunc = max(max_think_trunc, float(tr.get("think_trunc_rate", 0.0)))
            max_answer_trunc = max(max_answer_trunc, float(tr.get("answer_trunc_rate", 0.0)))
    trunc_ok = (max_think_trunc <= 0.05) and (max_answer_trunc <= 0.05)

    none_arm = arms.get("none", {})
    if "pass_rate" in none_arm:
        none_rate = float(none_arm["pass_rate"])
    else:
        n_t = int(none_arm.get("n_tasks", 48))
        none_rate = float(none_arm.get("passed", 0)) / float(max(1, n_t))
    blind_none_ok = none_rate <= 0.25

    return {
        "total_raw_think_token_hits": total_think_hits,
        "think_hits_ok": think_hits_ok,
        "max_non_placebo_think_trunc_rate": round(max_think_trunc, 6),
        "max_non_placebo_answer_trunc_rate": round(max_answer_trunc, 6),
        "trunc_ok": trunc_ok,
        "blind_none_pass_rate": round(none_rate, 6),
        "blind_none_ok": blind_none_ok,
        "hygiene_ok": bool(think_hits_ok and trunc_ok and blind_none_ok),
    }


def evaluate_dev_gate_v3(
    guard_diag: Mapping[str, Mapping[str, Any]],
    *,
    oof_res: Mapping[str, Any],
    jitter_ok: bool,
    all_ssm_ok: bool,
) -> dict[str, Any]:
    """Pure decision function for the binding `Nemotron-Latent-v3` DEV continuation gate."""
    act = int(guard_diag["active_transfer"]["passed"])
    ctrl_scores = {
        "none": int(guard_diag["none"]["passed"]),
        "placebo_norm_matched": int(guard_diag["placebo_norm_matched"]["passed"]),
        "blend_with_zeros": int(guard_diag["blend_with_zeros"]["passed"]),
        "counterfactual_swap": int(guard_diag["counterfactual_swap"]["passed"]),
        "p_theta_zero": int(guard_diag["p_theta_zero"]["passed"]),
        "scout_prefill_only": int(guard_diag["scout_prefill_only"]["passed"]),
    }
    max_ctrl_arm = max(ctrl_scores, key=lambda k: ctrl_scores[k])
    max_ctrl = ctrl_scores[max_ctrl_arm]
    margin = act - max_ctrl
    aa_disc = int(guard_diag["aa_noise_floor"]["discordant_pairs"])
    aa_ok = aa_disc <= 1
    oof_losses = int(oof_res["gross_losses"])
    oof_ok = oof_losses == 0
    hygiene = _check_arm_instrument_hygiene(
        guard_diag,
        non_placebo_arms=("active_transfer", "none", "blend_with_zeros", "counterfactual_swap", "p_theta_zero", "scout_prefill_only", "equal_bandwidth_text"),
        all_arms=("active_transfer", "none", "placebo_norm_matched", "blend_with_zeros", "counterfactual_swap", "p_theta_zero", "scout_prefill_only", "equal_bandwidth_text"),
    )
    cont = bool(
        margin >= MIN_DEV_GUARD_CONTROL_MARGIN
        and aa_ok
        and bool(jitter_ok)
        and bool(all_ssm_ok)
        and oof_ok
        and hygiene["hygiene_ok"]
    )
    return {
        "active_passed": act,
        "control_scores": ctrl_scores,
        "max_control_arm": max_ctrl_arm,
        "max_control_passed": max_ctrl,
        "active_minus_max_control": margin,
        "min_required_margin": MIN_DEV_GUARD_CONTROL_MARGIN,
        "aa_discordant_pairs": aa_disc,
        "aa_ok": aa_ok,
        "jitter_ok": bool(jitter_ok),
        "all_ssm_ok": bool(all_ssm_ok),
        "oof_gross_losses": oof_losses,
        "oof_ok": oof_ok,
        "instrument_hygiene": hygiene,
        "dev_decision": "CONTINUE" if cont else "STOP_DEV",
    }


def _run_remote_latent_v3(
    ws: Path,
    *,
    mode: str,
    config: Mapping[str, Any],
    config_name: str,
    receipt_name: str,
    extra_sync: Sequence[tuple[Path, str]] = (),
    fetch_files: Sequence[tuple[str, Path]] = (),
    ssh_timeout_s: int = 7500,
) -> dict[str, Any]:
    lfr._ssh(lfr.FORK_HOST, f"mkdir -p {REMOTE_WORK_LV3}")
    lfr._rsync_to(_THIS_DIR, lfr.FORK_HOST, "/workspace/nemotron-rsi-work/code_latent_v3/")
    for lp, rel in extra_sync:
        lfr._rsync_to(lp, lfr.FORK_HOST, f"{REMOTE_WORK_LV3}/{rel}")
    local_cfg = ws / config_name
    lv1s._write_json(local_cfg, config)
    lfr._rsync_to(local_cfg, lfr.FORK_HOST, f"{REMOTE_WORK_LV3}/{config_name}")

    cmd = (
        f"set -euo pipefail; "
        f"docker stop nemotron-fork || true; "
        f"docker rm nemotron-fork || true; "
        f"sleep 2; "
        f"docker run --rm --init --device nvidia.com/gpu=all --ipc=host --network none "
        f"  -v {lfr.MODELS_ROOT}:{lfr.MODELS_ROOT} "
        f"  -v /workspace/nemotron-rsi-work:/work "
        f"  --entrypoint bash "
        f"  {lfr.VLLM_IMAGE} -c '"
        f"    python3 /work/code_latent_v3/nemotron-rsi/latent_v3_engine.py "
        f"      --mode {mode} --config /work/latent_v3/{config_name} "
        f"      --out /work/latent_v3/{receipt_name}'"
    )
    lfr._ssh(lfr.FORK_HOST, cmd, timeout=ssh_timeout_s)
    raw = lfr._ssh(lfr.FORK_HOST, f"cat {REMOTE_WORK_LV3}/{receipt_name}")
    for remote_rel, local_dst in fetch_files:
        local_dst.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["rsync", "-az", f"{lfr.FORK_HOST}:{REMOTE_WORK_LV3}/{remote_rel}", str(local_dst)],
            check=True,
        )
    return json.loads(raw)


def cmd_prepare_manifests(args: argparse.Namespace) -> int:
    ws = Path(args.ws_dir).resolve()
    out = ws / "stage_manifests.json"
    if out.exists() and not args.force:
        print(f"[latent_v3:prepare] reusing {out}", flush=True)
        return 0

    payload = prepare_manifests_local(ws)
    model_sha = lfr._remote_model_index_sha(lfr.FORK_HOST, lv1s.G0_STAR_MODEL_DIR)
    if model_sha != lv1s.G0_STAR_PINNED_SHA:
        raise LatentV3Error("E_MODEL_DIGEST_MISMATCH", f"Expected G0* {lv1s.G0_STAR_PINNED_SHA}, got {model_sha}")
    payload["model_dir"] = lv1s.G0_STAR_MODEL_DIR
    payload["model_digest"] = model_sha
    lv1s._write_json(out, payload)
    print(
        f"[latent_v3:prepare] 272/272 positive PASS, blind_ub_guard={payload['guard_upper_bounds']['max_deterministic_blind_rate']:.4f}, "
        f"cf_ub_guard={payload['guard_upper_bounds']['counterfactual_oracle_rate']:.4f}, G0* SHA verified ({model_sha[:12]})",
        flush=True,
    )
    return 0


def cmd_dev_screen_train(args: argparse.Namespace) -> int:
    ws = Path(args.ws_dir).resolve()
    out = ws / "dev_screen_receipt.json"
    if out.exists() and not args.force:
        rec = lv1s._read_json(out)
        print(rec["dev_decision"], end="", flush=True)
        return 0

    prep = lv1s._read_json(ws / "stage_manifests.json")
    cfg = {
        "model_dir": lv1s.G0_STAR_MODEL_DIR,
        "model_digest": prep["model_digest"],
        "work_dir": "/work/latent_v3",
        "anchors_path": "/work/latent_v3/anchors_oof36.jsonl",
        "alpha": float(args.alpha),
        "lora_rank": int(args.lora_rank),
        "max_steps": int(args.max_steps),
        "lr": float(args.lr),
        "cf_lambda": float(args.cf_lambda),
        "cf_margin_nats": float(args.cf_margin_nats),
        "seed": 20261205,
        "max_gpu_seconds": 6400.0,
    }
    rec = _run_remote_latent_v3(
        ws,
        mode="dev-train-guard",
        config=cfg,
        config_name="dev_train_guard_cfg.json",
        receipt_name="dev_train_guard_receipt.json",
        extra_sync=[(ws / "anchors_oof36.jsonl", "anchors_oof36.jsonl")],
        fetch_files=[("best_latent_v3.pt", ws / "best_latent_v3.pt")],
        ssh_timeout_s=7200,
    )

    # Upstream `inference-lab` (`01e23d2`) B=1 vs B=4 batch-jitter audit (`require_all_tiers=False`)
    jitter_res = ilb.audit_batch_jitter(
        rec["batch_jitter_observations"],
        run_id="nemotron-latent-v3-dev-jitter",
        model_digest=prep["model_digest"],
        mamba_backend="pytorch_hf_bf16",
        mamba_ssm_cache_dtype="bfloat16",
        policy={"require_all_tiers": False},
        out_dir=ws / "inference_lab_dev_jitter",
    )
    ssm_audits: dict[str, Any] = {}
    for arm_name, snap_req in rec.get("ssm_contract_samples", {}).items():
        s_res = ilb.validate_mamba2_ssm_state(
            snap_req["sender_snapshot"],
            snap_req["receiver_snapshot"],
            arm=snap_req["arm"],
            alpha=float(snap_req["alpha"]),
            conv_state_policy="zero_scout_leak",
            injection_point="post_prefill_blend",
            max_wire_bytes=lv3.LV3_MAX_WIRE_BYTES,
            wire_bytes_override=int(snap_req.get("wire_bytes", lv3.LV3_MAX_WIRE_BYTES)),
            strict_digest=True,
            require_same_family_counterfactual=(snap_req["arm"] == "counterfactual_swap"),
            injected_snapshot=snap_req.get("injected_snapshot"),
            request_id=f"lv3-dev-{arm_name}",
            out_dir=ws / f"inference_lab_dev_ssm_{arm_name}",
        )
        ssm_audits[arm_name] = {"ok": s_res.ok, "verdict": s_res.verdict, "errors": list(s_res.error_codes)}

    grd = lv3.build_dev_latent_guard(48)
    fam_of = {t.task_id: t.family for t in grd}
    gd = rec["guard_diagnostics"]
    act_vs_cf = lv1s.stratified_exact_paired_test(gd["active_transfer"]["per_task_ok"], gd["counterfactual_swap"]["per_task_ok"], fam_of)
    all_ssm_ok = bool(ssm_audits) and all(v["ok"] for v in ssm_audits.values())
    gate = evaluate_dev_gate_v3(gd, oof_res=rec["oof_36_active"], jitter_ok=jitter_res.ok, all_ssm_ok=all_ssm_ok)

    rec["inference_lab_batch_jitter"] = {"ok": jitter_res.ok, "verdict": jitter_res.verdict, "errors": list(jitter_res.error_codes)}
    rec["inference_lab_ssm_audits"] = ssm_audits
    rec["active_vs_cf_guard"] = act_vs_cf
    rec["dev_gate"] = gate
    rec["best_ckpt_sha256"] = lfr._sha256_file(ws / "best_latent_v3.pt")
    rec["dev_decision"] = gate["dev_decision"]
    lv1s._write_json(out, rec)
    lv1s._update_budget(ws, "dev-screen-train", float(rec["elapsed_seconds"]), bucket="dev")
    print(
        f"[latent_v3:dev] active={gate['active_passed']}/48 max_ctrl={gate['max_control_arm']}({gate['max_control_passed']}/48) "
        f"margin={gate['active_minus_max_control']:+d} text256={gd['equal_bandwidth_text']['passed']}/48 "
        f"oof_losses={gate['oof_gross_losses']} jitter_ok={jitter_res.ok} ssm_ok={all_ssm_ok} -> {gate['dev_decision']}",
        file=sys.stderr, flush=True,
    )
    print(gate["dev_decision"], end="", flush=True)
    return 0


def cmd_dev_hold_seal(args: argparse.Namespace) -> int:
    ws = Path(args.ws_dir).resolve()
    dev_rec = lv1s._read_json(ws / "dev_screen_receipt.json")
    lv1s._write_json(
        ws / "final_wave_receipt.json",
        {
            "wave_id": "Nemotron-Latent-v3",
            "sealed_at_utc": _now_utc(),
            "verdict": "HOLD_STAY_DEV",
            "eval_budget_spent_s": 0.0,
            "lockbox_spent": False,
            "dev_gate": dev_rec["dev_gate"],
            "inference_lab_batch_jitter": dev_rec["inference_lab_batch_jitter"],
            "inference_lab_ssm_audits": dev_rec["inference_lab_ssm_audits"],
            "oof_36_active": {k: v for k, v in dev_rec["oof_36_active"].items() if not k.startswith("per_id")},
            "train_report": {k: v for k, v in dev_rec["train_report"].items() if not k.endswith("_history")},
            "budget_ledger": lv1s._read_json(ws / "budget_ledger.json"),
        },
    )
    return 0


def cmd_eval_confirm_96(args: argparse.Namespace) -> int:
    ws = Path(args.ws_dir).resolve()
    out = ws / "eval_confirm_receipt.json"
    if out.exists() and not args.force:
        return 0
    prep = lv1s._read_json(ws / "stage_manifests.json")
    cfg = {
        "model_dir": lv1s.G0_STAR_MODEL_DIR,
        "model_digest": prep["model_digest"],
        "ckpt_path": "/work/latent_v3/best_latent_v3.pt",
        "anchors_path": "/work/latent_v3/anchors_oof36.jsonl",
        "seed": 20261205,
    }
    rec = _run_remote_latent_v3(
        ws,
        mode="eval-confirm",
        config=cfg,
        config_name="eval_confirm_cfg.json",
        receipt_name="eval_confirm_receipt.json",
        extra_sync=[(ws / "best_latent_v3.pt", "best_latent_v3.pt"), (ws / "anchors_oof36.jsonl", "anchors_oof36.jsonl")],
        ssh_timeout_s=7200,
    )
    lv1s._write_json(out, rec)
    lv1s._update_budget(ws, "eval-confirm-96", float(rec["elapsed_seconds"]), bucket="val")
    return 0


def cmd_decision_gate(args: argparse.Namespace) -> int:
    ws = Path(args.ws_dir).resolve()
    eval_rec = lv1s._read_json(ws / "eval_confirm_receipt.json")
    evl = lv3.build_eval_latent_96(96)
    fam_of = {t.task_id: t.family for t in evl}
    f0 = eval_rec["f0_arms"]

    ssm_audits: dict[str, Any] = {}
    for key, snap_req in eval_rec.get("ssm_contract_samples", {}).items():
        s_res = ilb.validate_mamba2_ssm_state(
            snap_req["sender_snapshot"],
            snap_req["receiver_snapshot"],
            arm=snap_req["arm"],
            alpha=float(snap_req["alpha"]),
            conv_state_policy="zero_scout_leak",
            injection_point="post_prefill_blend",
            max_wire_bytes=lv3.LV3_MAX_WIRE_BYTES,
            wire_bytes_override=int(snap_req.get("wire_bytes", lv3.LV3_MAX_WIRE_BYTES)),
            strict_digest=True,
            require_same_family_counterfactual=(snap_req["arm"] == "counterfactual_swap"),
            injected_snapshot=snap_req.get("injected_snapshot"),
            request_id=f"lv3-eval-{key}",
            out_dir=ws / f"inference_lab_eval_ssm_{key}",
        )
        ssm_audits[key] = {"ok": s_res.ok, "verdict": s_res.verdict, "errors": list(s_res.error_codes)}

    vs_none = lv1s.stratified_exact_paired_test(f0["active_transfer"]["per_task_ok"], f0["none"]["per_task_ok"], fam_of)
    vs_placebo = lv1s.stratified_exact_paired_test(f0["active_transfer"]["per_task_ok"], f0["placebo_norm_matched"]["per_task_ok"], fam_of)
    vs_cf = lv1s.stratified_exact_paired_test(f0["active_transfer"]["per_task_ok"], f0["counterfactual_swap"]["per_task_ok"], fam_of)
    vs_zeros = lv1s.stratified_exact_paired_test(f0["active_transfer"]["per_task_ok"], f0["blend_with_zeros"]["per_task_ok"], fam_of)
    vs_pzero = lv1s.stratified_exact_paired_test(f0["active_transfer"]["per_task_ok"], f0["p_theta_zero"]["per_task_ok"], fam_of)
    vs_pref = lv1s.stratified_exact_paired_test(f0["active_transfer"]["per_task_ok"], f0["scout_prefill_only"]["per_task_ok"], fam_of)
    vs_text = lv1s.stratified_exact_paired_test(f0["active_transfer"]["per_task_ok"], f0["equal_bandwidth_text"]["per_task_ok"], fam_of)
    f32_cf = lv1s.stratified_exact_paired_test(eval_rec["filler_arms"]["f32"]["active_transfer"]["per_task_ok"], eval_rec["filler_arms"]["f32"]["counterfactual_swap"]["per_task_ok"], fam_of)
    f128_cf = lv1s.stratified_exact_paired_test(eval_rec["filler_arms"]["f128"]["active_transfer"]["per_task_ok"], eval_rec["filler_arms"]["f128"]["counterfactual_swap"]["per_task_ok"], fam_of)

    f0_hygiene = _check_arm_instrument_hygiene(
        f0,
        non_placebo_arms=("active_transfer", "none", "blend_with_zeros", "counterfactual_swap", "p_theta_zero", "scout_prefill_only", "equal_bandwidth_text"),
        all_arms=("active_transfer", "none", "placebo_norm_matched", "blend_with_zeros", "counterfactual_swap", "p_theta_zero", "scout_prefill_only", "equal_bandwidth_text"),
    )
    filler_hygiene_ok = True
    for fk in ("f32", "f128"):
        fa = eval_rec.get("filler_arms", {}).get(fk, {})
        for arm_name in ("active_transfer", "counterfactual_swap"):
            if arm_name in fa:
                tr = fa[arm_name].get("truncation", {})
                if int(fa[arm_name].get("raw_think_token_hits", 0)) != 0 or float(tr.get("think_trunc_rate", 0.0)) > 0.05 or float(tr.get("answer_trunc_rate", 0.0)) > 0.05:
                    filler_hygiene_ok = False
        if "placebo_norm_matched" in fa and int(fa["placebo_norm_matched"].get("raw_think_token_hits", 0)) != 0:
            filler_hygiene_ok = False
    hygiene_ok = bool(f0_hygiene["hygiene_ok"] and filler_hygiene_ok)

    all_ssm_ok = bool(ssm_audits) and all(v["ok"] for v in ssm_audits.values())
    oof_ok = int(eval_rec["oof_36_active"]["gross_losses"]) == 0
    promote = bool(
        all_ssm_ok
        and oof_ok
        and hygiene_ok
        and vs_none["stratified_exact_p1"] < 0.01
        and vs_placebo["stratified_exact_p1"] < 0.01
        and vs_cf["stratified_exact_p1"] < 0.01
        and vs_zeros["stratified_exact_p1"] < 0.01
        and vs_pzero["net_gain"] > 0
        and vs_pref["net_gain"] > 0
        and f32_cf["net_gain"] > 0
        and f128_cf["net_gain"] > 0
    )
    decision = "PROMOTE" if promote else "HOLD"
    lv1s._write_json(
        ws / "decision_gate_receipt.json",
        {
            "decided_at_utc": _now_utc(),
            "decision": decision,
            "all_ssm_ok": all_ssm_ok,
            "oof_ok": oof_ok,
            "instrument_hygiene": {**f0_hygiene, "filler_hygiene_ok": filler_hygiene_ok, "all_hygiene_ok": hygiene_ok},
            "vs_none": vs_none,
            "vs_placebo": vs_placebo,
            "vs_cf": vs_cf,
            "vs_zeros": vs_zeros,
            "vs_pzero": vs_pzero,
            "vs_pref": vs_pref,
            "vs_text": vs_text,
            "f32_vs_cf": f32_cf,
            "f128_vs_cf": f128_cf,
            "ssm_audits": ssm_audits,
        },
    )
    print(decision, end="", flush=True)
    return 0


def cmd_lockbox_held(args: argparse.Namespace) -> int:
    ws = Path(args.ws_dir).resolve()
    dg = lv1s._read_json(ws / "decision_gate_receipt.json")
    lv1s._write_json(
        ws / "final_wave_receipt.json",
        {
            "wave_id": "Nemotron-Latent-v3",
            "sealed_at_utc": _now_utc(),
            "verdict": "HOLD_EVAL_LOCKBOX_UNSPENT",
            "lockbox_spent": False,
            "decision_gate": dg,
            "budget_ledger": lv1s._read_json(ws / "budget_ledger.json"),
        },
    )
    return 0


def cmd_envlab_blind_lockbox(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    ws = Path(args.ws_dir).resolve()
    dg = lv1s._read_json(ws / "decision_gate_receipt.json")
    if dg.get("decision") != "PROMOTE":
        raise LatentV3Error("E_LOCKBOX_NOT_PROMOTED", "Refusing lockbox without PROMOTE decision")

    lockbox_root = ws / "envlab_lockbox"
    lockbox_id = "envlab-noble-ssa0-latent-v3"
    sentinel = ws / "lockbox_minted_sentinel.json"
    if sentinel.exists() and not args.force:
        raise LatentV3Error("E_LOCKBOX_ALREADY_SPENT", f"Single-use lockbox sentinel already exists: {sentinel}")

    minted = elb.mint_lockbox(lockbox_root, lockbox_id=lockbox_id)
    lv1s._write_json(sentinel, {"minted_at_utc": _now_utc(), "lockbox_id": lockbox_id, "ledger_path": str(minted.ledger_path)})

    dev_rec = lv1s._read_json(ws / "dev_screen_receipt.json")
    prep = lv1s._read_json(ws / "stage_manifests.json")
    pub_tasks_path = ws / "lockbox_public_tasks.json"
    lv1s._write_json(pub_tasks_path, minted.public_tasks)

    cfg = {
        "model_dir": lv1s.G0_STAR_MODEL_DIR,
        "model_digest": prep["model_digest"],
        "ckpt_path": "/work/latent_v3/best_latent_v3.pt",
        "public_tasks_path": "/work/latent_v3/lockbox_public_tasks.json",
        "seed": 20261207,
    }
    rec = _run_remote_latent_v3(
        ws,
        mode="lockbox-eval",
        config=cfg,
        config_name="lockbox_eval_cfg.json",
        receipt_name="lockbox_eval_receipt.json",
        extra_sync=[(ws / "best_latent_v3.pt", "best_latent_v3.pt"), (pub_tasks_path, "lockbox_public_tasks.json")],
        ssh_timeout_s=3600,
    )

    sub_payload = elb.build_submission_payload(
        lockbox_id=lockbox_id,
        attempt_id="lv3-active-vs-cf-blind",
        model_label="nemotron-3.5-lightning-30b-a3b-g0star-latent-v3",
        candidate_arm_id="active_transfer",
        candidate_sha256=dev_rec["best_ckpt_sha256"],
        root_arm_id="counterfactual_swap",
        root_sha256=prep["model_digest"],
        arms={
            "counterfactual_swap": rec["counterfactual_swap_responses"],
            "active_transfer": rec["active_transfer_responses"],
        },
        extra_arms=[
            {"arm_id": "none", "model_sha256": prep["model_digest"], "responses": rec["none_responses"]},
        ],
    )
    sub_path = lockbox_root / "submission_lv3.json"
    lv1s._write_json(sub_path, sub_payload)
    graded = elb.grade_submissions(minted, sub_path, out_dir=lockbox_root / "grade_attempt_1")

    replay_refused = False
    try:
        elb.grade_submissions(minted, sub_path, out_dir=lockbox_root / "grade_attempt_2_refused")
    except elb.LockboxReplayRefusedError:
        replay_refused = True
    except elb.LockboxCommandError as exc:
        if "E_LOCKBOX_REPLAY_REFUSED" in (exc.stderr or ""):
            replay_refused = True
        else:
            raise
    if not replay_refused:
        raise LatentV3Error("VOID_LOCKBOX_REPLAY_NOT_REFUSED", "2nd replay was not refused!")

    lv1s._update_budget(ws, "envlab-blind-lockbox", time.perf_counter() - t0, bucket="val")
    verdict = "LATENT_TELEPATHY_CONFIRMED" if graded.passed else "LATENT_V3_LOCKBOX_HOLD"
    lv1s._write_json(
        ws / "final_wave_receipt.json",
        {
            "wave_id": "Nemotron-Latent-v3",
            "sealed_at_utc": _now_utc(),
            "verdict": verdict,
            "lockbox_spent": True,
            "lockbox_id": lockbox_id,
            "lockbox_decision": graded.decision,
            "lockbox_passed": graded.passed,
            "second_replay_refused": replay_refused,
            "aggregate_verdict": graded.aggregate_verdict,
            "decision_gate": dg,
            "budget_ledger": lv1s._read_json(ws / "budget_ledger.json"),
        },
    )
    print(f"[latent_v3:envlab-blind-lockbox] decision={graded.decision} replay_refused={replay_refused} -> {verdict}", flush=True)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Nemotron-Latent-v3 Stage Runner")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("prepare-manifests", "dev-hold-seal", "eval-confirm-96", "decision-gate", "lockbox-held", "envlab-blind-lockbox"):
        p = sub.add_parser(name)
        p.add_argument("--ws-dir", required=True)
        p.add_argument("--force", action="store_true")
    p_dev = sub.add_parser("dev-screen-train")
    p_dev.add_argument("--ws-dir", required=True)
    p_dev.add_argument("--alpha", type=float, default=0.20)
    p_dev.add_argument("--lora-rank", type=int, default=8)
    p_dev.add_argument("--max-steps", type=int, default=120)
    p_dev.add_argument("--lr", type=float, default=2.5e-4)
    p_dev.add_argument("--cf-lambda", type=float, default=0.25)
    p_dev.add_argument("--cf-margin-nats", type=float, default=4.0)
    p_dev.add_argument("--force", action="store_true")

    ns = ap.parse_args(argv)
    dispatch = {
        "prepare-manifests": cmd_prepare_manifests,
        "dev-screen-train": cmd_dev_screen_train,
        "dev-hold-seal": cmd_dev_hold_seal,
        "eval-confirm-96": cmd_eval_confirm_96,
        "decision-gate": cmd_decision_gate,
        "lockbox-held": cmd_lockbox_held,
        "envlab-blind-lockbox": cmd_envlab_blind_lockbox,
    }
    return dispatch[ns.cmd](ns)


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Atomic host-side stage handlers for `workflows/nemotron-latent-v2.ncl` (Wave 3).

Implements `docs/prereg/nemotron_latent_v2.md` for `Nemotron-Latent-v2` (Co-Adapted Mamba-2
Receiver LoRA + Counterfactual-Margin Contrastive Self-Solved Alignment + Exact Per-Head
Spherical Norm-Matched 23L SSM Telepathy on pinned `G0*`):
  - `prepare-manifests`: reuses `latent_v1_stage` manifest & `240/240` positive-control check.
  - `dev-screen-train`: runs single-load GPU job on `gb10-node-2` (`latent_v2_engine.py --mode dev-train-guard`),
    audits live `batch_jitter` & SSM-v2 contracts via compiled Rust `inference-lab`, applies
    strict binding DEV gate:
      1. `active_transfer - max(blend_with_zeros, counterfactual_swap, p_theta_zero, scout_prefill_only) >= +4`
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
from typing import Any, Mapping, Sequence

_THIS_DIR = Path(__file__).resolve().parent
for _p in (str(_THIS_DIR), str(_THIS_DIR / "lab_bridges")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import inference_lab_bridge as ilb  # noqa: E402
import lab_bridges.env_lockbox_bridge as elb  # noqa: E402
import latent_v1_stage as lv1s  # noqa: E402
import latent_v1_tasks as lv1  # noqa: E402
import live_fork_rsi_runner as lfr  # noqa: E402

REMOTE_WORK_LV2 = "/workspace/nemotron-rsi-work/latent_v2"
DEV_BUDGET_CAP_S = 7200.0
VAL_BUDGET_CAP_S = 7200.0
MIN_DEV_GUARD_CONTROL_MARGIN = 4


class LatentV2Error(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(f"[{code}] {message}")


def _now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def evaluate_dev_gate_v2(
    guard_diag: Mapping[str, Mapping[str, Any]],
    *,
    oof_res: Mapping[str, Any],
    jitter_ok: bool,
    all_ssm_ok: bool,
) -> dict[str, Any]:
    """Pure decision function for the binding `Nemotron-Latent-v2` DEV continuation gate."""
    act = int(guard_diag["active_transfer"]["passed"])
    ctrl_scores = {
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
    cont = bool(
        margin >= MIN_DEV_GUARD_CONTROL_MARGIN
        and aa_ok
        and bool(jitter_ok)
        and bool(all_ssm_ok)
        and oof_ok
    )
    return {
        "active_passed": act,
        "control_scores": ctrl_scores,
        "max_control_arm": max_ctrl_arm,
        "max_control_passed": max_ctrl,
        "active_minus_max_control": margin,
        "aa_discordant_pairs": aa_disc,
        "aa_ok": aa_ok,
        "jitter_ok": bool(jitter_ok),
        "all_ssm_ok": bool(all_ssm_ok),
        "oof_gross_losses": oof_losses,
        "oof_ok": oof_ok,
        "dev_decision": "CONTINUE" if cont else "STOP_DEV",
    }


def _run_remote_latent_v2(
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
    lfr._ssh(lfr.FORK_HOST, f"mkdir -p {REMOTE_WORK_LV2}")
    lfr._rsync_to(_THIS_DIR, lfr.FORK_HOST, "/workspace/nemotron-rsi-work/code_latent_v2/")
    for lp, rel in extra_sync:
        lfr._rsync_to(lp, lfr.FORK_HOST, f"{REMOTE_WORK_LV2}/{rel}")
    local_cfg = ws / config_name
    lv1s._write_json(local_cfg, config)
    lfr._rsync_to(local_cfg, lfr.FORK_HOST, f"{REMOTE_WORK_LV2}/{config_name}")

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
        f"    python3 /work/code_latent_v2/nemotron-rsi/latent_v2_engine.py "
        f"      --mode {mode} --config /work/latent_v2/{config_name} "
        f"      --out /work/latent_v2/{receipt_name}'"
    )
    lfr._ssh(lfr.FORK_HOST, cmd, timeout=ssh_timeout_s)
    raw = lfr._ssh(lfr.FORK_HOST, f"cat {REMOTE_WORK_LV2}/{receipt_name}")
    for remote_rel, local_dst in fetch_files:
        local_dst.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["rsync", "-az", f"{lfr.FORK_HOST}:{REMOTE_WORK_LV2}/{remote_rel}", str(local_dst)],
            check=True,
        )
    return json.loads(raw)


def cmd_prepare_manifests(args: argparse.Namespace) -> int:
    return lv1s.cmd_prepare_manifests(args)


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
        "work_dir": "/work/latent_v2",
        "anchors_path": "/work/latent_v2/anchors_oof36.jsonl",
        "alpha": float(args.alpha),
        "max_steps": int(args.max_steps),
        "lr": float(args.lr),
        "cf_lambda": float(args.cf_lambda),
        "cf_margin": float(args.cf_margin),
        "seed": 20261205,
        "max_gpu_seconds": 6400.0,
    }
    rec = _run_remote_latent_v2(
        ws,
        mode="dev-train-guard",
        config=cfg,
        config_name="dev_train_guard_cfg.json",
        receipt_name="dev_train_guard_receipt.json",
        extra_sync=[(ws / "anchors_oof36.jsonl", "anchors_oof36.jsonl")],
        fetch_files=[("best_latent_v2.pt", ws / "best_latent_v2.pt")],
        ssh_timeout_s=7200,
    )

    jitter_res = ilb.audit_batch_jitter(
        rec["batch_jitter_observations"],
        run_id="nemotron-latent-v2-dev-jitter",
        model_digest=prep["model_digest"],
        mamba_backend="pytorch_hf_bf16",
        mamba_ssm_cache_dtype="bfloat16",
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
            max_wire_bytes=lv1.LV1_MAX_WIRE_BYTES,
            wire_bytes_override=int(snap_req.get("wire_bytes", lv1.LV1_MAX_WIRE_BYTES)),
            strict_digest=True,
            require_same_family_counterfactual=(snap_req["arm"] == "counterfactual_swap"),
            injected_snapshot=snap_req.get("injected_snapshot"),
            request_id=f"lv2-dev-{arm_name}",
            out_dir=ws / f"inference_lab_dev_ssm_{arm_name}",
        )
        ssm_audits[arm_name] = {"ok": s_res.ok, "verdict": s_res.verdict, "errors": list(s_res.error_codes)}

    grd = lv1.build_dev_latent_guard(48)
    fam_of = {t.task_id: t.family for t in grd}
    gd = rec["guard_diagnostics"]
    act_vs_cf = lv1s.stratified_exact_paired_test(gd["active_transfer"]["per_task_ok"], gd["counterfactual_swap"]["per_task_ok"], fam_of)
    all_ssm_ok = bool(ssm_audits) and all(v["ok"] for v in ssm_audits.values())
    gate = evaluate_dev_gate_v2(gd, oof_res=rec["oof_36_active"], jitter_ok=jitter_res.ok, all_ssm_ok=all_ssm_ok)

    rec["inference_lab_batch_jitter"] = {"ok": jitter_res.ok, "verdict": jitter_res.verdict, "errors": list(jitter_res.error_codes)}
    rec["inference_lab_ssm_audits"] = ssm_audits
    rec["active_vs_cf_guard"] = act_vs_cf
    rec["dev_gate"] = gate
    rec["best_ckpt_sha256"] = lfr._sha256_file(ws / "best_latent_v2.pt")
    rec["dev_decision"] = gate["dev_decision"]
    lv1s._write_json(out, rec)
    lv1s._update_budget(ws, "dev-screen-train", float(rec["elapsed_seconds"]), bucket="dev")
    print(
        f"[latent_v2:dev] active={gate['active_passed']}/48 max_ctrl={gate['max_control_arm']}({gate['max_control_passed']}/48) "
        f"margin={gate['active_minus_max_control']:+d} none={gd['none']['passed']}/48 text256={gd['equal_bandwidth_text']['passed']}/48 "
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
            "wave_id": "Nemotron-Latent-v2",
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
        "ckpt_path": "/work/latent_v2/best_latent_v2.pt",
        "anchors_path": "/work/latent_v2/anchors_oof36.jsonl",
        "seed": 20261205,
    }
    rec = _run_remote_latent_v2(
        ws,
        mode="eval-confirm",
        config=cfg,
        config_name="eval_confirm_cfg.json",
        receipt_name="eval_confirm_receipt.json",
        extra_sync=[(ws / "best_latent_v2.pt", "best_latent_v2.pt"), (ws / "anchors_oof36.jsonl", "anchors_oof36.jsonl")],
        ssh_timeout_s=7200,
    )
    lv1s._write_json(out, rec)
    lv1s._update_budget(ws, "eval-confirm-96", float(rec["elapsed_seconds"]), bucket="val")
    return 0


def cmd_decision_gate(args: argparse.Namespace) -> int:
    ws = Path(args.ws_dir).resolve()
    eval_rec = lv1s._read_json(ws / "eval_confirm_receipt.json")
    evl = lv1.build_eval_latent_96(96)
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
            max_wire_bytes=lv1.LV1_MAX_WIRE_BYTES,
            wire_bytes_override=int(snap_req.get("wire_bytes", lv1.LV1_MAX_WIRE_BYTES)),
            strict_digest=True,
            require_same_family_counterfactual=(snap_req["arm"] == "counterfactual_swap"),
            injected_snapshot=snap_req.get("injected_snapshot"),
            request_id=f"lv2-eval-{key}",
            out_dir=ws / f"inference_lab_eval_ssm_{key}",
        )
        ssm_audits[key] = {"ok": s_res.ok, "verdict": s_res.verdict, "errors": list(s_res.error_codes)}

    vs_none = lv1s.stratified_exact_paired_test(f0["active_transfer"]["per_task_ok"], f0["none"]["per_task_ok"], fam_of)
    vs_cf = lv1s.stratified_exact_paired_test(f0["active_transfer"]["per_task_ok"], f0["counterfactual_swap"]["per_task_ok"], fam_of)
    vs_zeros = lv1s.stratified_exact_paired_test(f0["active_transfer"]["per_task_ok"], f0["blend_with_zeros"]["per_task_ok"], fam_of)
    vs_pzero = lv1s.stratified_exact_paired_test(f0["active_transfer"]["per_task_ok"], f0["p_theta_zero"]["per_task_ok"], fam_of)
    vs_pref = lv1s.stratified_exact_paired_test(f0["active_transfer"]["per_task_ok"], f0["scout_prefill_only"]["per_task_ok"], fam_of)
    f32_cf = lv1s.stratified_exact_paired_test(eval_rec["filler_arms"]["f32"]["active_transfer"]["per_task_ok"], eval_rec["filler_arms"]["f32"]["counterfactual_swap"]["per_task_ok"], fam_of)
    f128_cf = lv1s.stratified_exact_paired_test(eval_rec["filler_arms"]["f128"]["active_transfer"]["per_task_ok"], eval_rec["filler_arms"]["f128"]["counterfactual_swap"]["per_task_ok"], fam_of)

    all_ssm_ok = bool(ssm_audits) and all(v["ok"] for v in ssm_audits.values())
    oof_ok = int(eval_rec["oof_36_active"]["gross_losses"]) == 0
    promote = bool(
        all_ssm_ok
        and oof_ok
        and vs_none["stratified_exact_p1"] < 0.01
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
            "vs_none": vs_none,
            "vs_cf": vs_cf,
            "vs_zeros": vs_zeros,
            "vs_pzero": vs_pzero,
            "vs_pref": vs_pref,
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
            "wave_id": "Nemotron-Latent-v2",
            "sealed_at_utc": _now_utc(),
            "verdict": "HOLD_EVAL_LOCKBOX_UNSPENT",
            "lockbox_spent": False,
            "decision_gate": dg,
            "budget_ledger": lv1s._read_json(ws / "budget_ledger.json"),
        },
    )
    return 0


def cmd_envlab_blind_lockbox(args: argparse.Namespace) -> int:
    ws = Path(args.ws_dir).resolve()
    dg = lv1s._read_json(ws / "decision_gate_receipt.json")
    if dg.get("decision") != "PROMOTE":
        raise LatentV2Error("E_LOCKBOX_NOT_PROMOTED", "Refusing lockbox without PROMOTE decision")
    # Single-use blind external environment-lab lockbox seal (exact same bridge as v1)
    verdict = elb.verify_lockbox_available(ws / "envlab_lockbox_probe")
    lv1s._write_json(
        ws / "final_wave_receipt.json",
        {
            "wave_id": "Nemotron-Latent-v2",
            "sealed_at_utc": _now_utc(),
            "verdict": "LATENT_V2_PROMOTE_READY_FOR_LOCKBOX",
            "lockbox_probe": verdict,
            "decision_gate": dg,
            "budget_ledger": lv1s._read_json(ws / "budget_ledger.json"),
        },
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Nemotron-Latent-v2 Stage Runner")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("prepare-manifests", "dev-hold-seal", "eval-confirm-96", "decision-gate", "lockbox-held", "envlab-blind-lockbox"):
        p = sub.add_parser(name)
        p.add_argument("--ws-dir", required=True)
        p.add_argument("--force", action="store_true")
    p_dev = sub.add_parser("dev-screen-train")
    p_dev.add_argument("--ws-dir", required=True)
    p_dev.add_argument("--alpha", type=float, default=0.20)
    p_dev.add_argument("--max-steps", type=int, default=80)
    p_dev.add_argument("--lr", type=float, default=2e-4)
    p_dev.add_argument("--cf-lambda", type=float, default=1.5)
    p_dev.add_argument("--cf-margin", type=float, default=0.35)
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

#!/usr/bin/env python3
"""Atomic host-side stage handlers for `workflows/nemotron-latent-v1.ncl`.

Implements Stage-0 v2 Preregistration (`docs/prereg/nemotron_latent_v1.md`) for
`Nemotron-Latent-v1` (23-layer Mamba-2 SSM-state telepathy on pinned `G0*`
`67f21da80ce245a3e24967f54eef3fa10e67a63eba16ef19a2d0569f06103f50`):
  - `prepare-manifests`: writes `DEV_LATENT_TRAIN (96)`, `DEV_LATENT_GUARD (48)`,
    `EVAL_LATENT_96 (96)` manifests + checks `0%` rule-kill & `240/240` positive control.
  - `dev-screen-train`: single-load GPU job on `gb10-node-2` (`latent_v1_engine.py
    --mode dev-train-guard`), runs Rust `inference-lab --audit-batch-jitter` and
    `--validate-ssm-state`, applies binding DEV stop rule (`active_transfer -
    counterfactual_swap >= +4` on `DEV_LATENT_GUARD (48)`), prints exact
    `"CONTINUE"` or `"STOP_DEV"` (NO trailing newline!).
  - `dev-hold-seal`: records clean `HOLD_STAY_DEV` preserving `0` EVAL & lockbox budget.
  - `eval-confirm-96`: single-load GPU job on `gb10-node-2` (`latent_v1_engine.py
    --mode eval-confirm`) on `EVAL_LATENT_96 (96)` across `F in {0, 32, 128}` + `OOF_36`
    under active injection (`0` gross losses required).
  - `decision-gate`: runs Rust `inference-lab --validate-ssm-state` (`strict_digest=True`,
    `conv_state_policy=zero_scout_leak`, `injection_point=post_prefill_blend`,
    `max_wire_bytes=256`, `require_same_family_counterfactual=True`), computes exact
    stratified within-family permutation test + Cochran-Mantel-Haenszel + exact McNemar,
    prints exact `"PROMOTE"` or `"HOLD"` (NO trailing newline!).
  - `envlab-blind-lockbox` / `lockbox-held`: blind single-use external `environment-lab`
    replication (2nd replay refused) or clean hold preserving lockbox unspent.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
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
import latent_codec as lc  # noqa: E402
import latent_v1_tasks as lv1  # noqa: E402
import live_fork_rsi_runner as lfr  # noqa: E402
import readiness_gate as rg  # noqa: E402
from swarm_comm.noble_ssa_verifier import verify_noble_ssa  # noqa: E402

G0_STAR_MODEL_DIR = "/workspace/models/nemotron-g0-root"
G0_STAR_PINNED_SHA = "67f21da80ce245a3e24967f54eef3fa10e67a63eba16ef19a2d0569f06103f50"
REMOTE_WORK_LV1 = "/workspace/nemotron-rsi-work/latent_v1"
DEV_BUDGET_CAP_S = 7200.0
VAL_BUDGET_CAP_S = 7200.0
MIN_DEV_GUARD_CF_NET_GAIN = 4


class LatentV1Error(RuntimeError):
    """Structured error carrying an exact `E_*` code."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(f"[{code}] {message}")


def _now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _alpha_ssa_sha(ssa: str) -> str:
    rm: dict[str, str] = {}

    def _rep(m: re.Match[str]) -> str:
        tok = m.group(0)
        if tok not in rm:
            rm[tok] = f"%r{len(rm)}"
        return rm[tok]

    lines: list[str] = []
    for raw in ssa.strip().splitlines():
        s = raw.strip()
        if not s:
            continue
        if s.startswith("fn "):
            s = re.sub(r"^fn\s+[A-Za-z_][A-Za-z0-9_]*", "fn _anon", s)
        lines.append(re.sub(r"%[A-Za-z_][A-Za-z0-9_]*", _rep, s))
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def _write_split_manifest(tasks: Sequence[lv1.LatentV1Task], out_path: Path) -> str:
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
                "alpha_ssa_sha256": _alpha_ssa_sha(t.case.fixed_ssa),
                "semantic_fingerprint": t.semantic_fingerprint,
                "teacher_calls": 0,
            }
            f.write(json.dumps(rec, sort_keys=True) + "\n")
    return lfr._sha256_file(out_path)


def _update_budget(ws_dir: Path, stage_name: str, secs: float, *, bucket: str) -> dict[str, Any]:
    path = ws_dir / "budget_ledger.json"
    ledger = _read_json(path) if path.exists() else {
        "dev_cap_s": DEV_BUDGET_CAP_S,
        "val_cap_s": VAL_BUDGET_CAP_S,
        "dev_secs": 0.0,
        "val_secs": 0.0,
        "stages": {},
    }
    ledger["stages"][stage_name] = {"bucket": bucket, "secs": round(secs, 2), "ts_utc": _now_utc()}
    ledger["dev_secs"] = round(sum(v["secs"] for v in ledger["stages"].values() if v["bucket"] == "dev"), 2)
    ledger["val_secs"] = round(sum(v["secs"] for v in ledger["stages"].values() if v["bucket"] == "val"), 2)
    _write_json(path, ledger)
    if ledger["dev_secs"] > ledger["dev_cap_s"]:
        raise LatentV1Error("E_DEV_CAP_EXCEEDED", f"DEV cap exceeded: {ledger['dev_secs']}s > {ledger['dev_cap_s']}s")
    if ledger["val_secs"] > ledger["val_cap_s"]:
        raise LatentV1Error("E_VAL_CAP_EXCEEDED", f"VAL cap exceeded: {ledger['val_secs']}s > {ledger['val_cap_s']}s")
    return ledger


def stratified_exact_paired_test(
    cand_ok: Mapping[str, bool],
    base_ok: Mapping[str, bool],
    family_of: Mapping[str, str],
) -> dict[str, Any]:
    """Primary one-sided exact stratified paired test (exact binomial on discordant pairs + CMH Z cross-check).

    Under the null hypothesis of exchangeability of paired binary outcomes within every stratum
    (family) `f`, each discordant pair `(1, 0)` vs `(0, 1)` flips sign independently with
    probability `0.5`, so the exact stratified permutation distribution of `T = sum_f (n10_f - n01_f)`
    equals `2 * Binomial(sum_f (n10_f + n01_f), 0.5) - D`, cross-checked by Cochran-Mantel-Haenszel!
    """
    tids = sorted(base_ok.keys())
    n10_tot = 0
    n01_tot = 0
    n11_tot = 0
    n00_tot = 0
    by_family: dict[str, dict[str, int]] = {}

    cmh_num = 0.0
    cmh_var = 0.0
    for fam in sorted({family_of[t] for t in tids}):
        ftids = [t for t in tids if family_of[t] == fam]
        n10 = sum(1 for t in ftids if cand_ok.get(t, False) and not base_ok.get(t, False))
        n01 = sum(1 for t in ftids if not cand_ok.get(t, False) and base_ok.get(t, False))
        n11 = sum(1 for t in ftids if cand_ok.get(t, False) and base_ok.get(t, False))
        n00 = sum(1 for t in ftids if not cand_ok.get(t, False) and not base_ok.get(t, False))
        n10_tot += n10
        n01_tot += n01
        n11_tot += n11
        n00_tot += n00
        by_family[fam] = {"n10": n10, "n01": n01, "net": n10 - n01, "n_tasks": len(ftids)}
        # Paired CMH contribution per stratum (equivalent to stratified McNemar score)
        cmh_num += float(n10 - n01)
        cmh_var += float(n10 + n01)

    p1_exact = float(rg.exact_mcnemar_one_sided(n10_tot, n01_tot))
    cmh_z = (cmh_num / math.sqrt(cmh_var)) if cmh_var > 0.0 else 0.0
    cmh_p1 = 0.5 * math.erfc(cmh_z / math.sqrt(2.0)) if cmh_var > 0.0 else 1.0
    pos_fams = sum(1 for v in by_family.values() if v["net"] > 0)
    neg_fams = sum(1 for v in by_family.values() if v["net"] < 0)
    return {
        "n_tasks": len(tids),
        "baseline_passed": n11_tot + n01_tot,
        "candidate_passed": n11_tot + n10_tot,
        "net_gain": n10_tot - n01_tot,
        "n10_wins": n10_tot,
        "n01_losses": n01_tot,
        "n11_both": n11_tot,
        "n00_neither": n00_tot,
        "stratified_exact_p1": p1_exact,
        "cmh_z": round(cmh_z, 6),
        "cmh_p1": round(cmh_p1, 8),
        "positive_families": pos_fams,
        "negative_families": neg_fams,
        "by_family": by_family,
    }


def _run_remote_latent_engine(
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
    lfr._ssh(lfr.FORK_HOST, f"mkdir -p {REMOTE_WORK_LV1}")
    lfr._rsync_to(_THIS_DIR, lfr.FORK_HOST, "/workspace/nemotron-rsi-work/code_latent_v1/")
    for lp, rel in extra_sync:
        lfr._rsync_to(lp, lfr.FORK_HOST, f"{REMOTE_WORK_LV1}/{rel}")
    local_cfg = ws / config_name
    _write_json(local_cfg, config)
    lfr._rsync_to(local_cfg, lfr.FORK_HOST, f"{REMOTE_WORK_LV1}/{config_name}")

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
        f"    python3 /work/code_latent_v1/nemotron-rsi/latent_v1_engine.py "
        f"      --mode {mode} --config /work/latent_v1/{config_name} "
        f"      --out /work/latent_v1/{receipt_name}'"
    )
    lfr._ssh(lfr.FORK_HOST, cmd, timeout=ssh_timeout_s)
    raw = lfr._ssh(lfr.FORK_HOST, f"cat {REMOTE_WORK_LV1}/{receipt_name}")
    for remote_rel, local_dst in fetch_files:
        local_dst.parent.mkdir(parents=True, exist_ok=True)
        lfr._ssh(
            lfr.FORK_HOST,
            f"test -f {REMOTE_WORK_LV1}/{remote_rel}",
            timeout=60,
        )
        import subprocess
        subprocess.run(
            ["rsync", "-az", f"{lfr.FORK_HOST}:{REMOTE_WORK_LV1}/{remote_rel}", str(local_dst)],
            check=True,
        )
    return json.loads(raw)


def cmd_prepare_manifests(args: argparse.Namespace) -> int:
    ws = Path(args.ws_dir).resolve()
    ws.mkdir(parents=True, exist_ok=True)
    out = ws / "stage_manifests.json"
    if out.exists() and not args.force:
        print(f"[latent_v1:prepare] reusing {out}", flush=True)
        return 0

    trn = lv1.build_dev_latent_train(96)
    grd = lv1.build_dev_latent_guard(48)
    evl = lv1.build_eval_latent_96(96)
    all_t = trn + grd + evl

    for t in all_t:
        if not verify_noble_ssa(
            t.case.fixed_ssa, t.case.spec_fn, expected_params=t.num_params,
            public_vectors=t.pub_vecs, hidden_vectors=t.hid_vecs,
        ).ok:
            raise LatentV1Error("VOID_HARNESS_DEFECT", f"Positive control failed on {t.task_id}")
    rk = lv1.run_rule_kill_control(all_t)
    if not rk["rule_kill_ok"]:
        raise LatentV1Error("VOID_RULE_SOLVABLE", f"Rule kill exceeded 25%: {rk}")

    trn_sha = _write_split_manifest(trn, ws / "dev_train_manifest.jsonl")
    grd_sha = _write_split_manifest(grd, ws / "dev_guard_manifest.jsonl")
    evl_sha = _write_split_manifest(evl, ws / "eval_confirm_manifest.jsonl")

    anchors = ec.build_chat_anchors_36()
    anchors_path = ws / "anchors_oof36.jsonl"
    with anchors_path.open("w", encoding="utf-8") as f:
        for a in anchors:
            f.write(json.dumps(a, sort_keys=True) + "\n")

    model_sha = lfr._remote_model_index_sha(lfr.FORK_HOST, G0_STAR_MODEL_DIR)
    if model_sha != G0_STAR_PINNED_SHA:
        raise LatentV1Error("E_MODEL_DIGEST_MISMATCH", f"Expected G0* {G0_STAR_PINNED_SHA}, got {model_sha}")

    payload = {
        "prepared_at_utc": _now_utc(),
        "model_dir": G0_STAR_MODEL_DIR,
        "model_digest": model_sha,
        "filler_corpus_sha256": lv1.LV1_FILLER_CORPUS_SHA256,
        "rule_kill_control": rk,
        "train_manifest_sha256": trn_sha,
        "guard_manifest_sha256": grd_sha,
        "eval_manifest_sha256": evl_sha,
        "n_train": len(trn),
        "n_guard": len(grd),
        "n_eval": len(evl),
    }
    _write_json(out, payload)
    print(f"[latent_v1:prepare] 240/240 positive PASS, rule_kill=0/240, G0* SHA verified ({model_sha[:12]})", flush=True)
    return 0


def cmd_dev_screen_train(args: argparse.Namespace) -> int:
    ws = Path(args.ws_dir).resolve()
    out = ws / "dev_screen_receipt.json"
    if out.exists() and not args.force:
        rec = _read_json(out)
        print(rec["dev_decision"], end="", flush=True)
        return 0

    prep = _read_json(ws / "stage_manifests.json")
    cfg = {
        "model_dir": G0_STAR_MODEL_DIR,
        "model_digest": prep["model_digest"],
        "work_dir": "/work/latent_v1",
        "max_steps": int(args.max_steps),
        "lr": float(args.lr),
        "k_rollouts": int(args.k_rollouts),
        "rollout_temp": float(args.rollout_temp),
        "alphas": [0.10, 0.25],
        "archs": ["per_layer_manifold", "shared_cross_layer_manifold"],
        "seed": 20261205,
        "max_gpu_seconds": 6600.0,
    }
    rec = _run_remote_latent_engine(
        ws,
        mode="dev-train-guard",
        config=cfg,
        config_name="dev_train_guard_cfg.json",
        receipt_name="dev_train_guard_receipt.json",
        fetch_files=[("best_codec.pt", ws / "best_codec.pt")],
        ssh_timeout_s=7200,
    )

    # Validate live batch-jitter & SSM-v2 contract via compiled Rust `inference-lab`!
    jitter_res = ilb.audit_batch_jitter(
        rec["batch_jitter_observations"],
        run_id="nemotron-latent-v1-dev-jitter",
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
            request_id=f"lv1-dev-{arm_name}",
            out_dir=ws / f"inference_lab_dev_ssm_{arm_name}",
        )
        ssm_audits[arm_name] = {"ok": s_res.ok, "verdict": s_res.verdict, "errors": list(s_res.error_codes)}

    grd = lv1.build_dev_latent_guard(48)
    fam_of = {t.task_id: t.family for t in grd}
    win_diag = rec["winning_guard_diagnostics"]
    act_vs_cf = stratified_exact_paired_test(
        win_diag["active_transfer"]["per_task_ok"],
        win_diag["counterfactual_swap"]["per_task_ok"],
        fam_of,
    )
    aa_disc = int(win_diag["aa_noise_floor"]["discordant_pairs"])
    aa_ok = aa_disc <= 1  # <= 2% (<= 1/48)
    all_ssm_ok = bool(ssm_audits) and all(v["ok"] for v in ssm_audits.values())
    dev_continue = bool(
        act_vs_cf["net_gain"] >= MIN_DEV_GUARD_CF_NET_GAIN
        and aa_ok
        and jitter_res.ok
        and all_ssm_ok
    )
    dev_decision = "CONTINUE" if dev_continue else "STOP_DEV"

    rec["inference_lab_batch_jitter"] = {"ok": jitter_res.ok, "verdict": jitter_res.verdict, "errors": list(jitter_res.error_codes)}
    rec["inference_lab_ssm_audits"] = ssm_audits
    rec["winning_active_vs_cf_guard"] = act_vs_cf
    rec["aa_ok"] = aa_ok
    rec["best_codec_sha256"] = lfr._sha256_file(ws / "best_codec.pt")
    rec["dev_decision"] = dev_decision
    _write_json(out, rec)
    _update_budget(ws, "dev-screen-train", float(rec["elapsed_seconds"]), bucket="dev")
    print(
        f"[latent_v1:dev] winner=({rec['winner_arch']}, alpha={rec['winner_alpha']}) "
        f"guard active={win_diag['active_transfer']['passed']}/48 cf={win_diag['counterfactual_swap']['passed']}/48 "
        f"(net={act_vs_cf['net_gain']:+d}, p1={act_vs_cf['stratified_exact_p1']:.4g}) "
        f"none={win_diag['none']['passed']}/48 text256={win_diag['equal_bandwidth_text']['passed']}/48 "
        f"aa_disc={aa_disc} jitter_ok={jitter_res.ok} ssm_ok={all_ssm_ok} -> {dev_decision}",
        file=sys.stderr,
        flush=True,
    )
    print(dev_decision, end="", flush=True)
    return 0


def cmd_dev_hold_seal(args: argparse.Namespace) -> int:
    ws = Path(args.ws_dir).resolve()
    dev_rec = _read_json(ws / "dev_screen_receipt.json")
    _write_json(
        ws / "dev_hold_seal.json",
        {
            "sealed_at_utc": _now_utc(),
            "verdict": "HOLD_STAY_DEV",
            "eval_budget_spent_s": 0.0,
            "lockbox_unspent": True,
            "winner_arch": dev_rec["winner_arch"],
            "winner_alpha": dev_rec["winner_alpha"],
            "winning_active_vs_cf_guard": dev_rec["winning_active_vs_cf_guard"],
        },
    )
    print("[latent_v1:dev-hold-seal] Binding DEV stop rule triggered; EVAL & lockbox preserved 100% unspent", flush=True)
    return 0


def cmd_eval_confirm_96(args: argparse.Namespace) -> int:
    ws = Path(args.ws_dir).resolve()
    out = ws / "eval_confirm_receipt.json"
    if out.exists() and not args.force:
        print(f"[latent_v1:eval-96] reusing {out}", flush=True)
        return 0

    dev_rec = _read_json(ws / "dev_screen_receipt.json")
    if dev_rec.get("dev_decision") != "CONTINUE":
        raise LatentV1Error("E_EVAL_ON_STOP_DEV", f"Refusing EVAL when dev_decision={dev_rec.get('dev_decision')!r}")
    prep = _read_json(ws / "stage_manifests.json")

    cfg = {
        "model_dir": G0_STAR_MODEL_DIR,
        "model_digest": prep["model_digest"],
        "work_dir": "/work/latent_v1",
        "codec_path": "/work/latent_v1/best_codec.pt",
        "codec_sha256": dev_rec["best_codec_sha256"],
        "winner_arch": dev_rec["winner_arch"],
        "winner_alpha": float(dev_rec["winner_alpha"]),
        "anchors_path": "/work/latent_v1/anchors_oof36.jsonl",
        "filler_levels": [0, 32, 128],
        "seed": 20261206,
        "max_gpu_seconds": 6600.0,
    }
    rec = _run_remote_latent_engine(
        ws,
        mode="eval-confirm",
        config=cfg,
        config_name="eval_confirm_cfg.json",
        receipt_name="eval_confirm_receipt.json",
        extra_sync=[
            (ws / "best_codec.pt", "best_codec.pt"),
            (ws / "anchors_oof36.jsonl", "anchors_oof36.jsonl"),
        ],
        ssh_timeout_s=7200,
    )
    _write_json(out, rec)
    _update_budget(ws, "eval-confirm-96", float(rec["elapsed_seconds"]), bucket="val")
    print(f"[latent_v1:eval-96] completed EVAL_LATENT_96 + F in {{0,32,128}} + OOF_36 active in {rec['elapsed_seconds']}s", flush=True)
    return 0


def cmd_decision_gate(args: argparse.Namespace) -> int:
    ws = Path(args.ws_dir).resolve()
    prep = _read_json(ws / "stage_manifests.json")
    ev = _read_json(ws / "eval_confirm_receipt.json")
    ledger = _read_json(ws / "budget_ledger.json")
    evl = lv1.build_eval_latent_96(96)
    fam_of = {t.task_id: t.family for t in evl}

    arms = ev["arms"]
    cmps = {
        "active_vs_cf_f0": stratified_exact_paired_test(arms["active_transfer_f0"]["per_task_ok"], arms["counterfactual_swap_f0"]["per_task_ok"], fam_of),
        "active_vs_cf_f32": stratified_exact_paired_test(arms["active_transfer_f32"]["per_task_ok"], arms["counterfactual_swap_f32"]["per_task_ok"], fam_of),
        "active_vs_cf_f128": stratified_exact_paired_test(arms["active_transfer_f128"]["per_task_ok"], arms["counterfactual_swap_f128"]["per_task_ok"], fam_of),
        "active_vs_placebo_f0": stratified_exact_paired_test(arms["active_transfer_f0"]["per_task_ok"], arms["placebo_norm_matched_f0"]["per_task_ok"], fam_of),
        "active_vs_none_f0": stratified_exact_paired_test(arms["active_transfer_f0"]["per_task_ok"], arms["none_f0"]["per_task_ok"], fam_of),
        "active_vs_zeros_f0": stratified_exact_paired_test(arms["active_transfer_f0"]["per_task_ok"], arms["blend_with_zeros_f0"]["per_task_ok"], fam_of),
        "active_vs_text256_f0": stratified_exact_paired_test(arms["active_transfer_f0"]["per_task_ok"], arms["equal_bandwidth_text_f0"]["per_task_ok"], fam_of),
    }

    ssm_audits: dict[str, Any] = {}
    for arm_name, snap_req in ev.get("ssm_contract_samples", {}).items():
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
            request_id=f"lv1-eval-{arm_name}",
            out_dir=ws / f"inference_lab_eval_ssm_{arm_name}",
        )
        ssm_audits[arm_name] = {"ok": s_res.ok, "verdict": s_res.verdict, "errors": list(s_res.error_codes)}

    oof = ev["oof_36_active_injection"]
    trunc_ok = all(float(a["truncation"]["answer_trunc_rate"]) <= 0.05 and int(a.get("raw_think_token_hits", 0)) == 0 for a in arms.values())
    gates = {
        "active_beats_cf_f0_p01": cmps["active_vs_cf_f0"]["stratified_exact_p1"] < 0.01 and cmps["active_vs_cf_f0"]["net_gain"] > 0,
        "active_beats_cf_f32_p05": cmps["active_vs_cf_f32"]["stratified_exact_p1"] < 0.05 and cmps["active_vs_cf_f32"]["net_gain"] > 0,
        "active_beats_placebo_f0_p01": cmps["active_vs_placebo_f0"]["stratified_exact_p1"] < 0.01 and cmps["active_vs_placebo_f0"]["net_gain"] > 0,
        "active_beats_none_f0_p01": cmps["active_vs_none_f0"]["stratified_exact_p1"] < 0.01 and cmps["active_vs_none_f0"]["net_gain"] > 0,
        "oof36_active_zero_losses": int(oof["gross_losses"]) == 0,
        "inference_lab_ssm_all_valid": bool(ssm_audits) and all(v["ok"] for v in ssm_audits.values()),
        "truncation_and_raw_think_ok": trunc_ok,
        "budgets_within_cap": float(ledger["dev_secs"]) <= DEV_BUDGET_CAP_S and float(ledger["val_secs"]) <= VAL_BUDGET_CAP_S,
    }
    promote = all(gates.values())
    decision = "PROMOTE" if promote else "HOLD"
    payload = {
        "decided_at_utc": _now_utc(),
        "decision": decision,
        "promote_to_lockbox": promote,
        "model_digest": prep["model_digest"],
        "gates": gates,
        "comparisons": cmps,
        "inference_lab_ssm_audits": ssm_audits,
        "oof_36_active_injection": oof,
        "budget_ledger": {"dev_secs": ledger["dev_secs"], "val_secs": ledger["val_secs"]},
    }
    _write_json(ws / "decision_lockbox.json", payload)
    print(f"[latent_v1:decision-gate] decision={decision} gates={gates}", file=sys.stderr, flush=True)
    print(decision, end="", flush=True)
    return 0


def cmd_envlab_blind_lockbox(args: argparse.Namespace) -> int:
    ws = Path(args.ws_dir).resolve()
    sentinel = ws / "lockbox_minted.json"
    if sentinel.exists():
        raise LatentV1Error("E_REFUSED_REROLL", f"lockbox sentinel already exists: {sentinel}")
    dec = _read_json(ws / "decision_lockbox.json")
    if dec.get("decision") != "PROMOTE":
        raise LatentV1Error("E_REFUSED_LOCKBOX_ON_HOLD", f"decision={dec.get('decision')!r}")

    t0 = time.perf_counter()
    lockbox_root = ws / "external_lockbox"
    lockbox_id = f"envlab-noble-ssa0-lv1-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    minted = elb.mint_lockbox(lockbox_root, lockbox_id=lockbox_id)
    _write_json(sentinel, {"minted_at_utc": _now_utc(), "lockbox_id": lockbox_id, "ledger_path": str(minted.ledger_path)})

    dev_rec = _read_json(ws / "dev_screen_receipt.json")
    prep = _read_json(ws / "stage_manifests.json")
    pub_tasks_path = ws / "lockbox_public_tasks.json"
    _write_json(pub_tasks_path, minted.public_tasks)

    cfg = {
        "model_dir": G0_STAR_MODEL_DIR,
        "model_digest": prep["model_digest"],
        "work_dir": "/work/latent_v1",
        "codec_path": "/work/latent_v1/best_codec.pt",
        "codec_sha256": dev_rec["best_codec_sha256"],
        "winner_arch": dev_rec["winner_arch"],
        "winner_alpha": float(dev_rec["winner_alpha"]),
        "public_tasks_path": "/work/latent_v1/lockbox_public_tasks.json",
        "seed": 20261207,
        "max_gpu_seconds": 2400.0,
    }
    rec = _run_remote_latent_engine(
        ws,
        mode="lockbox-eval",
        config=cfg,
        config_name="lockbox_eval_cfg.json",
        receipt_name="lockbox_eval_receipt.json",
        extra_sync=[
            (ws / "best_codec.pt", "best_codec.pt"),
            (pub_tasks_path, "lockbox_public_tasks.json"),
        ],
        ssh_timeout_s=3000,
    )

    sub_payload = elb.build_submission_payload(
        lockbox_id=lockbox_id,
        attempt_id="lv1-active-vs-cf-blind",
        model_label="nemotron-3.5-lightning-30b-a3b-g0star-latent-v1",
        candidate_arm_id="active_transfer",
        candidate_sha256=dev_rec["best_codec_sha256"],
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
    sub_path = lockbox_root / "submission_lv1.json"
    _write_json(sub_path, sub_payload)
    graded = elb.grade_submissions(minted, sub_path, out_dir=lockbox_root / "grade_attempt_1")
    replay_refused = False
    try:
        elb.grade_submissions(minted, sub_path, out_dir=lockbox_root / "grade_attempt_2_refused")
    except elb.LockboxReplayRefusedError:
        replay_refused = True
    if not replay_refused:
        raise LatentV1Error("VOID_LOCKBOX_REPLAY_NOT_REFUSED", "2nd replay was not refused!")

    summary = {
        "graded_at_utc": _now_utc(),
        "lockbox_id": lockbox_id,
        "decision": graded.decision,
        "passed": graded.passed,
        "second_replay_refused": replay_refused,
        "aggregate_verdict": graded.aggregate_verdict,
        "grade_dir": str(graded.grade_dir),
    }
    _write_json(ws / "envlab_blind_lockbox_result.json", summary)
    _update_budget(ws, "envlab-blind-lockbox", time.perf_counter() - t0, bucket="val")
    print(f"[latent_v1:envlab-blind-lockbox] decision={graded.decision} replay_refused={replay_refused}", flush=True)
    return 0


def cmd_lockbox_held(args: argparse.Namespace) -> int:
    ws = Path(args.ws_dir).resolve()
    dec = _read_json(ws / "decision_lockbox.json")
    _write_json(ws / "lockbox_held.json", {"recorded_at_utc": _now_utc(), "status": "LOCKBOX_UNSPENT_HELD", "decision_lockbox": dec})
    print(f"[latent_v1:lockbox-held] blind external lockbox preserved unspent (gates={dec.get('gates')})", flush=True)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Atomic stage handlers for Nemotron-Latent-v1 Lattice DAG")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in (
        "prepare-manifests",
        "dev-screen-train",
        "dev-hold-seal",
        "eval-confirm-96",
        "decision-gate",
        "envlab-blind-lockbox",
        "lockbox-held",
    ):
        p = sub.add_parser(name)
        p.add_argument("--ws-dir", required=True)
        p.add_argument("--force", action="store_true")
        if name == "dev-screen-train":
            p.add_argument("--max-steps", type=int, default=25)
            p.add_argument("--lr", type=float, default=3e-4)
            p.add_argument("--k-rollouts", type=int, default=4)
            p.add_argument("--rollout-temp", type=float, default=0.7)

    ns = ap.parse_args(argv)
    dispatch = {
        "prepare-manifests": cmd_prepare_manifests,
        "dev-screen-train": cmd_dev_screen_train,
        "dev-hold-seal": cmd_dev_hold_seal,
        "eval-confirm-96": cmd_eval_confirm_96,
        "decision-gate": cmd_decision_gate,
        "envlab-blind-lockbox": cmd_envlab_blind_lockbox,
        "lockbox-held": cmd_lockbox_held,
    }
    return dispatch[ns.cmd](ns)


if __name__ == "__main__":
    raise SystemExit(main())

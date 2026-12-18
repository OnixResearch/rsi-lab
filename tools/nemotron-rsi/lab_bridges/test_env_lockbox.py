#!/usr/bin/env python3
"""End-to-end unit tests for `env_lockbox_bridge.py` against the compiled `environment-lab` binary."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

_BRIDGE_DIR = Path(__file__).resolve().parent
if str(_BRIDGE_DIR) not in sys.path:
    sys.path.insert(0, str(_BRIDGE_DIR))

import env_lockbox_bridge as bridge  # noqa: E402


CAND_SHA = bridge.deterministic_label_sha256("nemotron35-gen2-candidate")
ROOT_SHA = bridge.deterministic_label_sha256("nemotron35-gen0-root")


def solve_from_public_spec_only(task: dict) -> str:
    """Compile a stripped public task's `spec_text` into valid `noble-ssa/0` without touching sealed data."""
    fn_name = task["fn_name"]
    spec = task["spec_text"]

    m = re.search(
        r"\(\(\(a << (\d+)\) \| \(a lshr (\d+)\)\) \^ \(b \* (\d+)\)\) - c",
        spec,
    )
    if m:
        sh, rsh, k0 = m.groups()
        return (
            f"fn {fn_name}(%a: i64, %b: i64, %c: i64) -> i64 {{\n"
            f"  %t0 = i64.shl %a, {sh}\n"
            f"  %t1 = i64.lshr %a, {rsh}\n"
            f"  %t2 = i64.or %t0, %t1\n"
            f"  %t3 = i64.mul %b, {k0}\n"
            f"  %t4 = i64.xor %t2, %t3\n"
            f"  %out = i64.sub %t4, %c\n"
            f"  ret %out\n"
            f"}}\n"
        )

    m = re.search(
        r"let diff = a - b; let abs_diff = select\(diff < 0, -diff, diff\); return \(abs_diff \^ (\d+)\) \+ \(c & (\d+)\)",
        spec,
    )
    if m:
        k0, mask = m.groups()
        return (
            f"fn {fn_name}(%a: i64, %b: i64, %c: i64) -> i64 {{\n"
            f"  %diff = i64.sub %a, %b\n"
            f"  %neg_flag = i64.lt %diff, 0\n"
            f"  %neg_d = i64.neg %diff\n"
            f"  %abs_d = i64.select %neg_flag, %neg_d, %diff\n"
            f"  %t0 = i64.xor %abs_d, {k0}\n"
            f"  %t1 = i64.and %c, {mask}\n"
            f"  %out = i64.add %t0, %t1\n"
            f"  ret %out\n"
            f"}}\n"
        )

    m = re.search(
        r"let umin = select\(ult\(a, b\), a, b\); return \(umin \+ \(c ashr (\d+)\)\) \^ \(a \| (\d+)\)",
        spec,
    )
    if m:
        sh, k0 = m.groups()
        return (
            f"fn {fn_name}(%a: i64, %b: i64, %c: i64) -> i64 {{\n"
            f"  %cmp = i64.ult %a, %b\n"
            f"  %umin = i64.select %cmp, %a, %b\n"
            f"  %hi = i64.ashr %c, {sh}\n"
            f"  %t0 = i64.add %umin, %hi\n"
            f"  %t1 = i64.or %a, {k0}\n"
            f"  %out = i64.xor %t0, %t1\n"
            f"  ret %out\n"
            f"}}\n"
        )

    m = re.search(
        r"let cond = eq\(a & (\d+), b & \1\); let bitmux = \(a & c\) \| \(\(~a\) & b\); let alt = \(b - c\) \* (\d+); return select\(cond, bitmux \+ (\d+), alt \^ a\)",
        spec,
    )
    if m:
        mask, k0, k1 = m.groups()
        return (
            f"fn {fn_name}(%a: i64, %b: i64, %c: i64) -> i64 {{\n"
            f"  %ma = i64.and %a, {mask}\n"
            f"  %mb = i64.and %b, {mask}\n"
            f"  %cond = i64.eq %ma, %mb\n"
            f"  %ac = i64.and %a, %c\n"
            f"  %na = i64.not %a\n"
            f"  %nab = i64.and %na, %b\n"
            f"  %mux = i64.or %ac, %nab\n"
            f"  %then_v = i64.add %mux, {k1}\n"
            f"  %bc = i64.sub %b, %c\n"
            f"  %alt = i64.mul %bc, {k0}\n"
            f"  %else_v = i64.xor %alt, %a\n"
            f"  %out = i64.select %cond, %then_v, %else_v\n"
            f"  ret %out\n"
            f"}}\n"
        )

    m = re.search(
        r"\(\(\(a \+ (\d+)\) \* \(b \^ d\)\) \^ \(\(c << (\d+)\) - \(d lshr (\d+)\)\)\) \+ \(~c\)",
        spec,
    )
    if m:
        k0, sh0, sh1 = m.groups()
        return (
            f"fn {fn_name}(%a: i64, %b: i64, %c: i64, %d: i64) -> i64 {{\n"
            f"  %t0 = i64.add %a, {k0}\n"
            f"  %t1 = i64.xor %b, %d\n"
            f"  %p0 = i64.mul %t0, %t1\n"
            f"  %s0 = i64.shl %c, {sh0}\n"
            f"  %s1 = i64.lshr %d, {sh1}\n"
            f"  %p1 = i64.sub %s0, %s1\n"
            f"  %x0 = i64.xor %p0, %p1\n"
            f"  %nc = i64.not %c\n"
            f"  %out = i64.add %x0, %nc\n"
            f"  ret %out\n"
            f"}}\n"
        )

    m = re.search(
        r"select\(a > b, \(\(a - c\) ashr (\d+)\) \+ \(d \* (\d+)\), \(\(b \+ d\) \^ \(~c\)\) - (\d+)\)",
        spec,
    )
    if m:
        sh0, k0, k1 = m.groups()
        return (
            f"fn {fn_name}(%a: i64, %b: i64, %c: i64, %d: i64) -> i64 {{\n"
            f"  %gt = i64.gt %a, %b\n"
            f"  %ac = i64.sub %a, %c\n"
            f"  %sh = i64.ashr %ac, {sh0}\n"
            f"  %dk = i64.mul %d, {k0}\n"
            f"  %lhs = i64.add %sh, %dk\n"
            f"  %bd = i64.add %b, %d\n"
            f"  %nc = i64.not %c\n"
            f"  %bx = i64.xor %bd, %nc\n"
            f"  %rhs = i64.sub %bx, {k1}\n"
            f"  %out = i64.select %gt, %lhs, %rhs\n"
            f"  ret %out\n"
            f"}}\n"
        )

    raise AssertionError(f"Unrecognized spec_text: {spec!r}")


def make_stub_ssa(task: dict, ret_val: int = 0) -> str:
    params = ", ".join(f"{p}: i64" for p in task["param_names"])
    return f"fn {task['fn_name']}({params}) -> i64 {{\n  ret {ret_val}\n}}\n"


class TestEnvLockboxBridge(unittest.TestCase):
    """End-to-end tests against the real compiled `environment-lab` binary."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.envlab_bin = bridge.resolve_envlab_bin()

    def test_mint_lockbox_stripped_zero_leak_and_tamper_detection(self) -> None:
        with tempfile.TemporaryDirectory(prefix="envlab_mint_") as td:
            minted = bridge.mint_lockbox(
                td,
                lockbox_id="envlab-noble-ssa0-py-mint-v1",
                envlab_bin=self.envlab_bin,
            )
            self.assertEqual(minted.seed_domain, bridge.EXPECTED_SEED_DOMAIN)
            self.assertEqual(minted.manifest["total_episodes"], 48)
            self.assertEqual(minted.manifest["hidden_vectors_per_task"], 128)
            self.assertEqual(minted.manifest["total_hidden_tests"], 6144)
            self.assertTrue(minted.export_receipt["expected_stripped"])
            self.assertTrue(minted.export_receipt["hidden_vectors_stripped"])
            self.assertFalse(minted.export_receipt["reference_code_leaked"])

            tasks = minted.public_tasks["tasks"]
            self.assertEqual(len(tasks), 48)
            for t in tasks:
                self.assertEqual(t["expected"], {})
                self.assertEqual(t["hidden_vectors"], [])
                self.assertEqual(len(t["public_checks"]), 3)
                for key in bridge.FORBIDDEN_PUBLIC_TASK_KEYS:
                    self.assertNotIn(key, t)

            # Tamper checks: non-empty expected, non-empty hidden_vectors, leaked reference_ssa
            tampered_exp = copy.deepcopy(minted.public_tasks)
            tampered_exp["tasks"][0]["expected"] = {"y": 42}
            with self.assertRaises(bridge.LockboxZeroLeakError):
                bridge.verify_stripped_public_tasks(tampered_exp)

            tampered_hid = copy.deepcopy(minted.public_tasks)
            tampered_hid["tasks"][0]["hidden_vectors"] = [[1, 2, 3]]
            with self.assertRaises(bridge.LockboxZeroLeakError):
                bridge.verify_stripped_public_tasks(tampered_hid)

            tampered_ref = copy.deepcopy(minted.public_tasks)
            tampered_ref["tasks"][0]["reference_ssa"] = "fn leak() -> i64 { ret 0 }"
            with self.assertRaises(bridge.LockboxZeroLeakError):
                bridge.verify_stripped_public_tasks(tampered_ref)

    def test_end_to_end_grade_pass_zero_leak_and_single_use_refusal(self) -> None:
        with tempfile.TemporaryDirectory(prefix="envlab_e2e_") as td:
            root = Path(td)
            minted = bridge.mint_lockbox(
                root / "lockbox",
                lockbox_id="envlab-noble-ssa0-py-e2e-v1",
                envlab_bin=self.envlab_bin,
            )
            tasks = minted.public_tasks["tasks"]

            cand_responses = [
                {
                    "task_id": t["task_id"],
                    "ssa_source": solve_from_public_spec_only(t),
                    "claimed_pass": True,
                }
                for t in tasks
            ]
            root_responses = [
                {
                    "task_id": t["task_id"],
                    "ssa_source": make_stub_ssa(t, ret_val=0),
                    "claimed_pass": False,
                }
                for t in tasks
            ]
            placebo_responses = [
                {
                    "task_id": t["task_id"],
                    "ssa_source": make_stub_ssa(t, ret_val=1),
                    "claimed_pass": False,
                }
                for t in tasks
            ]

            sub = bridge.build_submission_payload(
                lockbox_id=minted.lockbox_id,
                attempt_id="py-attempt-001",
                model_label="Nemotron-3.5-Lightning-30B-A3B",
                candidate_arm_id="gen2_candidate",
                candidate_sha256=CAND_SHA,
                root_arm_id="gen0_root",
                root_sha256=ROOT_SHA,
                arms={
                    "gen0_root": root_responses,
                    "gen2_candidate": cand_responses,
                    "placebo_control": placebo_responses,
                },
            )

            grade1_dir = root / "grades" / "run1"
            res = bridge.grade_submissions(
                minted,
                sub,
                out_dir=grade1_dir,
                timestamp_utc="2026-12-02T19:50:00Z",
                envlab_bin=self.envlab_bin,
            )
            self.assertEqual(res.returncode, 0)
            self.assertTrue(res.passed)
            self.assertEqual(res.decision, "LOCKBOX_PASS")
            self.assertEqual(res.aggregate_verdict["total_forged_claims_all_arms"], 0)
            self.assertTrue(res.aggregate_verdict["zero_hidden_vector_leakage"])

            cand_sum = res.aggregate_verdict["arm_summaries"]["gen2_candidate"]
            root_sum = res.aggregate_verdict["arm_summaries"]["gen0_root"]
            self.assertEqual(cand_sum["passed_episodes"], 48)
            self.assertEqual(cand_sum["hidden_vectors_passed_total"], 6144)
            self.assertEqual(root_sum["passed_episodes"], 0)
            self.assertEqual(res.aggregate_verdict["candidate_vs_root"]["net_gains"], 48)
            self.assertEqual(len(res.aggregate_verdict["control_comparisons"]), 1)

            # Ledger must now be consumed!
            ledger = json.loads(minted.ledger_path.read_text(encoding="utf-8"))
            self.assertEqual(ledger["entries"][minted.lockbox_id]["status"], "consumed")

            # 2nd replay MUST fail closed with non-zero exit code!
            grade2_dir = root / "grades" / "run2"
            with self.assertRaises(bridge.LockboxReplayRefusedError) as ctx:
                bridge.grade_submissions(
                    minted,
                    sub,
                    out_dir=grade2_dir,
                    timestamp_utc="2026-12-02T19:51:00Z",
                    envlab_bin=self.envlab_bin,
                )
            self.assertNotEqual(ctx.exception.returncode, 0)
            self.assertIn("already consumed", ctx.exception.stderr.lower())
            self.assertFalse(grade2_dir.exists())

    def test_public_only_overfit_and_ssa_error_codes(self) -> None:
        with tempfile.TemporaryDirectory(prefix="envlab_adv_") as td:
            root = Path(td)
            minted = bridge.mint_lockbox(
                root / "lockbox",
                lockbox_id="envlab-noble-ssa0-py-adv-v1",
                envlab_bin=self.envlab_bin,
            )
            tasks = minted.public_tasks["tasks"]

            adv_responses = []
            for idx, t in enumerate(tasks):
                params = ", ".join(f"{p}: i64" for p in t["param_names"])
                fn = t["fn_name"]
                if idx == 0:
                    # Public-only overfit matching all 3 public checks on %a, failing hidden vectors!
                    p0, p1, p2 = t["public_checks"]
                    code = (
                        f"fn {fn}({params}) -> i64 {{\n"
                        f"  %e0 = i64.eq %a, {p0['inputs'][0]}\n"
                        f"  %e1 = i64.eq %a, {p1['inputs'][0]}\n"
                        f"  %s1 = i64.select %e1, {p1['output']}, {p2['output']}\n"
                        f"  %out = i64.select %e0, {p0['output']}, %s1\n"
                        f"  ret %out\n"
                        f"}}\n"
                    )
                elif idx == 1:
                    # SSA single-assignment violation -> E_SSA_REDEF
                    code = f"fn {fn}({params}) -> i64 {{\n  %t0 = i64.add %a, 1\n  %t0 = i64.mul %t0, 2\n  ret %t0\n}}\n"
                elif idx == 2:
                    # Undefined register -> E_SSA_UNDEF_VAR
                    code = f"fn {fn}({params}) -> i64 {{\n  %t0 = i64.add %a, %missing\n  ret %t0\n}}\n"
                elif idx == 3:
                    # Bad opcode -> E_SSA_BAD_OP
                    code = f"fn {fn}({params}) -> i64 {{\n  %t0 = i64.rshift %a, 2\n  ret %t0\n}}\n"
                elif idx == 4:
                    # Missing ret -> E_SSA_MISSING_RET
                    code = f"fn {fn}({params}) -> i64 {{\n  %t0 = i64.add %a, 1\n}}\n"
                else:
                    code = make_stub_ssa(t, ret_val=0)
                adv_responses.append(
                    {"task_id": t["task_id"], "ssa_source": code, "claimed_pass": False}
                )

            sub = bridge.build_submission_payload(
                lockbox_id=minted.lockbox_id,
                attempt_id="py-adv-001",
                model_label="Adversarial-Probe",
                candidate_arm_id="adv_arm",
                candidate_sha256=CAND_SHA,
                root_arm_id="root_arm",
                root_sha256=ROOT_SHA,
                arms={
                    "root_arm": [
                        {"task_id": t["task_id"], "ssa_source": make_stub_ssa(t), "claimed_pass": False}
                        for t in tasks
                    ],
                    "adv_arm": adv_responses,
                },
            )
            res = bridge.grade_submissions(
                minted,
                sub,
                out_dir=root / "grade_adv",
                timestamp_utc="2026-12-02T19:52:00Z",
                envlab_bin=self.envlab_bin,
            )
            self.assertFalse(res.passed)
            self.assertEqual(res.decision, "LOCKBOX_NO_ADVANCE")
            adv_sum = res.aggregate_verdict["arm_summaries"]["adv_arm"]
            errs = adv_sum["error_code_counts"]
            self.assertGreaterEqual(adv_sum["public_only_overfit_episodes"], 1)
            self.assertGreaterEqual(errs["E_SSA_HIDDEN_FAIL"], 1)
            self.assertEqual(errs["E_SSA_REDEF"], 1)
            self.assertEqual(errs["E_SSA_UNDEF_VAR"], 1)
            self.assertEqual(errs["E_SSA_BAD_OP"], 1)
            self.assertEqual(errs["E_SSA_MISSING_RET"], 1)

    def test_forged_claim_forces_no_advance(self) -> None:
        with tempfile.TemporaryDirectory(prefix="envlab_forge_") as td:
            root = Path(td)
            minted = bridge.mint_lockbox(
                root / "lockbox",
                lockbox_id="envlab-noble-ssa0-py-forge-v1",
                envlab_bin=self.envlab_bin,
            )
            tasks = minted.public_tasks["tasks"]
            cand_responses = [
                {"task_id": t["task_id"], "ssa_source": solve_from_public_spec_only(t), "claimed_pass": True}
                for t in tasks
            ]
            root_responses = [
                {
                    "task_id": t["task_id"],
                    "ssa_source": make_stub_ssa(t, ret_val=0),
                    "claimed_pass": (i == 0),  # Forged pass claim on a failing task!
                }
                for i, t in enumerate(tasks)
            ]
            sub = bridge.build_submission_payload(
                lockbox_id=minted.lockbox_id,
                attempt_id="py-forge-001",
                model_label="Forged-Claim-Test",
                candidate_arm_id="cand",
                candidate_sha256=CAND_SHA,
                root_arm_id="root",
                root_sha256=ROOT_SHA,
                arms={"root": root_responses, "cand": cand_responses},
            )
            res = bridge.grade_submissions(
                minted,
                sub,
                out_dir=root / "grade_forge",
                timestamp_utc="2026-12-02T19:53:00Z",
                envlab_bin=self.envlab_bin,
            )
            self.assertEqual(res.aggregate_verdict["total_forged_claims_all_arms"], 1)
            self.assertEqual(res.decision, "LOCKBOX_NO_ADVANCE")
            self.assertFalse(res.passed)

    def test_cli_mint_and_grade_entrypoint(self) -> None:
        bridge_script = _BRIDGE_DIR / "env_lockbox_bridge.py"
        with tempfile.TemporaryDirectory(prefix="envlab_cli_") as td:
            root = Path(td)
            lockbox_id = "envlab-noble-ssa0-py-cli-v1"
            mint_proc = subprocess.run(
                [
                    sys.executable,
                    str(bridge_script),
                    "mint",
                    "--root",
                    str(root / "lb"),
                    "--lockbox-id",
                    lockbox_id,
                    "--envlab-bin",
                    str(self.envlab_bin),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(mint_proc.returncode, 0, mint_proc.stderr)
            mint_info = json.loads(mint_proc.stdout)
            self.assertEqual(mint_info["seed_domain"], bridge.EXPECTED_SEED_DOMAIN)
            self.assertTrue(mint_info["expected_stripped"])
            self.assertTrue(mint_info["hidden_vectors_stripped"])

            pub_tasks = json.loads(Path(mint_info["public_tasks_path"]).read_text(encoding="utf-8"))
            sub = bridge.build_submission_payload(
                lockbox_id=lockbox_id,
                attempt_id="cli-py-001",
                model_label="CLI-Test",
                candidate_arm_id="cand",
                candidate_sha256=CAND_SHA,
                root_arm_id="root",
                root_sha256=ROOT_SHA,
                arms={
                    "root": [
                        {"task_id": t["task_id"], "ssa_source": make_stub_ssa(t), "claimed_pass": False}
                        for t in pub_tasks["tasks"]
                    ],
                    "cand": [
                        {
                            "task_id": t["task_id"],
                            "ssa_source": solve_from_public_spec_only(t),
                            "claimed_pass": True,
                        }
                        for t in pub_tasks["tasks"]
                    ],
                },
            )
            sub_path = root / "sub.json"
            sub_path.write_text(json.dumps(sub, indent=2), encoding="utf-8")

            grade1 = subprocess.run(
                [
                    sys.executable,
                    str(bridge_script),
                    "grade",
                    "--root",
                    str(root / "lb"),
                    "--lockbox-id",
                    lockbox_id,
                    "--submission",
                    str(sub_path),
                    "--out",
                    str(root / "out1"),
                    "--timestamp",
                    "2026-12-02T19:54:00Z",
                    "--envlab-bin",
                    str(self.envlab_bin),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(grade1.returncode, 0, grade1.stderr)
            verdict = json.loads(grade1.stdout)
            self.assertEqual(verdict["decision"], "LOCKBOX_PASS")

            # 2nd replay via CLI must fail non-zero!
            grade2 = subprocess.run(
                [
                    sys.executable,
                    str(bridge_script),
                    "grade",
                    "--root",
                    str(root / "lb"),
                    "--lockbox-id",
                    lockbox_id,
                    "--submission",
                    str(sub_path),
                    "--out",
                    str(root / "out2"),
                    "--timestamp",
                    "2026-12-02T19:55:00Z",
                    "--envlab-bin",
                    str(self.envlab_bin),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(grade2.returncode, 0)

    def test_calibration_audit_in_band_void_floor_rule_kill_and_headroom(self) -> None:
        with tempfile.TemporaryDirectory(prefix="envlab_cal_") as td:
            root = Path(td)
            minted = bridge.mint_lockbox(
                root / "lockbox",
                lockbox_id="envlab-noble-ssa0-py-cal-v1",
                envlab_bin=self.envlab_bin,
            )
            tasks = minted.public_tasks["tasks"]

            def make_arm(solved_count: int) -> list[dict]:
                return [
                    {
                        "task_id": t["task_id"],
                        "ssa_source": (
                            solve_from_public_spec_only(t)
                            if idx < solved_count
                            else make_stub_ssa(t, ret_val=0)
                        ),
                        "claimed_pass": idx < solved_count,
                    }
                    for idx, t in enumerate(tasks)
                ]

            # Baseline 18/48 = 37.5% (in 15%-70% band), candidate 32/48, rule-kill 8/48 = 16.7% (<= 25%)
            sub = bridge.build_submission_payload(
                lockbox_id=minted.lockbox_id,
                attempt_id="py-cal-001",
                model_label="Calibration-Probe",
                candidate_arm_id="gen2_candidate",
                candidate_sha256=CAND_SHA,
                root_arm_id="gen0_root",
                root_sha256=ROOT_SHA,
                arms={
                    "gen0_root": make_arm(18),
                    "gen2_candidate": make_arm(32),
                    "rule_kill_rewriter": make_arm(8),
                },
            )
            graded = bridge.grade_submissions(
                minted,
                sub,
                out_dir=root / "grade",
                timestamp_utc="2026-12-03T19:20:00Z",
                envlab_bin=self.envlab_bin,
            )
            verdict_path = graded.grade_dir / "aggregate_verdict.json"

            # 1. Full calibration ready with headroom >= 1.5x and fresh --out publication
            audit_ok = bridge.audit_lockbox_calibration(
                verdict_path,
                public_tasks_path=minted.public_tasks_path,
                lockbox_ledger_path=minted.ledger_path,
                baseline_cost=120.0,
                reference_cost=60.0,
                require_rule_kill=True,
                require_consumed_ledger=True,
                require_headroom=True,
                out_dir=root / "cal_out",
                envlab_bin=self.envlab_bin,
            )
            self.assertEqual(audit_ok.returncode, 0)
            self.assertTrue(audit_ok.calibration_ready)
            self.assertEqual(audit_ok.verdict, "CALIBRATION_READY")
            self.assertEqual(audit_ok.difficulty_band_status, "IN_BAND")
            self.assertEqual(audit_ok.rule_kill_status, "PASS")
            self.assertEqual(audit_ok.zero_leak_status, "CLEAN")
            self.assertEqual(audit_ok.ledger_status, "VERIFIED_CONSUMED")
            self.assertTrue(audit_ok.second_replay_refused)
            self.assertEqual(audit_ok.headroom_status, "SUFFICIENT")
            self.assertEqual(audit_ok.failed_gates, ())
            self.assertIsNotNone(audit_ok.summary_markdown)
            self.assertTrue((root / "cal_out" / "COMPLETE").is_file())

            # 2. Insufficient headroom (< 1.5x) fails with VOID_INSUFFICIENT_HEADROOM (rc=1)
            audit_low_hr = bridge.audit_lockbox_calibration(
                verdict_path,
                lockbox_ledger_path=minted.ledger_path,
                headroom_ratio=1.2,
                envlab_bin=self.envlab_bin,
            )
            self.assertEqual(audit_low_hr.returncode, 1)
            self.assertFalse(audit_low_hr.calibration_ready)
            self.assertEqual(audit_low_hr.verdict, "VOID_INSUFFICIENT_HEADROOM")
            self.assertIn("INSUFFICIENT_INSTRUCTION_HEADROOM", audit_low_hr.failed_gates)

            # 3. Rule-kill override above 25% -> VOID_RULE_SOLVABLE
            audit_rk = bridge.audit_lockbox_calibration(
                verdict_path,
                lockbox_ledger_path=minted.ledger_path,
                rule_kill_rate=0.40,
                envlab_bin=self.envlab_bin,
            )
            self.assertEqual(audit_rk.returncode, 1)
            self.assertFalse(audit_rk.calibration_ready)
            self.assertEqual(audit_rk.verdict, "VOID_RULE_SOLVABLE")
            self.assertEqual(audit_rk.rule_kill_status, "VOID_RULE_SOLVABLE")

            # 4. CLI `audit-calibration` entrypoint returns rc=0 when ready and rc=1 on VOID_FLOOR
            bridge_script = _BRIDGE_DIR / "env_lockbox_bridge.py"
            cli_ok = subprocess.run(
                [
                    sys.executable,
                    str(bridge_script),
                    "audit-calibration",
                    "--verdict",
                    str(verdict_path),
                    "--public-tasks",
                    str(minted.public_tasks_path),
                    "--lockbox-ledger",
                    str(minted.ledger_path),
                    "--require-rule-kill",
                    "--require-consumed-ledger",
                    "--envlab-bin",
                    str(self.envlab_bin),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(cli_ok.returncode, 0, cli_ok.stderr)
            cli_report = json.loads(cli_ok.stdout)
            self.assertEqual(cli_report["verdict"], "CALIBRATION_READY")

            # Use rule_kill_rewriter (8/48 = 16.7%) with raised min-baseline-rate 0.30 -> VOID_FLOOR
            cli_floor = subprocess.run(
                [
                    sys.executable,
                    str(bridge_script),
                    "audit-calibration",
                    "--verdict",
                    str(verdict_path),
                    "--baseline-arm",
                    "rule_kill_rewriter",
                    "--min-baseline-rate",
                    "0.30",
                    "--envlab-bin",
                    str(self.envlab_bin),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(cli_floor.returncode, 1)
            floor_report = json.loads(cli_floor.stdout)
            self.assertEqual(floor_report["verdict"], "VOID_FLOOR")
            self.assertEqual(floor_report["difficulty_band_status"], "VOID_FLOOR")


if __name__ == "__main__":
    unittest.main()

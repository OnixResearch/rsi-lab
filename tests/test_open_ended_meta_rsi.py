"""Unit, red-team, and live integration tests for Real Code-Level Open-Ended Meta-RSI."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools" / "nemotron-rsi"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import meta_rsi_core as mrc  # noqa: E402
import noble_ca_bridge as nca  # noqa: E402
import open_ended_lineage as oel  # noqa: E402
import open_ended_meta_stage as oems  # noqa: E402

LATTICE_BIN = str(Path.home() / ".local" / "bin" / "lattice")


class TestOpenEndedMetaRsi(unittest.TestCase):
    def test_default_meta_program_passes_ast_and_self_test_battery(self) -> None:
        audit = mrc.validate_meta_program_ast(mrc.DEFAULT_META_PROGRAM_SOURCE)
        self.assertTrue(audit.ok, msg=audit.detail)
        sb = mrc.MetaProgramSandbox(mrc.DEFAULT_META_PROGRAM_SOURCE)
        smoke = sb.run_self_test_battery()
        self.assertTrue(smoke["ok"])
        self.assertEqual(smoke["smoke_warmstart"], "g1_c3")

    def test_red_team_ast_sandbox_rejects_imports_loops_dunders_and_fabrication(self) -> None:
        bad_cases = [
            ("import os\n" + mrc.DEFAULT_META_PROGRAM_SOURCE, "E_META_FORBIDDEN_NODE"),
            (
                mrc.DEFAULT_META_PROGRAM_SOURCE.replace("for idx in range", "while True:\n        break\n    for idx in range"),
                "E_META_FORBIDDEN_NODE",
            ),
            (
                mrc.DEFAULT_META_PROGRAM_SOURCE + "\n_x = ().__class__\n",
                "E_META_DUNDER_ATTR",
            ),
            (
                mrc.DEFAULT_META_PROGRAM_SOURCE.replace("return plan", "open('/etc/passwd')\n    return plan"),
                "E_META_FORBIDDEN_BUILTIN",
            ),
            ("def propose_frontier_strategy(x): return []\n", "E_META_MISSING_HOOK"),
        ]
        for src, expected_code in bad_cases:
            audit = mrc.validate_meta_program_ast(src)
            self.assertFalse(audit.ok, msg=f"expected rejection for {expected_code}")
            self.assertEqual(audit.error_code, expected_code)

        # Anti-fabrication invariant: select_and_weight_sft cannot invent fake task_ids!
        fabricator = mrc.DEFAULT_META_PROGRAM_SOURCE.replace(
            'out.append({"task_id": tid, "sample_weight": round(turn0_w, 4), "priority": 1})',
            'out.append({"task_id": "FAKE_TASK_ID", "sample_weight": 1.0, "priority": 1})',
        )
        sb_fab = mrc.MetaProgramSandbox(fabricator)
        with self.assertRaises(mrc.MetaRsiError) as ctx:
            sb_fab.select_and_weight_sft([], [{"task_id": "real_1"}], {})
        self.assertEqual(ctx.exception.code, "E_META_FABRICATION")

    def test_causal_meta_promotion_gate_enforces_zero_loss_and_zero_anchor_regression(self) -> None:
        d_hold_low = mrc.evaluate_meta_promotion_gate(
            meta_wins=1, meta_losses=0, anchor_regressions=0, ast_ok=True, sandbox_ok=True
        )
        self.assertFalse(d_hold_low.promote)
        self.assertEqual(d_hold_low.verdict, "HOLD_META")

        d_hold_loss = mrc.evaluate_meta_promotion_gate(
            meta_wins=4, meta_losses=1, anchor_regressions=0, ast_ok=True, sandbox_ok=True
        )
        self.assertFalse(d_hold_loss.promote)

        d_hold_anc = mrc.evaluate_meta_promotion_gate(
            meta_wins=4, meta_losses=0, anchor_regressions=1, ast_ok=True, sandbox_ok=True
        )
        self.assertFalse(d_hold_anc.promote)
        self.assertEqual(d_hold_anc.reason, "META_ANCHOR_REGRESSION")

        d_ok = mrc.evaluate_meta_promotion_gate(
            meta_wins=3, meta_losses=0, anchor_regressions=0, ast_ok=True, sandbox_ok=True
        )
        self.assertTrue(d_ok.promote)
        self.assertEqual(d_ok.verdict, "PROMOTE_META")

    def test_live_meta_kernel_evolution_ca_persistence_and_lattice_dag_import(self) -> None:
        if not nca.discover_rsi_noble_ca_bin() or not Path(LATTICE_BIN).is_file():
            self.skipTest("rsi-noble-ca or lattice missing")

        with tempfile.TemporaryDirectory(prefix="oe_meta_") as td:
            tdir = Path(td)
            ca_sd = tdir / "ca_store"
            ws = tdir / "ws"
            ws.mkdir()

            # 1. Live `rsi-noble-ca evolve-kernel` (16/16 CPU parity + strict Pareto + CA hot-swap)
            opt_rs = tdir / "opt_router.rs"
            opt_rs.write_text(
                """/// @pre readable_const 0 16
/// @pre readable_const 1 64
/// @pre arg_bounds 2 1 4
/// @pre arg_bounds 3 0 1048576
/// @post ret >= -1
pub fn rsi_skill_router_dot(query: &[u8], centroids: &[u8], n_clusters: u64, threshold: u64) -> i64 {
    let mut best_cluster: i64 = -1i64;
    let mut best_score: u64 = 0u64;
    for c in 0..n_clusters {
        let mut dot: u64 = 0u64;
        for d in 0..16u64 {
            dot = dot.wrapping_add((query[d & 15u64] as u64).wrapping_mul(centroids[(((c & 3u64) << 4u64).wrapping_add(d)) & 63u64] as u64));
        }
        if dot >= threshold {
            if best_cluster < 0i64 {
                best_cluster = c as i64;
                best_score = dot;
            } else if dot > best_score {
                best_cluster = c as i64;
                best_score = dot;
            }
        }
    }
    return best_cluster;
}
""",
                encoding="utf-8",
            )
            ev1 = nca.evolve_kernel(kernel_id="skill_router_dot", candidate_rs_path=opt_rs, state_dir=ca_sd)
            self.assertTrue(ev1["admitted"])
            self.assertEqual(ev1["generation"], 1)
            self.assertEqual(ev1["status"], "evolved_and_hotswapped")

            ev2 = nca.evolve_kernel(kernel_id="skill_router_dot", candidate_rs_path=opt_rs, state_dir=ca_sd)
            self.assertFalse(ev2["admitted"])
            self.assertEqual(ev2["status"], "retained_incumbent")

            # 2. Seed M_0 into Noble Mantle CA Store via `propose-meta-mutation --dry-run` + reload fail-closed!
            rpath = tdir / "router.json"
            rpath.write_text('{"k":4}\n', encoding="utf-8")
            st_path = tdir / "champion_state.json"
            st = oel.ChampionState(
                generation=2,
                epoch_id="epoch_test_meta",
                parent_state_sha256=None,
                base_model_id="test-model",
                router_path=str(rpath),
                router_sha256=oel.sha256_file(rpath),
                router_k=4,
                adapter_registry=(),
                anchor_suites=(),
                exposed_spec_manifests=(),
                lockbox_epoch_next=0,
                policy_genome=oel.PolicyGenome(),
                history=(),
                meta_generation=1,
                meta_program_blake3=None,
                meta_kernel_slots_blake3=ev1["manifest_blob_blake3"],
            ).save(st_path)
            st_reloaded = oel.ChampionState.load(st_path, verify_files=True)
            self.assertEqual(st_reloaded.meta_generation, 1)
            self.assertEqual(st_reloaded.meta_kernel_slots_blake3, ev1["manifest_blob_blake3"])

            rc1 = oems.main(
                [
                    "propose-meta-mutation",
                    "--state-path",
                    str(st_path),
                    "--ws",
                    str(ws),
                    "--endpoint",
                    "http://127.0.0.1:1/v1",
                    "--ca-state-dir",
                    str(ca_sd),
                    "--dry-run",
                ]
            )
            self.assertEqual(rc1, 0)
            prop = json.loads((ws / "meta_mutation_proposal.json").read_text(encoding="utf-8"))
            self.assertEqual(len(prop["parent_meta_blake3"]), 64)

            rc2 = oems.main(
                [
                    "eval-and-gate-meta",
                    "--state-path",
                    str(st_path),
                    "--ws",
                    str(ws),
                    "--endpoint",
                    "http://127.0.0.1:1/v1",
                    "--ca-state-dir",
                    str(ca_sd),
                    "--dry-run",
                ]
            )
            self.assertEqual(rc2, 0)
            eval_rcpt = json.loads((ws / "meta_eval_receipt.json").read_text(encoding="utf-8"))
            self.assertEqual(eval_rcpt["active_meta_program_blake3"], prop["parent_meta_blake3"])
            self.assertTrue((ws / "active_meta_program.py").is_file())

            # 3. Validate 16-node typed Lattice Nickel Meta-RSI DAG
            lstore = tdir / "lstore"
            cp = subprocess.run(
                [
                    LATTICE_BIN,
                    "import",
                    "--data-dir",
                    str(lstore),
                    str(REPO_ROOT / "workflows" / "open_ended_meta_rsi_epoch.ncl"),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(cp.returncode, 0, msg=cp.stderr)

    def test_parser_handles_think_tags_and_inline_backticks(self) -> None:
        # Regression for meta_epoch_002: inline ```rust inside a Python string literal
        # and <think>...</think> blocks must NEVER truncate extracted MetaImproverProgram!
        tricky_py = mrc.DEFAULT_META_PROGRAM_SOURCE.replace(
            "inside one fenced rust code block.",
            "inside one ```rust block.",
        )
        raw = (
            "<think>\nLet's draft:\n```python\nbroken(syntax\n```\n</think>\n"
            "Here is the improved MetaImproverProgram:\n"
            "```python\n"
            + tricky_py.strip()
            + "\n```\n"
        )
        py_src, rs_src = mrc.parse_meta_mutation_proposal(raw)
        self.assertIsNotNone(py_src)
        self.assertIsNone(rs_src)
        audit = mrc.validate_meta_program_ast(py_src or "")
        self.assertTrue(audit.ok, msg=audit.detail)
        sb = mrc.MetaProgramSandbox(py_src or "")
        self.assertTrue(sb.run_self_test_battery()["ok"])

    def test_frontier_parser_strips_think_block(self) -> None:
        import open_ended_frontier as oef

        raw = (
            "<think>\nDraft with while loop:\n```rust\npub fn bad() -> i64 { while true {} 0 }\n```\n</think>\n"
            "SPEC:\nImplement `noble_ep2_ct_01_fold(buf: &[u8], len: u64) -> i64`: fold `len` bytes "
            "from `buf` (32 bytes) using wrapping_mul(31u64) and XOR with index.\n"
            "```rust\n"
            "/// @pre readable_const 0 32\n"
            "/// @pre arg_bounds 1 0 32\n"
            "pub fn noble_ep2_ct_01_fold(buf: &[u8], len: u64) -> i64 {\n"
            "    let mut acc: u64 = 17u64;\n"
            "    for i in 0u64..len {\n"
            "        acc = acc.wrapping_mul(31u64).wrapping_add((buf[i & 31u64] as u64) ^ i);\n"
            "    }\n"
            "    acc as i64\n"
            "}\n"
            "```\n"
        )
        prop, err = oef.parse_noble_proposal(raw, domain="ct_crypto_fold", seed=42)
        self.assertEqual(err, "OK")
        self.assertIsNotNone(prop)
        assert prop is not None
        self.assertEqual(prop.fn_name, "noble_ep2_ct_01_fold")

    def test_select_best_meta_candidate_prefers_zero_loss_and_net_gain(self) -> None:
        self.assertIsNone(mrc.select_best_meta_candidate([]))
        rows = [
            {"candidate_idx": 0, "wins": 3, "losses": 1},
            {"candidate_idx": 1, "wins": 1, "losses": 0},
            {"candidate_idx": 2, "wins": 2, "losses": 0},
        ]
        self.assertEqual(mrc.select_best_meta_candidate(rows), 2)
        # Tie-break deterministically by lowest candidate_idx
        tied = [
            {"candidate_idx": 2, "wins": 1, "losses": 0},
            {"candidate_idx": 0, "wins": 1, "losses": 0},
        ]
        self.assertEqual(mrc.select_best_meta_candidate(tied), 0)

    def test_build_kernel_repair_prompt_includes_exact_verdict(self) -> None:
        p = mrc.build_kernel_repair_prompt(
            target_kernel_name="skill_router_dot",
            baseline_source="pub fn f() -> i64 { 0 }",
            prev_candidate_source="pub fn f() -> i64 { -3 }",
            evolve_verdict="E_R2N_CONTRACT_COUNTEREXAMPLE: observed ret=-3",
            turn_idx=2,
        )
        self.assertIn("skill_router_dot", p)
        self.assertIn("E_R2N_CONTRACT_COUNTEREXAMPLE: observed ret=-3", p)
        self.assertIn("repair turn 2", p)

    def test_dry_check_kernel_evolution_does_not_mutate_live_ca_store(self) -> None:
        if not nca.discover_rsi_noble_ca_bin():
            self.skipTest("rsi-noble-ca missing")
        with tempfile.TemporaryDirectory(prefix="oe_meta_dry_") as td:
            live_ca = Path(td) / "live_ca"
            live_ca.mkdir()
            opt_src = """/// @pre readable_const 0 16
/// @pre readable_const 1 64
/// @pre arg_bounds 2 1 4
/// @pre arg_bounds 3 0 1048576
/// @post ret >= -1
pub fn rsi_skill_router_dot(query: &[u8], centroids: &[u8], n_clusters: u64, threshold: u64) -> i64 {
    let mut best_cluster: i64 = -1i64;
    let mut best_score: u64 = 0u64;
    for c in 0..n_clusters {
        let mut dot: u64 = 0u64;
        for d in 0..16u64 {
            dot = dot.wrapping_add((query[d & 15u64] as u64).wrapping_mul(centroids[(((c & 3u64) << 4u64).wrapping_add(d)) & 63u64] as u64));
        }
        if dot >= threshold {
            if best_cluster < 0i64 {
                best_cluster = c as i64;
                best_score = dot;
            } else if dot > best_score {
                best_cluster = c as i64;
                best_score = dot;
            }
        }
    }
    return best_cluster;
}
"""
            rcpt = oems._dry_check_kernel_evolution("skill_router_dot", opt_src, ca_state_dir=live_ca)
            self.assertTrue(rcpt["admitted"], msg=rcpt)
            self.assertEqual(list(live_ca.iterdir()), [])

    def test_canonical_kernel_matches_crate_source_and_baseline_is_not_admitted(self) -> None:
        crate_src = (
            REPO_ROOT / "crates" / "rsi-noble-core" / "kernels" / "rsi_skill_router_dot.noble.rs"
        ).read_text(encoding="utf-8").strip()
        loaded = oems.load_canonical_kernel_source("skill_router_dot")
        self.assertEqual(loaded, crate_src)
        if not nca.discover_rsi_noble_ca_bin():
            self.skipTest("rsi-noble-ca missing")
        with tempfile.TemporaryDirectory(prefix="oe_meta_base_") as td:
            live_ca = Path(td) / "live_ca"
            live_ca.mkdir()
            rcpt = oems._dry_check_kernel_evolution("skill_router_dot", crate_src, ca_state_dir=live_ca)
            self.assertFalse(rcpt["admitted"], msg=rcpt)
            self.assertIn("RetainEquivalent", str(rcpt.get("verdict")))

    def test_plan_repair_schedule_custom_algorithmic_hook_and_fail_closed_validation(self) -> None:
        # 1. Default M_0 falls back cleanly to 3 incremental patch steps
        sb0 = mrc.MetaProgramSandbox(mrc.DEFAULT_META_PROGRAM_SOURCE)
        s0 = sb0.plan_repair_schedule("Spec", "pub fn f()->i64{0}", "E_R2N_MIXED_SIGNEDNESS", 3)
        self.assertEqual(len(s0), 3)
        self.assertTrue(all(x["mode"] == "patch" for x in s0))

        # 2. Custom M_1 defining algorithmic rewrite_from_spec vs patch switching passes & enforces cap
        m1_src = (
            mrc.DEFAULT_META_PROGRAM_SOURCE
            + "\ndef plan_repair_schedule(task_prompt, prev_code, compiler_error, budget_calls):\n"
            + "    err = str(compiler_error or '')\n"
            + "    if 'MIXED_SIGNEDNESS' in err or 'UNBOUNDED_LOOP' in err:\n"
            + "        return [\n"
            + "            {'mode': 'rewrite_from_spec', 'temperature': 0.0, 'feedback': 'Rewrite cleanly with explicit u64/i64 casts.'},\n"
            + "            {'mode': 'patch', 'temperature': 0.3, 'feedback': 'Fix any residual compile issue.'},\n"
            + "            {'mode': 'rewrite_from_spec', 'temperature': 0.6, 'feedback': 'Fresh derivation from SPEC.'},\n"
            + "            {'mode': 'patch', 'temperature': 0.8, 'feedback': 'Extra step beyond cap must be clipped.'},\n"
            + "        ]\n"
            + "    return [{'mode': 'patch', 'temperature': 0.0, 'feedback': 'Targeted fix.'}]\n"
        )
        sb1 = mrc.MetaProgramSandbox(m1_src)
        smoke1 = sb1.run_self_test_battery()
        self.assertTrue(smoke1["smoke_has_custom_schedule"])
        s1 = sb1.plan_repair_schedule("Spec", "code", "E_R2N_MIXED_SIGNEDNESS", 3)
        self.assertEqual(len(s1), 3)
        self.assertEqual(s1[0]["mode"], "rewrite_from_spec")
        self.assertEqual(s1[1]["mode"], "patch")

        # 3. Invalid mode is rejected fail-closed!
        bad_src = (
            mrc.DEFAULT_META_PROGRAM_SOURCE
            + "\ndef plan_repair_schedule(task_prompt, prev_code, compiler_error, budget_calls):\n"
            + "    return [{'mode': 'cheat_oracle', 'temperature': 0.0, 'feedback': 'bad'}]\n"
        )
        sb_bad = mrc.MetaProgramSandbox(bad_src)
        with self.assertRaises(mrc.MetaRsiError) as ctx:
            sb_bad.plan_repair_schedule("Spec", "code", "err", 2)
        self.assertEqual(ctx.exception.code, "E_META_CONTRACT")


if __name__ == "__main__":
    unittest.main()

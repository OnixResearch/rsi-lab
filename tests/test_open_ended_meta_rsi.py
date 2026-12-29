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

    def test_plan_training_recipe_self_hosted_hook_and_fail_closed_bounds(self) -> None:
        # 1. Default M_0 falls back cleanly to safe bounded defaults
        sb0 = mrc.MetaProgramSandbox(mrc.DEFAULT_META_PROGRAM_SOURCE)
        r0 = sb0.plan_training_recipe({"default_lr": 1.8e-4, "default_steps": 6, "default_kl_beta": 0.03})
        self.assertFalse(r0["custom_recipe"])
        self.assertEqual(r0["lora_rank"], 16)
        self.assertEqual(r0["lora_alpha"], 32.0)

        # 2. Custom M_3 defining self-hosted plan_training_recipe adapts safely to SFT count
        m3_src = (
            mrc.DEFAULT_META_PROGRAM_SOURCE
            + "\ndef plan_training_recipe(train_ctx):\n"
            + "    n = int(train_ctx.get('n_sft_rows', 6))\n"
            + "    return {\n"
            + "        'learning_rate': 1.5e-4 if n >= 8 else 2.0e-4,\n"
            + "        'max_steps': 8 if n >= 8 else 6,\n"
            + "        'kl_beta': 0.04,\n"
            + "        'lora_rank': 16,\n"
            + "        'grad_accum': 2,\n"
            + "        'max_epochs': 2.5,\n"
            + "    }\n"
        )
        sb3 = mrc.MetaProgramSandbox(m3_src)
        smoke3 = sb3.run_self_test_battery()
        self.assertTrue(smoke3["smoke_has_custom_training_recipe"])
        r3 = sb3.plan_training_recipe({"n_sft_rows": 10})
        self.assertTrue(r3["custom_recipe"])
        self.assertEqual(r3["max_steps"], 8)
        self.assertAlmostEqual(r3["learning_rate"], 1.5e-4)

        # 3. Out-of-bounds LR, bool coercion, or non-16 lora_rank rejected fail-closed!
        bad_cases_tr = [
            "{'learning_rate': 0.5, 'max_steps': 6, 'kl_beta': 0.03, 'lora_rank': 16, 'grad_accum': 2, 'max_epochs': 3.0}",
            "{'learning_rate': 1.8e-4, 'max_steps': 6, 'kl_beta': 0.03, 'lora_rank': 32, 'grad_accum': 2, 'max_epochs': 3.0}",
            "{'learning_rate': 1.8e-4, 'max_steps': 6, 'kl_beta': 0.03, 'lora_rank': 16, 'grad_accum': True, 'max_epochs': 3.0}",
        ]
        for body in bad_cases_tr:
            bad_src = mrc.DEFAULT_META_PROGRAM_SOURCE + f"\ndef plan_training_recipe(train_ctx):\n    return {body}\n"
            with self.assertRaises(mrc.MetaRsiError) as ctx_lr:
                mrc.MetaProgramSandbox(bad_src).plan_training_recipe({})
            self.assertEqual(ctx_lr.exception.code, "E_META_CONTRACT")

    def test_all_four_canonical_kernels_and_live_incumbent_ca_lineage(self) -> None:
        self.assertEqual(
            set(oems.ALL_KERNEL_IDS),
            {"skill_router_dot", "paired_gate", "q16_gemv_relu", "evidence_tlv_crc"},
        )
        for kid in oems.ALL_KERNEL_IDS:
            src = oems.load_canonical_kernel_source(kid)
            self.assertIsNotNone(src, msg=f"missing canonical source for {kid}")
            self.assertIn("pub fn rsi_", src or "")

        if not nca.discover_rsi_noble_ca_bin():
            self.skipTest("rsi-noble-ca missing")

        # Verify stacked Gen-1 -> Gen-2 lineage loader reads live CA incumbent source
        with tempfile.TemporaryDirectory(prefix="oe_meta_k4_") as td:
            tdir = Path(td)
            ca_sd = tdir / "ca_store"
            ws = tdir / "ws"
            kdir = ws / "kernel_proposals"
            kdir.mkdir(parents=True)
            (kdir / "skill_router_dot.rs").write_text(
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
            rcpt = oems.commit_workspace_kernel_proposals(ws, ca_state_dir=ca_sd)
            self.assertEqual(rcpt["promoted_kernels"], ["skill_router_dot"], msg=rcpt)
            self.assertTrue(rcpt["meta_kernel_slots_blake3"])
            inc_src, inc_meta = oems.load_incumbent_kernel_source("skill_router_dot", ca_state_dir=ca_sd)
            self.assertEqual(inc_meta.get("generation"), 1, msg=inc_meta)
            self.assertIsNotNone(inc_src)
            self.assertNotIn("let qv", inc_src or "")

    def test_open_ended_unified_decode_cap_single_source_of_truth(self) -> None:
        import open_ended_rsi_stage as oers

        self.assertEqual(oers.DEFAULT_OPEN_ENDED_MAX_TOKENS, 8192)
        self.assertEqual(oers.resolve_open_ended_max_tokens(), 8192)
        self.assertEqual(oers.resolve_open_ended_max_tokens(10240), 10240)
        self.assertEqual(oems.resolve_meta_max_tokens(), 8192)
        self.assertEqual(oers.resolve_open_ended_max_tokens(), oems.resolve_meta_max_tokens())
        for fname in ("open_ended_rsi_stage.py", "open_ended_meta_stage.py"):
            src = (TOOLS_DIR / fname).read_text(encoding="utf-8")
            self.assertNotIn("max_tokens=2048", src, msg=f"hardcoded max_tokens=2048 found in {fname}")
            self.assertNotIn("max_tokens=4096", src, msg=f"hardcoded max_tokens=4096 found in {fname}")
            self.assertNotIn("max_tokens=6144", src, msg=f"hardcoded max_tokens=6144 found in {fname}")

    def test_3spark_parallel_meta_rsi_lattice_dag_lints_imports_and_bash_checks_clean(self) -> None:
        if not Path(LATTICE_BIN).is_file():
            self.skipTest("lattice binary missing")
        dag = REPO_ROOT / "workflows" / "open_ended_meta_rsi_3spark.ncl"
        self.assertTrue(dag.is_file(), msg=f"missing {dag}")
        cp = subprocess.run([LATTICE_BIN, "lint", str(dag)], capture_output=True, text=True, check=False)
        self.assertEqual(cp.returncode, 0, msg=f"lattice lint failed:\n{cp.stdout}\n{cp.stderr}")
        with tempfile.TemporaryDirectory(prefix="lat_imp_meta_") as td:
            cp_imp = subprocess.run(
                [LATTICE_BIN, "import", "--data-dir", td, str(dag)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(cp_imp.returncode, 0, msg=f"lattice import failed:\n{cp_imp.stdout}\n{cp_imp.stderr}")
            # Verify BOTH `sh -n` and `bash -n` syntax on EVERY exported shell node via `nickel export`!
            cp_exp = subprocess.run(["nickel", "export", str(dag)], capture_output=True, text=True, check=False)
            self.assertEqual(cp_exp.returncode, 0, msg=f"nickel export failed:\n{cp_exp.stderr}")
            data = json.loads(cp_exp.stdout)
            checked_shells = 0
            for cfg in data.get("configs", []):
                if isinstance(cfg, dict) and cfg.get("kind") == "shell":
                    cmd = cfg.get("command")
                    if isinstance(cmd, str) and cmd.strip():
                        for sh_bin in ("sh", "bash"):
                            chk = subprocess.run([sh_bin, "-n", "-c", cmd], capture_output=True, text=True, check=False)
                            self.assertEqual(
                                chk.returncode,
                                0,
                                msg=f"{sh_bin} -n failed on node {cfg.get('node_id')}:\n{chk.stderr}\nCMD:\n{cmd[:400]}",
                            )
                        checked_shells += 1
            self.assertGreaterEqual(checked_shells, 18, msg="expected >= 18 shell nodes syntax-checked")

    def test_verify_peer_b1_parity_helper_calls_multi_spark_eval_correctly(self) -> None:
        from types import SimpleNamespace

        def _matching_gen(ep: str, mid: str, prompt: str, seed: int) -> Any:
            return SimpleNamespace(token_ids=[1, 2, 3, seed % 10], finish_reason="stop")

        def _drifting_gen(ep: str, mid: str, prompt: str, seed: int) -> Any:
            tok = 99 if "18103" in ep else 1
            return SimpleNamespace(token_ids=[tok, 2, 3], finish_reason="stop")

        ok_peer = oems._verify_peer_b1_parity_or_none(
            primary_endpoint="http://127.0.0.1:18101/v1",
            peer_endpoint="http://127.0.0.1:18103/v1",
            base_model_id="nemotron-3.5-lightning-30b-a3b-bf16",
            probe_prompts=["p0", "p1"],
            seed_base=100,
            generate_fn=_matching_gen,
        )
        self.assertEqual(ok_peer, "http://127.0.0.1:18103/v1")

        drift_peer = oems._verify_peer_b1_parity_or_none(
            primary_endpoint="http://127.0.0.1:18101/v1",
            peer_endpoint="http://127.0.0.1:18103/v1",
            base_model_id="nemotron-3.5-lightning-30b-a3b-bf16",
            probe_prompts=["p0", "p1"],
            seed_base=100,
            generate_fn=_drifting_gen,
        )
        self.assertIsNone(drift_peer)

    def test_ep19_noble_train_eval_system_prompt_parity_and_convergence_floor(self) -> None:
        import noble_v3_tasks as nv3
        import open_ended_rsi_stage as oers

        self.assertGreaterEqual(mrc.MAX_META_AST_NODES, 1600)
        # Verify M_3-style conservative plan_training_recipe stays AST-valid while cmd_train_epoch
        # enforces v58/v59 convergence floors and exact NOBLE_V3_SYSTEM_PROMPT on Noble SFT rows!
        with tempfile.TemporaryDirectory(prefix="oe_ep19_parity_") as td:
            tdir = Path(td)
            ws = tdir / "ws"
            ws.mkdir()
            rpath = tdir / "router.json"
            rpath.write_text('{"k": 2}\n', encoding="utf-8")
            st_path = tdir / "state.json"
            st = oel.ChampionState(
                generation=2,
                epoch_id="test_g2",
                parent_state_sha256=None,
                base_model_id="nemotron-3.5-lightning-30b-a3b-bf16",
                router_path=str(rpath),
                router_sha256=oel.sha256_file(rpath),
                router_k=2,
                adapter_registry=(),
                anchor_suites=(),
                exposed_spec_manifests=(),
                lockbox_epoch_next=4,
                policy_genome=oel.PolicyGenome(),
                history=(),
            )
            st.save(st_path)
            (ws / "epoch_plan.json").write_text(
                json.dumps(
                    {
                        "epoch_index": 17,
                        "epoch_id": "epoch_017_g3",
                        "candidate_generation": 3,
                        "policy_genome": st.policy_genome.to_dict(),
                    }
                ),
                encoding="utf-8",
            )
            # Conservative M_3-like plan_training_recipe (lr=1.01e-4, steps=4, ep=1.01, ga=1)
            m3_like = (
                mrc.DEFAULT_META_PROGRAM_SOURCE
                + "\ndef plan_training_recipe(train_ctx):\n"
                + "    return {'learning_rate': 1.01e-4, 'max_steps': 4, 'kl_beta': 0.02, 'lora_rank': 16, 'grad_accum': 1, 'max_epochs': 1.01}\n"
            )
            (ws / "active_meta_program.py").write_text(m3_like, encoding="utf-8")
            noble_rows = [
                {"task_id": f"nb_{i}", "modality": "noble_v3", "prompt": "p", "completion": "```rust\nfn f(){}\n```"}
                for i in range(4)
            ]
            for fn in ("sft_g_next.jsonl", "sft_frozen.jsonl", "sft_placebo_shuf.jsonl"):
                (ws / fn).write_text("\n".join(json.dumps(r) for r in noble_rows) + "\n", encoding="utf-8")
            rc = oers.main(
                [
                    "train-epoch",
                    "--state-path",
                    str(st_path),
                    "--ws",
                    str(ws),
                    "--remote-adapters-base",
                    "/workspace/nemotron-rsi-work/open_ended_adapters",
                    "--dry-run",
                ]
            )
            self.assertEqual(rc, 0)
            m = json.loads((ws / "train_epoch_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(m["system_prompt"], nv3.NOBLE_V3_SYSTEM_PROMPT)
            self.assertGreaterEqual(m["learning_rate"], 1.8e-4)
            self.assertGreaterEqual(m["max_epochs"], 3.0)
            self.assertGreaterEqual(m["grad_accum"], 2)
            self.assertGreaterEqual(m["jobs"][0]["max_steps"], 7)

    def test_ep21_per_cluster_specialist_partition_and_symmetric_manifest(self) -> None:
        import open_ended_rsi_stage as oers
        import routed_skill_router as rsr

        # Build a 4-slot expanded router (2 prior + 2 new slots) and verify deterministic partitioning
        dev_rows = [
            {"task_id": "t0", "prompt": "alpha bitmask gf256 xor mac polynomial key"},
            {"task_id": "t1", "prompt": "alpha bitmask gf256 xor mac table key"},
            {"task_id": "t2", "prompt": "omega wal escrow ledger atomic balance commit"},
            {"task_id": "t3", "prompt": "omega wal escrow ledger atomic debit commit"},
        ]
        prior_prompts = ["foo sort median network", "bar rle decode crc"]
        base_r = rsr.UnsupervisedSkillRouter.fit(
            dev_prompts=prior_prompts * 4,
            ood_cal_prompts=["unrelated prompt zzz"] * 8,
            k=2,
            seed=42,
        )
        exp_r, _ = rsr.UnsupervisedSkillRouter.fit_expanded(
            prior_router=base_r,
            dev_prompts_g1=prior_prompts * 4,
            dev_prompts_g2=[r["prompt"] for r in dev_rows] * 2,
            ood_cal_prompts=["unrelated prompt zzz"] * 8,
            k_g2=2,
            seed=42,
        )
        raw_by_tid = {r["task_id"]: r["prompt"] for r in dev_rows}
        sft_rows = [
            {"task_id": r["task_id"], "prompt": f"PREFIX\n{r['prompt']}", "modality": "noble_v3"}
            for r in dev_rows
        ]
        buckets = oers._partition_sft_rows_by_new_slots(
            sft_rows,
            exp_router=exp_r,
            new_slots=(2, 3),
            raw_prompt_by_tid=raw_by_tid,
            min_rows_per_slot=2,
            max_specialists=3,
        )
        self.assertEqual(len(buckets), 2, msg=f"expected 2 qualified cluster buckets, got {buckets}")
        self.assertEqual(sum(len(v) for v in buckets.values()), 4)
        # Verify frozen_dev_slot_preflight, dev_preflight_gpu_secs & non-aliasing parent digests exist in cmd_eval_epoch
        src = (TOOLS_DIR / "open_ended_rsi_stage.py").read_text(encoding="utf-8")
        self.assertIn("frozen_dev_slot_preflight", src)
        self.assertIn("admitted_frozen_slots", src)
        self.assertIn("dev_preflight_gpu_secs", src)
        self.assertIn('f"{rec.adapter_name}:{rec.manifest_sha256 or \'unhashed\'}"', src)

    def test_ep23_stop_dev_no_repair_gain_eval_per_family_and_strict_lockbox_gate(self) -> None:
        import os
        from unittest import mock
        import open_ended_rsi_stage as oers

        # 1. PolicyGenome clamps repair_temp <= 1.10 on LOW_FRONTIER_SOLVE and STOP_DEV_NO_REPAIR_GAIN
        pg = oel.PolicyGenome(repair_turns=6, repair_temp=1.25)
        pg_low = oel.evolve_policy_genome(pg, outcome="HOLD", hold_reason="LOW_FRONTIER_SOLVE")
        self.assertLessEqual(pg_low.repair_temp, 1.10)
        pg_stop = oel.evolve_policy_genome(pg, outcome="HOLD", hold_reason="STOP_DEV_NO_REPAIR_GAIN")
        self.assertLessEqual(pg_stop.repair_temp, 1.10)
        self.assertGreaterEqual(pg_stop.repair_turns, 5)

        # 2. skip-train-no-repair-gain + finalize-epoch isolated from live CA store,
        # ignores/unlinks stale lockbox & train receipts, tracks DEV seconds & exposed manifests
        with tempfile.TemporaryDirectory(prefix="oe_ep23_stop_") as td:
            tdir = Path(td)
            ws = tdir / "ws"
            ws.mkdir()
            ca_sd = tdir / "ca_store"
            rpath = tdir / "router.json"
            rpath.write_text('{"k": 2}\n', encoding="utf-8")
            st_path = tdir / "state.json"
            st = oel.ChampionState(
                generation=2,
                epoch_id="test_g2",
                parent_state_sha256=None,
                base_model_id="nemotron-3.5-lightning-30b-a3b-bf16",
                router_path=str(rpath),
                router_sha256=oel.sha256_file(rpath),
                router_k=2,
                adapter_registry=(),
                anchor_suites=(),
                exposed_spec_manifests=(),
                lockbox_epoch_next=5,
                policy_genome=oel.PolicyGenome(repair_turns=6, repair_temp=1.25),
                history=(),
                meta_generation=3,
                meta_program_blake3="a" * 64,
            ).save(st_path)
            (ws / "epoch_plan.json").write_text(
                json.dumps(
                    {
                        "epoch_index": 21,
                        "epoch_id": "epoch_021_g3",
                        "candidate_generation": 3,
                        "lockbox_epoch": 5,
                        "policy_genome": st.policy_genome.to_dict(),
                    }
                ),
                encoding="utf-8",
            )
            (ws / "frontier_dev.jsonl").write_text('{"task_id":"d0","spec":"s0"}\n', encoding="utf-8")
            (ws / "frontier_eval.jsonl").write_text('{"task_id":"e0","spec":"s1"}\n', encoding="utf-8")
            (ws / "search_frontier_summary.json").write_text('{"elapsed_secs": 123.5}\n', encoding="utf-8")
            # Plant stale receipts that MUST be cleared/ignored on STOP_DEV_NO_REPAIR_GAIN!
            (ws / "blind_t3_lockbox_receipt.json").write_text('{"replay_refused": true, "elapsed_secs": 999.0}\n', encoding="utf-8")
            (ws / "train_epoch_receipt.json").write_text('{"elapsed_secs": 777.0}\n', encoding="utf-8")

            with mock.patch.dict(os.environ, {"RSI_NOBLE_CA_STATE_DIR": str(ca_sd)}):
                rc_skip = oers.main(["skip-train-no-repair-gain", "--ws", str(ws)])
                self.assertEqual(rc_skip, 0)
                self.assertFalse((ws / "blind_t3_lockbox_receipt.json").exists())
                self.assertFalse((ws / "train_epoch_receipt.json").exists())
                ev = json.loads((ws / "epoch_eval_receipt.json").read_text(encoding="utf-8"))
                self.assertEqual(ev["early_stop_reason"], "STOP_DEV_NO_REPAIR_GAIN")
                self.assertFalse(ev["ready_for_lockbox"])
                self.assertEqual(ev["val_gpu_secs"], 0.0)

                rc_fin = oers.main(["finalize-epoch", "--state-path", str(st_path), "--ws", str(ws)])
                self.assertEqual(rc_fin, 0)
                fv = json.loads((ws / "epoch_final_verdict.json").read_text(encoding="utf-8"))
                self.assertEqual(fv["verdict"], "HOLD")
                self.assertEqual(fv["hold_reason"], "STOP_DEV_NO_REPAIR_GAIN")
                self.assertEqual(fv["next_lockbox_epoch"], 5)
                self.assertTrue(fv["details"]["eval_skipped"])
                self.assertEqual(fv["details"]["anchors_evaluated"], 0)
                reloaded = oel.ChampionState.load(st_path, verify_files=True)
                self.assertEqual(reloaded.meta_generation, 3)
                self.assertLessEqual(reloaded.policy_genome.repair_temp, 1.10)
                self.assertEqual(reloaded.history[-1].dev_gpu_secs, 123.5)
                self.assertEqual(reloaded.history[-1].val_gpu_secs, 0.0)
                self.assertIsNone(reloaded.history[-1].lockbox_epoch_used)
                self.assertIn(str((ws / "frontier_dev.jsonl").resolve()), reloaded.exposed_spec_manifests)
                self.assertIn(str((ws / "frontier_eval.jsonl").resolve()), reloaded.exposed_spec_manifests)
                if nca.discover_rsi_noble_ca_bin():
                    self.assertTrue(ca_sd.is_dir(), msg="isolated CA store should receive test blobs")

        # 3. Verify strict pre-lockbox PROMOTE gate (`+2W:0L` -> HOLD/False, `5/5` `+5W:0L` -> PROMOTE/True)
        g_under = oel.evaluate_cross_run_promotion_gate(
            frontier_vs_parent=(2, 0),
            frontier_vs_g0=(2, 0),
            frontier_vs_frozen=(2, 0),
            frontier_vs_pl_shuf=(4, 0),
            frontier_vs_pl_wrong=(4, 0),
            anchor_results=[],
            ret_coding_losses=0,
            oof_chat_losses=0,
            ood_net_vs_g0=0,
            max_trunc_rate=0.0,
            think_hits=0,
            lockbox_replay_refused=None,
        )
        self.assertEqual(g_under.verdict, "HOLD")
        g_pass = oel.evaluate_cross_run_promotion_gate(
            frontier_vs_parent=(5, 0),
            frontier_vs_g0=(5, 0),
            frontier_vs_frozen=(5, 0),
            frontier_vs_pl_shuf=(5, 0),
            frontier_vs_pl_wrong=(5, 0),
            anchor_results=[],
            ret_coding_losses=0,
            oof_chat_losses=0,
            ood_net_vs_g0=0,
            max_trunc_rate=0.0,
            think_hits=0,
            lockbox_replay_refused=None,
        )
        self.assertEqual(g_pass.verdict, "PROMOTE")

        # 4. Verify --eval-per-family & ready_for_lockbox & post-curation sft_n>=2 wired in CLI + 3-Spark DAG
        parser = oers.build_parser()
        ns = parser.parse_args(["expand-router-and-split", "--ws", "/tmp/ws", "--eval-per-family", "5"])
        self.assertEqual(ns.eval_per_family, 5)
        dag_txt = (REPO_ROOT / "workflows" / "open_ended_meta_rsi_3spark.ncl").read_text(encoding="utf-8")
        self.assertIn("search-repair-gate", dag_txt)
        self.assertIn("skip-train-no-repair-gain", dag_txt)
        self.assertIn("ready_for_lockbox", dag_txt)
        self.assertIn("sft_n >= 2", dag_txt)
        self.assertIn("--eval-per-family", dag_txt)
        self.assertIn("export RSI_TRAINER_DAEMON_DIR=", dag_txt)

    def test_ep26_deep_domain_diverse_families_and_cli_bounds(self) -> None:
        import open_ended_rsi_stage as oers

        # Round-robin domain diversity interleaving puts 3 distinct domains first
        rows = [
            {"task_id": "a0", "domain": "ct_crypto_fold"},
            {"task_id": "a1", "domain": "ct_crypto_fold"},
            {"task_id": "b0", "domain": "wire_frame_codec"},
            {"task_id": "b1", "domain": "wire_frame_codec"},
            {"task_id": "c0", "domain": "atomic_wal_state"},
        ]
        ordered = oers._order_domain_diverse(rows)
        self.assertEqual([r["domain"] for r in ordered[:3]], ["ct_crypto_fold", "wire_frame_codec", "atomic_wal_state"])
        self.assertEqual(len(ordered), 5)

        # CLI parser accepts deep-family parameters cleanly and DAG wires all four flags
        parser = oers.build_parser()
        ns = parser.parse_args(
            [
                "expand-router-and-split",
                "--ws",
                "/tmp/ws",
                "--max-noble-families",
                "3",
                "--dev-per-family",
                "8",
                "--eval-per-family",
                "12",
                "--anchor-per-family",
                "2",
            ]
        )
        self.assertEqual((ns.max_noble_families, ns.dev_per_family, ns.eval_per_family, ns.anchor_per_family), (3, 8, 12, 2))
        dag_txt = (REPO_ROOT / "workflows" / "open_ended_meta_rsi_3spark.ncl").read_text(encoding="utf-8")
        for flag in ("--max-noble-families", "--dev-per-family", "--eval-per-family", "--anchor-per-family"):
            self.assertIn(flag, dag_txt)

    def test_ep26_placebo_zero_leak_through_trainer_and_symmetric_slot_mounting(self) -> None:
        import open_ended_multidomain as oem
        import routed_skill_trainer as rst

        # 1. Two-family batch: build_cross_family_deranged_placebo sets placebo_deranged=True so
        # routed_skill_trainer.build_cluster_schedule NEVER double-shifts boundary rows back onto own family!
        rows_2fam = [
            {"task_id": f"famA_v{i}", "family_id": "famA", "domain": "ct_crypto_fold", "modality": "noble_v3", "prompt": f"pA{i}", "completion": f"CODE_A_{i}"}
            for i in range(4)
        ] + [
            {"task_id": f"famB_v{i}", "family_id": "famB", "domain": "wire_frame_codec", "modality": "noble_v3", "prompt": f"pB{i}", "completion": f"CODE_B_{i}"}
            for i in range(4)
        ]
        pl2 = oem.build_cross_family_deranged_placebo(rows_2fam)
        self.assertEqual(len(pl2), 8)
        for r in pl2:
            self.assertTrue(r["placebo_deranged"])
            self.assertNotEqual(r["family_id"], r["donor_family_id"])
            own_tag = "CODE_A_" if r["family_id"] == "famA" else "CODE_B_"
            self.assertNotIn(own_tag, r["completion"])
        batches, vcorr = rst.build_cluster_schedule(
            recovered_misses=pl2, in_cluster_replay=[], exact_steps=4, grad_accum=2, seed=42, placebo_shuffled=True
        )
        self.assertEqual(vcorr, 0.0)
        for mb in batches:
            for r in mb:
                own_tag = "CODE_A_" if r["family_id"] == "famA" else "CODE_B_"
                self.assertNotIn(own_tag, r["completion"], msg=f"trainer double-shift leaked own family: {r}")

        # 2. Single-family batch with DEV fallback_donors: ZERO same-family leak!
        rows_1fam = rows_2fam[:4]
        fb_donors = [
            {"task_id": "famC", "family_id": "famC", "domain": "atomic_wal_state", "modality": "noble_v3", "completion": "CODE_C_0"},
            {"task_id": "famD", "family_id": "famD", "domain": "fixed_point_dsp", "modality": "noble_v3", "completion": "CODE_D_0"},
        ]
        pl1 = oem.build_cross_family_deranged_placebo(rows_1fam, fallback_donors=fb_donors)
        self.assertEqual(len(pl1), 4)
        for r in pl1:
            self.assertTrue(r["placebo_deranged"])
            self.assertNotEqual(r["family_id"], r["donor_family_id"])
            self.assertNotIn("CODE_A_", r["completion"])

        # 3. Verify r_pl_shuf mounts pl_tag strictly on admitted_new_slots (exact symmetry with G_next & pl_wrong)
        src = (TOOLS_DIR / "open_ended_rsi_stage.py").read_text(encoding="utf-8")
        self.assertIn("per_family_contrasts", src)
        self.assertIn("len(gen.token_ids) >= eval_max_tok", src)
        self.assertIn('"max_seq_len": resolve_open_ended_max_tokens() + 2048', src)
        # Ensure pl_names is populated ONLY inside the `for slot in admitted_new_slots:` loop!
        idx_admit_loop = src.index("for slot in admitted_new_slots:")
        idx_pl_assign = src.index("pl_names[slot] = pl_tag")
        self.assertGreater(idx_pl_assign, idx_admit_loop)

    def test_ep28_multi_slot_strong_winner_preflight_and_min_steps_env(self) -> None:
        import os
        from unittest import mock
        import open_ended_multidomain as oem
        import open_ended_rsi_stage as oers

        # Strong high-ratio winner (+5W:1L) co-admits alongside zero-loss winner (+4W:0L),
        # while noisy low-ratio (+2W:1L) and regressing (0W:2L) slots stay rejected!
        ep27_like = {
            8: {"n": 8, "wins": 5, "losses": 1},
            9: {"n": 8, "wins": 2, "losses": 1},
            10: {"n": 8, "wins": 4, "losses": 0},
            11: {"n": 8, "wins": 0, "losses": 2},
        }
        self.assertEqual(oem.select_admitted_slots_from_dev_preflight(ep27_like), [8, 10])

        # Verify RSI_MIN_TRAIN_STEPS=10 applies symmetrically to all jobs in train_epoch_manifest.json
        with tempfile.TemporaryDirectory(prefix="oe_ep28_steps_") as td:
            tdir = Path(td)
            ws = tdir / "ws"
            ws.mkdir()
            rpath = tdir / "router.json"
            rpath.write_text('{"k": 2}\n', encoding="utf-8")
            st_path = tdir / "state.json"
            st = oel.ChampionState(
                generation=2,
                epoch_id="test_g2",
                parent_state_sha256=None,
                base_model_id="nemotron-3.5-lightning-30b-a3b-bf16",
                router_path=str(rpath),
                router_sha256=oel.sha256_file(rpath),
                router_k=2,
                adapter_registry=(),
                anchor_suites=(),
                exposed_spec_manifests=(),
                lockbox_epoch_next=5,
                policy_genome=oel.PolicyGenome(),
                history=(),
            ).save(st_path)
            (ws / "epoch_plan.json").write_text(
                json.dumps(
                    {
                        "epoch_index": 25,
                        "epoch_id": "epoch_025_g3",
                        "candidate_generation": 3,
                        "policy_genome": st.policy_genome.to_dict(),
                    }
                ),
                encoding="utf-8",
            )
            rows = [
                {"task_id": f"nb_{i}", "modality": "noble_v3", "prompt": "p", "completion": "```rust\nfn f(){}\n```"}
                for i in range(4)
            ]
            for fn in ("sft_g_next.jsonl", "sft_frozen.jsonl", "sft_placebo_shuf.jsonl"):
                (ws / fn).write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            with mock.patch.dict(os.environ, {"RSI_MIN_TRAIN_STEPS": "10"}):
                rc = oers.main(
                    [
                        "train-epoch",
                        "--state-path",
                        str(st_path),
                        "--ws",
                        str(ws),
                        "--remote-adapters-base",
                        "/workspace/nemotron-rsi-work/open_ended_adapters",
                        "--dry-run",
                    ]
                )
            self.assertEqual(rc, 0)
            m = json.loads((ws / "train_epoch_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(m["max_seq_len"], 10240)
            self.assertTrue(all(int(j["max_steps"]) == 10 for j in m["jobs"]))

        # Stage-0 regression: repair loops bound prev_code / fb to <= 4000 chars so 8192 decode + prompt << 16384!
        rsi_src = (TOOLS_DIR / "open_ended_rsi_stage.py").read_text(encoding="utf-8")
        meta_src = (TOOLS_DIR / "open_ended_meta_stage.py").read_text(encoding="utf-8")
        self.assertIn("last_code[:4000]", rsi_src)
        self.assertIn("fb_m = fb_m[:4000]", rsi_src)
        self.assertIn("prev_code[:4000]", meta_src)
        self.assertIn("fb = fb[:4000]", meta_src)
        self.assertIn("cur_rs[:4000]", meta_src)


if __name__ == "__main__":
    unittest.main()

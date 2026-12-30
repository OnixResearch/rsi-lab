import json
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "nemotron-rsi"))

import mneme_epistemic_bridge as meb


def _make_agg(
    name: str,
    *,
    verdict: str = "HOLD",
    hold_reason: str = "FROZEN_TIE",
    eval_total: int = 36,
    max_trunc_rate: float = 0.0,
    think_hits: int = 0,
    anchor_losses: int = 0,
    dev_gpu_secs: float = 5100.0,
    val_gpu_secs: float = 1450.0,
    new_slots: tuple[int, ...] = (9, 10),
    frz_slots: tuple[int, ...] | None = (9, 10),
    cluster_specialist: bool = True,
    g_next_fix: int = 9,
    frz_fix: int = 8,
    vs_parent: tuple[int, int] = (19, 1),
    vs_frozen: tuple[int, int] = (3, 1),
) -> meb.EpochAggregate:
    return meb.EpochAggregate(
        epoch_dir_name=name,
        epoch_id=f"id_{name}",
        verdict=verdict,
        hold_reason=hold_reason,
        eval_total=eval_total,
        max_trunc_rate=max_trunc_rate,
        think_hits=think_hits,
        anchor_losses=anchor_losses,
        anchor_total=16,
        dev_gpu_secs=dev_gpu_secs,
        val_gpu_secs=val_gpu_secs,
        admitted_new_slots=new_slots,
        admitted_frozen_slots=frz_slots,
        cluster_specialist=cluster_specialist,
        g_next_fix_rows=g_next_fix,
        frozen_fix_rows=frz_fix,
        vs_parent_w=vs_parent[0],
        vs_parent_l=vs_parent[1],
        vs_g0_w=vs_parent[0],
        vs_g0_l=vs_parent[1],
        vs_frozen_w=vs_frozen[0],
        vs_frozen_l=vs_frozen[1],
        vs_pl_shuf_w=22,
        vs_pl_shuf_l=0,
        vs_pl_wrong_w=20,
        vs_pl_wrong_l=0,
        ca_admit_count=5,
        winning_domains=("graph_queue_sched", "wire_frame_codec"),
        early_stop_reason=None,
        mantle_castore_roots=4824,
        verdict_blob_blake3="a" * 64,
        capsule_merkle_blake3="b" * 64,
    )


@unittest.skipUnless(shutil.which("mneme"), "mneme binary required")
class TestMnemeEpistemicBridge(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory(prefix="test-mneme-bridge-")
        self.td = pathlib.Path(self._td.name)
        self.vault = self.td / "vault"
        subprocess.run(["mneme", "workspace", "init", str(self.vault)], check=True, stdout=subprocess.DEVNULL)

    def tearDown(self) -> None:
        self._td.cleanup()

    def test_refuses_non_aggregate_trajectory_reads(self) -> None:
        bad = self.td / "eval_rows.jsonl"
        bad.write_text("{}\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            meb._load_json_if_exists(bad)

    def test_lab_ingest_idempotent_and_frontier_query(self) -> None:
        agg = _make_agg("meta_epoch_029")
        r1 = meb.ingest_epoch_to_mneme(agg, self.vault, scope="project:rsi-test")
        self.assertTrue(r1["committed"])
        self.assertFalse(r1["replayed"])
        r2 = meb.ingest_epoch_to_mneme(agg, self.vault, scope="project:rsi-test")
        self.assertTrue(r2["replayed"])

        frontier = subprocess.run(
            ["mneme", "lab", "frontier", str(self.vault), "--scope", "project:rsi-test"],
            capture_output=True,
            text=True,
            check=True,
        )
        data = json.loads(frontier.stdout)
        self.assertTrue(data["exhaustive"])

    def test_check_bounds_pass_and_fail_closed_violation(self) -> None:
        clean = _make_agg("meta_epoch_029", max_trunc_rate=0.0, dev_gpu_secs=5121.59, val_gpu_secs=1456.9)
        ok_rep = meb.check_epoch_metric_bounds(clean, self.vault, scope="project:rsi-test", strict=True)
        self.assertTrue(ok_rep["passed"])
        self.assertEqual(ok_rep["attackCount"], 0)

        bad = _make_agg("meta_epoch_bad", max_trunc_rate=0.10, dev_gpu_secs=8500.0, anchor_losses=1)
        bad_rep = meb.check_epoch_metric_bounds(bad, self.vault, scope="project:rsi-test", strict=True)
        self.assertFalse(bad_rep["passed"])
        self.assertEqual(bad_rep["exit_code"], 2)
        self.assertGreaterEqual(bad_rep["attackCount"], 3)

    def test_causal_audit_passes_symmetric_and_catches_slot_asymmetry(self) -> None:
        sym = _make_agg("meta_epoch_029", new_slots=(9, 10), frz_slots=(9, 10))
        ok_rep = meb.audit_epoch_causality(sym, self.vault, scope="project:rsi-test", strict=True)
        self.assertTrue(ok_rep["passed"])
        self.assertTrue(ok_rep["symmetric_slots"])

        asym = _make_agg("meta_epoch_028", new_slots=(8,), frz_slots=(8, 10))
        bad_rep = meb.audit_epoch_causality(asym, self.vault, scope="project:rsi-test", strict=True)
        self.assertFalse(bad_rep["passed"])
        self.assertEqual(bad_rep["exit_code"], 2)
        self.assertFalse(bad_rep["symmetric_slots"])
        self.assertTrue(bad_rep["openBackdoorPaths"])

    def test_albi_induce_rules_discovers_specialist_pattern(self) -> None:
        epochs = [
            _make_agg("meta_epoch_021", cluster_specialist=True, new_slots=(11,), frz_slots=(11,), g_next_fix=4, frz_fix=2, vs_frozen=(2, 0)),
            _make_agg("meta_epoch_027", cluster_specialist=True, new_slots=(10,), frz_slots=(10,), g_next_fix=8, frz_fix=8, vs_frozen=(4, 1)),
            _make_agg("meta_epoch_029", cluster_specialist=True, new_slots=(9, 10), frz_slots=(9, 10), g_next_fix=9, frz_fix=8, vs_frozen=(3, 1)),
            _make_agg("meta_epoch_028", cluster_specialist=False, new_slots=(8,), frz_slots=(8, 10), g_next_fix=8, frz_fix=10, vs_frozen=(0, 9)),
            _make_agg("meta_epoch_030", cluster_specialist=False, new_slots=(8,), frz_slots=(8, 9), g_next_fix=2, frz_fix=10, vs_frozen=(1, 6)),
        ]
        rep = meb.induce_epistemic_rules(epochs, self.vault, scope="project:rsi-test")
        self.assertEqual(rep["positives_count"], 3)
        self.assertEqual(rep["negatives_count"], 2)
        rules = rep.get("proposedRules") or []
        self.assertGreaterEqual(len(rules), 1, f"expected >= 1 induced Horn rule, got {rep}")
        self.assertEqual(rep["totalPositiveCoveragePpm"], 1_000_000)
        self.assertEqual(rep["totalNegativeFalsified"], 0)

    def test_cow_branch_lifecycle_merge_and_abort(self) -> None:
        b1 = meb.branch_create(self.vault, "ep_merge_test", scope="project:rsi-test", purpose="test merge")
        self.assertTrue(b1)
        d1 = meb.branch_diff(self.vault, "ep_merge_test", scope="project:rsi-test")
        self.assertIsInstance(d1, dict)
        m1 = meb.branch_merge(self.vault, "ep_merge_test", scope="project:rsi-test", idempotency_key="merge-test-1")
        self.assertIsInstance(m1, dict)

        meb.branch_create(self.vault, "ep_abort_test", scope="project:rsi-test", purpose="test abort")
        a1 = meb.branch_abort(self.vault, "ep_abort_test", scope="project:rsi-test", reason="HOLD")
        self.assertIsInstance(a1, dict)

    def test_playbooks_and_mneme_adoc_block_check_strict(self) -> None:
        for pb in meb.RSI_OPERATIONAL_PLAYBOOKS:
            res = meb.create_playbook(
                self.vault,
                title=pb["title"],
                steps=pb["steps"],
                preconditions=pb["preconditions"],
                trigger_tags=pb["trigger_tags"],
                idempotency_key=pb["idempotency_key"],
                scope="project:rsi-test",
            )
            self.assertIsInstance(res, dict)

        adoc_path = self.td / "vault_note_test.adoc"
        block = meb.render_epoch_mneme_adoc_block([
            _make_agg("meta_epoch_029"),
            _make_agg("meta_epoch_030", new_slots=(8,), frz_slots=(8,), vs_frozen=(1, 6)),
        ])
        adoc_path.write_text(f"= Test Vault Note\n\n{block}", encoding="utf-8")
        chk = subprocess.run(
            ["mneme", "check", str(adoc_path), "--strict", "--json"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(chk.returncode, 0, f"mneme check failed: {chk.stdout}\n{chk.stderr}")
        parsed = json.loads(chk.stdout)
        self.assertTrue(parsed["consistent"])

    def test_load_epistemic_brief_for_meta_and_ep32_invariants(self) -> None:
        brief_path = self.td / "epistemic_brief.json"
        brief_path.write_text(
            json.dumps(
                {
                    "ingest": {"ingested": 12},
                    "albi_rules": {
                        "proposedRules": [
                            {
                                "head": {"predicate": "beats_frozen"},
                                "body": [{"atom": {"predicate": "has_cluster_specialist"}, "polarity": "positive"}],
                                "receipt": {"positiveCoveragePpm": 500000, "negativeFalsified": 0},
                            }
                        ]
                    },
                    "causal": {
                        "reports": [
                            {
                                "epoch": "meta_epoch_028",
                                "openBackdoorPaths": [{"rendered": "warm_start_g2 <- dev_repair_yield -> slot_cardinality -> eval_pass"}],
                            }
                        ]
                    },
                    "voi_plan": {"rankedExperiments": [{"experimentId": "equalize_dev_repair_budget_g2_vs_frozen"}]},
                }
            ),
            encoding="utf-8",
        )
        brief = meb.load_epistemic_brief_for_meta(brief_path)
        self.assertEqual(brief["mneme_ingested_epochs"], 12)
        self.assertIn("beats_frozen(X0) :- has_cluster_specialist(X0)", brief["albi_rules"][0])
        self.assertEqual(brief["top_voi_intervention"], "equalize_dev_repair_budget_g2_vs_frozen")
        self.assertEqual(len(brief["causal_confounds"]), 1)

        # Verify ep32 Turn-1 verifier error injection & symmetric >=1 cluster specialist threshold
        rsi_src = (ROOT / "tools" / "nemotron-rsi" / "open_ended_rsi_stage.py").read_text(encoding="utf-8")
        self.assertNotIn("if turn > 1:\n                        live_fb = meta_sb.build_repair_feedback", rsi_src)
        self.assertIn("cluster_specialist_mode = len(g_slot_buckets) >= (2 if multidomain_dual else 1)", rsi_src)
        self.assertIn("if len(f_slot_buckets) >= (2 if multidomain_dual else 1):", rsi_src)
        self.assertIn('os.environ.get("RSI_META_REPAIR_MIN_GEN", "4")', rsi_src)
        self.assertIn("active_meta_gen >= meta_repair_min_gen", rsi_src)

    def test_strip_dead_shadowed_for_inits_handles_uninitialized_let_mut(self) -> None:
        import noble_v3_tasks as nv3

        src = (
            "pub fn f(n: u64) -> u64 {\n"
            "    let mut acc: u64 = 0u64;\n"
            "    let mut i: u64;\n"
            "    for i in 0..8u64 {\n"
            "        acc = acc.wrapping_add(i);\n"
            "    }\n"
            "    acc\n"
            "}\n"
        )
        cleaned = nv3.strip_dead_shadowed_for_inits(src)
        self.assertNotIn("let mut i: u64;", cleaned)
        self.assertIn("for i in 0..8u64 {", cleaned)

        # Preserve when iterator RHS references `i` before shadowing
        keep_src = (
            "pub fn g(n: u64) -> u64 {\n"
            "    let mut i: u64 = n;\n"
            "    for i in 0..i {\n"
            "        let _ = i;\n"
            "    }\n"
            "    0u64\n"
            "}\n"
        )
        self.assertIn("let mut i: u64 = n;", nv3.strip_dead_shadowed_for_inits(keep_src))

    def test_compositional_tier3_hints_and_similarity_gated_warmstart(self) -> None:
        import open_ended_frontier as oef
        import open_ended_rsi_stage as oers
        import routed_skill_router as rsr

        self.assertEqual(set(oef.COMPOSITIONAL_TIER3_HINTS.keys()), set(oef.FRONTIER_DOMAIN_PROMPTS.keys()))
        for dom, hint in oef.COMPOSITIONAL_TIER3_HINTS.items():
            self.assertIn("COMPOSITIONAL TIER-3", hint, f"missing header for {dom}")
            self.assertIn("SINGLE-PASS ONLY", hint, f"must stay single-pass compile-friendly for {dom}")
            self.assertNotIn("2-pass framed", hint, f"avoid 2-pass while-loop trap in {dom}")
            self.assertNotIn("negative error codes", hint, f"avoid trivial -1 return trap in {dom}")

        # Build a minimal 2-slot prior router (`slot 0 -> g2_c0` ct/crypto, `slot 1 -> g2_c2` tlv/frame)
        router = rsr.UnsupervisedSkillRouter(
            k=2,
            idf={"ct": 2.0, "mask": 2.0, "key": 2.0, "tlv": 2.0, "frame": 2.0, "checksum": 2.0, "dsp": 2.0, "ema": 2.0},
            centroids=[
                {"ct": 0.577, "mask": 0.577, "key": 0.577},
                {"tlv": 0.577, "frame": 0.577, "checksum": 0.577},
            ],
            threshold_tau=0.25,
            adapter_names={0: "g2_c0", 1: "g2_c2"},
        )
        avail = {"g2_c0": "/rem/g2_c0", "g2_c2": "/rem/g2_c2"}

        # High similarity to TLV/frame should select g2_c2 (NOT blindly g2_c0!)
        tlv_rows = [{"task_id": "t1", "prompt": "tlv frame checksum parser"}]
        ad, path, cos = oers.select_similarity_gated_warmstart_parent(
            tlv_rows,
            exp_router=router,
            prior_k=2,
            parent_adapter_names={0: "g2_c0", 1: "g2_c2"},
            avail_map=avail,
            raw_prompt_by_tid={"t1": "tlv frame checksum parser"},
            min_cos=0.20,
        )
        self.assertEqual(ad, "g2_c2")
        self.assertEqual(path, "/rem/g2_c2")
        self.assertGreater(cos, 0.8)

        # Orthogonal domain (`dsp ema`) below min_cos falls back cleanly to G0_raw (`None`)
        dsp_rows = [{"task_id": "t2", "prompt": "dsp ema filter"}]
        ad2, path2, cos2 = oers.select_similarity_gated_warmstart_parent(
            dsp_rows,
            exp_router=router,
            prior_k=2,
            parent_adapter_names={0: "g2_c0", 1: "g2_c2"},
            avail_map=avail,
            raw_prompt_by_tid={"t2": "dsp ema filter"},
            min_cos=0.20,
        )
        self.assertIsNone(ad2)
        self.assertIsNone(path2)
        self.assertEqual(cos2, 0.0)


if __name__ == "__main__":
    unittest.main()

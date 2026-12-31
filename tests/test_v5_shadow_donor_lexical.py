"""Unit tests for 100x RSI + Meta-RSI v5: Shadow Donor DEV Lexical Centroid Extension."""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "tools" / "nemotron-rsi"))

import compositional_skill_lib as csl
import routed_skill_router as rsr
import shadow_donor_pool as sdp

_VALID_LEX_TOKEN_RE = re.compile(r"^[a-z][a-z0-9_]{2,}$")
_EPOCH_ID_RE = re.compile(r"^(?:noble_ep\d+|sp_ep\d+)(?:_|$)")


class TestV5ShadowDonorLexicalTokens(unittest.TestCase):
    def test_extract_dev_lexical_tokens_determinism_stopwords_epoch_strip_and_cap(self) -> None:
        stopwords_blob = (
            "the and for return let mut pub fn u64 i64 const spec noble rust code "
            "function implement must use with from that this only block fenced pre post"
        )
        epoch_ids_blob = (
            "noble_ep26_graph__04_prio_token sp_ep045_004_noble_ep45_graph__04_sch "
            "NOBLE_EP99_TEST SP_EP001_V00 noble_ep12 sp_ep003 0x7FFF_FFFFu64 17u64 ab x"
        )
        # 50 distinct domain tokens with controlled frequencies + deliberate ties
        freq_tokens: list[str] = []
        freq_tokens.extend(["descriptors"] * 6)
        freq_tokens.extend(["priority"] * 5)
        freq_tokens.extend(["deadline"] * 5)  # ties with priority -> 'deadline' before 'priority'
        freq_tokens.extend(["wrapping_mul"] * 4)
        freq_tokens.extend(["jobs"] * 4)  # ties with wrapping_mul -> 'jobs' before 'wrapping_mul'
        for idx in range(55):
            freq_tokens.append(f"tok_{idx:02d}")

        texts_a = [stopwords_blob, epoch_ids_blob, " ".join(freq_tokens)]
        texts_b = list(reversed(texts_a))

        toks_a = sdp.extract_dev_lexical_tokens(texts_a)
        toks_b = sdp.extract_dev_lexical_tokens(texts_b)

        # 100% deterministic regardless of input ordering
        self.assertEqual(toks_a, toks_b)
        # Strictly capped at <= 40 by default
        self.assertEqual(len(toks_a), 40)
        # Frequency-ordered with alphabetical tie-breaking
        self.assertEqual(toks_a[:5], ("descriptors", "deadline", "priority", "jobs", "wrapping_mul"))

        # Every returned token satisfies lowercase [a-z][a-z0-9_]{2,}, zero stopwords, zero epoch IDs
        stop_set = set(stopwords_blob.split())
        for tok in toks_a:
            self.assertRegex(tok, _VALID_LEX_TOKEN_RE)
            self.assertNotIn(tok, stop_set)
            self.assertIsNone(_EPOCH_ID_RE.match(tok))
            self.assertFalse(tok.startswith("noble_ep"))
            self.assertFalse(tok.startswith("sp_ep"))
        self.assertNotIn("x7fff_ffffu64", toks_a)

        # Custom max_tokens & empty inputs
        self.assertEqual(len(sdp.extract_dev_lexical_tokens(texts_a, max_tokens=7)), 7)
        self.assertEqual(sdp.extract_dev_lexical_tokens(texts_a, max_tokens=0), ())
        self.assertEqual(sdp.extract_dev_lexical_tokens([]), ())

    def test_shadow_donor_entry_backward_compat_sanitization_and_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory(prefix="v5-donor-lex-rt-") as td:
            legacy_path = Path(td) / "legacy_shadow_donor_pool.json"
            legacy_payload = {
                "schema": sdp.SHADOW_DONOR_POOL_SCHEMA,
                "entries": [
                    {
                        "adapter_name": "g3_epoch_026_g3_s9",
                        "remote_path": "/rem/open_ended_adapters/epoch_026_g3/g3_epoch_026_g3_s9",
                        "source_epoch": "meta_epoch_029",
                        "domain": "graph_queue_sched",
                        "vs_parent_wins": 19,
                        "vs_parent_losses": 1,
                        "vs_parent_p1": 0.00002,
                        "anchor_losses": 0,
                        "weights_sha256": "a" * 64,
                        "structural_features": ["bitvec_probe", "wrapping_mul_fold"],
                        # Deliberately NO `lexical_tokens` key (legacy format)
                    }
                ],
            }
            legacy_path.write_text(json.dumps(legacy_payload, indent=2), encoding="utf-8")

            loaded_legacy = sdp.load_shadow_donor_pool(legacy_path)
            self.assertEqual(len(loaded_legacy), 1)
            self.assertEqual(loaded_legacy[0].lexical_tokens, ())

            # Sanitization & <= 40 cap in from_dict()
            noisy_tokens = [
                "Jobs",
                "jobs",  # duplicate
                "the",  # stopword
                "noble_ep26_graph__04_prio",  # epoch ID
                "sp_ep045_004_task",  # epoch ID
                "x",  # too short
                "bad-token",  # invalid char
                *[f"dom_tok_{i:02d}" for i in range(60)],
            ]
            sanitized = sdp.ShadowDonorEntry.from_dict(
                legacy_payload["entries"][0] | {"lexical_tokens": noisy_tokens}
            )
            self.assertEqual(len(sanitized.lexical_tokens), 40)
            self.assertEqual(sanitized.lexical_tokens[0], "jobs")
            self.assertEqual(sanitized.lexical_tokens[1], "dom_tok_00")
            self.assertNotIn("the", sanitized.lexical_tokens)
            self.assertNotIn("bad-token", sanitized.lexical_tokens)

            # Save + load roundtrip preserves exact frequency-ordered lexical_tokens
            rt_path = Path(td) / "v5_shadow_donor_pool.json"
            sdp.save_shadow_donor_pool(rt_path, [sanitized])
            reloaded = sdp.load_shadow_donor_pool(rt_path)
            self.assertEqual(len(reloaded), 1)
            self.assertEqual(reloaded[0], sanitized)
            self.assertEqual(reloaded[0].lexical_tokens, sanitized.lexical_tokens)

    def test_donor_extended_router_lexical_cosine_jump_and_2parent_svd_blend(self) -> None:
        # Build a realistic TF-IDF UnsupervisedSkillRouter where base slots cover
        # stride_unpack + ct_crypto, while the shadow donor covers graph_queue_sched.
        idf = {
            "stride": 2.4,
            "frame": 2.2,
            "unpack": 2.2,
            "tag": 2.0,
            "payload": 2.0,
            "jobs": 2.5,
            "descriptors": 2.6,
            "priority": 2.5,
            "cost": 2.3,
            "deadline": 2.5,
            "scheduler": 2.6,
            "wrapping_add": 1.8,
            "wrapping_mul": 1.8,
            "acc": 1.5,
            "key": 2.4,
            "mask": 2.3,
        }
        base_router = rsr.UnsupervisedSkillRouter(
            k=2,
            idf=idf,
            centroids=[
                {"stride": 0.6, "frame": 0.5, "unpack": 0.5, "tag": 0.36},
                {"key": 0.7, "mask": 0.714},
            ],
            threshold_tau=0.25,
            adapter_names={0: "g2_c2", 1: "g1_c3"},
        )
        base_avail = {"g2_c2": "/rem/base/g2_c2", "g1_c3": "/rem/base/g1_c3"}
        base_parent_names = {0: "g2_c2", 1: "g1_c3"}
        base_slot_feats = {
            0: frozenset({"stride_unpack", "wrapping_mul_fold"}),
            1: frozenset({"ct_branchless_mask"}),
        }

        donor_empty_lex = sdp.ShadowDonorEntry(
            adapter_name="g3_epoch_026_g3_s9",
            remote_path="/rem/open_ended_adapters/epoch_026_g3/g3_epoch_026_g3_s9",
            source_epoch="meta_epoch_029",
            domain="graph_queue_sched",
            vs_parent_wins=19,
            vs_parent_losses=1,
            vs_parent_p1=0.00002,
            anchor_losses=0,
            weights_sha256="b" * 64,
            structural_features=("bitvec_probe", "wrapping_mul_fold"),
            lexical_tokens=(),
        )
        dev_lex = sdp.extract_dev_lexical_tokens(
            [
                "Graph scheduler processes jobs descriptors with priority cost deadline "
                "using acc wrapping_mul wrapping_add"
            ]
        )
        donor_with_lex = sdp.ShadowDonorEntry(
            adapter_name=donor_empty_lex.adapter_name,
            remote_path=donor_empty_lex.remote_path,
            source_epoch=donor_empty_lex.source_epoch,
            domain=donor_empty_lex.domain,
            vs_parent_wins=donor_empty_lex.vs_parent_wins,
            vs_parent_losses=donor_empty_lex.vs_parent_losses,
            vs_parent_p1=donor_empty_lex.vs_parent_p1,
            anchor_losses=donor_empty_lex.anchor_losses,
            weights_sha256=donor_empty_lex.weights_sha256,
            structural_features=donor_empty_lex.structural_features,
            lexical_tokens=dev_lex,
        )

        # Target DEV task mixes stride frame unpack + graph scheduler descriptors
        target_prompt = (
            "Graph scheduler unpack stride frame jobs descriptors priority cost deadline "
            "acc wrapping_mul wrapping_add"
        )
        rows = [{"task_id": "dev_sched_01", "prompt": target_prompt, "completion": ""}]
        raw_prompt_by_tid = {"dev_sched_01": target_prompt}

        # 1) Legacy donor with empty lexical_tokens -> 0.0 lexical cosine, fails to blend
        avail_old, names_old, feats_old, k_old, rtr_old = sdp.build_warmstart_view_with_donors(
            base_router,
            base_avail,
            base_slot_feats,
            [donor_empty_lex],
            prior_k=2,
            base_parent_adapter_names=base_parent_names,
        )
        scores_old = rtr_old.raw_scores(target_prompt)
        self.assertEqual(scores_old[2], 0.0)
        plan_old = csl.plan_hierarchical_warmstart_blend(
            rows,
            exp_router=rtr_old,
            prior_k=k_old,
            parent_adapter_names=names_old,
            avail_map=avail_old,
            raw_prompt_by_tid=raw_prompt_by_tid,
            min_cos=0.20,
            second_min_cos=0.20,
            max_parents=2,
            use_structural_sim=True,
            prior_slot_features=feats_old,
        )
        self.assertEqual(plan_old.mode, "single_parent")

        # 2) Upgraded donor with DEV lexical_tokens -> strong positive lexical cosine + 2-parent SVD blend!
        avail_new, names_new, feats_new, k_new, rtr_new = sdp.build_warmstart_view_with_donors(
            base_router,
            base_avail,
            base_slot_feats,
            [donor_with_lex],
            prior_k=2,
            base_parent_adapter_names=base_parent_names,
        )
        scores_new = rtr_new.raw_scores(target_prompt)
        self.assertGreater(scores_new[2], 0.40)

        ranked_new = sdp.compute_ranked_parent_cosines(
            rows,
            exp_router=rtr_new,
            prior_k=k_new,
            parent_adapter_names=names_new,
            avail_map=avail_new,
            raw_prompt_by_tid=raw_prompt_by_tid,
            use_structural_sim=True,
            prior_slot_features=feats_new,
            top_k=3,
        )
        by_ad = {item["adapter"]: item for item in ranked_new}
        self.assertIn("g3_epoch_026_g3_s9", by_ad)
        self.assertGreater(by_ad["g3_epoch_026_g3_s9"]["lexical_cos"], 0.40)

        plan_new = csl.plan_hierarchical_warmstart_blend(
            rows,
            exp_router=rtr_new,
            prior_k=k_new,
            parent_adapter_names=names_new,
            avail_map=avail_new,
            raw_prompt_by_tid=raw_prompt_by_tid,
            min_cos=0.20,
            second_min_cos=0.20,
            max_parents=2,
            use_structural_sim=True,
            prior_slot_features=feats_new,
        )
        self.assertEqual(plan_new.mode, "hierarchical_blend")
        self.assertEqual({p[0] for p in plan_new.parents}, {"g2_c2", "g3_epoch_026_g3_s9"})
        self.assertAlmostEqual(sum(p[2] for p in plan_new.parents), 1.0, places=5)

    def test_scan_historical_shadow_donors_ignores_eval_lockbox_and_populates_dev_lexical(self) -> None:
        with tempfile.TemporaryDirectory(prefix="v5-donor-leak-guard-") as td:
            root = Path(td)
            ep_dir = root / "meta_epoch_029"
            ep_dir.mkdir(parents=True)
            (ep_dir / "epoch_eval_receipt.json").write_text(
                json.dumps(
                    {
                        "contrasts": {"vs_parent": {"wins": 10, "losses": 1}},
                        "anchor_results": [{"suite_id": "anchor_g1", "paired_losses": 0}],
                        "max_trunc_rate": 0.0,
                        "new_adapters": [
                            {
                                "adapter_name": "g3_ep29_s9",
                                "remote_path": "/rem/open_ended_adapters/ep29/g3_ep29_s9",
                                "slot_ids": [9],
                                "weights_sha256": "c" * 64,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            (ep_dir / "epoch_final_verdict.json").write_text(
                json.dumps({"verdict": "HOLD", "details": {"p_values": {"vs_parent": 0.005859}}}),
                encoding="utf-8",
            )
            (ep_dir / "frontier_dev.jsonl").write_text(
                json.dumps(
                    {
                        "task_id": "sp_ep026_004_noble_ep26_graph__04_pri_v00",
                        "domain": "graph_queue_sched",
                        "prompt": "Schedule priority jobs descriptors with deadline cost wrapping_mul",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            (ep_dir / "sft_g_next_s9.jsonl").write_text(
                json.dumps(
                    {
                        "task_id": "sp_ep026_004_noble_ep26_graph__04_pri_v00",
                        "prompt": "Schedule priority jobs descriptors with deadline cost wrapping_mul",
                        "completion": "pub fn noble_ep26_graph__04_prio_token(jobs: &[u8]) { let acc = desc_val; }",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            # Poisoned EVAL/lockbox files that MUST NEVER be read
            for forbidden_file in ("frontier_eval.jsonl", "lockbox_eval.jsonl", "heldout_anchor_specs.jsonl"):
                (ep_dir / forbidden_file).write_text(
                    json.dumps(
                        {
                            "task_id": "lockbox_poison_01",
                            "prompt": "secret_lockbox_sentinel_token eval_leak_marker " * 20,
                        }
                    )
                    + "\n",
                    encoding="utf-8",
                )

            entries, _summary = sdp.scan_historical_shadow_donors(root, max_epoch_num=50)
            self.assertEqual(len(entries), 1)
            lex = entries[0].lexical_tokens
            self.assertIn("descriptors", lex)
            self.assertIn("priority", lex)
            self.assertIn("jobs", lex)
            self.assertIn("desc_val", lex)
            self.assertNotIn("secret_lockbox_sentinel_token", lex)
            self.assertNotIn("eval_leak_marker", lex)
            self.assertNotIn("noble_ep26_graph__04_prio_token", lex)
            self.assertNotIn("sp_ep026_004_noble_ep26_graph__04_pri_v00", lex)

    def test_real_v58_historical_donors_populate_rich_dev_lexical_tokens_and_lift_ep54_slot9(self) -> None:
        v58_root = REPO_ROOT / "data" / "evidence" / "open_ended_rsi_v58"
        if not v58_root.is_dir():
            self.skipTest("real open_ended_rsi_v58 evidence root not present on disk")

        entries, summary = sdp.scan_historical_shadow_donors(v58_root, max_epoch_num=50)
        self.assertEqual(len(entries), 4)
        self.assertEqual(
            {(e.source_epoch, e.adapter_name) for e in entries},
            {
                ("meta_epoch_029", "g3_epoch_026_g3_s9"),
                ("meta_epoch_029", "g3_epoch_026_g3_s10"),
                ("meta_epoch_044", "g3_epoch_036_g3_s8"),
                ("meta_epoch_046", "g3_epoch_038_g3_s10"),
            },
        )

        for entry in entries:
            self.assertGreaterEqual(len(entry.lexical_tokens), 15)
            self.assertLessEqual(len(entry.lexical_tokens), 40)
            for tok in entry.lexical_tokens:
                self.assertRegex(tok, _VALID_LEX_TOKEN_RE)
                self.assertIsNone(_EPOCH_ID_RE.match(tok))
                self.assertNotIn("lockbox", tok)
                self.assertNotIn("heldout", tok)
                self.assertNotIn("placebo", tok)

        # Ensure audit_summary includes lexical_tokens and zero host-local paths
        self.assertEqual(len(summary["donors"]), 4)
        for d_sum in summary["donors"]:
            self.assertGreaterEqual(len(d_sum["lexical_tokens"]), 15)
            self.assertLessEqual(len(d_sum["lexical_tokens"]), 40)
        summary_text = json.dumps(summary)
        self.assertNotIn("/home/", summary_text)

        # Verify real ep54 slot 9 DEV warmstart: g3_epoch_026_g3_s9 jumps from ~0.0 to >0.20 lexical cosine
        ep54_dir = v58_root / "meta_epoch_054"
        router_path = ep54_dir / "router_expanded_prelim.json"
        dev_path = ep54_dir / "frontier_dev.jsonl"
        s9_path = ep54_dir / "sft_g_next_s9.jsonl"
        if router_path.is_file() and dev_path.is_file() and s9_path.is_file():
            router = rsr.UnsupervisedSkillRouter.load(router_path)
            dev_rows = [json.loads(l) for l in dev_path.read_text(encoding="utf-8").splitlines() if l.strip()]
            raw_prompt_by_tid = {str(r["task_id"]): str(r["prompt"]) for r in dev_rows}
            s9_rows = [json.loads(l) for l in s9_path.read_text(encoding="utf-8").splitlines() if l.strip()]

            prior_k = 8
            base_parent_names = {
                0: "g1_c0",
                1: "g1_c1",
                2: "g1_c2",
                3: "g1_c3",
                4: "g2_c0",
                5: "g2_c2",
                6: "g2_c1",
                7: "g2_c3",
            }
            base_avail = {ad: f"/rem/base/{ad}" for ad in base_parent_names.values()}
            base_slot_feats = {
                ps: csl.extract_noble_structural_features(" ".join(str(k) for k in router.centroids[ps].keys()))
                for ps in range(prior_k)
            }

            legacy_entries = [
                sdp.ShadowDonorEntry(
                    adapter_name=e.adapter_name,
                    remote_path=e.remote_path,
                    source_epoch=e.source_epoch,
                    domain=e.domain,
                    vs_parent_wins=e.vs_parent_wins,
                    vs_parent_losses=e.vs_parent_losses,
                    vs_parent_p1=e.vs_parent_p1,
                    anchor_losses=e.anchor_losses,
                    weights_sha256=e.weights_sha256,
                    structural_features=e.structural_features,
                    lexical_tokens=(),
                )
                for e in entries
            ]

            avail_old, names_old, feats_old, k_old, rtr_old = sdp.build_warmstart_view_with_donors(
                router,
                base_avail,
                base_slot_feats,
                legacy_entries,
                prior_k=prior_k,
                base_parent_adapter_names=base_parent_names,
            )
            ranked_old = sdp.compute_ranked_parent_cosines(
                s9_rows,
                exp_router=rtr_old,
                prior_k=k_old,
                parent_adapter_names=names_old,
                avail_map=avail_old,
                raw_prompt_by_tid=raw_prompt_by_tid,
                use_structural_sim=True,
                prior_slot_features=feats_old,
                top_k=3,
            )
            self.assertNotIn("g3_epoch_026_g3_s9", {x["adapter"] for x in ranked_old})

            avail_new, names_new, feats_new, k_new, rtr_new = sdp.build_warmstart_view_with_donors(
                router,
                base_avail,
                base_slot_feats,
                entries,
                prior_k=prior_k,
                base_parent_adapter_names=base_parent_names,
            )
            ranked_new = sdp.compute_ranked_parent_cosines(
                s9_rows,
                exp_router=rtr_new,
                prior_k=k_new,
                parent_adapter_names=names_new,
                avail_map=avail_new,
                raw_prompt_by_tid=raw_prompt_by_tid,
                use_structural_sim=True,
                prior_slot_features=feats_new,
                top_k=3,
            )
            top3_map = {x["adapter"]: x for x in ranked_new}
            self.assertIn("g3_epoch_026_g3_s9", top3_map)
            self.assertGreater(top3_map["g3_epoch_026_g3_s9"]["lexical_cos"], 0.20)

            plan_new = csl.plan_hierarchical_warmstart_blend(
                s9_rows,
                exp_router=rtr_new,
                prior_k=k_new,
                parent_adapter_names=names_new,
                avail_map=avail_new,
                raw_prompt_by_tid=raw_prompt_by_tid,
                min_cos=0.20,
                second_min_cos=0.18,
                max_parents=2,
                use_structural_sim=True,
                prior_slot_features=feats_new,
            )
            self.assertEqual(plan_new.mode, "hierarchical_blend")
            self.assertIn("g3_epoch_026_g3_s9", {p[0] for p in plan_new.parents})


if __name__ == "__main__":
    unittest.main()

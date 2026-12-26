"""Unit & live Noble Mantle CA Store integration tests for all 5 phases of `iroh_ca_mesh.py`."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools" / "nemotron-rsi"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))
COLAB_DIR = TOOLS_DIR / "colab_nextlevel_bundle"
if str(COLAB_DIR) not in sys.path:
    sys.path.insert(0, str(COLAB_DIR))

import colab_iroh_frontier_producer as cifp  # noqa: E402
import iroh_ca_mesh as icm  # noqa: E402
import noble_ca_bridge as nca  # noqa: E402


class TestIrohCaMeshAllFivePhases(unittest.TestCase):
    def test_phase1_lora_adapter_package_and_materialize_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory(prefix="iroh_p1_") as td:
            td_p = Path(td)
            sd = td_p / "ca_state"
            src_dir = td_p / "g3_adapter"
            src_dir.mkdir()
            (src_dir / "adapter_config.json").write_text('{"r":16,"lora_alpha":32}\n', encoding="utf-8")
            (src_dir / "adapter_model.safetensors").write_bytes(b"FAKE_SAFETENSORS_" * 512)

            pkg = icm.publish_lora_adapter_dir_to_ca(
                src_dir,
                adapter_name="g3_test_noble",
                state_dir=sd,
            )
            self.assertEqual(pkg["adapter_name"], "g3_test_noble")
            self.assertTrue(pkg["package_manifest_blake3"])
            self.assertTrue(pkg["weights_blake3"])

            out_dir = td_p / "restored_adapter"
            rest = icm.materialize_lora_adapter_from_ca(
                pkg["package_manifest_blake3"],
                out_dir,
                state_dir=sd,
            )
            self.assertEqual(rest["weights_blake3"], pkg["weights_blake3"])
            self.assertEqual(
                (out_dir / "adapter_model.safetensors").read_bytes(),
                (src_dir / "adapter_model.safetensors").read_bytes(),
            )
            self.assertEqual(
                (out_dir / "adapter_config.json").read_text(encoding="utf-8"),
                (src_dir / "adapter_config.json").read_text(encoding="utf-8"),
            )

    def test_phase2_eval_memo_cache_strict_temp0_and_weight_invalidation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="iroh_p2_") as td:
            sd = Path(td) / "ca_state"
            memo = icm.CaEvalMemoCache(state_dir=sd)
            k1 = icm.CaEvalMemoKey(
                base_model_id="nemotron-3.5",
                adapter_weights_digest="aaaa1111",
                formatted_prompt="solve x",
                seed=42,
                max_tokens=2048,
                verifier_version="v2.6",
                task_cases_digest="cccc3333",
            )
            # Miss initially
            self.assertIsNone(memo.lookup(k1, temperature=0.0))
            # Non-zero temperature NEVER records or hits
            self.assertIsNone(
                memo.record(k1, temperature=0.7, ok=True, is_trunc=False, think_hits=0, response_text="hi")
            )
            self.assertIsNone(memo.lookup(k1, temperature=0.0))
            # Record temp=0.0 & persist across reload
            memo.record(k1, temperature=0.0, ok=True, is_trunc=False, think_hits=0, response_text="```rust\nfn f(){}\n```")
            memo.flush()

            memo2 = icm.CaEvalMemoCache(state_dir=sd)
            hit = memo2.lookup(k1, temperature=0.0)
            self.assertIsNotNone(hit)
            assert hit is not None
            self.assertTrue(hit["ok"])
            self.assertEqual(hit["think_hits"], 0)
            # Non-zero temp query NEVER hits even when temp=0 entry exists
            self.assertIsNone(memo2.lookup(k1, temperature=0.35))
            # 1-bit change in adapter weights digest MUST miss
            k2 = icm.CaEvalMemoKey(
                base_model_id="nemotron-3.5",
                adapter_weights_digest="aaaa1112",
                formatted_prompt="solve x",
                seed=42,
                max_tokens=2048,
                verifier_version="v2.6",
                task_cases_digest="cccc3333",
            )
            self.assertIsNone(memo2.lookup(k2, temperature=0.0))

    def test_phase3_frontier_gossip_pool_zero_overlap_and_colab_producer(self) -> None:
        self.assertEqual(cifp.run_self_test(), 0)
        with tempfile.TemporaryDirectory(prefix="iroh_p3_") as td:
            sd = Path(td) / "ca_state"
            pool = icm.CaFrontierGossipPool(state_dir=sd)
            fams = [
                {"task_id": "colab_py_01", "family_id": "colab_py_01", "modality": "python_algo_verified", "domain": "py_dynamic_programming", "spec": "SPEC A unique dp"},
                {"task_id": "colab_py_02", "family_id": "colab_py_02", "modality": "python_algo_verified", "domain": "py_bitvec_codec", "spec": "SPEC B unique codec"},
                {"task_id": "spark_no_01", "family_id": "spark_no_01", "modality": "noble_v3", "domain": "wire_frame_codec", "spec": "SPEC C unique noble"},
            ]
            pub = pool.publish_families(fams, source_worker="colab-primary")
            self.assertEqual(pub["added"], 3)
            # Deduplicates identical re-publish
            pub2 = pool.publish_families(fams, source_worker="colab-primary")
            self.assertEqual(pub2["added"], 0)
            self.assertEqual(pub2["deduped"], 3)

            # Exclude SPEC A (prior exposed) -> MUST NEVER return SPEC A!
            import hashlib
            excl = {hashlib.sha256(b"SPEC A unique dp").hexdigest()}
            got = pool.consume_unseen_families(
                epoch_id="epoch_999",
                excluded_spec_sha256s=excl,
                max_noble=4,
                max_python=4,
                mark_consumed=True,
            )
            got_ids = {g["task_id"] for g in got}
            self.assertEqual(got_ids, {"colab_py_02", "spark_no_01"})
            # Consumed families are NOT returned a second time!
            got_again = pool.consume_unseen_families(
                epoch_id="epoch_1000",
                excluded_spec_sha256s=excl,
                max_noble=4,
                max_python=4,
                mark_consumed=True,
            )
            self.assertEqual(got_again, [])

    def test_phase4_monotonic_meta_hotswap_and_downgrade_refusal(self) -> None:
        with tempfile.TemporaryDirectory(prefix="iroh_p4_") as td:
            sd = Path(td) / "ca_state"
            hs = icm.CaMetaHotSwapRegistry(state_dir=sd)
            slot1 = hs.publish_meta_promotion(
                meta_generation=1,
                program_source="def m(): return 1\n",
                promoted_from_epoch="meta_epoch_011",
            )
            self.assertEqual(slot1["meta_generation"], 1)
            # Caller at gen 0 gets gen 1
            res = hs.resolve_if_newer(current_generation=0)
            self.assertIsNotNone(res)
            assert res is not None
            self.assertIn("return 1", res[0])
            # Caller already at gen 1 gets None
            self.assertIsNone(hs.resolve_if_newer(current_generation=1))
            # Monotonicity: downgrade from 1 -> 0 MUST fail closed
            with self.assertRaises(icm.IrohCaMeshError) as ctx:
                hs.publish_meta_promotion(meta_generation=0, program_source="def m(): return 0\n")
            self.assertEqual(ctx.exception.code, "E_HOTSWAP_NON_MONOTONIC")

    def test_phase5_epoch_merkle_capsule_publish_and_verify(self) -> None:
        with tempfile.TemporaryDirectory(prefix="iroh_p5_") as td:
            td_p = Path(td)
            sd = td_p / "ca_state"
            ws = td_p / "ws"
            ws.mkdir()
            st_p = td_p / "champion_state.json"
            st_p.write_text('{"generation":2,"meta_generation":1}\n', encoding="utf-8")
            (ws / "epoch_eval_receipt.json").write_text('{"eval_total":24}\n', encoding="utf-8")
            (ws / "epoch_final_verdict.json").write_text('{"verdict":"HOLD"}\n', encoding="utf-8")

            cap = icm.build_and_publish_epoch_merkle_capsule(
                ws=ws,
                state_path=st_p,
                epoch_id="epoch_test_014",
                state_dir=sd,
            )
            self.assertEqual(cap["artifact_count"], 3)
            self.assertTrue(cap["capsule_merkle_blake3"])
            if nca.discover_rsi_noble_ca_bin():
                self.assertTrue(cap.get("capsule_bao_root"))
            ver = icm.verify_epoch_merkle_capsule(ws / "epoch_merkle_capsule.json", state_dir=sd)
            self.assertEqual(ver["status"], "EPOCH_CAPSULE_VERIFIED")
            self.assertEqual(ver["verified_artifacts"], 3)


if __name__ == "__main__":
    unittest.main()

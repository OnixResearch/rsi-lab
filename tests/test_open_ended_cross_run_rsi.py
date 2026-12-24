"""End-to-end unit & live-binary integration tests for Open-Ended Cross-Run RSI."""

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

import open_ended_frontier as oef  # noqa: E402
import open_ended_lineage as oel  # noqa: E402
import open_ended_rsi_stage as oes  # noqa: E402
import routed_skill_router as rsr  # noqa: E402


NOBLE_BIN = str(Path.home() / ".local" / "bin" / "noble-rust-to-nssa")
DATA_LAB_BIN = str(Path.home() / ".local" / "bin" / "data-lab")
ENVLAB_BIN = str(Path.home() / ".local" / "bin" / "environment-lab")
LATTICE_BIN = str(Path.home() / ".local" / "bin" / "lattice")


class TestOpenEndedCrossRunRsi(unittest.TestCase):
    def test_champion_state_sha256_tamper_detection_and_policy_evolution(self) -> None:
        with tempfile.TemporaryDirectory(prefix="oe_state_") as td:
            tdir = Path(td)
            r_path = tdir / "router.json"
            r_path.write_text('{"k": 8, "adapter_names": {"0": "g1_c0", "4": "g2_c0"}}\n', encoding="utf-8")
            anc_path = tdir / "anc_g1.jsonl"
            anc_path.write_text('{"task_id":"a1","spec":"anchor spec 1"}\n', encoding="utf-8")

            st_path = tdir / "champion_state.json"
            st = oel.ChampionState(
                generation=2,
                epoch_id="epoch_002_v38",
                parent_state_sha256=None,
                base_model_id="nemotron-3.5-lightning-30b-a3b-bf16",
                router_path=str(r_path),
                router_sha256=oel.sha256_file(r_path),
                router_k=8,
                adapter_registry=(
                    oel.AdapterRecord(
                        adapter_name="g2_c0",
                        remote_path="/adapters/g2/g2_c0",
                        origin_generation=2,
                        parent_adapter="g1_c0",
                        slot_ids=(4,),
                        manifest_sha256=oel.sha256_file(r_path),
                    ),
                ),
                anchor_suites=(
                    oel.AnchorSuiteRef(
                        suite_id="anchor_gen1",
                        origin_generation=1,
                        tasks_path=str(anc_path),
                        tasks_sha256=oel.sha256_file(anc_path),
                        baseline_pass_count=8,
                        total_tasks=16,
                    ),
                ),
                exposed_spec_manifests=(),
                lockbox_epoch_next=0,
                policy_genome=oel.PolicyGenome(),
                history=(),
            ).save(st_path)

            loaded = oel.ChampionState.load(st_path, verify_files=True)
            self.assertEqual(loaded.state_sha256, st.state_sha256)
            self.assertEqual(loaded.generation, 2)

            # Tampering with generation MUST fail closed with E_STATE_TAMPERED
            raw = json.loads(st_path.read_text(encoding="utf-8"))
            raw["generation"] = 99
            st_path.write_text(json.dumps(raw), encoding="utf-8")
            with self.assertRaises(oel.OpenEndedRsiError) as ctx:
                oel.ChampionState.load(st_path, verify_files=False)
            self.assertEqual(ctx.exception.code, "E_STATE_TAMPERED")

        # PolicyGenome bounded evolution on HOLD reasons & PROMOTE
        p0 = oel.PolicyGenome()
        p_anc = oel.evolve_policy_genome(p0, outcome="HOLD", hold_reason="ANCHOR_REGRESSION")
        self.assertGreater(p_anc.kl_beta, p0.kl_beta)
        self.assertLess(p_anc.train_lr, p0.train_lr)
        self.assertGreater(p_anc.replay_ratio, p0.replay_ratio)

        p_low = oel.evolve_policy_genome(p0, outcome="HOLD", hold_reason="LOW_FRONTIER_SOLVE")
        self.assertGreater(p_low.repair_turns, p0.repair_turns)

        p_pro = oel.evolve_policy_genome(p0, outcome="PROMOTE", winning_domains=("ct_crypto_fold",))
        dw0 = dict(p0.domain_weights)
        dw1 = dict(p_pro.domain_weights)
        self.assertGreater(dw1["ct_crypto_fold"], dw0["ct_crypto_fold"])

    def test_hard_ratchet_blocks_anchor_regression_and_promotes_clean_stacking(self) -> None:
        clean = oel.evaluate_cross_run_promotion_gate(
            frontier_vs_parent=(8, 0),
            frontier_vs_g0=(10, 0),
            frontier_vs_frozen=(7, 0),
            frontier_vs_pl_shuf=(8, 0),
            frontier_vs_pl_wrong=(9, 0),
            anchor_results=(
                oel.AnchorEvalResult("anchor_g1", 8, 8, 0, 0, 16),
                oel.AnchorEvalResult("anchor_g2", 16, 17, 1, 0, 28),
            ),
            ret_coding_losses=0,
            oof_chat_losses=0,
            ood_net_vs_g0=0,
            max_trunc_rate=0.0,
            think_hits=0,
            lockbox_replay_refused=True,
            lockbox_ood_net_vs_g0=0,
            lockbox_in_family_net_vs_parent=3,
        )
        self.assertEqual(clean.verdict, "PROMOTE")

        regressed = oel.evaluate_cross_run_promotion_gate(
            frontier_vs_parent=(8, 0),
            frontier_vs_g0=(10, 0),
            frontier_vs_frozen=(7, 0),
            frontier_vs_pl_shuf=(8, 0),
            frontier_vs_pl_wrong=(9, 0),
            anchor_results=(
                oel.AnchorEvalResult("anchor_g1", 8, 6, 0, 2, 16),
            ),
            ret_coding_losses=0,
            oof_chat_losses=0,
            ood_net_vs_g0=0,
            max_trunc_rate=0.0,
            think_hits=0,
        )
        self.assertEqual(regressed.verdict, "HOLD")
        self.assertEqual(regressed.hold_reason, "ANCHOR_REGRESSION")

    def test_live_noble_compiler_frontier_proposal_and_stub_kill(self) -> None:
        if not Path(NOBLE_BIN).is_file():
            self.skipTest("noble-rust-to-nssa not installed")
        raw = """SPEC:
Implement a deterministic 16-byte lane-weighted XOR folding kernel `noble_ep3_lane_mix(buf: &[u8], len: u64) -> i64`.
For each index `i in 0..len`, mix `(buf[i & 15] as u64) ^ ((i * 7 + 13) & 255)` into an accumulator with multiplier 19 masked to 31 bits.
```rust
/// @pre readable_const 0 16
/// @pre arg_bounds 1 0 16
pub fn noble_ep3_lane_mix(buf: &[u8], len: u64) -> i64 {
    let mut acc: u64 = 17u64;
    for i in 0u64..len {
        let b: u64 = buf[i & 15u64] as u64;
        let mix: u64 = b ^ ((i.wrapping_mul(7u64).wrapping_add(13u64)) & 255u64);
        acc = (acc.wrapping_mul(19u64).wrapping_add(mix)) & 0x7FFF_FFFFu64;
    }
    acc as i64
}
```
```json
[
  [{"buf": [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]}, {"u64": 0}],
  [{"buf": [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16]}, {"u64": 4}],
  [{"buf": [10,20,30,40,50,60,70,80,90,100,110,120,130,140,150,160]}, {"u64": 8}],
  [{"buf": [255,0,255,0,128,64,32,16,8,4,2,1,9,7,5,3]}, {"u64": 16}],
  [{"buf": [7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7]}, {"u64": 10}],
  [{"buf": [42,99,13,55,77,88,11,22,33,44,66,123,200,210,220,230]}, {"u64": 12}],
  [{"buf": [5,15,25,35,45,55,65,75,85,95,105,115,125,135,145,155]}, {"u64": 6}],
  [{"buf": [199,188,177,166,155,144,133,122,111,100,99,88,77,66,55,44]}, {"u64": 14}]
]
```
"""
        prop, err = oef.parse_noble_proposal(raw, domain="ct_crypto_fold")
        self.assertEqual(err, "OK")
        assert prop is not None
        vt, verr = oef.verify_noble_proposal_with_compiler(
            prop, task_id="sp_ep3_test_1", epoch_index=3, noble_bin=NOBLE_BIN
        )
        self.assertEqual(verr, "OK")
        assert vt is not None
        self.assertEqual(len(vt.hidden_cases), 8)
        self.assertEqual(len(vt.public_cases), 2)

    def test_live_datalab_novelty_envlab_t3_epoch_and_lattice_import(self) -> None:
        if not (Path(DATA_LAB_BIN).is_file() and Path(ENVLAB_BIN).is_file() and Path(LATTICE_BIN).is_file()):
            self.skipTest("fleet binaries missing")
        with tempfile.TemporaryDirectory(prefix="oe_e2e_") as td:
            tdir = Path(td)
            # 1. Live `data-lab audit-frontier-novelty`
            prior = tdir / "prior.jsonl"
            heldout = tdir / "heldout.jsonl"
            cand = tdir / "cand.jsonl"
            prior.write_text(
                '{"task_id":"p1","family":"ring","spec":"Implement circular ring checksum over sixty four bytes skipping sentinel marker 0x11"}\n',
                encoding="utf-8",
            )
            heldout.write_text(
                '{"task_id":"h1","family":"merkle","spec":"Implement binary merkle tree leaf fold over eight eight byte leaves using salted pair mixing"}\n',
                encoding="utf-8",
            )
            cand.write_text(
                '{"task_id":"dup","family":"ring","spec":"Implement circular ring checksum over sixty four bytes skipping sentinel marker 0x22"}\n'
                '{"task_id":"novel1","family":"bloom","spec":"Implement deterministic bitset bloom filter probe inserting sixteen bit keys via double murmur shift lanes"}\n',
                encoding="utf-8",
            )
            out_nov = tdir / "nov_out"
            cp = subprocess.run(
                [
                    DATA_LAB_BIN,
                    "audit-frontier-novelty",
                    "--candidate",
                    str(cand),
                    "--prior-frontier",
                    str(prior),
                    "--heldout",
                    str(heldout),
                    "--out",
                    str(out_nov),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(cp.returncode, 0, msg=cp.stderr)
            nov_res = json.loads((out_nov / "results.json").read_text(encoding="utf-8"))
            self.assertEqual(nov_res["verdict"], "PASS")
            self.assertEqual(nov_res["accepted_task_ids"], ["novel1"])

            # 2. Live `environment-lab seal/export noble-nssa-t3-epoch` across epochs 0 vs 1
            for ep in (0, 1):
                pop = tdir / f"ep{ep}_pop"
                sealed = tdir / f"ep{ep}_sealed"
                pub = tdir / f"ep{ep}_pub"
                c1 = subprocess.run(
                    [
                        ENVLAB_BIN,
                        "seal-noble-nssa-t3-epoch-lockbox",
                        "--lockbox-id",
                        f"t3-ep-{ep}",
                        "--epoch",
                        str(ep),
                        "--cohorts",
                        "4",
                        "--population-dir",
                        str(pop),
                        "--sealed-dir",
                        str(sealed),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(c1.returncode, 0, msg=c1.stderr)
                c2 = subprocess.run(
                    [
                        ENVLAB_BIN,
                        "export-noble-nssa-t3-epoch-tasks",
                        "--population-dir",
                        str(pop),
                        "--out",
                        str(pub),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(c2.returncode, 0, msg=c2.stderr)

            m0 = json.loads((tdir / "ep0_pop" / "manifest.json").read_text(encoding="utf-8"))
            m1 = json.loads((tdir / "ep1_pop" / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(m0["total_episodes"], 20)
            self.assertNotEqual(m0["public_tasks_sha256"], m1["public_tasks_sha256"])

            # 3. Live `lattice import workflows/open_ended_rsi_epoch.ncl`
            lstore = tdir / "lstore"
            c3 = subprocess.run(
                [
                    LATTICE_BIN,
                    "import",
                    "--data-dir",
                    str(lstore),
                    str(REPO_ROOT / "workflows" / "open_ended_rsi_epoch.ncl"),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(c3.returncode, 0, msg=c3.stderr)

    def test_noble_mantle_ca_store_full_roundtrip_and_certified_gate(self) -> None:
        import noble_ca_bridge as nca

        if not nca.discover_rsi_noble_ca_bin() or not Path(NOBLE_BIN).is_file():
            self.skipTest("rsi-noble-ca or noble-rust-to-nssa missing")

        # 1. Verify live production CA store triple-kernel certified slots (4/4 kernels + 64/64 CPU vectors)
        cert = nca.verify_certified_kernels()
        self.assertEqual(cert["status"], "all_certified_kernels_verified")
        self.assertEqual(cert["verified_count"], 4)

        pg = nca.paired_gate_ca([3, 3, 2, 0], ceiling_pct=75)
        self.assertTrue(pg["admit"])
        self.assertEqual(pg["wins"], 1)
        self.assertEqual(pg["losses"], 0)
        self.assertEqual(pg["execution_mode"], "certified_triple_kernel_noble_ca_store")

        # 2. Isolated CA store round-trip: put-blob, dedup, get-blob, transpile+lower+publish, Bao, bridge
        with tempfile.TemporaryDirectory(prefix="oe_ca_") as td:
            tdir = Path(td)
            sd = tdir / "ca_store"
            info = nca.store_info(state_dir=sd)
            self.assertEqual(info["status"], "mantle_store_ready")
            self.assertEqual(info["backend"], "snix")

            sample_path = tdir / "state.json"
            sample_path.write_text('{"generation":3,"ca_store":true}\n', encoding="utf-8")
            p1 = nca.put_file(sample_path, state_dir=sd)
            p2 = nca.put_file(sample_path, state_dir=sd)
            self.assertEqual(p1["full_blob_blake3"], p2["full_blob_blake3"])
            self.assertGreaterEqual(p2["chunks_reused"], 1)
            self.assertEqual(p2["chunks_written"], 0)

            got_path = tdir / "state_out.json"
            nca.get_file(p1["full_blob_blake3"], got_path, state_dir=sd)
            self.assertEqual(got_path.read_bytes(), sample_path.read_bytes())

            kernel_rs = (
                "/// @pre readable_const 0 16\n"
                "/// @pre arg_bounds 1 0 16\n"
                "pub fn ca_test_mix(buf: &[u8], len: u64) -> i64 {\n"
                "    let mut acc: u64 = 17u64;\n"
                "    for i in 0u64..len {\n"
                "        acc = (acc.wrapping_mul(31u64).wrapping_add((buf[i & 15u64] as u64) ^ i)) & 0x7FFF_FFFFu64;\n"
                "    }\n"
                "    acc as i64\n"
                "}\n"
            )
            pub = nca.transpile_and_publish_rust_kernel(
                kernel_rs, fn_name="ca_test_mix", noble_bin=NOBLE_BIN, state_dir=sd
            )
            self.assertTrue(pub["nssa_published"])
            self.assertTrue(pub["elf_published"])
            self.assertEqual(len(pub["elf_blob_blake3"]), 64)

            bao = nca.bao_encode_and_verify(sample_path, tdir / "state.bao.json", state_dir=sd)
            self.assertEqual(bao["status"], "bao_encoded_and_verified")

            bridge = nca.export_and_verify_bridge(tdir / "bridge.json", state_dir=sd)
            self.assertEqual(bridge["status"], "mantle_bridge_exported_and_verified")
            self.assertGreaterEqual(bridge["castore_roots"], 3)


if __name__ == "__main__":
    unittest.main()

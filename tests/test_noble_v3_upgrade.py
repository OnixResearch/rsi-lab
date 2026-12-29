"""Unit & live-binary integration tests for Noble `a5a50e32` & `rsi-noble-core` CA bridge upgrades.

Covers:
1. `<50ms` shift-left `noble guard-nssa --stdin --fastvc` via `noble_ca_bridge.guard_nssa_fastvc(...)`
   (both valid built-in `.nssa` kernels and malformed `.nssa` rejection).
2. NMD1 World Root / NFD1 Flat DAG indexing, deduplication, status, commit, and MVCC rollback
   via `noble_ca_bridge` and `iroh_ca_mesh` against isolated temporary state dirs.
3. `noble-lower` superopt (`compile-store-world-superopt`) and AArch64 (`compile-aarch64`)
   lowering + CA store publication via `noble_ca_bridge`.
4. Backwards-compatibility smoke check of `materialize`, `paired-gate`, `export-bridge`,
   `put-file`, `get-file`, and `bao-encode`/`bao-verify` against isolated temp CA dirs.
5. Guardrail invariant: `~/.local/bin/noble-rust-to-nssa` remains present and intact.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools" / "nemotron-rsi"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import iroh_ca_mesh as icm  # noqa: E402
import noble_ca_bridge as nca  # noqa: E402

KERNELS_DIR = REPO_ROOT / "crates" / "rsi-noble-core" / "kernels"


class TestNobleV3Upgrade(unittest.TestCase):
    def setUp(self) -> None:
        self.ca_bin = nca.discover_rsi_noble_ca_bin()
        if not self.ca_bin:
            self.skipTest("rsi-noble-ca binary not installed")

    def test_noble_rust_to_nssa_guardrail_intact(self) -> None:
        nssa_bin = Path.home() / ".local" / "bin" / "noble-rust-to-nssa"
        self.assertTrue(nssa_bin.is_file(), "noble-rust-to-nssa must remain intact")
        self.assertTrue(os.access(nssa_bin, os.X_OK), "noble-rust-to-nssa must remain executable")

    def test_guard_nssa_fastvc_pass_and_reject(self) -> None:
        pg_src = (KERNELS_DIR / "rsi_paired_gate.nssa").read_text(encoding="utf-8")
        rep = nca.guard_nssa_fastvc(pg_src, fastvc=True, label="rsi_paired_gate.nssa", ca_bin=self.ca_bin)
        self.assertEqual(rep["schema"], "noble.guard-nssa.v1")
        self.assertTrue(rep["ok"])
        self.assertEqual(len(rep["functions"]), 1)
        self.assertEqual(rep["functions"][0]["name"], "rsi_paired_gate")
        self.assertEqual(len(rep["functions"][0]["canonical_fn_blake3"]), 64)
        fvc = rep["fastvc"]
        self.assertTrue(fvc["ok"])
        self.assertFalse(fvc["execution_admitted"])
        self.assertTrue(fvc["ct_policy_declared"])
        self.assertEqual(fvc["ct_hazard_count"], 0)

        bad_src = "fn broken_kernel(x: u64) -> u64 { return nope; }\n"
        bad_rep = nca.guard_nssa_fastvc(bad_src, fastvc=True, label="broken.nssa", ca_bin=self.ca_bin)
        self.assertEqual(bad_rep["schema"], "noble.guard-nssa.v1")
        self.assertFalse(bad_rep["ok"])
        self.assertTrue(bad_rep["diagnostics"])
        self.assertEqual(bad_rep["diagnostics"][0]["code"], "E_SW_PARSE")

    def test_nmd1_world_root_and_nfd1_flat_dag_roundtrip_via_mesh(self) -> None:
        pg_path = KERNELS_DIR / "rsi_paired_gate.nssa"
        sr_path = KERNELS_DIR / "rsi_skill_router_dot.nssa"
        with tempfile.TemporaryDirectory(prefix="rsi_noble_v3_world_") as td:
            sd = Path(td) / "ca_state"
            wd = Path(td) / "nmd1_world"

            idx1 = icm.index_nssa_into_world_nfd1([pg_path], world_dir=wd, state_dir=sd, ca_bin=self.ca_bin)
            self.assertEqual(idx1["schema"], "noble-store-index-nfd1/v1")
            self.assertEqual(idx1["generation"], 1)
            self.assertGreater(idx1["newly_indexed_subgraphs"], 0)
            self.assertFalse(idx1["execution_admitted"])

            idx2 = icm.index_nssa_into_world_nfd1(
                [pg_path, sr_path], world_dir=wd, state_dir=sd, ca_bin=self.ca_bin
            )
            self.assertEqual(idx2["generation"], 2)
            self.assertEqual(idx2["files_indexed"], 2)
            self.assertGreaterEqual(idx2["reused_subgraphs"], idx1["newly_indexed_subgraphs"])

            st = icm.get_world_root_status(world_dir=wd, state_dir=sd, ca_bin=self.ca_bin)
            self.assertEqual(st["schema"], "noble-store-world-status/v1")
            self.assertEqual(st["generation"], 2)
            self.assertEqual(st["world_root"], idx2["world_root"])
            self.assertEqual(st["parent_world_root"], idx1["world_root"])
            self.assertGreater(st["reachable_blobs"], 0)

            cm = icm.commit_world_root_snapshot(world_dir=wd, state_dir=sd, ca_bin=self.ca_bin)
            self.assertEqual(cm["status"], "world_committed")
            self.assertEqual(cm["generation"], 3)
            self.assertEqual(cm["parent_world_root"], idx2["world_root"])

            rb = icm.commit_world_root_snapshot(
                world_dir=wd, rollback_to=idx1["world_root"], state_dir=sd, ca_bin=self.ca_bin
            )
            self.assertEqual(rb["status"], "world_rolled_back")
            self.assertEqual(rb["generation"], 1)
            self.assertEqual(rb["world_root_blake3"], idx1["world_root"])

    def test_superopt_and_aarch64_lowering_with_ca_publish(self) -> None:
        pg_src = (KERNELS_DIR / "rsi_paired_gate.nssa").read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory(prefix="rsi_noble_v3_lower_") as td:
            sd = Path(td) / "ca_state"

            sup = nca.lower_superopt_nssa(
                pg_src, fn_name="rsi_paired_gate", publish=True, state_dir=sd, ca_bin=self.ca_bin
            )
            self.assertTrue(sup["published"])
            self.assertEqual(len(sup["elf_blob_blake3"]), 64)
            self.assertEqual(len(sup["bin_blob_blake3"]), 64)
            rcpt = sup["receipt"]
            self.assertEqual(rcpt["status"], "ok")
            self.assertLessEqual(rcpt["text_bytes"], rcpt["baseline_text_bytes"])

            a64_nssa = nca.lower_aarch64(nssa_source=pg_src, publish=True, state_dir=sd, ca_bin=self.ca_bin)
            self.assertTrue(a64_nssa["published"])
            self.assertEqual(len(a64_nssa["a64_bin_blob_blake3"]), 64)
            a64_rcpt = a64_nssa["receipt"]
            self.assertEqual(a64_rcpt["isa"], "aarch64")
            self.assertEqual(a64_rcpt["abi"], "aapcs64")
            self.assertTrue(a64_rcpt["lap_roundtrip_verified"])
            self.assertTrue(a64_rcpt["aapcs64_callee_saved_audit_passed"])

            a64_bi = nca.lower_aarch64(kernel_name="a64_blake3_g", publish=False, state_dir=sd, ca_bin=self.ca_bin)
            self.assertEqual(a64_bi["kernel_name"], "a64_blake3_g")
            self.assertTrue(a64_bi["lap_roundtrip_verified"])

    def test_backwards_compat_materialize_paired_gate_bridge_and_bao(self) -> None:
        with tempfile.TemporaryDirectory(prefix="rsi_noble_v3_compat_") as td:
            td_p = Path(td)
            sd = td_p / "ca_state"

            mat = nca._run_ca_json(["materialize"], state_dir=sd, ca_bin=self.ca_bin)
            self.assertEqual(mat["schema"], "rsi-noble-ca-slots/v1")
            self.assertEqual(len(mat["kernels"]), 4)

            gate = nca.paired_gate_ca([2, 2, 2, 3, 0, 2], ceiling_pct=75, state_dir=sd, ca_bin=self.ca_bin)
            self.assertTrue(gate["admit"])
            self.assertEqual(gate["wins"], 4)
            self.assertEqual(gate["losses"], 0)

            bridge = nca.export_and_verify_bridge(td_p / "bridge.json", state_dir=sd, ca_bin=self.ca_bin)
            self.assertEqual(bridge["status"], "mantle_bridge_exported_and_verified")
            self.assertGreaterEqual(bridge["castore_roots"], 4)

            sample = td_p / "sample.txt"
            sample.write_bytes(b"noble-v3-upgrade-smoke\n")
            put = nca.put_file(sample, state_dir=sd, ca_bin=self.ca_bin)
            out_file = td_p / "restored.txt"
            nca.get_file(put["full_blob_blake3"], out_file, state_dir=sd, ca_bin=self.ca_bin)
            self.assertEqual(out_file.read_bytes(), b"noble-v3-upgrade-smoke\n")

            bao = nca.bao_encode_and_verify(sample, td_p / "sample.bao.json", state_dir=sd, ca_bin=self.ca_bin)
            self.assertEqual(bao["status"], "bao_encoded_and_verified")
            self.assertEqual(len(bao["bao_root"]), 64)


if __name__ == "__main__":
    unittest.main()

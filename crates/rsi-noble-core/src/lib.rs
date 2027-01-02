//! Self-hosted native Noble v3 Functional Core for `rsi-lab`.
//!
//! End-to-end native Noble pipeline:
//! 1. Canonical native Noble SSA sources (`kernels/*.nssa`, zero transpiler in the TCB).
//! 2. Native x86-64 ELF64 `.so` lowering via `noble-lower compile-store-world-regalloc` ([`lower`]).
//! 3. Immutable BLAKE3 content-addressed persistence in the real **Noble Mantle CA Store**
//!    (`noble-iroh-store --backend snix`, [`ca_store`]).
//! 4. Anti-TOCTOU BLAKE3-pinned `dlopen` & native CPU execution of the compiled Noble machine code
//!    fetched directly from the Noble CA store ([`native_exec`]), with 100% differential parity
//!    against pure-Rust reference oracles ([`kernel`]).
//!
//! `kernel`, `port`, `lower`, and `ca_store` are strictly `#![forbid(unsafe_code)]`; all FFI
//! lives inside the isolated [`native_exec`] module.

pub mod ca_store;
pub mod kernel;
pub mod lower;
pub mod native_exec;
pub mod nssa_gate;
pub mod port;
pub mod proof;
pub mod rlvr_m2_ultra;

pub use ca_store::{
    compile_and_publish_arbitrary_nssa_to_ca_store, compile_and_publish_nssa_to_ca_store,
    BaoEncodeReceipt, BaoVerifyReceipt, CaPublishedNssaRecord, CaStoredKernelRecord,
    MantleBridgeReceipt, MantlePutReceipt, NobleCaStoreError, NobleCaStorePort, NobleIrohCaStore,
};
pub use kernel::{
    build_eval_request, differential_test_battery, evaluate_candidate_admission,
    reference_evidence_tlv_crc, reference_paired_gate, reference_q16_gemv_relu,
    reference_skill_router_dot, EvalJsonArg, EvalJsonCase, EvalJsonRequest, EvalJsonResponse,
    ExpectedBuf, KernelAdmissionVerdict, KernelContractSpec, KernelMetrics, NobleCoreKernelId,
};
pub use lower::{
    CliNobleLower, CompiledNobleElf, CompiledStoreWorld, NobleLowerError, NobleLowerPort,
    RegallocLowerReceipt, StoreWorldArtifactReceipt, StoreWorldLowerEnvelope,
};
pub use native_exec::{LoadedNativeKernel, NativeExecError};
pub use nssa_gate::{
    is_valid_blake3_hex64, parse_ct_policy_header, parse_pre_directives,
    parse_pre_directives_strict, run_noble_gate_smoke_with_port, validate_check_payload,
    validate_guard_payload, validate_lower_payload, validate_playground_payload,
    verify_ct_policy_covers_secrets, verify_nsrc_with_port, verify_nssa_with_port,
    verify_pre_directives_exact, CtPolicyRequirement, CtPolicySpec, LowerMode,
    LoweredArtifactInput, LoweredCodeSummary, NobleCheckHazard, NobleCheckPayload, NobleGateError, NobleGatePort,
    NobleGateSmokeReport, NobleToolchainPaths, NsrcPlaygroundOptions, NsrcPlaygroundReceipt,
    NssaGateOptions, NssaGateReceipt, PreDirective, SmokeCheckOutcome, ValidatedGuardSummary,
};
pub use port::{
    admit_candidate_kernel, verify_all_builtin_kernels, BuiltinKernelReceipt, CliNobleToolchain,
    NobleCoreError, NobleToolchainPort,
};
pub use proof::{
    certify_and_publish_kernel_to_ca_store, derive_kernel_identity_ids, kernel_proof_module_name,
    verify_certified_kernel_from_ca_store, CertifiedCaKernelRecord, NobleProofError,
    NobleProofTools, EXPECTED_TRIPLE_KERNEL_TRUST_MODEL,
};
pub use rlvr_m2_ultra::{
    compute_rlvr_reward, rollout_burst_floor_tok_s, select_promoted_schedule,
    verify_batch_parity_receipt, verify_eagle3_spec_receipt, verify_gen68_health_receipt,
    verify_hotswap_receipt, verify_mantle_runtime_purity, verify_prefix_reuse_receipt,
    verify_rlvr_receipt, verify_rollout_burst, verify_tool_exec_receipt, NobleBatchBenchReceipt,
    NobleBatchBenchRow, NobleBatchParitySummary, NobleEagle3SpecReceipt, NobleHotswapReceipt,
    NobleMantleRuntimePurityReceipt, NoblePrefixReuseReceipt, NobleRlvrAutotuneReceipt,
    NobleRlvrCandidate, NobleRlvrError, NobleRolloutBurstSummary, NobleStoreHealthReceipt,
    NobleVerifyExecReceipt, NOBLE_CONT_BATCH_BENCH_SCHEMA_V1,
    NOBLE_GEN68_MIN_CASTORE_ENVELOPES, NOBLE_GEN68_MIN_FN_CHAINS, NOBLE_GEN68_MIN_FN_FUSIONS,
    NOBLE_GEN68_MIN_FN_NODES, NOBLE_RLVR_AUTOTUNE_SCHEMA_V1,
};

#[cfg(test)]
mod tests {
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;

    static TEST_STORE_SEQ: AtomicU64 = AtomicU64::new(0);

    fn fresh_ca_store_dir(tag: &str) -> std::path::PathBuf {
        let seq = TEST_STORE_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "rsi_noble_ca_test_{}_{}_{}",
            tag,
            std::process::id(),
            seq
        ));
        let _ = fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn all_four_self_hosted_noble_kernels_pass_contracts_and_differential_parity() {
        let tc = CliNobleToolchain::discover();
        let receipts = verify_all_builtin_kernels(&tc).expect("all built-in Noble kernels must verify");
        assert_eq!(receipts.len(), 4);
        for r in &receipts {
            assert!(!r.ssa_blake3.is_empty(), "missing ssa_blake3 for {:?}", r.kernel_id);
            assert_eq!(r.cases_passed, r.cases_total);
            assert!(r.cases_total >= 15);
            if r.kernel_id == NobleCoreKernelId::PairedGate {
                assert!(r.ct_checked, "rsi_paired_gate must pass @ct constant-time verification");
            }
        }
    }

    #[test]
    fn native_nssa_lower_to_noble_ca_store_and_execute_all_64_vectors_on_cpu() {
        let state_dir = fresh_ca_store_dir("native_exec_64");
        let lower = CliNobleLower::discover();
        let ca_store = NobleIrohCaStore::discover(&state_dir);
        ca_store.init_store().expect("init Noble Mantle CA store");

        for id in NobleCoreKernelId::ALL {
            let spec = id.spec();
            let (rec, _compiled) =
                compile_and_publish_nssa_to_ca_store(&lower, &ca_store, id, spec.nssa_source)
                    .expect("compile .nssa -> ELF64 and publish into Noble CA store");

            // Confirm .nssa round-trips byte-for-byte from Noble CA store
            let fetched_nssa = ca_store
                .get_blob_verified(&rec.nssa_blob_blake3)
                .expect("fetch .nssa from Noble CA store");
            assert_eq!(fetched_nssa, spec.nssa_source.as_bytes());

            // Load compiled ELF64 .so directly from Noble CA store and execute natively on CPU!
            let loaded = LoadedNativeKernel::load_from_ca_store(&ca_store, &rec)
                .expect("dlopen CA-store-verified Noble ELF64 kernel");

            let cases = differential_test_battery(id);
            assert!(cases.len() >= 16);
            for (ci, case) in cases.iter().enumerate() {
                match id {
                    NobleCoreKernelId::SkillRouterDot => {
                        let EvalJsonArg::Buf { buf: ref q_v } = case.args[0] else { panic!("arg0") };
                        let EvalJsonArg::Buf { buf: ref c_v } = case.args[1] else { panic!("arg1") };
                        let EvalJsonArg::U64 { u64: nc } = case.args[2] else { panic!("arg2") };
                        let EvalJsonArg::U64 { u64: th } = case.args[3] else { panic!("arg3") };
                        let q: [u8; 16] = q_v.as_slice().try_into().expect("q16");
                        let cent: [u8; 64] = c_v.as_slice().try_into().expect("c64");
                        let got = loaded.call_skill_router_dot(&q, &cent, nc, th).expect("exec");
                        assert_eq!(got, case.expected_ret, "SkillRouterDot native mismatch on case {ci}");
                    }
                    NobleCoreKernelId::PairedGate => {
                        let EvalJsonArg::Buf { buf: ref p_v } = case.args[1] else { panic!("arg1") };
                        let EvalJsonArg::U64 { u64: n } = case.args[2] else { panic!("arg2") };
                        let EvalJsonArg::U64 { u64: ceil } = case.args[3] else { panic!("arg3") };
                        let pairs: [u8; 64] = p_v.as_slice().try_into().expect("p64");
                        let mut out = [0u8; 32];
                        let got = loaded.call_paired_gate(&mut out, &pairs, n, ceil).expect("exec");
                        assert_eq!(got, case.expected_ret, "PairedGate native ret mismatch on case {ci}");
                        assert_eq!(out.as_slice(), case.expected_bufs[0].bytes.as_slice(), "PairedGate native out mismatch on case {ci}");
                    }
                    NobleCoreKernelId::Q16GemvRelu => {
                        let EvalJsonArg::Buf { buf: ref io_v } = case.args[1] else { panic!("arg1") };
                        let EvalJsonArg::U64 { u64: rows } = case.args[2] else { panic!("arg2") };
                        let EvalJsonArg::U64 { u64: sc } = case.args[3] else { panic!("arg3") };
                        let io: [u8; 64] = io_v.as_slice().try_into().expect("io64");
                        let mut out = [0u8; 32];
                        let got = loaded.call_q16_gemv_relu(&mut out, &io, rows, sc).expect("exec");
                        assert_eq!(got, case.expected_ret, "Q16GemvRelu native ret mismatch on case {ci}");
                        assert_eq!(out.as_slice(), case.expected_bufs[0].bytes.as_slice(), "Q16GemvRelu native out mismatch on case {ci}");
                    }
                    NobleCoreKernelId::EvidenceTlvCrc => {
                        let EvalJsonArg::Buf { buf: ref io_v } = case.args[0] else { panic!("arg0") };
                        let EvalJsonArg::U64 { u64: len } = case.args[1] else { panic!("arg1") };
                        let EvalJsonArg::U64 { u64: mul } = case.args[2] else { panic!("arg2") };
                        let io: [u8; 128] = io_v.as_slice().try_into().expect("io128");
                        let got = loaded.call_evidence_tlv_crc(&io, len, mul).expect("exec");
                        assert_eq!(got, case.expected_ret, "EvidenceTlvCrc native mismatch on case {ci}");
                    }
                }
            }
        }

        // Verify CA store deduplication on re-publish (chunks_reused >= 1, chunks_written == 0)
        let dup_put = ca_store
            .put_blob_verified(NobleCoreKernelId::PairedGate.spec().nssa_source.as_bytes())
            .expect("re-publish identical .nssa");
        assert_eq!(dup_put.chunks_written, 0);
        assert!(dup_put.chunks_reused >= 1);

        let _ = fs::remove_dir_all(&state_dir);
    }

    #[test]
    fn red_team_ca_store_blob_tamper_fails_closed_before_dlopen() {
        let state_dir = fresh_ca_store_dir("tamper");
        let lower = CliNobleLower::discover();
        let ca_store = NobleIrohCaStore::discover(&state_dir);
        ca_store.init_store().expect("init Noble Mantle CA store");

        let (rec, _) = compile_and_publish_nssa_to_ca_store(
            &lower,
            &ca_store,
            NobleCoreKernelId::PairedGate,
            NobleCoreKernelId::PairedGate.spec().nssa_source,
        )
        .expect("publish PairedGate");

        // Corrupt 1 bit in the CA store castore blob content on disk
        let castore_dir = state_dir.join("mantle").join("castore");
        let mut tampered = false;
        for entry in fs::read_dir(&castore_dir).expect("read castore dir") {
            let content_path = entry.expect("dir entry").path().join("content");
            if content_path.is_file() {
                let mut bytes = fs::read(&content_path).expect("read blob");
                if bytes.starts_with(b"\x7fELF") {
                    let last = bytes.len() - 1;
                    bytes[last] ^= 0x01;
                    fs::write(&content_path, &bytes).expect("tamper elf blob");
                    tampered = true;
                    break;
                }
            }
        }
        assert!(tampered, "expected to locate ELF64 blob inside Noble Mantle castore");

        let err = LoadedNativeKernel::load_from_ca_store(&ca_store, &rec)
            .err()
            .expect("tampered CA store ELF MUST fail closed before dlopen");
        assert!(
            matches!(err, NativeExecError::CaStore(_)),
            "expected CaStore integrity failure, got {err:?}"
        );

        let _ = fs::remove_dir_all(&state_dir);
    }

    #[test]
    fn red_team_secret_branch_in_paired_gate_is_rejected() {
        let tc = CliNobleToolchain::discover();
        let leaky_candidate = r#"
/// @pre writable_const 0 32
/// @pre readable_const 1 64
/// @pre arg_bounds 2 1 64
/// @pre arg_bounds 3 0 100
/// @post ret >= 0
/// @ct public(out, n, ceiling_pct) secret(pairs)
pub fn rsi_paired_gate(out: &mut [u8], pairs: &[u8], n: u64, ceiling_pct: u64) -> i64 {
    let mut wins: u64 = 0u64;
    let mut losses: u64 = 0u64;
    let mut g0_pass: u64 = 0u64;
    let mut g1_pass: u64 = 0u64;
    for i in 0..n {
        let byte_v: u64 = pairs[i & 63u64] as u64;
        if (byte_v & 1u64) != 0u64 {
            g0_pass = g0_pass.wrapping_add(1u64);
        }
        if ((byte_v >> 1u64) & 1u64) != 0u64 {
            g1_pass = g1_pass.wrapping_add(1u64);
        }
    }
    write_u64_le(out, 0u64, wins);
    write_u64_le(out, 8u64, losses);
    write_u64_le(out, 16u64, g0_pass);
    write_u64_le(out, 24u64, g1_pass);
    return 0i64;
}
"#;
        let verdict = admit_candidate_kernel(&tc, NobleCoreKernelId::PairedGate, leaky_candidate)
            .expect("verifier should return structured rejection");
        assert!(
            matches!(verdict, KernelAdmissionVerdict::RejectContractViolation { .. }),
            "expected RejectContractViolation for secret-dependent branch, got {verdict:?}"
        );
    }

    #[test]
    fn red_team_behavioral_regression_and_complexity_regression_rejected() {
        let tc = CliNobleToolchain::discover();
        let wrong_cand = r#"
/// @pre readable_const 0 16
/// @pre readable_const 1 64
/// @pre arg_bounds 2 1 4
/// @pre arg_bounds 3 0 1048576
/// @post ret >= -1
pub fn rsi_skill_router_dot(query: &[u8], centroids: &[u8], n_clusters: u64, threshold: u64) -> i64 {
    let _q: u64 = query[0u64] as u64;
    let _c: u64 = centroids[0u64] as u64;
    let _n: u64 = n_clusters.wrapping_add(threshold);
    return 0i64;
}
"#;
        let v_bad = admit_candidate_kernel(&tc, NobleCoreKernelId::SkillRouterDot, wrong_cand)
            .expect("verifier should return structured mismatch");
        assert!(matches!(
            v_bad,
            KernelAdmissionVerdict::RejectBehavioralMismatch { .. }
        ));

        let v_eq = admit_candidate_kernel(
            &tc,
            NobleCoreKernelId::SkillRouterDot,
            NobleCoreKernelId::SkillRouterDot.spec().source,
        )
        .expect("identical baseline should verify");
        assert!(matches!(
            v_eq,
            KernelAdmissionVerdict::RetainEquivalent { .. }
        ));

        let bloated = NobleCoreKernelId::SkillRouterDot.spec().source.replace(
            "let mut best_score: u64 = 0u64;",
            "let mut best_score: u64 = 0u64;\n    let mut _waste1: u64 = n_clusters.wrapping_add(1u64);\n    let mut _waste2: u64 = _waste1.wrapping_mul(3u64);\n    let mut _waste3: u64 = _waste2.wrapping_sub(2u64);",
        );
        let v_bloat = admit_candidate_kernel(&tc, NobleCoreKernelId::SkillRouterDot, &bloated)
            .expect("bloated equivalent candidate should evaluate cleanly");
        assert!(matches!(
            v_bloat,
            KernelAdmissionVerdict::RejectComplexityRegression { .. }
        ));
    }

    #[test]
    fn optimized_candidate_with_fewer_nssa_stmts_is_admitted() {
        let tc = CliNobleToolchain::discover();
        let opt_cand = r#"
/// @pre readable_const 0 16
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
"#;
        let v_opt = admit_candidate_kernel(&tc, NobleCoreKernelId::SkillRouterDot, opt_cand)
            .expect("optimized candidate should evaluate cleanly");
        assert!(matches!(
            v_opt,
            KernelAdmissionVerdict::AdmitOptimized { .. }
        ));
    }

    #[test]
    fn red_team_tampered_release_receipt_blocks_certified_dlopen() {
        let state_dir = fresh_ca_store_dir("tamper_receipt");
        let lower = CliNobleLower::discover();
        let ca_store = NobleIrohCaStore::discover(&state_dir);
        let tools = NobleProofTools::discover();
        ca_store.init_store().expect("init Noble Mantle CA store");

        let spec = NobleCoreKernelId::PairedGate.spec();
        let sw = lower
            .compile_nssa_to_store_world(spec.nssa_source, Some(spec.fn_name))
            .expect("compile StoreWorld PairedGate");
        let nssa_put = ca_store
            .put_blob_verified(spec.nssa_source.as_bytes())
            .expect("put nssa");
        let bin_put = ca_store.put_blob_verified(&sw.bin_bytes).expect("put bin");
        let elf_put = ca_store.put_blob_verified(&sw.elf_bytes).expect("put elf");
        let forged_manifest_put = ca_store
            .put_blob_verified(b"{\"schema\":\"forged\"}\n")
            .expect("put forged manifest");
        let forged_receipt_put = ca_store
            .put_blob_verified(b"{\"schema\":\"noble-pcc-release-receipt/v2\",\"trust_model\":\"forged\"}\n")
            .expect("put forged receipt");

        let (spec_id, contract_id, abi_id) = derive_kernel_identity_ids(NobleCoreKernelId::PairedGate);
        let forged = CertifiedCaKernelRecord {
            kernel_id: NobleCoreKernelId::PairedGate,
            fn_name: sw.receipt.fn_name,
            module_name: kernel_proof_module_name(NobleCoreKernelId::PairedGate).to_owned(),
            nssa_blob_blake3: nssa_put.full_blob_blake3,
            ssa_blake3: sw.receipt.ssa_blake3,
            store_world_bin_blake3: bin_put.full_blob_blake3,
            store_world_bin_len: sw.bin_bytes.len(),
            store_world_elf_blake3: elf_put.full_blob_blake3,
            static_stack_bound_bytes: sw.receipt.static_stack_bound_bytes as u64,
            lean_source_blake3: "00".repeat(32),
            ndjson_proof_blake3: "00".repeat(32),
            ndjson_byte_len: 0,
            ndjson_chunks_total: 0,
            ndjson_chunks_reused: 0,
            ndjson_chunks_written: 0,
            spec_id,
            contract_id,
            abi_id,
            lms_pubkey_hex: "00".repeat(56),
            manifest_blob_blake3: forged_manifest_put.full_blob_blake3,
            manifest_blake3: "00".repeat(32),
            receipt_blob_blake3: forged_receipt_put.full_blob_blake3,
            receipt_blake3: "00".repeat(32),
            claim_id: "11".repeat(32),
            target_theorem: "RsiPairedGateProof.sw_pcc_sound".to_owned(),
            target_theorem_ast_blake3: "00".repeat(32),
            semantics_closure_blake3: "00".repeat(32),
            trust_model: EXPECTED_TRIPLE_KERNEL_TRUST_MODEL.to_owned(),
            statement_authority: "consumer_generated".to_owned(),
            verification_depth: "compilation_verified".to_owned(),
            certified_bound_blake3: None,
            axioms: vec!["propext".to_owned()],
            nanoda_sha256: "00".repeat(32),
            nanoda_stack_size_bytes: 8 * 1024 * 1024,
            con_ron_sha256: "00".repeat(32),
            con_ron_declarations_checked: 1,
            leanchecker_paranoid_sha256: "00".repeat(32),
        };

        let err = LoadedNativeKernel::load_certified_from_ca_store(&ca_store, &tools, &forged)
            .err()
            .expect("forged/tampered ReleaseReceipt MUST fail closed before dlopen");
        assert!(
            matches!(err, NativeExecError::ProofVerification(_)),
            "expected ProofVerification denial, got {err:?}"
        );

        let _ = fs::remove_dir_all(&state_dir);
    }

    #[test]
    fn noble_mantle_ca_store_arbitrary_nssa_bridge_and_bao_roundtrip_plus_tamper() {
        let state_dir = fresh_ca_store_dir("mantle_bridge_bao");
        let lower = CliNobleLower::discover();
        let ca_store = NobleIrohCaStore::discover(&state_dir);

        let info = ca_store.store_info().expect("mantle-info ready");
        assert_eq!(info["status"].as_str(), Some("mantle_store_ready"));
        assert_eq!(info["backend"].as_str(), Some("snix"));

        // Publish arbitrary .nssa -> native ELF64 .so into Noble Mantle CA Store
        let spec = NobleCoreKernelId::SkillRouterDot.spec();
        let pub1 = compile_and_publish_arbitrary_nssa_to_ca_store(
            &lower,
            &ca_store,
            spec.nssa_source,
            Some(spec.fn_name),
        )
        .expect("compile & publish arbitrary .nssa to Mantle CA Store");
        assert_eq!(pub1.nssa_blob_blake3.len(), 64);
        assert_eq!(pub1.elf_blob_blake3.len(), 64);

        // Second publish of identical .nssa must hit chunk deduplication
        let pub2 = compile_and_publish_arbitrary_nssa_to_ca_store(
            &lower,
            &ca_store,
            spec.nssa_source,
            Some(spec.fn_name),
        )
        .expect("re-publish identical .nssa");
        assert_eq!(pub1.nssa_blob_blake3, pub2.nssa_blob_blake3);
        assert!(pub2.nssa_chunks_reused >= 1);

        // Export & verify Mantle crunch-store bridge manifest fail-closed
        let bridge_path = state_dir.join("bridge_manifest.json");
        let exp = ca_store
            .export_bridge(&bridge_path)
            .expect("mantle-export-bridge");
        assert_eq!(exp.status, "mantle_bridge_exported");
        assert!(exp.castore_roots >= 2);
        let ver = ca_store
            .verify_bridge(&bridge_path)
            .expect("mantle-verify-bridge");
        assert_eq!(ver.status, "mantle_bridge_verified");
        assert_eq!(ver.export_blake3, exp.export_blake3);

        // Bao 4 KiB stream encode + verify + red-team tamper refusal
        let payload_path = state_dir.join("sample_payload.json");
        let bao_path = state_dir.join("sample_payload.bao.json");
        let out_path = state_dir.join("sample_payload.verified.json");
        let sample = b"{\"schema\":\"rsi-lab.bao-test.v1\",\"gen\":3}\n";
        fs::write(&payload_path, sample).expect("write sample");
        let enc = ca_store
            .bao_encode(&payload_path, &bao_path)
            .expect("bao-encode");
        assert_eq!(enc.status, "bao_stream_encoded");
        assert_eq!(enc.bao_root.len(), 64);

        let ok = ca_store
            .bao_verify(&bao_path, &enc.bao_root, Some(&out_path))
            .expect("bao-verify");
        assert_eq!(ok.verified_bytes, sample.len());
        assert_eq!(fs::read(&out_path).expect("read verified"), sample);

        // Wrong Bao root MUST fail closed
        let bad_root = "ff".repeat(32);
        assert!(
            ca_store.bao_verify(&bao_path, &bad_root, None).is_err(),
            "wrong Bao expected root MUST fail closed"
        );

        let _ = fs::remove_dir_all(&state_dir);
    }
}

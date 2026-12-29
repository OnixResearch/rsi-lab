#![forbid(unsafe_code)]
//! CLI for materializing and executing self-hosted `rsi-lab` Noble v3 kernels from the Noble CA Store.
//!
//! Subcommands:
//! - `materialize --state-dir <DIR>`: compile all 4 canonical `.nssa` kernels via `noble-lower`,
//!   publish `.nssa` + ELF64 `.so` blobs into the Noble Mantle CA store (`noble-iroh-store`),
//!   verify all 64/64 differential vectors via native x86-64 CPU execution, and write
//!   `<DIR>/rsi_noble_slots.json`.
//! - `paired-gate --state-dir <DIR> --pairs <0,1,2,3,...> --ceiling-pct <0..100>`:
//!   load `rsi_paired_gate` ELF64 `.so` directly from the Noble CA store by BLAKE3 digest and
//!   execute the compiled constant-time x86-64 machine code on CPU.

use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use rsi_noble_core::ca_store::NobleWorldStorePort;
use rsi_noble_core::lower::NobleV3LowerExtPort;
use rsi_noble_core::port::{CliNobleGuard, NobleGuardPort};
use rsi_noble_core::{
    admit_candidate_kernel, certify_and_publish_kernel_to_ca_store,
    compile_and_publish_arbitrary_nssa_to_ca_store, compile_and_publish_nssa_to_ca_store,
    differential_test_battery, CaStoredKernelRecord, CertifiedCaKernelRecord, CliNobleLower,
    CliNobleToolchain, EvalJsonArg, KernelAdmissionVerdict, LoadedNativeKernel, NobleCaStorePort,
    NobleCoreKernelId, NobleIrohCaStore, NobleProofTools,
};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
struct RsiNobleSlotManifest {
    schema: String,
    store_backend: String,
    kernels: Vec<CaStoredKernelRecord>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct RsiNobleCertifiedSlotManifest {
    schema: String,
    store_backend: String,
    trust_model: String,
    kernels: Vec<CertifiedCaKernelRecord>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct EvolvedMetaKernelRecord {
    kernel_id: NobleCoreKernelId,
    generation: u64,
    parent_elf_blake3: Option<String>,
    rs_blob_blake3: String,
    nssa_stmt_count: usize,
    nssa_branch_count: usize,
    slot: CaStoredKernelRecord,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct RsiNobleMetaKernelManifest {
    schema: String,
    store_backend: String,
    kernels: Vec<EvolvedMetaKernelRecord>,
}

fn meta_kernel_manifest_path(state_dir: &Path) -> PathBuf {
    state_dir.join("rsi_noble_meta_kernels.json")
}

fn parse_kernel_id(raw: &str) -> Result<NobleCoreKernelId, String> {
    match raw.trim() {
        "skill_router_dot" | "rsi_skill_router_dot" => Ok(NobleCoreKernelId::SkillRouterDot),
        "paired_gate" | "rsi_paired_gate" => Ok(NobleCoreKernelId::PairedGate),
        "q16_gemv_relu" | "rsi_q16_gemv_relu" => Ok(NobleCoreKernelId::Q16GemvRelu),
        "evidence_tlv_crc" | "rsi_evidence_tlv_crc" => Ok(NobleCoreKernelId::EvidenceTlvCrc),
        other => Err(format!(
            "unknown kernel `{other}` (expected skill_router_dot|paired_gate|q16_gemv_relu|evidence_tlv_crc)"
        )),
    }
}

fn arg_val(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

fn arg_vals(args: &[String], flag: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < args.len() {
        if args[i] == flag
            && let Some(v) = args.get(i + 1)
        {
            out.push(v.clone());
            i += 2;
            continue;
        }
        i += 1;
    }
    out
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn default_world_dir(state_dir: &Path, args: &[String]) -> PathBuf {
    arg_val(args, "--world-dir")
        .or_else(|| arg_val(args, "--store-dir"))
        .map(PathBuf::from)
        .unwrap_or_else(|| state_dir.join("nmd1-world"))
}

fn manifest_path(state_dir: &Path) -> PathBuf {
    state_dir.join("rsi_noble_slots.json")
}

fn certified_manifest_path(state_dir: &Path) -> PathBuf {
    state_dir.join("rsi_noble_certified_slots.json")
}

fn verify_loaded_differential_battery(
    id: NobleCoreKernelId,
    loaded: &LoadedNativeKernel,
) -> Result<(), String> {
    for (ci, case) in differential_test_battery(id).iter().enumerate() {
        match id {
            NobleCoreKernelId::SkillRouterDot => {
                let (
                    EvalJsonArg::Buf { buf: q_v },
                    EvalJsonArg::Buf { buf: c_v },
                    EvalJsonArg::U64 { u64: nc },
                    EvalJsonArg::U64 { u64: th },
                ) = (&case.args[0], &case.args[1], &case.args[2], &case.args[3])
                else {
                    return Err("malformed SkillRouterDot test vector".to_owned());
                };
                let q: [u8; 16] = q_v.as_slice().try_into().map_err(|_| "q16 len")?;
                let cent: [u8; 64] = c_v.as_slice().try_into().map_err(|_| "c64 len")?;
                let got = loaded
                    .call_skill_router_dot(&q, &cent, *nc, *th)
                    .map_err(|e| e.to_string())?;
                if got != case.expected_ret {
                    return Err(format!("SkillRouterDot case {ci} mismatch"));
                }
            }
            NobleCoreKernelId::PairedGate => {
                let (
                    EvalJsonArg::Buf { buf: p_v },
                    EvalJsonArg::U64 { u64: n },
                    EvalJsonArg::U64 { u64: ceil },
                ) = (&case.args[1], &case.args[2], &case.args[3])
                else {
                    return Err("malformed PairedGate test vector".to_owned());
                };
                let pairs: [u8; 64] = p_v.as_slice().try_into().map_err(|_| "p64 len")?;
                let mut out = [0u8; 32];
                let got = loaded
                    .call_paired_gate(&mut out, &pairs, *n, *ceil)
                    .map_err(|e| e.to_string())?;
                if got != case.expected_ret || out.as_slice() != case.expected_bufs[0].bytes.as_slice() {
                    return Err(format!("PairedGate case {ci} mismatch"));
                }
            }
            NobleCoreKernelId::Q16GemvRelu => {
                let (
                    EvalJsonArg::Buf { buf: io_v },
                    EvalJsonArg::U64 { u64: rows },
                    EvalJsonArg::U64 { u64: sc },
                ) = (&case.args[1], &case.args[2], &case.args[3])
                else {
                    return Err("malformed Q16GemvRelu test vector".to_owned());
                };
                let io: [u8; 64] = io_v.as_slice().try_into().map_err(|_| "io64 len")?;
                let mut out = [0u8; 32];
                let got = loaded
                    .call_q16_gemv_relu(&mut out, &io, *rows, *sc)
                    .map_err(|e| e.to_string())?;
                if got != case.expected_ret || out.as_slice() != case.expected_bufs[0].bytes.as_slice() {
                    return Err(format!("Q16GemvRelu case {ci} mismatch"));
                }
            }
            NobleCoreKernelId::EvidenceTlvCrc => {
                let (
                    EvalJsonArg::Buf { buf: io_v },
                    EvalJsonArg::U64 { u64: len },
                    EvalJsonArg::U64 { u64: mul },
                ) = (&case.args[0], &case.args[1], &case.args[2])
                else {
                    return Err("malformed EvidenceTlvCrc test vector".to_owned());
                };
                let io: [u8; 128] = io_v.as_slice().try_into().map_err(|_| "io128 len")?;
                let got = loaded
                    .call_evidence_tlv_crc(&io, *len, *mul)
                    .map_err(|e| e.to_string())?;
                if got != case.expected_ret {
                    return Err(format!("EvidenceTlvCrc case {ci} mismatch"));
                }
            }
        }
    }
    Ok(())
}

fn cmd_materialize(state_dir: &Path) -> Result<(), String> {
    let lower = CliNobleLower::discover();
    let ca_store = NobleIrohCaStore::discover(state_dir);
    ca_store.init_store().map_err(|e| e.to_string())?;

    let mut records = Vec::with_capacity(NobleCoreKernelId::ALL.len());
    for id in NobleCoreKernelId::ALL {
        let spec = id.spec();
        let (rec, _) = compile_and_publish_nssa_to_ca_store(&lower, &ca_store, id, spec.nssa_source)
            .map_err(|e| e.to_string())?;
        let loaded =
            LoadedNativeKernel::load_from_ca_store(&ca_store, &rec).map_err(|e| e.to_string())?;
        verify_loaded_differential_battery(id, &loaded)?;
        records.push(rec);
    }

    let manifest = RsiNobleSlotManifest {
        schema: "rsi-noble-ca-slots/v1".to_owned(),
        store_backend: "noble-mantle-snix".to_owned(),
        kernels: records,
    };
    let json = serde_json::to_string_pretty(&manifest).map_err(|e| e.to_string())?;
    fs::write(manifest_path(state_dir), format!("{json}\n")).map_err(|e| e.to_string())?;
    println!("{json}");
    Ok(())
}

fn cmd_certify_all(state_dir: &Path) -> Result<(), String> {
    let lower = CliNobleLower::discover();
    let ca_store = NobleIrohCaStore::discover(state_dir);
    let tools = NobleProofTools::discover();
    ca_store.init_store().map_err(|e| e.to_string())?;

    let mut certified = Vec::with_capacity(NobleCoreKernelId::ALL.len());
    for (idx, id) in NobleCoreKernelId::ALL.iter().copied().enumerate() {
        let rec = certify_and_publish_kernel_to_ca_store(&lower, &ca_store, &tools, id, idx as u32)
            .map_err(|e| e.to_string())?;
        let loaded = LoadedNativeKernel::load_certified_from_ca_store(&ca_store, &tools, &rec)
            .map_err(|e| e.to_string())?;
        verify_loaded_differential_battery(id, &loaded)?;
        certified.push(rec);
    }

    let manifest = RsiNobleCertifiedSlotManifest {
        schema: "rsi-noble-certified-ca-slots/v1".to_owned(),
        store_backend: "noble-mantle-snix".to_owned(),
        trust_model: rsi_noble_core::EXPECTED_TRIPLE_KERNEL_TRUST_MODEL.to_owned(),
        kernels: certified,
    };
    let json = serde_json::to_string_pretty(&manifest).map_err(|e| e.to_string())?;
    fs::write(certified_manifest_path(state_dir), format!("{json}\n")).map_err(|e| e.to_string())?;
    println!("{json}");
    Ok(())
}

fn cmd_paired_gate(state_dir: &Path, pairs_csv: &str, ceiling_pct: u64) -> Result<(), String> {
    let mut pairs = [0u8; 64];
    let mut n = 0usize;
    for tok in pairs_csv.split(',').filter(|s| !s.trim().is_empty()) {
        if n >= 64 {
            return Err("maximum 64 paired items supported by rsi_paired_gate".to_owned());
        }
        let v: u8 = tok.trim().parse().map_err(|_| format!("invalid pair code {tok:?}"))?;
        if v > 3 {
            return Err(format!("pair code must be in 0..=3, got {v}"));
        }
        pairs[n] = v;
        n += 1;
    }
    if n == 0 {
        return Err("at least 1 pair required".to_owned());
    }

    let ca_store = NobleIrohCaStore::discover(state_dir);
    let cert_path = certified_manifest_path(state_dir);
    let (loaded, execution_mode, elf_b3, ssa_b3, receipt_b3, claim_id, trust_model) =
        if cert_path.is_file() {
            let raw = fs::read_to_string(&cert_path).map_err(|e| e.to_string())?;
            let cert_manifest: RsiNobleCertifiedSlotManifest =
                serde_json::from_str(&raw).map_err(|e| e.to_string())?;
            let rec = cert_manifest
                .kernels
                .iter()
                .find(|k| k.kernel_id == NobleCoreKernelId::PairedGate)
                .ok_or_else(|| "PairedGate kernel not in certified slot manifest".to_owned())?;
            let tools = NobleProofTools::discover();
            let loaded = LoadedNativeKernel::load_certified_from_ca_store(&ca_store, &tools, rec)
                .map_err(|e| e.to_string())?;
            (
                loaded,
                "certified_triple_kernel_noble_ca_store",
                rec.store_world_elf_blake3.clone(),
                rec.ssa_blake3.clone(),
                Some(rec.receipt_blake3.clone()),
                Some(rec.claim_id.clone()),
                Some(rec.trust_model.clone()),
            )
        } else {
            let raw_manifest = fs::read_to_string(manifest_path(state_dir)).map_err(|e| e.to_string())?;
            let manifest: RsiNobleSlotManifest =
                serde_json::from_str(&raw_manifest).map_err(|e| e.to_string())?;
            let rec = manifest
                .kernels
                .iter()
                .find(|k| k.kernel_id == NobleCoreKernelId::PairedGate)
                .ok_or_else(|| "PairedGate kernel not materialized in slot manifest".to_owned())?;
            let loaded = LoadedNativeKernel::load_from_ca_store(&ca_store, rec)
                .map_err(|e| e.to_string())?;
            (
                loaded,
                "native_noble_elf64_ca_store",
                rec.elf_blob_blake3.clone(),
                rec.ssa_blake3.clone(),
                None,
                None,
                None,
            )
        };

    let mut out = [0u8; 32];
    let admit = loaded
        .call_paired_gate(&mut out, &pairs, n as u64, ceiling_pct)
        .map_err(|e| e.to_string())?;

    let wins = u64::from_le_bytes(out[0..8].try_into().map_err(|_| "wins slice")?);
    let losses = u64::from_le_bytes(out[8..16].try_into().map_err(|_| "losses slice")?);
    let g0_pass = u64::from_le_bytes(out[16..24].try_into().map_err(|_| "g0 slice")?);
    let g1_pass = u64::from_le_bytes(out[24..32].try_into().map_err(|_| "g1 slice")?);

    let resp = serde_json::json!({
        "kernel": loaded.record().fn_name,
        "execution_mode": execution_mode,
        "elf_blob_blake3": elf_b3,
        "ssa_blake3": ssa_b3,
        "receipt_blake3": receipt_b3,
        "claim_id": claim_id,
        "trust_model": trust_model,
        "n": n,
        "ceiling_pct": ceiling_pct,
        "wins": wins,
        "losses": losses,
        "g0_pass": g0_pass,
        "g1_pass": g1_pass,
        "admit": admit == 1,
    });
    println!("{}", serde_json::to_string_pretty(&resp).map_err(|e| e.to_string())?);
    Ok(())
}

fn cmd_store_info(state_dir: &Path) -> Result<(), String> {
    let ca_store = NobleIrohCaStore::discover(state_dir);
    let mut info = ca_store.store_info().map_err(|e| e.to_string())?;
    let has_slots = manifest_path(state_dir).is_file();
    let has_certified = certified_manifest_path(state_dir).is_file();
    if let Some(obj) = info.as_object_mut() {
        obj.insert("has_slot_manifest".to_owned(), serde_json::json!(has_slots));
        obj.insert(
            "has_certified_slot_manifest".to_owned(),
            serde_json::json!(has_certified),
        );
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&info).map_err(|e| e.to_string())?
    );
    Ok(())
}

fn cmd_put_blob(state_dir: &Path, input_path: &Path) -> Result<(), String> {
    let bytes = fs::read(input_path)
        .map_err(|e| format!("failed to read `{}`: {e}", input_path.display()))?;
    let ca_store = NobleIrohCaStore::discover(state_dir);
    ca_store.init_store().map_err(|e| e.to_string())?;
    let receipt = ca_store
        .put_blob_verified(&bytes)
        .map_err(|e| e.to_string())?;
    println!(
        "{}",
        serde_json::to_string_pretty(&receipt).map_err(|e| e.to_string())?
    );
    Ok(())
}

fn cmd_get_blob(state_dir: &Path, blake3_hex: &str, out_path: &Path) -> Result<(), String> {
    let ca_store = NobleIrohCaStore::discover(state_dir);
    let bytes = ca_store
        .get_blob_verified(blake3_hex)
        .map_err(|e| e.to_string())?;
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    fs::write(out_path, &bytes).map_err(|e| e.to_string())?;
    let resp = serde_json::json!({
        "status": "blob_verified",
        "blake3": blake3_hex,
        "byte_len": bytes.len(),
        "out": out_path.display().to_string(),
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&resp).map_err(|e| e.to_string())?
    );
    Ok(())
}

fn cmd_verify_blob(state_dir: &Path, blake3_hex: &str) -> Result<(), String> {
    let ca_store = NobleIrohCaStore::discover(state_dir);
    let bytes = ca_store
        .get_blob_verified(blake3_hex)
        .map_err(|e| e.to_string())?;
    let resp = serde_json::json!({
        "status": "blob_verified",
        "blake3": blake3_hex,
        "byte_len": bytes.len(),
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&resp).map_err(|e| e.to_string())?
    );
    Ok(())
}

fn cmd_publish_nssa(
    state_dir: &Path,
    nssa_path: &Path,
    fn_name: Option<&str>,
) -> Result<(), String> {
    let nssa_source = fs::read_to_string(nssa_path)
        .map_err(|e| format!("failed to read `{}`: {e}", nssa_path.display()))?;
    let lower = CliNobleLower::discover();
    let ca_store = NobleIrohCaStore::discover(state_dir);
    ca_store.init_store().map_err(|e| e.to_string())?;
    let rec = compile_and_publish_arbitrary_nssa_to_ca_store(
        &lower,
        &ca_store,
        &nssa_source,
        fn_name,
    )
    .map_err(|e| e.to_string())?;
    println!(
        "{}",
        serde_json::to_string_pretty(&rec).map_err(|e| e.to_string())?
    );
    Ok(())
}

fn cmd_export_bridge(state_dir: &Path, out_path: &Path) -> Result<(), String> {
    let ca_store = NobleIrohCaStore::discover(state_dir);
    let rcpt = ca_store
        .export_bridge(out_path)
        .map_err(|e| e.to_string())?;
    println!(
        "{}",
        serde_json::to_string_pretty(&rcpt).map_err(|e| e.to_string())?
    );
    Ok(())
}

fn cmd_verify_bridge(state_dir: &Path, in_path: &Path) -> Result<(), String> {
    let ca_store = NobleIrohCaStore::discover(state_dir);
    let rcpt = ca_store
        .verify_bridge(in_path)
        .map_err(|e| e.to_string())?;
    println!(
        "{}",
        serde_json::to_string_pretty(&rcpt).map_err(|e| e.to_string())?
    );
    Ok(())
}

fn cmd_bao_encode(state_dir: &Path, in_path: &Path, out_path: &Path) -> Result<(), String> {
    let ca_store = NobleIrohCaStore::discover(state_dir);
    let rcpt = ca_store
        .bao_encode(in_path, out_path)
        .map_err(|e| e.to_string())?;
    println!(
        "{}",
        serde_json::to_string_pretty(&rcpt).map_err(|e| e.to_string())?
    );
    Ok(())
}

fn cmd_bao_verify(
    state_dir: &Path,
    in_path: &Path,
    expected_root: &str,
    out_path: Option<&Path>,
) -> Result<(), String> {
    let ca_store = NobleIrohCaStore::discover(state_dir);
    let rcpt = ca_store
        .bao_verify(in_path, expected_root, out_path)
        .map_err(|e| e.to_string())?;
    println!(
        "{}",
        serde_json::to_string_pretty(&rcpt).map_err(|e| e.to_string())?
    );
    Ok(())
}

fn cmd_verify_certified(state_dir: &Path) -> Result<(), String> {
    let cert_path = certified_manifest_path(state_dir);
    let raw = fs::read_to_string(&cert_path)
        .map_err(|e| format!("failed to read `{}`: {e}", cert_path.display()))?;
    let manifest: RsiNobleCertifiedSlotManifest =
        serde_json::from_str(&raw).map_err(|e| e.to_string())?;
    let ca_store = NobleIrohCaStore::discover(state_dir);
    let tools = NobleProofTools::discover();

    let mut verified_kernels = Vec::with_capacity(manifest.kernels.len());
    for rec in &manifest.kernels {
        let loaded = LoadedNativeKernel::load_certified_from_ca_store(&ca_store, &tools, rec)
            .map_err(|e| e.to_string())?;
        verify_loaded_differential_battery(rec.kernel_id, &loaded)?;
        verified_kernels.push(serde_json::json!({
            "kernel_id": rec.kernel_id,
            "fn_name": rec.fn_name,
            "claim_id": rec.claim_id,
            "receipt_blake3": rec.receipt_blake3,
            "store_world_elf_blake3": rec.store_world_elf_blake3,
            "trust_model": rec.trust_model,
            "differential_cases": differential_test_battery(rec.kernel_id).len(),
        }));
    }
    let resp = serde_json::json!({
        "status": "all_certified_kernels_verified",
        "store_backend": manifest.store_backend,
        "trust_model": manifest.trust_model,
        "verified_count": verified_kernels.len(),
        "kernels": verified_kernels,
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&resp).map_err(|e| e.to_string())?
    );
    Ok(())
}

fn cmd_ouroboros_bootstrap(
    state_dir: &Path,
    store_dir: &Path,
    repo_root: Option<&Path>,
) -> Result<(), String> {
    let ca_store = NobleIrohCaStore::discover(state_dir);
    let rcpt = ca_store
        .ouroboros_bootstrap(store_dir, repo_root)
        .map_err(|e| e.to_string())?;
    println!(
        "{}",
        serde_json::to_string_pretty(&rcpt).map_err(|e| e.to_string())?
    );
    Ok(())
}

fn cmd_ouroboros_verify(state_dir: &Path, store_dir: &Path) -> Result<(), String> {
    let ca_store = NobleIrohCaStore::discover(state_dir);
    let rcpt = ca_store
        .ouroboros_verify(store_dir)
        .map_err(|e| e.to_string())?;
    println!(
        "{}",
        serde_json::to_string_pretty(&rcpt).map_err(|e| e.to_string())?
    );
    Ok(())
}

fn cmd_evolve_kernel(state_dir: &Path, kernel_raw: &str, candidate_rs_path: &Path) -> Result<(), String> {
    let id = parse_kernel_id(kernel_raw)?;
    let cand_rs = fs::read_to_string(candidate_rs_path)
        .map_err(|e| format!("failed to read `{}`: {e}", candidate_rs_path.display()))?;
    let tc = CliNobleToolchain::discover();
    let verdict = admit_candidate_kernel(&tc, id, &cand_rs).map_err(|e| e.to_string())?;
    let (nssa_stmts, nssa_branches) = match verdict {
        KernelAdmissionVerdict::AdmitOptimized { candidate, .. } => {
            (candidate.nssa_stmt_count, candidate.nssa_branch_count)
        }
        other => {
            let resp = serde_json::json!({
                "status": "rejected",
                "admitted": false,
                "kernel_id": id,
                "verdict": format!("{other:?}"),
            });
            println!(
                "{}",
                serde_json::to_string_pretty(&resp).map_err(|e| e.to_string())?
            );
            return Ok(());
        }
    };

    // Transpile verified Rust candidate -> .nssa -> native ELF64 .so and publish into Mantle CA Store
    let nssa_src = tc
        .transpile_rust_to_nssa(&cand_rs)
        .map_err(|e| e.to_string())?;
    let lower = CliNobleLower::discover();
    let ca_store = NobleIrohCaStore::discover(state_dir);
    ca_store.init_store().map_err(|e| e.to_string())?;
    let rs_put = ca_store
        .put_blob_verified(cand_rs.as_bytes())
        .map_err(|e| e.to_string())?;
    let (slot_rec, _compiled) =
        compile_and_publish_nssa_to_ca_store(&lower, &ca_store, id, &nssa_src)
            .map_err(|e| e.to_string())?;

    // Fail-closed live native x86-64 CPU execution across ALL differential vectors from Noble CA Store!
    let loaded =
        LoadedNativeKernel::load_from_ca_store(&ca_store, &slot_rec).map_err(|e| e.to_string())?;
    verify_loaded_differential_battery(id, &loaded)?;

    let mpath = meta_kernel_manifest_path(state_dir);
    let mut manifest = if mpath.is_file() {
        let raw = fs::read_to_string(&mpath).map_err(|e| e.to_string())?;
        serde_json::from_str::<RsiNobleMetaKernelManifest>(&raw).map_err(|e| e.to_string())?
    } else {
        RsiNobleMetaKernelManifest {
            schema: "rsi-noble-meta-kernels/v1".to_owned(),
            store_backend: "noble-mantle-snix".to_owned(),
            kernels: Vec::new(),
        }
    };

    // Check strict Pareto dominance against any previously evolved incumbent for this kernel
    if let Some(prev) = manifest.kernels.iter().find(|k| k.kernel_id == id) {
        let strictly_better = nssa_stmts < prev.nssa_stmt_count
            || slot_rec.regalloc_text_len < prev.slot.regalloc_text_len;
        let no_regression = nssa_stmts <= prev.nssa_stmt_count
            && nssa_branches <= prev.nssa_branch_count
            && slot_rec.static_stack_bound_bytes <= prev.slot.static_stack_bound_bytes;
        if !(strictly_better && no_regression) {
            let resp = serde_json::json!({
                "status": "retained_incumbent",
                "admitted": false,
                "kernel_id": id,
                "incumbent_generation": prev.generation,
                "incumbent_stmts": prev.nssa_stmt_count,
                "candidate_stmts": nssa_stmts,
                "incumbent_text_len": prev.slot.regalloc_text_len,
                "candidate_text_len": slot_rec.regalloc_text_len,
            });
            println!(
                "{}",
                serde_json::to_string_pretty(&resp).map_err(|e| e.to_string())?
            );
            return Ok(());
        }
    }

    let (next_gen, parent_elf) = manifest
        .kernels
        .iter()
        .find(|k| k.kernel_id == id)
        .map(|p| (p.generation + 1, Some(p.slot.elf_blob_blake3.clone())))
        .unwrap_or((1, None));

    let evolved = EvolvedMetaKernelRecord {
        kernel_id: id,
        generation: next_gen,
        parent_elf_blake3: parent_elf,
        rs_blob_blake3: rs_put.full_blob_blake3.clone(),
        nssa_stmt_count: nssa_stmts,
        nssa_branch_count: nssa_branches,
        slot: slot_rec.clone(),
    };
    manifest.kernels.retain(|k| k.kernel_id != id);
    manifest.kernels.push(evolved.clone());

    let json = serde_json::to_string_pretty(&manifest).map_err(|e| e.to_string())?;
    fs::write(&mpath, format!("{json}\n")).map_err(|e| e.to_string())?;
    let man_put = ca_store
        .put_blob_verified(json.as_bytes())
        .map_err(|e| e.to_string())?;

    let resp = serde_json::json!({
        "status": "evolved_and_hotswapped",
        "admitted": true,
        "kernel_id": id,
        "generation": next_gen,
        "nssa_stmt_count": nssa_stmts,
        "nssa_branch_count": nssa_branches,
        "regalloc_text_len": slot_rec.regalloc_text_len,
        "static_stack_bound_bytes": slot_rec.static_stack_bound_bytes,
        "rs_blob_blake3": rs_put.full_blob_blake3,
        "nssa_blob_blake3": slot_rec.nssa_blob_blake3,
        "elf_blob_blake3": slot_rec.elf_blob_blake3,
        "manifest_blob_blake3": man_put.full_blob_blake3,
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&resp).map_err(|e| e.to_string())?
    );
    Ok(())
}

fn cmd_guard_nssa(
    nssa_path: Option<&Path>,
    use_stdin: bool,
    fastvc: bool,
    label: Option<&str>,
    strict_exit: bool,
) -> Result<(), String> {
    let (source, effective_label) = if use_stdin {
        let mut buf = String::new();
        std::io::stdin()
            .read_to_string(&mut buf)
            .map_err(|e| format!("failed to read stdin: {e}"))?;
        (buf, label.map(str::to_owned))
    } else if let Some(path) = nssa_path {
        let src = fs::read_to_string(path)
            .map_err(|e| format!("failed to read `{}`: {e}", path.display()))?;
        let lbl = label
            .map(str::to_owned)
            .unwrap_or_else(|| path.display().to_string());
        (src, Some(lbl))
    } else {
        return Err(
            "guard-nssa requires `--nssa <FILE>` or `--stdin` [--fastvc] [--file <LABEL>]"
                .to_owned(),
        );
    };
    let guard = CliNobleGuard::discover();
    let report = guard
        .guard_nssa(&source, fastvc, effective_label.as_deref())
        .map_err(|e| e.to_string())?;
    println!(
        "{}",
        serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
    );
    if strict_exit && !report.ok {
        return Err("guard-nssa rejected input".to_owned());
    }
    Ok(())
}

fn cmd_world_index_nfd1(
    state_dir: &Path,
    world_dir: &Path,
    nssa_paths: &[PathBuf],
    proof_blob: Option<&str>,
) -> Result<(), String> {
    let ca_store = NobleIrohCaStore::discover(state_dir);
    let path_refs: Vec<&Path> = nssa_paths.iter().map(PathBuf::as_path).collect();
    let rcpt = ca_store
        .index_nfd1(world_dir, &path_refs, proof_blob)
        .map_err(|e| e.to_string())?;
    println!(
        "{}",
        serde_json::to_string_pretty(&rcpt).map_err(|e| e.to_string())?
    );
    Ok(())
}

fn cmd_world_status(state_dir: &Path, world_dir: &Path) -> Result<(), String> {
    let ca_store = NobleIrohCaStore::discover(state_dir);
    let rcpt = ca_store
        .world_status(world_dir)
        .map_err(|e| e.to_string())?;
    println!(
        "{}",
        serde_json::to_string_pretty(&rcpt).map_err(|e| e.to_string())?
    );
    Ok(())
}

fn cmd_world_commit(
    state_dir: &Path,
    world_dir: &Path,
    nfd1_path: Option<&Path>,
    proof_blob: Option<&str>,
    vein_promotions_blob: Option<&str>,
    rollback_to: Option<&str>,
) -> Result<(), String> {
    let ca_store = NobleIrohCaStore::discover(state_dir);
    let rcpt = ca_store
        .world_commit(
            world_dir,
            nfd1_path,
            proof_blob,
            vein_promotions_blob,
            rollback_to,
        )
        .map_err(|e| e.to_string())?;
    println!(
        "{}",
        serde_json::to_string_pretty(&rcpt).map_err(|e| e.to_string())?
    );
    Ok(())
}

fn cmd_lower_superopt(
    state_dir: &Path,
    nssa_path: &Path,
    fn_name: Option<&str>,
    publish: bool,
) -> Result<(), String> {
    let nssa_source = fs::read_to_string(nssa_path)
        .map_err(|e| format!("failed to read `{}`: {e}", nssa_path.display()))?;
    let lower = CliNobleLower::discover();
    let compiled = lower
        .compile_nssa_to_superopt(&nssa_source, fn_name)
        .map_err(|e| e.to_string())?;
    if publish {
        let ca_store = NobleIrohCaStore::discover(state_dir);
        ca_store.init_store().map_err(|e| e.to_string())?;
        let nssa_put = ca_store
            .put_blob_verified(nssa_source.as_bytes())
            .map_err(|e| e.to_string())?;
        let bin_put = ca_store
            .put_blob_verified(&compiled.bin_bytes)
            .map_err(|e| e.to_string())?;
        let elf_put = ca_store
            .put_blob_verified(&compiled.elf_bytes)
            .map_err(|e| e.to_string())?;
        let resp = serde_json::json!({
            "published": true,
            "nssa_blob_blake3": nssa_put.full_blob_blake3,
            "bin_blob_blake3": bin_put.full_blob_blake3,
            "elf_blob_blake3": elf_put.full_blob_blake3,
            "receipt": compiled.receipt,
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&resp).map_err(|e| e.to_string())?
        );
    } else {
        println!(
            "{}",
            serde_json::to_string_pretty(&compiled.receipt).map_err(|e| e.to_string())?
        );
    }
    Ok(())
}

fn cmd_lower_aarch64(
    state_dir: &Path,
    nssa_path: Option<&Path>,
    kernel_name: Option<&str>,
    publish: bool,
) -> Result<(), String> {
    let lower = CliNobleLower::discover();
    let compiled = match (nssa_path, kernel_name) {
        (Some(p), None) => {
            let nssa_source = fs::read_to_string(p)
                .map_err(|e| format!("failed to read `{}`: {e}", p.display()))?;
            lower
                .compile_nssa_to_aarch64(&nssa_source)
                .map_err(|e| e.to_string())?
        }
        (None, Some(k)) => lower
            .compile_builtin_to_aarch64(k)
            .map_err(|e| e.to_string())?,
        _ => {
            return Err(
                "lower-aarch64 requires exactly one of `--nssa <FILE>` or `--kernel <NAME>`"
                    .to_owned(),
            );
        }
    };
    if publish {
        let ca_store = NobleIrohCaStore::discover(state_dir);
        ca_store.init_store().map_err(|e| e.to_string())?;
        let bin_put = ca_store
            .put_blob_verified(&compiled.bin_bytes)
            .map_err(|e| e.to_string())?;
        let resp = serde_json::json!({
            "published": true,
            "a64_bin_blob_blake3": bin_put.full_blob_blake3,
            "receipt": compiled.receipt,
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&resp).map_err(|e| e.to_string())?
        );
    } else {
        println!(
            "{}",
            serde_json::to_string_pretty(&compiled.receipt).map_err(|e| e.to_string())?
        );
    }
    Ok(())
}

fn cmd_witness_self_disclosure() -> Result<(), String> {
    let tools = NobleProofTools::discover();
    let disc = tools
        .witness_self_disclosure()
        .map_err(|e| e.to_string())?;
    println!(
        "{}",
        serde_json::to_string_pretty(&disc).map_err(|e| e.to_string())?
    );
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    let sub = args.get(1).map(String::as_str).unwrap_or("");
    let state_dir = arg_val(&args, "--state-dir")
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var("RSI_NOBLE_CA_STATE_DIR")
                .ok()
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
                .map(PathBuf::from)
        })
        .unwrap_or_else(|| {
            let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_owned());
            PathBuf::from(home).join(".local/share/rsi-lab/noble-ca-store")
        });

    let res = match sub {
        "materialize" => cmd_materialize(&state_dir),
        "certify-all" => cmd_certify_all(&state_dir),
        "verify-certified" => cmd_verify_certified(&state_dir),
        "store-info" => cmd_store_info(&state_dir),
        "put-blob" => match arg_val(&args, "--input") {
            Some(inp) => cmd_put_blob(&state_dir, Path::new(&inp)),
            None => Err("put-blob requires --input <FILE>".to_owned()),
        },
        "get-blob" => match (arg_val(&args, "--blake3"), arg_val(&args, "--out")) {
            (Some(b3), Some(out)) => cmd_get_blob(&state_dir, &b3, Path::new(&out)),
            _ => Err("get-blob requires --blake3 <HEX> --out <FILE>".to_owned()),
        },
        "verify-blob" => match arg_val(&args, "--blake3") {
            Some(b3) => cmd_verify_blob(&state_dir, &b3),
            None => Err("verify-blob requires --blake3 <HEX>".to_owned()),
        },
        "publish-nssa" => match arg_val(&args, "--nssa") {
            Some(nssa) => {
                let fn_name = arg_val(&args, "--fn-name");
                cmd_publish_nssa(&state_dir, Path::new(&nssa), fn_name.as_deref())
            }
            None => Err("publish-nssa requires --nssa <FILE> [--fn-name <NAME>]".to_owned()),
        },
        "export-bridge" => match arg_val(&args, "--out") {
            Some(out) => cmd_export_bridge(&state_dir, Path::new(&out)),
            None => Err("export-bridge requires --out <FILE>".to_owned()),
        },
        "verify-bridge" => match arg_val(&args, "--in").or_else(|| arg_val(&args, "--input")) {
            Some(inp) => cmd_verify_bridge(&state_dir, Path::new(&inp)),
            None => Err("verify-bridge requires --in <FILE>".to_owned()),
        },
        "bao-encode" => match (arg_val(&args, "--in").or_else(|| arg_val(&args, "--input")), arg_val(&args, "--out")) {
            (Some(inp), Some(out)) => cmd_bao_encode(&state_dir, Path::new(&inp), Path::new(&out)),
            _ => Err("bao-encode requires --in <FILE> --out <FILE>".to_owned()),
        },
        "bao-verify" => match (
            arg_val(&args, "--in").or_else(|| arg_val(&args, "--input")),
            arg_val(&args, "--expected-root"),
        ) {
            (Some(inp), Some(root)) => {
                let out = arg_val(&args, "--out").map(PathBuf::from);
                cmd_bao_verify(&state_dir, Path::new(&inp), &root, out.as_deref())
            }
            _ => Err("bao-verify requires --in <FILE> --expected-root <HEX> [--out <FILE>]".to_owned()),
        },
        "ouroboros-bootstrap" => match arg_val(&args, "--store-dir") {
            Some(sd) => {
                let rr = arg_val(&args, "--repo-root").map(PathBuf::from);
                cmd_ouroboros_bootstrap(&state_dir, Path::new(&sd), rr.as_deref())
            }
            None => Err("ouroboros-bootstrap requires --store-dir <DIR> [--repo-root <DIR>]".to_owned()),
        },
        "ouroboros-verify" => match arg_val(&args, "--store-dir") {
            Some(sd) => cmd_ouroboros_verify(&state_dir, Path::new(&sd)),
            None => Err("ouroboros-verify requires --store-dir <DIR>".to_owned()),
        },
        "evolve-kernel" => match (arg_val(&args, "--kernel"), arg_val(&args, "--candidate-rs")) {
            (Some(k), Some(rs)) => cmd_evolve_kernel(&state_dir, &k, Path::new(&rs)),
            _ => Err("evolve-kernel requires --kernel <ID> --candidate-rs <FILE>".to_owned()),
        },
        "paired-gate" => {
            let pairs = arg_val(&args, "--pairs").unwrap_or_default();
            let ceiling = arg_val(&args, "--ceiling-pct")
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(75);
            cmd_paired_gate(&state_dir, &pairs, ceiling)
        }
        "guard-nssa" => {
            let nssa = arg_val(&args, "--nssa").map(PathBuf::from);
            let use_stdin = has_flag(&args, "--stdin");
            let fastvc = has_flag(&args, "--fastvc");
            let label = arg_val(&args, "--file");
            let strict_exit = has_flag(&args, "--strict-exit");
            cmd_guard_nssa(
                nssa.as_deref(),
                use_stdin,
                fastvc,
                label.as_deref(),
                strict_exit,
            )
        }
        "world-index-nfd1" => {
            let nssa_paths: Vec<PathBuf> = arg_vals(&args, "--nssa")
                .into_iter()
                .map(PathBuf::from)
                .collect();
            if nssa_paths.is_empty() {
                Err("world-index-nfd1 requires at least one --nssa <FILE>".to_owned())
            } else {
                let world_dir = default_world_dir(&state_dir, &args);
                let proof_blob = arg_val(&args, "--proof-blob");
                cmd_world_index_nfd1(&state_dir, &world_dir, &nssa_paths, proof_blob.as_deref())
            }
        }
        "world-status" => {
            let world_dir = default_world_dir(&state_dir, &args);
            cmd_world_status(&state_dir, &world_dir)
        }
        "world-commit" => {
            let world_dir = default_world_dir(&state_dir, &args);
            let nfd1 = arg_val(&args, "--nfd1").map(PathBuf::from);
            let proof_blob = arg_val(&args, "--proof-blob");
            let vein_blob = arg_val(&args, "--vein-promotions-blob");
            let rollback_to = arg_val(&args, "--rollback-to");
            cmd_world_commit(
                &state_dir,
                &world_dir,
                nfd1.as_deref(),
                proof_blob.as_deref(),
                vein_blob.as_deref(),
                rollback_to.as_deref(),
            )
        }
        "lower-superopt" => match arg_val(&args, "--nssa") {
            Some(nssa) => {
                let fn_name = arg_val(&args, "--fn-name");
                let publish = has_flag(&args, "--publish");
                cmd_lower_superopt(&state_dir, Path::new(&nssa), fn_name.as_deref(), publish)
            }
            None => Err("lower-superopt requires --nssa <FILE> [--fn-name <NAME>] [--publish]".to_owned()),
        },
        "lower-aarch64" => {
            let nssa = arg_val(&args, "--nssa").map(PathBuf::from);
            let kernel = arg_val(&args, "--kernel");
            let publish = has_flag(&args, "--publish");
            cmd_lower_aarch64(&state_dir, nssa.as_deref(), kernel.as_deref(), publish)
        }
        "witness-self-disclosure" => cmd_witness_self_disclosure(),
        _ => Err(
            "usage: rsi-noble-ca <materialize | certify-all | verify-certified | store-info | put-blob | get-blob | verify-blob | publish-nssa | export-bridge | verify-bridge | bao-encode | bao-verify | ouroboros-bootstrap | ouroboros-verify | evolve-kernel | paired-gate | guard-nssa | world-index-nfd1 | world-status | world-commit | lower-superopt | lower-aarch64 | witness-self-disclosure> [--state-dir DIR]"
                .to_owned(),
        ),
    };

    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

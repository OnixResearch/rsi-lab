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
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use rsi_noble_core::{
    certify_and_publish_kernel_to_ca_store, compile_and_publish_nssa_to_ca_store,
    differential_test_battery, CaStoredKernelRecord, CertifiedCaKernelRecord, CliNobleLower,
    EvalJsonArg, LoadedNativeKernel, NobleCaStorePort, NobleCoreKernelId, NobleIrohCaStore,
    NobleProofTools,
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

fn arg_val(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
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

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    let sub = args.get(1).map(String::as_str).unwrap_or("");
    let state_dir = arg_val(&args, "--state-dir")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_owned());
            PathBuf::from(home).join(".local/share/rsi-lab/noble-ca-store")
        });

    let res = match sub {
        "materialize" => cmd_materialize(&state_dir),
        "certify-all" => cmd_certify_all(&state_dir),
        "paired-gate" => {
            let pairs = arg_val(&args, "--pairs").unwrap_or_default();
            let ceiling = arg_val(&args, "--ceiling-pct")
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(75);
            cmd_paired_gate(&state_dir, &pairs, ceiling)
        }
        _ => Err("usage: rsi-noble-ca <materialize | certify-all | paired-gate --pairs 3,3,2,0 --ceiling-pct 75> [--state-dir DIR]".to_owned()),
    };

    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

#![forbid(unsafe_code)]
//! Real Triple-Kernel Lean 4.35 Option-B Proof Certification & Noble Mantle CA Store Persistence.
//!
//! End-to-end certified pipeline (zero synthetic proofs, zero `sorry`, zero `bv_decide`):
//! 1. `noble-lower compile-store-world` compiles canonical `.nssa` -> exact StoreWorld raw `.bin` + ELF64 `.so`.
//! 2. `noble-tools option-b-sketch render-sw-lean` renders a pure Lean 4.35 proof module (`prog`, `entryPre`,
//!    32-byte chunked `chunks`, `validate_linked := rfl`, `check_safe := rfl`, `nonvacuous`, 15-conjunct `sw_pcc_sound`).
//! 3. `noble-witness-check export-option-b-ssa` elaborates inside `bwrap + prlimit + seccomp` against the
//!    content-addressed read-only `VerifiedBaseOleanStage`, verifies against consumer-derived `.nssa` AST, and
//!    writes `.ndjson`.
//! 4. `noble-tools option-b-sketch sign-dev-manifest` signs an SP 800-208 `LMS_SHAKE_M32_H5` `SpecProfileManifest`.
//! 5. `noble-witness-check verify-option-b-export --nonvacuous-theorem ... --live-replay` executes live
//!    triple-kernel replay (`nanoda_bin` strict 8 MiB + `con-ron --verified --jobs=1` + `leanchecker-paranoid --fresh`)
//!    and mints a genuine `ReleaseReceipt` (`statement_authority = "consumer_generated"`).
//! 6. All immutable artifacts (`.nssa`, `.bin`, `.so`, `.lean`, chunked `.ndjson`, `manifest.json`, `receipt.json`)
//!    are persisted in the Noble Mantle CA Store (`noble-iroh-store --backend snix`) with cross-kernel chunk dedup.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::ca_store::{CaStoredKernelRecord, MantlePutReceipt, NobleCaStoreError, NobleCaStorePort};
use crate::kernel::NobleCoreKernelId;
use crate::lower::{NobleLowerError, NobleLowerPort};

static PROOF_SEQ: AtomicU64 = AtomicU64::new(0);

/// Expected trust model string minted ONLY by live triple-kernel Option B replay.
pub const EXPECTED_TRIPLE_KERNEL_TRUST_MODEL: &str =
    "lean4.35+nanoda-8MB+con-ron-verified+leanchecker-paranoid";

/// Typed errors emitted by the Option-B proof certification & receipt verification shell.
#[derive(Debug, Error)]
pub enum NobleProofError {
    #[error("proof workspace I/O failed: {0}")]
    Io(#[from] std::io::Error),
    #[error("StoreWorld lowering failed: {0}")]
    Lower(#[from] NobleLowerError),
    #[error("Noble CA store failed: {0}")]
    CaStore(#[from] NobleCaStoreError),
    #[error("failed to spawn `{tool}` at `{path}`: {source}")]
    SpawnFailed {
        tool: &'static str,
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("`{tool} {subcmd}` exited with status {status}: {detail}")]
    CliFailed {
        tool: &'static str,
        subcmd: String,
        status: i32,
        detail: String,
    },
    #[error("failed to parse JSON from `{tool}`: {source}")]
    Json {
        tool: &'static str,
        #[source]
        source: serde_json::Error,
    },
    #[error("receipt policy violation: {detail}")]
    ReceiptPolicyViolation { detail: String },
}

/// Binary discovery bundle for Noble's Option-B proof & verification tools.
#[derive(Clone, Debug)]
pub struct NobleProofTools {
    pub noble_tools_bin: PathBuf,
    pub noble_witness_check_bin: PathBuf,
    pub noble_proof_dir: PathBuf,
    pub base_cache_dir: Option<PathBuf>,
}

impl NobleProofTools {
    /// Discover `noble-tools`, `noble-witness-check`, and the read-only `verification/gpu-lower/proofs` directory.
    #[must_use]
    pub fn discover() -> Self {
        let discover_bin = |env_var: &str, name: &str| -> PathBuf {
            if let Ok(v) = std::env::var(env_var) {
                let t = v.trim();
                if !t.is_empty() {
                    return PathBuf::from(t);
                }
            }
            if let Ok(home) = std::env::var("HOME") {
                let cand = PathBuf::from(home).join(".local/bin").join(name);
                if cand.is_file() {
                    return cand;
                }
            }
            PathBuf::from(name)
        };
        let noble_proof_dir = if let Ok(v) = std::env::var("NOBLE_PROOF_DIR") {
            PathBuf::from(v.trim())
        } else if let Ok(home) = std::env::var("HOME") {
            PathBuf::from(home).join("git/noble/verification/gpu-lower/proofs")
        } else {
            PathBuf::from("verification/gpu-lower/proofs")
        };
        let base_cache_dir = std::env::var("NOBLE_BASE_CACHE_DIR")
            .ok()
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);
        Self {
            noble_tools_bin: discover_bin("NOBLE_TOOLS_BIN", "noble-tools"),
            noble_witness_check_bin: discover_bin("NOBLE_WITNESS_CHECK_BIN", "noble-witness-check"),
            noble_proof_dir,
            base_cache_dir,
        }
    }

    /// Query `noble-witness-check self-disclosure` to audit active TCB verifier posture.
    pub fn witness_self_disclosure(&self) -> Result<serde_json::Value, NobleProofError> {
        run_json_cli(
            "noble-witness-check",
            &self.noble_witness_check_bin,
            "self-disclosure",
            &[],
        )
    }
}

/// Complete Noble Mantle CA Store record binding a self-hosted kernel's `.nssa`, StoreWorld
/// machine code `.bin`, executable ELF64 `.so`, Lean 4.35 proof `.lean`, chunked Option-B
/// `.ndjson` DAG, SP 800-208 LMS `SpecProfileManifest`, and live triple-kernel `ReleaseReceipt`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CertifiedCaKernelRecord {
    pub kernel_id: NobleCoreKernelId,
    pub fn_name: String,
    pub module_name: String,
    pub nssa_blob_blake3: String,
    pub ssa_blake3: String,
    pub store_world_bin_blake3: String,
    pub store_world_bin_len: usize,
    pub store_world_elf_blake3: String,
    pub static_stack_bound_bytes: u64,
    pub lean_source_blake3: String,
    pub ndjson_proof_blake3: String,
    pub ndjson_byte_len: usize,
    pub ndjson_chunks_total: u64,
    pub ndjson_chunks_reused: u64,
    pub ndjson_chunks_written: u64,
    pub spec_id: String,
    pub contract_id: String,
    pub abi_id: String,
    pub lms_pubkey_hex: String,
    pub manifest_blob_blake3: String,
    pub manifest_blake3: String,
    pub receipt_blob_blake3: String,
    pub receipt_blake3: String,
    pub claim_id: String,
    pub target_theorem: String,
    pub target_theorem_ast_blake3: String,
    pub semantics_closure_blake3: String,
    pub trust_model: String,
    pub statement_authority: String,
    pub verification_depth: String,
    pub certified_bound_blake3: Option<String>,
    pub axioms: Vec<String>,
    pub nanoda_sha256: String,
    pub nanoda_stack_size_bytes: u64,
    pub con_ron_sha256: String,
    pub con_ron_declarations_checked: usize,
    pub leanchecker_paranoid_sha256: String,
}

impl CertifiedCaKernelRecord {
    /// Convert to a [`CaStoredKernelRecord`] pointing directly at the certified StoreWorld ELF64 `.so`
    /// so `LoadedNativeKernel` executes the exact machine code proved by Lean 4.35.
    #[must_use]
    pub fn as_executable_record(&self) -> CaStoredKernelRecord {
        CaStoredKernelRecord {
            kernel_id: self.kernel_id,
            fn_name: self.fn_name.clone(),
            nssa_blob_blake3: self.nssa_blob_blake3.clone(),
            nssa_manifest_root: String::new(),
            ssa_blake3: self.ssa_blake3.clone(),
            elf_blob_blake3: self.store_world_elf_blake3.clone(),
            elf_manifest_root: String::new(),
            regalloc_text_blake3: self.store_world_bin_blake3.clone(),
            regalloc_text_len: self.store_world_bin_len,
            static_stack_bound_bytes: self.static_stack_bound_bytes as usize,
        }
    }
}

/// Deterministic Lean module identifier for a self-hosted `rsi-lab` kernel.
#[must_use]
pub const fn kernel_proof_module_name(id: NobleCoreKernelId) -> &'static str {
    match id {
        NobleCoreKernelId::SkillRouterDot => "RsiSkillRouterDotProof",
        NobleCoreKernelId::PairedGate => "RsiPairedGateProof",
        NobleCoreKernelId::Q16GemvRelu => "RsiQ16GemvReluProof",
        NobleCoreKernelId::EvidenceTlvCrc => "RsiEvidenceTlvCrcProof",
    }
}

/// Deterministic domain-separated `(spec_id, contract_id, abi_id)` identity triple for a kernel.
#[must_use]
pub fn derive_kernel_identity_ids(id: NobleCoreKernelId) -> (String, String, String) {
    let name = id.spec().fn_name;
    let h = |tag: &str| {
        let mut hasher = blake3::Hasher::new();
        hasher.update(tag.as_bytes());
        hasher.update(&[0u8]);
        hasher.update(name.as_bytes());
        hasher.finalize().to_hex().to_string()
    };
    (
        h("rsi-lab/noble-core/spec-id/v1"),
        h("rsi-lab/noble-core/contract-id/v1"),
        h("rsi-lab/noble-core/abi-id/v1"),
    )
}

fn run_json_cli(
    tool: &'static str,
    bin: &Path,
    subcmd: &str,
    args: &[String],
) -> Result<serde_json::Value, NobleProofError> {
    let out = Command::new(bin)
        .arg(subcmd)
        .args(args)
        .output()
        .map_err(|source| NobleProofError::SpawnFailed {
            tool,
            path: bin.to_path_buf(),
            source,
        })?;
    if !out.status.success() {
        let detail = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stderr),
            String::from_utf8_lossy(&out.stdout)
        );
        return Err(NobleProofError::CliFailed {
            tool,
            subcmd: subcmd.to_owned(),
            status: out.status.code().unwrap_or(-1),
            detail: detail.trim().to_owned(),
        });
    }
    serde_json::from_slice(&out.stdout).map_err(|source| NobleProofError::Json { tool, source })
}

fn req_str<'a>(val: &'a serde_json::Value, key: &str, ctx: &str) -> Result<&'a str, NobleProofError> {
    val.get(key)
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| NobleProofError::ReceiptPolicyViolation {
            detail: format!("missing string field `{key}` in {ctx}"),
        })
}

/// Compile, prove with Lean 4.35 + triple independent kernels (`nanoda_bin` 8 MiB + `con-ron` +
/// `leanchecker-paranoid`), and persist ALL proof + binary artifacts into the Noble Mantle CA Store.
pub fn certify_and_publish_kernel_to_ca_store(
    lower: &dyn NobleLowerPort,
    ca_store: &dyn NobleCaStorePort,
    tools: &NobleProofTools,
    kernel_id: NobleCoreKernelId,
    leaf_index: u32,
) -> Result<CertifiedCaKernelRecord, NobleProofError> {
    let spec = kernel_id.spec();
    let module_name = kernel_proof_module_name(kernel_id);
    let (spec_id, contract_id, abi_id) = derive_kernel_identity_ids(kernel_id);

    // 1. Compile canonical `.nssa` -> exact StoreWorld `.bin` + executable ELF64 `.so`
    let sw = lower.compile_nssa_to_store_world(spec.nssa_source, Some(spec.fn_name))?;
    let max_stack_bytes = sw.receipt.static_stack_bound_bytes as u64;

    let seq = PROOF_SEQ.fetch_add(1, Ordering::Relaxed);
    let work_dir = std::env::temp_dir().join(format!(
        "rsi_noble_proof_{}_{}_{}",
        spec.fn_name,
        std::process::id(),
        seq
    ));
    fs::create_dir_all(&work_dir)?;

    let res = (|| -> Result<CertifiedCaKernelRecord, NobleProofError> {
        let nssa_path = work_dir.join(format!("{}.nssa", spec.fn_name));
        let bin_path = work_dir.join(format!("{}.bin", spec.fn_name));
        let lean_path = work_dir.join(format!("{module_name}.lean"));
        let ndjson_path = work_dir.join(format!("{module_name}.ndjson"));
        let manifest_path = work_dir.join(format!("{module_name}.manifest.json"));

        fs::write(&nssa_path, spec.nssa_source.as_bytes())?;
        fs::write(&bin_path, &sw.bin_bytes)?;

        // 2. Render pure Lean 4.35 StoreWorld proof module (untrusted sketch)
        let sketch_val = run_json_cli(
            "noble-tools",
            &tools.noble_tools_bin,
            "option-b-sketch",
            &[
                "render-sw-lean".to_owned(),
                "--ssa".to_owned(),
                nssa_path.to_string_lossy().to_string(),
                "--artifact-bin".to_owned(),
                bin_path.to_string_lossy().to_string(),
                "--module".to_owned(),
                module_name.to_owned(),
                "--spec-id".to_owned(),
                spec_id.clone(),
                "--contract-id".to_owned(),
                contract_id.clone(),
                "--abi-id".to_owned(),
                abi_id.clone(),
                "--max-stack-bytes".to_owned(),
                max_stack_bytes.to_string(),
                "--out-lean".to_owned(),
                lean_path.to_string_lossy().to_string(),
            ],
        )?;
        let target_theorem = req_str(&sketch_val, "target_theorem", "render-sw-lean")?.to_owned();
        let artifact_def = req_str(&sketch_val, "artifact_def", "render-sw-lean")?.to_owned();
        let prog_def = req_str(&sketch_val, "prog_def", "render-sw-lean")?.to_owned();
        let entry_pre_def = req_str(&sketch_val, "entry_pre_def", "render-sw-lean")?.to_owned();
        let nonvacuous_theorem =
            req_str(&sketch_val, "nonvacuous_theorem", "render-sw-lean")?.to_owned();

        // 3. Elaborate & export inside hardened Option B sandbox (`bwrap + prlimit + seccomp`)
        let mut export_args = vec![
            "--ssa".to_owned(),
            nssa_path.to_string_lossy().to_string(),
            "--lean".to_owned(),
            lean_path.to_string_lossy().to_string(),
            "--module".to_owned(),
            module_name.to_owned(),
            "--artifact-bin".to_owned(),
            bin_path.to_string_lossy().to_string(),
            "--artifact-chunked".to_owned(),
            "--spec-id".to_owned(),
            spec_id.clone(),
            "--contract-id".to_owned(),
            contract_id.clone(),
            "--abi-id".to_owned(),
            abi_id.clone(),
            "--max-stack-bytes".to_owned(),
            max_stack_bytes.to_string(),
            "--target-theorem".to_owned(),
            target_theorem.clone(),
            "--artifact-def".to_owned(),
            artifact_def.clone(),
            "--prog-def".to_owned(),
            prog_def.clone(),
            "--entry-pre-def".to_owned(),
            entry_pre_def.clone(),
            "--nonvacuous-theorem".to_owned(),
            nonvacuous_theorem.clone(),
            "--proof-dir".to_owned(),
            tools.noble_proof_dir.to_string_lossy().to_string(),
            "--out-ndjson".to_owned(),
            ndjson_path.to_string_lossy().to_string(),
        ];
        if let Some(cache) = &tools.base_cache_dir {
            export_args.push("--base-cache-dir".to_owned());
            export_args.push(cache.to_string_lossy().to_string());
        }
        let export_val = run_json_cli(
            "noble-witness-check",
            &tools.noble_witness_check_bin,
            "export-option-b-ssa",
            &export_args,
        )?;
        let semantics_closure_blake3 =
            req_str(&export_val, "semantics_closure_blake3", "export-option-b-ssa")?.to_owned();
        let target_theorem_ast_blake3 =
            req_str(&export_val, "target_theorem_ast_blake3", "export-option-b-ssa")?.to_owned();

        // 4. Sign SP 800-208 `LMS_SHAKE_M32_H5` SpecProfileManifest
        let sign_val = run_json_cli(
            "noble-tools",
            &tools.noble_tools_bin,
            "option-b-sketch",
            &[
                "sign-dev-manifest".to_owned(),
                "--spec-id".to_owned(),
                spec_id.clone(),
                "--contract-id".to_owned(),
                contract_id.clone(),
                "--abi-id".to_owned(),
                abi_id.clone(),
                "--semantics-closure-blake3".to_owned(),
                semantics_closure_blake3.clone(),
                "--target-theorem-ast-blake3".to_owned(),
                target_theorem_ast_blake3.clone(),
                "--max-stack-bytes".to_owned(),
                max_stack_bytes.to_string(),
                "--leaf-index".to_owned(),
                leaf_index.to_string(),
                "--out-manifest".to_owned(),
                manifest_path.to_string_lossy().to_string(),
            ],
        )?;
        let lms_pubkey_hex = req_str(&sign_val, "pubkey_hex", "sign-dev-manifest")?.to_owned();
        let manifest_blake3 =
            req_str(&sign_val, "manifest_blake3", "sign-dev-manifest")?.to_owned();

        // 5. LIVE Triple-Kernel Replay & ReleaseReceipt minting (`nanoda_bin` 8 MiB + `con-ron` + `leanchecker-paranoid`)
        let receipt_val = run_json_cli(
            "noble-witness-check",
            &tools.noble_witness_check_bin,
            "verify-option-b-export",
            &[
                "--ndjson".to_owned(),
                ndjson_path.to_string_lossy().to_string(),
                "--manifest".to_owned(),
                manifest_path.to_string_lossy().to_string(),
                "--lms-pubkey-hex".to_owned(),
                lms_pubkey_hex.clone(),
                "--target-theorem".to_owned(),
                target_theorem.clone(),
                "--artifact-def".to_owned(),
                artifact_def,
                "--artifact-len".to_owned(),
                sw.bin_bytes.len().to_string(),
                "--artifact-chunked".to_owned(),
                "--candidate-ssa-blake3".to_owned(),
                sw.receipt.ssa_blake3.clone(),
                "--artifact-blake3".to_owned(),
                sw.receipt.raw_linked_text_blake3.clone(),
                "--ssa".to_owned(),
                nssa_path.to_string_lossy().to_string(),
                "--prog-def".to_owned(),
                prog_def,
                "--entry-pre-def".to_owned(),
                entry_pre_def,
                "--nonvacuous-theorem".to_owned(),
                nonvacuous_theorem,
                "--live-replay".to_owned(),
            ],
        )?;

        let trust_model = req_str(&receipt_val, "trust_model", "ReleaseReceipt")?.to_owned();
        if trust_model != EXPECTED_TRIPLE_KERNEL_TRUST_MODEL {
            return Err(NobleProofError::ReceiptPolicyViolation {
                detail: format!(
                    "expected trust_model `{EXPECTED_TRIPLE_KERNEL_TRUST_MODEL}`, got `{trust_model}`"
                ),
            });
        }
        let statement_authority =
            req_str(&receipt_val, "statement_authority", "ReleaseReceipt")?.to_owned();
        if statement_authority != "consumer_generated" {
            return Err(NobleProofError::ReceiptPolicyViolation {
                detail: format!(
                    "expected statement_authority `consumer_generated`, got `{statement_authority}`"
                ),
            });
        }
        let verification_depth =
            req_str(&receipt_val, "verification_depth", "ReleaseReceipt")?.to_owned();
        let certified_bound_blake3 = receipt_val
            .get("certified_bound_blake3")
            .and_then(serde_json::Value::as_str)
            .map(str::to_owned);
        let receipt_blake3 = req_str(&receipt_val, "receipt_blake3", "ReleaseReceipt")?.to_owned();
        let claim_id = req_str(&receipt_val, "claim_id", "ReleaseReceipt")?.to_owned();
        let axioms: Vec<String> = receipt_val
            .get("axioms")
            .and_then(serde_json::Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(serde_json::Value::as_str)
                    .map(str::to_owned)
                    .collect()
            })
            .unwrap_or_default();
        let nanoda_sha256 = req_str(&receipt_val, "nanoda_sha256", "ReleaseReceipt")?.to_owned();
        let nanoda_stack_size_bytes = receipt_val
            .get("nanoda_stack_size_bytes")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0);
        let con_ron_sha256 = req_str(&receipt_val, "con_ron_sha256", "ReleaseReceipt")?.to_owned();
        let con_ron_declarations_checked = receipt_val
            .get("con_ron_declarations_checked")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0) as usize;
        let leanchecker_paranoid_sha256 =
            req_str(&receipt_val, "leanchecker_paranoid_sha256", "ReleaseReceipt")?.to_owned();
        if nanoda_stack_size_bytes != 8 * 1024 * 1024
            || con_ron_declarations_checked == 0
            || nanoda_sha256.len() != 64
            || con_ron_sha256.len() != 64
            || leanchecker_paranoid_sha256.len() != 64
        {
            return Err(NobleProofError::ReceiptPolicyViolation {
                detail: "triple-kernel replay pins, stack limit, or declaration count incomplete"
                    .to_owned(),
            });
        }

        // 6. Persist ALL immutable artifacts in the Noble Mantle CA Store (`noble-iroh-store --backend snix`)
        let lean_bytes = fs::read(&lean_path)?;
        let ndjson_bytes = fs::read(&ndjson_path)?;
        let manifest_bytes = fs::read(&manifest_path)?;
        let receipt_bytes = format!(
            "{}\n",
            serde_json::to_string_pretty(&receipt_val)
                .map_err(|source| NobleProofError::Json { tool: "ReleaseReceipt", source })?
        )
        .into_bytes();

        let nssa_put = ca_store.put_blob_verified(spec.nssa_source.as_bytes())?;
        let bin_put = ca_store.put_blob_verified(&sw.bin_bytes)?;
        let elf_put = ca_store.put_blob_verified(&sw.elf_bytes)?;
        let lean_put = ca_store.put_blob_verified(&lean_bytes)?;
        let MantlePutReceipt {
            full_blob_blake3: ndjson_proof_blake3,
            manifest_root: _,
            chunks_total: ndjson_chunks_total,
            chunks_reused: ndjson_chunks_reused,
            chunks_written: ndjson_chunks_written,
        } = ca_store.put_blob_verified(&ndjson_bytes)?;
        let manifest_put = ca_store.put_blob_verified(&manifest_bytes)?;
        let receipt_put = ca_store.put_blob_verified(&receipt_bytes)?;

        Ok(CertifiedCaKernelRecord {
            kernel_id,
            fn_name: sw.receipt.fn_name,
            module_name: module_name.to_owned(),
            nssa_blob_blake3: nssa_put.full_blob_blake3,
            ssa_blake3: sw.receipt.ssa_blake3,
            store_world_bin_blake3: bin_put.full_blob_blake3,
            store_world_bin_len: sw.bin_bytes.len(),
            store_world_elf_blake3: elf_put.full_blob_blake3,
            static_stack_bound_bytes: max_stack_bytes,
            lean_source_blake3: lean_put.full_blob_blake3,
            ndjson_proof_blake3,
            ndjson_byte_len: ndjson_bytes.len(),
            ndjson_chunks_total,
            ndjson_chunks_reused,
            ndjson_chunks_written,
            spec_id,
            contract_id,
            abi_id,
            lms_pubkey_hex,
            manifest_blob_blake3: manifest_put.full_blob_blake3,
            manifest_blake3,
            receipt_blob_blake3: receipt_put.full_blob_blake3,
            receipt_blake3,
            claim_id,
            target_theorem,
            target_theorem_ast_blake3,
            semantics_closure_blake3,
            trust_model,
            statement_authority,
            verification_depth,
            certified_bound_blake3,
            axioms,
            nanoda_sha256,
            nanoda_stack_size_bytes,
            con_ron_sha256,
            con_ron_declarations_checked,
            leanchecker_paranoid_sha256,
        })
    })();

    let _ = fs::remove_dir_all(&work_dir);
    res
}

/// Fail-closed pre-execution proof audit: retrieves `ReleaseReceipt`, SP 800-208 LMS `SpecProfileManifest`,
/// and StoreWorld `.bin` from the Noble Mantle CA Store and re-verifies them via `noble-witness-check verify-receipt`.
pub fn verify_certified_kernel_from_ca_store(
    ca_store: &dyn NobleCaStorePort,
    tools: &NobleProofTools,
    record: &CertifiedCaKernelRecord,
) -> Result<(), NobleProofError> {
    let receipt_bytes = ca_store.get_blob_verified(&record.receipt_blob_blake3)?;
    let manifest_bytes = ca_store.get_blob_verified(&record.manifest_blob_blake3)?;
    let bin_bytes = ca_store.get_blob_verified(&record.store_world_bin_blake3)?;
    if bin_bytes.len() != record.store_world_bin_len {
        return Err(NobleProofError::ReceiptPolicyViolation {
            detail: format!(
                "StoreWorld .bin length mismatch: expected {}, got {}",
                record.store_world_bin_len,
                bin_bytes.len()
            ),
        });
    }

    let seq = PROOF_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_dir = std::env::temp_dir().join(format!(
        "rsi_noble_verify_{}_{}",
        std::process::id(),
        seq
    ));
    fs::create_dir_all(&tmp_dir)?;
    let res = (|| -> Result<(), NobleProofError> {
        let rcpt_path = tmp_dir.join("receipt.json");
        let man_path = tmp_dir.join("manifest.json");
        fs::write(&rcpt_path, &receipt_bytes)?;
        fs::write(&man_path, &manifest_bytes)?;

        let out = run_json_cli(
            "noble-witness-check",
            &tools.noble_witness_check_bin,
            "verify-receipt",
            &[
                "--receipt".to_owned(),
                rcpt_path.to_string_lossy().to_string(),
                "--manifest".to_owned(),
                man_path.to_string_lossy().to_string(),
                "--lms-pubkey-hex".to_owned(),
                record.lms_pubkey_hex.clone(),
                "--expected-artifact-blake3".to_owned(),
                record.store_world_bin_blake3.clone(),
                "--expected-claim-id".to_owned(),
                record.claim_id.clone(),
            ],
        )?;
        let trust_model = req_str(&out, "trust_model", "verify-receipt")?;
        if trust_model != EXPECTED_TRIPLE_KERNEL_TRUST_MODEL {
            return Err(NobleProofError::ReceiptPolicyViolation {
                detail: format!("unexpected verified receipt trust_model `{trust_model}`"),
            });
        }
        Ok(())
    })();
    let _ = fs::remove_dir_all(&tmp_dir);
    res
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn witness_check_self_disclosure_reports_active_verifier_posture() {
        let tools = NobleProofTools::discover();
        let disc = tools
            .witness_self_disclosure()
            .expect("noble-witness-check self-disclosure must return valid JSON");
        assert!(disc.is_object(), "self-disclosure must be a JSON object");
    }
}

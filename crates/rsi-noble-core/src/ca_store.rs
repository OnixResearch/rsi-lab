#![forbid(unsafe_code)]
//! Noble Content-Addressed (CA) Store adapter backed by `noble-iroh-store` Mantle castore (`snix`).
//!
//! Persists canonical `.nssa` sources and `noble-lower` compiled native ELF64 `.so` binaries in
//! Noble's BLAKE3 content-addressed Mantle store (`mantle/castore/<64-hex>/{content,node.postcard}`)
//! and re-verifies every retrieved byte stream against its BLAKE3 digest fail-closed.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::kernel::NobleCoreKernelId;
use crate::lower::{CompiledNobleElf, NobleLowerPort};

static STORE_SEQ: AtomicU64 = AtomicU64::new(0);

/// Typed errors raised by the Noble Mantle CA store shell.
#[derive(Debug, Error)]
pub enum NobleCaStoreError {
    #[error("CA store I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("failed to spawn `noble-iroh-store` at `{path}`: {source}")]
    SpawnFailed {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("`noble-iroh-store {subcmd}` exited with status {status}: {detail}")]
    CliFailed {
        subcmd: String,
        status: i32,
        detail: String,
    },
    #[error("failed to parse `noble-iroh-store` JSON response: {0}")]
    Json(#[from] serde_json::Error),
    #[error("CA store integrity violation: expected BLAKE3 {expected}, got {actual}")]
    DigestMismatch { expected: String, actual: String },
    #[error("native lowering error: {0}")]
    Lower(#[from] crate::lower::NobleLowerError),
}

/// Receipt emitted by `noble-iroh-store mantle-put-chunked`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MantlePutReceipt {
    pub full_blob_blake3: String,
    pub manifest_root: String,
    pub chunks_total: u64,
    pub chunks_reused: u64,
    pub chunks_written: u64,
}

/// Receipt emitted by `noble-iroh-store mantle-export-bridge` / `mantle-verify-bridge`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MantleBridgeReceipt {
    pub status: String,
    pub backend: String,
    pub exported_slots: usize,
    pub castore_roots: usize,
    pub output_roots: usize,
    pub retention_interests: usize,
    pub export_blake3: String,
    #[serde(default)]
    pub out_path: Option<String>,
}

/// Receipt emitted by `noble-iroh-store bao-encode`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BaoEncodeReceipt {
    pub status: String,
    pub bao_root: String,
    pub total_len: u64,
    pub chunk_count: u64,
    pub out: String,
}

/// Receipt emitted by `noble-iroh-store bao-verify`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BaoVerifyReceipt {
    pub status: String,
    pub bao_root: String,
    pub verified_bytes: usize,
    pub chunk_count: u64,
}

/// Content-addressed record for ANY arbitrary verified `.nssa` kernel (e.g. autonomous RSI frontier)
/// lowered via `noble-lower` and persisted (`.nssa` + ELF64 `.so`) into the Noble Mantle CA Store.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CaPublishedNssaRecord {
    pub fn_name: String,
    pub nssa_blob_blake3: String,
    pub nssa_manifest_root: String,
    pub nssa_chunks_reused: u64,
    pub ssa_blake3: String,
    pub elf_blob_blake3: String,
    pub elf_manifest_root: String,
    pub elf_chunks_reused: u64,
    pub regalloc_text_blake3: String,
    pub regalloc_text_len: usize,
    pub static_stack_bound_bytes: usize,
}

/// Content-addressed record binding a kernel ID to its Noble CA store `.nssa` and compiled `.so` digests.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CaStoredKernelRecord {
    pub kernel_id: NobleCoreKernelId,
    pub fn_name: String,
    pub nssa_blob_blake3: String,
    pub nssa_manifest_root: String,
    pub ssa_blake3: String,
    pub elf_blob_blake3: String,
    pub elf_manifest_root: String,
    pub regalloc_text_blake3: String,
    pub regalloc_text_len: usize,
    pub static_stack_bound_bytes: usize,
}

/// Hexagonal port for Noble's content-addressed BLAKE3 store.
pub trait NobleCaStorePort {
    /// Ensure the Noble CA store state directory is initialized and ready.
    fn init_store(&self) -> Result<(), NobleCaStoreError>;
    /// Store arbitrary immutable bytes into the Noble CA store with BLAKE3 verification.
    fn put_blob_verified(&self, bytes: &[u8]) -> Result<MantlePutReceipt, NobleCaStoreError>;
    /// Retrieve bytes by exact BLAKE3 digest and re-verify fail-closed before returning.
    fn get_blob_verified(&self, expected_blake3: &str) -> Result<Vec<u8>, NobleCaStoreError>;
}

/// Real Noble Mantle CA Store adapter invoking `~/.local/bin/noble-iroh-store` (`--backend snix`).
#[derive(Clone, Debug)]
pub struct NobleIrohCaStore {
    binary: PathBuf,
    state_dir: PathBuf,
}

impl NobleIrohCaStore {
    #[must_use]
    pub fn new(binary: impl Into<PathBuf>, state_dir: impl Into<PathBuf>) -> Self {
        Self {
            binary: binary.into(),
            state_dir: state_dir.into(),
        }
    }

    /// Discover `noble-iroh-store` binary and bind it to `state_dir`.
    #[must_use]
    pub fn discover(state_dir: impl Into<PathBuf>) -> Self {
        if let Ok(env_bin) = std::env::var("NOBLE_IROH_STORE_BIN") {
            let trimmed = env_bin.trim();
            if !trimmed.is_empty() {
                return Self::new(PathBuf::from(trimmed), state_dir);
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            let candidate = PathBuf::from(home).join(".local/bin/noble-iroh-store");
            if candidate.is_file() {
                return Self::new(candidate, state_dir);
            }
        }
        Self::new(PathBuf::from("noble-iroh-store"), state_dir)
    }

    #[must_use]
    pub fn state_dir(&self) -> &Path {
        &self.state_dir
    }

    #[must_use]
    pub fn binary_path(&self) -> &Path {
        &self.binary
    }

    fn run_subcmd(&self, subcmd: &str, args: &[&str]) -> Result<Vec<u8>, NobleCaStoreError> {
        let out = Command::new(&self.binary)
            .arg(subcmd)
            .args(args)
            .output()
            .map_err(|source| NobleCaStoreError::SpawnFailed {
                path: self.binary.clone(),
                source,
            })?;
        if !out.status.success() {
            let detail = format!(
                "{}{}",
                String::from_utf8_lossy(&out.stderr),
                String::from_utf8_lossy(&out.stdout)
            );
            return Err(NobleCaStoreError::CliFailed {
                subcmd: subcmd.to_owned(),
                status: out.status.code().unwrap_or(-1),
                detail: detail.trim().to_owned(),
            });
        }
        Ok(out.stdout)
    }

    /// Return the full JSON capability profile from `noble-iroh-store mantle-info --backend snix`.
    pub fn store_info(&self) -> Result<serde_json::Value, NobleCaStoreError> {
        fs::create_dir_all(&self.state_dir)?;
        let sd = self.state_dir.to_string_lossy().to_string();
        let stdout = self.run_subcmd("mantle-info", &["--state-dir", &sd, "--backend", "snix"])?;
        let val: serde_json::Value = serde_json::from_slice(&stdout)?;
        if val["status"].as_str() != Some("mantle_store_ready") {
            return Err(NobleCaStoreError::CliFailed {
                subcmd: "mantle-info".to_owned(),
                status: 1,
                detail: format!("unexpected status payload: {val}"),
            });
        }
        Ok(val)
    }

    /// Export a canonically hashed Mantle crunch-store bridge manifest, re-verifying every envelope on disk.
    pub fn export_bridge(&self, out_path: &Path) -> Result<MantleBridgeReceipt, NobleCaStoreError> {
        if let Some(parent) = out_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let sd = self.state_dir.to_string_lossy().to_string();
        let out_s = out_path.to_string_lossy().to_string();
        let stdout = self.run_subcmd(
            "mantle-export-bridge",
            &["--state-dir", &sd, "--backend", "snix", "--out", &out_s],
        )?;
        let receipt: MantleBridgeReceipt = serde_json::from_slice(&stdout)?;
        if receipt.status != "mantle_bridge_exported" {
            return Err(NobleCaStoreError::CliFailed {
                subcmd: "mantle-export-bridge".to_owned(),
                status: 1,
                detail: format!("unexpected status `{}`", receipt.status),
            });
        }
        Ok(receipt)
    }

    /// Verify a Mantle crunch-store bridge manifest fail-closed against the live Mantle store.
    pub fn verify_bridge(
        &self,
        manifest_path: &Path,
    ) -> Result<MantleBridgeReceipt, NobleCaStoreError> {
        let sd = self.state_dir.to_string_lossy().to_string();
        let in_s = manifest_path.to_string_lossy().to_string();
        let stdout = self.run_subcmd(
            "mantle-verify-bridge",
            &["--state-dir", &sd, "--backend", "snix", "--in", &in_s],
        )?;
        let receipt: MantleBridgeReceipt = serde_json::from_slice(&stdout)?;
        if receipt.status != "mantle_bridge_verified" {
            return Err(NobleCaStoreError::CliFailed {
                subcmd: "mantle-verify-bridge".to_owned(),
                status: 1,
                detail: format!("unexpected status `{}`", receipt.status),
            });
        }
        Ok(receipt)
    }

    /// Encode an artifact into a 4 KiB chunk-group BLAKE3 Bao stream JSON file.
    pub fn bao_encode(
        &self,
        in_path: &Path,
        out_path: &Path,
    ) -> Result<BaoEncodeReceipt, NobleCaStoreError> {
        if let Some(parent) = out_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let in_s = in_path.to_string_lossy().to_string();
        let out_s = out_path.to_string_lossy().to_string();
        let stdout = self.run_subcmd("bao-encode", &["--in", &in_s, "--out", &out_s])?;
        let receipt: BaoEncodeReceipt = serde_json::from_slice(&stdout)?;
        if receipt.status != "bao_stream_encoded" {
            return Err(NobleCaStoreError::CliFailed {
                subcmd: "bao-encode".to_owned(),
                status: 1,
                detail: format!("unexpected status `{}`", receipt.status),
            });
        }
        Ok(receipt)
    }

    /// Fail-closed incremental 4 KiB Bao stream verification against `expected_root`.
    pub fn bao_verify(
        &self,
        in_path: &Path,
        expected_root: &str,
        out_path: Option<&Path>,
    ) -> Result<BaoVerifyReceipt, NobleCaStoreError> {
        let in_s = in_path.to_string_lossy().to_string();
        let out_s = out_path.map(|p| p.to_string_lossy().to_string());
        let mut args = vec!["--in", in_s.as_str(), "--expected-root", expected_root];
        if let Some(ref o) = out_s {
            args.push("--out");
            args.push(o.as_str());
        }
        let stdout = self.run_subcmd("bao-verify", &args)?;
        let receipt: BaoVerifyReceipt = serde_json::from_slice(&stdout)?;
        if receipt.status != "bao_stream_verified" || receipt.bao_root != expected_root {
            return Err(NobleCaStoreError::DigestMismatch {
                expected: expected_root.to_owned(),
                actual: receipt.bao_root,
            });
        }
        Ok(receipt)
    }

    /// Populate and verify Noble's 14-node Self-Hosted Ouroboros Store DAG at `store_dir`.
    pub fn ouroboros_bootstrap(
        &self,
        store_dir: &Path,
        repo_root: Option<&Path>,
    ) -> Result<serde_json::Value, NobleCaStoreError> {
        fs::create_dir_all(store_dir)?;
        let sd = store_dir.to_string_lossy().to_string();
        let rr = repo_root.map(|p| p.to_string_lossy().to_string());
        let mut args = vec!["--store-dir", sd.as_str()];
        if let Some(ref r) = rr {
            args.push("--repo-root");
            args.push(r.as_str());
        }
        let stdout = self.run_subcmd("ouroboros-bootstrap", &args)?;
        Ok(serde_json::from_slice(&stdout)?)
    }

    /// Fail-closed audit of a deployed 14-node Self-Hosted Ouroboros Store DAG.
    pub fn ouroboros_verify(
        &self,
        store_dir: &Path,
    ) -> Result<serde_json::Value, NobleCaStoreError> {
        let sd = store_dir.to_string_lossy().to_string();
        let stdout = self.run_subcmd("ouroboros-verify", &["--store-dir", &sd])?;
        Ok(serde_json::from_slice(&stdout)?)
    }
}

impl NobleCaStorePort for NobleIrohCaStore {
    fn init_store(&self) -> Result<(), NobleCaStoreError> {
        fs::create_dir_all(&self.state_dir)?;
        let sd = self.state_dir.to_string_lossy().to_string();
        let stdout = self.run_subcmd("mantle-info", &["--state-dir", &sd, "--backend", "snix"])?;
        let val: serde_json::Value = serde_json::from_slice(&stdout)?;
        if val["status"].as_str() != Some("mantle_store_ready") {
            return Err(NobleCaStoreError::CliFailed {
                subcmd: "mantle-info".to_owned(),
                status: 1,
                detail: format!("unexpected status payload: {val}"),
            });
        }
        Ok(())
    }

    fn put_blob_verified(&self, bytes: &[u8]) -> Result<MantlePutReceipt, NobleCaStoreError> {
        let expected = blake3::hash(bytes).to_hex().to_string();
        let seq = STORE_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_path = std::env::temp_dir().join(format!(
            "rsi_noble_ca_put_{}_{}.bin",
            std::process::id(),
            seq
        ));
        fs::write(&tmp_path, bytes)?;
        let sd = self.state_dir.to_string_lossy().to_string();
        let inp = tmp_path.to_string_lossy().to_string();
        let res = self.run_subcmd(
            "mantle-put-chunked",
            &[
                "--state-dir",
                &sd,
                "--backend",
                "snix",
                "--input",
                &inp,
                "--chunk-bytes",
                "131072",
            ],
        );
        let _ = fs::remove_file(&tmp_path);
        let stdout = res?;
        let receipt: MantlePutReceipt = serde_json::from_slice(&stdout)?;
        if receipt.full_blob_blake3 != expected {
            return Err(NobleCaStoreError::DigestMismatch {
                expected,
                actual: receipt.full_blob_blake3,
            });
        }
        Ok(receipt)
    }

    fn get_blob_verified(&self, expected_blake3: &str) -> Result<Vec<u8>, NobleCaStoreError> {
        let seq = STORE_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_out = std::env::temp_dir().join(format!(
            "rsi_noble_ca_get_{}_{}.bin",
            std::process::id(),
            seq
        ));
        let sd = self.state_dir.to_string_lossy().to_string();
        let out_s = tmp_out.to_string_lossy().to_string();
        let res = self.run_subcmd(
            "mantle-get-chunked",
            &[
                "--state-dir",
                &sd,
                "--backend",
                "snix",
                "--blake3",
                expected_blake3,
                "--out",
                &out_s,
            ],
        );
        let bytes = match res {
            Ok(_) => {
                let data = fs::read(&tmp_out);
                let _ = fs::remove_file(&tmp_out);
                data?
            }
            Err(e) => {
                let _ = fs::remove_file(&tmp_out);
                return Err(e);
            }
        };
        let actual = blake3::hash(&bytes).to_hex().to_string();
        if actual != expected_blake3 {
            return Err(NobleCaStoreError::DigestMismatch {
                expected: expected_blake3.to_owned(),
                actual,
            });
        }
        Ok(bytes)
    }
}

/// Compile a canonical `.nssa` kernel with `noble-lower` and publish BOTH `.nssa` and native `.so`
/// into the Noble Mantle CA store, returning its hash-pinned [`CaStoredKernelRecord`].
pub fn compile_and_publish_nssa_to_ca_store(
    lower: &dyn NobleLowerPort,
    ca_store: &dyn NobleCaStorePort,
    kernel_id: NobleCoreKernelId,
    nssa_source: &str,
) -> Result<(CaStoredKernelRecord, CompiledNobleElf), NobleCaStoreError> {
    let spec = kernel_id.spec();
    let compiled = lower.compile_nssa_to_elf(nssa_source, Some(spec.fn_name))?;
    let nssa_put = ca_store.put_blob_verified(nssa_source.as_bytes())?;
    let elf_put = ca_store.put_blob_verified(&compiled.elf_bytes)?;
    let record = CaStoredKernelRecord {
        kernel_id,
        fn_name: compiled.receipt.fn_name.clone(),
        nssa_blob_blake3: nssa_put.full_blob_blake3,
        nssa_manifest_root: nssa_put.manifest_root,
        ssa_blake3: compiled.receipt.ssa_blake3.clone(),
        elf_blob_blake3: elf_put.full_blob_blake3,
        elf_manifest_root: elf_put.manifest_root,
        regalloc_text_blake3: compiled.receipt.regalloc_text_blake3.clone(),
        regalloc_text_len: compiled.receipt.regalloc_text_len,
        static_stack_bound_bytes: compiled.receipt.static_stack_bound_bytes,
    };
    Ok((record, compiled))
}

/// Compile ANY verified `.nssa` source (e.g. an autonomously proposed Open-Ended Cross-Run RSI
/// frontier kernel) with `noble-lower` and publish BOTH `.nssa` and native ELF64 `.so` into the
/// Noble Mantle CA Store with fail-closed BLAKE3 verification.
pub fn compile_and_publish_arbitrary_nssa_to_ca_store(
    lower: &dyn NobleLowerPort,
    ca_store: &dyn NobleCaStorePort,
    nssa_source: &str,
    fn_name_override: Option<&str>,
) -> Result<CaPublishedNssaRecord, NobleCaStoreError> {
    let compiled = lower.compile_nssa_to_elf(nssa_source, fn_name_override)?;
    let nssa_put = ca_store.put_blob_verified(nssa_source.as_bytes())?;
    let elf_put = ca_store.put_blob_verified(&compiled.elf_bytes)?;
    Ok(CaPublishedNssaRecord {
        fn_name: compiled.receipt.fn_name,
        nssa_blob_blake3: nssa_put.full_blob_blake3,
        nssa_manifest_root: nssa_put.manifest_root,
        nssa_chunks_reused: nssa_put.chunks_reused,
        ssa_blake3: compiled.receipt.ssa_blake3,
        elf_blob_blake3: elf_put.full_blob_blake3,
        elf_manifest_root: elf_put.manifest_root,
        elf_chunks_reused: elf_put.chunks_reused,
        regalloc_text_blake3: compiled.receipt.regalloc_text_blake3,
        regalloc_text_len: compiled.receipt.regalloc_text_len,
        static_stack_bound_bytes: compiled.receipt.static_stack_bound_bytes,
    })
}

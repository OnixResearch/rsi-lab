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

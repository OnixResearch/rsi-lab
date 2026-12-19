#![forbid(unsafe_code)]
//! Native `.nssa` -> ELF64 `.so` compiler port backed by `noble-lower compile-store-world-regalloc`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};
use thiserror::Error;

static LOWER_SEQ: AtomicU64 = AtomicU64::new(0);

/// Typed errors emitted by the native Noble compiler adapter.
#[derive(Debug, Error)]
pub enum NobleLowerError {
    #[error("failed to create temporary lowering workspace: {0}")]
    TempIo(#[source] std::io::Error),
    #[error("failed to spawn `noble-lower` at `{path}`: {source}")]
    SpawnFailed {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("`noble-lower` exited with status {status}: {stderr}")]
    CompileFailed { status: i32, stderr: String },
    #[error("failed to decode `noble-lower` JSON receipt: {0}")]
    Json(#[from] serde_json::Error),
    #[error("compiled ELF BLAKE3 mismatch: receipt={expected}, actual={actual}")]
    ElfDigestMismatch { expected: String, actual: String },
}

/// Receipt emitted by `noble-lower compile-store-world-regalloc`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RegallocLowerReceipt {
    pub schema: String,
    pub status: String,
    pub fn_name: String,
    pub ssa_blake3: String,
    pub regalloc_text_len: usize,
    pub baseline_text_len: usize,
    pub regalloc_frame_bytes: usize,
    pub regalloc_text_blake3: String,
    pub raw_text_blake3: String,
    pub elf_blake3: String,
    pub static_stack_bound_bytes: usize,
}

/// Verified compiled ELF64 shared object + lowering receipt.
#[derive(Clone, Debug)]
pub struct CompiledNobleElf {
    pub elf_bytes: Vec<u8>,
    pub receipt: RegallocLowerReceipt,
}

/// Hexagonal port for compiling canonical `.nssa` into native ELF64 machine code.
pub trait NobleLowerPort {
    /// Compile a canonical `.nssa` source string into a verified native ELF64 `.so`.
    fn compile_nssa_to_elf(
        &self,
        nssa_source: &str,
        fn_name_override: Option<&str>,
    ) -> Result<CompiledNobleElf, NobleLowerError>;
}

/// Subprocess adapter invoking `~/.local/bin/noble-lower compile-store-world-regalloc`.
#[derive(Clone, Debug)]
pub struct CliNobleLower {
    binary: PathBuf,
}

impl CliNobleLower {
    #[must_use]
    pub fn new(binary: impl Into<PathBuf>) -> Self {
        Self {
            binary: binary.into(),
        }
    }

    /// Discover `noble-lower` from `NOBLE_LOWER_BIN`, `$HOME/.local/bin/noble-lower`, or `PATH`.
    #[must_use]
    pub fn discover() -> Self {
        if let Ok(env_bin) = std::env::var("NOBLE_LOWER_BIN") {
            let trimmed = env_bin.trim();
            if !trimmed.is_empty() {
                return Self::new(PathBuf::from(trimmed));
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            let candidate = PathBuf::from(home).join(".local/bin/noble-lower");
            if candidate.is_file() {
                return Self::new(candidate);
            }
        }
        Self::new(PathBuf::from("noble-lower"))
    }

    #[must_use]
    pub fn binary_path(&self) -> &Path {
        &self.binary
    }
}

impl NobleLowerPort for CliNobleLower {
    fn compile_nssa_to_elf(
        &self,
        nssa_source: &str,
        fn_name_override: Option<&str>,
    ) -> Result<CompiledNobleElf, NobleLowerError> {
        let seq = LOWER_SEQ.fetch_add(1, Ordering::Relaxed);
        let work_dir = std::env::temp_dir().join(format!(
            "rsi_noble_lower_{}_{}",
            std::process::id(),
            seq
        ));
        fs::create_dir_all(&work_dir).map_err(NobleLowerError::TempIo)?;

        let result = (|| {
            let nssa_path = work_dir.join("kernel.nssa");
            let elf_path = work_dir.join("kernel.so");
            let rcpt_path = work_dir.join("receipt.json");
            fs::write(&nssa_path, nssa_source.as_bytes()).map_err(NobleLowerError::TempIo)?;

            let mut cmd = Command::new(&self.binary);
            cmd.arg("compile-store-world-regalloc")
                .arg("--nssa")
                .arg(&nssa_path)
                .arg("--out-elf")
                .arg(&elf_path)
                .arg("--out-json")
                .arg(&rcpt_path);
            if let Some(sym) = fn_name_override {
                cmd.arg("--fn-name").arg(sym);
            }

            let out = cmd.output().map_err(|source| NobleLowerError::SpawnFailed {
                path: self.binary.clone(),
                source,
            })?;
            if !out.status.success() {
                let err_txt = format!(
                    "{}{}",
                    String::from_utf8_lossy(&out.stderr),
                    String::from_utf8_lossy(&out.stdout)
                );
                return Err(NobleLowerError::CompileFailed {
                    status: out.status.code().unwrap_or(-1),
                    stderr: err_txt.trim().to_owned(),
                });
            }

            let rcpt_bytes = fs::read(&rcpt_path).map_err(NobleLowerError::TempIo)?;
            let receipt: RegallocLowerReceipt = serde_json::from_slice(&rcpt_bytes)?;
            let elf_bytes = fs::read(&elf_path).map_err(NobleLowerError::TempIo)?;
            let actual_blake3 = blake3::hash(&elf_bytes).to_hex().to_string();
            if actual_blake3 != receipt.elf_blake3 {
                return Err(NobleLowerError::ElfDigestMismatch {
                    expected: receipt.elf_blake3,
                    actual: actual_blake3,
                });
            }
            Ok(CompiledNobleElf { elf_bytes, receipt })
        })();

        let _ = fs::remove_dir_all(&work_dir);
        result
    }
}

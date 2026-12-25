//! Hexagonal port & CLI adapter for invoking `noble-rust-to-nssa`.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use thiserror::Error;

use crate::kernel::{
    build_eval_request, evaluate_candidate_admission, EvalJsonRequest, EvalJsonResponse,
    KernelAdmissionVerdict, NobleCoreKernelId,
};

/// Typed errors raised by the `rsi-noble-core` toolchain shell.
#[derive(Debug, Error)]
pub enum NobleCoreError {
    #[error("failed to locate or spawn `noble-rust-to-nssa` at `{path}`: {source}")]
    SpawnFailed {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("failed to write request JSON to `noble-rust-to-nssa` stdin: {0}")]
    StdinWrite(#[source] std::io::Error),
    #[error("failed to serialize or deserialize `eval-json` payload: {0}")]
    Json(#[from] serde_json::Error),
    #[error("`noble-rust-to-nssa` exited with status {status}: {stderr}")]
    NonZeroExit { status: i32, stderr: String },
    #[error("built-in kernel `{kernel_id:?}` failed verification ({code}): {detail}")]
    BuiltinVerificationFailed {
        kernel_id: NobleCoreKernelId,
        code: String,
        detail: String,
    },
}

/// Explicit hexagonal port for Noble v3 verification & SSA lowering.
pub trait NobleToolchainPort {
    /// Run `noble-rust-to-nssa eval-json` against a structured request.
    fn eval_json(&self, req: &EvalJsonRequest) -> Result<EvalJsonResponse, NobleCoreError>;
}

/// Subprocess adapter invoking the installed `noble-rust-to-nssa` binary.
#[derive(Clone, Debug)]
pub struct CliNobleToolchain {
    binary: PathBuf,
}

impl CliNobleToolchain {
    /// Construct an adapter bound to an explicit `noble-rust-to-nssa` binary path.
    #[must_use]
    pub fn new(binary: impl Into<PathBuf>) -> Self {
        Self {
            binary: binary.into(),
        }
    }

    /// Resolve `noble-rust-to-nssa` from `NOBLE_RUST_TO_NSSA_BIN`, `$HOME/.local/bin/noble-rust-to-nssa`, or `PATH`.
    #[must_use]
    pub fn discover() -> Self {
        if let Ok(env_bin) = std::env::var("NOBLE_RUST_TO_NSSA_BIN") {
            let trimmed = env_bin.trim();
            if !trimmed.is_empty() {
                return Self::new(PathBuf::from(trimmed));
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            let candidate = PathBuf::from(home).join(".local/bin/noble-rust-to-nssa");
            if candidate.is_file() {
                return Self::new(candidate);
            }
        }
        Self::new(PathBuf::from("noble-rust-to-nssa"))
    }

    /// Return the configured binary path.
    #[must_use]
    pub fn binary_path(&self) -> &Path {
        &self.binary
    }

    /// Transpile a verified Noble Rust-subset source string into canonical `.nssa`.
    pub fn transpile_rust_to_nssa(&self, rust_source: &str) -> Result<String, NobleCoreError> {
        let seq = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let work_dir = std::env::temp_dir().join(format!(
            "rsi_noble_transpile_{}_{}",
            std::process::id(),
            seq
        ));
        std::fs::create_dir_all(&work_dir).map_err(NobleCoreError::StdinWrite)?;
        let res = (|| -> Result<String, NobleCoreError> {
            let rs_path = work_dir.join("cand.rs");
            let nssa_path = work_dir.join("cand.nssa");
            std::fs::write(&rs_path, rust_source.as_bytes()).map_err(NobleCoreError::StdinWrite)?;
            let out = Command::new(&self.binary)
                .arg("transpile")
                .arg(&rs_path)
                .arg(&nssa_path)
                .output()
                .map_err(|source| NobleCoreError::SpawnFailed {
                    path: self.binary.clone(),
                    source,
                })?;
            if !out.status.success() {
                return Err(NobleCoreError::NonZeroExit {
                    status: out.status.code().unwrap_or(-1),
                    stderr: String::from_utf8_lossy(&out.stderr).trim().to_owned(),
                });
            }
            std::fs::read_to_string(&nssa_path).map_err(NobleCoreError::StdinWrite)
        })();
        let _ = std::fs::remove_dir_all(&work_dir);
        res
    }
}

impl NobleToolchainPort for CliNobleToolchain {
    fn eval_json(&self, req: &EvalJsonRequest) -> Result<EvalJsonResponse, NobleCoreError> {
        let payload = serde_json::to_vec(req)?;
        let mut child = Command::new(&self.binary)
            .arg("eval-json")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|source| NobleCoreError::SpawnFailed {
                path: self.binary.clone(),
                source,
            })?;
        if let Some(mut stdin) = child.stdin.take() {
            stdin.write_all(&payload).map_err(NobleCoreError::StdinWrite)?;
        }
        let output = child.wait_with_output().map_err(|source| NobleCoreError::SpawnFailed {
            path: self.binary.clone(),
            source,
        })?;
        if !output.status.success() {
            return Err(NobleCoreError::NonZeroExit {
                status: output.status.code().unwrap_or(-1),
                stderr: String::from_utf8_lossy(&output.stderr).trim().to_owned(),
            });
        }
        let resp: EvalJsonResponse = serde_json::from_slice(&output.stdout)?;
        Ok(resp)
    }
}

/// Verified receipt for a single built-in self-hosted `rsi-lab` Noble core kernel.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BuiltinKernelReceipt {
    pub kernel_id: NobleCoreKernelId,
    pub source_blake3: String,
    pub ssa_blake3: String,
    pub nssa_stmt_count: usize,
    pub nssa_branch_count: usize,
    pub ct_checked: bool,
    pub cases_passed: usize,
    pub cases_total: usize,
}

/// Verify ALL built-in self-hosted `rsi-lab` Noble v3 kernels via contract checks + differential parity.
pub fn verify_all_builtin_kernels(
    toolchain: &dyn NobleToolchainPort,
) -> Result<Vec<BuiltinKernelReceipt>, NobleCoreError> {
    let mut receipts = Vec::with_capacity(NobleCoreKernelId::ALL.len());
    for id in NobleCoreKernelId::ALL {
        let req = build_eval_request(id, id.spec().source);
        let resp = toolchain.eval_json(&req)?;
        if !resp.ok || resp.cases_passed != resp.cases_total {
            return Err(NobleCoreError::BuiltinVerificationFailed {
                kernel_id: id,
                code: resp
                    .error_code
                    .unwrap_or_else(|| "E_BUILTIN_PARITY_FAILED".to_owned()),
                detail: resp
                    .error_message
                    .or(resp.first_failure)
                    .unwrap_or_else(|| "unknown failure".to_owned()),
            });
        }
        receipts.push(BuiltinKernelReceipt {
            kernel_id: id,
            source_blake3: id.source_blake3(),
            ssa_blake3: resp.ssa_blake3.unwrap_or_default(),
            nssa_stmt_count: resp.nssa_stmt_count,
            nssa_branch_count: resp.nssa_branch_count,
            ct_checked: resp.ct_checked,
            cases_passed: resp.cases_passed,
            cases_total: resp.cases_total,
        });
    }
    Ok(receipts)
}

/// Self-Hosted RSI Admission Gate: verify an untrusted candidate replacement for any `rsi-lab` Noble kernel.
pub fn admit_candidate_kernel(
    toolchain: &dyn NobleToolchainPort,
    kernel_id: NobleCoreKernelId,
    candidate_source: &str,
) -> Result<KernelAdmissionVerdict, NobleCoreError> {
    let baseline_req = build_eval_request(kernel_id, kernel_id.spec().source);
    let baseline_resp = toolchain.eval_json(&baseline_req)?;
    if !baseline_resp.ok {
        return Err(NobleCoreError::BuiltinVerificationFailed {
            kernel_id,
            code: baseline_resp
                .error_code
                .unwrap_or_else(|| "E_BASELINE_BROKEN".to_owned()),
            detail: baseline_resp
                .error_message
                .unwrap_or_else(|| "baseline kernel failed verification".to_owned()),
        });
    }
    let cand_req = build_eval_request(kernel_id, candidate_source);
    let cand_resp = toolchain.eval_json(&cand_req)?;
    Ok(evaluate_candidate_admission(
        kernel_id,
        &baseline_resp,
        &cand_resp,
    ))
}

#![forbid(unsafe_code)]
//! Hexagonal ports & CLI adapters for invoking `noble-rust-to-nssa` and `noble guard-nssa --stdin --fastvc`.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::kernel::{
    build_eval_request, evaluate_candidate_admission, EvalJsonRequest, EvalJsonResponse,
    KernelAdmissionVerdict, NobleCoreKernelId,
};

/// Schema identifier emitted by `noble guard-nssa --json` (`noble@a5a50e32`).
pub const GUARD_NSSA_SCHEMA_V1: &str = "noble.guard-nssa.v1";

/// Typed errors raised by the `noble guard-nssa` shift-left verifier shell.
#[derive(Debug, Error)]
pub enum NobleGuardError {
    #[error("failed to locate or spawn `noble` at `{path}`: {source}")]
    SpawnFailed {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("failed to write `.nssa` source to `noble guard-nssa` stdin: {0}")]
    StdinWrite(#[source] std::io::Error),
    #[error("`noble guard-nssa` exited with status {status}: {detail}")]
    CliFailed { status: i32, detail: String },
    #[error("failed to parse `noble guard-nssa` JSON report: {0}")]
    Json(#[from] serde_json::Error),
    #[error("unexpected `noble guard-nssa` schema: expected `{expected}`, got `{actual}`")]
    UnexpectedSchema { expected: String, actual: String },
    #[error("guard-nssa trust boundary violation: {detail}")]
    TrustBoundaryViolation { detail: String },
}

/// Function metadata & canonical BLAKE3 digest emitted by `noble guard-nssa`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NssaGuardedFunction {
    pub name: String,
    pub canonical_fn_blake3: String,
    pub has_precondition: bool,
    pub param_count: usize,
}

/// Structured structural diagnostic emitted by `noble guard-nssa`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NssaGuardDiagnostic {
    pub code: String,
    pub severity: String,
    pub line: usize,
    pub message: String,
}

/// Structured FastVC diagnostic emitted by `noble guard-nssa --fastvc`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FastVcDiagnostic {
    pub code: String,
    pub severity: String,
    pub function: String,
    pub line: usize,
    pub message: String,
    pub hint: String,
}

/// Deterministic `<50ms` FastVC shift-left pre-check report (preflight only; never admits execution).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FastVcReport {
    pub ok: bool,
    pub trust_role: String,
    pub execution_admitted: bool,
    pub spec_verified: bool,
    pub solver_status: String,
    pub proved_obligations: usize,
    pub verus_checked_certs: usize,
    pub bundle_blake3: Option<String>,
    pub ct_policy_declared: bool,
    pub ct_hazard_count: usize,
    pub bounds_error_count: usize,
    pub overflow_hazard_count: usize,
    pub missing_invariant_count: usize,
    pub diagnostics: Vec<FastVcDiagnostic>,
}

/// Structured JSON report emitted by `noble guard-nssa --stdin [--fastvc] --json`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NssaGuardReport {
    pub schema: String,
    pub ok: bool,
    pub file: String,
    pub functions: Vec<NssaGuardedFunction>,
    pub diagnostics: Vec<NssaGuardDiagnostic>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fastvc: Option<FastVcReport>,
}

/// Explicit hexagonal port for `<50ms` shift-left `.nssa` structural & FastVC checking.
pub trait NobleGuardPort {
    /// Run `noble guard-nssa --stdin [--fastvc] [--file <LABEL>] --json`.
    fn guard_nssa(
        &self,
        nssa_source: &str,
        fastvc: bool,
        label: Option<&str>,
    ) -> Result<NssaGuardReport, NobleGuardError>;
}

/// Subprocess adapter invoking the installed `noble` unified CLI binary (`noble@a5a50e32`).
#[derive(Clone, Debug)]
pub struct CliNobleGuard {
    binary: PathBuf,
}

impl CliNobleGuard {
    /// Construct an adapter bound to an explicit `noble` binary path.
    #[must_use]
    pub fn new(binary: impl Into<PathBuf>) -> Self {
        Self {
            binary: binary.into(),
        }
    }

    /// Resolve `noble` from `NOBLE_BIN`, `$HOME/.local/bin/noble`, or `PATH`.
    #[must_use]
    pub fn discover() -> Self {
        if let Ok(env_bin) = std::env::var("NOBLE_BIN") {
            let trimmed = env_bin.trim();
            if !trimmed.is_empty() {
                return Self::new(PathBuf::from(trimmed));
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            let candidate = PathBuf::from(home).join(".local/bin/noble");
            if candidate.is_file() {
                return Self::new(candidate);
            }
        }
        Self::new(PathBuf::from("noble"))
    }

    /// Return the configured `noble` binary path.
    #[must_use]
    pub fn binary_path(&self) -> &Path {
        &self.binary
    }
}

impl NobleGuardPort for CliNobleGuard {
    fn guard_nssa(
        &self,
        nssa_source: &str,
        fastvc: bool,
        label: Option<&str>,
    ) -> Result<NssaGuardReport, NobleGuardError> {
        let mut cmd = Command::new(&self.binary);
        cmd.arg("guard-nssa").arg("--stdin");
        if fastvc {
            cmd.arg("--fastvc");
        }
        if let Some(lbl) = label
            && !lbl.trim().is_empty()
        {
            cmd.arg("--file").arg(lbl);
        }
        cmd.arg("--json")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        let mut child = cmd.spawn().map_err(|source| NobleGuardError::SpawnFailed {
            path: self.binary.clone(),
            source,
        })?;
        if let Some(mut stdin) = child.stdin.take() {
            stdin
                .write_all(nssa_source.as_bytes())
                .map_err(NobleGuardError::StdinWrite)?;
        }
        let output = child
            .wait_with_output()
            .map_err(|source| NobleGuardError::SpawnFailed {
                path: self.binary.clone(),
                source,
            })?;

        let status_code = output.status.code().unwrap_or(-1);
        // `noble guard-nssa --json` exits 0 on pass and 1 on structured guard/FastVC failure
        // while writing the complete `NssaGuardReport` JSON to stdout.
        if status_code != 0 && status_code != 1 {
            let detail = format!(
                "{}{}",
                String::from_utf8_lossy(&output.stderr),
                String::from_utf8_lossy(&output.stdout)
            );
            return Err(NobleGuardError::CliFailed {
                status: status_code,
                detail: detail.trim().to_owned(),
            });
        }
        let report: NssaGuardReport = match serde_json::from_slice(&output.stdout) {
            Ok(parsed) => parsed,
            Err(json_err) => {
                if status_code != 0 {
                    let detail = format!(
                        "{}{}",
                        String::from_utf8_lossy(&output.stderr),
                        String::from_utf8_lossy(&output.stdout)
                    );
                    return Err(NobleGuardError::CliFailed {
                        status: status_code,
                        detail: detail.trim().to_owned(),
                    });
                }
                return Err(NobleGuardError::Json(json_err));
            }
        };
        if report.schema != GUARD_NSSA_SCHEMA_V1 {
            return Err(NobleGuardError::UnexpectedSchema {
                expected: GUARD_NSSA_SCHEMA_V1.to_owned(),
                actual: report.schema,
            });
        }
        if let Some(ref fvc) = report.fastvc
            && fvc.execution_admitted
        {
            return Err(NobleGuardError::TrustBoundaryViolation {
                detail: "fastvc static precheck MUST NEVER set execution_admitted=true".to_owned(),
            });
        }
        Ok(report)
    }
}

/// Convenience helper invoking `noble guard-nssa --stdin --fastvc --json` via any [`NobleGuardPort`].
pub fn guard_nssa_fastvc(
    guard: &dyn NobleGuardPort,
    nssa_source: &str,
    label: Option<&str>,
) -> Result<NssaGuardReport, NobleGuardError> {
    guard.guard_nssa(nssa_source, true, label)
}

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guard_nssa_fastvc_verifies_all_four_builtin_nssa_kernels() {
        let guard = CliNobleGuard::discover();
        for id in NobleCoreKernelId::ALL {
            let spec = id.spec();
            let report = guard_nssa_fastvc(&guard, spec.nssa_source, Some(spec.fn_name))
                .expect("guard-nssa --stdin --fastvc must return structured report");
            assert_eq!(report.schema, GUARD_NSSA_SCHEMA_V1);
            assert!(
                report.ok,
                "built-in kernel `{}` failed guard-nssa: {:?}",
                spec.fn_name, report.diagnostics
            );
            assert_eq!(report.functions.len(), 1);
            assert_eq!(report.functions[0].name, spec.fn_name);
            assert_eq!(report.functions[0].canonical_fn_blake3.len(), 64);
            let fvc = report
                .fastvc
                .as_ref()
                .expect("fastvc report must be populated when --fastvc is set");
            assert!(fvc.ok, "FastVC failed for `{}`: {:?}", spec.fn_name, fvc.diagnostics);
            assert!(
                !fvc.execution_admitted,
                "FastVC precheck must never claim execution_admitted=true"
            );
            if id == NobleCoreKernelId::PairedGate {
                assert!(fvc.ct_policy_declared, "rsi_paired_gate must declare @ct policy");
                assert_eq!(fvc.ct_hazard_count, 0);
            }
        }
    }

    #[test]
    fn guard_nssa_fastvc_rejects_malformed_nssa_with_structured_diagnostic() {
        let guard = CliNobleGuard::discover();
        let bad = "fn broken_kernel(x: u64) -> u64 { return undefined_var; }\n";
        let report = guard_nssa_fastvc(&guard, bad, Some("broken.nssa"))
            .expect("malformed .nssa should yield structured ok=false report");
        assert_eq!(report.schema, GUARD_NSSA_SCHEMA_V1);
        assert!(!report.ok);
        assert!(
            !report.diagnostics.is_empty(),
            "expected at least one structural diagnostic"
        );
        assert_eq!(report.diagnostics[0].code, "E_SW_PARSE");
    }
}

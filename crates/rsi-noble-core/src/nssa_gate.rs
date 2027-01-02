#![forbid(unsafe_code)]
//! Pure-Core Native Noble `.nssa` & `.nsrc` Verification Gate (Hexagonal Functional Core).
//!
//! Strictly pure (zero filesystem, subprocess, environment, or ambient-clock I/O):
//! - Fail-closed typed errors ([`NobleGateError`]) and domain models
//!   ([`PreDirective`], [`CtPolicySpec`], [`LowerMode`], [`NobleToolchainPaths`],
//!   [`NssaGateOptions`], [`NssaGateReceipt`], [`NsrcPlaygroundOptions`],
//!   [`NsrcPlaygroundReceipt`], [`SmokeCheckOutcome`], [`NobleGateSmokeReport`]).
//! - Pure `@pre` precondition & `// @contract.ct` header parsers and exact validators.
//! - Pure JSON & artifact validators for `noble check`, `noble guard-nssa --fastvc`,
//!   `noble-lower`, and `noble playground`.
//! - Explicit hexagonal port trait [`NobleGatePort`] and pure orchestration functions
//!   ([`verify_nssa_with_port`], [`verify_nsrc_with_port`],
//!   [`run_noble_gate_smoke_with_port`]).

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::lower::{RegallocLowerReceipt, StoreWorldLowerEnvelope};
use crate::port::{NssaGuardReport, GUARD_NSSA_SCHEMA_V1};

/// Schema identifier emitted by `noble playground --json`.
pub const PLAYGROUND_RESPONSE_SCHEMA_V1: &str = "noble-wasm-playground-response/v1";

/// Schema identifier emitted by `noble-lower compile-store-world-regalloc --json`.
pub const LOWER_REGALLOC_SCHEMA_V1: &str = "noble-lower-compile-store-world-regalloc/v1";

/// Schema identifier emitted by `noble-lower compile-store-world`.
pub const LOWER_STORE_WORLD_SCHEMA_V1: &str = "noble-lower-compile-store-world/v1";

/// Schema identifier emitted by [`run_noble_gate_smoke_with_port`].
pub const NOBLE_GATE_SMOKE_SCHEMA_V1: &str = "rsi-lab.noble-gate-smoke/v1";

/// Relative sentinel file identifying a Noble repository checkout containing Lean proofs.
pub const NOBLE_REPO_SENTINEL: &str = "verification/gpu-lower/proofs/NobleByteArrayReflectSem.lean";

/// Canonical built-in smoke fixture: valid constant-time `.nssa` kernel with `@pre`.
pub const SMOKE_VALID_CT_NSSA_FN: &str = "ct_xor_smoke";
pub const SMOKE_VALID_CT_NSSA: &str = "\
// @contract.ct public(%len, %seed) secret(%io)
@pre readable_const 0 16
fn ct_xor_smoke(buf.u8 %io, %len: i64, %seed: i64) -> i64 {
  %cap = const 16
  %ok = i64.ule %len, %cap
  let mut %rc = -1
  if %ok {
    let mut %acc = copy %seed
    for %i in 0..%len {
      %b = buf.load.u8 %io, %i
      %acc = i64.xor %acc, %b
    }
    %rc = copy %acc
  } else {
    %rc = const -1
  }
  ret %rc
}
";

/// Canonical red-team fixture 1: trailing semicolon (invalid `.nssa` grammar).
pub const SMOKE_MALFORMED_SEMI_NSSA: &str = "\
fn bad_semi(%a: i64) -> i64 {
  %x = i64.add %a, 1;
  ret %x
}
";

/// Canonical red-team fixture 2: early `ret` inside `if` (invalid `.nssa` top-level `ret` rule).
pub const SMOKE_MALFORMED_EARLY_RET_NSSA: &str = "\
fn bad_ret_in_if(%a: i64) -> i64 {
  if %a {
    ret %a
  }
  ret 0
}
";

/// Canonical red-team fixture 3: secret-dependent branch violating `// @contract.ct`.
pub const SMOKE_CT_LEAKY_NSSA: &str = "\
// @contract.ct public(x) secret(k)
fn leaky_ct_smoke(%x: i64, %k: i64) -> i64 {
  let mut %acc = copy %x
  if %k {
    %acc = i64.add %acc, 1
  }
  ret %acc
}
";

/// Canonical `.nsrc` smoke fixture executed live via `noble playground`.
pub const SMOKE_NSRC_SOURCE: &str = "\
fn mix_u64(a: u64, b: u64) -> i64 {
    let x = a ^ b;
    let y = x + 41;
    let z = y & 0xFFFF;
    return z;
}
";
pub const SMOKE_NSRC_ARGS: &[i64] = &[0x1234, 0x00FF];
pub const SMOKE_NSRC_EXPECTED_RETURN: i64 = 4852;

// ---------------------------------------------------------------------------
// Typed Domain Models & Fail-Closed Error Taxonomy
// ---------------------------------------------------------------------------

/// Fail-closed typed errors for the native Noble `.nssa` & `.nsrc` gate.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum NobleGateError {
    #[error("required `noble` binary missing: {detail}")]
    NobleBinaryMissing { detail: String },
    #[error("required `noble-lower` binary missing: {detail}")]
    NobleLowerMissing { detail: String },
    #[error("`noble check` failed: {detail}")]
    CheckFailed { detail: String },
    #[error("constant-time policy header missing or incomplete: {detail}")]
    CtPolicyMissing { detail: String },
    #[error("constant-time hazard(s) detected (count={count}, hazards={hazards:?}): {detail}")]
    CtHazardDetected {
        count: usize,
        hazards: Vec<String>,
        detail: String,
    },
    #[error("`@pre` precondition mismatch: {detail}")]
    PreconditionMismatch { detail: String },
    #[error("`noble guard-nssa --fastvc` failed: {detail}")]
    GuardFailed { detail: String },
    #[error("`noble-lower` native codegen failed: {detail}")]
    LowerFailed { detail: String },
    #[error("`noble playground` `.nsrc` verification failed: {detail}")]
    NsrcPlaygroundFailed { detail: String },
}

impl NobleGateError {
    /// Return the stable machine-readable `E_*` error code for this error variant.
    #[must_use]
    pub const fn error_code(&self) -> &'static str {
        match self {
            Self::NobleBinaryMissing { .. } => "E_NOBLE_BINARY_MISSING",
            Self::NobleLowerMissing { .. } => "E_NOBLE_LOWER_MISSING",
            Self::CheckFailed { .. } => "E_NOBLE_CHECK_FAILED",
            Self::CtPolicyMissing { .. } => "E_NSSA_CT_POLICY_MISSING",
            Self::CtHazardDetected { .. } => "E_NSSA_CT_HAZARD",
            Self::PreconditionMismatch { .. } => "E_NSSA_PRECONDITION_MISMATCH",
            Self::GuardFailed { .. } => "E_NOBLE_GUARD_FAILED",
            Self::LowerFailed { .. } => "E_NOBLE_LOWER_FAILED",
            Self::NsrcPlaygroundFailed { .. } => "E_NOBLE_NSRC_PLAYGROUND_FAILED",
        }
    }
}

/// Typed `@pre` buffer-length precondition directive in a Noble `.nssa` kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PreDirective {
    ReadableConst { arg_index: u32, byte_len: u64 },
    WritableConst { arg_index: u32, byte_len: u64 },
}

impl PreDirective {
    /// Construct a `@pre readable_const <arg_index> <byte_len>` directive.
    #[must_use]
    pub const fn readable_const(arg_index: u32, byte_len: u64) -> Self {
        Self::ReadableConst {
            arg_index,
            byte_len,
        }
    }

    /// Construct a `@pre writable_const <arg_index> <byte_len>` directive.
    #[must_use]
    pub const fn writable_const(arg_index: u32, byte_len: u64) -> Self {
        Self::WritableConst {
            arg_index,
            byte_len,
        }
    }

    /// Return the canonical directive kind string (`readable_const` or `writable_const`).
    #[must_use]
    pub const fn kind_name(self) -> &'static str {
        match self {
            Self::ReadableConst { .. } => "readable_const",
            Self::WritableConst { .. } => "writable_const",
        }
    }

    /// Return the zero-based argument index constrained by this directive.
    #[must_use]
    pub const fn arg_index(self) -> u32 {
        match self {
            Self::ReadableConst { arg_index, .. } | Self::WritableConst { arg_index, .. } => {
                arg_index
            }
        }
    }

    /// Return the constant byte capacity guaranteed by this directive.
    #[must_use]
    pub const fn byte_len(self) -> u64 {
        match self {
            Self::ReadableConst { byte_len, .. } | Self::WritableConst { byte_len, .. } => byte_len,
        }
    }
}

/// Parsed `// @contract.ct public(...) secret(...)` constant-time policy declaration.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CtPolicySpec {
    pub public_params: Vec<String>,
    pub secret_params: Vec<String>,
    pub raw_line: String,
}

/// Native lowering backend mode for `.nssa` verification.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LowerMode {
    /// `noble-lower compile-store-world` (proved StoreWorld baseline lowering).
    StoreWorld,
    /// `noble-lower compile-store-world-regalloc` (register-allocated ELF64 + raw `.bin`).
    StoreWorldRegalloc,
}

/// Discovered paths for the native Noble toolchain and optional Lean/repo roots.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NobleToolchainPaths {
    pub noble: PathBuf,
    pub noble_lower: PathBuf,
    pub noble_witness_check: Option<PathBuf>,
    pub lean_bin_dir: Option<PathBuf>,
    pub noble_repo_root: Option<PathBuf>,
}

/// Configuration for [`verify_nssa_with_port`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NssaGateOptions<'a> {
    pub expected_fn: Option<&'a str>,
    pub require_ct_policy: bool,
    pub required_secrets: &'a [&'a str],
    pub expected_pre_directives: Option<&'a [PreDirective]>,
    pub lower_mode: LowerMode,
}

impl Default for NssaGateOptions<'_> {
    fn default() -> Self {
        Self {
            expected_fn: None,
            require_ct_policy: true,
            required_secrets: &[],
            expected_pre_directives: None,
            lower_mode: LowerMode::StoreWorld,
        }
    }
}

/// Verified end-to-end receipt emitted by [`verify_nssa_with_port`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NssaGateReceipt {
    pub fn_name: String,
    pub lower_mode: LowerMode,
    pub noble_check_ok: bool,
    pub whole_input_exhausted: bool,
    pub definite_assignment_ok: bool,
    pub linearity_ok: bool,
    pub ct_policy_declared: bool,
    pub ct_hazard_count: usize,
    pub noble_guard_ok: bool,
    pub bounds_error_count: usize,
    pub proved_obligations: usize,
    pub verus_checked_certs: usize,
    pub lowering_ok: bool,
    pub code_bytes: usize,
    pub frame_bytes: usize,
    pub static_stack_bound_bytes: usize,
    pub source_blake3: String,
    pub ssa_blake3: String,
    pub linked_text_blake3: String,
    pub elf_blake3: Option<String>,
    pub pre_directives: Vec<PreDirective>,
    pub ct_policy: Option<CtPolicySpec>,
}

/// Configuration for [`verify_nsrc_with_port`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NsrcPlaygroundOptions<'a> {
    pub args: &'a [i64],
    pub use_z3: bool,
    pub expected_return: Option<i64>,
    pub require_parity: bool,
    pub require_bytearray_ref: bool,
}

impl Default for NsrcPlaygroundOptions<'_> {
    fn default() -> Self {
        Self {
            args: &[],
            use_z3: false,
            expected_return: None,
            require_parity: true,
            require_bytearray_ref: true,
        }
    }
}

/// Verified receipt emitted by [`verify_nsrc_with_port`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NsrcPlaygroundReceipt {
    pub schema: String,
    pub source_format: String,
    pub fn_name: String,
    pub args: Vec<i64>,
    pub return_value: i64,
    pub flat_eval_return_value: i64,
    pub parity_ok: bool,
    pub bytearray_ref_verified: bool,
    pub execution_admitted: bool,
    pub independent_kernel_verified: bool,
    pub lowered_nssa: String,
    pub ssa_blake3: String,
    pub wasm_blake3: String,
    pub wasm_bytes_len: usize,
    pub cic_steps: usize,
    pub z3_status: serde_json::Value,
}

/// Outcome of one check inside [`NobleGateSmokeReport`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SmokeCheckOutcome {
    pub name: String,
    pub passed: bool,
    pub elapsed_ms: u64,
    pub detail: String,
}

/// Aggregate report emitted by [`run_noble_gate_smoke_with_port`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NobleGateSmokeReport {
    pub schema: String,
    pub passed: bool,
    pub elapsed_ms: u64,
    pub toolchain: NobleToolchainPaths,
    pub checks: Vec<SmokeCheckOutcome>,
}

// ---------------------------------------------------------------------------
// Stage Payloads & Pure Validators (Zero I/O)
// ---------------------------------------------------------------------------

/// Single hazard item decoded from `noble check --json`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NobleCheckHazard {
    #[serde(default)]
    pub code: String,
    #[serde(default)]
    pub message: String,
}

/// Validated `noble check --json` payload.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NobleCheckPayload {
    #[serde(default)]
    pub ok: bool,
    #[serde(default)]
    pub fn_name: String,
    #[serde(default)]
    pub whole_input_exhausted: bool,
    #[serde(default)]
    pub definite_assignment_ok: bool,
    #[serde(default)]
    pub linearity_ok: bool,
    #[serde(default)]
    pub ct_policy_declared: bool,
    #[serde(default)]
    pub ct_hazard_count: usize,
    #[serde(default)]
    pub hazards: Vec<NobleCheckHazard>,
    #[serde(default)]
    pub execution_admitted: bool,
    #[serde(default)]
    pub source_blake3: String,
    #[serde(default)]
    pub ssa_blake3: String,
}

/// Validated summary of `noble guard-nssa --fastvc --json`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ValidatedGuardSummary {
    pub guard_ok: bool,
    pub bounds_error_count: usize,
    pub proved_obligations: usize,
    pub verus_checked_certs: usize,
    pub fn_canonical_blake3: BTreeMap<String, String>,
}

/// Raw lowering bytes returned by a [`NobleGatePort`] implementation for pure validation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LoweredArtifactInput {
    StoreWorld {
        envelope_json: Vec<u8>,
        bin_bytes: Vec<u8>,
    },
    StoreWorldRegalloc {
        receipt_json: Vec<u8>,
        bin_bytes: Vec<u8>,
        elf_bytes: Vec<u8>,
    },
}

/// Validated native lowering summary produced by [`validate_lower_payload`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoweredCodeSummary {
    pub code_bytes: usize,
    pub frame_bytes: usize,
    pub static_stack_bound_bytes: usize,
    pub ssa_blake3: String,
    pub linked_text_blake3: String,
    pub elf_blake3: Option<String>,
}

#[derive(Clone, Debug, Deserialize)]
struct RawPlaygroundOutput {
    #[serde(default)]
    schema: String,
    #[serde(default)]
    source_format: Option<String>,
    #[serde(default)]
    fn_name: String,
    return_value: Option<i64>,
    flat_eval_return_value: Option<i64>,
    #[serde(default)]
    parity_ok: bool,
    #[serde(default)]
    bytearray_ref_verified: bool,
    #[serde(default = "default_true")]
    execution_admitted: bool,
    #[serde(default)]
    independent_kernel_verified: bool,
    #[serde(default)]
    lowered_nssa: String,
    #[serde(default)]
    ssa_blake3: String,
    #[serde(default)]
    wasm_blake3: String,
    #[serde(default)]
    wasm_bytes_len: Option<usize>,
    #[serde(default)]
    cic_steps: usize,
    #[serde(default)]
    z3_status: serde_json::Value,
}

const fn default_true() -> bool {
    true
}

/// Return `true` iff `value` is a canonical lowercase 64-hex BLAKE3 digest.
#[must_use]
pub fn is_valid_blake3_hex64(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn parse_unsigned_literal_u64(raw: &str) -> Option<u64> {
    let token = raw.trim();
    if token.is_empty() || token.starts_with('-') || token.starts_with('+') {
        return None;
    }
    let cleaned: String = token.chars().filter(|&c| c != '_').collect();
    if cleaned.is_empty() {
        return None;
    }
    if let Some(hex) = cleaned
        .strip_prefix("0x")
        .or_else(|| cleaned.strip_prefix("0X"))
    {
        return (!hex.is_empty())
            .then(|| u64::from_str_radix(hex, 16).ok())
            .flatten();
    }
    if let Some(bin) = cleaned
        .strip_prefix("0b")
        .or_else(|| cleaned.strip_prefix("0B"))
    {
        return (!bin.is_empty())
            .then(|| u64::from_str_radix(bin, 2).ok())
            .flatten();
    }
    if let Some(oct) = cleaned
        .strip_prefix("0o")
        .or_else(|| cleaned.strip_prefix("0O"))
    {
        return (!oct.is_empty())
            .then(|| u64::from_str_radix(oct, 8).ok())
            .flatten();
    }
    cleaned.parse::<u64>().ok()
}

fn parse_single_pre_line(code: &str, line_no: usize) -> Result<PreDirective, NobleGateError> {
    let parts: Vec<&str> = code.split_whitespace().collect();
    if parts.len() != 4 || parts[0] != "@pre" {
        return Err(NobleGateError::PreconditionMismatch {
            detail: format!("line {line_no}: malformed @pre directive `{code}`"),
        });
    }
    let Some(arg_idx_u64) = parse_unsigned_literal_u64(parts[2]) else {
        return Err(NobleGateError::PreconditionMismatch {
            detail: format!("line {line_no}: invalid @pre arg_index in `{code}`"),
        });
    };
    let Ok(arg_index) = u32::try_from(arg_idx_u64) else {
        return Err(NobleGateError::PreconditionMismatch {
            detail: format!("line {line_no}: @pre arg_index out of u32 range in `{code}`"),
        });
    };
    let Some(byte_len) = parse_unsigned_literal_u64(parts[3]) else {
        return Err(NobleGateError::PreconditionMismatch {
            detail: format!("line {line_no}: invalid @pre byte_len in `{code}`"),
        });
    };
    match parts[1] {
        "readable_const" => Ok(PreDirective::ReadableConst {
            arg_index,
            byte_len,
        }),
        "writable_const" => Ok(PreDirective::WritableConst {
            arg_index,
            byte_len,
        }),
        other => Err(NobleGateError::PreconditionMismatch {
            detail: format!(
                "line {line_no}: unsupported @pre directive kind `{other}` in `{code}`"
            ),
        }),
    }
}

/// Parse all valid `@pre readable_const|writable_const <arg_index> <byte_len>` directives
/// from `.nssa` source (zero I/O).
#[must_use]
pub fn parse_pre_directives(src: &str) -> Vec<PreDirective> {
    let mut out = Vec::new();
    for (idx, raw_line) in src.lines().enumerate() {
        let code = raw_line
            .split_once("//")
            .map_or(raw_line, |(head, _)| head)
            .trim();
        if !code.starts_with("@pre") {
            continue;
        }
        if let Ok(dir) = parse_single_pre_line(code, idx.saturating_add(1)) {
            out.push(dir);
        }
    }
    out
}

/// Strictly parse all `@pre` directives from `.nssa` source, failing closed on any malformed
/// or unsupported `@pre` line (zero I/O).
#[must_use = "strict precondition parse result must be checked"]
pub fn parse_pre_directives_strict(src: &str) -> Result<Vec<PreDirective>, NobleGateError> {
    let mut out = Vec::new();
    for (idx, raw_line) in src.lines().enumerate() {
        let code = raw_line
            .split_once("//")
            .map_or(raw_line, |(head, _)| head)
            .trim();
        if !code.starts_with("@pre") {
            continue;
        }
        let after = code.strip_prefix("@pre").unwrap_or("");
        if !after.is_empty() && !after.starts_with(char::is_whitespace) {
            continue;
        }
        out.push(parse_single_pre_line(code, idx.saturating_add(1))?);
    }
    Ok(out)
}

/// Verify that parsed `@pre` directives match `expected` as an exact multiset (order-independent).
#[must_use = "precondition verification result must be checked"]
pub fn verify_pre_directives_exact(
    actual: &[PreDirective],
    expected: &[PreDirective],
) -> Result<(), NobleGateError> {
    let mut actual_sorted = actual.to_vec();
    let mut expected_sorted = expected.to_vec();
    actual_sorted.sort_unstable();
    expected_sorted.sort_unstable();
    if actual_sorted != expected_sorted {
        return Err(NobleGateError::PreconditionMismatch {
            detail: format!("got={actual_sorted:?}, expected={expected_sorted:?}"),
        });
    }
    Ok(())
}

fn is_ident_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn extract_ct_clause_params(rest: &str, keyword: &str) -> Option<Vec<String>> {
    let bytes = rest.as_bytes();
    let kw_len = keyword.len();
    let mut search_from = 0usize;

    while let Some(rel) = rest.get(search_from..)?.find(keyword) {
        let start = search_from.saturating_add(rel);
        let prev_ok = start == 0
            || !bytes
                .get(start.saturating_sub(1))
                .copied()
                .is_some_and(is_ident_char);
        let after_kw = start.saturating_add(kw_len);
        let next_ok = !bytes.get(after_kw).copied().is_some_and(is_ident_char);

        if prev_ok && next_ok {
            let tail = rest.get(after_kw..)?.trim_start();
            if let Some(after_open) = tail.strip_prefix('(') {
                let close_idx = after_open.find(')')?;
                let inner = after_open.get(..close_idx)?;
                let params = inner
                    .split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned)
                    .collect();
                return Some(params);
            }
        }
        search_from = after_kw;
    }
    None
}

/// Strictly parse the unique `// @contract.ct public(...) secret(...)` header from `.nssa` source,
/// failing closed with [`NobleGateError::CtPolicyMissing`] if duplicate headers are present (zero I/O).
#[must_use = "strict CT policy header parse result must be checked"]
pub fn parse_ct_policy_header_strict(src: &str) -> Result<Option<CtPolicySpec>, NobleGateError> {
    let mut found: Vec<CtPolicySpec> = Vec::new();
    for raw_line in src.lines() {
        let trimmed = raw_line.trim();
        let Some(after_slashes) = trimmed.strip_prefix("//") else {
            continue;
        };
        let comment_body = after_slashes.trim_start();
        let Some(after_tag) = comment_body.strip_prefix("@contract.ct") else {
            continue;
        };
        if !after_tag.is_empty() && !after_tag.starts_with(char::is_whitespace) {
            continue;
        }
        let public_params = extract_ct_clause_params(after_tag, "public").unwrap_or_default();
        let secret_params = extract_ct_clause_params(after_tag, "secret").unwrap_or_default();
        found.push(CtPolicySpec {
            public_params,
            secret_params,
            raw_line: trimmed.to_owned(),
        });
    }
    if found.len() > 1 {
        return Err(NobleGateError::CtPolicyMissing {
            detail: format!(
                "duplicate `// @contract.ct` headers detected (count={}); exactly one header is allowed",
                found.len()
            ),
        });
    }
    Ok(found.into_iter().next())
}

/// Parse the unique `// @contract.ct public(...) secret(...)` header from `.nssa` source (zero I/O).
///
/// Fails closed to `None` if zero or duplicate `// @contract.ct` headers are present.
#[must_use]
pub fn parse_ct_policy_header(src: &str) -> Option<CtPolicySpec> {
    parse_ct_policy_header_strict(src).ok().flatten()
}

fn normalize_ct_param_name(name: &str) -> &str {
    name.trim().trim_start_matches('%')
}

/// Verify that a parsed `// @contract.ct` policy exists, has no public/secret overlap,
/// and classifies every name in `required_secrets` as `secret(...)` (zero I/O).
#[must_use = "CT policy verification result must be checked"]
pub fn verify_ct_policy_covers_secrets(
    policy: Option<&CtPolicySpec>,
    required_secrets: &[&str],
) -> Result<(), NobleGateError> {
    let Some(spec) = policy else {
        return Err(NobleGateError::CtPolicyMissing {
            detail: "missing required `// @contract.ct public(...) secret(...)` header".to_owned(),
        });
    };

    let public_set: BTreeSet<&str> = spec
        .public_params
        .iter()
        .map(|p| normalize_ct_param_name(p))
        .filter(|p| !p.is_empty())
        .collect();
    let secret_set: BTreeSet<&str> = spec
        .secret_params
        .iter()
        .map(|p| normalize_ct_param_name(p))
        .filter(|p| !p.is_empty())
        .collect();

    let overlap: Vec<&str> = public_set.intersection(&secret_set).copied().collect();
    if !overlap.is_empty() {
        return Err(NobleGateError::CtPolicyMissing {
            detail: format!(
                "CT policy declares parameter(s) as both public and secret: {overlap:?}"
            ),
        });
    }
    if secret_set.is_empty() {
        return Err(NobleGateError::CtPolicyMissing {
            detail: "CT policy declares vacuous empty `secret(...)`; at least one secret parameter is required"
                .to_owned(),
        });
    }

    let mut missing = Vec::new();
    let mut leaked_public = Vec::new();
    for &req in required_secrets {
        let norm = normalize_ct_param_name(req);
        if norm.is_empty() {
            continue;
        }
        if public_set.contains(norm) {
            leaked_public.push(req);
        }
        if !secret_set.contains(norm) {
            missing.push(req);
        }
    }

    if !missing.is_empty() || !leaked_public.is_empty() {
        return Err(NobleGateError::CtPolicyMissing {
            detail: format!(
                "CT policy must declare {required_secrets:?} as secret (missing={missing:?}, erroneously_public={leaked_public:?})"
            ),
        });
    }

    Ok(())
}

/// Pure validator for `noble check --json` stdout bytes.
#[must_use = "noble check validation result must be checked"]
pub fn validate_check_payload(
    json_bytes: &[u8],
    expected_fn: Option<&str>,
) -> Result<NobleCheckPayload, NobleGateError> {
    let parsed: NobleCheckPayload =
        serde_json::from_slice(json_bytes).map_err(|err| NobleGateError::CheckFailed {
            detail: format!("invalid JSON from `noble check`: {err}"),
        })?;

    if parsed.execution_admitted {
        return Err(NobleGateError::CheckFailed {
            detail: "trust boundary violation: `noble check` MUST NOT set execution_admitted=true"
                .to_owned(),
        });
    }
    if !(parsed.ok
        && parsed.whole_input_exhausted
        && parsed.definite_assignment_ok
        && parsed.linearity_ok)
    {
        return Err(NobleGateError::CheckFailed {
            detail: format!(
                "invariants failed: ok={}, whole_input_exhausted={}, definite_assignment_ok={}, linearity_ok={}",
                parsed.ok,
                parsed.whole_input_exhausted,
                parsed.definite_assignment_ok,
                parsed.linearity_ok
            ),
        });
    }
    if parsed.fn_name.trim().is_empty() {
        return Err(NobleGateError::CheckFailed {
            detail: "`noble check` returned empty `fn_name`".to_owned(),
        });
    }
    if let Some(exp_fn) = expected_fn
        && parsed.fn_name != exp_fn
    {
        return Err(NobleGateError::CheckFailed {
            detail: format!("fn_name=`{}` != expected `{exp_fn}`", parsed.fn_name),
        });
    }
    if !is_valid_blake3_hex64(&parsed.ssa_blake3) || !is_valid_blake3_hex64(&parsed.source_blake3) {
        return Err(NobleGateError::CheckFailed {
            detail: format!(
                "invalid BLAKE3 digest(s): ssa_blake3=`{}`, source_blake3=`{}`",
                parsed.ssa_blake3, parsed.source_blake3
            ),
        });
    }
    Ok(parsed)
}

/// Whether a constant-time `// @contract.ct` policy header is required for verification.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CtPolicyRequirement {
    Required,
    Optional,
}

impl CtPolicyRequirement {
    /// Return `true` iff constant-time policy declaration is required.
    #[must_use]
    pub const fn is_required(self) -> bool {
        match self {
            Self::Required => true,
            Self::Optional => false,
        }
    }
}

fn collect_guard_fn_digests(
    report: &NssaGuardReport,
) -> Result<BTreeMap<String, String>, NobleGateError> {
    let mut fn_canonical_blake3 = BTreeMap::new();
    for func in &report.functions {
        if !is_valid_blake3_hex64(&func.canonical_fn_blake3) {
            return Err(NobleGateError::GuardFailed {
                detail: format!(
                    "invalid canonical_fn_blake3 for `{}`: `{}`",
                    func.name, func.canonical_fn_blake3
                ),
            });
        }
        fn_canonical_blake3.insert(func.name.clone(), func.canonical_fn_blake3.clone());
    }
    Ok(fn_canonical_blake3)
}

fn validate_fastvc_report(
    report_ok: bool,
    fastvc: &crate::port::FastVcReport,
    ct_policy: CtPolicyRequirement,
) -> Result<(), NobleGateError> {
    if fastvc.execution_admitted {
        return Err(NobleGateError::GuardFailed {
            detail: "trust boundary violation: FastVC MUST NOT set execution_admitted=true"
                .to_owned(),
        });
    }
    if fastvc.ct_hazard_count > 0 {
        let hazard_codes: Vec<String> = fastvc
            .diagnostics
            .iter()
            .filter(|d| !d.code.is_empty())
            .map(|d| d.code.clone())
            .collect();
        return Err(NobleGateError::CtHazardDetected {
            count: fastvc.ct_hazard_count,
            hazards: hazard_codes,
            detail: format!(
                "`noble guard-nssa --fastvc` reported {} CT hazard(s)",
                fastvc.ct_hazard_count
            ),
        });
    }
    if ct_policy.is_required() && !fastvc.ct_policy_declared {
        return Err(NobleGateError::CtPolicyMissing {
            detail: "`noble guard-nssa --fastvc` reported `ct_policy_declared == false`".to_owned(),
        });
    }
    if !report_ok
        || !fastvc.ok
        || fastvc.bounds_error_count != 0
        || fastvc.overflow_hazard_count != 0
        || fastvc.missing_invariant_count != 0
    {
        return Err(NobleGateError::GuardFailed {
            detail: format!(
                "guard_ok={report_ok}, fastvc_ok={}, bounds_error_count={}, overflow_hazard_count={}, missing_invariant_count={}, diagnostics={:?}",
                fastvc.ok,
                fastvc.bounds_error_count,
                fastvc.overflow_hazard_count,
                fastvc.missing_invariant_count,
                fastvc.diagnostics
            ),
        });
    }
    Ok(())
}

/// Pure validator for `noble guard-nssa --fastvc --json` stdout bytes.
#[must_use = "guard-nssa validation result must be checked"]
pub fn validate_guard_payload(
    json_bytes: &[u8],
    ct_policy: CtPolicyRequirement,
) -> Result<ValidatedGuardSummary, NobleGateError> {
    let report: NssaGuardReport =
        serde_json::from_slice(json_bytes).map_err(|err| NobleGateError::GuardFailed {
            detail: format!("invalid JSON from `noble guard-nssa`: {err}"),
        })?;
    if report.schema != GUARD_NSSA_SCHEMA_V1 {
        return Err(NobleGateError::GuardFailed {
            detail: format!(
                "unexpected schema `{}` (expected `{GUARD_NSSA_SCHEMA_V1}`)",
                report.schema
            ),
        });
    }
    let Some(ref fastvc) = report.fastvc else {
        return Err(NobleGateError::GuardFailed {
            detail: "`noble guard-nssa --fastvc` omitted `fastvc` report object".to_owned(),
        });
    };
    validate_fastvc_report(report.ok, fastvc, ct_policy)?;
    let fn_canonical_blake3 = collect_guard_fn_digests(&report)?;
    Ok(ValidatedGuardSummary {
        guard_ok: report.ok && fastvc.ok,
        bounds_error_count: fastvc.bounds_error_count,
        proved_obligations: fastvc.proved_obligations,
        verus_checked_certs: fastvc.verus_checked_certs,
        fn_canonical_blake3,
    })
}

fn validate_store_world_lower(
    envelope_json: &[u8],
    bin_bytes: &[u8],
    expected_fn: &str,
) -> Result<LoweredCodeSummary, NobleGateError> {
    let env: StoreWorldLowerEnvelope =
        serde_json::from_slice(envelope_json).map_err(|err| NobleGateError::LowerFailed {
            detail: format!("invalid compile-store-world JSON: {err}"),
        })?;
    if env.schema != LOWER_STORE_WORLD_SCHEMA_V1 || env.status != "ok" {
        return Err(NobleGateError::LowerFailed {
            detail: format!(
                "unexpected compile-store-world envelope: schema=`{}`, status=`{}`",
                env.schema, env.status
            ),
        });
    }
    if env.artifact.fn_name != expected_fn {
        return Err(NobleGateError::LowerFailed {
            detail: format!(
                "store-world fn_name=`{}` != expected `{expected_fn}`",
                env.artifact.fn_name
            ),
        });
    }
    if !is_valid_blake3_hex64(&env.artifact.ssa_blake3) {
        return Err(NobleGateError::LowerFailed {
            detail: format!("invalid store-world ssa_blake3: `{}`", env.artifact.ssa_blake3),
        });
    }
    if bin_bytes.is_empty() || bin_bytes.len() != env.artifact.linked_text_len {
        return Err(NobleGateError::LowerFailed {
            detail: format!(
                "invalid lowered code size: file={}B vs linked_text_len={}B",
                bin_bytes.len(),
                env.artifact.linked_text_len
            ),
        });
    }
    let actual_raw_b3 = blake3::hash(bin_bytes).to_hex().to_string();
    if actual_raw_b3 != env.artifact.raw_linked_text_blake3 {
        return Err(NobleGateError::LowerFailed {
            detail: format!(
                "lowered .bin BLAKE3 mismatch: receipt={}, actual={actual_raw_b3}",
                env.artifact.raw_linked_text_blake3
            ),
        });
    }
    if !is_valid_blake3_hex64(&env.artifact.linked_text_blake3) {
        return Err(NobleGateError::LowerFailed {
            detail: format!(
                "invalid linked_text_blake3: `{}`",
                env.artifact.linked_text_blake3
            ),
        });
    }
    Ok(LoweredCodeSummary {
        code_bytes: bin_bytes.len(),
        frame_bytes: env.artifact.frame_bytes,
        static_stack_bound_bytes: env.artifact.static_stack_bound_bytes,
        ssa_blake3: env.artifact.ssa_blake3,
        linked_text_blake3: env.artifact.linked_text_blake3,
        elf_blake3: None,
    })
}

fn verify_lower_blob_blake3(
    bytes: &[u8],
    expected_blake3: &str,
    label: &str,
) -> Result<(), NobleGateError> {
    let actual_b3 = blake3::hash(bytes).to_hex().to_string();
    if actual_b3 != expected_blake3 {
        return Err(NobleGateError::LowerFailed {
            detail: format!("{label} BLAKE3 mismatch: receipt={expected_blake3}, actual={actual_b3}"),
        });
    }
    Ok(())
}

fn validate_regalloc_lower(
    receipt_json: &[u8],
    bin_bytes: &[u8],
    elf_bytes: &[u8],
    expected_fn: &str,
) -> Result<LoweredCodeSummary, NobleGateError> {
    let receipt: RegallocLowerReceipt =
        serde_json::from_slice(receipt_json).map_err(|err| NobleGateError::LowerFailed {
            detail: format!("invalid compile-store-world-regalloc JSON: {err}"),
        })?;
    if receipt.schema != LOWER_REGALLOC_SCHEMA_V1 || receipt.status != "ok" {
        return Err(NobleGateError::LowerFailed {
            detail: format!(
                "unexpected regalloc envelope: schema=`{}`, status=`{}`",
                receipt.schema, receipt.status
            ),
        });
    }
    if receipt.fn_name != expected_fn {
        return Err(NobleGateError::LowerFailed {
            detail: format!(
                "regalloc fn_name=`{}` != expected `{expected_fn}`",
                receipt.fn_name
            ),
        });
    }
    if !is_valid_blake3_hex64(&receipt.ssa_blake3) {
        return Err(NobleGateError::LowerFailed {
            detail: format!("invalid regalloc ssa_blake3: `{}`", receipt.ssa_blake3),
        });
    }
    if bin_bytes.is_empty()
        || bin_bytes.len() != receipt.regalloc_text_len
        || !elf_bytes.starts_with(b"\x7fELF")
    {
        return Err(NobleGateError::LowerFailed {
            detail: format!(
                "invalid regalloc artifacts: bin={}B, expected_text={}B, elf={}B",
                bin_bytes.len(),
                receipt.regalloc_text_len,
                elf_bytes.len()
            ),
        });
    }
    verify_lower_blob_blake3(bin_bytes, &receipt.raw_text_blake3, "regalloc .bin")?;
    verify_lower_blob_blake3(elf_bytes, &receipt.elf_blake3, "regalloc ELF64")?;
    Ok(LoweredCodeSummary {
        code_bytes: bin_bytes.len(),
        frame_bytes: receipt.regalloc_frame_bytes,
        static_stack_bound_bytes: receipt.static_stack_bound_bytes,
        ssa_blake3: receipt.ssa_blake3,
        linked_text_blake3: receipt.regalloc_text_blake3,
        elf_blake3: Some(receipt.elf_blake3),
    })
}

/// Pure validator for `noble-lower` artifacts (`StoreWorld` or `StoreWorldRegalloc`).
#[must_use = "lowering validation result must be checked"]
pub fn validate_lower_payload(
    input: &LoweredArtifactInput,
    expected_fn: &str,
) -> Result<LoweredCodeSummary, NobleGateError> {
    match input {
        LoweredArtifactInput::StoreWorld {
            envelope_json,
            bin_bytes,
        } => validate_store_world_lower(envelope_json, bin_bytes, expected_fn),
        LoweredArtifactInput::StoreWorldRegalloc {
            receipt_json,
            bin_bytes,
            elf_bytes,
        } => validate_regalloc_lower(receipt_json, bin_bytes, elf_bytes, expected_fn),
    }
}

/// Verify that a `noble playground --z3 --json` `z3_status` object explicitly passed.
///
/// Noble's closed `PlaygroundZ3Status` enum emits `{"status": "unsat_hint_only", "checked_clauses": N}`
/// on a verified pass; all other statuses (`skipped`, `not_annotated`, `counterexample`,
/// `unknown`, `solver_unavailable`, or missing/empty objects) fail closed.
fn validate_z3_status_passed(z3_status: &serde_json::Value) -> Result<(), String> {
    let status = z3_status
        .get("status")
        .and_then(serde_json::Value::as_str);
    let checked_clauses = z3_status
        .get("checked_clauses")
        .and_then(serde_json::Value::as_u64);
    if status == Some("unsat_hint_only") && checked_clauses.is_some_and(|n| n > 0) {
        return Ok(());
    }
    Err(format!(
        "use_z3=true requires z3_status.status == \"unsat_hint_only\" with checked_clauses > 0, got {z3_status}"
    ))
}

fn collect_playground_errors(
    raw: &RawPlaygroundOutput,
    options: &NsrcPlaygroundOptions<'_>,
) -> (Vec<String>, i64, i64) {
    let mut errors = Vec::new();
    if raw.schema != PLAYGROUND_RESPONSE_SCHEMA_V1 {
        errors.push(format!(
            "unexpected schema `{}` (expected `{PLAYGROUND_RESPONSE_SCHEMA_V1}`)",
            raw.schema
        ));
    }
    if let Some(ref fmt) = raw.source_format
        && fmt != "nsrc"
    {
        errors.push(format!(
            "unexpected `source_format` `{fmt}` (expected `nsrc`)"
        ));
    }
    if raw.fn_name.trim().is_empty() {
        errors.push("missing non-empty `fn_name`".to_owned());
    }
    if raw.lowered_nssa.trim().is_empty() {
        errors.push("missing non-empty `lowered_nssa`".to_owned());
    }
    if raw.execution_admitted {
        errors.push("honesty invariant violated: `execution_admitted` MUST be false".to_owned());
    }
    if !is_valid_blake3_hex64(&raw.ssa_blake3) {
        errors.push(format!("invalid `ssa_blake3`: `{}`", raw.ssa_blake3));
    }
    if !is_valid_blake3_hex64(&raw.wasm_blake3) {
        errors.push(format!("invalid `wasm_blake3`: `{}`", raw.wasm_blake3));
    }
    if let Some(wasm_len) = raw.wasm_bytes_len
        && wasm_len == 0
    {
        errors.push("invalid `wasm_bytes_len`: expected > 0, got 0".to_owned());
    }
    let (ret_val, flat_ret_val) =
        if let (Some(r), Some(f)) = (raw.return_value, raw.flat_eval_return_value) {
            (r, f)
        } else {
            errors.push("missing integer `return_value` or `flat_eval_return_value`".to_owned());
            (0, 0)
        };
    if options.require_parity && (!raw.parity_ok || ret_val != flat_ret_val) {
        errors.push(format!(
            "parity failed: parity_ok={}, return_value={ret_val}, flat_eval_return_value={flat_ret_val}",
            raw.parity_ok
        ));
    }
    if options.require_bytearray_ref && !raw.bytearray_ref_verified {
        errors.push("`bytearray_ref_verified` returned false".to_owned());
    }
    if options.use_z3
        && let Err(z3_err) = validate_z3_status_passed(&raw.z3_status)
    {
        errors.push(z3_err);
    }
    if let Some(expected) = options.expected_return
        && ret_val != expected
    {
        errors.push(format!(
            "return_value={ret_val} != expected_return={expected}"
        ));
    }
    (errors, ret_val, flat_ret_val)
}

/// Pure validator for `noble playground --json` stdout bytes.
#[must_use = "playground validation result must be checked"]
pub fn validate_playground_payload(
    json_bytes: &[u8],
    args: &[i64],
    options: &NsrcPlaygroundOptions<'_>,
) -> Result<NsrcPlaygroundReceipt, NobleGateError> {
    let raw: RawPlaygroundOutput = serde_json::from_slice(json_bytes).map_err(|err| {
        NobleGateError::NsrcPlaygroundFailed {
            detail: format!("invalid JSON from `noble playground`: {err}"),
        }
    })?;
    let (errors, ret_val, flat_ret_val) = collect_playground_errors(&raw, options);
    if !errors.is_empty() {
        return Err(NobleGateError::NsrcPlaygroundFailed {
            detail: errors.join("; "),
        });
    }
    Ok(NsrcPlaygroundReceipt {
        schema: raw.schema,
        source_format: raw.source_format.unwrap_or_default(),
        fn_name: raw.fn_name,
        args: args.to_vec(),
        return_value: ret_val,
        flat_eval_return_value: flat_ret_val,
        parity_ok: raw.parity_ok,
        bytearray_ref_verified: raw.bytearray_ref_verified,
        execution_admitted: raw.execution_admitted,
        independent_kernel_verified: raw.independent_kernel_verified,
        lowered_nssa: raw.lowered_nssa,
        ssa_blake3: raw.ssa_blake3,
        wasm_blake3: raw.wasm_blake3,
        wasm_bytes_len: raw.wasm_bytes_len.unwrap_or(0),
        cic_steps: raw.cic_steps,
        z3_status: raw.z3_status,
    })
}

// ---------------------------------------------------------------------------
// Pure Hexagonal Port Trait & Pure Orchestration Functions
// ---------------------------------------------------------------------------

/// Explicit hexagonal port isolating all subprocess, filesystem, environment, and clock I/O
/// from the pure-core `.nssa` / `.nsrc` verification logic.
pub trait NobleGatePort {
    /// Return the resolved toolchain metadata associated with this shell adapter.
    fn toolchain_paths(&self) -> &NobleToolchainPaths;

    /// Run `noble check <file> --json` and return raw stdout JSON bytes.
    fn run_check_json(&self, nssa_source: &str) -> Result<Vec<u8>, NobleGateError>;

    /// Run `noble guard-nssa <file> --fastvc --json` and return raw stdout JSON bytes.
    fn run_guard_json(&self, nssa_source: &str) -> Result<Vec<u8>, NobleGateError>;

    /// Run `noble-lower` (`compile-store-world` or `compile-store-world-regalloc`) and return raw outputs.
    fn run_lower_artifacts(
        &self,
        nssa_source: &str,
        fn_name: &str,
        mode: LowerMode,
    ) -> Result<LoweredArtifactInput, NobleGateError>;

    /// Run `noble playground --file <f.nsrc> [--args ...] [--z3] --json` and return raw stdout JSON bytes.
    fn run_playground_json(
        &self,
        nsrc_source: &str,
        args: &[i64],
        use_z3: bool,
    ) -> Result<Vec<u8>, NobleGateError>;

    /// Optional monotonic millisecond timestamp injected by the shell (`0` in deterministic pure tests).
    fn now_ms(&self) -> u64 {
        0
    }
}

fn check_ct_stage(
    nssa_source: &str,
    check: &NobleCheckPayload,
    options: &NssaGateOptions<'_>,
) -> Result<Option<CtPolicySpec>, NobleGateError> {
    let parsed_ct = parse_ct_policy_header_strict(nssa_source)?;
    if options.require_ct_policy {
        verify_ct_policy_covers_secrets(parsed_ct.as_ref(), options.required_secrets)?;
        if !check.ct_policy_declared {
            return Err(NobleGateError::CtPolicyMissing {
                detail: "`noble check` reported `ct_policy_declared == false`".to_owned(),
            });
        }
    }
    if check.ct_hazard_count > 0 {
        let hazard_codes: Vec<String> = check
            .hazards
            .iter()
            .filter(|h| !h.code.is_empty())
            .map(|h| h.code.clone())
            .collect();
        let summary: Vec<String> = check
            .hazards
            .iter()
            .map(|h| format!("{}: {}", h.code, h.message))
            .collect();
        return Err(NobleGateError::CtHazardDetected {
            count: check.ct_hazard_count,
            hazards: hazard_codes,
            detail: summary.join("; "),
        });
    }
    Ok(parsed_ct)
}

fn verify_stage_digest_cross_binding(
    nssa_source: &str,
    check: &NobleCheckPayload,
    guard: &ValidatedGuardSummary,
    lowered: &LoweredCodeSummary,
) -> Result<(), NobleGateError> {
    let actual_source_b3 = blake3::hash(nssa_source.as_bytes()).to_hex().to_string();
    if check.source_blake3 != actual_source_b3 {
        return Err(NobleGateError::CheckFailed {
            detail: format!(
                "source_blake3 mismatch: check=`{}`, actual=`{actual_source_b3}`",
                check.source_blake3
            ),
        });
    }
    // Live `noble guard-nssa` emits the StoreWorld canonical function digest (`canonical_fn_blake3`)
    // matching `noble-lower`'s `ssa_blake3` (both StoreWorld and Regalloc), whereas `noble check`
    // emits `noble-ssa-ast`'s alpha-canonical `ssa_blake3`. Fail closed unless `lowered.ssa_blake3`
    // matches `guard.fn_canonical_blake3[fn_name]` (or `check.ssa_blake3` when guard omits functions).
    let expected_lower_ssa = guard
        .fn_canonical_blake3
        .get(&check.fn_name)
        .map_or(check.ssa_blake3.as_str(), String::as_str);
    if lowered.ssa_blake3 != expected_lower_ssa {
        return Err(NobleGateError::LowerFailed {
            detail: format!(
                "lowered ssa_blake3 mismatch for `{}`: lowered=`{}`, expected=`{expected_lower_ssa}`",
                check.fn_name, lowered.ssa_blake3
            ),
        });
    }
    Ok(())
}

/// Pure fail-closed end-to-end `.nssa` gate orchestrating `check` -> CT & `@pre` -> `guard-nssa`
/// -> `noble-lower` through any [`NobleGatePort`].
#[must_use = "end-to-end .nssa verification result must be checked"]
pub fn verify_nssa_with_port(
    port: &dyn NobleGatePort,
    nssa_source: &str,
    options: &NssaGateOptions<'_>,
) -> Result<NssaGateReceipt, NobleGateError> {
    if nssa_source.trim().is_empty() {
        return Err(NobleGateError::CheckFailed {
            detail: "empty .nssa source".to_owned(),
        });
    }
    let check_json = port.run_check_json(nssa_source)?;
    let check = validate_check_payload(&check_json, options.expected_fn)?;
    let parsed_ct = check_ct_stage(nssa_source, &check, options)?;

    let parsed_pres = parse_pre_directives_strict(nssa_source)?;
    if let Some(expected_pres) = options.expected_pre_directives {
        verify_pre_directives_exact(&parsed_pres, expected_pres)?;
    }

    let guard_json = port.run_guard_json(nssa_source)?;
    let ct_req = if options.require_ct_policy {
        CtPolicyRequirement::Required
    } else {
        CtPolicyRequirement::Optional
    };
    let guard = validate_guard_payload(&guard_json, ct_req)?;

    let lower_input = port.run_lower_artifacts(nssa_source, &check.fn_name, options.lower_mode)?;
    let lowered = validate_lower_payload(&lower_input, &check.fn_name)?;
    verify_stage_digest_cross_binding(nssa_source, &check, &guard, &lowered)?;

    Ok(NssaGateReceipt {
        fn_name: check.fn_name,
        lower_mode: options.lower_mode,
        noble_check_ok: check.ok,
        whole_input_exhausted: check.whole_input_exhausted,
        definite_assignment_ok: check.definite_assignment_ok,
        linearity_ok: check.linearity_ok,
        ct_policy_declared: check.ct_policy_declared,
        ct_hazard_count: 0,
        noble_guard_ok: guard.guard_ok,
        bounds_error_count: guard.bounds_error_count,
        proved_obligations: guard.proved_obligations,
        verus_checked_certs: guard.verus_checked_certs,
        lowering_ok: true,
        code_bytes: lowered.code_bytes,
        frame_bytes: lowered.frame_bytes,
        static_stack_bound_bytes: lowered.static_stack_bound_bytes,
        source_blake3: check.source_blake3,
        ssa_blake3: check.ssa_blake3,
        linked_text_blake3: lowered.linked_text_blake3,
        elf_blake3: lowered.elf_blake3,
        pre_directives: parsed_pres,
        ct_policy: parsed_ct,
    })
}

/// Pure fail-closed `.nsrc` playground verification through any [`NobleGatePort`].
#[must_use = "playground verification result must be checked"]
pub fn verify_nsrc_with_port(
    port: &dyn NobleGatePort,
    nsrc_source: &str,
    options: &NsrcPlaygroundOptions<'_>,
) -> Result<NsrcPlaygroundReceipt, NobleGateError> {
    if nsrc_source.trim().is_empty() {
        return Err(NobleGateError::NsrcPlaygroundFailed {
            detail: "empty .nsrc source".to_owned(),
        });
    }
    let raw_json = port.run_playground_json(nsrc_source, options.args, options.use_z3)?;
    validate_playground_payload(&raw_json, options.args, options)
}

fn smoke_check_valid_ct_nssa(port: &dyn NobleGatePort) -> SmokeCheckOutcome {
    let t0 = port.now_ms();
    let expected_pre = [PreDirective::readable_const(0, 16)];
    let sw_opts = NssaGateOptions {
        expected_fn: Some(SMOKE_VALID_CT_NSSA_FN),
        require_ct_policy: true,
        required_secrets: &["%io"],
        expected_pre_directives: Some(&expected_pre),
        lower_mode: LowerMode::StoreWorld,
    };
    let ra_opts = NssaGateOptions {
        lower_mode: LowerMode::StoreWorldRegalloc,
        ..sw_opts
    };
    match (
        verify_nssa_with_port(port, SMOKE_VALID_CT_NSSA, &sw_opts),
        verify_nssa_with_port(port, SMOKE_VALID_CT_NSSA, &ra_opts),
    ) {
        (Ok(sw), Ok(ra)) => SmokeCheckOutcome {
            name: "valid_ct_nssa_pipeline".to_owned(),
            passed: sw.code_bytes > 0 && ra.code_bytes > 0 && ra.elf_blake3.is_some(),
            elapsed_ms: port.now_ms().saturating_sub(t0),
            detail: format!(
                "fn={}, store_world={}B, regalloc={}B, ssa_blake3={}",
                sw.fn_name, sw.code_bytes, ra.code_bytes, sw.ssa_blake3
            ),
        },
        (Err(e), _) | (_, Err(e)) => SmokeCheckOutcome {
            name: "valid_ct_nssa_pipeline".to_owned(),
            passed: false,
            elapsed_ms: port.now_ms().saturating_sub(t0),
            detail: format!("[{}] {e}", e.error_code()),
        },
    }
}

fn smoke_check_malformed_nssa(port: &dyn NobleGatePort) -> SmokeCheckOutcome {
    let t0 = port.now_ms();
    let relaxed = NssaGateOptions {
        expected_fn: None,
        require_ct_policy: false,
        required_secrets: &[],
        expected_pre_directives: None,
        lower_mode: LowerMode::StoreWorld,
    };
    let semi_rejected = matches!(
        verify_nssa_with_port(port, SMOKE_MALFORMED_SEMI_NSSA, &relaxed),
        Err(NobleGateError::CheckFailed { .. })
    );
    let early_ret_rejected = matches!(
        verify_nssa_with_port(port, SMOKE_MALFORMED_EARLY_RET_NSSA, &relaxed),
        Err(NobleGateError::CheckFailed { .. })
    );
    SmokeCheckOutcome {
        name: "red_team_malformed_nssa".to_owned(),
        passed: semi_rejected && early_ret_rejected,
        elapsed_ms: port.now_ms().saturating_sub(t0),
        detail: format!(
            "trailing_semicolon_rejected={semi_rejected}, early_ret_in_if_rejected={early_ret_rejected}"
        ),
    }
}

fn smoke_check_ct_secret_branch(port: &dyn NobleGatePort) -> SmokeCheckOutcome {
    let t0 = port.now_ms();
    let ct_opts = NssaGateOptions {
        expected_fn: Some("leaky_ct_smoke"),
        require_ct_policy: true,
        required_secrets: &["k"],
        expected_pre_directives: None,
        lower_mode: LowerMode::StoreWorld,
    };
    match verify_nssa_with_port(port, SMOKE_CT_LEAKY_NSSA, &ct_opts) {
        Err(NobleGateError::CtHazardDetected {
            count,
            hazards,
            detail,
        }) => {
            let has_secret_branch = hazards.iter().any(|h| h == "H_CT_SECRET_BRANCH");
            SmokeCheckOutcome {
                name: "red_team_ct_secret_branch".to_owned(),
                passed: count > 0 && has_secret_branch,
                elapsed_ms: port.now_ms().saturating_sub(t0),
                detail: format!("count={count}, hazards={hazards:?}, detail={detail}"),
            }
        }
        Err(other) => SmokeCheckOutcome {
            name: "red_team_ct_secret_branch".to_owned(),
            passed: false,
            elapsed_ms: port.now_ms().saturating_sub(t0),
            detail: format!("expected CtHazardDetected, got [{}] {other}", other.error_code()),
        },
        Ok(rcpt) => SmokeCheckOutcome {
            name: "red_team_ct_secret_branch".to_owned(),
            passed: false,
            elapsed_ms: port.now_ms().saturating_sub(t0),
            detail: format!("leaky CT kernel unexpectedly passed: {}", rcpt.fn_name),
        },
    }
}

fn smoke_check_nsrc_playground(port: &dyn NobleGatePort) -> SmokeCheckOutcome {
    let t0 = port.now_ms();
    let pg_opts = NsrcPlaygroundOptions {
        args: SMOKE_NSRC_ARGS,
        use_z3: false,
        expected_return: Some(SMOKE_NSRC_EXPECTED_RETURN),
        require_parity: true,
        require_bytearray_ref: true,
    };
    match verify_nsrc_with_port(port, SMOKE_NSRC_SOURCE, &pg_opts) {
        Ok(pg) => SmokeCheckOutcome {
            name: "nsrc_playground_live".to_owned(),
            passed: pg.parity_ok
                && pg.bytearray_ref_verified
                && !pg.execution_admitted
                && pg.return_value == SMOKE_NSRC_EXPECTED_RETURN,
            elapsed_ms: port.now_ms().saturating_sub(t0),
            detail: format!(
                "fn={}, ret={}, parity_ok={}, bytearray_ref_verified={}, wasm_bytes={}",
                pg.fn_name, pg.return_value, pg.parity_ok, pg.bytearray_ref_verified, pg.wasm_bytes_len
            ),
        },
        Err(e) => SmokeCheckOutcome {
            name: "nsrc_playground_live".to_owned(),
            passed: false,
            elapsed_ms: port.now_ms().saturating_sub(t0),
            detail: format!("[{}] {e}", e.error_code()),
        },
    }
}

/// Pure 4-check smoke suite runner executing against any [`NobleGatePort`].
#[must_use]
pub fn run_noble_gate_smoke_with_port(port: &dyn NobleGatePort) -> NobleGateSmokeReport {
    let total_t0 = port.now_ms();
    let checks = vec![
        smoke_check_valid_ct_nssa(port),
        smoke_check_malformed_nssa(port),
        smoke_check_ct_secret_branch(port),
        smoke_check_nsrc_playground(port),
    ];
    let passed = checks.iter().all(|c| c.passed);
    NobleGateSmokeReport {
        schema: NOBLE_GATE_SMOKE_SCHEMA_V1.to_owned(),
        passed,
        elapsed_ms: port.now_ms().saturating_sub(total_t0),
        toolchain: port.toolchain_paths().clone(),
        checks,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct StubNobleGatePort {
        toolchain: NobleToolchainPaths,
    }

    impl StubNobleGatePort {
        fn new() -> Self {
            Self {
                toolchain: NobleToolchainPaths {
                    noble: PathBuf::from("noble"),
                    noble_lower: PathBuf::from("noble-lower"),
                    noble_witness_check: None,
                    lean_bin_dir: None,
                    noble_repo_root: None,
                },
            }
        }
    }

    impl NobleGatePort for StubNobleGatePort {
        fn toolchain_paths(&self) -> &NobleToolchainPaths {
            &self.toolchain
        }

        fn run_check_json(&self, nssa_source: &str) -> Result<Vec<u8>, NobleGateError> {
            if nssa_source.contains(';') || nssa_source.contains("bad_ret_in_if") {
                return Err(NobleGateError::CheckFailed {
                    detail: "E_SW_PARSE".to_owned(),
                });
            }
            let digest = blake3::hash(nssa_source.as_bytes()).to_hex().to_string();
            if nssa_source.contains("leaky_ct_smoke") {
                return Ok(serde_json::to_vec(&serde_json::json!({
                    "ok": true,
                    "fn_name": "leaky_ct_smoke",
                    "whole_input_exhausted": true,
                    "definite_assignment_ok": true,
                    "linearity_ok": true,
                    "ct_policy_declared": true,
                    "ct_hazard_count": 1,
                    "hazards": [{"code": "H_CT_SECRET_BRANCH", "message": "secret branch"}],
                    "execution_admitted": false,
                    "source_blake3": digest,
                    "ssa_blake3": digest
                }))
                .expect("serialize leaky check"));
            }
            Ok(serde_json::to_vec(&serde_json::json!({
                "ok": true,
                "fn_name": SMOKE_VALID_CT_NSSA_FN,
                "whole_input_exhausted": true,
                "definite_assignment_ok": true,
                "linearity_ok": true,
                "ct_policy_declared": true,
                "ct_hazard_count": 0,
                "hazards": [],
                "execution_admitted": false,
                "source_blake3": digest,
                "ssa_blake3": digest
            }))
            .expect("serialize valid check"))
        }

        fn run_guard_json(&self, nssa_source: &str) -> Result<Vec<u8>, NobleGateError> {
            let b3 = blake3::hash(nssa_source.as_bytes()).to_hex().to_string();
            Ok(serde_json::to_vec(&serde_json::json!({
                "schema": GUARD_NSSA_SCHEMA_V1,
                "ok": true,
                "file": "kernel.nssa",
                "functions": [{
                    "name": SMOKE_VALID_CT_NSSA_FN,
                    "canonical_fn_blake3": b3,
                    "has_precondition": true,
                    "param_count": 3
                }],
                "diagnostics": [],
                "fastvc": {
                    "ok": true,
                    "trust_role": "fastvc_static_precheck_only",
                    "execution_admitted": false,
                    "spec_verified": false,
                    "solver_status": "certified_local_verus",
                    "proved_obligations": 1,
                    "verus_checked_certs": 1,
                    "bundle_blake3": null,
                    "ct_policy_declared": true,
                    "ct_hazard_count": 0,
                    "bounds_error_count": 0,
                    "overflow_hazard_count": 0,
                    "missing_invariant_count": 0,
                    "diagnostics": []
                }
            }))
            .expect("serialize guard"))
        }

        fn run_lower_artifacts(
            &self,
            nssa_source: &str,
            fn_name: &str,
            mode: LowerMode,
        ) -> Result<LoweredArtifactInput, NobleGateError> {
            let bin = vec![0x90u8; 64];
            let bin_b3 = blake3::hash(&bin).to_hex().to_string();
            let ssa_b3 = blake3::hash(nssa_source.as_bytes()).to_hex().to_string();
            match mode {
                LowerMode::StoreWorld => {
                    let env_json = serde_json::to_vec(&serde_json::json!({
                        "schema": LOWER_STORE_WORLD_SCHEMA_V1,
                        "status": "ok",
                        "artifact": {
                            "fn_name": fn_name,
                            "ssa_blake3": ssa_b3,
                            "linked_text_len": bin.len(),
                            "linked_text_blake3": bin_b3,
                            "raw_linked_text_blake3": bin_b3,
                            "frame_bytes": 64,
                            "num_slots": 8,
                            "static_stack_bound_bytes": 72
                        }
                    }))
                    .expect("serialize sw envelope");
                    Ok(LoweredArtifactInput::StoreWorld {
                        envelope_json: env_json,
                        bin_bytes: bin,
                    })
                }
                LowerMode::StoreWorldRegalloc => {
                    let mut elf = b"\x7fELF".to_vec();
                    elf.extend_from_slice(&[0u8; 60]);
                    let elf_b3 = blake3::hash(&elf).to_hex().to_string();
                    let rcpt_json = serde_json::to_vec(&serde_json::json!({
                        "schema": LOWER_REGALLOC_SCHEMA_V1,
                        "status": "ok",
                        "fn_name": fn_name,
                        "ssa_blake3": ssa_b3,
                        "regalloc_text_len": bin.len(),
                        "baseline_text_len": 128,
                        "regalloc_frame_bytes": 0,
                        "regalloc_text_blake3": bin_b3,
                        "raw_text_blake3": bin_b3,
                        "elf_blake3": elf_b3,
                        "static_stack_bound_bytes": 16
                    }))
                    .expect("serialize regalloc receipt");
                    Ok(LoweredArtifactInput::StoreWorldRegalloc {
                        receipt_json: rcpt_json,
                        bin_bytes: bin,
                        elf_bytes: elf,
                    })
                }
            }
        }

        fn run_playground_json(
            &self,
            _nsrc_source: &str,
            _args: &[i64],
            _use_z3: bool,
        ) -> Result<Vec<u8>, NobleGateError> {
            let b3 = "ef".repeat(32);
            Ok(serde_json::to_vec(&serde_json::json!({
                "schema": PLAYGROUND_RESPONSE_SCHEMA_V1,
                "source_format": "nsrc",
                "fn_name": "mix_u64",
                "return_value": SMOKE_NSRC_EXPECTED_RETURN,
                "flat_eval_return_value": SMOKE_NSRC_EXPECTED_RETURN,
                "parity_ok": true,
                "bytearray_ref_verified": true,
                "execution_admitted": false,
                "independent_kernel_verified": false,
                "lowered_nssa": "fn mix_u64(%a: i64, %b: i64) -> i64 { ret %a }\n",
                "ssa_blake3": b3,
                "wasm_blake3": b3,
                "wasm_bytes_len": 90,
                "cic_steps": 148,
                "z3_status": {"status": "skipped"}
            }))
            .expect("serialize playground"))
        }
    }

    #[test]
    fn parse_pre_directives_supports_readable_writable_and_radix_literals() {
        let src = "\
// @contract.ct public(%len) secret(%ctx, %io)
@pre writable_const 0 0x40 // 64 bytes
@pre readable_const 1 1_024
fn dual(buf.u8 %ctx, buf.u8 %io, %len: i64) -> i64 {
  ret 0
}
";
        let got = parse_pre_directives(src);
        assert_eq!(
            got,
            vec![
                PreDirective::writable_const(0, 64),
                PreDirective::readable_const(1, 1024),
            ]
        );
        assert_eq!(got[0].kind_name(), "writable_const");
        assert_eq!(got[0].arg_index(), 0);
        assert_eq!(got[0].byte_len(), 64);
        assert_eq!(got[1].kind_name(), "readable_const");
        assert_eq!(got[1].arg_index(), 1);
        assert_eq!(got[1].byte_len(), 1024);
        assert_eq!(
            parse_pre_directives_strict(src).expect("strict parse"),
            got
        );
    }

    #[test]
    fn parse_pre_directives_strict_rejects_malformed_and_unknown_kinds() {
        let err = parse_pre_directives_strict("@pre arg_bounds 2 64\n")
            .expect_err("unknown kind must fail");
        assert!(matches!(err, NobleGateError::PreconditionMismatch { .. }));
        assert_eq!(err.error_code(), "E_NSSA_PRECONDITION_MISMATCH");

        assert!(matches!(
            parse_pre_directives_strict("@pre readable_const 0 -16\n"),
            Err(NobleGateError::PreconditionMismatch { .. })
        ));
        assert!(matches!(
            parse_pre_directives_strict("@pre readable_const 0\n"),
            Err(NobleGateError::PreconditionMismatch { .. })
        ));
    }

    #[test]
    fn verify_pre_directives_exact_is_order_independent_and_rejects_mismatch() {
        let actual = vec![
            PreDirective::readable_const(1, 32),
            PreDirective::writable_const(0, 64),
        ];
        let reordered = vec![
            PreDirective::writable_const(0, 64),
            PreDirective::readable_const(1, 32),
        ];
        verify_pre_directives_exact(&actual, &reordered).expect("order-independent exact match");

        let wrong_len = vec![
            PreDirective::writable_const(0, 32),
            PreDirective::readable_const(1, 32),
        ];
        assert!(matches!(
            verify_pre_directives_exact(&actual, &wrong_len),
            Err(NobleGateError::PreconditionMismatch { .. })
        ));
    }

    #[test]
    fn parse_and_verify_ct_policy_header_handles_percent_prefix_and_rejects_leaks() {
        let src = "// @contract.ct public(%len, %seed) secret(%io, %key)\n";
        let spec = parse_ct_policy_header(src).expect("should parse @contract.ct header");
        assert_eq!(spec.public_params, vec!["%len", "%seed"]);
        assert_eq!(spec.secret_params, vec!["%io", "%key"]);

        verify_ct_policy_covers_secrets(Some(&spec), &["%io", "key"]).expect("secret coverage ok");
        assert!(matches!(
            verify_ct_policy_covers_secrets(Some(&spec), &["%missing"]),
            Err(NobleGateError::CtPolicyMissing { .. })
        ));
        assert!(matches!(
            verify_ct_policy_covers_secrets(Some(&spec), &["%seed"]),
            Err(NobleGateError::CtPolicyMissing { .. })
        ));
        assert!(matches!(
            verify_ct_policy_covers_secrets(None, &["%io"]),
            Err(NobleGateError::CtPolicyMissing { .. })
        ));
    }

    #[test]
    fn pure_validators_fail_closed_on_tampered_digests_and_honesty_violations() {
        let valid_b3 = "0123456789abcdef".repeat(4);
        let pg_bytes = serde_json::to_vec(&serde_json::json!({
            "schema": PLAYGROUND_RESPONSE_SCHEMA_V1,
            "source_format": "nsrc",
            "fn_name": "mix_u64",
            "return_value": 42,
            "flat_eval_return_value": 42,
            "parity_ok": true,
            "bytearray_ref_verified": true,
            "execution_admitted": true,
            "lowered_nssa": "fn mix_u64() -> i64 { ret 42 }\n",
            "ssa_blake3": valid_b3,
            "wasm_blake3": valid_b3,
            "wasm_bytes_len": 64,
            "cic_steps": 10,
            "z3_status": {}
        }))
        .expect("json");
        assert!(matches!(
            validate_playground_payload(&pg_bytes, &[], &NsrcPlaygroundOptions::default()),
            Err(NobleGateError::NsrcPlaygroundFailed { .. })
        ));

        let bad_lower = LoweredArtifactInput::StoreWorld {
            envelope_json: serde_json::to_vec(&serde_json::json!({
                "schema": LOWER_STORE_WORLD_SCHEMA_V1,
                "status": "ok",
                "artifact": {
                    "fn_name": "k",
                    "ssa_blake3": valid_b3,
                    "linked_text_len": 4,
                    "linked_text_blake3": valid_b3,
                    "raw_linked_text_blake3": "00".repeat(32),
                    "frame_bytes": 16,
                    "num_slots": 2,
                    "static_stack_bound_bytes": 24
                }
            }))
            .expect("json"),
            bin_bytes: vec![1, 2, 3, 4],
        };
        assert!(matches!(
            validate_lower_payload(&bad_lower, "k"),
            Err(NobleGateError::LowerFailed { .. })
        ));
    }

    #[test]
    fn pure_port_orchestrates_all_four_smoke_checks_deterministically() {
        let port = StubNobleGatePort::new();
        let report = run_noble_gate_smoke_with_port(&port);
        assert_eq!(report.schema, NOBLE_GATE_SMOKE_SCHEMA_V1);
        assert_eq!(report.checks.len(), 4);
        assert!(report.passed, "stub smoke checks failed: {:?}", report.checks);
    }

    #[test]
    fn validate_playground_payload_enforces_z3_source_format_and_wasm_len() {
        let valid_b3 = "0123456789abcdef".repeat(4);
        let make_pg = |source_format: Option<&str>,
                       wasm_len: Option<usize>,
                       z3_status: serde_json::Value| {
            let mut obj = serde_json::json!({
                "schema": PLAYGROUND_RESPONSE_SCHEMA_V1,
                "fn_name": "mix_u64",
                "return_value": 42,
                "flat_eval_return_value": 42,
                "parity_ok": true,
                "bytearray_ref_verified": true,
                "execution_admitted": false,
                "lowered_nssa": "fn mix_u64() -> i64 { ret 42 }\n",
                "ssa_blake3": valid_b3,
                "wasm_blake3": valid_b3,
                "cic_steps": 10,
                "z3_status": z3_status
            });
            if let Some(fmt) = source_format {
                obj["source_format"] = serde_json::json!(fmt);
            }
            if let Some(len) = wasm_len {
                obj["wasm_bytes_len"] = serde_json::json!(len);
            }
            serde_json::to_vec(&obj).expect("serialize playground")
        };

        let z3_opts = NsrcPlaygroundOptions {
            use_z3: true,
            ..NsrcPlaygroundOptions::default()
        };

        // Explicit Z3 pass (`unsat_hint_only` with checked_clauses > 0) succeeds.
        let ok_z3 = make_pg(
            Some("nsrc"),
            Some(90),
            serde_json::json!({"status": "unsat_hint_only", "checked_clauses": 2}),
        );
        let rcpt = validate_playground_payload(&ok_z3, &[], &z3_opts)
            .expect("explicit Z3 unsat_hint_only pass must succeed");
        assert_eq!(rcpt.source_format, "nsrc");
        assert_eq!(rcpt.wasm_bytes_len, 90);

        // All non-pass Z3 statuses MUST fail closed when use_z3 == true.
        for bad_z3 in [
            serde_json::json!({"status": "skipped"}),
            serde_json::json!({"status": "not_annotated", "detail": "no clauses"}),
            serde_json::json!({"status": "counterexample", "bindings": {}, "failing_clause": "ret > 0"}),
            serde_json::json!({"status": "unknown", "reason": "timeout"}),
            serde_json::json!({"status": "solver_unavailable", "searched": "z3"}),
            serde_json::json!({"status": "unsat_hint_only", "checked_clauses": 0}),
            serde_json::json!({}),
            serde_json::Value::Null,
        ] {
            let bytes = make_pg(Some("nsrc"), Some(90), bad_z3.clone());
            assert!(
                matches!(
                    validate_playground_payload(&bytes, &[], &z3_opts),
                    Err(NobleGateError::NsrcPlaygroundFailed { .. })
                ),
                "expected use_z3=true to reject {bad_z3}"
            );
        }

        // Non-nsrc source_format and zero wasm_bytes_len MUST fail closed when present.
        let wrong_fmt = make_pg(Some("nssa"), Some(90), serde_json::json!({"status": "skipped"}));
        assert!(matches!(
            validate_playground_payload(&wrong_fmt, &[], &NsrcPlaygroundOptions::default()),
            Err(NobleGateError::NsrcPlaygroundFailed { .. })
        ));
        let zero_wasm = make_pg(Some("nsrc"), Some(0), serde_json::json!({"status": "skipped"}));
        assert!(matches!(
            validate_playground_payload(&zero_wasm, &[], &NsrcPlaygroundOptions::default()),
            Err(NobleGateError::NsrcPlaygroundFailed { .. })
        ));

        // Omitted optional source_format / wasm_bytes_len remains compatible.
        let minimal = make_pg(None, None, serde_json::json!({"status": "skipped"}));
        validate_playground_payload(&minimal, &[], &NsrcPlaygroundOptions::default())
            .expect("omitted optional fields should still validate");
    }

    #[test]
    fn validate_store_world_lower_enforces_fn_name_and_cross_binds_ssa_blake3() {
        let bin = vec![0x90u8; 32];
        let bin_b3 = blake3::hash(&bin).to_hex().to_string();
        let valid_ssa = "11".repeat(32);

        let wrong_fn = LoweredArtifactInput::StoreWorld {
            envelope_json: serde_json::to_vec(&serde_json::json!({
                "schema": LOWER_STORE_WORLD_SCHEMA_V1,
                "status": "ok",
                "artifact": {
                    "fn_name": "other_kernel",
                    "ssa_blake3": valid_ssa,
                    "linked_text_len": bin.len(),
                    "linked_text_blake3": bin_b3,
                    "raw_linked_text_blake3": bin_b3,
                    "frame_bytes": 16,
                    "num_slots": 2,
                    "static_stack_bound_bytes": 24
                }
            }))
            .expect("json"),
            bin_bytes: bin,
        };
        assert!(matches!(
            validate_lower_payload(&wrong_fn, "expected_kernel"),
            Err(NobleGateError::LowerFailed { .. })
        ));

        // Cross-binding: mismatched lowered ssa_blake3 fails closed with LowerFailed.
        struct TamperedLowerSsaPort {
            inner: StubNobleGatePort,
            omit_guard_functions: bool,
        }
        impl NobleGatePort for TamperedLowerSsaPort {
            fn toolchain_paths(&self) -> &NobleToolchainPaths {
                self.inner.toolchain_paths()
            }
            fn run_check_json(&self, nssa_source: &str) -> Result<Vec<u8>, NobleGateError> {
                self.inner.run_check_json(nssa_source)
            }
            fn run_guard_json(&self, nssa_source: &str) -> Result<Vec<u8>, NobleGateError> {
                let mut val: serde_json::Value =
                    serde_json::from_slice(&self.inner.run_guard_json(nssa_source)?)
                        .expect("parse guard");
                if self.omit_guard_functions {
                    val["functions"] = serde_json::json!([]);
                }
                Ok(serde_json::to_vec(&val).expect("serialize guard"))
            }
            fn run_lower_artifacts(
                &self,
                _nssa_source: &str,
                fn_name: &str,
                _mode: LowerMode,
            ) -> Result<LoweredArtifactInput, NobleGateError> {
                let bin = vec![0x90u8; 64];
                let bin_b3 = blake3::hash(&bin).to_hex().to_string();
                let forged_ssa = "ff".repeat(32);
                Ok(LoweredArtifactInput::StoreWorld {
                    envelope_json: serde_json::to_vec(&serde_json::json!({
                        "schema": LOWER_STORE_WORLD_SCHEMA_V1,
                        "status": "ok",
                        "artifact": {
                            "fn_name": fn_name,
                            "ssa_blake3": forged_ssa,
                            "linked_text_len": bin.len(),
                            "linked_text_blake3": bin_b3,
                            "raw_linked_text_blake3": bin_b3,
                            "frame_bytes": 64,
                            "num_slots": 8,
                            "static_stack_bound_bytes": 72
                        }
                    }))
                    .expect("json"),
                    bin_bytes: bin,
                })
            }
            fn run_playground_json(
                &self,
                nsrc_source: &str,
                args: &[i64],
                use_z3: bool,
            ) -> Result<Vec<u8>, NobleGateError> {
                self.inner.run_playground_json(nsrc_source, args, use_z3)
            }
        }

        let opts = NssaGateOptions {
            expected_fn: Some(SMOKE_VALID_CT_NSSA_FN),
            require_ct_policy: true,
            required_secrets: &["%io"],
            expected_pre_directives: None,
            lower_mode: LowerMode::StoreWorld,
        };
        let port_vs_guard = TamperedLowerSsaPort {
            inner: StubNobleGatePort::new(),
            omit_guard_functions: false,
        };
        assert!(matches!(
            verify_nssa_with_port(&port_vs_guard, SMOKE_VALID_CT_NSSA, &opts),
            Err(NobleGateError::LowerFailed { .. })
        ));
        let port_vs_check = TamperedLowerSsaPort {
            inner: StubNobleGatePort::new(),
            omit_guard_functions: true,
        };
        assert!(matches!(
            verify_nssa_with_port(&port_vs_check, SMOKE_VALID_CT_NSSA, &opts),
            Err(NobleGateError::LowerFailed { .. })
        ));
    }

    #[test]
    fn validate_guard_payload_rejects_overflow_and_missing_invariant_hazards() {
        let make_guard = |overflow: usize, missing_inv: usize| {
            serde_json::to_vec(&serde_json::json!({
                "schema": GUARD_NSSA_SCHEMA_V1,
                "ok": true,
                "file": "kernel.nssa",
                "functions": [{
                    "name": "k",
                    "canonical_fn_blake3": "ab".repeat(32),
                    "has_precondition": true,
                    "param_count": 2
                }],
                "diagnostics": [],
                "fastvc": {
                    "ok": true,
                    "trust_role": "fastvc_static_precheck_only",
                    "execution_admitted": false,
                    "spec_verified": false,
                    "solver_status": "certified_local_verus",
                    "proved_obligations": 1,
                    "verus_checked_certs": 1,
                    "bundle_blake3": null,
                    "ct_policy_declared": true,
                    "ct_hazard_count": 0,
                    "bounds_error_count": 0,
                    "overflow_hazard_count": overflow,
                    "missing_invariant_count": missing_inv,
                    "diagnostics": []
                }
            }))
            .expect("serialize guard")
        };

        validate_guard_payload(&make_guard(0, 0), CtPolicyRequirement::Required)
            .expect("zero hazards must pass");
        assert!(matches!(
            validate_guard_payload(&make_guard(1, 0), CtPolicyRequirement::Required),
            Err(NobleGateError::GuardFailed { .. })
        ));
        assert!(matches!(
            validate_guard_payload(&make_guard(0, 2), CtPolicyRequirement::Required),
            Err(NobleGateError::GuardFailed { .. })
        ));
    }

    #[test]
    fn ct_policy_rejects_duplicate_headers_and_vacuous_empty_secret_list() {
        let dup_src = "\
// @contract.ct public(%len) secret(%io)
// @contract.ct public(%len, %io) secret()
fn ct_xor_smoke(buf.u8 %io, %len: i64) -> i64 {
  ret 0
}
";
        assert!(parse_ct_policy_header(dup_src).is_none());
        assert!(matches!(
            parse_ct_policy_header_strict(dup_src),
            Err(NobleGateError::CtPolicyMissing { .. })
        ));

        let vacuous_src = "\
// @contract.ct public(%len, %seed) secret()
fn ct_xor_smoke(buf.u8 %io, %len: i64, %seed: i64) -> i64 {
  ret 0
}
";
        let vacuous_spec =
            parse_ct_policy_header(vacuous_src).expect("single header parses syntactically");
        assert!(vacuous_spec.secret_params.is_empty());
        assert!(matches!(
            verify_ct_policy_covers_secrets(Some(&vacuous_spec), &[]),
            Err(NobleGateError::CtPolicyMissing { .. })
        ));

        let port = StubNobleGatePort::new();
        let req_no_named_secrets = NssaGateOptions {
            expected_fn: Some(SMOKE_VALID_CT_NSSA_FN),
            require_ct_policy: true,
            required_secrets: &[],
            expected_pre_directives: None,
            lower_mode: LowerMode::StoreWorld,
        };
        assert!(matches!(
            verify_nssa_with_port(&port, dup_src, &req_no_named_secrets),
            Err(NobleGateError::CtPolicyMissing { .. })
        ));
        assert!(matches!(
            verify_nssa_with_port(&port, vacuous_src, &req_no_named_secrets),
            Err(NobleGateError::CtPolicyMissing { .. })
        ));
    }
}

//! Pure-Rust Parity Arena & Shift-Left `DEV_HOLD` Governance Gate (Functional Core / Imperative Shell).
//!
//! Direct pure-Rust port of the statistical testing, single-use lockbox custody, wave scoreboard
//! promotion gates, and shift-left `DEV_HOLD` stratified split + fast-fail preflight gate from
//! `tools/nemotron-rsi/parity_arena_gen.py` and `tools/nemotron-rsi/dev_hold_gate.py`:
//!
//! - [`exact_onesided_mcnemar_p`]: Overflow-free exact one-sided paired McNemar binomial tail test
//!   via log-gamma / log-sum-exp summation (`1/1024` for `(10, 0)`, `1.0` for `(0, 0)` and `(0, 5)`).
//! - [`LockboxState`], [`LockboxStore`], [`InMemoryLockboxStore`] & [`check_and_consume_lockbox`]:
//!   Pure fail-closed single-use `LOCKBOX_ARENA` guard behind an explicit storage port
//!   (`ParityGateError::LockboxReplayRefused` on second replay).
//! - [`evaluate_wave_parity_gate`]: Typed [`WaveVerdict`] gate enforcing McNemar `p < 0.025` vs
//!   parent and placebo (`net_gain > 0`), pooled (`<= 5%`) and per-domain (`<= 1/12`) truncation caps,
//!   `HELD_OUT_RETENTION_24` and `v58_anchors_16` zero net regression, Wave-0 rule-kill (`> 25%` ->
//!   `VoidRuleSolvable`), and zero-tool Neon receipt `pool_sha256` binding (`ParityGateError::PoolShaMismatch`).
//! - [`split_dev_pool_stratified`] & [`evaluate_dev_hold_gate`]: Deterministic order-invariant
//!   stratified `DEV_*` split with `0%` overlap proof (`task_id`, `normalized_prompt_sha256`,
//!   `symbol_name`), SHA-256 manifest sealing, non-`DEV_` pool refusal
//!   (`ParityGateError::NonDevPoolForbidden`), and typed [`DevHoldDecision`] fast-fail gating.

use crate::stats::lgamma;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::LN_2;
use std::fmt::{self, Write as _};
use std::sync::Mutex;
use thiserror::Error;

/// Canonical schema identifier for Parity Arena wave scoreboards.
pub const SCHEMA_WAVE_SCOREBOARD: &str = "rsi-lab.parity-arena.wave-scoreboard.v1";
/// Canonical schema identifier for `DEV_HOLD` split manifests.
pub const SCHEMA_DEV_HOLD_SPLIT: &str = "rsi-lab.dev-hold.split-manifest.v1";
/// Canonical schema identifier for `DEV_HOLD` fast-fail gate receipts.
pub const SCHEMA_DEV_HOLD_GATE: &str = "rsi-lab.dev-hold.gate-receipt.v1";

/// Default max output tokens for Parity Arena evaluations.
pub const DEFAULT_MAX_TOKENS: u64 = 2560;
/// Default pooled raw-token truncation cap (`5%`).
pub const DEFAULT_POOLED_TRUNC_CAP: f64 = 0.05;
/// Denominator for the per-domain raw-token truncation cap (`<= 1/12`).
pub const DEFAULT_PER_DOMAIN_TRUNC_DENOM: usize = 12;
/// Default one-sided McNemar significance level (`p < 0.025`).
pub const DEFAULT_MCNEMAR_ALPHA: f64 = 0.025;
/// Default Neon parity ratio target on `LOCKBOX_ARENA` (`>= 0.85`).
pub const DEFAULT_TARGET_PARITY: f64 = 0.85;
/// Default `DEV_HOLD` split holdout count per domain (`4/domain` -> `16` total).
pub const DEFAULT_HOLD_PER_DOMAIN: usize = 4;
/// Default deterministic seed for `DEV_HOLD` stratified splits.
pub const DEFAULT_SPLIT_SEED: u64 = 20_270_101;
/// Default minimum net gain (`cand_passed - b0_passed`) to proceed past `DEV_HOLD`.
pub const DEFAULT_MIN_NET_GAIN: i64 = 3;
/// Default minimum candidate passes on hard domains (`latest_noble_nssa_kernels`, `triton_blackwell_kernels`).
pub const DEFAULT_MIN_HARD_DOMAIN_PASSES: usize = 1;
/// Default maximum candidate raw-token truncation rate on `DEV_HOLD`.
pub const DEFAULT_MAX_TRUNC_RATE: f64 = 0.05;

const SPLIT_MANIFEST_SEAL_DOMAIN_V1: &[u8] = b"rsi-governance.parity-arena.dev-hold-split.v1\x00";
const GATE_RECEIPT_SEAL_DOMAIN_V1: &[u8] = b"rsi-governance.parity-arena.dev-hold-gate.v1\x00";
const TASKS_DIGEST_DOMAIN_V1: &[u8] = b"rsi-governance.parity-arena.dev-tasks.v1\x00";

// ---------------------------------------------------------------------------
// Typed Enums & Error Taxonomy
// ---------------------------------------------------------------------------

/// Exhaustive Parity Arena pool identifiers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum PoolId {
    #[serde(rename = "DEV_W1")]
    DevW1,
    #[serde(rename = "DEV_W2")]
    DevW2,
    #[serde(rename = "VAL_W0")]
    ValW0,
    #[serde(rename = "VAL_W1")]
    ValW1,
    #[serde(rename = "VAL_W1B")]
    ValW1b,
    #[serde(rename = "VAL_W2")]
    ValW2,
    #[serde(rename = "VAL_W3")]
    ValW3,
    #[serde(rename = "VAL_W4")]
    ValW4,
    #[serde(rename = "VAL_W5")]
    ValW5,
    #[serde(rename = "LOCKBOX_ARENA")]
    LockboxArena,
}

impl PoolId {
    /// Canonical uppercase string identifier for this pool.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DevW1 => "DEV_W1",
            Self::DevW2 => "DEV_W2",
            Self::ValW0 => "VAL_W0",
            Self::ValW1 => "VAL_W1",
            Self::ValW1b => "VAL_W1B",
            Self::ValW2 => "VAL_W2",
            Self::ValW3 => "VAL_W3",
            Self::ValW4 => "VAL_W4",
            Self::ValW5 => "VAL_W5",
            Self::LockboxArena => "LOCKBOX_ARENA",
        }
    }

    /// Returns `true` iff this pool is a `DEV_*` training/development pool.
    #[must_use]
    pub const fn is_dev(self) -> bool {
        match self {
            Self::DevW1 | Self::DevW2 => true,
            Self::ValW0
            | Self::ValW1
            | Self::ValW1b
            | Self::ValW2
            | Self::ValW3
            | Self::ValW4
            | Self::ValW5
            | Self::LockboxArena => false,
        }
    }

    /// Returns `true` iff this pool is the single-use `LOCKBOX_ARENA`.
    #[must_use]
    pub const fn is_lockbox(self) -> bool {
        match self {
            Self::LockboxArena => true,
            Self::DevW1
            | Self::DevW2
            | Self::ValW0
            | Self::ValW1
            | Self::ValW1b
            | Self::ValW2
            | Self::ValW3
            | Self::ValW4
            | Self::ValW5 => false,
        }
    }
}

/// Exhaustive Parity Arena benchmark domains (ordered alphabetically for canonical serialization).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArenaDomain {
    LatestNobleNssaKernels,
    MultifilePythonBugfix,
    SystemsAndMetaPolicy,
    TritonBlackwellKernels,
}

impl ArenaDomain {
    /// All four Parity Arena domains in canonical sorted order.
    pub const ALL: [Self; 4] = [
        Self::LatestNobleNssaKernels,
        Self::MultifilePythonBugfix,
        Self::SystemsAndMetaPolicy,
        Self::TritonBlackwellKernels,
    ];

    /// The two hard domains gated in `DEV_HOLD`.
    pub const HARD_DOMAINS: [Self; 2] = [Self::LatestNobleNssaKernels, Self::TritonBlackwellKernels];

    /// Canonical snake_case identifier for this domain.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LatestNobleNssaKernels => "latest_noble_nssa_kernels",
            Self::MultifilePythonBugfix => "multifile_python_bugfix",
            Self::SystemsAndMetaPolicy => "systems_and_meta_policy",
            Self::TritonBlackwellKernels => "triton_blackwell_kernels",
        }
    }

    /// Returns `true` iff this domain is one of the two hard `DEV_HOLD` domains.
    #[must_use]
    pub const fn is_hard_domain(self) -> bool {
        match self {
            Self::LatestNobleNssaKernels | Self::TritonBlackwellKernels => true,
            Self::MultifilePythonBugfix | Self::SystemsAndMetaPolicy => false,
        }
    }
}

/// Exhaustive promotion verdict for a Parity Arena wave.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum WaveVerdict {
    Promote,
    Hold,
    #[serde(rename = "WAVE0_CALIBRATED")]
    Wave0Calibrated,
    NemotronParityConfirmed,
    VoidRuleSolvable,
}

impl WaveVerdict {
    /// Canonical `SCREAMING_SNAKE_CASE` verdict string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Promote => "PROMOTE",
            Self::Hold => "HOLD",
            Self::Wave0Calibrated => "WAVE0_CALIBRATED",
            Self::NemotronParityConfirmed => "NEMOTRON_PARITY_CONFIRMED",
            Self::VoidRuleSolvable => "VOID_RULE_SOLVABLE",
        }
    }

    /// Returns `true` iff this verdict authorizes promotion.
    #[must_use]
    pub const fn is_promoted(self) -> bool {
        match self {
            Self::Promote | Self::NemotronParityConfirmed => true,
            Self::Hold | Self::Wave0Calibrated | Self::VoidRuleSolvable => false,
        }
    }
}

/// Typed gate failure codes emitted by [`evaluate_wave_parity_gate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WaveGateFailure {
    #[serde(rename = "E_TRUNCATION_CAP_EXCEEDED")]
    TruncationCapExceeded,
    #[serde(rename = "E_RETENTION_REGRESSION")]
    RetentionRegression,
    #[serde(rename = "E_ANCHOR_REGRESSION")]
    AnchorRegression,
    #[serde(rename = "E_VOID_RULE_SOLVABLE")]
    VoidRuleSolvable,
    #[serde(rename = "E_DIFFICULTY_BAND_OUT_OF_RANGE")]
    DifficultyBandOutOfRange,
    #[serde(rename = "E_NEON_BASELINE_TOO_LOW")]
    NeonBaselineTooLow,
    #[serde(rename = "E_NO_SIGNIFICANT_GAIN_VS_PARENT")]
    NoSignificantGainVsParent,
    #[serde(rename = "E_FAILED_PLACEBO_CONTROL")]
    FailedPlaceboControl,
    #[serde(rename = "E_PARITY_TARGET_UNMET")]
    ParityTargetUnmet,
    #[serde(rename = "E_NET_GAIN_BELOW_15PP")]
    NetGainBelow15pp,
}

impl WaveGateFailure {
    /// Exact error code string matching `parity_arena_gen.py`.
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::TruncationCapExceeded => "E_TRUNCATION_CAP_EXCEEDED",
            Self::RetentionRegression => "E_RETENTION_REGRESSION",
            Self::AnchorRegression => "E_ANCHOR_REGRESSION",
            Self::VoidRuleSolvable => "E_VOID_RULE_SOLVABLE",
            Self::DifficultyBandOutOfRange => "E_DIFFICULTY_BAND_OUT_OF_RANGE",
            Self::NeonBaselineTooLow => "E_NEON_BASELINE_TOO_LOW",
            Self::NoSignificantGainVsParent => "E_NO_SIGNIFICANT_GAIN_VS_PARENT",
            Self::FailedPlaceboControl => "E_FAILED_PLACEBO_CONTROL",
            Self::ParityTargetUnmet => "E_PARITY_TARGET_UNMET",
            Self::NetGainBelow15pp => "E_NET_GAIN_BELOW_15PP",
        }
    }
}

/// Exhaustive decision enum for the shift-left `DEV_HOLD` fast-fail gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum DevHoldDecision {
    ProceedToPlaceboAndVal,
    FastFailNoLearning,
}

impl DevHoldDecision {
    /// Canonical `SCREAMING_SNAKE_CASE` decision label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ProceedToPlaceboAndVal => "PROCEED_TO_PLACEBO_AND_VAL",
            Self::FastFailNoLearning => "FAST_FAIL_NO_LEARNING",
        }
    }

    /// Returns `true` iff the gate authorizes proceeding to placebo training and `VAL`.
    #[must_use]
    pub const fn proceed(self) -> bool {
        match self {
            Self::ProceedToPlaceboAndVal => true,
            Self::FastFailNoLearning => false,
        }
    }
}

/// Typed reasons a candidate fails the `DEV_HOLD` preflight gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum DevHoldFailureReason {
    NetGainBelowMin,
    HardDomainPassesBelowMin,
    CandTruncationAboveMax,
}

impl DevHoldFailureReason {
    /// Canonical `SCREAMING_SNAKE_CASE` failure reason string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NetGainBelowMin => "NET_GAIN_BELOW_MIN",
            Self::HardDomainPassesBelowMin => "HARD_DOMAIN_PASSES_BELOW_MIN",
            Self::CandTruncationAboveMax => "CAND_TRUNCATION_ABOVE_MAX",
        }
    }
}

/// Fail-closed typed errors for Parity Arena gating, lockbox custody, and `DEV_HOLD` splitting.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ParityGateError {
    #[error("E_LOCKBOX_REPLAY_REFUSED: single-use {pool_id} already consumed at `{state_path}`: {detail}")]
    LockboxReplayRefused {
        pool_id: String,
        state_path: String,
        detail: String,
    },

    #[error("E_NEON_RECEIPT_POOL_MISMATCH: expected pool_sha256 `{expected}`, got `{actual}`")]
    PoolShaMismatch { expected: String, actual: String },

    #[error("E_DEV_HOLD_NON_DEV_FORBIDDEN: refusing non-DEV pool_id `{pool_id}` in {context}; pool_id must start with 'DEV_'")]
    NonDevPoolForbidden { pool_id: String, context: String },

    #[error("E_EMPTY_EVAL_RESULTS: no evaluation results supplied in {context}")]
    EmptyEvalResults { context: String },

    #[error("E_DEV_HOLD_EMPTY_POOL: cannot split empty DEV pool in {context}")]
    EmptyPool { context: String },

    #[error("E_DEV_HOLD_INVALID_SPLIT_CONFIG: {detail}")]
    InvalidSplitConfig { detail: String },

    #[error("E_DEV_HOLD_OVERLAP_DETECTED: {detail} (task_id={task_id_overlaps}, normalized_prompt_sha256={prompt_hash_overlaps}, symbol_name={symbol_overlaps})")]
    OverlapDetected {
        task_id_overlaps: usize,
        prompt_hash_overlaps: usize,
        symbol_overlaps: usize,
        detail: String,
    },

    #[error("E_DEV_HOLD_TASK_MISMATCH: {detail}")]
    TaskMismatch { detail: String },

    #[error("E_DEV_HOLD_INVALID_PARAM: invalid parameter `{field}`: {detail}")]
    InvalidParameter { field: String, detail: String },

    #[error("E_LOCKBOX_IO_ERROR: failed to persist lockbox state at `{path}`: {detail}")]
    LockboxIoError { path: String, detail: String },

    #[error("E_LOCKBOX_STORE_REQUIRED: single-use {pool_id} requires a LockboxStore to enforce single-use custody")]
    LockboxStoreRequired { pool_id: String },
}

impl ParityGateError {
    /// Machine-readable fail-closed error code.
    #[must_use]
    pub const fn error_code(&self) -> &'static str {
        match self {
            Self::LockboxReplayRefused { .. } => "E_LOCKBOX_REPLAY_REFUSED",
            Self::PoolShaMismatch { .. } => "E_NEON_RECEIPT_POOL_MISMATCH",
            Self::NonDevPoolForbidden { .. } => "E_DEV_HOLD_NON_DEV_FORBIDDEN",
            Self::EmptyEvalResults { .. } => "E_EMPTY_EVAL_RESULTS",
            Self::EmptyPool { .. } => "E_DEV_HOLD_EMPTY_POOL",
            Self::InvalidSplitConfig { .. } => "E_DEV_HOLD_INVALID_SPLIT_CONFIG",
            Self::OverlapDetected { .. } => "E_DEV_HOLD_OVERLAP_DETECTED",
            Self::TaskMismatch { .. } => "E_DEV_HOLD_TASK_MISMATCH",
            Self::InvalidParameter { .. } => "E_DEV_HOLD_INVALID_PARAM",
            Self::LockboxIoError { .. } => "E_LOCKBOX_IO_ERROR",
            Self::LockboxStoreRequired { .. } => "E_LOCKBOX_STORE_REQUIRED",
        }
    }
}

// ---------------------------------------------------------------------------
// Deterministic Hash, Normalization & Raw-Token Truncation Helpers
// ---------------------------------------------------------------------------

fn sha256_hex_from_hasher(hasher: Sha256) -> String {
    let digest = hasher.finalize();
    let mut out = String::with_capacity(64);
    for byte in digest {
        let _ = write!(&mut out, "{byte:02x}");
    }
    out
}

fn sha256_hex_bytes(data: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(data);
    sha256_hex_from_hasher(hasher)
}

fn push_framed(hasher: &mut Sha256, bytes: &[u8]) {
    let len = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
    hasher.update(len.to_le_bytes());
    hasher.update(bytes);
}

fn push_u64(hasher: &mut Sha256, value: u64) {
    hasher.update(value.to_le_bytes());
}

fn push_i64(hasher: &mut Sha256, value: i64) {
    hasher.update(value.to_le_bytes());
}

fn push_usize(hasher: &mut Sha256, value: usize) {
    let v = u64::try_from(value).unwrap_or(u64::MAX);
    hasher.update(v.to_le_bytes());
}

fn push_bool(hasher: &mut Sha256, value: bool) {
    hasher.update([u8::from(value)]);
}

fn push_f64(hasher: &mut Sha256, value: f64) {
    let canonical = if value == 0.0 { 0.0_f64 } else { value };
    hasher.update(canonical.to_bits().to_le_bytes());
}

/// Normalize prompt whitespace and case, returning its canonical 64-char SHA-256 hex digest.
///
/// Matches `parity_arena_gen.normalize_prompt_hash` and `dev_hold_gate._normalize_prompt_hash`.
#[must_use]
pub fn normalize_prompt_hash(prompt: &str) -> String {
    let lower = prompt.trim().to_lowercase();
    let mut normalized = String::with_capacity(lower.len());
    for (idx, token) in lower.split_whitespace().enumerate() {
        if idx > 0 {
            normalized.push(' ');
        }
        normalized.push_str(token);
    }
    sha256_hex_bytes(normalized.as_bytes())
}

/// Raw-token truncation check per `AGENTS.md §6(2)(b)`: returns `true` iff `finish_reason`
/// is `"length"` (case-insensitive) or `max_tokens > 0 && completion_tokens >= max_tokens`.
#[must_use]
pub fn is_raw_token_truncated(
    completion_tokens: u64,
    max_tokens: u64,
    finish_reason: Option<&str>,
) -> bool {
    if let Some(reason) = finish_reason
        && reason.trim().eq_ignore_ascii_case("length")
    {
        return true;
    }
    max_tokens > 0 && completion_tokens >= max_tokens
}

// ---------------------------------------------------------------------------
// 1. Exact One-Sided Paired McNemar Test (Log-Gamma / Log-Sum-Exp, Overflow-Free)
// ---------------------------------------------------------------------------

/// Compute `ln(C(n, k) * 2^-n)` via Lanczos `lgamma`, without any floating-point overflow.
#[inline]
fn log_binom_half_pmf(n: u128, k: u128) -> f64 {
    let n_f = n as f64;
    let k_f = k as f64;
    let rem_f = (n - k) as f64;
    lgamma(n_f + 1.0) - lgamma(k_f + 1.0) - lgamma(rem_f + 1.0) - n_f * LN_2
}

/// Compute upper tail `P(X >= start | X ~ Bin(n, 0.5))` where `start > n / 2`.
///
/// Because `start > n / 2`, `log_binom_half_pmf(n, k)` is strictly monotonically decreasing
/// in `k` over `start..=n`, so `max_log = log_binom_half_pmf(n, start)` is exact and terms
/// more than `45.0` log-units below `max_log` (`exp(-45) < 3e-20`) are strictly below `f64`
/// machine epsilon and can terminate the sum safely.
fn upper_tail_strict_half(n: u128, start: u128) -> f64 {
    if start > n {
        return 0.0;
    }
    let max_log = log_binom_half_pmf(n, start);
    if !max_log.is_finite() {
        return 0.0;
    }
    let mut sum_scaled = 1.0_f64; // k == start contributes exp(0) == 1.0
    let mut k = start.saturating_add(1);
    while k <= n {
        let diff = log_binom_half_pmf(n, k) - max_log;
        if diff < -45.0 {
            break;
        }
        sum_scaled += diff.exp();
        k = k.saturating_add(1);
    }
    let log_total = max_log + sum_scaled.ln();
    if log_total < -745.0 {
        0.0
    } else {
        log_total.exp().clamp(0.0, 1.0)
    }
}

/// Exact one-sided paired McNemar binomial tail probability
/// `P(X >= wins | X ~ Binomial(wins + losses, 0.5))`.
///
/// Uses Lanczos log-gamma + monotone log-sum-exp tail summation so it never overflows
/// for arbitrarily large `(wins, losses)` while matching `1.0 / 1024.0` for `(10, 0)` and
/// `1.0` for `(0, 0)` and `(0, 5)`.
#[must_use]
pub fn exact_onesided_mcnemar_p(wins: u64, losses: u64) -> f64 {
    if wins == 0 {
        return 1.0;
    }
    let n = u128::from(wins) + u128::from(losses);
    let w = u128::from(wins);
    if w > n / 2 {
        upper_tail_strict_half(n, w)
    } else {
        // Symmetry of Bin(n, 0.5): P(X >= w) = 1 - P(X <= w - 1) = 1 - P(Y >= n - w + 1),
        // and w <= n / 2 implies n - w + 1 > n / 2, avoiding catastrophic cancellation
        // because the subtracted lower tail is strictly <= 0.5.
        let sym_start = n - w + 1;
        let lower_tail = upper_tail_strict_half(n, sym_start);
        (1.0 - lower_tail).clamp(0.0, 1.0)
    }
}

// ---------------------------------------------------------------------------
// 2. Single-Use Lockbox Guard (`LockboxState`, `LockboxStore`, `check_and_consume_lockbox`)
// ---------------------------------------------------------------------------

/// Atomic consumption record for single-use `LOCKBOX_ARENA` custody.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LockboxState {
    pub consumed: bool,
    pub pool_id: PoolId,
    pub pool_sha256: String,
    pub consumed_at_unix: i64,
    pub verdict: WaveVerdict,
}

impl LockboxState {
    /// Fail-closed check asserting an in-memory `LockboxState` has not yet been consumed.
    #[must_use = "handle lockbox replay refusal errors"]
    pub fn verify_unconsumed(&self) -> Result<(), ParityGateError> {
        if self.consumed {
            return Err(ParityGateError::LockboxReplayRefused {
                pool_id: self.pool_id.as_str().to_owned(),
                state_path: "in-memory-lockbox-state".to_owned(),
                detail: format!(
                    "lockbox already consumed at unix={} (verdict={})",
                    self.consumed_at_unix,
                    self.verdict.as_str()
                ),
            });
        }
        Ok(())
    }
}

/// Explicit hexagonal storage port for single-use `LOCKBOX_ARENA` persistence.
///
/// Imperative shells (e.g. CLI / runner adapters) implement atomic on-disk `O_CREAT | O_EXCL`
/// or `hard_link` persistence behind this port, keeping `rsi-governance` pure Functional Core.
pub trait LockboxStore {
    /// Read any prior lockbox consumption state (`Ok(None)` when unconsumed).
    #[must_use = "handle lockbox store read errors"]
    fn read_lockbox(&self) -> Result<Option<LockboxState>, ParityGateError>;

    /// Exclusively persist `state` iff no prior consumption record exists.
    ///
    /// Implementations MUST fail closed with [`ParityGateError::LockboxReplayRefused`] if
    /// the lockbox has already been consumed.
    #[must_use = "handle lockbox replay refusal or store errors"]
    fn write_lockbox_exclusive(&self, state: &LockboxState) -> Result<(), ParityGateError>;
}

/// Pure, deterministic in-memory [`LockboxStore`] for unit tests and simulations.
#[derive(Debug, Default)]
pub struct InMemoryLockboxStore {
    state: Mutex<Option<LockboxState>>,
}

impl InMemoryLockboxStore {
    /// Construct an unconsumed in-memory lockbox store.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            state: Mutex::new(None),
        }
    }

    /// Construct an in-memory lockbox store pre-populated with a prior state.
    #[must_use]
    pub const fn with_initial(state: LockboxState) -> Self {
        Self {
            state: Mutex::new(Some(state)),
        }
    }
}

impl LockboxStore for InMemoryLockboxStore {
    fn read_lockbox(&self) -> Result<Option<LockboxState>, ParityGateError> {
        let guard = self
            .state
            .lock()
            .map_err(|_| ParityGateError::LockboxIoError {
                path: "in-memory-lockbox-store".to_owned(),
                detail: "lockbox store mutex poisoned".to_owned(),
            })?;
        Ok(guard.clone())
    }

    fn write_lockbox_exclusive(&self, state: &LockboxState) -> Result<(), ParityGateError> {
        let mut guard = self
            .state
            .lock()
            .map_err(|_| ParityGateError::LockboxIoError {
                path: "in-memory-lockbox-store".to_owned(),
                detail: "lockbox store mutex poisoned".to_owned(),
            })?;
        if let Some(prev) = guard.as_ref() {
            return Err(ParityGateError::LockboxReplayRefused {
                pool_id: state.pool_id.as_str().to_owned(),
                state_path: "in-memory-lockbox-store".to_owned(),
                detail: format!(
                    "prior consumption recorded at unix={} (pool_sha256={}, verdict={})",
                    prev.consumed_at_unix,
                    prev.pool_sha256,
                    prev.verdict.as_str()
                ),
            });
        }
        *guard = Some(state.clone());
        Ok(())
    }
}

/// Fail-closed preflight check asserting the single-use `LOCKBOX_ARENA` has not been consumed.
#[must_use = "handle lockbox replay refusal errors"]
pub fn check_lockbox_unconsumed(
    store: &dyn LockboxStore,
    pool_id: PoolId,
) -> Result<(), ParityGateError> {
    if !pool_id.is_lockbox() {
        return Ok(());
    }
    if let Some(prev) = store.read_lockbox()? {
        return Err(ParityGateError::LockboxReplayRefused {
            pool_id: pool_id.as_str().to_owned(),
            state_path: "lockbox-store".to_owned(),
            detail: format!(
                "prior consumption recorded at unix={} (pool_sha256={}, verdict={})",
                prev.consumed_at_unix,
                prev.pool_sha256,
                prev.verdict.as_str()
            ),
        });
    }
    Ok(())
}

/// Check and exclusively consume the single-use `LOCKBOX_ARENA` state via [`LockboxStore`].
///
/// Fails closed with [`ParityGateError::LockboxReplayRefused`] on any second replay.
#[must_use = "handle lockbox replay refusal or store errors"]
pub fn check_and_consume_lockbox(
    store: &dyn LockboxStore,
    pool_id: PoolId,
    pool_sha256: &str,
    verdict: WaveVerdict,
    consumed_at_unix: i64,
) -> Result<LockboxState, ParityGateError> {
    if !pool_id.is_lockbox() {
        return Err(ParityGateError::InvalidParameter {
            field: "pool_id".to_owned(),
            detail: format!(
                "check_and_consume_lockbox requires LOCKBOX_ARENA, got `{}`",
                pool_id.as_str()
            ),
        });
    }
    if pool_sha256.trim().is_empty() {
        return Err(ParityGateError::InvalidParameter {
            field: "pool_sha256".to_owned(),
            detail: "pool_sha256 must be non-empty".to_owned(),
        });
    }

    check_lockbox_unconsumed(store, pool_id)?;

    let state = LockboxState {
        consumed: true,
        pool_id,
        pool_sha256: pool_sha256.to_owned(),
        consumed_at_unix,
        verdict,
    };

    store.write_lockbox_exclusive(&state)?;
    Ok(state)
}

// ---------------------------------------------------------------------------
// 3. Wave Parity Scoreboard Gate (`evaluate_wave_parity_gate`)
// ---------------------------------------------------------------------------

/// Per-task verification result shared by wave scoring and `DEV_HOLD` gating.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskEvalResult {
    pub domain: ArenaDomain,
    pub passed: bool,
    #[serde(default)]
    pub truncated: bool,
}

/// Zero-tool Neon reference receipt bound to a specific `pool_sha256`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NeonReceipt {
    pub pool_sha256: String,
    pub per_task: BTreeMap<String, TaskEvalResult>,
}

/// Summary receipt for `HELD_OUT_RETENTION_24`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Retention24Receipt {
    pub passed: usize,
    #[serde(default)]
    pub truncated_count: usize,
    #[serde(default)]
    pub per_id_ok: BTreeMap<String, bool>,
}

/// Summary receipt for `v58_anchors_16`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct V58Anchors16Receipt {
    pub passed: usize,
}

/// Complete input bundle for [`evaluate_wave_parity_gate`].
#[derive(Clone)]
pub struct WaveParityGateInput<'a> {
    pub pool_id: PoolId,
    pub pool_sha256: &'a str,
    pub wave: u32,
    pub candidate_results: &'a BTreeMap<String, TaskEvalResult>,
    pub parent_results: Option<&'a BTreeMap<String, TaskEvalResult>>,
    pub placebo_results: Option<&'a BTreeMap<String, TaskEvalResult>>,
    pub neon_receipt: &'a NeonReceipt,
    pub rule_results: Option<&'a BTreeMap<String, TaskEvalResult>>,
    pub candidate_retention: Option<&'a Retention24Receipt>,
    pub parent_retention: Option<&'a Retention24Receipt>,
    pub candidate_anchors: Option<&'a V58Anchors16Receipt>,
    pub parent_anchors: Option<&'a V58Anchors16Receipt>,
    pub target_parity: f64,
    pub alpha: f64,
    pub lockbox_store: Option<&'a dyn LockboxStore>,
    /// Explicit Unix timestamp injected from the imperative shell for deterministic lockbox recording.
    pub now_unix: Option<i64>,
}

impl fmt::Debug for WaveParityGateInput<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WaveParityGateInput")
            .field("pool_id", &self.pool_id)
            .field("pool_sha256", &self.pool_sha256)
            .field("wave", &self.wave)
            .field("candidate_results_len", &self.candidate_results.len())
            .field("has_parent_results", &self.parent_results.is_some())
            .field("has_placebo_results", &self.placebo_results.is_some())
            .field("neon_pool_sha256", &self.neon_receipt.pool_sha256)
            .field("has_rule_results", &self.rule_results.is_some())
            .field("target_parity", &self.target_parity)
            .field("alpha", &self.alpha)
            .field("has_lockbox_store", &self.lockbox_store.is_some())
            .field("now_unix", &self.now_unix)
            .finish()
    }
}

/// Per-domain pass and truncation statistics in a wave scoreboard.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DomainParityStats {
    pub n_tasks: usize,
    pub candidate_passed: usize,
    pub candidate_rate: f64,
    pub neon_passed: usize,
    pub neon_rate: f64,
    pub truncated_count: usize,
}

/// Paired McNemar comparison against a parent or placebo comparator arm.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PairedComparisonStats {
    pub comparator_passed: usize,
    pub comparator_rate: f64,
    pub wins: u64,
    pub losses: u64,
    pub net_gain: i64,
    pub mcnemar_p_onesided: f64,
    pub significant: bool,
}

/// Wave-0 difficulty-band & rule-kill calibration summary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DifficultyBandReport {
    pub rule_kill_rate: Option<f64>,
    pub b0_solve_rate: f64,
    pub neon_solve_rate: f64,
    pub passed: bool,
}

/// Paired `HELD_OUT_RETENTION_24` comparison between candidate and parent.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Retention24Comparison {
    pub candidate_passed: usize,
    pub parent_passed: usize,
    pub paired_losses: usize,
    pub truncated_count: usize,
    pub ok: bool,
}

/// `v58_anchors_16` comparison between candidate and parent.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Anchors16Comparison {
    pub candidate_passed: usize,
    pub parent_passed: usize,
    pub ok: bool,
}

/// Combined retention & anchor zero-net-regression report.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct RetentionReport {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub held_out_retention_24: Option<Retention24Comparison>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub v58_anchors_16: Option<Anchors16Comparison>,
}

/// Complete Parity Arena wave scoreboard and typed promotion verdict.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WaveParityScoreboard {
    pub schema: String,
    pub pool_id: PoolId,
    pub pool_sha256: String,
    pub wave: u32,
    pub n_tasks: usize,
    pub candidate_passed: usize,
    pub candidate_solve_rate: f64,
    pub neon_passed: usize,
    pub neon_solve_rate: f64,
    pub parity_ratio: f64,
    pub target_parity: f64,
    pub truncated_count: usize,
    pub truncation_rate: f64,
    pub per_domain_trunc_exceeded: Vec<ArenaDomain>,
    pub per_domain: BTreeMap<ArenaDomain, DomainParityStats>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vs_parent: Option<PairedComparisonStats>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vs_placebo: Option<PairedComparisonStats>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub difficulty_band: Option<DifficultyBandReport>,
    pub retention: RetentionReport,
    pub failed_gates: Vec<WaveGateFailure>,
    pub promote: bool,
    pub verdict: WaveVerdict,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lockbox_state: Option<LockboxState>,
}

fn validate_matching_task_set(
    reference: &BTreeMap<String, TaskEvalResult>,
    other: &BTreeMap<String, TaskEvalResult>,
    arm_label: &str,
) -> Result<(), ParityGateError> {
    if reference.len() != other.len() {
        return Err(ParityGateError::TaskMismatch {
            detail: format!(
                "{arm_label} task count ({}) != candidate task count ({})",
                other.len(),
                reference.len()
            ),
        });
    }
    for (tid, ref_res) in reference {
        let Some(other_res) = other.get(tid) else {
            return Err(ParityGateError::TaskMismatch {
                detail: format!("task_id `{tid}` missing in {arm_label} results"),
            });
        };
        if ref_res.domain != other_res.domain {
            return Err(ParityGateError::TaskMismatch {
                detail: format!(
                    "domain mismatch for task_id `{tid}`: candidate={} != {arm_label}={}",
                    ref_res.domain.as_str(),
                    other_res.domain.as_str()
                ),
            });
        }
    }
    Ok(())
}

fn compute_paired_stats(
    candidate: &BTreeMap<String, TaskEvalResult>,
    comparator: &BTreeMap<String, TaskEvalResult>,
    alpha: f64,
) -> PairedComparisonStats {
    let n_total = candidate.len();
    let mut wins: u64 = 0;
    let mut losses: u64 = 0;
    let mut comparator_passed: usize = 0;

    for (tid, cand_res) in candidate {
        let comp_ok = comparator.get(tid).is_some_and(|r| r.passed);
        if comp_ok {
            comparator_passed = comparator_passed.saturating_add(1);
        }
        if cand_res.passed && !comp_ok {
            wins = wins.saturating_add(1);
        } else if comp_ok && !cand_res.passed {
            losses = losses.saturating_add(1);
        }
    }

    let p_val = exact_onesided_mcnemar_p(wins, losses);
    let net_gain = i128::from(wins) - i128::from(losses);
    let net_gain_i64 = i64::try_from(net_gain)
        .unwrap_or(if net_gain > 0 { i64::MAX } else { i64::MIN });
    let comparator_rate = if n_total > 0 {
        comparator_passed as f64 / n_total as f64
    } else {
        0.0
    };

    PairedComparisonStats {
        comparator_passed,
        comparator_rate,
        wins,
        losses,
        net_gain: net_gain_i64,
        mcnemar_p_onesided: p_val,
        significant: wins > losses && p_val < alpha,
    }
}

struct AggregatedWaveCounts {
    n_total: usize,
    cand_passed: usize,
    cand_trunc: usize,
    neon_passed: usize,
    cand_rate: f64,
    neon_rate: f64,
    trunc_rate: f64,
    parity_ratio: f64,
    per_domain: BTreeMap<ArenaDomain, DomainParityStats>,
    per_domain_trunc_exceeded: Vec<ArenaDomain>,
}

fn validate_neon_task_coverage(
    candidate: &BTreeMap<String, TaskEvalResult>,
    neon_per_task: &BTreeMap<String, TaskEvalResult>,
) -> Result<(), ParityGateError> {
    for (tid, cand_res) in candidate {
        let Some(neon_res) = neon_per_task.get(tid) else {
            return Err(ParityGateError::TaskMismatch {
                detail: format!("task_id `{tid}` missing in neon_receipt.per_task"),
            });
        };
        if cand_res.domain != neon_res.domain {
            return Err(ParityGateError::TaskMismatch {
                detail: format!(
                    "domain mismatch for task_id `{tid}`: candidate={} != neon_receipt={}",
                    cand_res.domain.as_str(),
                    neon_res.domain.as_str()
                ),
            });
        }
    }
    Ok(())
}

fn validate_wave_gate_inputs(input: &WaveParityGateInput<'_>) -> Result<usize, ParityGateError> {
    match (input.pool_id.is_lockbox(), input.lockbox_store) {
        (true, Some(store)) => check_lockbox_unconsumed(store, input.pool_id)?,
        (true, None) => {
            return Err(ParityGateError::LockboxStoreRequired {
                pool_id: input.pool_id.as_str().to_owned(),
            });
        }
        (false, Some(store)) => check_lockbox_unconsumed(store, input.pool_id)?,
        (false, None) => {}
    }
    if !input.alpha.is_finite() || !(0.0 < input.alpha && input.alpha <= 1.0) {
        return Err(ParityGateError::InvalidParameter {
            field: "alpha".to_owned(),
            detail: format!("alpha must be finite and in (0.0, 1.0], got {}", input.alpha),
        });
    }
    if !input.target_parity.is_finite() || input.target_parity < 0.0 {
        return Err(ParityGateError::InvalidParameter {
            field: "target_parity".to_owned(),
            detail: format!(
                "target_parity must be finite and >= 0.0, got {}",
                input.target_parity
            ),
        });
    }
    if input.pool_sha256.trim().is_empty() || input.neon_receipt.pool_sha256 != input.pool_sha256 {
        return Err(ParityGateError::PoolShaMismatch {
            expected: input.pool_sha256.to_owned(),
            actual: input.neon_receipt.pool_sha256.clone(),
        });
    }
    let n_total = input.candidate_results.len();
    if n_total == 0 {
        return Err(ParityGateError::EmptyEvalResults {
            context: "evaluate_wave_parity_gate".to_owned(),
        });
    }
    validate_neon_task_coverage(input.candidate_results, &input.neon_receipt.per_task)?;
    if let Some(parent) = input.parent_results {
        validate_matching_task_set(input.candidate_results, parent, "parent")?;
    }
    if let Some(placebo) = input.placebo_results {
        validate_matching_task_set(input.candidate_results, placebo, "placebo")?;
    }
    if let Some(rule) = input.rule_results {
        validate_matching_task_set(input.candidate_results, rule, "rule")?;
    }
    Ok(n_total)
}

fn aggregate_wave_counts(
    candidate_results: &BTreeMap<String, TaskEvalResult>,
    neon_receipt: &NeonReceipt,
    n_total: usize,
) -> AggregatedWaveCounts {
    let mut cand_passed: usize = 0;
    let mut cand_trunc: usize = 0;
    let mut neon_passed: usize = 0;
    let mut dom_counts: BTreeMap<ArenaDomain, (usize, usize, usize, usize)> = ArenaDomain::ALL
        .into_iter()
        .map(|dom| (dom, (0, 0, 0, 0)))
        .collect();

    for (tid, res) in candidate_results {
        let neon_ok = neon_receipt.per_task.get(tid).is_some_and(|r| r.passed);
        cand_passed = cand_passed.saturating_add(usize::from(res.passed));
        cand_trunc = cand_trunc.saturating_add(usize::from(res.truncated));
        neon_passed = neon_passed.saturating_add(usize::from(neon_ok));
        if let Some(entry) = dom_counts.get_mut(&res.domain) {
            entry.0 = entry.0.saturating_add(1);
            entry.1 = entry.1.saturating_add(usize::from(res.passed));
            entry.2 = entry.2.saturating_add(usize::from(res.truncated));
            entry.3 = entry.3.saturating_add(usize::from(neon_ok));
        }
    }

    let mut per_domain: BTreeMap<ArenaDomain, DomainParityStats> = BTreeMap::new();
    let mut per_domain_trunc_exceeded: Vec<ArenaDomain> = Vec::new();
    for dom in ArenaDomain::ALL {
        let (d_n, d_pass, d_trunc, d_neon) = dom_counts.get(&dom).copied().unwrap_or((0, 0, 0, 0));
        per_domain.insert(
            dom,
            DomainParityStats {
                n_tasks: d_n,
                candidate_passed: d_pass,
                candidate_rate: if d_n > 0 { d_pass as f64 / d_n as f64 } else { 0.0 },
                neon_passed: d_neon,
                neon_rate: if d_n > 0 { d_neon as f64 / d_n as f64 } else { 0.0 },
                truncated_count: d_trunc,
            },
        );
        // Exact per-domain cap: d_trunc / d_n <= 1 / 12  <=>  d_trunc * 12 <= d_n
        if d_trunc.saturating_mul(DEFAULT_PER_DOMAIN_TRUNC_DENOM) > d_n {
            per_domain_trunc_exceeded.push(dom);
        }
    }

    AggregatedWaveCounts {
        n_total,
        cand_passed,
        cand_trunc,
        neon_passed,
        cand_rate: cand_passed as f64 / n_total as f64,
        neon_rate: neon_passed as f64 / n_total as f64,
        trunc_rate: cand_trunc as f64 / n_total as f64,
        parity_ratio: if neon_passed > 0 {
            cand_passed as f64 / neon_passed as f64
        } else {
            0.0
        },
        per_domain,
        per_domain_trunc_exceeded,
    }
}

fn evaluate_retention_gates(
    input: &WaveParityGateInput<'_>,
    failed_gates: &mut Vec<WaveGateFailure>,
) -> RetentionReport {
    let mut retention = RetentionReport::default();
    if let (Some(cand_ret), Some(parent_ret)) = (input.candidate_retention, input.parent_retention) {
        let paired_losses = parent_ret
            .per_id_ok
            .iter()
            .filter(|(task_id, parent_ok)| {
                **parent_ok && !cand_ret.per_id_ok.get(*task_id).copied().unwrap_or(false)
            })
            .count();
        let ret_ok = cand_ret.passed >= parent_ret.passed
            && paired_losses <= 1
            && cand_ret.truncated_count <= 1;
        retention.held_out_retention_24 = Some(Retention24Comparison {
            candidate_passed: cand_ret.passed,
            parent_passed: parent_ret.passed,
            paired_losses,
            truncated_count: cand_ret.truncated_count,
            ok: ret_ok,
        });
        if !ret_ok {
            failed_gates.push(WaveGateFailure::RetentionRegression);
        }
    }

    if let (Some(cand_anc), Some(parent_anc)) = (input.candidate_anchors, input.parent_anchors) {
        let anc_ok = cand_anc.passed >= parent_anc.passed;
        retention.v58_anchors_16 = Some(Anchors16Comparison {
            candidate_passed: cand_anc.passed,
            parent_passed: parent_anc.passed,
            ok: anc_ok,
        });
        if !anc_ok {
            failed_gates.push(WaveGateFailure::AnchorRegression);
        }
    }
    retention
}

fn evaluate_wave0_calibration(
    input: &WaveParityGateInput<'_>,
    agg: &AggregatedWaveCounts,
    failed_gates: &mut Vec<WaveGateFailure>,
) -> (DifficultyBandReport, bool) {
    let mut rule_void = false;
    let rule_kill_rate = input.rule_results.map(|rr| {
        let r_pass = input
            .candidate_results
            .keys()
            .filter(|tid| rr.get(*tid).is_some_and(|r| r.passed))
            .count();
        if r_pass.saturating_mul(4) > agg.n_total {
            rule_void = true;
            failed_gates.push(WaveGateFailure::VoidRuleSolvable);
        }
        r_pass as f64 / agg.n_total as f64
    });

    let band_lo_ok = agg.cand_passed.saturating_mul(20) >= agg.n_total.saturating_mul(3);
    let band_hi_ok = agg.cand_passed.saturating_mul(20) <= agg.n_total.saturating_mul(13);
    if !(band_lo_ok && band_hi_ok) {
        failed_gates.push(WaveGateFailure::DifficultyBandOutOfRange);
    }
    if agg.neon_passed.saturating_mul(4) < agg.n_total.saturating_mul(3) {
        failed_gates.push(WaveGateFailure::NeonBaselineTooLow);
    }

    let band_passed = !failed_gates.iter().any(|g| {
        matches!(
            g,
            WaveGateFailure::VoidRuleSolvable
                | WaveGateFailure::DifficultyBandOutOfRange
                | WaveGateFailure::NeonBaselineTooLow
        )
    });
    let report = DifficultyBandReport {
        rule_kill_rate,
        b0_solve_rate: agg.cand_rate,
        neon_solve_rate: agg.neon_rate,
        passed: band_passed,
    };
    (report, rule_void)
}

fn evaluate_lockbox_promotion_gates(
    input: &WaveParityGateInput<'_>,
    agg: &AggregatedWaveCounts,
    vs_parent: Option<&PairedComparisonStats>,
    failed_gates: &mut Vec<WaveGateFailure>,
) {
    if !input.pool_id.is_lockbox() {
        return;
    }
    if agg.neon_passed.saturating_mul(4) < agg.n_total.saturating_mul(3) {
        failed_gates.push(WaveGateFailure::NeonBaselineTooLow);
    }
    if agg.parity_ratio < input.target_parity {
        failed_gates.push(WaveGateFailure::ParityTargetUnmet);
    }
    if let Some(vp) = vs_parent {
        let delta_passed = i128::try_from(agg.cand_passed).unwrap_or(i128::MAX)
            - i128::try_from(vp.comparator_passed).unwrap_or(i128::MAX);
        let min_delta_scaled = i128::try_from(agg.n_total).unwrap_or(i128::MAX) * 3;
        if delta_passed * 20 < min_delta_scaled {
            failed_gates.push(WaveGateFailure::NetGainBelow15pp);
        }
    }
}

fn resolve_wave_verdict(
    pool_id: PoolId,
    wave: u32,
    promote: bool,
    rule_void: bool,
) -> WaveVerdict {
    if rule_void {
        return WaveVerdict::VoidRuleSolvable;
    }
    if !promote {
        return WaveVerdict::Hold;
    }
    match pool_id {
        PoolId::LockboxArena => WaveVerdict::NemotronParityConfirmed,
        PoolId::DevW1
        | PoolId::DevW2
        | PoolId::ValW0
        | PoolId::ValW1
        | PoolId::ValW1b
        | PoolId::ValW2
        | PoolId::ValW3
        | PoolId::ValW4
        | PoolId::ValW5 => {
            if wave == 0 {
                WaveVerdict::Wave0Calibrated
            } else {
                WaveVerdict::Promote
            }
        }
    }
}

fn maybe_consume_lockbox_for_wave(
    input: &WaveParityGateInput<'_>,
    verdict: WaveVerdict,
) -> Result<Option<LockboxState>, ParityGateError> {
    match (input.pool_id.is_lockbox(), input.lockbox_store) {
        (true, Some(store)) => check_and_consume_lockbox(
            store,
            input.pool_id,
            input.pool_sha256,
            verdict,
            input.now_unix.unwrap_or(0),
        )
        .map(Some),
        (true, None) => Err(ParityGateError::LockboxStoreRequired {
            pool_id: input.pool_id.as_str().to_owned(),
        }),
        (false, _) => Ok(None),
    }
}

/// Evaluate a Parity Arena wave scoreboard and emit a fail-closed [`WaveVerdict`].
///
/// Enforces:
/// 1. Single-use `LOCKBOX_ARENA` guard (`ParityGateError::LockboxReplayRefused` on second replay).
/// 2. Zero-tool Neon receipt `pool_sha256` binding (`ParityGateError::PoolShaMismatch`).
/// 3. Pooled raw-token truncation `<= 5%` AND per-domain truncation `<= 1/12`.
/// 4. `HELD_OUT_RETENTION_24` zero net regression (`cand_passed >= parent_passed`,
///    `paired_losses <= 1`, `cand_truncated <= 1`) and `v58_anchors_16` (`cand_passed >= parent_passed`).
/// 5. Wave-0 calibration (`rule_kill > 25%` -> `WaveVerdict::VoidRuleSolvable`, `0.15 <= cand_rate <= 0.65`,
///    `neon_rate >= 0.75`).
/// 6. Wave `>= 1` promotion (`p < alpha` & `net_gain > 0` vs BOTH parent and placebo), plus
///    `LOCKBOX_ARENA` parity ratio (`>= target_parity`), `neon_rate >= 0.75`, and `>= 15pp` gain vs parent.
#[must_use = "handle wave parity gate errors and inspect verdict"]
pub fn evaluate_wave_parity_gate(
    input: &WaveParityGateInput<'_>,
) -> Result<WaveParityScoreboard, ParityGateError> {
    let n_total = validate_wave_gate_inputs(input)?;
    let agg = aggregate_wave_counts(input.candidate_results, input.neon_receipt, n_total);
    let vs_parent = input
        .parent_results
        .map(|parent| compute_paired_stats(input.candidate_results, parent, input.alpha));
    let vs_placebo = input
        .placebo_results
        .map(|placebo| compute_paired_stats(input.candidate_results, placebo, input.alpha));

    let mut failed_gates: Vec<WaveGateFailure> = Vec::new();
    if agg.cand_trunc.saturating_mul(20) > n_total || !agg.per_domain_trunc_exceeded.is_empty() {
        failed_gates.push(WaveGateFailure::TruncationCapExceeded);
    }
    let retention = evaluate_retention_gates(input, &mut failed_gates);
    let (difficulty_band, rule_void) = if input.wave == 0 {
        let (report, voided) = evaluate_wave0_calibration(input, &agg, &mut failed_gates);
        (Some(report), voided)
    } else {
        if !vs_parent.as_ref().is_some_and(|vp| vp.significant) {
            failed_gates.push(WaveGateFailure::NoSignificantGainVsParent);
        }
        if !vs_placebo.as_ref().is_some_and(|vpl| vpl.significant) {
            failed_gates.push(WaveGateFailure::FailedPlaceboControl);
        }
        evaluate_lockbox_promotion_gates(input, &agg, vs_parent.as_ref(), &mut failed_gates);
        (None, false)
    };

    let promote = failed_gates.is_empty();
    let verdict = resolve_wave_verdict(input.pool_id, input.wave, promote, rule_void);
    let lockbox_state = maybe_consume_lockbox_for_wave(input, verdict)?;

    Ok(WaveParityScoreboard {
        schema: SCHEMA_WAVE_SCOREBOARD.to_owned(),
        pool_id: input.pool_id,
        pool_sha256: input.pool_sha256.to_owned(),
        wave: input.wave,
        n_tasks: agg.n_total,
        candidate_passed: agg.cand_passed,
        candidate_solve_rate: agg.cand_rate,
        neon_passed: agg.neon_passed,
        neon_solve_rate: agg.neon_rate,
        parity_ratio: agg.parity_ratio,
        target_parity: input.target_parity,
        truncated_count: agg.cand_trunc,
        truncation_rate: agg.trunc_rate,
        per_domain_trunc_exceeded: agg.per_domain_trunc_exceeded,
        per_domain: agg.per_domain,
        vs_parent,
        vs_placebo,
        difficulty_band,
        retention,
        failed_gates,
        promote,
        verdict,
        lockbox_state,
    })
}

// ---------------------------------------------------------------------------
// 4. Shift-Left `DEV_HOLD` Stratified Split & Fast-Fail Gate
// ---------------------------------------------------------------------------

/// Task record consumed by [`split_dev_pool_stratified`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DevTaskRecord {
    pub task_id: String,
    pub pool_id: String,
    pub domain: ArenaDomain,
    pub symbol_name: String,
    #[serde(default)]
    pub symbols: Vec<String>,
    #[serde(default)]
    pub archetype: String,
    #[serde(default)]
    pub prompt: String,
    #[serde(default)]
    pub normalized_prompt_sha256: String,
}

/// Cross-split identity overlap counts across all three identity dimensions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct OverlapCounts {
    pub task_id: usize,
    pub normalized_prompt_sha256: usize,
    pub symbol_name: usize,
}

impl OverlapCounts {
    /// Returns `true` iff all three identity overlap counts are strictly zero.
    #[must_use]
    pub const fn is_zero(self) -> bool {
        self.task_id == 0 && self.normalized_prompt_sha256 == 0 && self.symbol_name == 0
    }
}

/// SHA-256 sealed split manifest produced by [`split_dev_pool_stratified`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DevHoldSplitManifest {
    pub schema: String,
    pub source_pool_id: String,
    pub dev_train_pool_id: String,
    pub dev_hold_pool_id: String,
    pub seed: u64,
    pub hold_per_domain: usize,
    pub n_total: usize,
    pub n_dev_train: usize,
    pub n_dev_hold: usize,
    pub domain_counts_train: BTreeMap<ArenaDomain, usize>,
    pub domain_counts_hold: BTreeMap<ArenaDomain, usize>,
    pub overlap_counts: OverlapCounts,
    pub overlap_ok: bool,
    pub source_pool_sha256: String,
    pub dev_train_sha256: String,
    pub dev_hold_sha256: String,
    pub dev_hold_task_ids: Vec<String>,
    pub manifest_sha256: String,
}

/// Complete output of [`split_dev_pool_stratified`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DevHoldSplitResult {
    pub dev_train: Vec<DevTaskRecord>,
    pub dev_hold: Vec<DevTaskRecord>,
    pub manifest: DevHoldSplitManifest,
    pub manifest_sha256: String,
}

fn require_dev_pool_id(pool_id: &str, context: &str) -> Result<String, ParityGateError> {
    let trimmed = pool_id.trim();
    if !trimmed.starts_with("DEV_") {
        return Err(ParityGateError::NonDevPoolForbidden {
            pool_id: trimmed.to_owned(),
            context: context.to_owned(),
        });
    }
    Ok(trimmed.to_owned())
}

fn extract_task_identities(
    task: &DevTaskRecord,
) -> Result<(String, String, Vec<String>), ParityGateError> {
    let task_id = task.task_id.trim().to_owned();
    if task_id.is_empty() {
        return Err(ParityGateError::InvalidSplitConfig {
            detail: "task record is missing non-empty `task_id`".to_owned(),
        });
    }

    let prompt_hash = {
        let existing = task.normalized_prompt_sha256.trim();
        if !existing.is_empty() {
            existing.to_owned()
        } else if !task.prompt.trim().is_empty() {
            normalize_prompt_hash(&task.prompt)
        } else {
            return Err(ParityGateError::InvalidSplitConfig {
                detail: format!(
                    "task `{task_id}` is missing both `normalized_prompt_sha256` and `prompt`"
                ),
            });
        }
    };

    let mut syms: Vec<String> = Vec::new();
    let primary = task.symbol_name.trim();
    if !primary.is_empty() {
        syms.push(primary.to_owned());
    }
    for extra in &task.symbols {
        let s = extra.trim();
        if !s.is_empty() && !syms.iter().any(|x| x == s) {
            syms.push(s.to_owned());
        }
    }
    if syms.is_empty() {
        return Err(ParityGateError::InvalidSplitConfig {
            detail: format!("task `{task_id}` is missing non-empty `symbol_name`"),
        });
    }

    Ok((task_id, prompt_hash, syms))
}

fn compute_tasks_sha256(tasks: &[DevTaskRecord]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(TASKS_DIGEST_DOMAIN_V1);
    push_usize(&mut hasher, tasks.len());
    for task in tasks {
        push_framed(&mut hasher, task.task_id.trim().as_bytes());
        push_framed(&mut hasher, task.pool_id.trim().as_bytes());
        push_framed(&mut hasher, task.domain.as_str().as_bytes());
        push_framed(&mut hasher, task.symbol_name.trim().as_bytes());
        push_framed(&mut hasher, task.normalized_prompt_sha256.trim().as_bytes());
    }
    sha256_hex_from_hasher(hasher)
}

fn compute_split_manifest_sha256(manifest: &DevHoldSplitManifest) -> String {
    let mut hasher = Sha256::new();
    hasher.update(SPLIT_MANIFEST_SEAL_DOMAIN_V1);
    push_framed(&mut hasher, manifest.schema.as_bytes());
    push_framed(&mut hasher, manifest.source_pool_id.as_bytes());
    push_framed(&mut hasher, manifest.dev_train_pool_id.as_bytes());
    push_framed(&mut hasher, manifest.dev_hold_pool_id.as_bytes());
    push_u64(&mut hasher, manifest.seed);
    push_usize(&mut hasher, manifest.hold_per_domain);
    push_usize(&mut hasher, manifest.n_total);
    push_usize(&mut hasher, manifest.n_dev_train);
    push_usize(&mut hasher, manifest.n_dev_hold);
    push_usize(&mut hasher, manifest.domain_counts_train.len());
    for (dom, count) in &manifest.domain_counts_train {
        push_framed(&mut hasher, dom.as_str().as_bytes());
        push_usize(&mut hasher, *count);
    }
    push_usize(&mut hasher, manifest.domain_counts_hold.len());
    for (dom, count) in &manifest.domain_counts_hold {
        push_framed(&mut hasher, dom.as_str().as_bytes());
        push_usize(&mut hasher, *count);
    }
    push_usize(&mut hasher, manifest.overlap_counts.task_id);
    push_usize(&mut hasher, manifest.overlap_counts.normalized_prompt_sha256);
    push_usize(&mut hasher, manifest.overlap_counts.symbol_name);
    push_bool(&mut hasher, manifest.overlap_ok);
    push_framed(&mut hasher, manifest.source_pool_sha256.as_bytes());
    push_framed(&mut hasher, manifest.dev_train_sha256.as_bytes());
    push_framed(&mut hasher, manifest.dev_hold_sha256.as_bytes());
    push_usize(&mut hasher, manifest.dev_hold_task_ids.len());
    for tid in &manifest.dev_hold_task_ids {
        push_framed(&mut hasher, tid.as_bytes());
    }
    sha256_hex_from_hasher(hasher)
}

/// Verify the SHA-256 integrity seal of a [`DevHoldSplitManifest`].
#[must_use]
pub fn verify_split_manifest_seal(manifest: &DevHoldSplitManifest) -> bool {
    if manifest.manifest_sha256.len() != 64 {
        return false;
    }
    compute_split_manifest_sha256(manifest) == manifest.manifest_sha256
}

fn group_and_validate_dev_pool(
    dev_tasks: &[DevTaskRecord],
) -> Result<(String, BTreeMap<ArenaDomain, Vec<DevTaskRecord>>), ParityGateError> {
    let mut pool_ids: BTreeSet<String> = BTreeSet::new();
    let mut by_domain: BTreeMap<ArenaDomain, Vec<DevTaskRecord>> = BTreeMap::new();
    let mut seen_task_ids: BTreeSet<String> = BTreeSet::new();
    let mut seen_prompt_hashes: BTreeSet<String> = BTreeSet::new();
    let mut seen_symbols: BTreeSet<String> = BTreeSet::new();
    let mut dup_task_ids: usize = 0;
    let mut dup_prompt_hashes: usize = 0;
    let mut dup_symbols: usize = 0;

    for (idx, raw_task) in dev_tasks.iter().enumerate() {
        let pid = require_dev_pool_id(
            &raw_task.pool_id,
            &format!("split_dev_pool_stratified(task_index={idx})"),
        )?;
        pool_ids.insert(pid.clone());
        let (task_id, prompt_hash, syms) = extract_task_identities(raw_task)?;

        dup_task_ids = dup_task_ids.saturating_add(usize::from(!seen_task_ids.insert(task_id.clone())));
        dup_prompt_hashes =
            dup_prompt_hashes.saturating_add(usize::from(!seen_prompt_hashes.insert(prompt_hash.clone())));
        for sym in &syms {
            dup_symbols = dup_symbols.saturating_add(usize::from(!seen_symbols.insert(sym.clone())));
        }

        let mut normalized_task = raw_task.clone();
        normalized_task.task_id = task_id;
        normalized_task.pool_id = pid;
        normalized_task.normalized_prompt_sha256 = prompt_hash;
        if normalized_task.symbol_name.trim().is_empty()
            && let Some(first_sym) = syms.first()
        {
            normalized_task.symbol_name = first_sym.clone();
        }
        by_domain
            .entry(normalized_task.domain)
            .or_default()
            .push(normalized_task);
    }

    if pool_ids.len() != 1 {
        let found: Vec<&str> = pool_ids.iter().map(String::as_str).collect();
        return Err(ParityGateError::InvalidSplitConfig {
            detail: format!("expected tasks from a single DEV_* pool, found {found:?}"),
        });
    }
    let Some(source_pool_id) = pool_ids.into_iter().next() else {
        return Err(ParityGateError::EmptyPool {
            context: "split_dev_pool_stratified".to_owned(),
        });
    };
    if dup_task_ids > 0 || dup_prompt_hashes > 0 || dup_symbols > 0 {
        return Err(ParityGateError::OverlapDetected {
            task_id_overlaps: dup_task_ids,
            prompt_hash_overlaps: dup_prompt_hashes,
            symbol_overlaps: dup_symbols,
            detail: "duplicate task identities inside source DEV pool".to_owned(),
        });
    }
    Ok((source_pool_id, by_domain))
}

fn verify_cross_split_disjoint(
    dev_train: &[DevTaskRecord],
    dev_hold: &[DevTaskRecord],
) -> Result<OverlapCounts, ParityGateError> {
    let mut train_ids: BTreeSet<String> = BTreeSet::new();
    let mut train_prompts: BTreeSet<String> = BTreeSet::new();
    let mut train_syms: BTreeSet<String> = BTreeSet::new();
    for task in dev_train {
        let (tid, ph, syms) = extract_task_identities(task)?;
        train_ids.insert(tid);
        train_prompts.insert(ph);
        train_syms.extend(syms);
    }

    let mut hold_ids: BTreeSet<String> = BTreeSet::new();
    let mut hold_prompts: BTreeSet<String> = BTreeSet::new();
    let mut hold_syms: BTreeSet<String> = BTreeSet::new();
    for task in dev_hold {
        let (tid, ph, syms) = extract_task_identities(task)?;
        hold_ids.insert(tid);
        hold_prompts.insert(ph);
        hold_syms.extend(syms);
    }

    let overlap_counts = OverlapCounts {
        task_id: train_ids.intersection(&hold_ids).count(),
        normalized_prompt_sha256: train_prompts.intersection(&hold_prompts).count(),
        symbol_name: train_syms.intersection(&hold_syms).count(),
    };
    if !overlap_counts.is_zero() {
        return Err(ParityGateError::OverlapDetected {
            task_id_overlaps: overlap_counts.task_id,
            prompt_hash_overlaps: overlap_counts.normalized_prompt_sha256,
            symbol_overlaps: overlap_counts.symbol_name,
            detail: "cross-split overlap detected between dev_train and dev_hold".to_owned(),
        });
    }
    Ok(overlap_counts)
}

struct PartitionedDevPool {
    dev_train: Vec<DevTaskRecord>,
    dev_hold: Vec<DevTaskRecord>,
    domain_counts_train: BTreeMap<ArenaDomain, usize>,
    domain_counts_hold: BTreeMap<ArenaDomain, usize>,
}

fn partition_domains_deterministically(
    source_pool_id: &str,
    by_domain: BTreeMap<ArenaDomain, Vec<DevTaskRecord>>,
    hold_per_domain: usize,
    seed: u64,
) -> Result<PartitionedDevPool, ParityGateError> {
    let mut dev_train: Vec<DevTaskRecord> = Vec::new();
    let mut dev_hold: Vec<DevTaskRecord> = Vec::new();
    let mut domain_counts_train: BTreeMap<ArenaDomain, usize> = BTreeMap::new();
    let mut domain_counts_hold: BTreeMap<ArenaDomain, usize> = BTreeMap::new();

    for (domain, mut dom_tasks) in by_domain {
        if dom_tasks.len() <= hold_per_domain {
            return Err(ParityGateError::InvalidSplitConfig {
                detail: format!(
                    "domain `{}` has only {} tasks; requires > hold_per_domain={hold_per_domain}",
                    domain.as_str(),
                    dom_tasks.len()
                ),
            });
        }
        let domain_str = domain.as_str();
        let has_arch = dom_tasks.iter().any(|t| !t.archetype.trim().is_empty());
        let (mut selected_hold, mut selected_train) = if !has_arch {
            dom_tasks.sort_by_cached_key(|t| {
                (
                    sha256_hex_bytes(
                        format!("{seed}:{source_pool_id}:{domain_str}:{}", t.task_id).as_bytes(),
                    ),
                    t.task_id.clone(),
                )
            });
            let train = dom_tasks.split_off(hold_per_domain);
            (dom_tasks, train)
        } else {
            let mut by_arch: BTreeMap<String, Vec<DevTaskRecord>> = BTreeMap::new();
            for task in dom_tasks {
                let arch_key = task.archetype.trim().to_owned();
                by_arch.entry(arch_key).or_default().push(task);
            }
            for bucket in by_arch.values_mut() {
                bucket.sort_by_cached_key(|t| {
                    (
                        sha256_hex_bytes(
                            format!("{seed}:{source_pool_id}:{domain_str}:{}", t.task_id)
                                .as_bytes(),
                        ),
                        t.task_id.clone(),
                    )
                });
            }
            let mut ordered_archs: Vec<String> = by_arch.keys().cloned().collect();
            ordered_archs.sort_by_cached_key(|arch| {
                (
                    sha256_hex_bytes(
                        format!("{seed}:{source_pool_id}:{domain_str}:arch:{arch}").as_bytes(),
                    ),
                    arch.clone(),
                )
            });

            let mut cursors: BTreeMap<String, usize> =
                ordered_archs.iter().map(|a| (a.clone(), 0usize)).collect();
            let mut hold: Vec<DevTaskRecord> = Vec::with_capacity(hold_per_domain);
            while hold.len() < hold_per_domain {
                let mut took_any = false;
                for arch in &ordered_archs {
                    if hold.len() >= hold_per_domain {
                        break;
                    }
                    if let (Some(bucket), Some(cursor)) =
                        (by_arch.get(arch), cursors.get_mut(arch))
                        && let Some(task) = bucket.get(*cursor)
                    {
                        hold.push(task.clone());
                        *cursor = cursor.saturating_add(1);
                        took_any = true;
                    }
                }
                if !took_any {
                    break;
                }
            }

            let mut train: Vec<DevTaskRecord> = Vec::new();
            for arch in &ordered_archs {
                if let (Some(bucket), Some(&cursor)) = (by_arch.get(arch), cursors.get(arch))
                    && let Some(rem) = bucket.get(cursor..)
                {
                    train.extend(rem.iter().cloned());
                }
            }
            (hold, train)
        };

        selected_hold.sort_by(|a, b| a.task_id.cmp(&b.task_id));
        selected_train.sort_by(|a, b| a.task_id.cmp(&b.task_id));
        domain_counts_hold.insert(domain, selected_hold.len());
        domain_counts_train.insert(domain, selected_train.len());
        dev_hold.extend(selected_hold);
        dev_train.extend(selected_train);
    }

    Ok(PartitionedDevPool {
        dev_train,
        dev_hold,
        domain_counts_train,
        domain_counts_hold,
    })
}

/// Deterministically split a `DEV_*` pool into disjoint `dev_train` and `dev_hold` slices.
///
/// Enforces:
/// - Every task has a consistent `pool_id` starting with `"DEV_"`
///   ([`ParityGateError::NonDevPoolForbidden`]).
/// - `hold_per_domain >= 1` and each domain has strictly more than `hold_per_domain` tasks.
/// - `0%` overlap (both within the source pool and across `dev_train` / `dev_hold`) across
///   `(task_id, normalized_prompt_sha256, symbol_name)` ([`ParityGateError::OverlapDetected`]).
/// - Order-invariant SHA-256 permutation keyed on `(seed, source_pool_id, domain, task_id)`,
///   matching `tools/nemotron-rsi/dev_hold_gate.py`.
#[must_use = "handle split validation errors and inspect split manifest"]
pub fn split_dev_pool_stratified(
    dev_tasks: &[DevTaskRecord],
    hold_per_domain: usize,
    seed: u64,
) -> Result<DevHoldSplitResult, ParityGateError> {
    if hold_per_domain == 0 {
        return Err(ParityGateError::InvalidSplitConfig {
            detail: "hold_per_domain must be >= 1, got 0".to_owned(),
        });
    }
    if dev_tasks.is_empty() {
        return Err(ParityGateError::EmptyPool {
            context: "split_dev_pool_stratified".to_owned(),
        });
    }

    let (source_pool_id, by_domain) = group_and_validate_dev_pool(dev_tasks)?;
    let part =
        partition_domains_deterministically(&source_pool_id, by_domain, hold_per_domain, seed)?;
    let overlap_counts = verify_cross_split_disjoint(&part.dev_train, &part.dev_hold)?;

    let mut all_canonical: Vec<DevTaskRecord> =
        Vec::with_capacity(part.dev_train.len().saturating_add(part.dev_hold.len()));
    all_canonical.extend(part.dev_train.iter().cloned());
    all_canonical.extend(part.dev_hold.iter().cloned());
    all_canonical.sort_by(|a, b| a.domain.cmp(&b.domain).then_with(|| a.task_id.cmp(&b.task_id)));

    let mut manifest = DevHoldSplitManifest {
        schema: SCHEMA_DEV_HOLD_SPLIT.to_owned(),
        dev_train_pool_id: format!("{source_pool_id}_TRAIN"),
        dev_hold_pool_id: format!("{source_pool_id}_HOLD"),
        source_pool_id,
        seed,
        hold_per_domain,
        n_total: all_canonical.len(),
        n_dev_train: part.dev_train.len(),
        n_dev_hold: part.dev_hold.len(),
        domain_counts_train: part.domain_counts_train,
        domain_counts_hold: part.domain_counts_hold,
        overlap_counts,
        overlap_ok: true,
        source_pool_sha256: compute_tasks_sha256(&all_canonical),
        dev_train_sha256: compute_tasks_sha256(&part.dev_train),
        dev_hold_sha256: compute_tasks_sha256(&part.dev_hold),
        dev_hold_task_ids: part.dev_hold.iter().map(|t| t.task_id.clone()).collect(),
        manifest_sha256: String::new(),
    };
    let manifest_sha256 = compute_split_manifest_sha256(&manifest);
    manifest.manifest_sha256 = manifest_sha256.clone();

    Ok(DevHoldSplitResult {
        dev_train: part.dev_train,
        dev_hold: part.dev_hold,
        manifest,
        manifest_sha256,
    })
}

/// Configurable thresholds for [`evaluate_dev_hold_gate`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DevHoldGateConfig {
    pub min_net_gain: i64,
    pub min_hard_domain_passes: usize,
    pub max_trunc_rate: f64,
}

impl Default for DevHoldGateConfig {
    fn default() -> Self {
        Self {
            min_net_gain: DEFAULT_MIN_NET_GAIN,
            min_hard_domain_passes: DEFAULT_MIN_HARD_DOMAIN_PASSES,
            max_trunc_rate: DEFAULT_MAX_TRUNC_RATE,
        }
    }
}

/// Threshold snapshot embedded in a [`DevHoldGateReceipt`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DevHoldThresholds {
    pub min_net_gain: i64,
    pub min_hard_domain_passes: usize,
    pub max_trunc_rate: f64,
    pub hard_domains: Vec<ArenaDomain>,
}

/// Paired pass/fail contingency counts on `DEV_HOLD`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DevHoldPairedCounts {
    pub wins: usize,
    pub losses: usize,
    pub both_pass: usize,
    pub both_fail: usize,
}

/// Per-domain breakdown inside a [`DevHoldGateReceipt`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DevHoldDomainSummary {
    pub n_tasks: usize,
    pub b0_passed: usize,
    pub cand_passed: usize,
    pub net_gain: i64,
    pub b0_truncated: usize,
    pub cand_truncated: usize,
    pub is_hard_domain: bool,
}

/// Structured SHA-256 sealed receipt returned by [`evaluate_dev_hold_gate`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DevHoldGateReceipt {
    pub schema: String,
    pub pool_id: String,
    pub decision: DevHoldDecision,
    pub proceed: bool,
    pub failure_reasons: Vec<DevHoldFailureReason>,
    pub thresholds: DevHoldThresholds,
    pub n_tasks: usize,
    pub b0_passed: usize,
    pub cand_passed: usize,
    pub net_gain: i64,
    pub paired: DevHoldPairedCounts,
    pub b0_truncated_count: usize,
    pub cand_truncated_count: usize,
    pub b0_trunc_rate: f64,
    pub cand_trunc_rate: f64,
    pub hard_domains: Vec<ArenaDomain>,
    pub hard_domain_n_tasks: usize,
    pub hard_domain_b0_passed: usize,
    pub hard_domain_cand_passed: usize,
    pub hard_domain_net_gain: i64,
    pub per_domain: BTreeMap<ArenaDomain, DevHoldDomainSummary>,
    pub receipt_sha256: String,
}

fn compute_dev_hold_receipt_sha256(receipt: &DevHoldGateReceipt) -> String {
    let mut hasher = Sha256::new();
    hasher.update(GATE_RECEIPT_SEAL_DOMAIN_V1);
    push_framed(&mut hasher, receipt.schema.as_bytes());
    push_framed(&mut hasher, receipt.pool_id.as_bytes());
    push_framed(&mut hasher, receipt.decision.as_str().as_bytes());
    push_bool(&mut hasher, receipt.proceed);
    push_usize(&mut hasher, receipt.failure_reasons.len());
    for reason in &receipt.failure_reasons {
        push_framed(&mut hasher, reason.as_str().as_bytes());
    }
    push_i64(&mut hasher, receipt.thresholds.min_net_gain);
    push_usize(&mut hasher, receipt.thresholds.min_hard_domain_passes);
    push_f64(&mut hasher, receipt.thresholds.max_trunc_rate);
    push_usize(&mut hasher, receipt.thresholds.hard_domains.len());
    for dom in &receipt.thresholds.hard_domains {
        push_framed(&mut hasher, dom.as_str().as_bytes());
    }
    push_usize(&mut hasher, receipt.n_tasks);
    push_usize(&mut hasher, receipt.b0_passed);
    push_usize(&mut hasher, receipt.cand_passed);
    push_i64(&mut hasher, receipt.net_gain);
    push_usize(&mut hasher, receipt.paired.wins);
    push_usize(&mut hasher, receipt.paired.losses);
    push_usize(&mut hasher, receipt.paired.both_pass);
    push_usize(&mut hasher, receipt.paired.both_fail);
    push_usize(&mut hasher, receipt.b0_truncated_count);
    push_usize(&mut hasher, receipt.cand_truncated_count);
    push_f64(&mut hasher, receipt.b0_trunc_rate);
    push_f64(&mut hasher, receipt.cand_trunc_rate);
    push_usize(&mut hasher, receipt.hard_domain_n_tasks);
    push_usize(&mut hasher, receipt.hard_domain_b0_passed);
    push_usize(&mut hasher, receipt.hard_domain_cand_passed);
    push_i64(&mut hasher, receipt.hard_domain_net_gain);
    push_usize(&mut hasher, receipt.per_domain.len());
    for (dom, summary) in &receipt.per_domain {
        push_framed(&mut hasher, dom.as_str().as_bytes());
        push_usize(&mut hasher, summary.n_tasks);
        push_usize(&mut hasher, summary.b0_passed);
        push_usize(&mut hasher, summary.cand_passed);
        push_i64(&mut hasher, summary.net_gain);
        push_usize(&mut hasher, summary.b0_truncated);
        push_usize(&mut hasher, summary.cand_truncated);
        push_bool(&mut hasher, summary.is_hard_domain);
    }
    sha256_hex_from_hasher(hasher)
}

/// Verify the SHA-256 integrity seal of a [`DevHoldGateReceipt`].
#[must_use]
pub fn verify_dev_hold_receipt_seal(receipt: &DevHoldGateReceipt) -> bool {
    if receipt.receipt_sha256.len() != 64 {
        return false;
    }
    compute_dev_hold_receipt_sha256(receipt) == receipt.receipt_sha256
}

fn checked_diff_i64(a: usize, b: usize) -> i64 {
    let diff = i128::try_from(a).unwrap_or(i128::MAX) - i128::try_from(b).unwrap_or(i128::MAX);
    i64::try_from(diff).unwrap_or(if diff > 0 { i64::MAX } else { i64::MIN })
}

struct DevHoldTally {
    n_tasks: usize,
    b0_passed: usize,
    cand_passed: usize,
    b0_truncated: usize,
    cand_truncated: usize,
    paired: DevHoldPairedCounts,
    hard_domain_n_tasks: usize,
    hard_domain_b0_passed: usize,
    hard_domain_cand_passed: usize,
    per_domain: BTreeMap<ArenaDomain, DevHoldDomainSummary>,
}

fn validate_dev_hold_inputs(
    b0_per_task: &BTreeMap<String, TaskEvalResult>,
    cand_per_task: &BTreeMap<String, TaskEvalResult>,
    pool_id: &str,
    config: &DevHoldGateConfig,
) -> Result<String, ParityGateError> {
    let validated_pool_id = require_dev_pool_id(pool_id, "evaluate_dev_hold_gate")?;
    if !config.max_trunc_rate.is_finite()
        || !(0.0 <= config.max_trunc_rate && config.max_trunc_rate <= 1.0)
    {
        return Err(ParityGateError::InvalidParameter {
            field: "max_trunc_rate".to_owned(),
            detail: format!(
                "max_trunc_rate must be finite and within [0.0, 1.0], got {}",
                config.max_trunc_rate
            ),
        });
    }
    if b0_per_task.is_empty() || cand_per_task.is_empty() {
        return Err(ParityGateError::TaskMismatch {
            detail: format!(
                "empty per_task map: b0={}, cand={}",
                b0_per_task.len(),
                cand_per_task.len()
            ),
        });
    }
    if b0_per_task.len() != cand_per_task.len()
        || b0_per_task.keys().any(|k| !cand_per_task.contains_key(k))
    {
        let missing_in_cand: Vec<&str> = b0_per_task
            .keys()
            .filter(|k| !cand_per_task.contains_key(*k))
            .take(10)
            .map(String::as_str)
            .collect();
        let missing_in_b0: Vec<&str> = cand_per_task
            .keys()
            .filter(|k| !b0_per_task.contains_key(*k))
            .take(10)
            .map(String::as_str)
            .collect();
        return Err(ParityGateError::TaskMismatch {
            detail: format!(
                "task ID mismatch between B0 and candidate: missing_in_cand={missing_in_cand:?}, missing_in_b0={missing_in_b0:?}"
            ),
        });
    }
    Ok(validated_pool_id)
}

fn finalize_hard_domain_totals(
    per_domain: &mut BTreeMap<ArenaDomain, DevHoldDomainSummary>,
) -> (usize, usize, usize) {
    let mut hard_n: usize = 0;
    let mut hard_b0: usize = 0;
    let mut hard_cand: usize = 0;
    for (dom, summary) in per_domain.iter_mut() {
        summary.net_gain = checked_diff_i64(summary.cand_passed, summary.b0_passed);
        if dom.is_hard_domain() {
            hard_n = hard_n.saturating_add(summary.n_tasks);
            hard_b0 = hard_b0.saturating_add(summary.b0_passed);
            hard_cand = hard_cand.saturating_add(summary.cand_passed);
        }
    }
    (hard_n, hard_b0, hard_cand)
}

fn record_domain_tally(
    per_domain: &mut BTreeMap<ArenaDomain, DevHoldDomainSummary>,
    b0_res: &TaskEvalResult,
    cand_res: &TaskEvalResult,
) {
    let dom = b0_res.domain;
    let entry = per_domain.entry(dom).or_insert(DevHoldDomainSummary {
        n_tasks: 0,
        b0_passed: 0,
        cand_passed: 0,
        net_gain: 0,
        b0_truncated: 0,
        cand_truncated: 0,
        is_hard_domain: dom.is_hard_domain(),
    });
    entry.n_tasks = entry.n_tasks.saturating_add(1);
    entry.b0_passed = entry.b0_passed.saturating_add(usize::from(b0_res.passed));
    entry.cand_passed = entry.cand_passed.saturating_add(usize::from(cand_res.passed));
    entry.b0_truncated = entry.b0_truncated.saturating_add(usize::from(b0_res.truncated));
    entry.cand_truncated = entry.cand_truncated.saturating_add(usize::from(cand_res.truncated));
}

fn tally_dev_hold_results(
    b0_per_task: &BTreeMap<String, TaskEvalResult>,
    cand_per_task: &BTreeMap<String, TaskEvalResult>,
) -> Result<DevHoldTally, ParityGateError> {
    let (mut b0_passed, mut cand_passed, mut b0_truncated, mut cand_truncated) =
        (0usize, 0usize, 0usize, 0usize);
    let (mut wins, mut losses, mut both_pass, mut both_fail) = (0usize, 0usize, 0usize, 0usize);
    let mut per_domain: BTreeMap<ArenaDomain, DevHoldDomainSummary> = BTreeMap::new();

    for (tid, b0_res) in b0_per_task {
        let Some(cand_res) = cand_per_task.get(tid) else {
            return Err(ParityGateError::TaskMismatch {
                detail: format!("task_id `{tid}` missing in candidate map"),
            });
        };
        if b0_res.domain != cand_res.domain {
            return Err(ParityGateError::TaskMismatch {
                detail: format!(
                    "domain mismatch for task_id `{tid}`: b0={} != cand={}",
                    b0_res.domain.as_str(),
                    cand_res.domain.as_str()
                ),
            });
        }
        b0_passed = b0_passed.saturating_add(usize::from(b0_res.passed));
        cand_passed = cand_passed.saturating_add(usize::from(cand_res.passed));
        b0_truncated = b0_truncated.saturating_add(usize::from(b0_res.truncated));
        cand_truncated = cand_truncated.saturating_add(usize::from(cand_res.truncated));
        match (cand_res.passed, b0_res.passed) {
            (true, false) => wins = wins.saturating_add(1),
            (false, true) => losses = losses.saturating_add(1),
            (true, true) => both_pass = both_pass.saturating_add(1),
            (false, false) => both_fail = both_fail.saturating_add(1),
        }
        record_domain_tally(&mut per_domain, b0_res, cand_res);
    }

    let (hard_domain_n_tasks, hard_domain_b0_passed, hard_domain_cand_passed) =
        finalize_hard_domain_totals(&mut per_domain);

    Ok(DevHoldTally {
        n_tasks: b0_per_task.len(),
        b0_passed,
        cand_passed,
        b0_truncated,
        cand_truncated,
        paired: DevHoldPairedCounts {
            wins,
            losses,
            both_pass,
            both_fail,
        },
        hard_domain_n_tasks,
        hard_domain_b0_passed,
        hard_domain_cand_passed,
        per_domain,
    })
}

/// Evaluate a candidate arm against `B0` strictly on a `DEV_*` holdout slice (fail-closed).
///
/// Refuses any non-`DEV_` `pool_id` ([`ParityGateError::NonDevPoolForbidden`]), invalid
/// `max_trunc_rate`, empty maps, or any task ID / domain mismatch
/// ([`ParityGateError::TaskMismatch`]).
///
/// Emits [`DevHoldDecision::ProceedToPlaceboAndVal`] iff:
/// 1. `net_gain >= config.min_net_gain`,
/// 2. `hard_domain_cand_passed >= config.min_hard_domain_passes`, AND
/// 3. `cand_trunc_rate <= config.max_trunc_rate`.
#[must_use = "handle DEV_HOLD gate errors and inspect decision"]
pub fn evaluate_dev_hold_gate(
    b0_per_task: &BTreeMap<String, TaskEvalResult>,
    cand_per_task: &BTreeMap<String, TaskEvalResult>,
    pool_id: &str,
    config: &DevHoldGateConfig,
) -> Result<DevHoldGateReceipt, ParityGateError> {
    let validated_pool_id = validate_dev_hold_inputs(b0_per_task, cand_per_task, pool_id, config)?;
    let tally = tally_dev_hold_results(b0_per_task, cand_per_task)?;

    let net_gain = checked_diff_i64(tally.cand_passed, tally.b0_passed);
    let hard_domain_net_gain =
        checked_diff_i64(tally.hard_domain_cand_passed, tally.hard_domain_b0_passed);
    let b0_trunc_rate = tally.b0_truncated as f64 / tally.n_tasks as f64;
    let cand_trunc_rate = tally.cand_truncated as f64 / tally.n_tasks as f64;

    let mut failure_reasons: Vec<DevHoldFailureReason> = Vec::new();
    if net_gain < config.min_net_gain {
        failure_reasons.push(DevHoldFailureReason::NetGainBelowMin);
    }
    if tally.hard_domain_cand_passed < config.min_hard_domain_passes {
        failure_reasons.push(DevHoldFailureReason::HardDomainPassesBelowMin);
    }
    if cand_trunc_rate > config.max_trunc_rate {
        failure_reasons.push(DevHoldFailureReason::CandTruncationAboveMax);
    }

    let decision = if failure_reasons.is_empty() {
        DevHoldDecision::ProceedToPlaceboAndVal
    } else {
        DevHoldDecision::FastFailNoLearning
    };
    let hard_domains = ArenaDomain::HARD_DOMAINS.to_vec();

    let mut receipt = DevHoldGateReceipt {
        schema: SCHEMA_DEV_HOLD_GATE.to_owned(),
        pool_id: validated_pool_id,
        decision,
        proceed: decision.proceed(),
        failure_reasons,
        thresholds: DevHoldThresholds {
            min_net_gain: config.min_net_gain,
            min_hard_domain_passes: config.min_hard_domain_passes,
            max_trunc_rate: config.max_trunc_rate,
            hard_domains: hard_domains.clone(),
        },
        n_tasks: tally.n_tasks,
        b0_passed: tally.b0_passed,
        cand_passed: tally.cand_passed,
        net_gain,
        paired: tally.paired,
        b0_truncated_count: tally.b0_truncated,
        cand_truncated_count: tally.cand_truncated,
        b0_trunc_rate,
        cand_trunc_rate,
        hard_domains,
        hard_domain_n_tasks: tally.hard_domain_n_tasks,
        hard_domain_b0_passed: tally.hard_domain_b0_passed,
        hard_domain_cand_passed: tally.hard_domain_cand_passed,
        hard_domain_net_gain,
        per_domain: tally.per_domain,
        receipt_sha256: String::new(),
    };
    receipt.receipt_sha256 = compute_dev_hold_receipt_sha256(&receipt);
    Ok(receipt)
}

// ---------------------------------------------------------------------------
// Comprehensive Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn make_48_task_ids() -> Vec<(String, ArenaDomain)> {
        let mut out = Vec::with_capacity(48);
        for dom in ArenaDomain::ALL {
            for i in 0..12 {
                out.push((format!("task_{}_{i:02}", dom.as_str()), dom));
            }
        }
        out
    }

    fn make_eval_map(
        tasks: &[(String, ArenaDomain)],
        pass_n: usize,
        trunc_ids: &BTreeSet<String>,
    ) -> BTreeMap<String, TaskEvalResult> {
        let mut map = BTreeMap::new();
        for (idx, (tid, dom)) in tasks.iter().enumerate() {
            let truncated = trunc_ids.contains(tid);
            map.insert(
                tid.clone(),
                TaskEvalResult {
                    domain: *dom,
                    passed: idx < pass_n && !truncated,
                    truncated,
                },
            );
        }
        map
    }

    fn make_synthetic_dev_pool(pool_id: &str, per_domain: usize) -> Vec<DevTaskRecord> {
        let mut out = Vec::with_capacity(per_domain * ArenaDomain::ALL.len());
        for dom in ArenaDomain::ALL {
            for i in 0..per_domain {
                let tid = format!("{pool_id}_{}_{i:03}", dom.as_str());
                let prompt = format!("Solve {tid} in domain {} with param {i}", dom.as_str());
                out.push(DevTaskRecord {
                    task_id: tid.clone(),
                    pool_id: pool_id.to_owned(),
                    domain: dom,
                    symbol_name: format!("sym_{}_{i:03}", dom.as_str()),
                    symbols: Vec::new(),
                    archetype: String::new(),
                    normalized_prompt_sha256: normalize_prompt_hash(&prompt),
                    prompt,
                });
            }
        }
        out
    }

    fn make_dev_hold_maps(
        b0_pass: &[(ArenaDomain, usize)],
        cand_pass: &[(ArenaDomain, usize)],
        per_dom: usize,
        cand_trunc: &[(ArenaDomain, usize)],
    ) -> (
        BTreeMap<String, TaskEvalResult>,
        BTreeMap<String, TaskEvalResult>,
    ) {
        let b0_lut: BTreeMap<ArenaDomain, usize> = b0_pass.iter().copied().collect();
        let cand_lut: BTreeMap<ArenaDomain, usize> = cand_pass.iter().copied().collect();
        let trunc_lut: BTreeMap<ArenaDomain, usize> = cand_trunc.iter().copied().collect();

        let mut b0 = BTreeMap::new();
        let mut cand = BTreeMap::new();
        for dom in ArenaDomain::ALL {
            let b0_k = b0_lut.get(&dom).copied().unwrap_or(0);
            let cand_k = cand_lut.get(&dom).copied().unwrap_or(0);
            let tr_k = trunc_lut.get(&dom).copied().unwrap_or(0);
            for i in 0..per_dom {
                let tid = format!("devw1-{}-{i:02}", dom.as_str());
                b0.insert(
                    tid.clone(),
                    TaskEvalResult {
                        domain: dom,
                        passed: i < b0_k,
                        truncated: false,
                    },
                );
                cand.insert(
                    tid,
                    TaskEvalResult {
                        domain: dom,
                        passed: i < cand_k,
                        truncated: i >= per_dom.saturating_sub(tr_k),
                    },
                );
            }
        }
        (b0, cand)
    }

    // -----------------------------------------------------------------------
    // 1. Exact One-Sided McNemar Tests
    // -----------------------------------------------------------------------

    #[test]
    fn test_exact_onesided_mcnemar_canonical_values_and_no_overflow() {
        assert!((exact_onesided_mcnemar_p(10, 0) - (1.0 / 1024.0)).abs() < 1e-12);
        assert_eq!(exact_onesided_mcnemar_p(0, 0), 1.0);
        assert_eq!(exact_onesided_mcnemar_p(0, 5), 1.0);
        assert!((exact_onesided_mcnemar_p(1, 0) - 0.5).abs() < 1e-12);
        assert!((exact_onesided_mcnemar_p(1, 1) - 0.75).abs() < 1e-12);
        assert!((exact_onesided_mcnemar_p(2, 2) - 11.0 / 16.0).abs() < 1e-12);
        assert!((exact_onesided_mcnemar_p(6, 0) - 1.0 / 64.0).abs() < 1e-12);
        assert!(exact_onesided_mcnemar_p(6, 0) < DEFAULT_MCNEMAR_ALPHA);
        assert!(exact_onesided_mcnemar_p(5, 0) > DEFAULT_MCNEMAR_ALPHA);

        // Large n: zero floating-point overflow / NaN / Inf!
        let p_large_sig = exact_onesided_mcnemar_p(5_200, 4_800);
        assert!(p_large_sig.is_finite() && p_large_sig > 0.0 && p_large_sig < 1e-4);

        let p_large_tie = exact_onesided_mcnemar_p(5_000, 5_000);
        assert!(p_large_tie.is_finite() && (p_large_tie - 0.5).abs() < 0.01);

        let p_extreme = exact_onesided_mcnemar_p(100_000, 0);
        assert!(p_extreme.is_finite() && p_extreme == 0.0);

        // Cross-check exact agreement with crate::stats::paired_mcnemar_exact (BigUint reference)
        for wins in 0..=15 {
            for losses in 0..=15 {
                let p_ours = exact_onesided_mcnemar_p(wins, losses);
                let p_ref = crate::stats::paired_mcnemar_exact(wins as usize, losses as usize)
                    .expect("BigUint McNemar")
                    .p_one_sided;
                assert!(
                    (p_ours - p_ref).abs() < 1e-12,
                    "mismatch for ({wins}, {losses}): ours={p_ours} ref={p_ref}"
                );
            }
        }
    }

    #[test]
    fn test_raw_token_truncation_and_prompt_hash_normalization() {
        assert!(is_raw_token_truncated(100, 2560, Some("length")));
        assert!(is_raw_token_truncated(100, 2560, Some(" LENGTH ")));
        assert!(is_raw_token_truncated(2560, 2560, Some("stop")));
        assert!(is_raw_token_truncated(3000, 2560, None));
        assert!(!is_raw_token_truncated(2559, 2560, Some("stop")));
        assert!(!is_raw_token_truncated(0, 0, None));

        assert_eq!(
            normalize_prompt_hash("  Hello   WORLD\n\tTest  "),
            normalize_prompt_hash("hello world test")
        );
        assert_eq!(normalize_prompt_hash("abc").len(), 64);
    }

    // -----------------------------------------------------------------------
    // 2. Single-Use Lockbox Guard Tests
    // -----------------------------------------------------------------------

    #[test]
    fn test_single_use_lockbox_atomic_consume_and_replay_refusal() {
        let store = InMemoryLockboxStore::new();
        let sha = "a".repeat(64);

        assert!(check_lockbox_unconsumed(&store, PoolId::LockboxArena).is_ok());

        let state = check_and_consume_lockbox(
            &store,
            PoolId::LockboxArena,
            &sha,
            WaveVerdict::NemotronParityConfirmed,
            1_800_000_000,
        )
        .expect("first lockbox consumption should succeed");
        assert!(state.consumed);
        assert_eq!(state.pool_id, PoolId::LockboxArena);
        assert_eq!(state.pool_sha256, sha);
        assert_eq!(state.verdict, WaveVerdict::NemotronParityConfirmed);
        assert_eq!(store.read_lockbox().expect("read store"), Some(state.clone()));

        // In-memory verify_unconsumed fails closed.
        let mem_err = state
            .verify_unconsumed()
            .expect_err("consumed state must fail closed");
        assert_eq!(mem_err.error_code(), "E_LOCKBOX_REPLAY_REFUSED");

        // Second replay via LockboxStore fails closed with LockboxReplayRefused.
        let replay_err = check_and_consume_lockbox(
            &store,
            PoolId::LockboxArena,
            &sha,
            WaveVerdict::NemotronParityConfirmed,
            1_800_000_001,
        )
        .expect_err("second lockbox replay must be refused");
        assert!(matches!(
            replay_err,
            ParityGateError::LockboxReplayRefused { .. }
        ));
        assert_eq!(replay_err.error_code(), "E_LOCKBOX_REPLAY_REFUSED");

        // Direct write_lockbox_exclusive on an already-consumed store also fails closed.
        let direct_err = store
            .write_lockbox_exclusive(&state)
            .expect_err("exclusive write on consumed store must fail closed");
        assert!(matches!(
            direct_err,
            ParityGateError::LockboxReplayRefused { .. }
        ));

        // Pre-populated store fails closed immediately on preflight check.
        let pre_consumed = InMemoryLockboxStore::with_initial(state);
        assert!(matches!(
            check_lockbox_unconsumed(&pre_consumed, PoolId::LockboxArena),
            Err(ParityGateError::LockboxReplayRefused { .. })
        ));

        // Non-lockbox pool rejected by check_and_consume_lockbox.
        let fresh_store = InMemoryLockboxStore::new();
        let bad_pool_err = check_and_consume_lockbox(
            &fresh_store,
            PoolId::ValW1,
            &sha,
            WaveVerdict::Promote,
            1_800_000_002,
        )
        .expect_err("non-lockbox pool must fail closed");
        assert!(matches!(
            bad_pool_err,
            ParityGateError::InvalidParameter { .. }
        ));
    }

    // -----------------------------------------------------------------------
    // 3. Wave Parity Scoreboard Gate Tests
    // -----------------------------------------------------------------------

    #[test]
    fn test_wave_gate_lockbox_parity_confirmed_then_replay_refused() {
        let store = InMemoryLockboxStore::new();
        let tasks = make_48_task_ids();
        let empty_tr = BTreeSet::new();
        let pool_sha = "1234567890abcdef".repeat(4);

        let neon_receipt = NeonReceipt {
            pool_sha256: pool_sha.clone(),
            per_task: make_eval_map(&tasks, 44, &empty_tr),
        };
        let cand_good = make_eval_map(&tasks, 40, &empty_tr);
        let parent_b0 = make_eval_map(&tasks, 20, &empty_tr);
        let placebo_b = make_eval_map(&tasks, 18, &empty_tr);

        let ret_b0 = Retention24Receipt {
            passed: 22,
            truncated_count: 0,
            per_id_ok: (0..24).map(|i| (format!("ret24-{i:02}"), i < 22)).collect(),
        };
        let ret_cand = Retention24Receipt {
            passed: 23,
            truncated_count: 0,
            per_id_ok: (0..24).map(|i| (format!("ret24-{i:02}"), i < 23)).collect(),
        };
        let anc_b0 = V58Anchors16Receipt { passed: 9 };
        let anc_cand = V58Anchors16Receipt { passed: 10 };

        let input = WaveParityGateInput {
            pool_id: PoolId::LockboxArena,
            pool_sha256: &pool_sha,
            wave: 3,
            candidate_results: &cand_good,
            parent_results: Some(&parent_b0),
            placebo_results: Some(&placebo_b),
            neon_receipt: &neon_receipt,
            rule_results: None,
            candidate_retention: Some(&ret_cand),
            parent_retention: Some(&ret_b0),
            candidate_anchors: Some(&anc_cand),
            parent_anchors: Some(&anc_b0),
            target_parity: DEFAULT_TARGET_PARITY,
            alpha: DEFAULT_MCNEMAR_ALPHA,
            lockbox_store: Some(&store),
            now_unix: Some(1_800_000_123),
        };

        let sb = evaluate_wave_parity_gate(&input).expect("first lockbox eval should succeed");
        assert!(sb.promote);
        assert_eq!(sb.verdict, WaveVerdict::NemotronParityConfirmed);
        assert!(sb.verdict.is_promoted());
        assert!(sb.failed_gates.is_empty());
        assert!((sb.parity_ratio - (40.0 / 44.0)).abs() < 1e-12);
        assert!(sb.parity_ratio >= 0.85);
        assert!(sb.vs_parent.as_ref().is_some_and(|v| v.significant && v.net_gain == 20));
        assert!(sb.vs_placebo.as_ref().is_some_and(|v| v.significant && v.net_gain == 22));
        assert!(sb.lockbox_state.is_some());

        // Second replay of LOCKBOX_ARENA MUST fail closed.
        let err = evaluate_wave_parity_gate(&input).expect_err("second lockbox replay must fail");
        assert!(matches!(err, ParityGateError::LockboxReplayRefused { .. }));
        assert_eq!(err.error_code(), "E_LOCKBOX_REPLAY_REFUSED");
    }

    #[test]
    fn test_wave_gate_pool_sha_mismatch_refused_without_burning_lockbox() {
        let store = InMemoryLockboxStore::new();
        let tasks = make_48_task_ids();
        let empty_tr = BTreeSet::new();

        let neon_receipt = NeonReceipt {
            pool_sha256: "b".repeat(64),
            per_task: make_eval_map(&tasks, 44, &empty_tr),
        };
        let cand_good = make_eval_map(&tasks, 40, &empty_tr);

        let err = evaluate_wave_parity_gate(&WaveParityGateInput {
            pool_id: PoolId::LockboxArena,
            pool_sha256: &"a".repeat(64),
            wave: 3,
            candidate_results: &cand_good,
            parent_results: None,
            placebo_results: None,
            neon_receipt: &neon_receipt,
            rule_results: None,
            candidate_retention: None,
            parent_retention: None,
            candidate_anchors: None,
            parent_anchors: None,
            target_parity: DEFAULT_TARGET_PARITY,
            alpha: DEFAULT_MCNEMAR_ALPHA,
            lockbox_store: Some(&store),
            now_unix: Some(1_800_000_000),
        })
        .expect_err("mismatched pool_sha256 must fail closed");

        assert!(matches!(err, ParityGateError::PoolShaMismatch { .. }));
        assert_eq!(err.error_code(), "E_NEON_RECEIPT_POOL_MISMATCH");
        // Must NOT have burned the lockbox store on validation failure.
        assert!(store.read_lockbox().expect("read store").is_none());
    }

    #[test]
    fn test_wave_gate_truncation_per_domain_and_pooled_caps() {
        let tasks = make_48_task_ids();
        let pool_sha = "c".repeat(64);
        let empty_tr = BTreeSet::new();

        let neon_receipt = NeonReceipt {
            pool_sha256: pool_sha.clone(),
            per_task: make_eval_map(&tasks, 44, &empty_tr),
        };
        let parent_b0 = make_eval_map(&tasks, 20, &empty_tr);
        let placebo_b = make_eval_map(&tasks, 18, &empty_tr);

        // 2/12 truncated in ONE domain (even though pooled = 2/48 = 4.17% <= 5%) -> MUST HOLD!
        let two_same_dom: BTreeSet<String> = [tasks[0].0.clone(), tasks[1].0.clone()].into();
        let cand_dom_breach = make_eval_map(&tasks, 42, &two_same_dom);

        let sb_dom = evaluate_wave_parity_gate(&WaveParityGateInput {
            pool_id: PoolId::ValW1,
            pool_sha256: &pool_sha,
            wave: 1,
            candidate_results: &cand_dom_breach,
            parent_results: Some(&parent_b0),
            placebo_results: Some(&placebo_b),
            neon_receipt: &neon_receipt,
            rule_results: None,
            candidate_retention: None,
            parent_retention: None,
            candidate_anchors: None,
            parent_anchors: None,
            target_parity: DEFAULT_TARGET_PARITY,
            alpha: DEFAULT_MCNEMAR_ALPHA,
            lockbox_store: None,
            now_unix: None,
        })
        .expect("scoring should succeed");
        assert!(!sb_dom.promote);
        assert_eq!(sb_dom.verdict, WaveVerdict::Hold);
        assert!(sb_dom.failed_gates.contains(&WaveGateFailure::TruncationCapExceeded));
        assert_eq!(sb_dom.per_domain_trunc_exceeded, vec![ArenaDomain::LatestNobleNssaKernels]);

        // 3/48 pooled truncation (1 each in 3 domains -> per-domain <= 1/12, pooled = 6.25% > 5%) -> MUST HOLD!
        let three_diff_dom: BTreeSet<String> = [
            tasks[0].0.clone(),
            tasks[12].0.clone(),
            tasks[24].0.clone(),
        ]
        .into();
        let cand_pool_breach = make_eval_map(&tasks, 42, &three_diff_dom);
        let sb_pool = evaluate_wave_parity_gate(&WaveParityGateInput {
            pool_id: PoolId::ValW1,
            pool_sha256: &pool_sha,
            wave: 1,
            candidate_results: &cand_pool_breach,
            parent_results: Some(&parent_b0),
            placebo_results: Some(&placebo_b),
            neon_receipt: &neon_receipt,
            rule_results: None,
            candidate_retention: None,
            parent_retention: None,
            candidate_anchors: None,
            parent_anchors: None,
            target_parity: DEFAULT_TARGET_PARITY,
            alpha: DEFAULT_MCNEMAR_ALPHA,
            lockbox_store: None,
            now_unix: None,
        })
        .expect("scoring should succeed");
        assert!(!sb_pool.promote);
        assert_eq!(sb_pool.verdict, WaveVerdict::Hold);
        assert!(sb_pool.per_domain_trunc_exceeded.is_empty());
        assert!(sb_pool.failed_gates.contains(&WaveGateFailure::TruncationCapExceeded));

        // 2/48 pooled truncation across 2 domains (1/12 each, 4.17% pooled) -> PROMOTE!
        let two_diff_dom: BTreeSet<String> = [tasks[0].0.clone(), tasks[12].0.clone()].into();
        let cand_ok = make_eval_map(&tasks, 42, &two_diff_dom);
        let sb_ok = evaluate_wave_parity_gate(&WaveParityGateInput {
            pool_id: PoolId::ValW1,
            pool_sha256: &pool_sha,
            wave: 1,
            candidate_results: &cand_ok,
            parent_results: Some(&parent_b0),
            placebo_results: Some(&placebo_b),
            neon_receipt: &neon_receipt,
            rule_results: None,
            candidate_retention: None,
            parent_retention: None,
            candidate_anchors: None,
            parent_anchors: None,
            target_parity: DEFAULT_TARGET_PARITY,
            alpha: DEFAULT_MCNEMAR_ALPHA,
            lockbox_store: None,
            now_unix: None,
        })
        .expect("scoring should succeed");
        assert!(sb_ok.promote);
        assert_eq!(sb_ok.verdict, WaveVerdict::Promote);
    }

    #[test]
    fn test_wave_gate_retention_and_anchor_zero_net_regression() {
        let tasks = make_48_task_ids();
        let pool_sha = "d".repeat(64);
        let empty_tr = BTreeSet::new();

        let neon_receipt = NeonReceipt {
            pool_sha256: pool_sha.clone(),
            per_task: make_eval_map(&tasks, 44, &empty_tr),
        };
        let cand_good = make_eval_map(&tasks, 40, &empty_tr);
        let parent_b0 = make_eval_map(&tasks, 20, &empty_tr);
        let placebo_b = make_eval_map(&tasks, 18, &empty_tr);

        let ret_b0 = Retention24Receipt {
            passed: 22,
            truncated_count: 0,
            per_id_ok: (0..24).map(|i| (format!("ret24-{i:02}"), i < 22)).collect(),
        };
        // Candidate has SAME total passed (22 >= 22), but 2 paired losses (lost 0 & 1, gained 22 & 23)!
        let ret_two_paired_losses = Retention24Receipt {
            passed: 22,
            truncated_count: 0,
            per_id_ok: (0..24)
                .map(|i| (format!("ret24-{i:02}"), (2..24).contains(&i)))
                .collect(),
        };

        let sb = evaluate_wave_parity_gate(&WaveParityGateInput {
            pool_id: PoolId::ValW1,
            pool_sha256: &pool_sha,
            wave: 1,
            candidate_results: &cand_good,
            parent_results: Some(&parent_b0),
            placebo_results: Some(&placebo_b),
            neon_receipt: &neon_receipt,
            rule_results: None,
            candidate_retention: Some(&ret_two_paired_losses),
            parent_retention: Some(&ret_b0),
            candidate_anchors: Some(&V58Anchors16Receipt { passed: 8 }),
            parent_anchors: Some(&V58Anchors16Receipt { passed: 9 }),
            target_parity: DEFAULT_TARGET_PARITY,
            alpha: DEFAULT_MCNEMAR_ALPHA,
            lockbox_store: None,
            now_unix: None,
        })
        .expect("scoring should succeed");

        assert!(!sb.promote);
        assert_eq!(sb.verdict, WaveVerdict::Hold);
        assert!(sb.failed_gates.contains(&WaveGateFailure::RetentionRegression));
        assert!(sb.failed_gates.contains(&WaveGateFailure::AnchorRegression));
        assert_eq!(
            sb.retention
                .held_out_retention_24
                .as_ref()
                .map(|r| r.paired_losses),
            Some(2)
        );
    }

    #[test]
    fn test_wave0_rule_kill_void_rule_solvable_and_calibrated_pass() {
        let tasks = make_48_task_ids();
        let pool_sha = "e".repeat(64);
        let empty_tr = BTreeSet::new();

        let neon_receipt = NeonReceipt {
            pool_sha256: pool_sha.clone(),
            per_task: make_eval_map(&tasks, 42, &empty_tr),
        };
        let b0_mid = make_eval_map(&tasks, 20, &empty_tr); // 41.67% inside [15%, 65%]

        // 13/48 = 27.08% > 25% -> VoidRuleSolvable!
        let rule_too_strong = make_eval_map(&tasks, 13, &empty_tr);
        let sb_void = evaluate_wave_parity_gate(&WaveParityGateInput {
            pool_id: PoolId::ValW0,
            pool_sha256: &pool_sha,
            wave: 0,
            candidate_results: &b0_mid,
            parent_results: None,
            placebo_results: None,
            neon_receipt: &neon_receipt,
            rule_results: Some(&rule_too_strong),
            candidate_retention: None,
            parent_retention: None,
            candidate_anchors: None,
            parent_anchors: None,
            target_parity: DEFAULT_TARGET_PARITY,
            alpha: DEFAULT_MCNEMAR_ALPHA,
            lockbox_store: None,
            now_unix: None,
        })
        .expect("wave 0 scoring should succeed");
        assert!(!sb_void.promote);
        assert_eq!(sb_void.verdict, WaveVerdict::VoidRuleSolvable);
        assert!(sb_void.failed_gates.contains(&WaveGateFailure::VoidRuleSolvable));

        // 12/48 = exact 25% boundary <= 25% -> passes Wave-0 calibration!
        let rule_boundary_ok = make_eval_map(&tasks, 12, &empty_tr);
        let sb_ok = evaluate_wave_parity_gate(&WaveParityGateInput {
            pool_id: PoolId::ValW0,
            pool_sha256: &pool_sha,
            wave: 0,
            candidate_results: &b0_mid,
            parent_results: None,
            placebo_results: None,
            neon_receipt: &neon_receipt,
            rule_results: Some(&rule_boundary_ok),
            candidate_retention: None,
            parent_retention: None,
            candidate_anchors: None,
            parent_anchors: None,
            target_parity: DEFAULT_TARGET_PARITY,
            alpha: DEFAULT_MCNEMAR_ALPHA,
            lockbox_store: None,
            now_unix: None,
        })
        .expect("wave 0 boundary should succeed");
        assert!(sb_ok.promote);
        assert_eq!(sb_ok.verdict, WaveVerdict::Wave0Calibrated);
        assert_eq!(sb_ok.verdict.as_str(), "WAVE0_CALIBRATED");
        assert!(!sb_ok.verdict.is_promoted());
        assert_eq!(
            serde_json::to_string(&sb_ok.verdict).expect("serialize Wave0Calibrated"),
            "\"WAVE0_CALIBRATED\""
        );
        assert!(sb_ok.difficulty_band.as_ref().is_some_and(|d| d.passed));
    }

    #[test]
    fn test_wave_gate_requires_both_parent_and_placebo_significance() {
        let tasks = make_48_task_ids();
        let pool_sha = "f".repeat(64);
        let empty_tr = BTreeSet::new();

        let neon_receipt = NeonReceipt {
            pool_sha256: pool_sha.clone(),
            per_task: make_eval_map(&tasks, 44, &empty_tr),
        };
        let cand = make_eval_map(&tasks, 30, &empty_tr);
        let parent_weak = make_eval_map(&tasks, 15, &empty_tr); // beats parent strongly (15 wins, 0 losses)
        let placebo_close = make_eval_map(&tasks, 26, &empty_tr); // only 4 wins, 0 losses -> p = 1/16 = 0.0625 >= 0.025!

        let sb = evaluate_wave_parity_gate(&WaveParityGateInput {
            pool_id: PoolId::ValW1,
            pool_sha256: &pool_sha,
            wave: 1,
            candidate_results: &cand,
            parent_results: Some(&parent_weak),
            placebo_results: Some(&placebo_close),
            neon_receipt: &neon_receipt,
            rule_results: None,
            candidate_retention: None,
            parent_retention: None,
            candidate_anchors: None,
            parent_anchors: None,
            target_parity: DEFAULT_TARGET_PARITY,
            alpha: DEFAULT_MCNEMAR_ALPHA,
            lockbox_store: None,
            now_unix: None,
        })
        .expect("scoring should succeed");

        assert!(!sb.promote);
        assert_eq!(sb.verdict, WaveVerdict::Hold);
        assert!(sb.vs_parent.as_ref().is_some_and(|v| v.significant));
        assert!(sb.vs_placebo.as_ref().is_some_and(|v| !v.significant));
        assert_eq!(sb.failed_gates, vec![WaveGateFailure::FailedPlaceboControl]);
    }

    // -----------------------------------------------------------------------
    // 4. Shift-Left `DEV_HOLD` Stratified Split & Fast-Fail Gate Tests
    // -----------------------------------------------------------------------

    #[test]
    fn test_dev_hold_stratified_split_144_train_16_hold_zero_overlap_and_seal() {
        let dev_tasks = make_synthetic_dev_pool("DEV_W1", 40);
        assert_eq!(dev_tasks.len(), 160);

        let res1 = split_dev_pool_stratified(&dev_tasks, DEFAULT_HOLD_PER_DOMAIN, DEFAULT_SPLIT_SEED)
            .expect("valid DEV_W1 split");
        let mut reversed = dev_tasks.clone();
        reversed.reverse();
        let res2 = split_dev_pool_stratified(&reversed, DEFAULT_HOLD_PER_DOMAIN, DEFAULT_SPLIT_SEED)
            .expect("order-invariant split");

        assert_eq!(res1.dev_train.len(), 144);
        assert_eq!(res1.dev_hold.len(), 16);
        assert_eq!(res1.manifest, res2.manifest);
        assert_eq!(res1.manifest_sha256, res2.manifest_sha256);
        assert!(res1.manifest.overlap_ok);
        assert!(res1.manifest.overlap_counts.is_zero());
        assert_eq!(res1.manifest.source_pool_id, "DEV_W1");
        assert_eq!(res1.manifest.dev_train_pool_id, "DEV_W1_TRAIN");
        assert_eq!(res1.manifest.dev_hold_pool_id, "DEV_W1_HOLD");

        for dom in ArenaDomain::ALL {
            assert_eq!(res1.manifest.domain_counts_train.get(&dom), Some(&36));
            assert_eq!(res1.manifest.domain_counts_hold.get(&dom), Some(&4));
        }

        // Verify SHA-256 seal & tamper detection.
        assert!(verify_split_manifest_seal(&res1.manifest));
        let mut tampered = res1.manifest.clone();
        tampered.seed = 999_999;
        assert!(!verify_split_manifest_seal(&tampered));

        // Distinct seed changes selection while preserving exact counts.
        let res_other =
            split_dev_pool_stratified(&dev_tasks, DEFAULT_HOLD_PER_DOMAIN, DEFAULT_SPLIT_SEED + 1)
                .expect("distinct seed split");
        assert_eq!(res_other.dev_hold.len(), 16);
        assert_ne!(res_other.manifest.dev_hold_task_ids, res1.manifest.dev_hold_task_ids);
    }

    #[test]
    fn test_dev_hold_split_refuses_non_dev_pools_and_overlaps() {
        for bad_pool in ["VAL_W0", "VAL_W1", "LOCKBOX_ARENA", ""] {
            let tasks = make_synthetic_dev_pool(bad_pool, 6);
            let err = split_dev_pool_stratified(&tasks, 2, DEFAULT_SPLIT_SEED)
                .expect_err("non-DEV pool must be refused");
            assert!(matches!(err, ParityGateError::NonDevPoolForbidden { .. }));
            assert_eq!(err.error_code(), "E_DEV_HOLD_NON_DEV_FORBIDDEN");
        }

        // Mixed DEV + VAL single corrupted task refused fail-closed.
        let mut mixed = make_synthetic_dev_pool("DEV_W1", 6);
        mixed[0].pool_id = "VAL_W1".to_owned();
        let err_mix = split_dev_pool_stratified(&mixed, 2, DEFAULT_SPLIT_SEED)
            .expect_err("mixed pool must fail");
        assert!(matches!(
            err_mix,
            ParityGateError::NonDevPoolForbidden { .. }
        ));

        // Duplicate symbol_name inside source pool refused fail-closed.
        let mut dup_sym = make_synthetic_dev_pool("DEV_W1", 6);
        dup_sym[1].symbol_name = dup_sym[0].symbol_name.clone();
        let err_sym = split_dev_pool_stratified(&dup_sym, 2, DEFAULT_SPLIT_SEED)
            .expect_err("duplicate symbol must fail");
        assert!(matches!(
            err_sym,
            ParityGateError::OverlapDetected {
                symbol_overlaps: 1,
                ..
            }
        ));

        // Duplicate prompt hash inside source pool refused fail-closed.
        let mut dup_ph = make_synthetic_dev_pool("DEV_W1", 6);
        dup_ph[2].normalized_prompt_sha256 = dup_ph[0].normalized_prompt_sha256.clone();
        let err_ph = split_dev_pool_stratified(&dup_ph, 2, DEFAULT_SPLIT_SEED)
            .expect_err("duplicate prompt hash must fail");
        assert!(matches!(
            err_ph,
            ParityGateError::OverlapDetected {
                prompt_hash_overlaps: 1,
                ..
            }
        ));

        // Empty pool & invalid hold_per_domain.
        assert!(matches!(
            split_dev_pool_stratified(&[], 4, DEFAULT_SPLIT_SEED),
            Err(ParityGateError::EmptyPool { .. })
        ));
        let valid = make_synthetic_dev_pool("DEV_W1", 6);
        assert!(matches!(
            split_dev_pool_stratified(&valid, 6, DEFAULT_SPLIT_SEED),
            Err(ParityGateError::InvalidSplitConfig { .. })
        ));
    }

    #[test]
    fn test_dev_hold_gate_proceed_and_all_fast_fail_red_team_cases() {
        let cfg = DevHoldGateConfig::default();

        // 1. Proceed when net_gain >= 3, hard_domain_cand_passed >= 1, trunc <= 5%.
        let (b0_ok, cand_ok) = make_dev_hold_maps(
            &[
                (ArenaDomain::TritonBlackwellKernels, 0),
                (ArenaDomain::MultifilePythonBugfix, 2),
                (ArenaDomain::SystemsAndMetaPolicy, 2),
                (ArenaDomain::LatestNobleNssaKernels, 0),
            ],
            &[
                (ArenaDomain::TritonBlackwellKernels, 1),
                (ArenaDomain::MultifilePythonBugfix, 3),
                (ArenaDomain::SystemsAndMetaPolicy, 3),
                (ArenaDomain::LatestNobleNssaKernels, 0),
            ],
            4,
            &[],
        );
        let rcpt = evaluate_dev_hold_gate(&b0_ok, &cand_ok, "DEV_W1_HOLD", &cfg)
            .expect("valid DEV_HOLD gate");
        assert_eq!(rcpt.decision, DevHoldDecision::ProceedToPlaceboAndVal);
        assert!(rcpt.proceed);
        assert!(rcpt.failure_reasons.is_empty());
        assert_eq!(rcpt.net_gain, 3);
        assert_eq!(rcpt.hard_domain_cand_passed, 1);
        assert!(verify_dev_hold_receipt_seal(&rcpt));

        let mut tampered_rcpt = rcpt.clone();
        tampered_rcpt.net_gain = 99;
        assert!(!verify_dev_hold_receipt_seal(&tampered_rcpt));

        // 2. Fast-fail on low net gain (+2 < 3).
        let (b0_low, cand_low) = make_dev_hold_maps(
            &[
                (ArenaDomain::TritonBlackwellKernels, 1),
                (ArenaDomain::MultifilePythonBugfix, 2),
                (ArenaDomain::SystemsAndMetaPolicy, 2),
                (ArenaDomain::LatestNobleNssaKernels, 1),
            ],
            &[
                (ArenaDomain::TritonBlackwellKernels, 2),
                (ArenaDomain::MultifilePythonBugfix, 2),
                (ArenaDomain::SystemsAndMetaPolicy, 3),
                (ArenaDomain::LatestNobleNssaKernels, 1),
            ],
            4,
            &[],
        );
        let r_low = evaluate_dev_hold_gate(&b0_low, &cand_low, "DEV_W1_HOLD", &cfg)
            .expect("low gain should return fast fail");
        assert_eq!(r_low.decision, DevHoldDecision::FastFailNoLearning);
        assert!(!r_low.proceed);
        assert_eq!(r_low.failure_reasons, vec![DevHoldFailureReason::NetGainBelowMin]);

        // 3. Fast-fail on 0 hard-domain passes even with +4 easy-domain gain.
        let (b0_easy, cand_easy) = make_dev_hold_maps(
            &[
                (ArenaDomain::MultifilePythonBugfix, 1),
                (ArenaDomain::SystemsAndMetaPolicy, 1),
            ],
            &[
                (ArenaDomain::MultifilePythonBugfix, 3),
                (ArenaDomain::SystemsAndMetaPolicy, 3),
            ],
            4,
            &[],
        );
        let r_easy = evaluate_dev_hold_gate(&b0_easy, &cand_easy, "DEV_W1_HOLD", &cfg)
            .expect("zero hard passes should return fast fail");
        assert_eq!(r_easy.decision, DevHoldDecision::FastFailNoLearning);
        assert!(!r_easy.proceed);
        assert_eq!(
            r_easy.failure_reasons,
            vec![DevHoldFailureReason::HardDomainPassesBelowMin]
        );

        // 4. Fast-fail on truncation breach (1/16 = 0.0625 > 0.05).
        let (b0_tr, cand_tr) = make_dev_hold_maps(
            &[
                (ArenaDomain::MultifilePythonBugfix, 1),
                (ArenaDomain::SystemsAndMetaPolicy, 1),
            ],
            &[
                (ArenaDomain::TritonBlackwellKernels, 2),
                (ArenaDomain::MultifilePythonBugfix, 3),
                (ArenaDomain::SystemsAndMetaPolicy, 3),
                (ArenaDomain::LatestNobleNssaKernels, 2),
            ],
            4,
            &[(ArenaDomain::SystemsAndMetaPolicy, 1)],
        );
        let r_tr = evaluate_dev_hold_gate(&b0_tr, &cand_tr, "DEV_W1_HOLD", &cfg)
            .expect("truncation breach should return fast fail");
        assert_eq!(r_tr.decision, DevHoldDecision::FastFailNoLearning);
        assert!(!r_tr.proceed);
        assert_eq!(
            r_tr.failure_reasons,
            vec![DevHoldFailureReason::CandTruncationAboveMax]
        );

        // 5. Exact 0.05 boundary (1/20 = 0.05 <= 0.05) passes!
        let (b0_b, cand_b) = make_dev_hold_maps(
            &[
                (ArenaDomain::MultifilePythonBugfix, 1),
                (ArenaDomain::SystemsAndMetaPolicy, 1),
            ],
            &[
                (ArenaDomain::TritonBlackwellKernels, 2),
                (ArenaDomain::MultifilePythonBugfix, 3),
                (ArenaDomain::SystemsAndMetaPolicy, 3),
                (ArenaDomain::LatestNobleNssaKernels, 1),
            ],
            5,
            &[(ArenaDomain::MultifilePythonBugfix, 1)],
        );
        let r_b = evaluate_dev_hold_gate(&b0_b, &cand_b, "DEV_W1_HOLD", &cfg)
            .expect("exact 0.05 truncation boundary should proceed");
        assert_eq!(r_b.decision, DevHoldDecision::ProceedToPlaceboAndVal);
        assert!(r_b.proceed);

        // 6. Red-team: non-DEV pool refused fail-closed.
        let err_non_dev = evaluate_dev_hold_gate(&b0_ok, &cand_ok, "VAL_W1", &cfg)
            .expect_err("VAL_W1 must be refused");
        assert!(matches!(
            err_non_dev,
            ParityGateError::NonDevPoolForbidden { .. }
        ));

        // 7. Red-team: missing task ID & domain mismatch refused fail-closed.
        let mut cand_missing = cand_ok.clone();
        let dropped_tid = cand_missing
            .keys()
            .next()
            .cloned()
            .expect("non-empty cand map");
        cand_missing.remove(&dropped_tid);
        assert!(matches!(
            evaluate_dev_hold_gate(&b0_ok, &cand_missing, "DEV_W1_HOLD", &cfg),
            Err(ParityGateError::TaskMismatch { .. })
        ));

        let mut cand_dom_bad = cand_ok.clone();
        if let Some(entry) = cand_dom_bad.get_mut(&dropped_tid) {
            entry.domain = if entry.domain == ArenaDomain::SystemsAndMetaPolicy {
                ArenaDomain::TritonBlackwellKernels
            } else {
                ArenaDomain::SystemsAndMetaPolicy
            };
        }
        assert!(matches!(
            evaluate_dev_hold_gate(&b0_ok, &cand_dom_bad, "DEV_W1_HOLD", &cfg),
            Err(ParityGateError::TaskMismatch { .. })
        ));
    }

    #[test]
    fn test_wave_gate_lockbox_hold_gates_and_json_roundtrip() {
        let store = InMemoryLockboxStore::new();
        let tasks = make_48_task_ids();
        let pool_sha = "9".repeat(64);
        let empty_tr = BTreeSet::new();

        // Neon passes 44/48 (91.67%), candidate passes 30/48 (62.5%, parity = 30/44 = 0.6818 < 0.85),
        // parent passes 24/48 (50.0%, net gain = +6/48 = 12.5pp < 15pp, McNemar p = 1/64 < 0.025).
        let neon_receipt = NeonReceipt {
            pool_sha256: pool_sha.clone(),
            per_task: make_eval_map(&tasks, 44, &empty_tr),
        };
        let cand = make_eval_map(&tasks, 30, &empty_tr);
        let parent = make_eval_map(&tasks, 24, &empty_tr);
        let placebo = make_eval_map(&tasks, 20, &empty_tr);

        let sb = evaluate_wave_parity_gate(&WaveParityGateInput {
            pool_id: PoolId::LockboxArena,
            pool_sha256: &pool_sha,
            wave: 3,
            candidate_results: &cand,
            parent_results: Some(&parent),
            placebo_results: Some(&placebo),
            neon_receipt: &neon_receipt,
            rule_results: None,
            candidate_retention: None,
            parent_retention: None,
            candidate_anchors: None,
            parent_anchors: None,
            target_parity: DEFAULT_TARGET_PARITY,
            alpha: DEFAULT_MCNEMAR_ALPHA,
            lockbox_store: Some(&store),
            now_unix: Some(1_800_000_555),
        })
        .expect("lockbox hold eval should succeed on first run");

        assert!(!sb.promote);
        assert_eq!(sb.verdict, WaveVerdict::Hold);
        assert!(sb.failed_gates.contains(&WaveGateFailure::ParityTargetUnmet));
        assert!(sb.failed_gates.contains(&WaveGateFailure::NetGainBelow15pp));
        assert!(store.read_lockbox().expect("read store").is_some());

        // Even after a HOLD verdict, single-use LOCKBOX_ARENA is consumed and refuses replay!
        let replay = evaluate_wave_parity_gate(&WaveParityGateInput {
            pool_id: PoolId::LockboxArena,
            pool_sha256: &pool_sha,
            wave: 3,
            candidate_results: &cand,
            parent_results: Some(&parent),
            placebo_results: Some(&placebo),
            neon_receipt: &neon_receipt,
            rule_results: None,
            candidate_retention: None,
            parent_retention: None,
            candidate_anchors: None,
            parent_anchors: None,
            target_parity: DEFAULT_TARGET_PARITY,
            alpha: DEFAULT_MCNEMAR_ALPHA,
            lockbox_store: Some(&store),
            now_unix: Some(1_800_000_556),
        })
        .expect_err("replay after HOLD must still fail closed");
        assert!(matches!(
            replay,
            ParityGateError::LockboxReplayRefused { .. }
        ));

        // JSON round-trip check for WaveParityScoreboard and LockboxState.
        let json = serde_json::to_string(&sb).expect("serialize scoreboard");
        let parsed: WaveParityScoreboard =
            serde_json::from_str(&json).expect("deserialize scoreboard");
        assert_eq!(parsed.verdict, WaveVerdict::Hold);
        assert_eq!(parsed.pool_id, PoolId::LockboxArena);
        assert_eq!(parsed.failed_gates, sb.failed_gates);
    }

    #[test]
    fn test_wave0_band_out_of_range_and_neon_low() {
        let tasks = make_48_task_ids();
        let pool_sha = "7".repeat(64);
        let empty_tr = BTreeSet::new();

        // Neon 30/48 = 62.5% < 75%, B0 40/48 = 83.3% > 65%
        let neon_low = NeonReceipt {
            pool_sha256: pool_sha.clone(),
            per_task: make_eval_map(&tasks, 30, &empty_tr),
        };
        let b0_high = make_eval_map(&tasks, 40, &empty_tr);
        let rule_low = make_eval_map(&tasks, 4, &empty_tr);

        let sb = evaluate_wave_parity_gate(&WaveParityGateInput {
            pool_id: PoolId::ValW0,
            pool_sha256: &pool_sha,
            wave: 0,
            candidate_results: &b0_high,
            parent_results: None,
            placebo_results: None,
            neon_receipt: &neon_low,
            rule_results: Some(&rule_low),
            candidate_retention: None,
            parent_retention: None,
            candidate_anchors: None,
            parent_anchors: None,
            target_parity: DEFAULT_TARGET_PARITY,
            alpha: DEFAULT_MCNEMAR_ALPHA,
            lockbox_store: None,
            now_unix: None,
        })
        .expect("wave 0 eval should succeed");

        assert!(!sb.promote);
        assert_eq!(sb.verdict, WaveVerdict::Hold);
        assert!(
            sb.failed_gates
                .contains(&WaveGateFailure::DifficultyBandOutOfRange)
        );
        assert!(
            sb.failed_gates
                .contains(&WaveGateFailure::NeonBaselineTooLow)
        );
        assert!(sb.difficulty_band.as_ref().is_some_and(|d| !d.passed));
    }

    #[test]
    fn test_dev_hold_split_derives_prompt_hash_and_rejects_mixed_dev_pools() {
        let mut tasks = make_synthetic_dev_pool("DEV_W1", 6);
        for task in &mut tasks {
            task.normalized_prompt_sha256.clear();
        }
        let split = split_dev_pool_stratified(&tasks, 2, DEFAULT_SPLIT_SEED)
            .expect("should derive prompt hash from prompt text");
        assert_eq!(split.dev_hold.len(), 8);
        assert!(split
            .dev_hold
            .iter()
            .all(|t| t.normalized_prompt_sha256.len() == 64));
        assert!(verify_split_manifest_seal(&split.manifest));

        // Mixing DEV_W1 and DEV_W2 in one split must fail closed.
        let mut mixed_dev = make_synthetic_dev_pool("DEV_W1", 6);
        mixed_dev[0].pool_id = "DEV_W2".to_owned();
        assert!(matches!(
            split_dev_pool_stratified(&mixed_dev, 2, DEFAULT_SPLIT_SEED),
            Err(ParityGateError::InvalidSplitConfig { .. })
        ));
    }

    #[test]
    fn test_lockbox_arena_without_store_fails_closed() {
        let tasks = make_48_task_ids();
        let pool_sha = "8".repeat(64);
        let empty_tr = BTreeSet::new();
        let neon_receipt = NeonReceipt {
            pool_sha256: pool_sha.clone(),
            per_task: make_eval_map(&tasks, 44, &empty_tr),
        };
        let cand = make_eval_map(&tasks, 40, &empty_tr);
        let parent = make_eval_map(&tasks, 20, &empty_tr);
        let placebo = make_eval_map(&tasks, 18, &empty_tr);

        let err = evaluate_wave_parity_gate(&WaveParityGateInput {
            pool_id: PoolId::LockboxArena,
            pool_sha256: &pool_sha,
            wave: 3,
            candidate_results: &cand,
            parent_results: Some(&parent),
            placebo_results: Some(&placebo),
            neon_receipt: &neon_receipt,
            rule_results: None,
            candidate_retention: None,
            parent_retention: None,
            candidate_anchors: None,
            parent_anchors: None,
            target_parity: DEFAULT_TARGET_PARITY,
            alpha: DEFAULT_MCNEMAR_ALPHA,
            lockbox_store: None,
            now_unix: Some(1_800_000_999),
        })
        .expect_err("LOCKBOX_ARENA with lockbox_store=None MUST fail closed");
        assert!(matches!(err, ParityGateError::LockboxStoreRequired { .. }));
        assert_eq!(err.error_code(), "E_LOCKBOX_STORE_REQUIRED");
    }

    #[test]
    fn test_missing_neon_task_id_or_domain_mismatch_fails_closed_without_burning_lockbox() {
        let store = InMemoryLockboxStore::new();
        let tasks = make_48_task_ids();
        let pool_sha = "6".repeat(64);
        let empty_tr = BTreeSet::new();
        let cand = make_eval_map(&tasks, 40, &empty_tr);
        let parent = make_eval_map(&tasks, 20, &empty_tr);
        let placebo = make_eval_map(&tasks, 18, &empty_tr);

        // Drop one task ID from neon_receipt.per_task -> must fail closed with TaskMismatch.
        let mut neon_missing_map = make_eval_map(&tasks, 44, &empty_tr);
        let dropped_tid = tasks[0].0.clone();
        neon_missing_map.remove(&dropped_tid);
        let neon_missing = NeonReceipt {
            pool_sha256: pool_sha.clone(),
            per_task: neon_missing_map,
        };
        let err_missing = evaluate_wave_parity_gate(&WaveParityGateInput {
            pool_id: PoolId::LockboxArena,
            pool_sha256: &pool_sha,
            wave: 3,
            candidate_results: &cand,
            parent_results: Some(&parent),
            placebo_results: Some(&placebo),
            neon_receipt: &neon_missing,
            rule_results: None,
            candidate_retention: None,
            parent_retention: None,
            candidate_anchors: None,
            parent_anchors: None,
            target_parity: DEFAULT_TARGET_PARITY,
            alpha: DEFAULT_MCNEMAR_ALPHA,
            lockbox_store: Some(&store),
            now_unix: Some(1_800_000_888),
        })
        .expect_err("missing Neon task_id must fail closed");
        assert!(matches!(err_missing, ParityGateError::TaskMismatch { .. }));
        assert!(store.read_lockbox().expect("read store").is_none());

        // Mismatched domain in neon_receipt.per_task -> must also fail closed without burning lockbox.
        let mut neon_bad_dom_map = make_eval_map(&tasks, 44, &empty_tr);
        if let Some(entry) = neon_bad_dom_map.get_mut(&dropped_tid) {
            entry.domain = ArenaDomain::SystemsAndMetaPolicy;
        }
        let neon_bad_dom = NeonReceipt {
            pool_sha256: pool_sha.clone(),
            per_task: neon_bad_dom_map,
        };
        let err_dom = evaluate_wave_parity_gate(&WaveParityGateInput {
            pool_id: PoolId::LockboxArena,
            pool_sha256: &pool_sha,
            wave: 3,
            candidate_results: &cand,
            parent_results: Some(&parent),
            placebo_results: Some(&placebo),
            neon_receipt: &neon_bad_dom,
            rule_results: None,
            candidate_retention: None,
            parent_retention: None,
            candidate_anchors: None,
            parent_anchors: None,
            target_parity: DEFAULT_TARGET_PARITY,
            alpha: DEFAULT_MCNEMAR_ALPHA,
            lockbox_store: Some(&store),
            now_unix: Some(1_800_000_889),
        })
        .expect_err("Neon task domain mismatch must fail closed");
        assert!(matches!(err_dom, ParityGateError::TaskMismatch { .. }));
        assert!(store.read_lockbox().expect("read store").is_none());
    }

    #[test]
    fn test_val_w3_pool_id_roundtrip_and_flags() {
        let serialized = serde_json::to_string(&PoolId::ValW3).expect("serialize ValW3");
        assert_eq!(serialized, "\"VAL_W3\"");
        let parsed: PoolId = serde_json::from_str(&serialized).expect("deserialize ValW3");
        assert_eq!(parsed, PoolId::ValW3);
        assert_eq!(parsed.as_str(), "VAL_W3");
        assert!(!parsed.is_dev());
        assert!(!parsed.is_lockbox());
        assert_eq!(
            resolve_wave_verdict(PoolId::ValW3, 3, true, false),
            WaveVerdict::Promote
        );
    }

    #[test]
    fn test_val_w4_pool_id_roundtrip_and_flags() {
        let serialized = serde_json::to_string(&PoolId::ValW4).expect("serialize ValW4");
        assert_eq!(serialized, "\"VAL_W4\"");
        let parsed: PoolId = serde_json::from_str(&serialized).expect("deserialize ValW4");
        assert_eq!(parsed, PoolId::ValW4);
        assert_eq!(parsed.as_str(), "VAL_W4");
        assert!(!parsed.is_dev());
        assert!(!parsed.is_lockbox());
        assert_eq!(
            resolve_wave_verdict(PoolId::ValW4, 4, true, false),
            WaveVerdict::Promote
        );
    }

    #[test]
    fn test_val_w5_pool_id_roundtrip_and_flags() {
        let serialized = serde_json::to_string(&PoolId::ValW5).expect("serialize ValW5");
        assert_eq!(serialized, "\"VAL_W5\"");
        let parsed: PoolId = serde_json::from_str(&serialized).expect("deserialize ValW5");
        assert_eq!(parsed, PoolId::ValW5);
        assert_eq!(parsed.as_str(), "VAL_W5");
        assert!(!parsed.is_dev());
        assert!(!parsed.is_lockbox());
        assert_eq!(
            resolve_wave_verdict(PoolId::ValW5, 5, true, false),
            WaveVerdict::Promote
        );
    }

    #[test]
    fn test_dev_hold_split_archetype_stratified() {
        let domain_archs: &[(ArenaDomain, &[&str])] = &[
            (
                ArenaDomain::TritonBlackwellKernels,
                &[
                    "fused_rmsnorm",
                    "swiglu_mlp",
                    "flash_attn_causal",
                    "rope_apply",
                    "cross_entropy_fused",
                    "moe_topk_softmax",
                ],
            ),
            (
                ArenaDomain::SystemsAndMetaPolicy,
                &["wal_crc", "token_bucket", "raft_quorum", "ring_sched"],
            ),
            (
                ArenaDomain::MultifilePythonBugfix,
                &[
                    "cache_evict",
                    "dag_topo",
                    "retry_backoff",
                    "semver_range",
                    "rate_limit",
                    "json_patch",
                    "ini_merge",
                    "cron_next",
                ],
            ),
            (
                ArenaDomain::LatestNobleNssaKernels,
                &[
                    "dot_q16",
                    "crc32_fold",
                    "ring_push",
                    "bitvec_scan",
                    "ct_mux",
                    "wal_commit",
                ],
            ),
        ];

        let mut tasks = Vec::new();
        for &(dom, archs) in domain_archs {
            for i in 0..40usize {
                let arch = archs[i % archs.len()];
                let tid = format!("DEV_W2_{}_{i:03}", dom.as_str());
                let prompt = format!("Solve {tid} ({arch}) param={i}");
                tasks.push(DevTaskRecord {
                    task_id: tid.clone(),
                    pool_id: "DEV_W2".to_owned(),
                    domain: dom,
                    symbol_name: format!("sym_{}_{i:03}", dom.as_str()),
                    symbols: Vec::new(),
                    archetype: arch.to_owned(),
                    normalized_prompt_sha256: normalize_prompt_hash(&prompt),
                    prompt,
                });
            }
        }

        let res = split_dev_pool_stratified(&tasks, 6, DEFAULT_SPLIT_SEED)
            .expect("archetype-stratified split must succeed");
        assert!(res.manifest.overlap_ok);
        assert!(res.manifest.overlap_counts.is_zero());
        assert!(verify_split_manifest_seal(&res.manifest));
        assert_eq!(res.dev_hold.len(), 24);
        assert_eq!(res.dev_train.len(), 136);

        // Verify full archetype coverage: 6/6 for 6-archetype domains, 4/4 for 4-archetype domain,
        // and 6/8 distinct archetypes for 8-archetype domain.
        let mut hold_archs_by_dom: BTreeMap<ArenaDomain, BTreeSet<String>> = BTreeMap::new();
        for t in &res.dev_hold {
            hold_archs_by_dom
                .entry(t.domain)
                .or_default()
                .insert(t.archetype.clone());
        }
        assert_eq!(
            hold_archs_by_dom
                .get(&ArenaDomain::TritonBlackwellKernels)
                .map_or(0, BTreeSet::len),
            6
        );
        assert_eq!(
            hold_archs_by_dom
                .get(&ArenaDomain::LatestNobleNssaKernels)
                .map_or(0, BTreeSet::len),
            6
        );
        assert_eq!(
            hold_archs_by_dom
                .get(&ArenaDomain::SystemsAndMetaPolicy)
                .map_or(0, BTreeSet::len),
            4
        );
        assert_eq!(
            hold_archs_by_dom
                .get(&ArenaDomain::MultifilePythonBugfix)
                .map_or(0, BTreeSet::len),
            6
        );

        // Order invariance: reversing and rotating input must yield bit-identical split & manifest.
        let mut permuted = tasks.clone();
        permuted.reverse();
        permuted.rotate_left(17);
        let res_perm = split_dev_pool_stratified(&permuted, 6, DEFAULT_SPLIT_SEED)
            .expect("permuted split must succeed");
        assert_eq!(
            res_perm.manifest.dev_hold_task_ids,
            res.manifest.dev_hold_task_ids
        );
        assert_eq!(res_perm.manifest_sha256, res.manifest_sha256);

        // Backward compatibility when `archetype` is empty (or whitespace-only): exact flat SHA-256 sort.
        let flat_tasks = make_synthetic_dev_pool("DEV_W1", 10);
        let mut ws_tasks = flat_tasks.clone();
        for t in &mut ws_tasks {
            t.archetype = "   ".to_owned();
        }
        let flat_res = split_dev_pool_stratified(&flat_tasks, 4, DEFAULT_SPLIT_SEED)
            .expect("flat split must succeed");
        let ws_res = split_dev_pool_stratified(&ws_tasks, 4, DEFAULT_SPLIT_SEED)
            .expect("whitespace archetype split must match flat split");
        assert_eq!(
            flat_res.manifest.dev_hold_task_ids,
            ws_res.manifest.dev_hold_task_ids
        );
        assert_eq!(flat_res.manifest_sha256, ws_res.manifest_sha256);

        for dom in ArenaDomain::ALL {
            let mut expected: Vec<String> = flat_tasks
                .iter()
                .filter(|t| t.domain == dom)
                .map(|t| t.task_id.clone())
                .collect();
            expected.sort_by_cached_key(|tid| {
                (
                    sha256_hex_bytes(
                        format!("{DEFAULT_SPLIT_SEED}:DEV_W1:{}:{tid}", dom.as_str()).as_bytes(),
                    ),
                    tid.clone(),
                )
            });
            let mut exp_hold: Vec<String> = expected.into_iter().take(4).collect();
            exp_hold.sort();
            let got_hold: Vec<String> = flat_res
                .dev_hold
                .iter()
                .filter(|t| t.domain == dom)
                .map(|t| t.task_id.clone())
                .collect();
            assert_eq!(got_hold, exp_hold);
        }
    }
}

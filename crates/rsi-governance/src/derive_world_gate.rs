//! Derive-the-World Wave 14 (`derive-world-silicon-rsi-continuum`) Preregistered RSI
//! Governance, Weight-Space Lineage, OOD Shrinkage & Single-Use Blind Lockbox Gate.
//!
//! Binds:
//! 1. **Preregistered RSI Governance (`rwkv-clm`)**: frozen pre-Stage-B preregistration
//!    manifest (`PreregistrationFreezeReceipt`, e.g. `Qwen4-RoutedSkill-RSI-v11` vs `frozen_G0`).
//! 2. **Weight-Space OOD Shrinkage (`rwkv-clm`)**: zero-overlap OOD query shrinkage & loss-delta
//!    guard (`OodShrinkageVerdict`).
//! 3. **Inference-Lab Lineage & RoCEv2 Pareto (`inference-lab`)**:
//!    `theta_lineage_screen --verify-lineage`, `spark-rdma-tp` `PhysicalHardware` RoCEv2 Pareto,
//!    and `--verify-live-serve` with negative control (`InferenceLabLineageReceipt`).
//! 4. **Environment-Lab Single-Use Blind Lockbox (`environment-lab`)**:
//!    `python-algo-t4` single-use lockbox emitting `LOCKBOX_SINGLE_USE=UNCONSUMED_VERIFIED|REPLAY_REFUSED`,
//!    failing closed with `E_LOCKBOX_REPLAY_REFUSED` on any replay attempt or pre-consumed token.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::fmt::Write as _;
use thiserror::Error;

/// Canonical schema identifier for Wave 14 RSI governance promotion gate receipts.
pub const RSI_DERIVE_WORLD_GATE_SCHEMA_V1: &str = "rsi-governance.derive-world-gate.v1";

/// Lattice token key for single-use blind lockbox verification.
pub const LOCKBOX_SINGLE_USE_KEY: &str = "LOCKBOX_SINGLE_USE";
/// Lattice token value when an unconsumed single-use blind lockbox passes verification.
pub const LOCKBOX_UNCONSUMED_VERIFIED_VALUE: &str = "UNCONSUMED_VERIFIED";
/// Lattice token value when lockbox replay is detected and refused.
pub const LOCKBOX_REPLAY_REFUSED_VALUE: &str = "REPLAY_REFUSED";
/// Exact Lattice token certifying an unconsumed single-use blind lockbox.
pub const LOCKBOX_SINGLE_USE_UNCONSUMED_TOKEN: &str = "LOCKBOX_SINGLE_USE=UNCONSUMED_VERIFIED";
/// Exact Lattice token certifying a refused blind lockbox replay.
pub const LOCKBOX_SINGLE_USE_REPLAY_REFUSED_TOKEN: &str = "LOCKBOX_SINGLE_USE=REPLAY_REFUSED";
/// Typed error code emitted on any blind lockbox replay attempt (`environment-lab`).
pub const E_LOCKBOX_REPLAY_REFUSED: &str = "E_LOCKBOX_REPLAY_REFUSED";
/// Canonical Wave 14 blind lockbox suite (`environment-lab` K=4 Tier-4).
pub const DEFAULT_LOCKBOX_SUITE: &str = "python-algo-t4";
/// Required RoCEv2 collective sweep hardware class from `inference-lab` `spark-rdma-tp`.
pub const REQUIRED_ROCEV2_HARDWARE_CLASS: &str = "PhysicalHardware";

const PREREG_FREEZE_DOMAIN_V1: &[u8] = b"rsi-governance.derive-world.prereg-freeze.v1\x00";
const OOD_SHRINKAGE_DOMAIN_V1: &[u8] = b"rsi-governance.derive-world.ood-shrinkage.v1\x00";
const INFERENCE_LINEAGE_DOMAIN_V1: &[u8] = b"rsi-governance.derive-world.inference-lineage.v1\x00";
const LOCKBOX_TOMBSTONE_DOMAIN_V1: &[u8] = b"rsi-governance.derive-world.lockbox-tombstone.v1\x00";
const GATE_RECEIPT_DOMAIN_V1: &[u8] = b"rsi-governance.derive-world.gate-receipt.v1\x00";

/// Returns `true` iff `value` is a canonical 64-character lowercase hexadecimal digest.
#[must_use]
pub fn is_canonical_hex64(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
}

fn is_valid_non_empty_text(value: &str) -> bool {
    !value.trim().is_empty() && !value.bytes().any(|b| b.is_ascii_control())
}

fn sha256_hex(hasher: Sha256) -> String {
    let digest = hasher.finalize();
    let mut out = String::with_capacity(64);
    for byte in digest {
        let _ = write!(&mut out, "{byte:02x}");
    }
    out
}

fn push_framed(hasher: &mut Sha256, bytes: &[u8]) {
    let len = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
    hasher.update(len.to_le_bytes());
    hasher.update(bytes);
}

fn push_bool(hasher: &mut Sha256, value: bool) {
    hasher.update([u8::from(value)]);
}

fn push_f64(hasher: &mut Sha256, value: f64) {
    let canonical = if value == 0.0 { 0.0_f64 } else { value };
    hasher.update(canonical.to_bits().to_le_bytes());
}

/// Fail-closed error taxonomy for Wave 14 RSI promotion gating.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum RsiDeriveWorldGateError {
    #[error("{code}: blind lockbox replay refused for suite `{suite_id}` token `{token_id}`: {detail}")]
    LockboxReplayRefused {
        code: &'static str,
        suite_id: String,
        token_id: String,
        detail: String,
    },

    #[error("preregistration not frozen for campaign `{campaign_id}`: {detail}")]
    PreregistrationUnfrozen { campaign_id: String, detail: String },

    #[error("weight-space lineage verification failed: {detail}")]
    BrokenWeightLineage { detail: String },

    #[error("inference-lab RoCEv2 Pareto or live-serve gate failed: {detail}")]
    Rocev2OrLiveServeRejected { detail: String },

    #[error("OOD shrinkage regression rejected candidate: {detail}")]
    OodShrinkageRegression { detail: String },

    #[error("{field} digest mismatch (possible tamper): expected `{expected}`, got `{actual}`")]
    DigestMismatch {
        field: String,
        expected: String,
        actual: String,
    },

    #[error("invalid gate input `{field}`: {detail}")]
    InvalidInput { field: String, detail: String },
}

fn validate_hex64(value: &str, field: &str) -> Result<(), RsiDeriveWorldGateError> {
    if !is_canonical_hex64(value) {
        return Err(RsiDeriveWorldGateError::InvalidInput {
            field: field.to_owned(),
            detail: format!("expected canonical 64-char lowercase hex digest, got `{value}`"),
        });
    }
    Ok(())
}

fn validate_text(value: &str, field: &str) -> Result<(), RsiDeriveWorldGateError> {
    if !is_valid_non_empty_text(value) {
        return Err(RsiDeriveWorldGateError::InvalidInput {
            field: field.to_owned(),
            detail: "must be non-empty printable text".to_owned(),
        });
    }
    Ok(())
}

/// Single-use blind lockbox verification status (`environment-lab` `python-algo-t4`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum LockboxSingleUseStatus {
    UnconsumedVerified,
    ReplayRefused,
}

impl LockboxSingleUseStatus {
    /// Exact value component (`UNCONSUMED_VERIFIED` or `REPLAY_REFUSED`).
    #[must_use]
    pub const fn as_value(self) -> &'static str {
        match self {
            Self::UnconsumedVerified => LOCKBOX_UNCONSUMED_VERIFIED_VALUE,
            Self::ReplayRefused => LOCKBOX_REPLAY_REFUSED_VALUE,
        }
    }

    /// Exact Lattice token (`LOCKBOX_SINGLE_USE=UNCONSUMED_VERIFIED|REPLAY_REFUSED`).
    #[must_use]
    pub const fn as_lattice_token(self) -> &'static str {
        match self {
            Self::UnconsumedVerified => LOCKBOX_SINGLE_USE_UNCONSUMED_TOKEN,
            Self::ReplayRefused => LOCKBOX_SINGLE_USE_REPLAY_REFUSED_TOKEN,
        }
    }

    /// Parse an exact `LOCKBOX_SINGLE_USE=...` Lattice token.
    #[must_use]
    pub fn from_lattice_token(token: &str) -> Option<Self> {
        match token.trim() {
            LOCKBOX_SINGLE_USE_UNCONSUMED_TOKEN => Some(Self::UnconsumedVerified),
            LOCKBOX_SINGLE_USE_REPLAY_REFUSED_TOKEN => Some(Self::ReplayRefused),
            _ => None,
        }
    }

    /// Return `Some(E_LOCKBOX_REPLAY_REFUSED)` when this status refuses replay.
    #[must_use]
    pub const fn error_code(self) -> Option<&'static str> {
        match self {
            Self::UnconsumedVerified => None,
            Self::ReplayRefused => Some(E_LOCKBOX_REPLAY_REFUSED),
        }
    }
}

/// Blind lockbox receipt emitted by `environment-lab` (`python-algo-t4`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BlindLockboxReceipt {
    pub suite_id: String,
    pub lockbox_token_id: String,
    pub lockbox_digest_hex64: String,
    pub status: LockboxSingleUseStatus,
    pub lattice_token: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error_code: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prior_consumed_tombstone_hex64: Option<String>,
}

impl BlindLockboxReceipt {
    /// Fail-closed check ensuring an unconsumed single-use blind lockbox with no replay markers.
    pub fn verify_unconsumed(&self) -> Result<(), RsiDeriveWorldGateError> {
        validate_text(&self.suite_id, "lockbox.suite_id")?;
        validate_text(&self.lockbox_token_id, "lockbox.lockbox_token_id")?;
        validate_hex64(&self.lockbox_digest_hex64, "lockbox.lockbox_digest_hex64")?;

        if self.prior_consumed_tombstone_hex64.is_some() {
            return Err(RsiDeriveWorldGateError::LockboxReplayRefused {
                code: E_LOCKBOX_REPLAY_REFUSED,
                suite_id: self.suite_id.clone(),
                token_id: self.lockbox_token_id.clone(),
                detail: "lockbox already carries a prior consumption tombstone".to_owned(),
            });
        }
        if self.error_code.as_deref() == Some(E_LOCKBOX_REPLAY_REFUSED)
            || self.status == LockboxSingleUseStatus::ReplayRefused
            || self.lattice_token.trim() == LOCKBOX_SINGLE_USE_REPLAY_REFUSED_TOKEN
        {
            return Err(RsiDeriveWorldGateError::LockboxReplayRefused {
                code: E_LOCKBOX_REPLAY_REFUSED,
                suite_id: self.suite_id.clone(),
                token_id: self.lockbox_token_id.clone(),
                detail: format!(
                    "status={:?} lattice_token=`{}` error_code={:?}",
                    self.status, self.lattice_token, self.error_code
                ),
            });
        }
        if let Some(code) = &self.error_code {
            return Err(RsiDeriveWorldGateError::InvalidInput {
                field: "lockbox.error_code".to_owned(),
                detail: format!("unexpected non-empty lockbox error_code `{code}`"),
            });
        }
        if self.lattice_token.trim() != LOCKBOX_SINGLE_USE_UNCONSUMED_TOKEN {
            return Err(RsiDeriveWorldGateError::InvalidInput {
                field: "lockbox.lattice_token".to_owned(),
                detail: format!(
                    "expected `{LOCKBOX_SINGLE_USE_UNCONSUMED_TOKEN}`, got `{}`",
                    self.lattice_token
                ),
            });
        }
        Ok(())
    }
}

/// Receipt proving an RSI campaign preregistration manifest was frozen prior to Stage-B training
/// and evaluated via paired comparisons against the frozen baseline (e.g. `frozen_G0`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PreregistrationFreezeReceipt {
    pub campaign_id: String,
    pub baseline_id: String,
    pub prereg_manifest_sha256: String,
    pub frozen_before_stage_b: bool,
    pub frozen_at_utc: String,
    pub frozen_merkle_root_sha256: String,
    pub paired_wins: u32,
    pub paired_losses: u32,
    pub paired_ties: u32,
    pub receipt_sha256: String,
}

impl PreregistrationFreezeReceipt {
    /// Seal and verify a frozen preregistration receipt.
    #[allow(clippy::too_many_arguments)]
    pub fn seal(
        campaign_id: impl Into<String>,
        baseline_id: impl Into<String>,
        prereg_manifest_sha256: impl Into<String>,
        frozen_before_stage_b: bool,
        frozen_at_utc: impl Into<String>,
        frozen_merkle_root_sha256: impl Into<String>,
        paired_wins: u32,
        paired_losses: u32,
        paired_ties: u32,
    ) -> Result<Self, RsiDeriveWorldGateError> {
        let mut receipt = Self {
            campaign_id: campaign_id.into(),
            baseline_id: baseline_id.into(),
            prereg_manifest_sha256: prereg_manifest_sha256.into(),
            frozen_before_stage_b,
            frozen_at_utc: frozen_at_utc.into(),
            frozen_merkle_root_sha256: frozen_merkle_root_sha256.into(),
            paired_wins,
            paired_losses,
            paired_ties,
            receipt_sha256: String::new(),
        };
        receipt.receipt_sha256 = receipt.compute_digest();
        receipt.verify()?;
        Ok(receipt)
    }

    /// Compute the deterministic domain-separated SHA-256 digest over all fields.
    #[must_use]
    pub fn compute_digest(&self) -> String {
        let mut h = Sha256::new();
        h.update(PREREG_FREEZE_DOMAIN_V1);
        push_framed(&mut h, self.campaign_id.as_bytes());
        push_framed(&mut h, self.baseline_id.as_bytes());
        push_framed(&mut h, self.prereg_manifest_sha256.as_bytes());
        push_bool(&mut h, self.frozen_before_stage_b);
        push_framed(&mut h, self.frozen_at_utc.as_bytes());
        push_framed(&mut h, self.frozen_merkle_root_sha256.as_bytes());
        h.update(self.paired_wins.to_le_bytes());
        h.update(self.paired_losses.to_le_bytes());
        h.update(self.paired_ties.to_le_bytes());
        sha256_hex(h)
    }

    /// Fail-closed verification ensuring pre-Stage-B freeze, non-empty paired evidence,
    /// non-regressing paired win/loss balance, and untampered receipt digest.
    pub fn verify(&self) -> Result<(), RsiDeriveWorldGateError> {
        validate_text(&self.campaign_id, "preregistration.campaign_id")?;
        validate_text(&self.baseline_id, "preregistration.baseline_id")?;
        validate_hex64(
            &self.prereg_manifest_sha256,
            "preregistration.prereg_manifest_sha256",
        )?;
        validate_text(&self.frozen_at_utc, "preregistration.frozen_at_utc")?;
        validate_hex64(
            &self.frozen_merkle_root_sha256,
            "preregistration.frozen_merkle_root_sha256",
        )?;
        validate_hex64(&self.receipt_sha256, "preregistration.receipt_sha256")?;

        if !self.frozen_before_stage_b {
            return Err(RsiDeriveWorldGateError::PreregistrationUnfrozen {
                campaign_id: self.campaign_id.clone(),
                detail: "manifest was not frozen prior to Stage-B training".to_owned(),
            });
        }
        let total_pairs = self
            .paired_wins
            .saturating_add(self.paired_losses)
            .saturating_add(self.paired_ties);
        if total_pairs == 0 {
            return Err(RsiDeriveWorldGateError::PreregistrationUnfrozen {
                campaign_id: self.campaign_id.clone(),
                detail: "zero paired comparisons recorded against frozen baseline".to_owned(),
            });
        }
        if self.paired_wins <= self.paired_losses {
            return Err(RsiDeriveWorldGateError::PreregistrationUnfrozen {
                campaign_id: self.campaign_id.clone(),
                detail: format!(
                    "paired comparisons did not improve over `{}` (wins={} <= losses={})",
                    self.baseline_id, self.paired_wins, self.paired_losses
                ),
            });
        }

        let expected = self.compute_digest();
        if self.receipt_sha256 != expected {
            return Err(RsiDeriveWorldGateError::DigestMismatch {
                field: "preregistration.receipt_sha256".to_owned(),
                expected,
                actual: self.receipt_sha256.clone(),
            });
        }
        Ok(())
    }
}

/// Weight-space hypernet OOD shrinkage verdict on zero-overlap query vectors (`f695930b`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OodShrinkageVerdict {
    pub query_suite: String,
    pub max_allowed_ood_norm_ratio: f64,
    pub observed_ood_norm_ratio: f64,
    pub baseline_ood_loss: f64,
    pub candidate_ood_loss: f64,
    pub max_allowed_ood_loss_delta: f64,
    pub zero_overlap_shrinkage_passed: bool,
    pub verdict_sha256: String,
}

impl OodShrinkageVerdict {
    /// Seal and verify an OOD shrinkage verdict.
    #[allow(clippy::too_many_arguments)]
    pub fn seal(
        query_suite: impl Into<String>,
        max_allowed_ood_norm_ratio: f64,
        observed_ood_norm_ratio: f64,
        baseline_ood_loss: f64,
        candidate_ood_loss: f64,
        max_allowed_ood_loss_delta: f64,
        zero_overlap_shrinkage_passed: bool,
    ) -> Result<Self, RsiDeriveWorldGateError> {
        let mut verdict = Self {
            query_suite: query_suite.into(),
            max_allowed_ood_norm_ratio,
            observed_ood_norm_ratio,
            baseline_ood_loss,
            candidate_ood_loss,
            max_allowed_ood_loss_delta,
            zero_overlap_shrinkage_passed,
            verdict_sha256: String::new(),
        };
        verdict.verdict_sha256 = verdict.compute_digest();
        verdict.verify()?;
        Ok(verdict)
    }

    /// Compute the deterministic domain-separated SHA-256 digest over all verdict fields.
    #[must_use]
    pub fn compute_digest(&self) -> String {
        let mut h = Sha256::new();
        h.update(OOD_SHRINKAGE_DOMAIN_V1);
        push_framed(&mut h, self.query_suite.as_bytes());
        push_f64(&mut h, self.max_allowed_ood_norm_ratio);
        push_f64(&mut h, self.observed_ood_norm_ratio);
        push_f64(&mut h, self.baseline_ood_loss);
        push_f64(&mut h, self.candidate_ood_loss);
        push_f64(&mut h, self.max_allowed_ood_loss_delta);
        push_bool(&mut h, self.zero_overlap_shrinkage_passed);
        sha256_hex(h)
    }

    /// Fail-closed verification enforcing finite bounds, clean zero-overlap OOD norm shrinkage,
    /// bounded OOD loss delta, and untampered verdict digest.
    pub fn verify(&self) -> Result<(), RsiDeriveWorldGateError> {
        validate_text(&self.query_suite, "ood_shrinkage.query_suite")?;
        validate_hex64(&self.verdict_sha256, "ood_shrinkage.verdict_sha256")?;

        for (field, val) in [
            ("max_allowed_ood_norm_ratio", self.max_allowed_ood_norm_ratio),
            ("observed_ood_norm_ratio", self.observed_ood_norm_ratio),
            ("baseline_ood_loss", self.baseline_ood_loss),
            ("candidate_ood_loss", self.candidate_ood_loss),
            ("max_allowed_ood_loss_delta", self.max_allowed_ood_loss_delta),
        ] {
            if !val.is_finite() {
                return Err(RsiDeriveWorldGateError::OodShrinkageRegression {
                    detail: format!("non-finite OOD metric `{field}`={val}"),
                });
            }
        }
        if self.max_allowed_ood_norm_ratio <= 0.0 || self.max_allowed_ood_norm_ratio > 1.0 {
            return Err(RsiDeriveWorldGateError::InvalidInput {
                field: "ood_shrinkage.max_allowed_ood_norm_ratio".to_owned(),
                detail: "must be in (0.0, 1.0]".to_owned(),
            });
        }
        if self.observed_ood_norm_ratio < 0.0
            || self.observed_ood_norm_ratio > self.max_allowed_ood_norm_ratio
        {
            return Err(RsiDeriveWorldGateError::OodShrinkageRegression {
                detail: format!(
                    "observed_ood_norm_ratio={} exceeds max_allowed_ood_norm_ratio={}",
                    self.observed_ood_norm_ratio, self.max_allowed_ood_norm_ratio
                ),
            });
        }
        if self.max_allowed_ood_loss_delta < 0.0 {
            return Err(RsiDeriveWorldGateError::InvalidInput {
                field: "ood_shrinkage.max_allowed_ood_loss_delta".to_owned(),
                detail: "must be >= 0.0".to_owned(),
            });
        }
        let loss_delta = self.candidate_ood_loss - self.baseline_ood_loss;
        if loss_delta > self.max_allowed_ood_loss_delta {
            return Err(RsiDeriveWorldGateError::OodShrinkageRegression {
                detail: format!(
                    "OOD loss regressed by {loss_delta:.6} > allowed {:.6}",
                    self.max_allowed_ood_loss_delta
                ),
            });
        }
        if !self.zero_overlap_shrinkage_passed {
            return Err(RsiDeriveWorldGateError::OodShrinkageRegression {
                detail: "zero_overlap_shrinkage_passed=false".to_owned(),
            });
        }

        let expected = self.compute_digest();
        if self.verdict_sha256 != expected {
            return Err(RsiDeriveWorldGateError::DigestMismatch {
                field: "ood_shrinkage.verdict_sha256".to_owned(),
                expected,
                actual: self.verdict_sha256.clone(),
            });
        }
        Ok(())
    }
}

/// Receipt binding `inference-lab`'s `theta_lineage_screen --verify-lineage`,
/// `spark-rdma-tp` `PhysicalHardware` RoCEv2 Pareto selector, and `--verify-live-serve`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InferenceLabLineageReceipt {
    pub parent_theta_blake3: String,
    pub candidate_theta_blake3: String,
    pub delta_composition_blake3: String,
    pub verify_lineage_passed: bool,
    pub rocev2_hardware_class: String,
    pub rocev2_pareto_digest_blake3: String,
    pub rocev2_pareto_passed: bool,
    pub verify_live_serve_passed: bool,
    pub live_serve_negative_control_passed: bool,
    pub receipt_sha256: String,
}

impl InferenceLabLineageReceipt {
    /// Seal and verify an `inference-lab` lineage, RoCEv2 Pareto, and live-serve receipt.
    #[allow(clippy::too_many_arguments)]
    pub fn seal(
        parent_theta_blake3: impl Into<String>,
        candidate_theta_blake3: impl Into<String>,
        delta_composition_blake3: impl Into<String>,
        verify_lineage_passed: bool,
        rocev2_hardware_class: impl Into<String>,
        rocev2_pareto_digest_blake3: impl Into<String>,
        rocev2_pareto_passed: bool,
        verify_live_serve_passed: bool,
        live_serve_negative_control_passed: bool,
    ) -> Result<Self, RsiDeriveWorldGateError> {
        let mut receipt = Self {
            parent_theta_blake3: parent_theta_blake3.into(),
            candidate_theta_blake3: candidate_theta_blake3.into(),
            delta_composition_blake3: delta_composition_blake3.into(),
            verify_lineage_passed,
            rocev2_hardware_class: rocev2_hardware_class.into(),
            rocev2_pareto_digest_blake3: rocev2_pareto_digest_blake3.into(),
            rocev2_pareto_passed,
            verify_live_serve_passed,
            live_serve_negative_control_passed,
            receipt_sha256: String::new(),
        };
        receipt.receipt_sha256 = receipt.compute_digest();
        receipt.verify()?;
        Ok(receipt)
    }

    /// Compute the deterministic domain-separated SHA-256 digest over all fields.
    #[must_use]
    pub fn compute_digest(&self) -> String {
        let mut h = Sha256::new();
        h.update(INFERENCE_LINEAGE_DOMAIN_V1);
        push_framed(&mut h, self.parent_theta_blake3.as_bytes());
        push_framed(&mut h, self.candidate_theta_blake3.as_bytes());
        push_framed(&mut h, self.delta_composition_blake3.as_bytes());
        push_bool(&mut h, self.verify_lineage_passed);
        push_framed(&mut h, self.rocev2_hardware_class.as_bytes());
        push_framed(&mut h, self.rocev2_pareto_digest_blake3.as_bytes());
        push_bool(&mut h, self.rocev2_pareto_passed);
        push_bool(&mut h, self.verify_live_serve_passed);
        push_bool(&mut h, self.live_serve_negative_control_passed);
        sha256_hex(h)
    }

    /// Fail-closed verification enforcing `theta_lineage_screen --verify-lineage`,
    /// `PhysicalHardware` RoCEv2 Pareto, `--verify-live-serve` + negative control,
    /// and untampered receipt digest.
    pub fn verify(&self) -> Result<(), RsiDeriveWorldGateError> {
        validate_hex64(
            &self.parent_theta_blake3,
            "inference_lineage.parent_theta_blake3",
        )?;
        validate_hex64(
            &self.candidate_theta_blake3,
            "inference_lineage.candidate_theta_blake3",
        )?;
        validate_hex64(
            &self.delta_composition_blake3,
            "inference_lineage.delta_composition_blake3",
        )?;
        validate_hex64(
            &self.rocev2_pareto_digest_blake3,
            "inference_lineage.rocev2_pareto_digest_blake3",
        )?;
        validate_hex64(&self.receipt_sha256, "inference_lineage.receipt_sha256")?;

        if !self.verify_lineage_passed {
            return Err(RsiDeriveWorldGateError::BrokenWeightLineage {
                detail: "theta_lineage_screen --verify-lineage failed".to_owned(),
            });
        }
        if self.parent_theta_blake3 == self.candidate_theta_blake3 {
            return Err(RsiDeriveWorldGateError::BrokenWeightLineage {
                detail: "candidate_theta_blake3 must advance from parent_theta_blake3".to_owned(),
            });
        }
        if self.rocev2_hardware_class != REQUIRED_ROCEV2_HARDWARE_CLASS {
            return Err(RsiDeriveWorldGateError::Rocev2OrLiveServeRejected {
                detail: format!(
                    "spark-rdma-tp hardware class `{}` != required `{REQUIRED_ROCEV2_HARDWARE_CLASS}`",
                    self.rocev2_hardware_class
                ),
            });
        }
        if !self.rocev2_pareto_passed {
            return Err(RsiDeriveWorldGateError::Rocev2OrLiveServeRejected {
                detail: "spark-rdma-tp PhysicalHardware RoCEv2 Pareto gate failed".to_owned(),
            });
        }
        if !self.verify_live_serve_passed || !self.live_serve_negative_control_passed {
            return Err(RsiDeriveWorldGateError::Rocev2OrLiveServeRejected {
                detail: format!(
                    "--verify-live-serve failed (live_serve={}, negative_control={})",
                    self.verify_live_serve_passed, self.live_serve_negative_control_passed
                ),
            });
        }

        let expected = self.compute_digest();
        if self.receipt_sha256 != expected {
            return Err(RsiDeriveWorldGateError::DigestMismatch {
                field: "inference_lineage.receipt_sha256".to_owned(),
                expected,
                actual: self.receipt_sha256.clone(),
            });
        }
        Ok(())
    }
}

/// Complete input bundle evaluated by [`RsiDeriveWorldGateV1`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RsiDeriveWorldGateInput {
    pub candidate_id: String,
    pub compiled_skill_manifest_sha256: String,
    pub preregistration: PreregistrationFreezeReceipt,
    pub ood_shrinkage: OodShrinkageVerdict,
    pub inference_lineage: InferenceLabLineageReceipt,
    pub lockbox: BlindLockboxReceipt,
}

/// Sealed Wave 14 RSI promotion receipt proving preregistration freeze, OOD shrinkage,
/// `inference-lab` weight-space lineage + RoCEv2 Pareto + live-serve, and single-use
/// `environment-lab` blind lockbox consumption.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RsiDeriveWorldGateV1 {
    pub schema_version: String,
    pub candidate_id: String,
    pub campaign_id: String,
    pub parent_theta_blake3: String,
    pub candidate_theta_blake3: String,
    pub compiled_skill_manifest_sha256: String,
    pub prereg_manifest_sha256: String,
    pub lockbox_suite_id: String,
    pub lockbox_token_id: String,
    pub lockbox_status: LockboxSingleUseStatus,
    pub lockbox_lattice_token: String,
    pub lockbox_consumed_tombstone_sha256: String,
    pub ood_shrinkage_verdict_sha256: String,
    pub inference_lineage_receipt_sha256: String,
    pub gate_receipt_sha256: String,
}

impl RsiDeriveWorldGateV1 {
    /// Compute the deterministic single-use blind lockbox consumption tombstone.
    #[must_use]
    pub fn compute_lockbox_tombstone(
        candidate_id: &str,
        candidate_theta_blake3: &str,
        lockbox: &BlindLockboxReceipt,
    ) -> String {
        let mut h = Sha256::new();
        h.update(LOCKBOX_TOMBSTONE_DOMAIN_V1);
        push_framed(&mut h, candidate_id.as_bytes());
        push_framed(&mut h, candidate_theta_blake3.as_bytes());
        push_framed(&mut h, lockbox.suite_id.as_bytes());
        push_framed(&mut h, lockbox.lockbox_token_id.as_bytes());
        push_framed(&mut h, lockbox.lockbox_digest_hex64.as_bytes());
        sha256_hex(h)
    }

    /// Recompute the domain-separated SHA-256 digest sealing this gate receipt.
    #[must_use]
    pub fn compute_digest(&self) -> String {
        let mut h = Sha256::new();
        h.update(GATE_RECEIPT_DOMAIN_V1);
        push_framed(&mut h, self.schema_version.as_bytes());
        push_framed(&mut h, self.candidate_id.as_bytes());
        push_framed(&mut h, self.campaign_id.as_bytes());
        push_framed(&mut h, self.parent_theta_blake3.as_bytes());
        push_framed(&mut h, self.candidate_theta_blake3.as_bytes());
        push_framed(&mut h, self.compiled_skill_manifest_sha256.as_bytes());
        push_framed(&mut h, self.prereg_manifest_sha256.as_bytes());
        push_framed(&mut h, self.lockbox_suite_id.as_bytes());
        push_framed(&mut h, self.lockbox_token_id.as_bytes());
        push_framed(&mut h, self.lockbox_status.as_value().as_bytes());
        push_framed(&mut h, self.lockbox_lattice_token.as_bytes());
        push_framed(&mut h, self.lockbox_consumed_tombstone_sha256.as_bytes());
        push_framed(&mut h, self.ood_shrinkage_verdict_sha256.as_bytes());
        push_framed(&mut h, self.inference_lineage_receipt_sha256.as_bytes());
        sha256_hex(h)
    }

    /// Evaluate all Wave 14 RSI promotion invariants fail-closed and emit a sealed receipt.
    pub fn evaluate(input: &RsiDeriveWorldGateInput) -> Result<Self, RsiDeriveWorldGateError> {
        validate_text(&input.candidate_id, "candidate_id")?;
        validate_hex64(
            &input.compiled_skill_manifest_sha256,
            "compiled_skill_manifest_sha256",
        )?;

        // 1. Single-use blind lockbox anti-replay gate (highest priority fail-closed check).
        input.lockbox.verify_unconsumed()?;
        // 2. Preregistration freeze & paired-comparison governance.
        input.preregistration.verify()?;
        // 3. Weight-space OOD shrinkage invariant.
        input.ood_shrinkage.verify()?;
        // 4. Inference-lab theta_lineage_screen --verify-lineage + RoCEv2 Pareto + --verify-live-serve.
        input.inference_lineage.verify()?;

        let tombstone = Self::compute_lockbox_tombstone(
            &input.candidate_id,
            &input.inference_lineage.candidate_theta_blake3,
            &input.lockbox,
        );
        let mut receipt = Self {
            schema_version: RSI_DERIVE_WORLD_GATE_SCHEMA_V1.to_owned(),
            candidate_id: input.candidate_id.clone(),
            campaign_id: input.preregistration.campaign_id.clone(),
            parent_theta_blake3: input.inference_lineage.parent_theta_blake3.clone(),
            candidate_theta_blake3: input.inference_lineage.candidate_theta_blake3.clone(),
            compiled_skill_manifest_sha256: input.compiled_skill_manifest_sha256.clone(),
            prereg_manifest_sha256: input.preregistration.prereg_manifest_sha256.clone(),
            lockbox_suite_id: input.lockbox.suite_id.clone(),
            lockbox_token_id: input.lockbox.lockbox_token_id.clone(),
            lockbox_status: LockboxSingleUseStatus::UnconsumedVerified,
            lockbox_lattice_token: LOCKBOX_SINGLE_USE_UNCONSUMED_TOKEN.to_owned(),
            lockbox_consumed_tombstone_sha256: tombstone,
            ood_shrinkage_verdict_sha256: input.ood_shrinkage.verdict_sha256.clone(),
            inference_lineage_receipt_sha256: input.inference_lineage.receipt_sha256.clone(),
            gate_receipt_sha256: String::new(),
        };
        receipt.gate_receipt_sha256 = receipt.compute_digest();
        receipt.verify()?;
        Ok(receipt)
    }

    /// Evaluate the gate against a stateful consumed-lockbox ledger, rejecting any replay
    /// of a previously consumed `lockbox_token_id` with `E_LOCKBOX_REPLAY_REFUSED`.
    pub fn evaluate_with_replay_ledger(
        input: &RsiDeriveWorldGateInput,
        consumed_lockboxes: &mut BTreeSet<String>,
    ) -> Result<Self, RsiDeriveWorldGateError> {
        let ledger_key = format!("{}:{}", input.lockbox.suite_id, input.lockbox.lockbox_token_id);
        if consumed_lockboxes.contains(&ledger_key) {
            return Err(RsiDeriveWorldGateError::LockboxReplayRefused {
                code: E_LOCKBOX_REPLAY_REFUSED,
                suite_id: input.lockbox.suite_id.clone(),
                token_id: input.lockbox.lockbox_token_id.clone(),
                detail: "lockbox token was already consumed in replay ledger".to_owned(),
            });
        }
        let receipt = Self::evaluate(input)?;
        consumed_lockboxes.insert(ledger_key);
        Ok(receipt)
    }

    /// Fail-closed verification of a previously sealed [`RsiDeriveWorldGateV1`] receipt.
    pub fn verify(&self) -> Result<(), RsiDeriveWorldGateError> {
        if self.schema_version != RSI_DERIVE_WORLD_GATE_SCHEMA_V1 {
            return Err(RsiDeriveWorldGateError::InvalidInput {
                field: "schema_version".to_owned(),
                detail: format!(
                    "expected `{RSI_DERIVE_WORLD_GATE_SCHEMA_V1}`, got `{}`",
                    self.schema_version
                ),
            });
        }
        validate_text(&self.candidate_id, "candidate_id")?;
        validate_text(&self.campaign_id, "campaign_id")?;
        validate_hex64(&self.parent_theta_blake3, "parent_theta_blake3")?;
        validate_hex64(&self.candidate_theta_blake3, "candidate_theta_blake3")?;
        validate_hex64(
            &self.compiled_skill_manifest_sha256,
            "compiled_skill_manifest_sha256",
        )?;
        validate_hex64(&self.prereg_manifest_sha256, "prereg_manifest_sha256")?;
        validate_text(&self.lockbox_suite_id, "lockbox_suite_id")?;
        validate_text(&self.lockbox_token_id, "lockbox_token_id")?;
        validate_hex64(
            &self.lockbox_consumed_tombstone_sha256,
            "lockbox_consumed_tombstone_sha256",
        )?;
        validate_hex64(
            &self.ood_shrinkage_verdict_sha256,
            "ood_shrinkage_verdict_sha256",
        )?;
        validate_hex64(
            &self.inference_lineage_receipt_sha256,
            "inference_lineage_receipt_sha256",
        )?;
        validate_hex64(&self.gate_receipt_sha256, "gate_receipt_sha256")?;

        if self.lockbox_status != LockboxSingleUseStatus::UnconsumedVerified
            || self.lockbox_lattice_token != LOCKBOX_SINGLE_USE_UNCONSUMED_TOKEN
        {
            return Err(RsiDeriveWorldGateError::LockboxReplayRefused {
                code: E_LOCKBOX_REPLAY_REFUSED,
                suite_id: self.lockbox_suite_id.clone(),
                token_id: self.lockbox_token_id.clone(),
                detail: format!(
                    "sealed receipt carries non-verified lockbox status={:?} token=`{}`",
                    self.lockbox_status, self.lockbox_lattice_token
                ),
            });
        }

        let expected = self.compute_digest();
        if self.gate_receipt_sha256 != expected {
            return Err(RsiDeriveWorldGateError::DigestMismatch {
                field: "gate_receipt_sha256".to_owned(),
                expected,
                actual: self.gate_receipt_sha256.clone(),
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex64(ch: char) -> String {
        std::iter::repeat_n(ch, 64).collect()
    }

    fn clean_input() -> RsiDeriveWorldGateInput {
        let preregistration = PreregistrationFreezeReceipt::seal(
            "Qwen4-RoutedSkill-RSI-v11",
            "frozen_G0",
            hex64('1'),
            true,
            "2026-12-16T18:00:00Z",
            hex64('2'),
            5,
            2,
            17,
        )
        .expect("valid preregistration");

        let ood_shrinkage = OodShrinkageVerdict::seal(
            "zero-overlap-ood-v1",
            0.25,
            0.12,
            1.40,
            1.38,
            0.01,
            true,
        )
        .expect("valid OOD shrinkage");

        let inference_lineage = InferenceLabLineageReceipt::seal(
            hex64('3'),
            hex64('4'),
            hex64('5'),
            true,
            REQUIRED_ROCEV2_HARDWARE_CLASS,
            hex64('6'),
            true,
            true,
            true,
        )
        .expect("valid inference lineage");

        let lockbox = BlindLockboxReceipt {
            suite_id: DEFAULT_LOCKBOX_SUITE.to_owned(),
            lockbox_token_id: "t4-blind-2026-12-16-001".to_owned(),
            lockbox_digest_hex64: hex64('7'),
            status: LockboxSingleUseStatus::UnconsumedVerified,
            lattice_token: LOCKBOX_SINGLE_USE_UNCONSUMED_TOKEN.to_owned(),
            error_code: None,
            prior_consumed_tombstone_hex64: None,
        };

        RsiDeriveWorldGateInput {
            candidate_id: "qwen4-rsi-v11-cand-01".to_owned(),
            compiled_skill_manifest_sha256: hex64('8'),
            preregistration,
            ood_shrinkage,
            inference_lineage,
            lockbox,
        }
    }

    #[test]
    fn clean_candidate_promotes_and_burns_single_use_lockbox_in_ledger() {
        let input = clean_input();
        let mut ledger = BTreeSet::new();

        let receipt = RsiDeriveWorldGateV1::evaluate_with_replay_ledger(&input, &mut ledger)
            .expect("first evaluation must succeed");
        receipt.verify().expect("receipt must verify");
        assert_eq!(receipt.lockbox_status, LockboxSingleUseStatus::UnconsumedVerified);
        assert_eq!(
            receipt.lockbox_lattice_token,
            LOCKBOX_SINGLE_USE_UNCONSUMED_TOKEN
        );

        // Second evaluation with the exact same lockbox fails closed with E_LOCKBOX_REPLAY_REFUSED.
        let replay = RsiDeriveWorldGateV1::evaluate_with_replay_ledger(&input, &mut ledger);
        assert!(matches!(
            replay,
            Err(RsiDeriveWorldGateError::LockboxReplayRefused {
                code: E_LOCKBOX_REPLAY_REFUSED,
                ..
            })
        ));
    }

    #[test]
    fn lockbox_replay_refused_status_and_error_code_fail_closed() {
        let mut input = clean_input();
        input.lockbox.status = LockboxSingleUseStatus::ReplayRefused;
        input.lockbox.lattice_token = LOCKBOX_SINGLE_USE_REPLAY_REFUSED_TOKEN.to_owned();
        input.lockbox.error_code = Some(E_LOCKBOX_REPLAY_REFUSED.to_owned());

        let err = RsiDeriveWorldGateV1::evaluate(&input).expect_err("replay must fail closed");
        assert!(matches!(
            err,
            RsiDeriveWorldGateError::LockboxReplayRefused {
                code: E_LOCKBOX_REPLAY_REFUSED,
                ..
            }
        ));
        assert_eq!(
            LockboxSingleUseStatus::from_lattice_token(LOCKBOX_SINGLE_USE_REPLAY_REFUSED_TOKEN),
            Some(LockboxSingleUseStatus::ReplayRefused)
        );
        assert_eq!(
            LockboxSingleUseStatus::ReplayRefused.error_code(),
            Some(E_LOCKBOX_REPLAY_REFUSED)
        );
    }

    #[test]
    fn unfrozen_preregistration_broken_lineage_and_ood_regression_fail_closed() {
        // 1. Unfrozen preregistration
        let mut unfrozen = clean_input();
        unfrozen.preregistration.frozen_before_stage_b = false;
        unfrozen.preregistration.receipt_sha256 = unfrozen.preregistration.compute_digest();
        assert!(matches!(
            RsiDeriveWorldGateV1::evaluate(&unfrozen),
            Err(RsiDeriveWorldGateError::PreregistrationUnfrozen { .. })
        ));

        // 2. Broken weight-space lineage
        let mut broken_lineage = clean_input();
        broken_lineage.inference_lineage.verify_lineage_passed = false;
        broken_lineage.inference_lineage.receipt_sha256 =
            broken_lineage.inference_lineage.compute_digest();
        assert!(matches!(
            RsiDeriveWorldGateV1::evaluate(&broken_lineage),
            Err(RsiDeriveWorldGateError::BrokenWeightLineage { .. })
        ));

        // 3. Non-PhysicalHardware RoCEv2 Pareto
        let mut sim_roce = clean_input();
        sim_roce.inference_lineage.rocev2_hardware_class = "SimulatedMock".to_owned();
        sim_roce.inference_lineage.receipt_sha256 = sim_roce.inference_lineage.compute_digest();
        assert!(matches!(
            RsiDeriveWorldGateV1::evaluate(&sim_roce),
            Err(RsiDeriveWorldGateError::Rocev2OrLiveServeRejected { .. })
        ));

        // 4. OOD shrinkage regression
        let mut ood_bad = clean_input();
        ood_bad.ood_shrinkage.observed_ood_norm_ratio = 0.42;
        ood_bad.ood_shrinkage.verdict_sha256 = ood_bad.ood_shrinkage.compute_digest();
        assert!(matches!(
            RsiDeriveWorldGateV1::evaluate(&ood_bad),
            Err(RsiDeriveWorldGateError::OodShrinkageRegression { .. })
        ));
    }

    #[test]
    fn tampered_gate_receipt_fails_verification() {
        let mut receipt = RsiDeriveWorldGateV1::evaluate(&clean_input()).expect("clean receipt");
        receipt.candidate_theta_blake3 = hex64('f');
        assert!(matches!(
            receipt.verify(),
            Err(RsiDeriveWorldGateError::DigestMismatch { .. })
        ));
    }
}

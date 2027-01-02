#![forbid(unsafe_code)]
//! Pure-Rust content-addressed deterministic eval memoization (`ca-memo`) and
//! Bao/Iroh-verified P2P adapter sync (`ca-sync`) CLI bridge.
//!
//! Architecture (Functional Core / Imperative Shell):
//! - **Pure Functional Core**: deterministic BLAKE3 key computation with fail-closed
//!   `temperature == 0.0` determinism guard, canonical JSON normalization, tamper-seal
//!   computation/verification, adapter digest manifest verification, and `mantle` output parsing.
//! - **Imperative Shell**: atomic temp-file + `rename` content-addressed memo store (`put`,
//!   `get`, `stats`), single-pass streaming SHA-256 + BLAKE3 file hashing, and fail-closed
//!   `mantle share` / `mantle pull` subprocess wrappers.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufReader, Read, Write as _};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use clap::Subcommand;
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};
use thiserror::Error;

// ---------------------------------------------------------------------------
// Constants & Process Exit Classification
// ---------------------------------------------------------------------------

/// Default schema version hashed into deterministic `ca-memo` keys.
pub const CA_MEMO_SCHEMA_VERSION: &str = "rsi-ca-memo/1";
/// Schema identifier stamped into on-disk tamper-sealed `ca-memo` receipts.
pub const CA_MEMO_RECEIPT_SCHEMA: &str = "rsi-ca-memo-receipt/1";
/// Schema identifier stamped into deterministic `ca-sync` adapter digest manifests.
pub const CA_SYNC_MANIFEST_SCHEMA: &str = "rsi-ca-sync-adapter-manifest/1";
/// Default router SHA-256 sentinel when no router is attached to an eval arm.
pub const DEFAULT_ROUTER_SHA256: &str = "none";
/// Default verifier identifier when none is explicitly passed.
pub const DEFAULT_VERIFIER_ID: &str = "default";
/// Expected config filename inside a PEFT LoRA adapter directory.
pub const ADAPTER_CONFIG_FILENAME: &str = "adapter_config.json";
/// Expected safetensors weights filename inside a PEFT LoRA adapter directory.
pub const ADAPTER_MODEL_FILENAME: &str = "adapter_model.safetensors";

const MEMO_KEY_DOMAIN: &[u8] = b"rsi-lab:ca-memo-key:v1\0";
const MEMO_RECEIPT_SEAL_DOMAIN: &[u8] = b"rsi-lab:ca-memo-receipt-seal:v1\0";
const ADAPTER_MANIFEST_SEAL_DOMAIN: &[u8] = b"rsi-lab:ca-sync-adapter-manifest:v1\0";

const STREAM_BUF_BYTES: usize = 1 << 16;
const MAX_JSON_DEPTH: usize = 64;
const MAX_STATS_ENTRIES: usize = 1_000_000;
const MAX_CORRUPT_SAMPLE_KEYS: usize = 64;
const MAX_MANTLE_STDOUT_BYTES: usize = 1 << 20;

static TEMP_FILE_SEQ: AtomicU64 = AtomicU64::new(0);

/// Typed process exit classification for `ca-memo` and `ca-sync` CLI commands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CliExitCode {
    /// Operation succeeded cleanly (`0`).
    Ok,
    /// General validation, I/O, or subprocess failure (`1`).
    Error,
    /// Requested memo key was not present in the store (`2`).
    CacheMiss,
    /// Cryptographic digest or tamper-seal mismatch detected fail-closed (`3`).
    TamperDetected,
}

impl CliExitCode {
    /// Convert to POSIX process exit status code.
    #[must_use]
    pub const fn as_i32(self) -> i32 {
        match self {
            Self::Ok => 0,
            Self::Error => 1,
            Self::CacheMiss => 2,
            Self::TamperDetected => 3,
        }
    }
}

/// Structured output returned by pure-Rust CLI command executors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CliExecOutput {
    pub exit_code: CliExitCode,
    pub json: String,
}

// ---------------------------------------------------------------------------
// Typed Domain Errors (Pure Core + Verification)
// ---------------------------------------------------------------------------

/// Fail-closed error taxonomy for `ca-memo` and `ca-sync`.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum IrohCaError {
    #[error(
        "E_CA_MEMO_NON_DETERMINISTIC_TEMP: stochastic evals cannot be memoized (temperature={temperature}, source={source_field}; requires finite 0.0)"
    )]
    NonDeterministicTemperature {
        temperature: String,
        source_field: &'static str,
    },

    #[error("E_CA_MEMO_EMPTY_FIELD: required field `{field}` must not be empty")]
    EmptyField { field: &'static str },

    #[error("E_CA_MEMO_INVALID_JSON: failed to parse canonical JSON for `{field}`: {detail}")]
    InvalidJson { field: &'static str, detail: String },

    #[error("E_CA_MEMO_JSON_DEPTH: JSON nesting depth exceeded limit ({limit})")]
    JsonDepthExceeded { limit: usize },

    #[error(
        "E_CA_MEMO_INVALID_HEX: `{field}` must be a 64-character hexadecimal digest, got `{value}`"
    )]
    InvalidHexDigest { field: &'static str, value: String },

    #[error("E_CA_MEMO_TAMPER: {detail}")]
    MemoTamperDetected { detail: String },

    #[error("E_CA_SYNC_SCHEMA_MISMATCH: expected schema `{expected}`, observed `{observed}`")]
    SchemaMismatch { expected: String, observed: String },

    #[error(
        "E_CA_SYNC_FILENAME_MISMATCH: expected adapter file `{expected}`, observed `{observed}`"
    )]
    AdapterFilenameMismatch { expected: String, observed: String },

    #[error(
        "E_CA_SYNC_MANIFEST_SEAL_MISMATCH: manifest_blake3 seal mismatch (expected={expected}, computed={computed})"
    )]
    ManifestSealMismatch { expected: String, computed: String },

    #[error(
        "E_CA_SYNC_DIGEST_MISMATCH: `{file}` field `{field}` mismatch (expected={expected}, observed={observed})"
    )]
    AdapterDigestMismatch {
        file: String,
        field: &'static str,
        expected: String,
        observed: String,
    },

    #[error("E_CA_SYNC_INVALID_SHARE_OUTPUT: could not extract Iroh BlobTicket: {detail}")]
    InvalidShareOutput { detail: String },
}

impl IrohCaError {
    /// Stable machine-readable `E_*` error code for receipts and tests.
    #[must_use]
    pub const fn error_code(&self) -> &'static str {
        match self {
            Self::NonDeterministicTemperature { .. } => "E_CA_MEMO_NON_DETERMINISTIC_TEMP",
            Self::EmptyField { .. } => "E_CA_MEMO_EMPTY_FIELD",
            Self::InvalidJson { .. } => "E_CA_MEMO_INVALID_JSON",
            Self::JsonDepthExceeded { .. } => "E_CA_MEMO_JSON_DEPTH",
            Self::InvalidHexDigest { .. } => "E_CA_MEMO_INVALID_HEX",
            Self::MemoTamperDetected { .. } => "E_CA_MEMO_TAMPER",
            Self::SchemaMismatch { .. } => "E_CA_SYNC_SCHEMA_MISMATCH",
            Self::AdapterFilenameMismatch { .. } => "E_CA_SYNC_FILENAME_MISMATCH",
            Self::ManifestSealMismatch { .. } => "E_CA_SYNC_MANIFEST_SEAL_MISMATCH",
            Self::AdapterDigestMismatch { .. } => "E_CA_SYNC_DIGEST_MISMATCH",
            Self::InvalidShareOutput { .. } => "E_CA_SYNC_INVALID_SHARE_OUTPUT",
        }
    }
}

// ---------------------------------------------------------------------------
// Pure Functional Core: Hashing, Canonicalization, Memo Key & Manifest Guards
// ---------------------------------------------------------------------------

/// Validated 64-character lowercase hexadecimal BLAKE3 digest newtype.
///
/// Serializes transparently as a plain JSON string and rejects invalid hex on deserialization.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(transparent)]
pub struct Blake3Hex(String);

impl Blake3Hex {
    /// Validate and normalize a 64-character hexadecimal BLAKE3 digest.
    pub fn parse(raw: &str) -> Result<Self, IrohCaError> {
        normalize_hex64("blake3", raw).map(Self)
    }

    /// Compute the [`Blake3Hex`] digest of an in-memory byte slice.
    #[must_use]
    pub fn of_bytes(bytes: &[u8]) -> Self {
        Self(blake3::hash(bytes).to_hex().to_string())
    }

    /// Borrow the canonical lowercase 64-character hex string.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Display for Blake3Hex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl<'de> Deserialize<'de> for Blake3Hex {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let raw = String::deserialize(deserializer)?;
        Self::parse(&raw).map_err(serde::de::Error::custom)
    }
}

/// Lowercase hex encoding helper (pure).
#[must_use]
pub fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len().saturating_mul(2));
    for &b in bytes {
        out.push(HEX[usize::from(b >> 4)] as char);
        out.push(HEX[usize::from(b & 0x0f)] as char);
    }
    out
}

/// Compute lowercase 64-char hex BLAKE3 digest of an in-memory byte slice.
#[must_use]
pub fn blake3_hex(bytes: &[u8]) -> String {
    blake3::hash(bytes).to_hex().to_string()
}

/// Compute lowercase 64-char hex SHA-256 digest of an in-memory byte slice.
#[must_use]
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex_lower(&hasher.finalize())
}

/// Check whether `s` is a valid 64-character ASCII hexadecimal digest.
#[must_use]
pub fn is_valid_hex64(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
}

/// Validate and normalize a 64-character hexadecimal digest to lowercase.
pub fn normalize_hex64(field: &'static str, raw: &str) -> Result<String, IrohCaError> {
    let trimmed = raw.trim();
    if trimmed.len() != 64 || !trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(IrohCaError::InvalidHexDigest {
            field,
            value: trimmed.to_owned(),
        });
    }
    Ok(trimmed.to_ascii_lowercase())
}

fn require_non_empty(field: &'static str, raw: &str) -> Result<String, IrohCaError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(IrohCaError::EmptyField { field });
    }
    Ok(trimmed.to_owned())
}

fn normalize_digest_or_label(field: &'static str, raw: &str) -> Result<String, IrohCaError> {
    let trimmed = require_non_empty(field, raw)?;
    if trimmed.len() == 64 && trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
        Ok(trimmed.to_ascii_lowercase())
    } else {
        Ok(trimmed)
    }
}

/// Fail-closed determinism guard: accepts only finite `0.0` (including IEEE `-0.0` normalized to `0.0`).
pub fn validate_deterministic_temperature(
    temperature: f64,
    source_field: &'static str,
) -> Result<f64, IrohCaError> {
    if !temperature.is_finite() || temperature != 0.0 {
        return Err(IrohCaError::NonDeterministicTemperature {
            temperature: format!("{temperature}"),
            source_field,
        });
    }
    Ok(0.0)
}

fn canonicalize_json_number(n: &serde_json::Number) -> Result<serde_json::Value, IrohCaError> {
    let Some(f) = n.as_f64() else {
        return Ok(serde_json::Value::Number(n.clone()));
    };
    if !f.is_finite() {
        return Err(IrohCaError::InvalidJson {
            field: "decode_cfg_json",
            detail: "non-finite JSON number".to_owned(),
        });
    }
    if f == 0.0
        && f.is_sign_negative()
        && let Some(pos_zero) = serde_json::Number::from_f64(0.0)
    {
        return Ok(serde_json::Value::Number(pos_zero));
    }
    Ok(serde_json::Value::Number(n.clone()))
}

fn canonicalize_json_value(
    val: &serde_json::Value,
    depth: usize,
) -> Result<serde_json::Value, IrohCaError> {
    if depth > MAX_JSON_DEPTH {
        return Err(IrohCaError::JsonDepthExceeded {
            limit: MAX_JSON_DEPTH,
        });
    }
    let next_depth = depth.saturating_add(1);
    match val {
        serde_json::Value::Null => Ok(serde_json::Value::Null),
        serde_json::Value::Bool(b) => Ok(serde_json::Value::Bool(*b)),
        serde_json::Value::String(s) => Ok(serde_json::Value::String(s.clone())),
        serde_json::Value::Number(n) => canonicalize_json_number(n),
        serde_json::Value::Array(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                out.push(canonicalize_json_value(item, next_depth)?);
            }
            Ok(serde_json::Value::Array(out))
        }
        serde_json::Value::Object(map) => {
            let mut sorted: BTreeMap<&str, &serde_json::Value> = BTreeMap::new();
            for (k, v) in map {
                sorted.insert(k.as_str(), v);
            }
            let mut out = serde_json::Map::with_capacity(sorted.len());
            for (k, v) in sorted {
                out.insert(k.to_owned(), canonicalize_json_value(v, next_depth)?);
            }
            Ok(serde_json::Value::Object(out))
        }
    }
}

fn check_decode_cfg_temperature_guard(val: &serde_json::Value) -> Result<(), IrohCaError> {
    if let serde_json::Value::Object(map) = val
        && let Some(temp_val) = map.get("temperature")
    {
        let Some(temp_num) = temp_val.as_f64() else {
            return Err(IrohCaError::NonDeterministicTemperature {
                temperature: temp_val.to_string(),
                source_field: "decode_cfg.temperature",
            });
        };
        let _ = validate_deterministic_temperature(temp_num, "decode_cfg.temperature")?;
    }
    Ok(())
}

/// Parse and recursively canonicalize a `decode_cfg` JSON string with sorted keys and compact layout.
///
/// Also enforces the fail-closed determinism guard if `decode_cfg` contains a `"temperature"` field.
pub fn canonicalize_decode_cfg_json(raw: &str) -> Result<String, IrohCaError> {
    let parsed: serde_json::Value =
        serde_json::from_str(raw).map_err(|err| IrohCaError::InvalidJson {
            field: "decode_cfg_json",
            detail: err.to_string(),
        })?;
    check_decode_cfg_temperature_guard(&parsed)?;
    let canonical = canonicalize_json_value(&parsed, 0)?;
    serde_json::to_string(&canonical).map_err(|err| IrohCaError::InvalidJson {
        field: "decode_cfg_json",
        detail: err.to_string(),
    })
}

fn update_len_prefixed(hasher: &mut blake3::Hasher, field: &str) {
    let len_u64 = u64::try_from(field.len()).unwrap_or(u64::MAX);
    hasher.update(&len_u64.to_le_bytes());
    hasher.update(field.as_bytes());
}

/// Pure domain specification for computing a deterministic BLAKE3 eval memoization key.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CaMemoKeySpec {
    pub schema_version: String,
    pub arm_id: String,
    pub weights_sha256: String,
    pub router_sha256: String,
    pub pool_sha256: String,
    pub decode_cfg_json: String,
    pub verifier_id: String,
    pub temperature: f64,
}

impl CaMemoKeySpec {
    /// Construct a `CaMemoKeySpec` with canonical default schema version, router, verifier, and `0.0` temperature.
    #[must_use]
    pub fn new(
        arm_id: impl Into<String>,
        weights_sha256: impl Into<String>,
        pool_sha256: impl Into<String>,
        decode_cfg_json: impl Into<String>,
    ) -> Self {
        Self {
            schema_version: CA_MEMO_SCHEMA_VERSION.to_owned(),
            arm_id: arm_id.into(),
            weights_sha256: weights_sha256.into(),
            router_sha256: DEFAULT_ROUTER_SHA256.to_owned(),
            pool_sha256: pool_sha256.into(),
            decode_cfg_json: decode_cfg_json.into(),
            verifier_id: DEFAULT_VERIFIER_ID.to_owned(),
            temperature: 0.0,
        }
    }
}

/// Canonicalized key computation receipt emitted by `ca-memo key`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CaMemoKeyReceipt {
    pub ok: bool,
    pub schema_version: String,
    pub key_blake3: String,
    pub arm_id: String,
    pub weights_sha256: String,
    pub router_sha256: String,
    pub pool_sha256: String,
    pub decode_cfg_json_canonical: String,
    pub verifier_id: String,
    pub temperature: f64,
}

/// Pure deterministic BLAKE3 hash over validated canonical memo key components.
#[must_use]
pub fn hash_canonical_memo_key_fields(
    schema_version: &str,
    arm_id: &str,
    weights_sha256: &str,
    router_sha256: &str,
    pool_sha256: &str,
    decode_cfg_json_canonical: &str,
    verifier_id: &str,
) -> String {
    let mut hasher = blake3::Hasher::new();
    hasher.update(MEMO_KEY_DOMAIN);
    update_len_prefixed(&mut hasher, schema_version);
    update_len_prefixed(&mut hasher, arm_id);
    update_len_prefixed(&mut hasher, weights_sha256);
    update_len_prefixed(&mut hasher, router_sha256);
    update_len_prefixed(&mut hasher, pool_sha256);
    update_len_prefixed(&mut hasher, decode_cfg_json_canonical);
    update_len_prefixed(&mut hasher, verifier_id);
    hasher.finalize().to_hex().to_string()
}

/// Validate a [`CaMemoKeySpec`] (fail-closed on `temperature != 0.0` or non-finite temperature)
/// and compute its deterministic BLAKE3 key receipt.
#[must_use = "deterministic memo key receipt must be checked"]
pub fn compute_memo_key_receipt(spec: &CaMemoKeySpec) -> Result<CaMemoKeyReceipt, IrohCaError> {
    let canonical_temp = validate_deterministic_temperature(spec.temperature, "spec.temperature")?;
    let schema_version = require_non_empty("schema_version", &spec.schema_version)?;
    let arm_id = require_non_empty("arm_id", &spec.arm_id)?;
    let weights_sha256 = normalize_digest_or_label("weights_sha256", &spec.weights_sha256)?;
    let router_sha256 = normalize_digest_or_label("router_sha256", &spec.router_sha256)?;
    let pool_sha256 = normalize_digest_or_label("pool_sha256", &spec.pool_sha256)?;
    let decode_cfg_json_canonical = canonicalize_decode_cfg_json(&spec.decode_cfg_json)?;
    let verifier_id = require_non_empty("verifier_id", &spec.verifier_id)?;

    let key_blake3 = hash_canonical_memo_key_fields(
        &schema_version,
        &arm_id,
        &weights_sha256,
        &router_sha256,
        &pool_sha256,
        &decode_cfg_json_canonical,
        &verifier_id,
    );

    Ok(CaMemoKeyReceipt {
        ok: true,
        schema_version,
        key_blake3,
        arm_id,
        weights_sha256,
        router_sha256,
        pool_sha256,
        decode_cfg_json_canonical,
        verifier_id,
        temperature: canonical_temp,
    })
}

/// Compute the deterministic 64-char lowercase BLAKE3 memo key for `spec`.
///
/// Fails closed (`Err`) on any `temperature != 0.0` or non-finite temperature so stochastic
/// evaluations can never be memoized.
#[must_use = "deterministic BLAKE3 memo key must be used or inspected"]
pub fn compute_memo_key_blake3(spec: &CaMemoKeySpec) -> Result<String, IrohCaError> {
    let receipt = compute_memo_key_receipt(spec)?;
    Ok(receipt.key_blake3)
}

/// Tamper-sealed on-disk metadata receipt paired with each `ca-memo` blob.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CaMemoReceipt {
    pub schema: String,
    pub key_blake3: String,
    pub payload_blake3: String,
    pub payload_sha256: String,
    pub payload_bytes: u64,
    pub stored_at_unix: i64,
    pub receipt_seal_blake3: String,
}

/// Compute the deterministic BLAKE3 tamper seal over a [`CaMemoReceipt`]'s fields.
#[must_use]
pub fn compute_memo_receipt_seal(
    schema: &str,
    key_blake3: &str,
    payload_blake3: &str,
    payload_sha256: &str,
    payload_bytes: u64,
    stored_at_unix: i64,
) -> String {
    let mut hasher = blake3::Hasher::new();
    hasher.update(MEMO_RECEIPT_SEAL_DOMAIN);
    update_len_prefixed(&mut hasher, schema);
    update_len_prefixed(&mut hasher, key_blake3);
    update_len_prefixed(&mut hasher, payload_blake3);
    update_len_prefixed(&mut hasher, payload_sha256);
    hasher.update(&payload_bytes.to_le_bytes());
    hasher.update(&stored_at_unix.to_le_bytes());
    hasher.finalize().to_hex().to_string()
}

impl CaMemoReceipt {
    /// Build a freshly sealed receipt for `(key_blake3, payload_digests, stored_at_unix)`.
    #[must_use]
    pub fn sealed(
        key_blake3: String,
        payload_blake3: String,
        payload_sha256: String,
        payload_bytes: u64,
        stored_at_unix: i64,
    ) -> Self {
        let schema = CA_MEMO_RECEIPT_SCHEMA.to_owned();
        let receipt_seal_blake3 = compute_memo_receipt_seal(
            &schema,
            &key_blake3,
            &payload_blake3,
            &payload_sha256,
            payload_bytes,
            stored_at_unix,
        );
        Self {
            schema,
            key_blake3,
            payload_blake3,
            payload_sha256,
            payload_bytes,
            stored_at_unix,
            receipt_seal_blake3,
        }
    }
}

/// Pure cryptographic verification of a stored [`CaMemoReceipt`] against observed payload digests.
#[must_use = "memo receipt verification result must be checked"]
pub fn verify_memo_receipt_and_payload(
    expected_key: &str,
    receipt: &CaMemoReceipt,
    observed_bytes: u64,
    observed_blake3: &str,
    observed_sha256: &str,
) -> Result<(), IrohCaError> {
    if receipt.schema != CA_MEMO_RECEIPT_SCHEMA {
        return Err(IrohCaError::MemoTamperDetected {
            detail: format!(
                "unexpected receipt schema `{}` (expected `{CA_MEMO_RECEIPT_SCHEMA}`)",
                receipt.schema
            ),
        });
    }
    if receipt.key_blake3 != expected_key {
        return Err(IrohCaError::MemoTamperDetected {
            detail: format!(
                "receipt key `{}` does not match requested key `{expected_key}`",
                receipt.key_blake3
            ),
        });
    }
    let expected_seal = compute_memo_receipt_seal(
        &receipt.schema,
        &receipt.key_blake3,
        &receipt.payload_blake3,
        &receipt.payload_sha256,
        receipt.payload_bytes,
        receipt.stored_at_unix,
    );
    if receipt.receipt_seal_blake3 != expected_seal {
        return Err(IrohCaError::MemoTamperDetected {
            detail: format!(
                "receipt tamper seal mismatch (stored={}, computed={expected_seal})",
                receipt.receipt_seal_blake3
            ),
        });
    }
    if observed_bytes != receipt.payload_bytes {
        return Err(IrohCaError::MemoTamperDetected {
            detail: format!(
                "payload byte length mismatch (receipt={}, observed={observed_bytes})",
                receipt.payload_bytes
            ),
        });
    }
    if observed_blake3 != receipt.payload_blake3 {
        return Err(IrohCaError::MemoTamperDetected {
            detail: format!(
                "payload BLAKE3 mismatch (receipt={}, observed={observed_blake3})",
                receipt.payload_blake3
            ),
        });
    }
    if observed_sha256 != receipt.payload_sha256 {
        return Err(IrohCaError::MemoTamperDetected {
            detail: format!(
                "payload SHA-256 mismatch (receipt={}, observed={observed_sha256})",
                receipt.payload_sha256
            ),
        });
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Pure Functional Core: `ca-sync` Adapter Digest Manifest & Verification
// ---------------------------------------------------------------------------

/// Cryptographic digest record for a single adapter artifact file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileDigestRecord {
    pub filename: String,
    pub bytes: u64,
    pub sha256: String,
    pub blake3: Blake3Hex,
}

/// Deterministic digest manifest for a PEFT LoRA adapter directory
/// (`adapter_config.json` + `adapter_model.safetensors`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdapterDigestManifest {
    pub schema: String,
    pub adapter_config: FileDigestRecord,
    pub adapter_model: FileDigestRecord,
    pub manifest_blake3: String,
}

/// Compute the deterministic BLAKE3 seal over an [`AdapterDigestManifest`].
#[must_use]
pub fn compute_adapter_manifest_blake3(
    schema: &str,
    adapter_config: &FileDigestRecord,
    adapter_model: &FileDigestRecord,
) -> String {
    let mut hasher = blake3::Hasher::new();
    hasher.update(ADAPTER_MANIFEST_SEAL_DOMAIN);
    update_len_prefixed(&mut hasher, schema);
    for rec in [adapter_config, adapter_model] {
        update_len_prefixed(&mut hasher, &rec.filename);
        hasher.update(&rec.bytes.to_le_bytes());
        update_len_prefixed(&mut hasher, &rec.sha256);
        update_len_prefixed(&mut hasher, rec.blake3.as_str());
    }
    hasher.finalize().to_hex().to_string()
}

impl AdapterDigestManifest {
    /// Construct a sealed [`AdapterDigestManifest`] from config & model file digest records.
    #[must_use]
    pub fn sealed(adapter_config: FileDigestRecord, adapter_model: FileDigestRecord) -> Self {
        let schema = CA_SYNC_MANIFEST_SCHEMA.to_owned();
        let manifest_blake3 =
            compute_adapter_manifest_blake3(&schema, &adapter_config, &adapter_model);
        Self {
            schema,
            adapter_config,
            adapter_model,
            manifest_blake3,
        }
    }
}

fn verify_single_manifest_integrity(manifest: &AdapterDigestManifest) -> Result<(), IrohCaError> {
    if manifest.schema != CA_SYNC_MANIFEST_SCHEMA {
        return Err(IrohCaError::SchemaMismatch {
            expected: CA_SYNC_MANIFEST_SCHEMA.to_owned(),
            observed: manifest.schema.clone(),
        });
    }
    if manifest.adapter_config.filename != ADAPTER_CONFIG_FILENAME {
        return Err(IrohCaError::AdapterFilenameMismatch {
            expected: ADAPTER_CONFIG_FILENAME.to_owned(),
            observed: manifest.adapter_config.filename.clone(),
        });
    }
    if manifest.adapter_model.filename != ADAPTER_MODEL_FILENAME {
        return Err(IrohCaError::AdapterFilenameMismatch {
            expected: ADAPTER_MODEL_FILENAME.to_owned(),
            observed: manifest.adapter_model.filename.clone(),
        });
    }
    let _ = normalize_hex64("adapter_config.sha256", &manifest.adapter_config.sha256)?;
    let _ = normalize_hex64(
        "adapter_config.blake3",
        manifest.adapter_config.blake3.as_str(),
    )?;
    let _ = normalize_hex64("adapter_model.sha256", &manifest.adapter_model.sha256)?;
    let _ = normalize_hex64(
        "adapter_model.blake3",
        manifest.adapter_model.blake3.as_str(),
    )?;

    let computed = compute_adapter_manifest_blake3(
        &manifest.schema,
        &manifest.adapter_config,
        &manifest.adapter_model,
    );
    if manifest.manifest_blake3 != computed {
        return Err(IrohCaError::ManifestSealMismatch {
            expected: manifest.manifest_blake3.clone(),
            computed,
        });
    }
    Ok(())
}

fn compare_file_digest_records(
    expected: &FileDigestRecord,
    observed: &FileDigestRecord,
) -> Result<(), IrohCaError> {
    if expected.bytes != observed.bytes {
        return Err(IrohCaError::AdapterDigestMismatch {
            file: expected.filename.clone(),
            field: "bytes",
            expected: expected.bytes.to_string(),
            observed: observed.bytes.to_string(),
        });
    }
    if !expected.sha256.eq_ignore_ascii_case(&observed.sha256) {
        return Err(IrohCaError::AdapterDigestMismatch {
            file: expected.filename.clone(),
            field: "sha256",
            expected: expected.sha256.clone(),
            observed: observed.sha256.clone(),
        });
    }
    if !expected
        .blake3
        .as_str()
        .eq_ignore_ascii_case(observed.blake3.as_str())
    {
        return Err(IrohCaError::AdapterDigestMismatch {
            file: expected.filename.clone(),
            field: "blake3",
            expected: expected.blake3.to_string(),
            observed: observed.blake3.to_string(),
        });
    }
    Ok(())
}

/// Pure fail-closed verifier comparing observed `adapter_model.safetensors` & `adapter_config.json`
/// SHA-256 + BLAKE3 digests against an expected [`AdapterDigestManifest`].
#[must_use = "adapter manifest digest verification result must be checked"]
pub fn verify_adapter_manifest_digests(
    expected: &AdapterDigestManifest,
    observed: &AdapterDigestManifest,
) -> Result<(), IrohCaError> {
    verify_single_manifest_integrity(expected)?;
    verify_single_manifest_integrity(observed)?;
    compare_file_digest_records(&expected.adapter_config, &observed.adapter_config)?;
    compare_file_digest_records(&expected.adapter_model, &observed.adapter_model)?;
    if expected.manifest_blake3 != observed.manifest_blake3 {
        return Err(IrohCaError::ManifestSealMismatch {
            expected: expected.manifest_blake3.clone(),
            computed: observed.manifest_blake3.clone(),
        });
    }
    Ok(())
}

/// Parsed fields emitted by `mantle share --json <PATH>`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParsedMantleShare {
    pub ticket: String,
    pub hash_hex: Option<String>,
    pub bytes: Option<u64>,
    pub endpoint_id: Option<String>,
}

/// Pure parser for stdout emitted by `mantle share --json <PATH>` (or raw `blob...` ticket line).
#[must_use = "parsed mantle share metadata must be inspected"]
pub fn parse_mantle_share_output(stdout: &str) -> Result<ParsedMantleShare, IrohCaError> {
    let trimmed = stdout.trim();
    if trimmed.is_empty() {
        return Err(IrohCaError::InvalidShareOutput {
            detail: "mantle share emitted empty stdout".to_owned(),
        });
    }
    if let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed)
        && let Some(obj) = val.as_object()
    {
        let Some(ticket) = obj
            .get("ticket")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            return Err(IrohCaError::InvalidShareOutput {
                detail: "JSON output missing non-empty `ticket` field".to_owned(),
            });
        };
        let hash_hex = obj
            .get("hash_hex")
            .and_then(|v| v.as_str())
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty());
        let bytes = obj.get("bytes").and_then(|v| v.as_u64());
        let endpoint_id = obj
            .get("endpoint_id")
            .and_then(|v| v.as_str())
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty());
        return Ok(ParsedMantleShare {
            ticket: ticket.to_owned(),
            hash_hex,
            bytes,
            endpoint_id,
        });
    }

    for line in trimmed.lines() {
        let token = line.trim();
        if token.starts_with("blob") && !token.contains(char::is_whitespace) {
            return Ok(ParsedMantleShare {
                ticket: token.to_owned(),
                hash_hex: None,
                bytes: None,
                endpoint_id: None,
            });
        }
    }

    Err(IrohCaError::InvalidShareOutput {
        detail: "stdout contained neither valid JSON with `ticket` nor a `blob*` ticket token"
            .to_owned(),
    })
}

// ---------------------------------------------------------------------------
// Imperative Shell: Streaming File Digests, Atomic Writes & Store I/O
// ---------------------------------------------------------------------------

struct TempFileGuard {
    path: PathBuf,
    armed: bool,
}

impl TempFileGuard {
    fn new(path: PathBuf) -> Self {
        Self { path, armed: true }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = fs::remove_file(&self.path);
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct StreamDigests {
    bytes: u64,
    blake3: String,
    sha256: String,
}

fn stream_file_digests(path: &Path) -> Result<StreamDigests> {
    let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut reader = BufReader::with_capacity(STREAM_BUF_BYTES, file);
    let mut b3 = blake3::Hasher::new();
    let mut sha = Sha256::new();
    let mut buf = vec![0u8; STREAM_BUF_BYTES];
    let mut total: u64 = 0;

    loop {
        let n = reader
            .read(&mut buf)
            .with_context(|| format!("read {}", path.display()))?;
        if n == 0 {
            break;
        }
        let chunk = &buf[..n];
        b3.update(chunk);
        sha.update(chunk);
        let n_u64 = u64::try_from(n).context("chunk length conversion overflow")?;
        total = total
            .checked_add(n_u64)
            .ok_or_else(|| anyhow::anyhow!("file size overflow hashing {}", path.display()))?;
    }

    Ok(StreamDigests {
        bytes: total,
        blake3: b3.finalize().to_hex().to_string(),
        sha256: hex_lower(&sha.finalize()),
    })
}

fn temp_sibling_path(dest: &Path) -> PathBuf {
    let seq = TEMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let name = dest
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("artifact");
    let tmp_name = format!(".{name}.tmp.{pid}.{seq}");
    match dest.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(tmp_name),
        _ => PathBuf::from(tmp_name),
    }
}

fn atomic_write_bytes(dest: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(parent) = dest.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .with_context(|| format!("create parent dir {}", parent.display()))?;
    }
    let tmp = temp_sibling_path(dest);
    let mut guard = TempFileGuard::new(tmp.clone());
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp)
        .with_context(|| format!("create temp file {}", tmp.display()))?;
    file.write_all(bytes)
        .and_then(|()| file.sync_all())
        .with_context(|| format!("write/sync temp file {}", tmp.display()))?;
    drop(file);
    fs::rename(&tmp, dest)
        .with_context(|| format!("atomic rename {} -> {}", tmp.display(), dest.display()))?;
    guard.disarm();
    Ok(())
}

fn atomic_copy_verified(src: &Path, dest: &Path, expected_blake3: &str) -> Result<StreamDigests> {
    if let Some(parent) = dest.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .with_context(|| format!("create parent dir {}", parent.display()))?;
    }
    let tmp = temp_sibling_path(dest);
    let mut guard = TempFileGuard::new(tmp.clone());

    let src_file = File::open(src).with_context(|| format!("open source {}", src.display()))?;
    let mut reader = BufReader::with_capacity(STREAM_BUF_BYTES, src_file);
    let mut out_file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp)
        .with_context(|| format!("create temp file {}", tmp.display()))?;
    let mut b3 = blake3::Hasher::new();
    let mut sha = Sha256::new();
    let mut buf = vec![0u8; STREAM_BUF_BYTES];
    let mut total: u64 = 0;

    loop {
        let n = reader
            .read(&mut buf)
            .with_context(|| format!("read source {}", src.display()))?;
        if n == 0 {
            break;
        }
        let chunk = &buf[..n];
        out_file
            .write_all(chunk)
            .with_context(|| format!("write temp file {}", tmp.display()))?;
        b3.update(chunk);
        sha.update(chunk);
        let n_u64 = u64::try_from(n).context("chunk length conversion overflow")?;
        total = total
            .checked_add(n_u64)
            .ok_or_else(|| anyhow::anyhow!("byte count overflow copying {}", src.display()))?;
    }
    out_file
        .sync_all()
        .with_context(|| format!("sync temp file {}", tmp.display()))?;
    drop(out_file);

    // Re-read temp file from disk to verify write integrity before atomic rename.
    let on_disk = stream_file_digests(&tmp)?;
    let written_b3 = b3.finalize().to_hex().to_string();
    let written_sha = hex_lower(&sha.finalize());
    if on_disk.bytes != total
        || on_disk.blake3 != written_b3
        || on_disk.sha256 != written_sha
        || on_disk.blake3 != expected_blake3
    {
        bail!(
            "E_CA_MEMO_WRITE_VERIFY_FAILED: temp file digest verification failed for {} (expected={}, observed={})",
            dest.display(),
            expected_blake3,
            on_disk.blake3
        );
    }

    fs::rename(&tmp, dest)
        .with_context(|| format!("atomic rename {} -> {}", tmp.display(), dest.display()))?;
    guard.disarm();
    Ok(on_disk)
}

fn current_unix_timestamp() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .ok()
        .and_then(|d| i64::try_from(d.as_secs()).ok())
        .unwrap_or(0)
}

fn memo_entry_paths(store_dir: &Path, key_hex: &str) -> (PathBuf, PathBuf) {
    let shard = &key_hex[..2];
    let dir = store_dir.join(shard);
    let blob = dir.join(format!("{key_hex}.blob"));
    let receipt = dir.join(format!("{key_hex}.receipt.json"));
    (blob, receipt)
}

/// Verification outcome for a single on-disk memo entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MemoLookupStatus {
    Hit {
        receipt: CaMemoReceipt,
        blob_path: PathBuf,
    },
    Miss,
    Tamper {
        reason: String,
    },
}

/// Inspect and cryptographically verify a memo entry in `store_dir` without modifying files.
pub fn inspect_memo_entry(store_dir: &Path, key_hex: &str) -> Result<MemoLookupStatus> {
    let normalized_key = normalize_hex64("key", key_hex)?;
    let (blob_path, receipt_path) = memo_entry_paths(store_dir, &normalized_key);
    let blob_exists = blob_path.exists();
    let receipt_exists = receipt_path.exists();

    match (blob_exists, receipt_exists) {
        (false, false) => Ok(MemoLookupStatus::Miss),
        (true, false) => Ok(MemoLookupStatus::Tamper {
            reason: format!(
                "orphaned payload blob without tamper receipt at {}",
                blob_path.display()
            ),
        }),
        (false, true) => Ok(MemoLookupStatus::Tamper {
            reason: format!(
                "receipt present without payload blob at {}",
                receipt_path.display()
            ),
        }),
        (true, true) => {
            if !blob_path.is_file() || !receipt_path.is_file() {
                return Ok(MemoLookupStatus::Tamper {
                    reason: "memo blob or receipt path is not a regular file".to_owned(),
                });
            }
            let raw_receipt = match fs::read_to_string(&receipt_path) {
                Ok(text) => text,
                Err(err) => {
                    return Ok(MemoLookupStatus::Tamper {
                        reason: format!("unreadable receipt file: {err}"),
                    });
                }
            };
            let receipt: CaMemoReceipt = match serde_json::from_str(&raw_receipt) {
                Ok(r) => r,
                Err(err) => {
                    return Ok(MemoLookupStatus::Tamper {
                        reason: format!("corrupt receipt JSON: {err}"),
                    });
                }
            };
            let digests = match stream_file_digests(&blob_path) {
                Ok(d) => d,
                Err(err) => {
                    return Ok(MemoLookupStatus::Tamper {
                        reason: format!("unreadable payload blob: {err}"),
                    });
                }
            };
            match verify_memo_receipt_and_payload(
                &normalized_key,
                &receipt,
                digests.bytes,
                &digests.blake3,
                &digests.sha256,
            ) {
                Ok(()) => Ok(MemoLookupStatus::Hit { receipt, blob_path }),
                Err(err) => Ok(MemoLookupStatus::Tamper {
                    reason: err.to_string(),
                }),
            }
        }
    }
}

/// Summary statistics emitted by `rsi-tools ca-memo stats`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CaMemoStatsReport {
    pub ok: bool,
    pub store_dir: String,
    pub entries: usize,
    pub valid_entries: usize,
    pub corrupt_entries: usize,
    pub total_bytes: u64,
    pub valid_bytes: u64,
    pub corrupt_keys_sample: Vec<String>,
}

fn collect_memo_keys_in_store(store_dir: &Path) -> Result<(BTreeSet<String>, usize)> {
    let mut keys = BTreeSet::new();
    let mut stray_corrupt: usize = 0;
    if !store_dir.exists() {
        return Ok((keys, stray_corrupt));
    }
    let top_entries = fs::read_dir(store_dir)
        .with_context(|| format!("read memo store dir {}", store_dir.display()))?;
    for top in top_entries {
        let top = top?;
        let top_path = top.path();
        let top_name = top.file_name();
        let Some(top_str) = top_name.to_str() else {
            continue;
        };
        if top_str.starts_with('.') {
            continue;
        }
        if !top_path.is_dir() {
            continue;
        }
        let shard_entries = fs::read_dir(&top_path)
            .with_context(|| format!("read memo shard dir {}", top_path.display()))?;
        for entry in shard_entries {
            let entry = entry?;
            let fname_os = entry.file_name();
            let Some(fname) = fname_os.to_str() else {
                continue;
            };
            if fname.starts_with('.') {
                continue;
            }
            let maybe_key = fname
                .strip_suffix(".blob")
                .or_else(|| fname.strip_suffix(".receipt.json"));
            match maybe_key {
                Some(k) if is_valid_hex64(k) && k.starts_with(top_str) && top_str.len() == 2 => {
                    if keys.len() >= MAX_STATS_ENTRIES {
                        bail!(
                            "E_CA_MEMO_STATS_LIMIT: store exceeded max scanned entries ({MAX_STATS_ENTRIES})"
                        );
                    }
                    keys.insert(k.to_ascii_lowercase());
                }
                _ => {
                    stray_corrupt = stray_corrupt.saturating_add(1);
                }
            }
        }
    }
    Ok((keys, stray_corrupt))
}

fn compute_memo_stats(store_dir: &Path) -> Result<CaMemoStatsReport> {
    let (keys, stray_corrupt) = collect_memo_keys_in_store(store_dir)?;
    let mut valid_entries: usize = 0;
    let mut corrupt_entries: usize = stray_corrupt;
    let mut total_bytes: u64 = 0;
    let mut valid_bytes: u64 = 0;
    let mut corrupt_keys_sample: Vec<String> = Vec::new();

    for key in &keys {
        let (blob_path, _) = memo_entry_paths(store_dir, key);
        if let Ok(meta) = fs::metadata(&blob_path)
            && meta.is_file()
        {
            total_bytes = total_bytes.saturating_add(meta.len());
        }
        match inspect_memo_entry(store_dir, key)? {
            MemoLookupStatus::Hit { receipt, .. } => {
                valid_entries = valid_entries.saturating_add(1);
                valid_bytes = valid_bytes.saturating_add(receipt.payload_bytes);
            }
            MemoLookupStatus::Miss | MemoLookupStatus::Tamper { .. } => {
                corrupt_entries = corrupt_entries.saturating_add(1);
                if corrupt_keys_sample.len() < MAX_CORRUPT_SAMPLE_KEYS {
                    corrupt_keys_sample.push(key.clone());
                }
            }
        }
    }

    Ok(CaMemoStatsReport {
        ok: corrupt_entries == 0,
        store_dir: store_dir.display().to_string(),
        entries: keys.len().saturating_add(stray_corrupt),
        valid_entries,
        corrupt_entries,
        total_bytes,
        valid_bytes,
        corrupt_keys_sample,
    })
}

// ---------------------------------------------------------------------------
// Imperative Shell: `ca-sync` Adapter Digests & `mantle` P2P Subprocess Bridge
// ---------------------------------------------------------------------------

/// Compute a sealed [`AdapterDigestManifest`] from an on-disk PEFT LoRA adapter directory.
pub fn compute_adapter_dir_manifest(adapter_dir: &Path) -> Result<AdapterDigestManifest> {
    if !adapter_dir.is_dir() {
        bail!(
            "E_CA_SYNC_ADAPTER_DIR_MISSING: adapter directory does not exist: {}",
            adapter_dir.display()
        );
    }
    let config_path = adapter_dir.join(ADAPTER_CONFIG_FILENAME);
    let model_path = adapter_dir.join(ADAPTER_MODEL_FILENAME);
    if !config_path.is_file() {
        bail!(
            "E_CA_SYNC_MISSING_FILE: required `{ADAPTER_CONFIG_FILENAME}` not found in {}",
            adapter_dir.display()
        );
    }
    if !model_path.is_file() {
        bail!(
            "E_CA_SYNC_MISSING_FILE: required `{ADAPTER_MODEL_FILENAME}` not found in {}",
            adapter_dir.display()
        );
    }
    let cfg_dig = stream_file_digests(&config_path)?;
    let model_dig = stream_file_digests(&model_path)?;
    let adapter_config = FileDigestRecord {
        filename: ADAPTER_CONFIG_FILENAME.to_owned(),
        bytes: cfg_dig.bytes,
        sha256: cfg_dig.sha256,
        blake3: Blake3Hex::parse(&cfg_dig.blake3)?,
    };
    let adapter_model = FileDigestRecord {
        filename: ADAPTER_MODEL_FILENAME.to_owned(),
        bytes: model_dig.bytes,
        sha256: model_dig.sha256,
        blake3: Blake3Hex::parse(&model_dig.blake3)?,
    };
    Ok(AdapterDigestManifest::sealed(adapter_config, adapter_model))
}

fn resolve_mantle_bin(explicit: Option<&Path>) -> PathBuf {
    if let Some(p) = explicit {
        return p.to_path_buf();
    }
    if let Ok(env_bin) = std::env::var("MANTLE_BIN")
        && !env_bin.trim().is_empty()
    {
        return PathBuf::from(env_bin.trim());
    }
    PathBuf::from("mantle")
}

/// Read incrementally from `reader` until either a complete JSON object is parsed or EOF.
fn read_mantle_share_stdout<R: Read>(mut reader: R) -> Result<String> {
    let mut collected: Vec<u8> = Vec::new();
    let mut byte = [0u8; 1];
    let mut saw_open_brace = false;
    let mut brace_depth: usize = 0;
    let mut in_string = false;
    let mut escaped = false;

    loop {
        let n = reader.read(&mut byte)?;
        if n == 0 {
            break;
        }
        if collected.len() >= MAX_MANTLE_STDOUT_BYTES {
            bail!(
                "E_CA_SYNC_MANTLE_STDOUT_LIMIT: mantle share stdout exceeded {MAX_MANTLE_STDOUT_BYTES} bytes"
            );
        }
        let b = byte[0];
        collected.push(b);

        if in_string {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_string = false;
            }
            continue;
        }

        match b {
            b'"' if saw_open_brace => in_string = true,
            b'{' => {
                saw_open_brace = true;
                brace_depth = brace_depth.saturating_add(1);
            }
            b'}' if saw_open_brace => {
                brace_depth = brace_depth.saturating_sub(1);
                if brace_depth == 0 {
                    let candidate = String::from_utf8_lossy(&collected);
                    if serde_json::from_str::<serde_json::Value>(candidate.trim()).is_ok() {
                        return Ok(candidate.into_owned());
                    }
                }
            }
            _ => {}
        }
    }

    Ok(String::from_utf8_lossy(&collected).into_owned())
}

/// Structured JSON receipt emitted by `rsi-tools ca-sync share`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CaSyncShareReceipt {
    pub ok: bool,
    pub file: String,
    pub bytes: u64,
    pub blake3: Blake3Hex,
    pub sha256: String,
    pub ticket: String,
    pub endpoint_id: Option<String>,
    pub mantle_bin: String,
    pub serving: bool,
}

/// Structured JSON receipt emitted by `rsi-tools ca-sync pull`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CaSyncPullReceipt {
    pub ok: bool,
    pub status: String,
    pub ticket: String,
    pub out: String,
    pub bytes: u64,
    pub blake3: Blake3Hex,
    pub sha256: String,
    pub expected_blake3: Blake3Hex,
    pub mantle_bin: String,
}

// ---------------------------------------------------------------------------
// Clap CLI Subcommand Definitions & Executors
// ---------------------------------------------------------------------------

/// Pure-Rust `ca-memo` CLI (`key`, `put`, `get`, `stats`).
#[derive(Debug, Subcommand)]
pub enum CaMemoCmd {
    /// Compute deterministic BLAKE3 memoization key (fails closed on `temperature != 0.0`).
    Key {
        #[arg(long)]
        arm: String,
        #[arg(long)]
        weights_sha: String,
        #[arg(long)]
        pool_sha: String,
        #[arg(long)]
        decode_cfg: String,
        #[arg(long, default_value = DEFAULT_ROUTER_SHA256)]
        router_sha: String,
        #[arg(long, default_value = DEFAULT_VERIFIER_ID)]
        verifier: String,
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        temperature: f64,
        #[arg(long, default_value = CA_MEMO_SCHEMA_VERSION)]
        schema_version: String,
    },
    /// Atomically write a payload + tamper-sealed BLAKE3 receipt into the memo store.
    Put {
        #[arg(long)]
        store_dir: PathBuf,
        #[arg(long)]
        key: String,
        #[arg(long)]
        payload: PathBuf,
    },
    /// Verify stored payload BLAKE3 digest against sealed receipt and copy out (exit 2=miss, 3=tamper).
    Get {
        #[arg(long)]
        store_dir: PathBuf,
        #[arg(long)]
        key: String,
        #[arg(long)]
        out: PathBuf,
    },
    /// Report entry count, total bytes, and valid/corrupt counts for a memo store.
    Stats {
        #[arg(long)]
        store_dir: PathBuf,
    },
}

/// Pure-Rust `ca-sync` CLI (`digest`, `share`, `pull`).
#[derive(Debug, Subcommand)]
pub enum CaSyncCmd {
    /// Emit deterministic SHA-256 + BLAKE3 JSON manifest for a PEFT LoRA adapter directory.
    Digest {
        #[arg(long)]
        adapter_dir: PathBuf,
        /// Optional expected manifest JSON file to verify against fail-closed.
        #[arg(long)]
        verify_against: Option<PathBuf>,
    },
    /// Publish a local file via `mantle share` and emit structured JSON with BLAKE3 digest + ticket.
    Share {
        #[arg(long)]
        file: PathBuf,
        /// Keep `mantle share` alive serving over Iroh QUIC after emitting the JSON receipt.
        #[arg(long)]
        serve: bool,
        /// Optional path to atomically write the JSON share receipt before serving.
        #[arg(long)]
        ticket_out: Option<PathBuf>,
        /// Optional explicit path to the `mantle` executable.
        #[arg(long)]
        mantle_bin: Option<PathBuf>,
    },
    /// Pull a file via `mantle pull` and verify its BLAKE3 digest fail-closed (removes bad output on mismatch).
    Pull {
        #[arg(long)]
        ticket: String,
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        expected_blake3: String,
        /// Optional explicit path to the `mantle` executable.
        #[arg(long)]
        mantle_bin: Option<PathBuf>,
    },
}

fn execute_ca_memo_put(store_dir: &Path, key: &str, payload: &Path) -> Result<CliExecOutput> {
    let normalized_key = normalize_hex64("key", key)?;
    if !payload.is_file() {
        bail!(
            "E_CA_MEMO_PAYLOAD_MISSING: payload path is not an existing file: {}",
            payload.display()
        );
    }
    let src_digests = stream_file_digests(payload)?;
    let (blob_path, receipt_path) = memo_entry_paths(store_dir, &normalized_key);
    let verified = atomic_copy_verified(payload, &blob_path, &src_digests.blake3)?;
    let receipt = CaMemoReceipt::sealed(
        normalized_key,
        verified.blake3,
        verified.sha256,
        verified.bytes,
        current_unix_timestamp(),
    );
    let mut receipt_bytes = serde_json::to_string_pretty(&receipt)?;
    receipt_bytes.push('\n');
    atomic_write_bytes(&receipt_path, receipt_bytes.as_bytes())?;
    let json = serde_json::to_string_pretty(&serde_json::json!({
        "ok": true,
        "status": "stored",
        "store_dir": store_dir.display().to_string(),
        "receipt": receipt,
    }))?;
    Ok(CliExecOutput {
        exit_code: CliExitCode::Ok,
        json,
    })
}

fn execute_ca_memo_get(store_dir: &Path, key: &str, out: &Path) -> Result<CliExecOutput> {
    let normalized_key = normalize_hex64("key", key)?;
    match inspect_memo_entry(store_dir, &normalized_key)? {
        MemoLookupStatus::Hit { receipt, blob_path } => {
            let copied = atomic_copy_verified(&blob_path, out, &receipt.payload_blake3)?;
            let json = serde_json::to_string_pretty(&serde_json::json!({
                "ok": true,
                "status": "hit",
                "key_blake3": receipt.key_blake3,
                "payload_blake3": copied.blake3,
                "payload_sha256": copied.sha256,
                "payload_bytes": copied.bytes,
                "out": out.display().to_string(),
            }))?;
            Ok(CliExecOutput {
                exit_code: CliExitCode::Ok,
                json,
            })
        }
        MemoLookupStatus::Miss => {
            let json = serde_json::to_string_pretty(&serde_json::json!({
                "ok": false,
                "status": "miss",
                "error_code": "E_CA_MEMO_MISS",
                "key_blake3": normalized_key,
                "store_dir": store_dir.display().to_string(),
            }))?;
            Ok(CliExecOutput {
                exit_code: CliExitCode::CacheMiss,
                json,
            })
        }
        MemoLookupStatus::Tamper { reason } => {
            let json = serde_json::to_string_pretty(&serde_json::json!({
                "ok": false,
                "status": "tamper",
                "error_code": "E_CA_MEMO_TAMPER",
                "key_blake3": normalized_key,
                "store_dir": store_dir.display().to_string(),
                "reason": reason,
            }))?;
            Ok(CliExecOutput {
                exit_code: CliExitCode::TamperDetected,
                json,
            })
        }
    }
}

/// Execute a [`CaMemoCmd`] and return structured JSON output + typed [`CliExitCode`].
pub fn execute_ca_memo_cmd(cmd: CaMemoCmd) -> Result<CliExecOutput> {
    match cmd {
        CaMemoCmd::Key {
            arm,
            weights_sha,
            pool_sha,
            decode_cfg,
            router_sha,
            verifier,
            temperature,
            schema_version,
        } => {
            let spec = CaMemoKeySpec {
                schema_version,
                arm_id: arm,
                weights_sha256: weights_sha,
                router_sha256: router_sha,
                pool_sha256: pool_sha,
                decode_cfg_json: decode_cfg,
                verifier_id: verifier,
                temperature,
            };
            let receipt = compute_memo_key_receipt(&spec)?;
            Ok(CliExecOutput {
                exit_code: CliExitCode::Ok,
                json: serde_json::to_string_pretty(&receipt)?,
            })
        }
        CaMemoCmd::Put {
            store_dir,
            key,
            payload,
        } => execute_ca_memo_put(&store_dir, &key, &payload),
        CaMemoCmd::Get {
            store_dir,
            key,
            out,
        } => execute_ca_memo_get(&store_dir, &key, &out),
        CaMemoCmd::Stats { store_dir } => {
            let report = compute_memo_stats(&store_dir)?;
            Ok(CliExecOutput {
                exit_code: CliExitCode::Ok,
                json: serde_json::to_string_pretty(&report)?,
            })
        }
    }
}

/// CLI entrypoint printing JSON output of [`execute_ca_memo_cmd`] and returning its [`CliExitCode`].
pub fn run_ca_memo_cmd(cmd: CaMemoCmd) -> Result<CliExitCode> {
    let out = execute_ca_memo_cmd(cmd)?;
    println!("{}", out.json);
    Ok(out.exit_code)
}

fn spawn_mantle_share(mantle_bin: &Path, file: &Path) -> Result<std::process::Child> {
    Command::new(mantle_bin)
        .arg("share")
        .arg("--json")
        .arg(file)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|err| {
            if err.kind() == io::ErrorKind::NotFound {
                anyhow::anyhow!(
                    "E_CA_SYNC_MANTLE_UNAVAILABLE: `mantle` binary `{}` not found on PATH; install Noble Mantle or pass --mantle-bin",
                    mantle_bin.display()
                )
            } else {
                anyhow::anyhow!(
                    "E_CA_SYNC_MANTLE_SPAWN_FAILED: failed to launch `{}` share: {err}",
                    mantle_bin.display()
                )
            }
        })
}

fn verify_parsed_share_against_local(
    parsed: &ParsedMantleShare,
    local: &StreamDigests,
) -> Result<()> {
    if let Some(ref reported_b3) = parsed.hash_hex
        && reported_b3 != &local.blake3
    {
        bail!(
            "E_CA_SYNC_DIGEST_MISMATCH: mantle share reported hash_hex={reported_b3} != local blake3={}",
            local.blake3
        );
    }
    if let Some(reported_bytes) = parsed.bytes
        && reported_bytes != local.bytes
    {
        bail!(
            "E_CA_SYNC_BYTES_MISMATCH: mantle share reported bytes={reported_bytes} != local bytes={}",
            local.bytes
        );
    }
    Ok(())
}

fn finalize_mantle_share_child(
    mut child: std::process::Child,
    mantle_bin: &Path,
    rendered: &str,
    serve: bool,
) -> Result<()> {
    if serve {
        println!("{rendered}");
        let _ = io::stdout().flush();
        let status = child
            .wait()
            .with_context(|| format!("wait on `{}` share", mantle_bin.display()))?;
        if !status.success() {
            bail!("E_CA_SYNC_MANTLE_SERVE_FAILED: mantle share exited with status {status}");
        }
    } else {
        if child.try_wait()?.is_none() {
            let _ = child.kill();
        }
        let _ = child.wait();
    }
    Ok(())
}

fn execute_ca_sync_share(
    file: &Path,
    serve: bool,
    ticket_out: Option<&Path>,
    mantle_bin_override: Option<&Path>,
) -> Result<CliExecOutput> {
    if !file.is_file() {
        bail!(
            "E_CA_SYNC_FILE_MISSING: share target is not an existing file: {}",
            file.display()
        );
    }
    let local_digests = stream_file_digests(file)?;
    let mantle_bin = resolve_mantle_bin(mantle_bin_override);
    let mut child = spawn_mantle_share(&mantle_bin, file)?;
    let stdout_pipe = child
        .stdout
        .take()
        .ok_or_else(|| anyhow::anyhow!("E_CA_SYNC_MANTLE_IO: failed to capture mantle stdout"))?;
    let stdout_text = read_mantle_share_stdout(stdout_pipe)?;

    let parsed = match parse_mantle_share_output(&stdout_text) {
        Ok(p) => p,
        Err(parse_err) => {
            let _ = child.kill();
            let output = child.wait_with_output().ok();
            let stderr_text = output
                .as_ref()
                .map(|o| String::from_utf8_lossy(&o.stderr).trim().to_owned())
                .unwrap_or_default();
            let stderr_display = if stderr_text.is_empty() {
                "<empty>"
            } else {
                &stderr_text
            };
            bail!("{parse_err} (mantle stderr: {stderr_display})");
        }
    };

    if let Err(err) = verify_parsed_share_against_local(&parsed, &local_digests) {
        let _ = child.kill();
        let _ = child.wait();
        return Err(err);
    }

    let receipt = CaSyncShareReceipt {
        ok: true,
        file: file.display().to_string(),
        bytes: local_digests.bytes,
        blake3: Blake3Hex::parse(&local_digests.blake3)?,
        sha256: local_digests.sha256,
        ticket: parsed.ticket,
        endpoint_id: parsed.endpoint_id,
        mantle_bin: mantle_bin.display().to_string(),
        serving: serve,
    };
    let rendered = serde_json::to_string_pretty(&receipt)?;

    if let Some(out_path) = ticket_out {
        let mut with_nl = rendered.clone();
        with_nl.push('\n');
        atomic_write_bytes(out_path, with_nl.as_bytes())?;
    }
    finalize_mantle_share_child(child, &mantle_bin, &rendered, serve)?;

    Ok(CliExecOutput {
        exit_code: CliExitCode::Ok,
        json: rendered,
    })
}

fn run_mantle_pull_process(mantle_bin: &Path, out: &Path, ticket: &str) -> Result<()> {
    let output = Command::new(mantle_bin)
        .arg("pull")
        .arg("--json")
        .arg("--out")
        .arg(out)
        .arg(ticket)
        .stdin(Stdio::null())
        .output()
        .map_err(|err| {
            if err.kind() == io::ErrorKind::NotFound {
                anyhow::anyhow!(
                    "E_CA_SYNC_MANTLE_UNAVAILABLE: `mantle` binary `{}` not found on PATH; install Noble Mantle or pass --mantle-bin",
                    mantle_bin.display()
                )
            } else {
                anyhow::anyhow!(
                    "E_CA_SYNC_MANTLE_SPAWN_FAILED: failed to launch `{}` pull: {err}",
                    mantle_bin.display()
                )
            }
        })?;

    if !output.status.success() {
        if out.exists() {
            let _ = fs::remove_file(out);
        }
        let stderr_text = String::from_utf8_lossy(&output.stderr);
        bail!(
            "E_CA_SYNC_PULL_FAILED: `mantle pull` exited with {}: {}",
            output.status,
            stderr_text.trim()
        );
    }
    if !out.is_file() {
        bail!(
            "E_CA_SYNC_PULL_MISSING_OUT: `mantle pull` succeeded but output file does not exist: {}",
            out.display()
        );
    }
    Ok(())
}

fn execute_ca_sync_pull(
    ticket: &str,
    out: &Path,
    expected_blake3: &str,
    mantle_bin_override: Option<&Path>,
) -> Result<CliExecOutput> {
    let trimmed_ticket = ticket.trim();
    if trimmed_ticket.is_empty() {
        bail!("E_CA_SYNC_EMPTY_TICKET: --ticket must not be empty");
    }
    let expected_hex = Blake3Hex::parse(expected_blake3)?;

    if let Some(parent) = out.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .with_context(|| format!("create parent dir {}", parent.display()))?;
    }

    let mantle_bin = resolve_mantle_bin(mantle_bin_override);
    run_mantle_pull_process(&mantle_bin, out, trimmed_ticket)?;

    let observed = stream_file_digests(out)?;
    if observed.blake3 != expected_hex.as_str() {
        fs::remove_file(out).with_context(|| {
            format!(
                "remove unverified output file after BLAKE3 mismatch: {}",
                out.display()
            )
        })?;
        let json = serde_json::to_string_pretty(&serde_json::json!({
            "ok": false,
            "status": "tamper",
            "error_code": "E_CA_SYNC_TAMPER",
            "ticket": trimmed_ticket,
            "out": out.display().to_string(),
            "removed_bad_output": true,
            "expected_blake3": expected_hex,
            "observed_blake3": observed.blake3,
            "observed_bytes": observed.bytes,
        }))?;
        return Ok(CliExecOutput {
            exit_code: CliExitCode::TamperDetected,
            json,
        });
    }

    let receipt = CaSyncPullReceipt {
        ok: true,
        status: "verified".to_owned(),
        ticket: trimmed_ticket.to_owned(),
        out: out.display().to_string(),
        bytes: observed.bytes,
        blake3: Blake3Hex::parse(&observed.blake3)?,
        sha256: observed.sha256,
        expected_blake3: expected_hex,
        mantle_bin: mantle_bin.display().to_string(),
    };
    Ok(CliExecOutput {
        exit_code: CliExitCode::Ok,
        json: serde_json::to_string_pretty(&receipt)?,
    })
}

/// Execute a [`CaSyncCmd`] and return structured JSON output + typed [`CliExitCode`].
pub fn execute_ca_sync_cmd(cmd: CaSyncCmd) -> Result<CliExecOutput> {
    match cmd {
        CaSyncCmd::Digest {
            adapter_dir,
            verify_against,
        } => {
            let observed = compute_adapter_dir_manifest(&adapter_dir)?;
            if let Some(expected_path) = verify_against {
                let raw = fs::read_to_string(&expected_path).with_context(|| {
                    format!("read expected manifest {}", expected_path.display())
                })?;
                let expected: AdapterDigestManifest = serde_json::from_str(&raw)
                    .with_context(|| format!("parse manifest {}", expected_path.display()))?;
                if let Err(err) = verify_adapter_manifest_digests(&expected, &observed) {
                    let json = serde_json::to_string_pretty(&serde_json::json!({
                        "ok": false,
                        "status": "tamper",
                        "error_code": err.error_code(),
                        "reason": err.to_string(),
                        "observed": observed,
                    }))?;
                    return Ok(CliExecOutput {
                        exit_code: CliExitCode::TamperDetected,
                        json,
                    });
                }
            }
            Ok(CliExecOutput {
                exit_code: CliExitCode::Ok,
                json: serde_json::to_string_pretty(&observed)?,
            })
        }
        CaSyncCmd::Share {
            file,
            serve,
            ticket_out,
            mantle_bin,
        } => execute_ca_sync_share(&file, serve, ticket_out.as_deref(), mantle_bin.as_deref()),
        CaSyncCmd::Pull {
            ticket,
            out,
            expected_blake3,
            mantle_bin,
        } => execute_ca_sync_pull(&ticket, &out, &expected_blake3, mantle_bin.as_deref()),
    }
}

/// CLI entrypoint printing JSON output of [`execute_ca_sync_cmd`] and returning its [`CliExitCode`].
pub fn run_ca_sync_cmd(cmd: CaSyncCmd) -> Result<CliExitCode> {
    let suppress_duplicate_print = matches!(cmd, CaSyncCmd::Share { serve: true, .. });
    let out = execute_ca_sync_cmd(cmd)?;
    if !suppress_duplicate_print {
        println!("{}", out.json);
    }
    Ok(out.exit_code)
}

// ---------------------------------------------------------------------------
// Comprehensive Unit & E2E Tests (Zero Recursive-Delete Helpers!)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn cleanup_tree_leaf_by_leaf(dir: &Path) {
        if let Ok(entries) = fs::read_dir(dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    cleanup_tree_leaf_by_leaf(&path);
                } else {
                    let _ = fs::remove_file(&path);
                }
            }
        }
        let _ = fs::remove_dir(dir);
    }

    struct ScopedTestDir(PathBuf);

    impl ScopedTestDir {
        fn new(tag: &str) -> Self {
            let seq = TEMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "rsi_tools_iroh_ca_{tag}_{}_{seq}",
                std::process::id()
            ));
            fs::create_dir_all(&dir).expect("create scoped test dir");
            Self(dir)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for ScopedTestDir {
        fn drop(&mut self) {
            cleanup_tree_leaf_by_leaf(&self.0);
        }
    }

    fn base_key_spec() -> CaMemoKeySpec {
        CaMemoKeySpec {
            schema_version: CA_MEMO_SCHEMA_VERSION.to_owned(),
            arm_id: "G1_candidate".to_owned(),
            weights_sha256: "a".repeat(64),
            router_sha256: "b".repeat(64),
            pool_sha256: "c".repeat(64),
            decode_cfg_json: r#"{"max_tokens":1024,"top_p":1.0,"temperature":0.0}"#.to_owned(),
            verifier_id: "noble-nssa-v2".to_owned(),
            temperature: 0.0,
        }
    }

    #[test]
    fn memo_key_rejects_non_zero_and_non_finite_temperatures_fail_closed() {
        for bad_temp in [0.1, -0.1, 1e-9, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut spec = base_key_spec();
            spec.temperature = bad_temp;
            let err = compute_memo_key_blake3(&spec)
                .expect_err("non-zero or non-finite temperature must be rejected");
            assert_eq!(err.error_code(), "E_CA_MEMO_NON_DETERMINISTIC_TEMP");
        }

        // Also reject non-zero temperature hidden inside decode_cfg JSON even if CLI temperature is 0.0!
        let mut hidden_stoch = base_key_spec();
        hidden_stoch.temperature = 0.0;
        hidden_stoch.decode_cfg_json = r#"{"max_tokens":512,"temperature":0.2}"#.to_owned();
        let err = compute_memo_key_blake3(&hidden_stoch)
            .expect_err("stochastic decode_cfg.temperature must be rejected fail-closed");
        assert_eq!(err.error_code(), "E_CA_MEMO_NON_DETERMINISTIC_TEMP");

        // IEEE -0.0 and +0.0 are both deterministic zero and MUST produce the exact same BLAKE3 key.
        let mut pos_zero = base_key_spec();
        pos_zero.temperature = 0.0;
        pos_zero.decode_cfg_json = r#"{"temperature": 0.0, "max_tokens": 1024}"#.to_owned();

        let mut neg_zero = base_key_spec();
        neg_zero.temperature = -0.0;
        neg_zero.decode_cfg_json = r#"{"max_tokens": 1024, "temperature": -0.0}"#.to_owned();

        let k_pos = compute_memo_key_blake3(&pos_zero).expect("+0.0 must succeed");
        let k_neg = compute_memo_key_blake3(&neg_zero).expect("-0.0 must succeed");
        assert_eq!(k_pos, k_neg);
        assert!(is_valid_hex64(&k_pos));
    }

    #[test]
    fn memo_key_stability_canonicalization_and_single_field_sensitivity() {
        let s1 = base_key_spec();
        let mut s1_reordered = base_key_spec();
        s1_reordered.weights_sha256 = "A".repeat(64);
        s1_reordered.decode_cfg_json =
            r#"{ "temperature" : 0.0 , "top_p" : 1.0 , "max_tokens" : 1024 }"#.to_owned();

        let k1 = compute_memo_key_blake3(&s1).expect("k1");
        let k1_re = compute_memo_key_blake3(&s1_reordered).expect("k1 reordered");
        assert_eq!(
            k1, k1_re,
            "canonical JSON key order, whitespace, and hex case must yield identical BLAKE3 keys"
        );

        // Mutating ANY single field MUST change the BLAKE3 key.
        let mut mutations: Vec<(&str, CaMemoKeySpec)> = Vec::new();
        let mut m = base_key_spec();
        m.schema_version = "rsi-ca-memo/2".to_owned();
        mutations.push(("schema_version", m));

        let mut m = base_key_spec();
        m.arm_id = "G1_placebo".to_owned();
        mutations.push(("arm_id", m));

        let mut m = base_key_spec();
        m.weights_sha256 = "d".repeat(64);
        mutations.push(("weights_sha256", m));

        let mut m = base_key_spec();
        m.router_sha256 = "e".repeat(64);
        mutations.push(("router_sha256", m));

        let mut m = base_key_spec();
        m.pool_sha256 = "f".repeat(64);
        mutations.push(("pool_sha256", m));

        let mut m = base_key_spec();
        m.decode_cfg_json = r#"{"max_tokens":2048,"top_p":1.0,"temperature":0.0}"#.to_owned();
        mutations.push(("decode_cfg_json", m));

        let mut m = base_key_spec();
        m.verifier_id = "noble-nssa-v3".to_owned();
        mutations.push(("verifier_id", m));

        let mut seen = BTreeSet::new();
        seen.insert(k1.clone());
        for (field, spec) in mutations {
            let km = compute_memo_key_blake3(&spec).expect("mutated key");
            assert_ne!(km, k1, "changing `{field}` must alter BLAKE3 memo key");
            assert!(
                seen.insert(km),
                "changing `{field}` collided with another field mutation"
            );
        }
    }

    #[test]
    fn memo_store_put_get_hit_miss_stats_and_tamper_refusal() {
        let tmp = ScopedTestDir::new("memo_store");
        let store_dir = tmp.path().join("store");
        let payload_in = tmp.path().join("eval_result.json");
        let payload_out = tmp.path().join("fetched.json");
        let tampered_out = tmp.path().join("tampered_out.json");

        let payload_bytes = br#"{"passed":true,"score":0.875,"tasks":48}"#;
        fs::write(&payload_in, payload_bytes).expect("write payload");

        // 1. Compute key via CLI executor.
        let key_out = execute_ca_memo_cmd(CaMemoCmd::Key {
            arm: "G1_w2".to_owned(),
            weights_sha: "1".repeat(64),
            pool_sha: "2".repeat(64),
            decode_cfg: r#"{"max_tokens":512,"temperature":0.0}"#.to_owned(),
            router_sha: DEFAULT_ROUTER_SHA256.to_owned(),
            verifier: "triton-v1".to_owned(),
            temperature: 0.0,
            schema_version: CA_MEMO_SCHEMA_VERSION.to_owned(),
        })
        .expect("ca-memo key must succeed");
        assert_eq!(key_out.exit_code, CliExitCode::Ok);
        let key_rcpt: CaMemoKeyReceipt =
            serde_json::from_str(&key_out.json).expect("parse key receipt");

        // 2. Get before put -> distinct CacheMiss (exit code 2), output file not created.
        let miss = execute_ca_memo_cmd(CaMemoCmd::Get {
            store_dir: store_dir.clone(),
            key: key_rcpt.key_blake3.clone(),
            out: payload_out.clone(),
        })
        .expect("miss must return structured output");
        assert_eq!(miss.exit_code, CliExitCode::CacheMiss);
        assert_eq!(miss.exit_code.as_i32(), 2);
        assert!(!payload_out.exists());

        // 3. Put payload atomically with sealed receipt.
        let put = execute_ca_memo_cmd(CaMemoCmd::Put {
            store_dir: store_dir.clone(),
            key: key_rcpt.key_blake3.clone(),
            payload: payload_in.clone(),
        })
        .expect("ca-memo put must succeed");
        assert_eq!(put.exit_code, CliExitCode::Ok);

        // 4. Get -> verified hit (exit code 0) and byte-identical output.
        let hit = execute_ca_memo_cmd(CaMemoCmd::Get {
            store_dir: store_dir.clone(),
            key: key_rcpt.key_blake3.clone(),
            out: payload_out.clone(),
        })
        .expect("ca-memo get hit must succeed");
        assert_eq!(hit.exit_code, CliExitCode::Ok);
        assert_eq!(fs::read(&payload_out).expect("read fetched"), payload_bytes);

        // 5. Stats -> 1 valid, 0 corrupt.
        let stats_ok = execute_ca_memo_cmd(CaMemoCmd::Stats {
            store_dir: store_dir.clone(),
        })
        .expect("stats");
        let stats_rep: CaMemoStatsReport =
            serde_json::from_str(&stats_ok.json).expect("parse stats");
        assert!(stats_rep.ok);
        assert_eq!(stats_rep.entries, 1);
        assert_eq!(stats_rep.valid_entries, 1);
        assert_eq!(stats_rep.corrupt_entries, 0);
        assert_eq!(
            stats_rep.total_bytes,
            u64::try_from(payload_bytes.len()).expect("len")
        );

        // 6. Tamper with stored payload blob -> get MUST fail closed with exit code 3 and NOT write out!
        let (blob_path, receipt_path) = memo_entry_paths(&store_dir, &key_rcpt.key_blake3);
        fs::write(&blob_path, br#"{"passed":true,"score":0.999,"tasks":48}"#).expect("tamper blob");

        let tamper = execute_ca_memo_cmd(CaMemoCmd::Get {
            store_dir: store_dir.clone(),
            key: key_rcpt.key_blake3.clone(),
            out: tampered_out.clone(),
        })
        .expect("tamper must return structured output");
        assert_eq!(tamper.exit_code, CliExitCode::TamperDetected);
        assert_eq!(tamper.exit_code.as_i32(), 3);
        assert!(
            !tampered_out.exists(),
            "tampered entry must NEVER be copied to --out"
        );
        let tamper_val: serde_json::Value =
            serde_json::from_str(&tamper.json).expect("parse tamper json");
        assert_eq!(tamper_val["error_code"], "E_CA_MEMO_TAMPER");

        // 7. Stats reflects the tampered entry as corrupt.
        let stats_bad = execute_ca_memo_cmd(CaMemoCmd::Stats {
            store_dir: store_dir.clone(),
        })
        .expect("stats after tamper");
        let bad_rep: CaMemoStatsReport =
            serde_json::from_str(&stats_bad.json).expect("parse bad stats");
        assert!(!bad_rep.ok);
        assert_eq!(bad_rep.entries, 1);
        assert_eq!(bad_rep.valid_entries, 0);
        assert_eq!(bad_rep.corrupt_entries, 1);

        // 8. Restoring blob but tampering with receipt JSON seal -> ALSO refused with exit code 3!
        fs::write(&blob_path, payload_bytes).expect("restore blob");
        let mut rcpt: CaMemoReceipt =
            serde_json::from_str(&fs::read_to_string(&receipt_path).expect("read rcpt"))
                .expect("parse rcpt");
        rcpt.stored_at_unix = rcpt.stored_at_unix.saturating_add(1);
        fs::write(
            &receipt_path,
            serde_json::to_string_pretty(&rcpt).expect("ser rcpt"),
        )
        .expect("write tampered rcpt");
        let seal_tamper = execute_ca_memo_cmd(CaMemoCmd::Get {
            store_dir,
            key: key_rcpt.key_blake3,
            out: tampered_out.clone(),
        })
        .expect("seal tamper output");
        assert_eq!(seal_tamper.exit_code, CliExitCode::TamperDetected);
        assert!(!tampered_out.exists());
    }

    #[test]
    fn ca_sync_digest_deterministic_and_tamper_rejected() {
        let tmp = ScopedTestDir::new("ca_sync_digest");
        let adapter_dir = tmp.path().join("adapter_g1");
        fs::create_dir_all(&adapter_dir).expect("create adapter dir");

        let cfg_bytes = br#"{"r":8,"lora_alpha":16,"target_modules":["q_proj","v_proj"]}"#;
        let model_bytes = b"FAKE_SAFETENSORS_WEIGHTS_PAYLOAD_0123456789";
        fs::write(adapter_dir.join(ADAPTER_CONFIG_FILENAME), cfg_bytes).expect("write config");
        fs::write(adapter_dir.join(ADAPTER_MODEL_FILENAME), model_bytes).expect("write model");

        let d1 = execute_ca_sync_cmd(CaSyncCmd::Digest {
            adapter_dir: adapter_dir.clone(),
            verify_against: None,
        })
        .expect("digest 1");
        assert_eq!(d1.exit_code, CliExitCode::Ok);
        let m1: AdapterDigestManifest = serde_json::from_str(&d1.json).expect("parse m1");
        assert_eq!(m1.adapter_config.sha256, sha256_hex(cfg_bytes));
        assert_eq!(m1.adapter_config.blake3.as_str(), blake3_hex(cfg_bytes));
        assert_eq!(m1.adapter_model.sha256, sha256_hex(model_bytes));
        assert_eq!(m1.adapter_model.blake3.as_str(), blake3_hex(model_bytes));

        let manifest_path = tmp.path().join("expected_manifest.json");
        fs::write(&manifest_path, &d1.json).expect("write expected manifest");

        // Re-running digest with --verify-against must pass cleanly.
        let d2 = execute_ca_sync_cmd(CaSyncCmd::Digest {
            adapter_dir: adapter_dir.clone(),
            verify_against: Some(manifest_path.clone()),
        })
        .expect("digest 2 verify");
        assert_eq!(d2.exit_code, CliExitCode::Ok);
        let m2: AdapterDigestManifest = serde_json::from_str(&d2.json).expect("parse m2");
        assert_eq!(m1, m2);
        verify_adapter_manifest_digests(&m1, &m2).expect("pure manifest verify");

        // Tamper 1 byte in adapter_model.safetensors -> BOTH pure helper and CLI reject fail-closed!
        fs::write(
            adapter_dir.join(ADAPTER_MODEL_FILENAME),
            b"FAKE_SAFETENSORS_WEIGHTS_PAYLOAD_012345678X",
        )
        .expect("tamper model");

        let observed_tampered =
            compute_adapter_dir_manifest(&adapter_dir).expect("hash tampered dir");
        let err = verify_adapter_manifest_digests(&m1, &observed_tampered)
            .expect_err("tampered model must be rejected");
        assert_eq!(err.error_code(), "E_CA_SYNC_DIGEST_MISMATCH");

        let cli_tamper = execute_ca_sync_cmd(CaSyncCmd::Digest {
            adapter_dir,
            verify_against: Some(manifest_path),
        })
        .expect("cli tamper returns structured output");
        assert_eq!(cli_tamper.exit_code, CliExitCode::TamperDetected);
        let val: serde_json::Value =
            serde_json::from_str(&cli_tamper.json).expect("parse cli tamper json");
        assert_eq!(val["error_code"], "E_CA_SYNC_DIGEST_MISMATCH");
    }

    #[test]
    fn ca_sync_share_and_pull_fail_closed_on_missing_mantle_and_blake3_mismatch() {
        let tmp = ScopedTestDir::new("ca_sync_mock");
        let src_file = tmp.path().join("adapter_model.safetensors");
        let payload = b"REAL_ADAPTER_BYTES_FOR_P2P_SYNC_CHECK";
        fs::write(&src_file, payload).expect("write src");
        let expected_b3 = blake3_hex(payload);

        // 1. Missing mantle binary MUST fail closed with E_CA_SYNC_MANTLE_UNAVAILABLE.
        let missing_bin = tmp.path().join("nonexistent-mantle-binary");
        let err = execute_ca_sync_cmd(CaSyncCmd::Share {
            file: src_file.clone(),
            serve: false,
            ticket_out: None,
            mantle_bin: Some(missing_bin.clone()),
        })
        .expect_err("missing mantle must fail closed");
        assert!(err.to_string().contains("E_CA_SYNC_MANTLE_UNAVAILABLE"));

        // 2. Executable mock mantle script to test share + pull match + pull tamper cleanup.
        let mock_bin = tmp.path().join("mock-mantle.sh");
        let script = format!(
            "#!/bin/sh\n\
             set -eu\n\
             cmd=\"$1\"; shift\n\
             if [ \"$cmd\" = \"share\" ]; then\n\
               printf '{{\"ticket\":\"blobmockticket123\",\"hash_hex\":\"{expected_b3}\",\"bytes\":{},\"endpoint_id\":\"ep_test_01\"}}\\n'\n\
               exit 0\n\
             fi\n\
             if [ \"$cmd\" = \"pull\" ]; then\n\
               out=\"\"\n\
               ticket=\"\"\n\
               while [ $# -gt 0 ]; do\n\
                 case \"$1\" in\n\
                   --json) shift ;;\n\
                   --out) out=\"$2\"; shift 2 ;;\n\
                   *) ticket=\"$1\"; shift ;;\n\
                 esac\n\
               done\n\
               if [ \"$ticket\" = \"blobmockticket123\" ]; then\n\
                 cp \"{}\" \"$out\"\n\
               else\n\
                 printf 'CORRUPTED_BYTES' > \"$out\"\n\
               fi\n\
               printf '{{\"ok\":true}}\\n'\n\
               exit 0\n\
             fi\n\
             exit 1\n",
            payload.len(),
            src_file.display()
        );
        fs::write(&mock_bin, script).expect("write mock mantle");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let mut perms = fs::metadata(&mock_bin).expect("meta").permissions();
            perms.set_mode(0o755);
            fs::set_permissions(&mock_bin, perms).expect("chmod +x");
        }

        // 3. Share succeeds and verifies local BLAKE3 == mantle hash_hex.
        let ticket_file = tmp.path().join("share_receipt.json");
        let share_out = execute_ca_sync_cmd(CaSyncCmd::Share {
            file: src_file.clone(),
            serve: false,
            ticket_out: Some(ticket_file.clone()),
            mantle_bin: Some(mock_bin.clone()),
        })
        .expect("share must succeed");
        assert_eq!(share_out.exit_code, CliExitCode::Ok);
        let share_rcpt: CaSyncShareReceipt =
            serde_json::from_str(&share_out.json).expect("parse share receipt");
        assert_eq!(share_rcpt.blake3.as_str(), expected_b3);
        assert_eq!(share_rcpt.ticket, "blobmockticket123");
        assert!(ticket_file.is_file());

        // 4. Pull with matching BLAKE3 succeeds.
        let good_out = tmp.path().join("pulled_good.safetensors");
        let pull_ok = execute_ca_sync_cmd(CaSyncCmd::Pull {
            ticket: "blobmockticket123".to_owned(),
            out: good_out.clone(),
            expected_blake3: expected_b3.clone(),
            mantle_bin: Some(mock_bin.clone()),
        })
        .expect("good pull");
        assert_eq!(pull_ok.exit_code, CliExitCode::Ok);
        assert_eq!(fs::read(&good_out).expect("read good_out"), payload);

        // 5. Pull with mismatched BLAKE3 MUST fail closed (exit code 3) AND remove bad output file!
        let bad_out = tmp.path().join("pulled_bad.safetensors");
        let pull_bad = execute_ca_sync_cmd(CaSyncCmd::Pull {
            ticket: "blobtampered999".to_owned(),
            out: bad_out.clone(),
            expected_blake3: expected_b3,
            mantle_bin: Some(mock_bin),
        })
        .expect("tampered pull returns structured output");
        assert_eq!(pull_bad.exit_code, CliExitCode::TamperDetected);
        assert_eq!(pull_bad.exit_code.as_i32(), 3);
        assert!(
            !bad_out.exists(),
            "bad pulled output file MUST be removed via remove_file on BLAKE3 mismatch"
        );
        let bad_val: serde_json::Value =
            serde_json::from_str(&pull_bad.json).expect("parse bad pull json");
        assert_eq!(bad_val["error_code"], "E_CA_SYNC_TAMPER");
        assert_eq!(bad_val["removed_bad_output"], true);
    }
}

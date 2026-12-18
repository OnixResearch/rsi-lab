//! Pure-Rust Unison-style `#t` / `#eq` Content-Addressed 3-Tier Formal + Statistical Gödel Corpus.
//!
//! Aligns cleanly with `noble-lang` Spec §12 (Structural Identity: `P-ID-01`, `P-ID-04`, `P-ID-05`,
//! `P-ID-06`, `K-LIVE-01`) and `rsi-lab` `AGENTS.md` §2 statistical governance:
//!
//! 1. **Two-Tier Content Addressing (`#t` + `#eq`):**
//!    - [`TermHash`] (`#t:<sha256>`): immutable structural identity over canonical recipe bytes,
//!      pinned dependency `#t` hashes, and canonical [`StackEffectSignature`] — invariant to source
//!      names, comments, whitespace, spans, and separately attached proofs (`P-ID-01`, `P-ID-06`).
//!    - [`EquivRoot`] (`#eq:<sha256>`): equivalence class grouping all `#t` terms formally proven
//!      equivalent (`ngraph-cert/3`, `noble-eq-trace/v1`, or Lean 4.35 theorem), automatically
//!      maintaining the lowest-cost canonical `#t` representative.
//! 2. **Monotonic Append-Only Hierarchical Namespaces:**
//!    - `core.proven.*` (Tier 0), `empirical.certified.*` / `rsi.gen1.promoted.*` /
//!      `rsi.gen2.promoted.*` (Tier 1), and `rsi.quarantine.*` (Tier 2).
//!    - **Monotonic Semantic Invariance:** updating an existing namespace binding is permitted
//!      *if and only if* the candidate `#t` belongs to the **exact same `#eq`** equivalence class
//!      and achieves strictly lower cost (`new_cost < current_cost`). Any attempt to rebind a name
//!      to a semantically different `#eq` fails closed.
//! 3. **3-Tier Fail-Closed Gödel Admission Gates:**
//!    - **Tier 0 (`core.proven.*`):** requires verified [`PortableProofCertificate`] (`ngraph-cert/3`,
//!      `noble-eq-trace/v1`, or Lean 4.35), [`PrefixEffectStepper`] stack/effect acceptance, and exact
//!      pinned [`TcbRevisionManifest`] match.
//!    - **Tier 1 (`empirical.certified.*` / `rsi.gen*.promoted.*`):** requires formal safety/bounds
//!      receipt + single-use blind `environment-lab` lockbox (`expected == {}`, anti-replay) + exact
//!      stratified one-sided `p < alpha_allocated` (via [`crate::stats::stratified_exact_paired_test`])
//!      + zero solo/retention regressions (`AGENTS.md` §2.4).
//!    - **Tier 2 (`rsi.quarantine.*`):** requires static stack/effect check + public test vectors;
//!      hard-blocked from [`GodelCorpusStore::global_pull`] and Tier 0 promotion without formal proof.
//! 4. **Frozen Pre-Eval Merkle Snapshot & Anti-Contamination Auditor:**
//!    - Deterministic domain-separated SHA-256 Merkle root (`0x00` leaf / `0x01` internal node) over
//!      the entire namespace tree prior to blind evaluation, with inclusion proofs and fail-closed
//!      [`AntiContaminationAuditor`] rejecting any post-cutoff, lockbox-derived, mutated, or
//!      quarantined `#t` resolution.
//! 5. **Pluggable `noble-lang` Upgrade Traits & Concurrent Swarm Hash-Memoization:**
//!    - [`CanonicalRecipeCodec`], [`PrefixEffectStepper`], [`PortableProofVerifier`], and sharded
//!      [`SwarmHashMemoTable`] (`#t` + `#eq` canonicalized concurrent memoization).

use crate::stats::{StratifiedExactResult, stratified_exact_paired_test};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;
use std::sync::RwLock;
use std::sync::atomic::{AtomicU64, Ordering};
use thiserror::Error;

/// Experimental canonical recipe codec version label (Noble Spec §12 `P-ID-04`).
pub const DEFAULT_CANONICAL_CODEC_VERSION: &str = "noble-recipe-canon/v0-exp";
pub const TERM_HASH_PREFIX: &str = "#t:";
pub const EQUIV_ROOT_PREFIX: &str = "#eq:";

const TERM_HASH_DOMAIN: &[u8] = b"onix.rsi.godel.term.v1\x00";
const EQUIV_ROOT_DOMAIN: &[u8] = b"onix.rsi.godel.equiv.v1\x00";
const TCB_MANIFEST_DOMAIN: &[u8] = b"onix.rsi.godel.tcb.v1\x00";
const MERKLE_LEAF_DOMAIN: &[u8] = b"\x00onix.rsi.godel.merkle.leaf.v1\x00";
const MERKLE_NODE_DOMAIN: &[u8] = b"\x01onix.rsi.godel.merkle.node.v1\x00";
const MERKLE_EMPTY_DOMAIN: &[u8] = b"\x02onix.rsi.godel.merkle.empty.v1\x00";

/// Fail-closed error taxonomy for the 3-tier Gödel corpus store, admission gates, and auditor.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum GodelAdmissionError {
    #[error("invalid content hash `{value}`: {reason}")]
    InvalidHashFormat { value: String, reason: String },

    #[error("invalid namespace `{namespace}`: {reason}")]
    InvalidNamespace { namespace: String, reason: String },

    #[error("namespace `{namespace}` requires tier `{required}`, got `{provided}`")]
    NamespaceTierMismatch {
        namespace: String,
        required: String,
        provided: String,
    },

    #[error("TCB revision drift on `{field}`: expected `{expected}`, got `{actual}`")]
    TcbDrift {
        field: String,
        expected: String,
        actual: String,
    },

    #[error("static stack/effect check failed: {reason}")]
    StackEffectRejected { reason: String },

    #[error("canonical recipe encoding failed: {reason}")]
    CanonicalEncodingRejected { reason: String },

    #[error("portable proof verification failed ({code}): {reason}")]
    ProofVerificationRejected { code: String, reason: String },

    #[error("certificate payload digest mismatch: declared `{declared}`, computed `{computed}`")]
    CertificatePayloadTampered { declared: String, computed: String },

    #[error("certificate target mismatch: expected `{expected}`, got `{actual}`")]
    CertificateEndpointMismatch { expected: String, actual: String },

    #[error(
        "monotonic semantic invariance violation on `{namespace}`: existing equiv `{existing_equiv}` != attempted `{attempted_equiv}`"
    )]
    SemanticInvarianceViolation {
        namespace: String,
        existing_equiv: String,
        attempted_equiv: String,
    },

    #[error(
        "non-monotonic cost regression on `{namespace}`: existing cost {existing_cost} <= attempted {attempted_cost}"
    )]
    NonMonotonicCostRegression {
        namespace: String,
        existing_cost: u64,
        attempted_cost: u64,
    },

    #[error("unknown term hash `{term}` in corpus store")]
    UnknownTerm { term: String },

    #[error("unknown namespace `{namespace}` in corpus store")]
    UnknownNamespace { namespace: String },

    #[error("quarantined namespace `{namespace}` is hard-blocked from global pull")]
    QuarantineBlockedFromGlobalPull { namespace: String },

    #[error("quarantined namespace `{namespace}` cannot be promoted without Tier-0 formal proof")]
    QuarantinePromotionBlocked { namespace: String },

    #[error("Tier-1 safety/bounds receipt missing or invalid: {reason}")]
    SafetyReceiptRejected { reason: String },

    #[error("Tier-1 blind lockbox `{lockbox_id}` rejected: {reason}")]
    InvalidBlindLockbox { lockbox_id: String, reason: String },

    #[error("single-use blind lockbox `{lockbox_id}` was already consumed (replay blocked)")]
    ReplayedLockbox { lockbox_id: String },

    #[error(
        "Tier-1 statistical gate rejected: exact stratified p={p_value} >= alpha_allocated={alpha_allocated} (net_gains={net_gains})"
    )]
    InsufficientStatisticalEvidence {
        p_value: String,
        alpha_allocated: String,
        net_gains: isize,
    },

    #[error("Tier-1 solo/retention regression rejected: {reason}")]
    RetentionRegression { reason: String },

    #[error("Tier-2 public test vectors failed ({passed}/{total})")]
    PublicTestVectorsFailed { passed: usize, total: usize },

    #[error("frozen Merkle snapshot tampered: declared `{declared}`, recomputed `{recomputed}`")]
    MerkleSnapshotTampered {
        declared: String,
        recomputed: String,
    },

    #[error("pre-eval anti-contamination violation ({count} violation(s)): {summary}")]
    PreEvalContaminationDetected { count: usize, summary: String },
}

// ---------------------------------------------------------------------------
// Deterministic Hashing & Canonical JSON Helpers
// ---------------------------------------------------------------------------

fn hex_encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex_encode(&hasher.finalize())
}

pub fn is_valid_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Recursively sort JSON object keys for deterministic canonical serialization.
pub fn canonicalize_json(value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut sorted = serde_json::Map::new();
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            for k in keys {
                sorted.insert(k.clone(), canonicalize_json(&map[k]));
            }
            Value::Object(sorted)
        }
        Value::Array(items) => Value::Array(items.iter().map(canonicalize_json).collect()),
        other => other.clone(),
    }
}

pub fn canonical_json_sha256(value: &Value) -> String {
    let canon = canonicalize_json(value);
    let bytes = serde_json::to_vec(&canon).unwrap_or_default();
    sha256_hex(&bytes)
}

fn update_len_prefixed(hasher: &mut Sha256, bytes: &[u8]) {
    hasher.update((bytes.len() as u64).to_le_bytes());
    hasher.update(bytes);
}

// ---------------------------------------------------------------------------
// Two-Tier Content Addressing: `#t` (`TermHash`) and `#eq` (`EquivRoot`)
// ---------------------------------------------------------------------------

/// Content-addressed structural term identity (`#t:<64-hex-sha256>`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct TermHash(String);

impl TermHash {
    pub fn parse(raw: impl Into<String>) -> Result<Self, GodelAdmissionError> {
        let s = raw.into();
        let Some(hex) = s.strip_prefix(TERM_HASH_PREFIX) else {
            return Err(GodelAdmissionError::InvalidHashFormat {
                value: s,
                reason: format!("must start with `{TERM_HASH_PREFIX}`"),
            });
        };
        if !is_valid_sha256_hex(hex) {
            return Err(GodelAdmissionError::InvalidHashFormat {
                value: s,
                reason: "expected 64 lowercase hex characters".into(),
            });
        }
        Ok(Self(s))
    }

    pub fn from_canonical_recipe(
        codec_version: &str,
        canonical_recipe_bytes: &[u8],
        pinned_dependencies: &[TermHash],
        stack_signature: &StackEffectSignature,
    ) -> Self {
        let mut hasher = Sha256::new();
        hasher.update(TERM_HASH_DOMAIN);
        update_len_prefixed(&mut hasher, codec_version.as_bytes());
        update_len_prefixed(&mut hasher, canonical_recipe_bytes);
        hasher.update((pinned_dependencies.len() as u64).to_le_bytes());
        for dep in pinned_dependencies {
            update_len_prefixed(&mut hasher, dep.as_str().as_bytes());
        }
        let sig_bytes = stack_signature.canonical_bytes();
        update_len_prefixed(&mut hasher, &sig_bytes);
        Self(format!(
            "{TERM_HASH_PREFIX}{}",
            hex_encode(&hasher.finalize())
        ))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }

    pub fn hex(&self) -> &str {
        &self.0[TERM_HASH_PREFIX.len()..]
    }
}

impl fmt::Display for TermHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Canonical equivalence-class root (`#eq:<64-hex-sha256>`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct EquivRoot(String);

impl EquivRoot {
    pub fn parse(raw: impl Into<String>) -> Result<Self, GodelAdmissionError> {
        let s = raw.into();
        let Some(hex) = s.strip_prefix(EQUIV_ROOT_PREFIX) else {
            return Err(GodelAdmissionError::InvalidHashFormat {
                value: s,
                reason: format!("must start with `{EQUIV_ROOT_PREFIX}`"),
            });
        };
        if !is_valid_sha256_hex(hex) {
            return Err(GodelAdmissionError::InvalidHashFormat {
                value: s,
                reason: "expected 64 lowercase hex characters".into(),
            });
        }
        Ok(Self(s))
    }

    pub fn from_genesis_term(genesis: &TermHash, stack_signature: &StackEffectSignature) -> Self {
        let mut hasher = Sha256::new();
        hasher.update(EQUIV_ROOT_DOMAIN);
        update_len_prefixed(&mut hasher, genesis.as_str().as_bytes());
        let sig_bytes = stack_signature.canonical_bytes();
        update_len_prefixed(&mut hasher, &sig_bytes);
        Self(format!(
            "{EQUIV_ROOT_PREFIX}{}",
            hex_encode(&hasher.finalize())
        ))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }

    pub fn hex(&self) -> &str {
        &self.0[EQUIV_ROOT_PREFIX.len()..]
    }
}

impl fmt::Display for EquivRoot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

// ---------------------------------------------------------------------------
// Stack/Effect Signature & Pinned TCB Revision Manifest
// ---------------------------------------------------------------------------

/// Canonical Noble stack & effect signature (`inputs -> outputs ! {effects}`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct StackEffectSignature {
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub effects: BTreeSet<String>,
}

impl StackEffectSignature {
    pub fn pure_i64(arity: usize) -> Self {
        Self {
            inputs: vec!["I64".to_string(); arity],
            outputs: vec!["I64".to_string()],
            effects: BTreeSet::new(),
        }
    }

    pub fn is_pure(&self) -> bool {
        self.effects.is_empty()
    }

    pub fn canonical_bytes(&self) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"in:");
        for t in &self.inputs {
            buf.extend_from_slice(t.as_bytes());
            buf.push(b',');
        }
        buf.extend_from_slice(b"|out:");
        for t in &self.outputs {
            buf.extend_from_slice(t.as_bytes());
            buf.push(b',');
        }
        buf.extend_from_slice(b"|eff:");
        for e in &self.effects {
            buf.extend_from_slice(e.as_bytes());
            buf.push(b',');
        }
        buf
    }
}

/// Pinned Trusted Computing Base (TCB) revision manifest required on every formal/certified
/// admission. Any drift between candidate manifest and store manifest fails closed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TcbRevisionManifest {
    pub noble_commit: String,
    pub egglog_version: String,
    pub rsilab_commit: String,
    pub cuda_kernel_rev: String,
    pub ngraph_cert_revision: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worker_binary_sha256: Option<String>,
}

impl TcbRevisionManifest {
    pub fn manifest_digest(&self) -> String {
        let mut hasher = Sha256::new();
        hasher.update(TCB_MANIFEST_DOMAIN);
        update_len_prefixed(&mut hasher, self.noble_commit.as_bytes());
        update_len_prefixed(&mut hasher, self.egglog_version.as_bytes());
        update_len_prefixed(&mut hasher, self.rsilab_commit.as_bytes());
        update_len_prefixed(&mut hasher, self.cuda_kernel_rev.as_bytes());
        update_len_prefixed(&mut hasher, self.ngraph_cert_revision.as_bytes());
        if let Some(ref w) = self.worker_binary_sha256 {
            hasher.update([1u8]);
            update_len_prefixed(&mut hasher, w.as_bytes());
        } else {
            hasher.update([0u8]);
        }
        hex_encode(&hasher.finalize())
    }

    pub fn assert_matches(&self, expected: &Self) -> Result<(), GodelAdmissionError> {
        let checks: [(&str, &str, &str); 5] = [
            ("noble_commit", &expected.noble_commit, &self.noble_commit),
            (
                "egglog_version",
                &expected.egglog_version,
                &self.egglog_version,
            ),
            (
                "rsilab_commit",
                &expected.rsilab_commit,
                &self.rsilab_commit,
            ),
            (
                "cuda_kernel_rev",
                &expected.cuda_kernel_rev,
                &self.cuda_kernel_rev,
            ),
            (
                "ngraph_cert_revision",
                &expected.ngraph_cert_revision,
                &self.ngraph_cert_revision,
            ),
        ];
        for (field, exp, act) in checks {
            if exp != act {
                return Err(GodelAdmissionError::TcbDrift {
                    field: field.into(),
                    expected: exp.into(),
                    actual: act.into(),
                });
            }
        }
        if let Some(ref exp_w) = expected.worker_binary_sha256 {
            let act_w = self.worker_binary_sha256.as_deref().unwrap_or("<missing>");
            if exp_w != act_w {
                return Err(GodelAdmissionError::TcbDrift {
                    field: "worker_binary_sha256".into(),
                    expected: exp_w.clone(),
                    actual: act_w.into(),
                });
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Pluggable `noble-lang` Spec §12 Upgrade Traits
// ---------------------------------------------------------------------------

/// Canonicalized recipe payload produced by a [`CanonicalRecipeCodec`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CanonicalRecipe {
    pub codec_version: String,
    /// Per Noble Spec §12 `P-ID-04`, experimental pre-standardization encodings MUST be explicitly marked.
    pub experimental_p_id_04: bool,
    pub canonical_bytes: Vec<u8>,
    pub pinned_dependencies: Vec<TermHash>,
    pub stack_signature: StackEffectSignature,
    pub cost: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dag_digest: Option<String>,
}

/// Pluggable canonical recipe encoder (`noble-lang` Spec §12 drop-in trait).
pub trait CanonicalRecipeCodec: Send + Sync {
    fn codec_version(&self) -> &'static str;

    fn encode_canonical(
        &self,
        source_or_ir: &str,
        pinned_dependencies: &[TermHash],
        stack_signature: &StackEffectSignature,
        cost: u64,
        dag_digest: Option<String>,
    ) -> Result<CanonicalRecipe, GodelAdmissionError>;

    fn term_hash(&self, recipe: &CanonicalRecipe) -> TermHash {
        TermHash::from_canonical_recipe(
            &recipe.codec_version,
            &recipe.canonical_bytes,
            &recipe.pinned_dependencies,
            &recipe.stack_signature,
        )
    }
}

/// Incremental state tracked by [`PrefixEffectStepper`] during prefix/token verification.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefixEffectState {
    pub stack_depth: usize,
    pub min_required_inputs: usize,
    pub open_quotations: usize,
    pub effects: BTreeSet<String>,
    pub steps_processed: usize,
    pub complete: bool,
}

/// Pluggable incremental prefix stack/effect stepper (`noble-lang` in-process stepper drop-in trait).
pub trait PrefixEffectStepper: Send + Sync {
    fn stepper_id(&self) -> &'static str;

    fn initial_state(&self, arity: usize) -> PrefixEffectState;

    fn step_token(
        &self,
        state: &PrefixEffectState,
        token: &str,
    ) -> Result<PrefixEffectState, GodelAdmissionError>;

    fn verify_program(
        &self,
        tokens: &[&str],
        expected: &StackEffectSignature,
    ) -> Result<PrefixEffectState, GodelAdmissionError>;
}

/// Supported portable formal certificate formats for Tier-0 admission.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum CertificateKind {
    NgraphCert3,
    NobleEqTraceV1,
    Lean435Theorem,
}

impl CertificateKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NgraphCert3 => "ngraph-cert/3",
            Self::NobleEqTraceV1 => "noble-eq-trace/v1",
            Self::Lean435Theorem => "lean-4.35-theorem",
        }
    }
}

/// Separately attached portable formal proof envelope (Noble Spec §12 `P-ID-06`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PortableProofCertificate {
    pub kind: CertificateKind,
    pub source_term: TermHash,
    pub target_term: TermHash,
    pub tcb_manifest: TcbRevisionManifest,
    pub payload_sha256: String,
    pub payload_json: Value,
}

impl PortableProofCertificate {
    pub fn new(
        kind: CertificateKind,
        source_term: TermHash,
        target_term: TermHash,
        tcb_manifest: TcbRevisionManifest,
        payload_json: Value,
    ) -> Self {
        let canon = canonicalize_json(&payload_json);
        let payload_sha256 = canonical_json_sha256(&canon);
        Self {
            kind,
            source_term,
            target_term,
            tcb_manifest,
            payload_sha256,
            payload_json: canon,
        }
    }

    pub fn verify_payload_integrity(&self) -> Result<(), GodelAdmissionError> {
        let computed = canonical_json_sha256(&self.payload_json);
        if computed != self.payload_sha256 {
            return Err(GodelAdmissionError::CertificatePayloadTampered {
                declared: self.payload_sha256.clone(),
                computed,
            });
        }
        Ok(())
    }

    pub fn certificate_digest(&self) -> String {
        let env = serde_json::json!({
            "kind": self.kind.as_str(),
            "source_term": self.source_term.as_str(),
            "target_term": self.target_term.as_str(),
            "tcb_manifest_digest": self.tcb_manifest.manifest_digest(),
            "payload_sha256": self.payload_sha256,
        });
        canonical_json_sha256(&env)
    }
}

/// Receipt emitted by a [`PortableProofVerifier`] after independently validating a certificate.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerifiedProofReceipt {
    pub verifier_id: String,
    pub kind: CertificateKind,
    pub source_term: TermHash,
    pub target_term: TermHash,
    pub certificate_sha256: String,
    pub tcb_manifest_digest: String,
    pub steps_verified: usize,
    pub rules_verified: Vec<String>,
}

/// Pluggable portable proof verifier (`ngraph-cert/3` / `noble-eq-trace/v1` / Lean drop-in trait).
pub trait PortableProofVerifier: Send + Sync {
    fn verifier_id(&self) -> &'static str;

    fn verify_certificate(
        &self,
        cert: &PortableProofCertificate,
        expected_tcb: &TcbRevisionManifest,
    ) -> Result<VerifiedProofReceipt, GodelAdmissionError>;
}

// ---------------------------------------------------------------------------
// Default Clean-Room Implementations (for Governance Crate & Unit Tests)
// ---------------------------------------------------------------------------

/// Default experimental Noble canonical recipe codec (`P-ID-01` alpha/name/whitespace invariant).
#[derive(Debug, Default, Clone, Copy)]
pub struct DefaultNobleRecipeCodec;

impl DefaultNobleRecipeCodec {
    /// Strip comments, normalize whitespace, and strip leading `def <name> [ ... ]` wrapper so
    /// renaming a definition or reformatting whitespace never changes `#t` (`P-ID-01`).
    pub fn canonicalize_noble_tokens(source: &str) -> Result<Vec<String>, GodelAdmissionError> {
        let mut cleaned_lines = Vec::new();
        for line in source.lines() {
            let no_comment = line.split(';').next().unwrap_or(line);
            cleaned_lines.push(no_comment);
        }
        let joined = cleaned_lines.join(" ");
        let spaced = joined.replace('[', " [ ").replace(']', " ] ");
        let raw_tokens: Vec<&str> = spaced.split_whitespace().collect();
        if raw_tokens.is_empty() {
            return Err(GodelAdmissionError::CanonicalEncodingRejected {
                reason: "empty recipe source".into(),
            });
        }
        // Strip top-level `def <name> [ <body...> ]` to keep `#t` invariant to source names (`P-ID-01`).
        let slice: &[&str] = if raw_tokens.len() >= 4
            && raw_tokens[0] == "def"
            && raw_tokens[2] == "["
            && *raw_tokens.last().unwrap_or(&"") == "]"
        {
            &raw_tokens[3..raw_tokens.len() - 1]
        } else {
            &raw_tokens[..]
        };
        if slice.is_empty() {
            return Err(GodelAdmissionError::CanonicalEncodingRejected {
                reason: "empty definition body".into(),
            });
        }
        let mut depth = 0isize;
        let mut out = Vec::with_capacity(slice.len());
        for &tok in slice {
            if tok == "[" {
                depth += 1;
            } else if tok == "]" {
                depth -= 1;
                if depth < 0 {
                    return Err(GodelAdmissionError::CanonicalEncodingRejected {
                        reason: "unbalanced closing bracket `]`".into(),
                    });
                }
            }
            out.push(tok.to_string());
        }
        if depth != 0 {
            return Err(GodelAdmissionError::CanonicalEncodingRejected {
                reason: "unclosed quotation bracket `[`".into(),
            });
        }
        Ok(out)
    }
}

impl CanonicalRecipeCodec for DefaultNobleRecipeCodec {
    fn codec_version(&self) -> &'static str {
        DEFAULT_CANONICAL_CODEC_VERSION
    }

    fn encode_canonical(
        &self,
        source_or_ir: &str,
        pinned_dependencies: &[TermHash],
        stack_signature: &StackEffectSignature,
        cost: u64,
        dag_digest: Option<String>,
    ) -> Result<CanonicalRecipe, GodelAdmissionError> {
        let tokens = Self::canonicalize_noble_tokens(source_or_ir)?;
        let canonical_bytes = tokens.join(" ").into_bytes();
        Ok(CanonicalRecipe {
            codec_version: self.codec_version().to_string(),
            experimental_p_id_04: true,
            canonical_bytes,
            pinned_dependencies: pinned_dependencies.to_vec(),
            stack_signature: stack_signature.clone(),
            cost,
            dag_digest,
        })
    }
}

/// Default Core-Bootstrap + BV64 prefix stack-effect stepper.
#[derive(Debug, Default, Clone, Copy)]
pub struct DefaultNoblePrefixStepper;

impl PrefixEffectStepper for DefaultNoblePrefixStepper {
    fn stepper_id(&self) -> &'static str {
        "noble-core-bootstrap-prefix-stepper/v1"
    }

    fn initial_state(&self, arity: usize) -> PrefixEffectState {
        PrefixEffectState {
            stack_depth: arity,
            min_required_inputs: arity,
            open_quotations: 0,
            effects: BTreeSet::new(),
            steps_processed: 0,
            complete: false,
        }
    }

    fn step_token(
        &self,
        state: &PrefixEffectState,
        token: &str,
    ) -> Result<PrefixEffectState, GodelAdmissionError> {
        let mut next = state.clone();
        next.steps_processed += 1;
        if token == "[" {
            next.open_quotations += 1;
            return Ok(next);
        }
        if token == "]" {
            if next.open_quotations == 0 {
                return Err(GodelAdmissionError::StackEffectRejected {
                    reason: "unexpected `]` without matching `[`".into(),
                });
            }
            next.open_quotations -= 1;
            if next.open_quotations == 0 {
                // Closing a top-level quotation pushes a quotation value onto the stack.
                next.stack_depth += 1;
            }
            return Ok(next);
        }
        // Inside an inert quotation body, tokens are pushed as AST data (not executed yet);
        // reject obviously forbidden impure host words even inside quotations.
        if next.open_quotations > 0 {
            if token.starts_with("io.") || token.starts_with("unsafe.") || token == "i64.div-trap" {
                next.effects.insert(token.to_string());
            }
            return Ok(next);
        }

        // Integer / bool literals push 1 value.
        if token.parse::<i64>().is_ok() || token == "true" || token == "false" {
            next.stack_depth += 1;
            return Ok(next);
        }

        match token {
            "dup" => {
                if next.stack_depth < 1 {
                    return Err(GodelAdmissionError::StackEffectRejected {
                        reason: "stack underflow on `dup`".into(),
                    });
                }
                next.stack_depth += 1;
            }
            "drop" => {
                if next.stack_depth < 1 {
                    return Err(GodelAdmissionError::StackEffectRejected {
                        reason: "stack underflow on `drop`".into(),
                    });
                }
                next.stack_depth -= 1;
            }
            "swap" => {
                if next.stack_depth < 2 {
                    return Err(GodelAdmissionError::StackEffectRejected {
                        reason: "stack underflow on `swap`".into(),
                    });
                }
            }
            "over" => {
                if next.stack_depth < 2 {
                    return Err(GodelAdmissionError::StackEffectRejected {
                        reason: "stack underflow on `over`".into(),
                    });
                }
                next.stack_depth += 1;
            }
            "nip" => {
                if next.stack_depth < 2 {
                    return Err(GodelAdmissionError::StackEffectRejected {
                        reason: "stack underflow on `nip`".into(),
                    });
                }
                next.stack_depth -= 1;
            }
            "rot" => {
                if next.stack_depth < 3 {
                    return Err(GodelAdmissionError::StackEffectRejected {
                        reason: "stack underflow on `rot`".into(),
                    });
                }
            }
            "pick3" => {
                if next.stack_depth < 3 {
                    return Err(GodelAdmissionError::StackEffectRejected {
                        reason: "stack underflow on `pick3`".into(),
                    });
                }
                next.stack_depth += 1;
            }
            "pick4" => {
                if next.stack_depth < 4 {
                    return Err(GodelAdmissionError::StackEffectRejected {
                        reason: "stack underflow on `pick4`".into(),
                    });
                }
                next.stack_depth += 1;
            }
            "+" | "-" | "*" | "=" | "i64.lt" | "gt" | "le" | "ge" | "neq" | "min" | "max" => {
                if next.stack_depth < 2 {
                    return Err(GodelAdmissionError::StackEffectRejected {
                        reason: format!("stack underflow on binary op `{token}`"),
                    });
                }
                next.stack_depth -= 1;
            }
            "neg" | "not" | "abs" => {
                if next.stack_depth < 1 {
                    return Err(GodelAdmissionError::StackEffectRejected {
                        reason: format!("stack underflow on unary op `{token}`"),
                    });
                }
            }
            "dip" => {
                // Consumes quotation + dips under top value. For our `dip` emission (`[ dup ] dip swap`),
                // net effect of a pure 1-producing quotation is +0 relative to pushing the quotation.
                if next.stack_depth < 2 {
                    return Err(GodelAdmissionError::StackEffectRejected {
                        reason: "stack underflow on `dip`".into(),
                    });
                }
            }
            "if" => {
                // Consumes cond + then_quot + else_quot (3 values) and produces 1 branch value (net -2).
                if next.stack_depth < 3 {
                    return Err(GodelAdmissionError::StackEffectRejected {
                        reason: "stack underflow on `if`".into(),
                    });
                }
                next.stack_depth -= 2;
            }
            other if other.starts_with("io.") || other.starts_with("live.") => {
                next.effects.insert(other.to_string());
            }
            other => {
                return Err(GodelAdmissionError::StackEffectRejected {
                    reason: format!("unknown or unsupported word `{other}`"),
                });
            }
        }
        Ok(next)
    }

    fn verify_program(
        &self,
        tokens: &[&str],
        expected: &StackEffectSignature,
    ) -> Result<PrefixEffectState, GodelAdmissionError> {
        let mut st = self.initial_state(expected.inputs.len());
        for &tok in tokens {
            st = self.step_token(&st, tok)?;
        }
        if st.open_quotations != 0 {
            return Err(GodelAdmissionError::StackEffectRejected {
                reason: format!("{} unclosed quotation(s) at end of program", st.open_quotations),
            });
        }
        if st.stack_depth != expected.outputs.len() {
            return Err(GodelAdmissionError::StackEffectRejected {
                reason: format!(
                    "final stack depth {} != expected outputs {}",
                    st.stack_depth,
                    expected.outputs.len()
                ),
            });
        }
        for eff in &st.effects {
            if !expected.effects.contains(eff) {
                return Err(GodelAdmissionError::StackEffectRejected {
                    reason: format!("undeclared effect `{eff}`"),
                });
            }
        }
        st.complete = true;
        Ok(st)
    }
}

// ---------------------------------------------------------------------------
// Hierarchical Monotonic Namespaces & Admission Tiers
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AdmissionTier {
    Tier0CoreProven,
    Tier1EmpiricalCertified,
    Tier2Quarantine,
}

impl AdmissionTier {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Tier0CoreProven => "tier0_core_proven",
            Self::Tier1EmpiricalCertified => "tier1_empirical_certified",
            Self::Tier2Quarantine => "tier2_quarantine",
        }
    }

    pub const fn is_globally_pullable(self) -> bool {
        !matches!(self, Self::Tier2Quarantine)
    }
}

/// Validated hierarchical namespace name (`core.proven.*`, `empirical.certified.*`,
/// `rsi.gen1.promoted.*`, `rsi.gen2.promoted.*`, `rsi.quarantine.*`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct NamespaceName(String);

impl NamespaceName {
    pub fn parse(raw: impl Into<String>) -> Result<Self, GodelAdmissionError> {
        let s = raw.into();
        if s.is_empty() || s.len() > 160 {
            return Err(GodelAdmissionError::InvalidNamespace {
                namespace: s,
                reason: "length must be in 1..=160".into(),
            });
        }
        let segments: Vec<&str> = s.split('.').collect();
        if segments.len() < 3 {
            return Err(GodelAdmissionError::InvalidNamespace {
                namespace: s,
                reason: "must contain at least 3 dot-separated segments".into(),
            });
        }
        for seg in &segments {
            if seg.is_empty()
                || !seg
                    .bytes()
                    .all(|b| matches!(b, b'a'..=b'z' | b'0'..=b'9' | b'_' | b'-'))
            {
                let reason = format!("invalid segment `{seg}`");
                return Err(GodelAdmissionError::InvalidNamespace {
                    namespace: s,
                    reason,
                });
            }
        }
        let valid_root = s.starts_with("core.proven.")
            || s.starts_with("empirical.certified.")
            || s.starts_with("rsi.quarantine.")
            || Self::is_rsi_gen_promoted(&segments);
        if !valid_root {
            return Err(GodelAdmissionError::InvalidNamespace {
                namespace: s,
                reason: "must reside under core.proven.*, empirical.certified.*, rsi.gen<N>.promoted.*, or rsi.quarantine.*".into(),
            });
        }
        Ok(Self(s))
    }

    fn is_rsi_gen_promoted(segments: &[&str]) -> bool {
        if segments.len() < 4 || segments[0] != "rsi" || segments[2] != "promoted" {
            return false;
        }
        let Some(num) = segments[1].strip_prefix("gen") else {
            return false;
        };
        !num.is_empty() && num.bytes().all(|b| b.is_ascii_digit())
    }

    pub fn required_tier(&self) -> AdmissionTier {
        if self.0.starts_with("core.proven.") {
            AdmissionTier::Tier0CoreProven
        } else if self.0.starts_with("rsi.quarantine.") {
            AdmissionTier::Tier2Quarantine
        } else {
            AdmissionTier::Tier1EmpiricalCertified
        }
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for NamespaceName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

// ---------------------------------------------------------------------------
// Corpus Records, Equivalence Classes & Tier-1/Tier-2 Admission Receipts
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EquivProofEdge {
    pub from_term: TermHash,
    pub to_term: TermHash,
    pub certificate_sha256: String,
    pub kind: CertificateKind,
    pub verifier_id: String,
    pub tcb_manifest_digest: String,
    pub steps_verified: usize,
}

/// Equivalence class (`#eq`) automatically maintaining the lowest-cost canonical `#t`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EquivClass {
    pub equiv_root: EquivRoot,
    pub stack_signature: StackEffectSignature,
    pub members: BTreeMap<TermHash, u64>,
    pub canonical_rep: TermHash,
    pub canonical_cost: u64,
    pub proof_edges: Vec<EquivProofEdge>,
}

impl EquivClass {
    fn new_singleton(
        equiv_root: EquivRoot,
        term: TermHash,
        cost: u64,
        stack_signature: StackEffectSignature,
    ) -> Self {
        let mut members = BTreeMap::new();
        members.insert(term.clone(), cost);
        Self {
            equiv_root,
            stack_signature,
            members,
            canonical_rep: term,
            canonical_cost: cost,
            proof_edges: Vec::new(),
        }
    }

    fn insert_member(&mut self, term: TermHash, cost: u64, edge: Option<EquivProofEdge>) {
        self.members.insert(term.clone(), cost);
        if let Some(e) = edge {
            self.proof_edges.push(e);
        }
        // Maintain lowest-cost canonical representative (deterministic tie-break by TermHash).
        if cost < self.canonical_cost
            || (cost == self.canonical_cost && term < self.canonical_rep)
        {
            self.canonical_rep = term;
            self.canonical_cost = cost;
        }
    }

    pub fn lowest_cost_representative(&self) -> (&TermHash, u64) {
        (&self.canonical_rep, self.canonical_cost)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoredTerm {
    pub term_hash: TermHash,
    pub equiv_root: EquivRoot,
    pub recipe: CanonicalRecipe,
    pub tier: AdmissionTier,
    pub tcb_manifest_digest: String,
    pub admitted_seq: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NamespaceRevision {
    pub revision: u64,
    pub term_hash: TermHash,
    pub equiv_root: EquivRoot,
    pub cost: u64,
    pub tier: AdmissionTier,
    pub receipt_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NamespaceEntry {
    pub name: NamespaceName,
    pub current_term: TermHash,
    pub equiv_root: EquivRoot,
    pub current_cost: u64,
    pub tier: AdmissionTier,
    pub revision: u64,
    pub history: Vec<NamespaceRevision>,
}

/// Tier-1 statistical + safety/bounds admission receipt (`AGENTS.md` §2).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Tier1StatisticalReceipt {
    pub safety_bounds_verified: bool,
    pub safety_receipt_sha256: String,
    pub lockbox_id: String,
    pub lockbox_receipt_sha256: String,
    /// Must be `true` (`expected == {}` blind single-use external `environment-lab` lockbox).
    pub lockbox_expected_stripped: bool,
    /// Per-cohort `(gains, losses)` discordant pairs evaluated by `stratified_exact_paired_test`.
    pub cohort_discordant_pairs: Vec<(usize, usize)>,
    pub alpha_allocated: f64,
    pub solo_net_gains: isize,
    pub solo_paired_losses: usize,
    pub require_zero_solo_regression: bool,
    pub retention_regressions: usize,
    pub tcb_manifest: TcbRevisionManifest,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Tier1AdmissionOutcome {
    pub term_hash: TermHash,
    pub equiv_root: EquivRoot,
    pub namespace: NamespaceName,
    pub revision: u64,
    pub lockbox_id: String,
    pub stratified_stats: StratifiedExactResult,
    pub alpha_allocated: f64,
}

/// Tier-2 quarantine admission receipt (static stack/effect + public test vectors only).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Tier2QuarantineReceipt {
    pub public_test_vectors_passed: usize,
    pub public_test_vectors_total: usize,
    pub tcb_manifest: TcbRevisionManifest,
}

// ---------------------------------------------------------------------------
// Frozen Pre-Eval Merkle Snapshot & Anti-Contamination Auditor
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MerkleLeaf {
    pub namespace: String,
    pub term_hash: TermHash,
    pub equiv_root: EquivRoot,
    pub tier: AdmissionTier,
    pub revision: u64,
    pub leaf_digest: String,
}

impl MerkleLeaf {
    pub fn compute_digest(
        namespace: &str,
        term_hash: &TermHash,
        equiv_root: &EquivRoot,
        tier: AdmissionTier,
        revision: u64,
    ) -> String {
        let mut hasher = Sha256::new();
        hasher.update(MERKLE_LEAF_DOMAIN);
        update_len_prefixed(&mut hasher, namespace.as_bytes());
        update_len_prefixed(&mut hasher, term_hash.as_str().as_bytes());
        update_len_prefixed(&mut hasher, equiv_root.as_str().as_bytes());
        update_len_prefixed(&mut hasher, tier.as_str().as_bytes());
        hasher.update(revision.to_le_bytes());
        hex_encode(&hasher.finalize())
    }
}

fn merkle_parent_digest(left_hex: &str, right_hex: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(MERKLE_NODE_DOMAIN);
    hasher.update(left_hex.as_bytes());
    hasher.update(right_hex.as_bytes());
    hex_encode(&hasher.finalize())
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MerkleProofStep {
    pub sibling_digest: String,
    pub sibling_is_right: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MerkleInclusionProof {
    pub leaf: MerkleLeaf,
    pub steps: Vec<MerkleProofStep>,
    pub expected_root: String,
}

impl MerkleInclusionProof {
    pub fn verify(&self) -> bool {
        let recomputed_leaf = MerkleLeaf::compute_digest(
            &self.leaf.namespace,
            &self.leaf.term_hash,
            &self.leaf.equiv_root,
            self.leaf.tier,
            self.leaf.revision,
        );
        if recomputed_leaf != self.leaf.leaf_digest {
            return false;
        }
        let mut cur = recomputed_leaf;
        for step in &self.steps {
            cur = if step.sibling_is_right {
                merkle_parent_digest(&cur, &step.sibling_digest)
            } else {
                merkle_parent_digest(&step.sibling_digest, &cur)
            };
        }
        cur == self.expected_root
    }
}

/// Immutable pre-eval Merkle snapshot of the entire namespace tree (`K-LIVE-01`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrozenMerkleSnapshot {
    pub snapshot_id: String,
    pub cutoff_utc: String,
    pub merkle_root: String,
    pub tcb_manifest_digest: String,
    pub leaves: Vec<MerkleLeaf>,
    pub allowed_terms: BTreeSet<TermHash>,
    pub quarantined_terms: BTreeSet<TermHash>,
    pub namespace_bindings: BTreeMap<String, TermHash>,
}

impl FrozenMerkleSnapshot {
    pub fn recompute_merkle_root(&self) -> String {
        if self.leaves.is_empty() {
            return sha256_hex(MERKLE_EMPTY_DOMAIN);
        }
        let mut level: Vec<String> = self
            .leaves
            .iter()
            .map(|l| {
                MerkleLeaf::compute_digest(
                    &l.namespace,
                    &l.term_hash,
                    &l.equiv_root,
                    l.tier,
                    l.revision,
                )
            })
            .collect();
        while level.len() > 1 {
            let mut next = Vec::with_capacity(level.len().div_ceil(2));
            let mut i = 0;
            while i < level.len() {
                let left = &level[i];
                let right = if i + 1 < level.len() {
                    &level[i + 1]
                } else {
                    left
                };
                next.push(merkle_parent_digest(left, right));
                i += 2;
            }
            level = next;
        }
        level.into_iter().next().unwrap_or_default()
    }

    pub fn verify_root_integrity(&self) -> Result<(), GodelAdmissionError> {
        let recomputed = self.recompute_merkle_root();
        if recomputed != self.merkle_root {
            return Err(GodelAdmissionError::MerkleSnapshotTampered {
                declared: self.merkle_root.clone(),
                recomputed,
            });
        }
        Ok(())
    }

    pub fn inclusion_proof(&self, namespace: &str) -> Result<MerkleInclusionProof, GodelAdmissionError> {
        self.verify_root_integrity()?;
        let Some(mut idx) = self.leaves.iter().position(|l| l.namespace == namespace) else {
            return Err(GodelAdmissionError::UnknownNamespace {
                namespace: namespace.to_string(),
            });
        };
        let leaf = self.leaves[idx].clone();
        let mut level: Vec<String> = self.leaves.iter().map(|l| l.leaf_digest.clone()).collect();
        let mut steps = Vec::new();
        while level.len() > 1 {
            let (sibling_idx, sibling_is_right) = if idx % 2 == 0 {
                let r = if idx + 1 < level.len() { idx + 1 } else { idx };
                (r, true)
            } else {
                (idx - 1, false)
            };
            steps.push(MerkleProofStep {
                sibling_digest: level[sibling_idx].clone(),
                sibling_is_right,
            });
            let mut next = Vec::with_capacity(level.len().div_ceil(2));
            let mut i = 0;
            while i < level.len() {
                let left = &level[i];
                let right = if i + 1 < level.len() {
                    &level[i + 1]
                } else {
                    left
                };
                next.push(merkle_parent_digest(left, right));
                i += 2;
            }
            level = next;
            idx /= 2;
        }
        Ok(MerkleInclusionProof {
            leaf,
            steps,
            expected_root: self.merkle_root.clone(),
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResolutionEvent {
    pub step_index: u64,
    pub agent_id: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub namespace: Option<String>,
    pub resolved_term: TermHash,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContaminationViolation {
    pub step_index: u64,
    pub agent_id: u32,
    pub resolved_term: TermHash,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AntiContaminationReport {
    pub snapshot_id: String,
    pub merkle_root: String,
    pub merkle_root_verified: bool,
    pub total_resolutions_audited: usize,
    pub distinct_terms_resolved: usize,
    pub post_cutoff_violations: usize,
    pub lockbox_leak_violations: usize,
    pub quarantine_leak_violations: usize,
    pub namespace_drift_violations: usize,
    pub clean: bool,
    pub violations: Vec<ContaminationViolation>,
}

/// Fail-closed pre-eval anti-contamination auditor.
#[derive(Debug, Default, Clone)]
pub struct AntiContaminationAuditor;

impl AntiContaminationAuditor {
    pub fn audit_resolutions(
        snapshot: &FrozenMerkleSnapshot,
        events: &[ResolutionEvent],
        known_lockbox_terms: &BTreeSet<TermHash>,
    ) -> Result<AntiContaminationReport, GodelAdmissionError> {
        snapshot.verify_root_integrity()?;
        let mut distinct = BTreeSet::new();
        let mut post_cutoff = 0usize;
        let mut lockbox_leaks = 0usize;
        let mut quarantine_leaks = 0usize;
        let mut ns_drift = 0usize;
        let mut violations = Vec::new();

        for ev in events {
            distinct.insert(ev.resolved_term.clone());
            if known_lockbox_terms.contains(&ev.resolved_term) {
                lockbox_leaks += 1;
                violations.push(ContaminationViolation {
                    step_index: ev.step_index,
                    agent_id: ev.agent_id,
                    resolved_term: ev.resolved_term.clone(),
                    reason: "lockbox-derived #t resolved during blind eval".into(),
                });
            }
            if snapshot.quarantined_terms.contains(&ev.resolved_term)
                && !snapshot.allowed_terms.contains(&ev.resolved_term)
            {
                quarantine_leaks += 1;
                violations.push(ContaminationViolation {
                    step_index: ev.step_index,
                    agent_id: ev.agent_id,
                    resolved_term: ev.resolved_term.clone(),
                    reason: "Tier-2 quarantined #t resolved during blind eval".into(),
                });
            } else if !snapshot.allowed_terms.contains(&ev.resolved_term) {
                post_cutoff += 1;
                violations.push(ContaminationViolation {
                    step_index: ev.step_index,
                    agent_id: ev.agent_id,
                    resolved_term: ev.resolved_term.clone(),
                    reason: "post-cutoff #t absent from frozen pre-eval Merkle snapshot".into(),
                });
            }
            if let Some(ref ns) = ev.namespace {
                match snapshot.namespace_bindings.get(ns) {
                    Some(pinned) if pinned == &ev.resolved_term => {}
                    Some(pinned) => {
                        ns_drift += 1;
                        violations.push(ContaminationViolation {
                            step_index: ev.step_index,
                            agent_id: ev.agent_id,
                            resolved_term: ev.resolved_term.clone(),
                            reason: format!(
                                "namespace `{ns}` resolved to {}, but snapshot pinned {pinned}",
                                ev.resolved_term
                            ),
                        });
                    }
                    None => {
                        ns_drift += 1;
                        violations.push(ContaminationViolation {
                            step_index: ev.step_index,
                            agent_id: ev.agent_id,
                            resolved_term: ev.resolved_term.clone(),
                            reason: format!(
                                "namespace `{ns}` absent from frozen pre-eval Merkle snapshot"
                            ),
                        });
                    }
                }
            }
        }

        let report = AntiContaminationReport {
            snapshot_id: snapshot.snapshot_id.clone(),
            merkle_root: snapshot.merkle_root.clone(),
            merkle_root_verified: true,
            total_resolutions_audited: events.len(),
            distinct_terms_resolved: distinct.len(),
            post_cutoff_violations: post_cutoff,
            lockbox_leak_violations: lockbox_leaks,
            quarantine_leak_violations: quarantine_leaks,
            namespace_drift_violations: ns_drift,
            clean: violations.is_empty(),
            violations,
        };
        if !report.clean {
            let summary = report
                .violations
                .iter()
                .take(3)
                .map(|v| format!("step={} {}: {}", v.step_index, v.resolved_term, v.reason))
                .collect::<Vec<_>>()
                .join("; ");
            return Err(GodelAdmissionError::PreEvalContaminationDetected {
                count: report.violations.len(),
                summary,
            });
        }
        Ok(report)
    }
}

// ---------------------------------------------------------------------------
// 3-Tier Content-Addressed Gödel Corpus Store
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GodelCorpusStore {
    pinned_tcb: TcbRevisionManifest,
    terms: BTreeMap<TermHash, StoredTerm>,
    equiv_classes: BTreeMap<EquivRoot, EquivClass>,
    namespaces: BTreeMap<NamespaceName, NamespaceEntry>,
    consumed_lockboxes: BTreeSet<String>,
    next_seq: u64,
}

impl GodelCorpusStore {
    pub fn new(pinned_tcb: TcbRevisionManifest) -> Self {
        Self {
            pinned_tcb,
            terms: BTreeMap::new(),
            equiv_classes: BTreeMap::new(),
            namespaces: BTreeMap::new(),
            consumed_lockboxes: BTreeSet::new(),
            next_seq: 1,
        }
    }

    pub fn pinned_tcb(&self) -> &TcbRevisionManifest {
        &self.pinned_tcb
    }

    pub fn term_count(&self) -> usize {
        self.terms.len()
    }

    pub fn equiv_class_count(&self) -> usize {
        self.equiv_classes.len()
    }

    pub fn namespace_count(&self) -> usize {
        self.namespaces.len()
    }

    pub fn get_term(&self, hash: &TermHash) -> Option<&StoredTerm> {
        self.terms.get(hash)
    }

    pub fn get_equiv_class(&self, root: &EquivRoot) -> Option<&EquivClass> {
        self.equiv_classes.get(root)
    }

    pub fn get_namespace(&self, name: &NamespaceName) -> Option<&NamespaceEntry> {
        self.namespaces.get(name)
    }

    /// Resolve the lowest-cost canonical `#t` representative for any admitted `#t` term.
    pub fn canonical_representative_for_term(&self, term: &TermHash) -> Option<(&TermHash, u64)> {
        let stored = self.terms.get(term)?;
        let cls = self.equiv_classes.get(&stored.equiv_root)?;
        Some(cls.lowest_cost_representative())
    }

    /// Global swarm pull: resolves a globally pullable namespace (`Tier 0` or `Tier 1`).
    /// **Hard-blocks** `rsi.quarantine.*` (`Tier 2`) fail-closed!
    pub fn global_pull(&self, name: &NamespaceName) -> Result<&StoredTerm, GodelAdmissionError> {
        let Some(entry) = self.namespaces.get(name) else {
            return Err(GodelAdmissionError::UnknownNamespace {
                namespace: name.as_str().into(),
            });
        };
        if !entry.tier.is_globally_pullable() {
            return Err(GodelAdmissionError::QuarantineBlockedFromGlobalPull {
                namespace: name.as_str().into(),
            });
        }
        self.terms
            .get(&entry.current_term)
            .ok_or_else(|| GodelAdmissionError::UnknownTerm {
                term: entry.current_term.as_str().into(),
            })
    }

    /// Tier-0 (`core.proven.*`) admission gate (fail-closed):
    /// - Verifies pinned `TcbRevisionManifest` (rejects TCB drift).
    /// - Verifies static Noble stack/effect acceptance via `PrefixEffectStepper`.
    /// - Verifies `PortableProofCertificate` via `PortableProofVerifier` (`ngraph-cert/3`,
    ///   `noble-eq-trace/v1`, or Lean 4.35).
    /// - Registers/joins the `#eq` equivalence class and enforces **monotonic semantic invariance**
    ///   when updating an existing namespace pointer.
    #[allow(clippy::too_many_arguments)]
    pub fn admit_tier0(
        &mut self,
        namespace: NamespaceName,
        source_tokens: &[&str],
        recipe: CanonicalRecipe,
        codec: &dyn CanonicalRecipeCodec,
        stepper: &dyn PrefixEffectStepper,
        verifier: &dyn PortableProofVerifier,
        cert: &PortableProofCertificate,
        genesis_source_recipe: Option<&CanonicalRecipe>,
    ) -> Result<(StoredTerm, VerifiedProofReceipt), GodelAdmissionError> {
        if namespace.required_tier() != AdmissionTier::Tier0CoreProven {
            return Err(GodelAdmissionError::NamespaceTierMismatch {
                namespace: namespace.as_str().into(),
                required: namespace.required_tier().as_str().into(),
                provided: AdmissionTier::Tier0CoreProven.as_str().into(),
            });
        }

        // 1. Pinned TCB manifest check.
        cert.tcb_manifest.assert_matches(&self.pinned_tcb)?;
        // 2. Certificate payload integrity check.
        cert.verify_payload_integrity()?;
        // 3. Static stack/effect acceptance via `PrefixEffectStepper`.
        stepper.verify_program(source_tokens, &recipe.stack_signature)?;
        // 4. Compute canonical `#t` and verify certificate target binding.
        let target_term = codec.term_hash(&recipe);
        if cert.target_term != target_term {
            return Err(GodelAdmissionError::CertificateEndpointMismatch {
                expected: target_term.as_str().into(),
                actual: cert.target_term.as_str().into(),
            });
        }
        // 5. Run pluggable formal proof verifier (`ngraph-cert/3` / `noble-eq-trace/v1` / Lean).
        let receipt = verifier.verify_certificate(cert, &self.pinned_tcb)?;

        // 6. Determine or create the `#eq` equivalence class.
        let equiv_root = if let Some(src_existing) = self.terms.get(&cert.source_term) {
            src_existing.equiv_root.clone()
        } else if let Some(tgt_existing) = self.terms.get(&target_term) {
            tgt_existing.equiv_root.clone()
        } else {
            let root = EquivRoot::from_genesis_term(&cert.source_term, &recipe.stack_signature);
            if let Some(src_recipe) = genesis_source_recipe {
                let src_hash = codec.term_hash(src_recipe);
                if src_hash != cert.source_term {
                    return Err(GodelAdmissionError::CertificateEndpointMismatch {
                        expected: cert.source_term.as_str().into(),
                        actual: src_hash.as_str().into(),
                    });
                }
                let seq = self.alloc_seq();
                self.terms.insert(
                    src_hash.clone(),
                    StoredTerm {
                        term_hash: src_hash.clone(),
                        equiv_root: root.clone(),
                        recipe: src_recipe.clone(),
                        tier: AdmissionTier::Tier0CoreProven,
                        tcb_manifest_digest: self.pinned_tcb.manifest_digest(),
                        admitted_seq: seq,
                    },
                );
                self.equiv_classes.insert(
                    root.clone(),
                    EquivClass::new_singleton(
                        root.clone(),
                        src_hash,
                        src_recipe.cost,
                        src_recipe.stack_signature.clone(),
                    ),
                );
            } else {
                self.equiv_classes.insert(
                    root.clone(),
                    EquivClass::new_singleton(
                        root.clone(),
                        cert.source_term.clone(),
                        recipe.cost,
                        recipe.stack_signature.clone(),
                    ),
                );
            }
            root
        };

        // 7. Enforce monotonic semantic invariance BEFORE mutating store state!
        if let Some(existing) = self.namespaces.get(&namespace) {
            if existing.equiv_root != equiv_root {
                return Err(GodelAdmissionError::SemanticInvarianceViolation {
                    namespace: namespace.as_str().into(),
                    existing_equiv: existing.equiv_root.as_str().into(),
                    attempted_equiv: equiv_root.as_str().into(),
                });
            }
            if recipe.cost >= existing.current_cost {
                return Err(GodelAdmissionError::NonMonotonicCostRegression {
                    namespace: namespace.as_str().into(),
                    existing_cost: existing.current_cost,
                    attempted_cost: recipe.cost,
                });
            }
        }

        // 8. Commit term, equivalence class edge, and monotonic namespace pointer.
        let seq = self.alloc_seq();
        let stored = StoredTerm {
            term_hash: target_term.clone(),
            equiv_root: equiv_root.clone(),
            recipe: recipe.clone(),
            tier: AdmissionTier::Tier0CoreProven,
            tcb_manifest_digest: self.pinned_tcb.manifest_digest(),
            admitted_seq: seq,
        };
        self.terms.insert(target_term.clone(), stored.clone());
        let edge = EquivProofEdge {
            from_term: cert.source_term.clone(),
            to_term: target_term.clone(),
            certificate_sha256: receipt.certificate_sha256.clone(),
            kind: receipt.kind,
            verifier_id: receipt.verifier_id.clone(),
            tcb_manifest_digest: receipt.tcb_manifest_digest.clone(),
            steps_verified: receipt.steps_verified,
        };
        if let Some(cls) = self.equiv_classes.get_mut(&equiv_root) {
            cls.insert_member(target_term.clone(), recipe.cost, Some(edge));
        }
        self.upsert_namespace_monotonic(
            namespace,
            target_term,
            equiv_root,
            recipe.cost,
            AdmissionTier::Tier0CoreProven,
            receipt.certificate_sha256.clone(),
        )?;
        Ok((stored, receipt))
    }

    /// Tier-1 (`empirical.certified.*` / `rsi.gen1.promoted.*` / `rsi.gen2.promoted.*`)
    /// admission gate (fail-closed):
    /// - Pinned TCB manifest check.
    /// - Static stack/effect acceptance.
    /// - Formal safety/bounds receipt check.
    /// - Single-use blind `environment-lab` lockbox (`expected == {}`) anti-replay check.
    /// - Exact stratified one-sided paired test (`p_one_sided < alpha_allocated`, `net_gains > 0`).
    /// - Solo & retention zero-regression gate (`AGENTS.md` §2.4).
    #[allow(clippy::too_many_arguments)]
    pub fn admit_tier1(
        &mut self,
        namespace: NamespaceName,
        source_tokens: &[&str],
        recipe: CanonicalRecipe,
        codec: &dyn CanonicalRecipeCodec,
        stepper: &dyn PrefixEffectStepper,
        receipt: &Tier1StatisticalReceipt,
        existing_equiv_root: Option<EquivRoot>,
    ) -> Result<Tier1AdmissionOutcome, GodelAdmissionError> {
        if namespace.required_tier() != AdmissionTier::Tier1EmpiricalCertified {
            return Err(GodelAdmissionError::NamespaceTierMismatch {
                namespace: namespace.as_str().into(),
                required: namespace.required_tier().as_str().into(),
                provided: AdmissionTier::Tier1EmpiricalCertified.as_str().into(),
            });
        }
        receipt.tcb_manifest.assert_matches(&self.pinned_tcb)?;
        stepper.verify_program(source_tokens, &recipe.stack_signature)?;

        if !receipt.safety_bounds_verified || !is_valid_sha256_hex(&receipt.safety_receipt_sha256) {
            return Err(GodelAdmissionError::SafetyReceiptRejected {
                reason: "safety_bounds_verified must be true with a valid 64-hex SHA-256 digest"
                    .into(),
            });
        }
        if receipt.lockbox_id.trim().is_empty() {
            return Err(GodelAdmissionError::InvalidBlindLockbox {
                lockbox_id: receipt.lockbox_id.clone(),
                reason: "lockbox_id must be non-empty".into(),
            });
        }
        if !receipt.lockbox_expected_stripped {
            return Err(GodelAdmissionError::InvalidBlindLockbox {
                lockbox_id: receipt.lockbox_id.clone(),
                reason: "lockbox must be blind stripped (`expected == {}`)".into(),
            });
        }
        if !is_valid_sha256_hex(&receipt.lockbox_receipt_sha256) {
            return Err(GodelAdmissionError::InvalidBlindLockbox {
                lockbox_id: receipt.lockbox_id.clone(),
                reason: "lockbox_receipt_sha256 must be a valid 64-hex SHA-256 digest".into(),
            });
        }
        if self.consumed_lockboxes.contains(&receipt.lockbox_id) {
            return Err(GodelAdmissionError::ReplayedLockbox {
                lockbox_id: receipt.lockbox_id.clone(),
            });
        }
        if !receipt.alpha_allocated.is_finite()
            || receipt.alpha_allocated <= 0.0
            || receipt.alpha_allocated > 0.05
        {
            return Err(GodelAdmissionError::InsufficientStatisticalEvidence {
                p_value: "invalid_alpha".into(),
                alpha_allocated: format!("{}", receipt.alpha_allocated),
                net_gains: 0,
            });
        }
        let stats = stratified_exact_paired_test(&receipt.cohort_discordant_pairs, None).map_err(
            |e| GodelAdmissionError::InvalidBlindLockbox {
                lockbox_id: receipt.lockbox_id.clone(),
                reason: format!("stratified test failed: {e}"),
            },
        )?;
        if stats.net_gains <= 0 || stats.p_one_sided >= receipt.alpha_allocated {
            return Err(GodelAdmissionError::InsufficientStatisticalEvidence {
                p_value: format!("{:.8}", stats.p_one_sided),
                alpha_allocated: format!("{:.8}", receipt.alpha_allocated),
                net_gains: stats.net_gains,
            });
        }
        let max_solo_losses = if receipt.require_zero_solo_regression {
            0
        } else {
            1
        };
        if receipt.solo_net_gains < 0
            || receipt.solo_paired_losses > max_solo_losses
            || receipt.retention_regressions > 0
        {
            return Err(GodelAdmissionError::RetentionRegression {
                reason: format!(
                    "solo_net_gains={}, solo_paired_losses={} (max={}), retention_regressions={}",
                    receipt.solo_net_gains,
                    receipt.solo_paired_losses,
                    max_solo_losses,
                    receipt.retention_regressions
                ),
            });
        }

        let term_hash = codec.term_hash(&recipe);
        let equiv_root = existing_equiv_root
            .unwrap_or_else(|| EquivRoot::from_genesis_term(&term_hash, &recipe.stack_signature));

        // Enforce monotonic semantic invariance BEFORE consuming lockbox or mutating state!
        if let Some(existing) = self.namespaces.get(&namespace) {
            if existing.equiv_root != equiv_root {
                return Err(GodelAdmissionError::SemanticInvarianceViolation {
                    namespace: namespace.as_str().into(),
                    existing_equiv: existing.equiv_root.as_str().into(),
                    attempted_equiv: equiv_root.as_str().into(),
                });
            }
            if recipe.cost >= existing.current_cost {
                return Err(GodelAdmissionError::NonMonotonicCostRegression {
                    namespace: namespace.as_str().into(),
                    existing_cost: existing.current_cost,
                    attempted_cost: recipe.cost,
                });
            }
        }

        // Consume single-use blind lockbox permanently.
        self.consumed_lockboxes.insert(receipt.lockbox_id.clone());

        let seq = self.alloc_seq();
        self.terms.insert(
            term_hash.clone(),
            StoredTerm {
                term_hash: term_hash.clone(),
                equiv_root: equiv_root.clone(),
                recipe: recipe.clone(),
                tier: AdmissionTier::Tier1EmpiricalCertified,
                tcb_manifest_digest: self.pinned_tcb.manifest_digest(),
                admitted_seq: seq,
            },
        );
        self.equiv_classes
            .entry(equiv_root.clone())
            .and_modify(|cls| cls.insert_member(term_hash.clone(), recipe.cost, None))
            .or_insert_with(|| {
                EquivClass::new_singleton(
                    equiv_root.clone(),
                    term_hash.clone(),
                    recipe.cost,
                    recipe.stack_signature.clone(),
                )
            });
        let revision = self.upsert_namespace_monotonic(
            namespace.clone(),
            term_hash.clone(),
            equiv_root.clone(),
            recipe.cost,
            AdmissionTier::Tier1EmpiricalCertified,
            receipt.lockbox_receipt_sha256.clone(),
        )?;
        Ok(Tier1AdmissionOutcome {
            term_hash,
            equiv_root,
            namespace,
            revision,
            lockbox_id: receipt.lockbox_id.clone(),
            stratified_stats: stats,
            alpha_allocated: receipt.alpha_allocated,
        })
    }

    /// Tier-2 (`rsi.quarantine.*`) admission gate: requires static stack/effect check + public
    /// test vectors. Quarantined entries are hard-blocked from `global_pull` and Tier-0 promotion.
    pub fn admit_tier2_quarantine(
        &mut self,
        namespace: NamespaceName,
        source_tokens: &[&str],
        recipe: CanonicalRecipe,
        codec: &dyn CanonicalRecipeCodec,
        stepper: &dyn PrefixEffectStepper,
        receipt: &Tier2QuarantineReceipt,
    ) -> Result<StoredTerm, GodelAdmissionError> {
        if namespace.required_tier() != AdmissionTier::Tier2Quarantine {
            return Err(GodelAdmissionError::NamespaceTierMismatch {
                namespace: namespace.as_str().into(),
                required: namespace.required_tier().as_str().into(),
                provided: AdmissionTier::Tier2Quarantine.as_str().into(),
            });
        }
        receipt.tcb_manifest.assert_matches(&self.pinned_tcb)?;
        stepper.verify_program(source_tokens, &recipe.stack_signature)?;
        if receipt.public_test_vectors_total == 0
            || receipt.public_test_vectors_passed != receipt.public_test_vectors_total
        {
            return Err(GodelAdmissionError::PublicTestVectorsFailed {
                passed: receipt.public_test_vectors_passed,
                total: receipt.public_test_vectors_total,
            });
        }

        let term_hash = codec.term_hash(&recipe);
        let equiv_root = EquivRoot::from_genesis_term(&term_hash, &recipe.stack_signature);
        if let Some(existing) = self.namespaces.get(&namespace) {
            if existing.equiv_root != equiv_root {
                return Err(GodelAdmissionError::SemanticInvarianceViolation {
                    namespace: namespace.as_str().into(),
                    existing_equiv: existing.equiv_root.as_str().into(),
                    attempted_equiv: equiv_root.as_str().into(),
                });
            }
            if recipe.cost >= existing.current_cost {
                return Err(GodelAdmissionError::NonMonotonicCostRegression {
                    namespace: namespace.as_str().into(),
                    existing_cost: existing.current_cost,
                    attempted_cost: recipe.cost,
                });
            }
        }
        let seq = self.alloc_seq();
        let stored = StoredTerm {
            term_hash: term_hash.clone(),
            equiv_root: equiv_root.clone(),
            recipe: recipe.clone(),
            tier: AdmissionTier::Tier2Quarantine,
            tcb_manifest_digest: self.pinned_tcb.manifest_digest(),
            admitted_seq: seq,
        };
        self.terms.insert(term_hash.clone(), stored.clone());
        self.equiv_classes.entry(equiv_root.clone()).or_insert_with(|| {
            EquivClass::new_singleton(
                equiv_root.clone(),
                term_hash.clone(),
                recipe.cost,
                recipe.stack_signature.clone(),
            )
        });
        let receipt_sha = sha256_hex(
            format!(
                "tier2:{}:{}/{}",
                term_hash, receipt.public_test_vectors_passed, receipt.public_test_vectors_total
            )
            .as_bytes(),
        );
        self.upsert_namespace_monotonic(
            namespace,
            term_hash,
            equiv_root,
            recipe.cost,
            AdmissionTier::Tier2Quarantine,
            receipt_sha,
        )?;
        Ok(stored)
    }

    /// Explicitly fail-closed guard against uncertified promotion from `rsi.quarantine.*` to
    /// `core.proven.*`.
    pub fn attempt_uncertified_quarantine_promotion(
        &self,
        quarantine_name: &NamespaceName,
    ) -> Result<(), GodelAdmissionError> {
        let Some(entry) = self.namespaces.get(quarantine_name) else {
            return Err(GodelAdmissionError::UnknownNamespace {
                namespace: quarantine_name.as_str().into(),
            });
        };
        if entry.tier == AdmissionTier::Tier2Quarantine {
            return Err(GodelAdmissionError::QuarantinePromotionBlocked {
                namespace: quarantine_name.as_str().into(),
            });
        }
        Ok(())
    }

    /// Freeze an immutable pre-evaluation Merkle snapshot over the entire namespace tree.
    /// Globally pullable terms (Tier 0 + Tier 1 + their equivalence-class members & pinned
    /// dependencies) populate `allowed_terms`; Tier-2 quarantine terms are segregated into
    /// `quarantined_terms` so any quarantine leak during blind evaluation is caught fail-closed.
    pub fn freeze_pre_eval_snapshot(
        &self,
        snapshot_id: impl Into<String>,
        cutoff_utc: impl Into<String>,
    ) -> FrozenMerkleSnapshot {
        let mut leaves = Vec::with_capacity(self.namespaces.len());
        let mut allowed_terms = BTreeSet::new();
        let mut quarantined_terms = BTreeSet::new();
        let mut namespace_bindings = BTreeMap::new();

        for (ns, entry) in &self.namespaces {
            let leaf_digest = MerkleLeaf::compute_digest(
                ns.as_str(),
                &entry.current_term,
                &entry.equiv_root,
                entry.tier,
                entry.revision,
            );
            leaves.push(MerkleLeaf {
                namespace: ns.as_str().to_string(),
                term_hash: entry.current_term.clone(),
                equiv_root: entry.equiv_root.clone(),
                tier: entry.tier,
                revision: entry.revision,
                leaf_digest,
            });
            if entry.tier.is_globally_pullable() {
                namespace_bindings.insert(ns.as_str().to_string(), entry.current_term.clone());
                allowed_terms.insert(entry.current_term.clone());
                if let Some(cls) = self.equiv_classes.get(&entry.equiv_root) {
                    for member in cls.members.keys() {
                        allowed_terms.insert(member.clone());
                    }
                }
                if let Some(stored) = self.terms.get(&entry.current_term) {
                    for dep in &stored.recipe.pinned_dependencies {
                        allowed_terms.insert(dep.clone());
                    }
                }
            } else {
                quarantined_terms.insert(entry.current_term.clone());
            }
        }

        let mut snap = FrozenMerkleSnapshot {
            snapshot_id: snapshot_id.into(),
            cutoff_utc: cutoff_utc.into(),
            merkle_root: String::new(),
            tcb_manifest_digest: self.pinned_tcb.manifest_digest(),
            leaves,
            allowed_terms,
            quarantined_terms,
            namespace_bindings,
        };
        snap.merkle_root = snap.recompute_merkle_root();
        snap
    }

    fn alloc_seq(&mut self) -> u64 {
        let s = self.next_seq;
        self.next_seq += 1;
        s
    }

    fn upsert_namespace_monotonic(
        &mut self,
        name: NamespaceName,
        term_hash: TermHash,
        equiv_root: EquivRoot,
        cost: u64,
        tier: AdmissionTier,
        receipt_sha256: String,
    ) -> Result<u64, GodelAdmissionError> {
        if let Some(existing) = self.namespaces.get_mut(&name) {
            if existing.equiv_root != equiv_root {
                return Err(GodelAdmissionError::SemanticInvarianceViolation {
                    namespace: name.as_str().into(),
                    existing_equiv: existing.equiv_root.as_str().into(),
                    attempted_equiv: equiv_root.as_str().into(),
                });
            }
            if cost >= existing.current_cost {
                return Err(GodelAdmissionError::NonMonotonicCostRegression {
                    namespace: name.as_str().into(),
                    existing_cost: existing.current_cost,
                    attempted_cost: cost,
                });
            }
            existing.revision += 1;
            existing.current_term = term_hash.clone();
            existing.current_cost = cost;
            existing.tier = tier;
            existing.history.push(NamespaceRevision {
                revision: existing.revision,
                term_hash,
                equiv_root,
                cost,
                tier,
                receipt_sha256,
            });
            Ok(existing.revision)
        } else {
            let rev = NamespaceRevision {
                revision: 1,
                term_hash: term_hash.clone(),
                equiv_root: equiv_root.clone(),
                cost,
                tier,
                receipt_sha256,
            };
            self.namespaces.insert(
                name.clone(),
                NamespaceEntry {
                    name,
                    current_term: term_hash,
                    equiv_root,
                    current_cost: cost,
                    tier,
                    revision: 1,
                    history: vec![rev],
                },
            );
            Ok(1)
        }
    }
}

// ---------------------------------------------------------------------------
// Concurrent 64-Shard `#t` / `#eq` Swarm Hash-Memoization Table
// ---------------------------------------------------------------------------

const MEMO_SHARDS: usize = 64;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SwarmMemoStats {
    pub total_lookups: u64,
    pub term_hash_hits: u64,
    pub equiv_canonical_hits: u64,
    pub misses: u64,
    pub total_hits: u64,
    pub hit_rate: f64,
    pub cached_entries: usize,
}

/// Concurrent sharded hash-memoization table keyed by `#t` (`TermHash`) with `#eq` canonical
/// forwarding so syntactically distinct but formally equivalent sub-expressions reuse the
/// lowest-cost canonical `#t` compiled/verified artifact across 6,144+ concurrent agents.
pub struct SwarmHashMemoTable<V> {
    shards: Vec<RwLock<HashMap<TermHash, V>>>,
    equiv_shards: Vec<RwLock<HashMap<TermHash, TermHash>>>,
    term_hits: AtomicU64,
    equiv_hits: AtomicU64,
    misses: AtomicU64,
}

impl<V: Clone + Send + Sync> Default for SwarmHashMemoTable<V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<V: Clone + Send + Sync> SwarmHashMemoTable<V> {
    pub fn new() -> Self {
        let mut shards = Vec::with_capacity(MEMO_SHARDS);
        let mut equiv_shards = Vec::with_capacity(MEMO_SHARDS);
        for _ in 0..MEMO_SHARDS {
            shards.push(RwLock::new(HashMap::new()));
            equiv_shards.push(RwLock::new(HashMap::new()));
        }
        Self {
            shards,
            equiv_shards,
            term_hits: AtomicU64::new(0),
            equiv_hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        }
    }

    fn shard_idx(hash: &TermHash) -> usize {
        let b = hash.hex().as_bytes();
        let hi = b.first().copied().unwrap_or(0) as usize;
        let lo = b.get(1).copied().unwrap_or(0) as usize;
        ((hi << 4) ^ lo) & (MEMO_SHARDS - 1)
    }

    /// Seed `#eq` forwarding (`member_term -> lowest_cost_canonical_term`) from a corpus store.
    pub fn seed_equiv_forwarding(&self, store: &GodelCorpusStore) {
        for cls in store.equiv_classes.values() {
            for member in cls.members.keys() {
                if member != &cls.canonical_rep {
                    let sidx = Self::shard_idx(member);
                    self.equiv_shards[sidx]
                        .write()
                        .expect("equiv shard poisoned")
                        .insert(member.clone(), cls.canonical_rep.clone());
                }
            }
        }
    }

    /// Resolve a value by `#t` (or its `#eq` lowest-cost canonical representative), computing on
    /// cold miss and returning `(value, resolved_canonical_term, was_hit)`.
    pub fn get_or_insert_with<F, E>(
        &self,
        term: &TermHash,
        compute: F,
    ) -> Result<(V, TermHash, bool), E>
    where
        F: FnOnce(&TermHash) -> Result<V, E>,
    {
        // Fast path: check sharded `#eq` canonical forwarding first if present.
        let eq_idx = Self::shard_idx(term);
        let forwarded = {
            let fwd = self.equiv_shards[eq_idx].read().expect("equiv shard poisoned");
            fwd.get(term).cloned()
        };
        let lookup_key = forwarded.as_ref().unwrap_or(term);
        let idx = Self::shard_idx(lookup_key);

        if let Some(val) = self.shards[idx]
            .read()
            .expect("memo shard poisoned")
            .get(lookup_key)
            .cloned()
        {
            if forwarded.is_some() {
                self.equiv_hits.fetch_add(1, Ordering::Relaxed);
            } else {
                self.term_hits.fetch_add(1, Ordering::Relaxed);
            }
            return Ok((val, lookup_key.clone(), true));
        }

        // Cold miss: compute outside lock, then double-check under write lock.
        let computed = compute(lookup_key)?;
        let mut guard = self.shards[idx].write().expect("memo shard poisoned");
        if let Some(existing) = guard.get(lookup_key).cloned() {
            if forwarded.is_some() {
                self.equiv_hits.fetch_add(1, Ordering::Relaxed);
            } else {
                self.term_hits.fetch_add(1, Ordering::Relaxed);
            }
            return Ok((existing, lookup_key.clone(), true));
        }
        guard.insert(lookup_key.clone(), computed.clone());
        self.misses.fetch_add(1, Ordering::Relaxed);
        Ok((computed, lookup_key.clone(), false))
    }

    pub fn stats(&self) -> SwarmMemoStats {
        let t_hits = self.term_hits.load(Ordering::Relaxed);
        let e_hits = self.equiv_hits.load(Ordering::Relaxed);
        let m = self.misses.load(Ordering::Relaxed);
        let total_hits = t_hits + e_hits;
        let total = total_hits + m;
        let cached_entries = self
            .shards
            .iter()
            .map(|s| s.read().expect("memo shard poisoned").len())
            .sum();
        SwarmMemoStats {
            total_lookups: total,
            term_hash_hits: t_hits,
            equiv_canonical_hits: e_hits,
            misses: m,
            total_hits,
            hit_rate: if total > 0 {
                (total_hits as f64) / (total as f64)
            } else {
                0.0
            },
            cached_entries,
        }
    }
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Strict test verifier accepting only certificates whose payload explicitly declares
    /// `"verified": true` and whose TCB manifest + payload SHA-256 match.
    struct StrictTestProofVerifier;

    impl PortableProofVerifier for StrictTestProofVerifier {
        fn verifier_id(&self) -> &'static str {
            "strict-test-ngraph-cert3/v1"
        }

        fn verify_certificate(
            &self,
            cert: &PortableProofCertificate,
            expected_tcb: &TcbRevisionManifest,
        ) -> Result<VerifiedProofReceipt, GodelAdmissionError> {
            cert.tcb_manifest.assert_matches(expected_tcb)?;
            cert.verify_payload_integrity()?;
            if cert.payload_json.get("verified").and_then(Value::as_bool) != Some(true) {
                return Err(GodelAdmissionError::ProofVerificationRejected {
                    code: "forged-certificate".into(),
                    reason: "certificate payload failed proof check".into(),
                });
            }
            let steps = cert
                .payload_json
                .get("steps")
                .and_then(Value::as_u64)
                .unwrap_or(0) as usize;
            Ok(VerifiedProofReceipt {
                verifier_id: self.verifier_id().into(),
                kind: cert.kind,
                source_term: cert.source_term.clone(),
                target_term: cert.target_term.clone(),
                certificate_sha256: cert.certificate_digest(),
                tcb_manifest_digest: cert.tcb_manifest.manifest_digest(),
                steps_verified: steps,
                rules_verified: vec!["neutral-add-right".into()],
            })
        }
    }

    fn sample_tcb() -> TcbRevisionManifest {
        TcbRevisionManifest {
            noble_commit: "8ade7e1f".into(),
            egglog_version: "egglog 3.0.0".into(),
            rsilab_commit: "8dfbf62f".into(),
            cuda_kernel_rev: "cpu-only-none".into(),
            ngraph_cert_revision: "ngraph-cert/3".into(),
            worker_binary_sha256: Some(sha256_hex(b"worker-v3")),
        }
    }

    #[test]
    fn term_hash_is_alpha_name_and_whitespace_invariant_per_spec_p_id_01() {
        let codec = DefaultNobleRecipeCodec;
        let sig = StackEffectSignature::pure_i64(2);
        let r1 = codec
            .encode_canonical("def foo [ over over + nip nip ]", &[], &sig, 10, None)
            .unwrap();
        let r2 = codec
            .encode_canonical(
                "; comment\n def   renamed_fn   [\n  over  over  +   nip nip\n]",
                &[],
                &sig,
                10,
                None,
            )
            .unwrap();
        assert_eq!(codec.term_hash(&r1), codec.term_hash(&r2));
        assert!(r1.experimental_p_id_04);

        // Changing body, dependency, or stack signature MUST change `#t`!
        let r_diff_body = codec
            .encode_canonical("def foo [ over over * nip nip ]", &[], &sig, 10, None)
            .unwrap();
        assert_ne!(codec.term_hash(&r1), codec.term_hash(&r_diff_body));

        let dep = codec.term_hash(&r_diff_body);
        let r_with_dep = codec
            .encode_canonical("def foo [ over over + nip nip ]", &[dep], &sig, 10, None)
            .unwrap();
        assert_ne!(codec.term_hash(&r1), codec.term_hash(&r_with_dep));

        let mut sig_impure = sig.clone();
        sig_impure.effects.insert("io.log".into());
        let r_impure = codec
            .encode_canonical(
                "def foo [ over over + nip nip ]",
                &[],
                &sig_impure,
                10,
                None,
            )
            .unwrap();
        assert_ne!(codec.term_hash(&r1), codec.term_hash(&r_impure));
    }

    #[test]
    fn tier0_monotonic_semantic_invariance_and_fail_closed_gates() {
        let codec = DefaultNobleRecipeCodec;
        let stepper = DefaultNoblePrefixStepper;
        let verifier = StrictTestProofVerifier;
        let tcb = sample_tcb();
        let mut store = GodelCorpusStore::new(tcb.clone());
        let sig = StackEffectSignature::pure_i64(1);

        // Original unoptimized `x + 0` (cost 8) and optimized `x` (cost 2)
        let orig_src = "def orig [ dup 0 + nip ]";
        let opt_src = "def opt [ dup nip ]";
        let orig_rec = codec.encode_canonical(orig_src, &[], &sig, 8, None).unwrap();
        let opt_rec = codec.encode_canonical(opt_src, &[], &sig, 2, None).unwrap();
        let orig_hash = codec.term_hash(&orig_rec);
        let opt_hash = codec.term_hash(&opt_rec);
        let ns = NamespaceName::parse("core.proven.arith.identity_add").unwrap();

        // Admit original (cost 8) via identity cert
        let id_cert = PortableProofCertificate::new(
            CertificateKind::NgraphCert3,
            orig_hash.clone(),
            orig_hash.clone(),
            tcb.clone(),
            json!({"verified": true, "steps": 0}),
        );
        let (admitted_orig, _) = store
            .admit_tier0(
                ns.clone(),
                &["dup", "0", "+", "nip"],
                orig_rec.clone(),
                &codec,
                &stepper,
                &verifier,
                &id_cert,
                Some(&orig_rec),
            )
            .expect("admit orig");
        assert_eq!(admitted_orig.term_hash, orig_hash);

        // Now upgrade SAME namespace to strictly lower-cost `#t` inside EXACT same `#eq`!
        let opt_cert = PortableProofCertificate::new(
            CertificateKind::NgraphCert3,
            orig_hash.clone(),
            opt_hash.clone(),
            tcb.clone(),
            json!({"verified": true, "steps": 1}),
        );
        let (admitted_opt, _) = store
            .admit_tier0(
                ns.clone(),
                &["dup", "nip"],
                opt_rec.clone(),
                &codec,
                &stepper,
                &verifier,
                &opt_cert,
                None,
            )
            .expect("monotonic lower-cost upgrade in same #eq must succeed");
        assert_eq!(admitted_opt.equiv_root, admitted_orig.equiv_root);
        let cls = store.get_equiv_class(&admitted_opt.equiv_root).unwrap();
        assert_eq!(cls.lowest_cost_representative(), (&opt_hash, 2));
        assert_eq!(store.get_namespace(&ns).unwrap().revision, 2);

        // Attempt to rebind SAME namespace to a higher-cost term in the same `#eq` -> FAIL CLOSED!
        let err_reg = store
            .admit_tier0(
                ns.clone(),
                &["dup", "0", "+", "nip"],
                orig_rec.clone(),
                &codec,
                &stepper,
                &verifier,
                &id_cert,
                None,
            )
            .unwrap_err();
        assert!(matches!(
            err_reg,
            GodelAdmissionError::NonMonotonicCostRegression { .. }
        ));

        // Attempt to rebind SAME namespace to a LOWER-cost term in a DIFFERENT `#eq` -> FAIL CLOSED!
        let other_rec = codec
            .encode_canonical("def diff [ drop 1 ]", &[], &sig, 1, None)
            .unwrap();
        let other_hash = codec.term_hash(&other_rec);
        let other_cert = PortableProofCertificate::new(
            CertificateKind::NgraphCert3,
            other_hash.clone(),
            other_hash.clone(),
            tcb.clone(),
            json!({"verified": true, "steps": 0}),
        );
        let err_sem = store
            .admit_tier0(
                ns.clone(),
                &["drop", "1"],
                other_rec.clone(),
                &codec,
                &stepper,
                &verifier,
                &other_cert,
                None,
            )
            .unwrap_err();
        assert!(matches!(
            err_sem,
            GodelAdmissionError::SemanticInvarianceViolation { .. }
        ));

        // Tampered certificate payload -> FAIL CLOSED!
        let mut tampered_cert = other_cert.clone();
        tampered_cert.payload_json = json!({"verified": true, "steps": 999});
        let ns2 = NamespaceName::parse("core.proven.arith.const_one").unwrap();
        let err_tamper = store
            .admit_tier0(
                ns2.clone(),
                &["drop", "1"],
                other_rec.clone(),
                &codec,
                &stepper,
                &verifier,
                &tampered_cert,
                None,
            )
            .unwrap_err();
        assert!(matches!(
            err_tamper,
            GodelAdmissionError::CertificatePayloadTampered { .. }
        ));

        // TCB drift -> FAIL CLOSED!
        let mut drifted_tcb = tcb.clone();
        drifted_tcb.noble_commit = "deadbeef".into();
        let drifted_cert = PortableProofCertificate::new(
            CertificateKind::NgraphCert3,
            other_hash.clone(),
            other_hash.clone(),
            drifted_tcb,
            json!({"verified": true, "steps": 0}),
        );
        let err_tcb = store
            .admit_tier0(
                ns2,
                &["drop", "1"],
                other_rec,
                &codec,
                &stepper,
                &verifier,
                &drifted_cert,
                None,
            )
            .unwrap_err();
        assert!(matches!(err_tcb, GodelAdmissionError::TcbDrift { .. }));
    }

    #[test]
    fn tier1_statistical_gate_rejects_replay_weak_p_and_solo_regression() {
        let codec = DefaultNobleRecipeCodec;
        let stepper = DefaultNoblePrefixStepper;
        let tcb = sample_tcb();
        let mut store = GodelCorpusStore::new(tcb.clone());
        let sig = StackEffectSignature::pure_i64(1);
        let rec = codec
            .encode_canonical("def policy_v1 [ dup 1 + nip ]", &[], &sig, 5, None)
            .unwrap();
        let ns = NamespaceName::parse("empirical.certified.policy.v1").unwrap();

        // Weak p-value -> FAIL CLOSED!
        let weak = Tier1StatisticalReceipt {
            safety_bounds_verified: true,
            safety_receipt_sha256: sha256_hex(b"safe-1"),
            lockbox_id: "lockbox-weak-001".into(),
            lockbox_receipt_sha256: sha256_hex(b"lb-weak-1"),
            lockbox_expected_stripped: true,
            cohort_discordant_pairs: vec![(2, 1), (1, 1), (2, 2), (1, 0)],
            alpha_allocated: 0.01,
            solo_net_gains: 0,
            solo_paired_losses: 0,
            require_zero_solo_regression: true,
            retention_regressions: 0,
            tcb_manifest: tcb.clone(),
        };
        assert!(matches!(
            store.admit_tier1(ns.clone(), &["dup", "1", "+", "nip"], rec.clone(), &codec, &stepper, &weak, None),
            Err(GodelAdmissionError::InsufficientStatisticalEvidence { .. })
        ));

        // Strong p-value with solo regression -> FAIL CLOSED!
        let solo_reg = Tier1StatisticalReceipt {
            cohort_discordant_pairs: vec![(6, 0), (5, 0), (6, 0), (5, 0)],
            solo_net_gains: -1,
            ..weak.clone()
        };
        assert!(matches!(
            store.admit_tier1(ns.clone(), &["dup", "1", "+", "nip"], rec.clone(), &codec, &stepper, &solo_reg, None),
            Err(GodelAdmissionError::RetentionRegression { .. })
        ));

        // Valid blind lockbox + strong exact stratified p < 0.01 + 0 solo/retention regression -> ADMIT!
        let valid = Tier1StatisticalReceipt {
            lockbox_id: "lockbox-blind-gen1-001".into(),
            lockbox_receipt_sha256: sha256_hex(b"lb-valid-1"),
            cohort_discordant_pairs: vec![(6, 0), (5, 0), (6, 0), (5, 0)],
            solo_net_gains: 1,
            ..weak
        };
        let out = store
            .admit_tier1(
                ns.clone(),
                &["dup", "1", "+", "nip"],
                rec.clone(),
                &codec,
                &stepper,
                &valid,
                None,
            )
            .expect("valid Tier-1 admission");
        assert!(out.stratified_stats.p_one_sided < 0.01);

        // Replay SAME single-use lockbox -> FAIL CLOSED!
        let ns2 = NamespaceName::parse("rsi.gen1.promoted.policy_v2").unwrap();
        assert!(matches!(
            store.admit_tier1(ns2, &["dup", "1", "+", "nip"], rec, &codec, &stepper, &valid, None),
            Err(GodelAdmissionError::ReplayedLockbox { .. })
        ));
    }

    #[test]
    fn tier2_quarantine_and_frozen_pre_eval_merkle_anti_contamination() {
        let codec = DefaultNobleRecipeCodec;
        let stepper = DefaultNoblePrefixStepper;
        let verifier = StrictTestProofVerifier;
        let tcb = sample_tcb();
        let mut store = GodelCorpusStore::new(tcb.clone());
        let sig = StackEffectSignature::pure_i64(1);

        // Admit one Tier-0 term
        let rec0 = codec
            .encode_canonical("def proven [ dup nip ]", &[], &sig, 2, None)
            .unwrap();
        let h0 = codec.term_hash(&rec0);
        let cert0 = PortableProofCertificate::new(
            CertificateKind::NgraphCert3,
            h0.clone(),
            h0.clone(),
            tcb.clone(),
            json!({"verified": true, "steps": 0}),
        );
        let ns0 = NamespaceName::parse("core.proven.arith.id").unwrap();
        store
            .admit_tier0(
                ns0.clone(),
                &["dup", "nip"],
                rec0,
                &codec,
                &stepper,
                &verifier,
                &cert0,
                None,
            )
            .unwrap();

        // Admit one Tier-2 quarantine term
        let rec_q = codec
            .encode_canonical("def cand [ dup 2 * nip ]", &[], &sig, 4, None)
            .unwrap();
        let ns_q = NamespaceName::parse("rsi.quarantine.draft.mul2").unwrap();
        let stored_q = store
            .admit_tier2_quarantine(
                ns_q.clone(),
                &["dup", "2", "*", "nip"],
                rec_q,
                &codec,
                &stepper,
                &Tier2QuarantineReceipt {
                    public_test_vectors_passed: 8,
                    public_test_vectors_total: 8,
                    tcb_manifest: tcb.clone(),
                },
            )
            .unwrap();

        // Tier-2 MUST be hard-blocked from global pull and uncertified Tier-0 promotion!
        assert!(matches!(
            store.global_pull(&ns_q),
            Err(GodelAdmissionError::QuarantineBlockedFromGlobalPull { .. })
        ));
        assert!(matches!(
            store.attempt_uncertified_quarantine_promotion(&ns_q),
            Err(GodelAdmissionError::QuarantinePromotionBlocked { .. })
        ));
        assert_eq!(store.global_pull(&ns0).unwrap().term_hash, h0);

        // Freeze pre-eval Merkle snapshot & verify inclusion proof!
        let snap = store.freeze_pre_eval_snapshot("eval-lockbox-01", "2026-11-29T22:00:00Z");
        assert!(snap.verify_root_integrity().is_ok());
        let proof = snap.inclusion_proof(ns0.as_str()).unwrap();
        assert!(proof.verify());

        // Clean evaluation resolution log passes auditor!
        let clean_events = vec![ResolutionEvent {
            step_index: 0,
            agent_id: 42,
            namespace: Some(ns0.as_str().into()),
            resolved_term: h0.clone(),
        }];
        let audit_ok =
            AntiContaminationAuditor::audit_resolutions(&snap, &clean_events, &BTreeSet::new())
                .expect("clean eval passes");
        assert!(audit_ok.clean);

        // Post-cutoff term admitted AFTER freeze MUST be caught & rejected!
        let rec_post = codec
            .encode_canonical("def post_cutoff [ dup 7 + nip ]", &[], &sig, 3, None)
            .unwrap();
        let h_post = codec.term_hash(&rec_post);
        let contaminated = vec![
            clean_events[0].clone(),
            ResolutionEvent {
                step_index: 1,
                agent_id: 99,
                namespace: None,
                resolved_term: h_post,
            },
        ];
        assert!(matches!(
            AntiContaminationAuditor::audit_resolutions(&snap, &contaminated, &BTreeSet::new()),
            Err(GodelAdmissionError::PreEvalContaminationDetected { count: 1, .. })
        ));

        // Quarantined term leaked into blind eval MUST be caught & rejected!
        let quarantine_leak = vec![ResolutionEvent {
            step_index: 2,
            agent_id: 17,
            namespace: None,
            resolved_term: stored_q.term_hash,
        }];
        assert!(matches!(
            AntiContaminationAuditor::audit_resolutions(&snap, &quarantine_leak, &BTreeSet::new()),
            Err(GodelAdmissionError::PreEvalContaminationDetected { count: 1, .. })
        ));
    }
}

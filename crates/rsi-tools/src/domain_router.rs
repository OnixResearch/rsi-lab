//! Prompt-only DEV-fitted TF-IDF + optional SplitMix64 Engram n-gram Domain Specialist Router.
//!
//! Pure Functional Core (zero oracle labels, zero external regex crates):
//! - Inspects ONLY raw prompt text after stripping leading `Task ID:` / `Domain:` headers and
//!   pool-specific ID tokens so routing generalizes purely on language/domain vocabulary.
//! - Fits IDF weights and L2-normalized TF-IDF class centroids strictly on DEV prompts with
//!   leak-free stratified K-fold cross-validation (`min_cv_accuracy`, fail-closed).
//! - Enforces all 6 required DEV domain classes (`DomainClass::ALL`) and validates adapter slots
//!   dynamically against either the 3-specialist set (`DomainSlot::SLOTS_3`: `Nssa`, `Triton`,
//!   `PyfixSys`, `B0Frozen`) or the 4-specialist set (`DomainSlot::SLOTS_4`: `Nssa`, `Triton`,
//!   `Pyfix`, `Sysmeta`, `B0Frozen`).
//! - Seals `RouterState` with a canonical SHA-256 digest (`router_sha256`) and verifies tamper
//!   resistance on load/routing, JSON-schema compatible with `rsi-lab.neon-bootstrap.domain-router.v1`.
//! - Symmetrically routes both `RouterRole::Candidate` and `RouterRole::Placebo` across either
//!   3-specialist (`PyfixSys`) or 4-specialist (`Pyfix` + `Sysmeta`) adapter layouts.

use crate::custody::sha256_bytes;
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use thiserror::Error;

/// Canonical JSON schema version for persisted router state.
pub const SCHEMA_ROUTER_STATE: &str = "rsi-lab.neon-bootstrap.domain-router.v1";

/// Default vocabulary cap when fitting TF-IDF weights.
pub const DEFAULT_MAX_VOCAB: usize = 2048;

/// Maximum weighted terms retained per L2-normalized class centroid.
pub const MAX_CENTROID_TERMS: usize = 256;

/// Default maximum Engram n-gram order (`2..=3`).
pub const DEFAULT_ENGRAM_MAX_N: usize = 3;

/// Default number of SplitMix64 Engram hash buckets.
pub const DEFAULT_ENGRAM_BUCKETS: usize = 4096;

/// Default minimum leak-free DEV cross-validation slot accuracy.
pub const DEFAULT_MIN_CV_ACCURACY: f64 = 0.98;

/// Default number of stratified DEV cross-validation folds.
pub const DEFAULT_CV_FOLDS: usize = 5;

/// Default frozen champion adapter name for the `b0_frozen` slot.
pub const DEFAULT_FROZEN_ADAPTER: &str = "B0_v58_blend";

/// Bounded maximum number of DEV documents accepted in a single fit call.
pub const MAX_CORPUS_DOCS: usize = 100_000;

/// Bounded maximum number of base tokens extracted from a single prompt.
pub const MAX_TOKENS_PER_PROMPT: usize = 16_384;

/// Bounded maximum number of n-gram buckets allowed.
pub const MAX_ENGRAM_BUCKETS: usize = 65_536;

/// Typed adapter routing slot (`nssa`, `triton`, `pyfix_sys`, `pyfix`, `sysmeta`, `b0_frozen`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DomainSlot {
    Nssa,
    Triton,
    PyfixSys,
    Pyfix,
    Sysmeta,
    B0Frozen,
}

impl DomainSlot {
    /// Legacy 3-specialist routing slots (`nssa`, `triton`, `pyfix_sys`, `b0_frozen`).
    pub const ALL: [DomainSlot; 4] = Self::SLOTS_3;

    /// Canonical 3-specialist slot set (`nssa`, `triton`, `pyfix_sys`, `b0_frozen`).
    pub const SLOTS_3: [DomainSlot; 4] = [
        DomainSlot::Nssa,
        DomainSlot::Triton,
        DomainSlot::PyfixSys,
        DomainSlot::B0Frozen,
    ];

    /// Canonical 4-specialist slot set (`nssa`, `triton`, `pyfix`, `sysmeta`, `b0_frozen`).
    pub const SLOTS_4: [DomainSlot; 5] = [
        DomainSlot::Nssa,
        DomainSlot::Triton,
        DomainSlot::Pyfix,
        DomainSlot::Sysmeta,
        DomainSlot::B0Frozen,
    ];

    /// Canonical wire string for this slot.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            DomainSlot::Nssa => "nssa",
            DomainSlot::Triton => "triton",
            DomainSlot::PyfixSys => "pyfix_sys",
            DomainSlot::Pyfix => "pyfix",
            DomainSlot::Sysmeta => "sysmeta",
            DomainSlot::B0Frozen => "b0_frozen",
        }
    }
}

impl Ord for DomainSlot {
    fn cmp(&self, other: &Self) -> Ordering {
        self.as_str().cmp(other.as_str())
    }
}

impl PartialOrd for DomainSlot {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// The six required DEV domain classes mapped to the four [`DomainSlot`] targets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DomainClass {
    LatestNobleNssaKernels,
    MultifilePythonBugfix,
    #[serde(rename = "oof_36_chat_replay", alias = "oof36_chat_replay")]
    Oof36ChatReplay,
    SystemsAndMetaPolicy,
    TritonBlackwellKernels,
    V58DevNobleReplay,
}

impl DomainClass {
    /// All six required DEV domain classes in canonical lexicographical order.
    pub const ALL: [DomainClass; 6] = [
        DomainClass::LatestNobleNssaKernels,
        DomainClass::MultifilePythonBugfix,
        DomainClass::Oof36ChatReplay,
        DomainClass::SystemsAndMetaPolicy,
        DomainClass::TritonBlackwellKernels,
        DomainClass::V58DevNobleReplay,
    ];

    /// Canonical wire string for this domain class.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            DomainClass::LatestNobleNssaKernels => "latest_noble_nssa_kernels",
            DomainClass::MultifilePythonBugfix => "multifile_python_bugfix",
            DomainClass::Oof36ChatReplay => "oof_36_chat_replay",
            DomainClass::SystemsAndMetaPolicy => "systems_and_meta_policy",
            DomainClass::TritonBlackwellKernels => "triton_blackwell_kernels",
            DomainClass::V58DevNobleReplay => "v58_dev_noble_replay",
        }
    }

    /// Parse an exact DEV domain class wire string.
    #[must_use]
    pub fn from_str_exact(value: &str) -> Option<Self> {
        match value {
            "latest_noble_nssa_kernels" => Some(DomainClass::LatestNobleNssaKernels),
            "multifile_python_bugfix" => Some(DomainClass::MultifilePythonBugfix),
            "oof_36_chat_replay" => Some(DomainClass::Oof36ChatReplay),
            "systems_and_meta_policy" => Some(DomainClass::SystemsAndMetaPolicy),
            "triton_blackwell_kernels" => Some(DomainClass::TritonBlackwellKernels),
            "v58_dev_noble_replay" => Some(DomainClass::V58DevNobleReplay),
            _ => None,
        }
    }

    /// Deterministic mapping from DEV class to adapter slot (legacy 3-specialist layout).
    #[must_use]
    pub const fn slot(self) -> DomainSlot {
        self.slot_with_split(false)
    }

    /// Deterministic mapping from DEV class to adapter slot (`split_pyfix_sys = true` routes
    /// `MultifilePythonBugfix -> Pyfix` and `SystemsAndMetaPolicy -> Sysmeta`).
    #[must_use]
    pub const fn slot_with_split(self, split_pyfix_sys: bool) -> DomainSlot {
        match self {
            DomainClass::LatestNobleNssaKernels => DomainSlot::Nssa,
            DomainClass::TritonBlackwellKernels => DomainSlot::Triton,
            DomainClass::MultifilePythonBugfix => {
                if split_pyfix_sys {
                    DomainSlot::Pyfix
                } else {
                    DomainSlot::PyfixSys
                }
            }
            DomainClass::SystemsAndMetaPolicy => {
                if split_pyfix_sys {
                    DomainSlot::Sysmeta
                } else {
                    DomainSlot::PyfixSys
                }
            }
            DomainClass::V58DevNobleReplay | DomainClass::Oof36ChatReplay => DomainSlot::B0Frozen,
        }
    }
}

impl Ord for DomainClass {
    fn cmp(&self, other: &Self) -> Ordering {
        self.as_str().cmp(other.as_str())
    }
}

impl PartialOrd for DomainClass {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Whether to augment prompt lexical tokens with SplitMix64 hashed n-gram Engram features.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EngramMode {
    #[default]
    Disabled,
    Enabled,
}

impl EngramMode {
    const fn from_bool(enabled: bool) -> Self {
        if enabled {
            Self::Enabled
        } else {
            Self::Disabled
        }
    }

    /// Return `true` when Engram n-gram hashing is enabled.
    #[must_use]
    pub const fn is_enabled(self) -> bool {
        match self {
            Self::Disabled => false,
            Self::Enabled => true,
        }
    }
}

/// Evaluation role for symmetric specialist vs placebo adapter dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RouterRole {
    Candidate,
    Placebo,
}

impl RouterRole {
    /// Canonical wire string for this role.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            RouterRole::Candidate => "candidate",
            RouterRole::Placebo => "placebo",
        }
    }
}

/// Fail-closed typed error for prompt-only domain specialist routing.
#[derive(Debug, Error)]
pub enum RouterError {
    #[error("E_ROUTER_EMPTY_CORPUS: cannot fit router on 0 training prompts")]
    EmptyCorpus,

    #[error("E_ROUTER_MISSING_ADAPTER: missing {role:?} adapter for slot {slot:?}")]
    MissingAdapter { role: RouterRole, slot: DomainSlot },

    #[error(
        "E_ROUTER_MISSING_CLASSES: DEV corpus missing required domain classes: missing={missing:?}, present={present:?}"
    )]
    MissingClasses {
        missing: Vec<String>,
        present: Vec<String>,
    },

    #[error(
        "E_ROUTER_TOO_FEW_DOCS_PER_CLASS: DEV classes need >= 2 documents for stratified CV: insufficient={insufficient:?}"
    )]
    TooFewDocsPerClass { insufficient: Vec<(String, usize)> },

    #[error(
        "E_ROUTER_CV_TOO_LOW: DEV {folds}-fold CV slot accuracy {accuracy:.4} < {min_accuracy:.4}"
    )]
    CvBelowThreshold {
        folds: usize,
        accuracy: f64,
        min_accuracy: f64,
    },

    #[error("E_ROUTER_SCHEMA_INVALID: invalid router schema {actual:?}")]
    InvalidSchema { actual: String },

    #[error("E_ROUTER_SHA_MISSING: router_sha256 must be a 64-char lowercase hex digest")]
    MissingSha,

    #[error("E_ROUTER_SHA_MISMATCH: router digest mismatch: expected {expected}, got {actual}")]
    ShaMismatch { expected: String, actual: String },

    #[error("E_ROUTER_ADAPTER_MISSING: router state missing {role:?} adapter for slot {slot:?}")]
    AdapterMissingInState { role: RouterRole, slot: DomainSlot },

    #[error("E_ROUTER_EMPTY_CENTROIDS: router state contains no class centroids")]
    EmptyCentroids,

    #[error("E_ROUTER_UNKNOWN_CLASS: centroid class {class_name:?} missing from class_to_slot")]
    UnknownClass { class_name: String },

    #[error("E_ROUTER_FILE_MISSING: missing router_state.json at {path}")]
    FileMissing { path: String },

    #[error("E_ROUTER_CAPACITY_EXCEEDED: {kind} exceeded bound {limit}")]
    CapacityExceeded { kind: &'static str, limit: usize },

    #[error("E_ROUTER_INVALID_PARAM: {message}")]
    InvalidParam { message: String },

    #[error("E_ROUTER_IO: I/O error at {path}: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },

    #[error("E_ROUTER_JSON: JSON error: {source}")]
    Json {
        #[from]
        source: serde_json::Error,
    },
}

impl RouterError {
    /// Stable machine-readable `E_ROUTER_*` diagnostic code.
    #[must_use]
    pub const fn code(&self) -> &'static str {
        match self {
            RouterError::EmptyCorpus => "E_ROUTER_EMPTY_CORPUS",
            RouterError::MissingAdapter { .. } => "E_ROUTER_MISSING_ADAPTER",
            RouterError::MissingClasses { .. } => "E_ROUTER_MISSING_CLASSES",
            RouterError::TooFewDocsPerClass { .. } => "E_ROUTER_TOO_FEW_DOCS_PER_CLASS",
            RouterError::CvBelowThreshold { .. } => "E_ROUTER_CV_TOO_LOW",
            RouterError::InvalidSchema { .. } => "E_ROUTER_SCHEMA_INVALID",
            RouterError::MissingSha => "E_ROUTER_SHA_MISSING",
            RouterError::ShaMismatch { .. } => "E_ROUTER_SHA_MISMATCH",
            RouterError::AdapterMissingInState { .. } => "E_ROUTER_ADAPTER_MISSING",
            RouterError::EmptyCentroids => "E_ROUTER_EMPTY_CENTROIDS",
            RouterError::UnknownClass { .. } => "E_ROUTER_UNKNOWN_CLASS",
            RouterError::FileMissing { .. } => "E_ROUTER_FILE_MISSING",
            RouterError::CapacityExceeded { .. } => "E_ROUTER_CAPACITY_EXCEEDED",
            RouterError::InvalidParam { .. } => "E_ROUTER_INVALID_PARAM",
            RouterError::Io { .. } => "E_ROUTER_IO",
            RouterError::Json { .. } => "E_ROUTER_JSON",
        }
    }
}

/// A single DEV training example supplied to [`fit_domain_specialist_router`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrainingRow {
    pub domain: String,
    pub prompt: String,
}

impl TrainingRow {
    /// Construct a new training row.
    #[must_use]
    pub fn new(domain: impl Into<String>, prompt: impl Into<String>) -> Self {
        Self {
            domain: domain.into(),
            prompt: prompt.into(),
        }
    }
}

/// Required specialist adapter names for either the 3-specialist (`pyfix_sys`) or
/// 4-specialist (`pyfix` + `sysmeta`) mutable slots.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpecialistAdapters {
    pub nssa: String,
    pub triton: String,
    pub pyfix_sys: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pyfix: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sysmeta: Option<String>,
}

impl SpecialistAdapters {
    /// Construct a legacy 3-specialist adapter bundle (`nssa`, `triton`, `pyfix_sys`).
    #[must_use]
    pub fn new(
        nssa: impl Into<String>,
        triton: impl Into<String>,
        pyfix_sys: impl Into<String>,
    ) -> Self {
        Self {
            nssa: nssa.into(),
            triton: triton.into(),
            pyfix_sys: pyfix_sys.into(),
            pyfix: None,
            sysmeta: None,
        }
    }

    /// Construct a 4-specialist adapter bundle (`nssa`, `triton`, `pyfix`, `sysmeta`).
    #[must_use]
    pub fn new_4slot(
        nssa: impl Into<String>,
        triton: impl Into<String>,
        pyfix: impl Into<String>,
        sysmeta: impl Into<String>,
    ) -> Self {
        Self {
            nssa: nssa.into(),
            triton: triton.into(),
            pyfix_sys: String::new(),
            pyfix: Some(pyfix.into()),
            sysmeta: Some(sysmeta.into()),
        }
    }

    /// Returns `true` when this bundle configures the split 4-specialist layout (`pyfix` + `sysmeta`).
    #[must_use]
    pub const fn is_4slot(&self) -> bool {
        self.pyfix.is_some() || self.sysmeta.is_some()
    }

    fn validate_and_expand(
        &self,
        role: RouterRole,
        frozen_adapter: &str,
    ) -> Result<BTreeMap<DomainSlot, String>, RouterError> {
        if self.nssa.trim().is_empty() {
            return Err(RouterError::MissingAdapter {
                role,
                slot: DomainSlot::Nssa,
            });
        }
        if self.triton.trim().is_empty() {
            return Err(RouterError::MissingAdapter {
                role,
                slot: DomainSlot::Triton,
            });
        }
        if frozen_adapter.trim().is_empty() {
            return Err(RouterError::MissingAdapter {
                role,
                slot: DomainSlot::B0Frozen,
            });
        }
        let mut map = BTreeMap::new();
        map.insert(DomainSlot::B0Frozen, frozen_adapter.to_string());
        map.insert(DomainSlot::Nssa, self.nssa.clone());
        map.insert(DomainSlot::Triton, self.triton.clone());
        if self.is_4slot() {
            let pyfix = self
                .pyfix
                .as_deref()
                .filter(|s| !s.trim().is_empty())
                .ok_or(RouterError::MissingAdapter {
                    role,
                    slot: DomainSlot::Pyfix,
                })?;
            let sysmeta = self
                .sysmeta
                .as_deref()
                .filter(|s| !s.trim().is_empty())
                .ok_or(RouterError::MissingAdapter {
                    role,
                    slot: DomainSlot::Sysmeta,
                })?;
            map.insert(DomainSlot::Pyfix, pyfix.to_string());
            map.insert(DomainSlot::Sysmeta, sysmeta.to_string());
        } else {
            if self.pyfix_sys.trim().is_empty() {
                return Err(RouterError::MissingAdapter {
                    role,
                    slot: DomainSlot::PyfixSys,
                });
            }
            map.insert(DomainSlot::PyfixSys, self.pyfix_sys.clone());
        }
        Ok(map)
    }
}

/// Configuration for fitting a sealed prompt-only DEV domain specialist router.
#[derive(Debug, Clone, PartialEq)]
pub struct RouterFitConfig {
    pub candidate_adapters: SpecialistAdapters,
    pub placebo_adapters: SpecialistAdapters,
    pub frozen_adapter: String,
    pub min_cv_accuracy: f64,
    pub n_folds: usize,
    pub max_vocab: usize,
    pub include_engram_ngrams: bool,
}

impl RouterFitConfig {
    /// Construct a default configuration with canonical thresholds (`min_cv_accuracy = 0.98`, `n_folds = 5`).
    #[must_use]
    pub fn new(
        candidate_adapters: SpecialistAdapters,
        placebo_adapters: SpecialistAdapters,
    ) -> Self {
        Self {
            candidate_adapters,
            placebo_adapters,
            frozen_adapter: DEFAULT_FROZEN_ADAPTER.to_string(),
            min_cv_accuracy: DEFAULT_MIN_CV_ACCURACY,
            n_folds: DEFAULT_CV_FOLDS,
            max_vocab: DEFAULT_MAX_VOCAB,
            include_engram_ngrams: false,
        }
    }
}

/// Per-slot cross-validation hit counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct SlotCvStats {
    pub correct: usize,
    pub total: usize,
}

/// Sealed, JSON-compatible router artifact (`rsi-lab.neon-bootstrap.domain-router.v1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RouterState {
    pub schema: String,
    pub prompt_only: bool,
    pub oracle_metadata_used: bool,
    pub include_engram_ngrams: bool,
    pub n_dev_docs: usize,
    pub class_counts: BTreeMap<DomainClass, usize>,
    pub class_to_slot: BTreeMap<DomainClass, DomainSlot>,
    pub candidate_adapters: BTreeMap<DomainSlot, String>,
    pub placebo_adapters: BTreeMap<DomainSlot, String>,
    pub frozen_adapter: String,
    pub dev_cv_folds: usize,
    pub dev_cv_correct: usize,
    pub dev_cv_total: usize,
    pub dev_cv_slot_accuracy: f64,
    pub dev_cv_by_slot: BTreeMap<DomainSlot, SlotCvStats>,
    pub idf: BTreeMap<String, f64>,
    pub centroids: BTreeMap<DomainClass, BTreeMap<String, f64>>,
    pub router_sha256: String,
    /// Optional forward-compatible metadata fields (e.g., `split_pyfix_sys`, `route_slots`)
    /// preserved verbatim across SHA-256 verification and serialization.
    #[serde(flatten, default)]
    pub extra_fields: BTreeMap<String, serde_json::Value>,
}

/// Routing result produced by [`route_prompt`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RouteDecision {
    pub adapter_name: String,
    pub slot: DomainSlot,
    pub centroid: DomainClass,
    pub score: f64,
    pub margin: f64,
}

// ---------------------------------------------------------------------------
// Deterministic SplitMix64 + RFC 7693 BLAKE2b-64 Engram N-Gram Hashing
// ---------------------------------------------------------------------------

/// SplitMix64 finalizer matching `domain_specialist_router.py::_splitmix64`.
#[must_use]
pub const fn splitmix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

const BLAKE2B_IV: [u64; 8] = [
    0x6a09_e667_f3bc_c908,
    0xbb67_ae85_84ca_a73b,
    0x3c6e_f372_fe94_f82b,
    0xa54f_f53a_5f1d_36f1,
    0x510e_527f_ade6_82d1,
    0x9b05_688c_2b3e_6c1f,
    0x1f83_d9ab_fb41_bd6b,
    0x5be0_cd19_137e_2179,
];

const BLAKE2B_SIGMA: [[usize; 16]; 12] = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3],
    [11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4],
    [7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8],
    [9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13],
    [2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9],
    [12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11],
    [13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10],
    [6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5],
    [10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0],
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3],
];

#[inline]
fn blake2b_g(v: &mut [u64; 16], a: usize, b: usize, c: usize, d: usize, x: u64, y: u64) {
    v[a] = v[a].wrapping_add(v[b]).wrapping_add(x);
    v[d] = (v[d] ^ v[a]).rotate_right(32);
    v[c] = v[c].wrapping_add(v[d]);
    v[b] = (v[b] ^ v[c]).rotate_right(24);
    v[a] = v[a].wrapping_add(v[b]).wrapping_add(y);
    v[d] = (v[d] ^ v[a]).rotate_right(16);
    v[c] = v[c].wrapping_add(v[d]);
    v[b] = (v[b] ^ v[c]).rotate_right(63);
}

fn blake2b_compress(h: &mut [u64; 8], block: &[u8; 128], t: u128, is_last: bool) {
    let mut m = [0u64; 16];
    for (idx, word) in m.iter_mut().enumerate() {
        let off = idx * 8;
        let chunk = [
            block[off],
            block[off + 1],
            block[off + 2],
            block[off + 3],
            block[off + 4],
            block[off + 5],
            block[off + 6],
            block[off + 7],
        ];
        *word = u64::from_le_bytes(chunk);
    }

    let mut v = [0u64; 16];
    v[..8].copy_from_slice(h);
    v[8..].copy_from_slice(&BLAKE2B_IV);
    v[12] ^= t as u64;
    v[13] ^= (t >> 64) as u64;
    if is_last {
        v[14] = !v[14];
    }

    for sigma in &BLAKE2B_SIGMA {
        blake2b_g(&mut v, 0, 4, 8, 12, m[sigma[0]], m[sigma[1]]);
        blake2b_g(&mut v, 1, 5, 9, 13, m[sigma[2]], m[sigma[3]]);
        blake2b_g(&mut v, 2, 6, 10, 14, m[sigma[4]], m[sigma[5]]);
        blake2b_g(&mut v, 3, 7, 11, 15, m[sigma[6]], m[sigma[7]]);
        blake2b_g(&mut v, 0, 5, 10, 15, m[sigma[8]], m[sigma[9]]);
        blake2b_g(&mut v, 1, 6, 11, 12, m[sigma[10]], m[sigma[11]]);
        blake2b_g(&mut v, 2, 7, 8, 13, m[sigma[12]], m[sigma[13]]);
        blake2b_g(&mut v, 3, 4, 9, 14, m[sigma[14]], m[sigma[15]]);
    }

    for i in 0..8 {
        h[i] ^= v[i] ^ v[i + 8];
    }
}

/// RFC 7693 unkeyed BLAKE2b with `digest_size = 8`, returned as a little-endian `u64`.
///
/// Bit-for-bit identical to `int.from_bytes(hashlib.blake2b(data, digest_size=8).digest(), "little")`.
#[must_use]
pub fn blake2b_64_le(data: &[u8]) -> u64 {
    let mut h = BLAKE2B_IV;
    // fanout = 1, depth = 1, digest_length = 8
    h[0] ^= 0x0101_0008;

    let mut offset = 0usize;
    let total = data.len();
    while total.saturating_sub(offset) > 128 {
        let mut block = [0u8; 128];
        block.copy_from_slice(&data[offset..offset + 128]);
        offset += 128;
        blake2b_compress(&mut h, &block, offset as u128, false);
    }

    let mut last_block = [0u8; 128];
    let rem = total.saturating_sub(offset);
    if rem > 0 {
        last_block[..rem].copy_from_slice(&data[offset..total]);
    }
    blake2b_compress(&mut h, &last_block, total as u128, true);
    h[0]
}

/// Zero-VRAM CPU-side conditional hashed n-gram features (`2..=max_ngram`) via SplitMix64.
///
/// Matches `domain_specialist_router.py::splitmix64_ngram_hashes` bit-for-bit.
#[must_use]
pub fn splitmix64_ngram_hashes(
    tokens: &[String],
    max_ngram: usize,
    num_buckets: usize,
) -> Vec<String> {
    if max_ngram < 2 || tokens.len() < 2 || num_buckets == 0 {
        return Vec::new();
    }
    let eff_buckets = num_buckets.min(MAX_ENGRAM_BUCKETS) as u64;
    let n_tok = tokens.len();
    let hashes: Vec<u64> = tokens
        .iter()
        .map(|tok| blake2b_64_le(tok.as_bytes()))
        .collect();

    let mut out = Vec::new();
    for n in 2..=max_ngram {
        if n > n_tok {
            break;
        }
        let seed = (n as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93);
        for i in 0..=(n_tok - n) {
            let mut acc = seed;
            for &tok_h in &hashes[i..i + n] {
                acc = splitmix64(acc ^ tok_h);
            }
            let bucket = acc % eff_buckets;
            out.push(format!("__eng{n}_{bucket:04}__"));
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Header Stripping & Prompt-Only Tokenization
// ---------------------------------------------------------------------------

fn is_metadata_header_line(line: &str) -> bool {
    let trimmed_cr = line.strip_suffix('\r').unwrap_or(line);
    let bytes = trimmed_cr.as_bytes();
    if bytes.len() >= 7 && bytes[..6].eq_ignore_ascii_case(b"domain") {
        let mut idx = 6;
        while idx < bytes.len() && (bytes[idx] == b' ' || bytes[idx] == b'\t') {
            idx += 1;
        }
        if idx < bytes.len() && bytes[idx] == b':' {
            return true;
        }
    }
    if bytes.len() >= 8 && bytes[..4].eq_ignore_ascii_case(b"task") {
        let mut idx = 4;
        let ws_start = idx;
        while idx < bytes.len() && (bytes[idx] == b' ' || bytes[idx] == b'\t') {
            idx += 1;
        }
        if idx > ws_start
            && idx + 2 <= bytes.len()
            && bytes[idx..idx + 2].eq_ignore_ascii_case(b"id")
        {
            idx += 2;
            while idx < bytes.len() && (bytes[idx] == b' ' || bytes[idx] == b'\t') {
                idx += 1;
            }
            if idx < bytes.len() && bytes[idx] == b':' {
                return true;
            }
        }
    }
    false
}

/// Strip leading `Task ID:` / `Domain:` header lines (case-insensitive) and lowercase the prompt.
#[must_use]
pub fn strip_metadata_headers(prompt: &str) -> String {
    let mut out = String::with_capacity(prompt.len());
    for (idx, line) in prompt.split('\n').enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        if !is_metadata_header_line(line) {
            out.push_str(&line.to_lowercase());
        }
    }
    out
}

fn is_fence_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'+' || b == b'-'
}

fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

fn is_ident_cont(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn is_pool_metadata_token(tok: &str) -> bool {
    if tok.starts_with("dev_search_")
        || tok.starts_with("eval_tier_")
        || tok.starts_with("ret24_")
        || tok.starts_with("oof_")
    {
        return true;
    }
    let rest = if let Some(r) = tok.strip_prefix("arena_") {
        r
    } else if let Some(r) = tok.strip_prefix("noble_") {
        r
    } else {
        return false;
    };
    let after_pool = if let Some(r) = rest.strip_prefix("dw") {
        r
    } else if let Some(r) = rest.strip_prefix("vw") {
        r
    } else if let Some(r) = rest.strip_prefix("lba") {
        r
    } else {
        return false;
    };
    let bytes = after_pool.as_bytes();
    let mut i = 0;
    while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i].is_ascii_lowercase()) {
        i += 1;
    }
    i < bytes.len() && bytes[i] == b'_'
}

fn collapse_whitespace(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_ws = false;
    for ch in s.trim().chars() {
        if ch.is_whitespace() {
            if !prev_ws {
                out.push(' ');
                prev_ws = true;
            }
        } else {
            out.push(ch);
            prev_ws = false;
        }
    }
    out
}

fn match_prefixed_token(
    bytes: &[u8],
    start: usize,
    prefix: &[u8],
    pred: fn(u8) -> bool,
) -> Option<usize> {
    if !bytes[start..].starts_with(prefix) {
        return None;
    }
    let body_start = start + prefix.len();
    let mut j = body_start;
    while j < bytes.len() && pred(bytes[j]) {
        j += 1;
    }
    (j > body_start).then_some(j)
}

fn match_doc_annotation(bytes: &[u8], start: usize) -> Option<usize> {
    if !bytes[start..].starts_with(b"///") {
        return None;
    }
    let mut j = start + 3;
    while j < bytes.len() && bytes[j].is_ascii_whitespace() {
        j += 1;
    }
    if j >= bytes.len() || bytes[j] != b'@' {
        return None;
    }
    let tag_start = j + 1;
    let mut k = tag_start;
    while k < bytes.len() && (bytes[k].is_ascii_lowercase() || bytes[k] == b'_') {
        k += 1;
    }
    (k > tag_start).then_some(k)
}

fn is_lower_or_underscore(b: u8) -> bool {
    b.is_ascii_lowercase() || b == b'_'
}

fn is_lower_or_digit(b: u8) -> bool {
    b.is_ascii_lowercase() || b.is_ascii_digit()
}

fn is_lower_digit_or_underscore(b: u8) -> bool {
    b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_'
}

fn is_ascii_lower(b: u8) -> bool {
    b.is_ascii_lowercase()
}

fn match_next_feature_token(bytes: &[u8], i: usize) -> Option<usize> {
    if let Some(end) = match_prefixed_token(bytes, i, b"```", is_fence_char) {
        return Some(end);
    }
    if let Some(end) = match_doc_annotation(bytes, i) {
        return Some(end);
    }
    if let Some(end) = match_prefixed_token(bytes, i, b"@", is_lower_or_underscore) {
        return Some(end);
    }
    if let Some(end) = match_prefixed_token(bytes, i, b"buf.", is_lower_or_digit) {
        return Some(end);
    }
    if let Some(end) = match_prefixed_token(bytes, i, b"i64.", is_ascii_lower) {
        return Some(end);
    }
    if let Some(end) = match_prefixed_token(bytes, i, b"tl.", is_lower_digit_or_underscore) {
        return Some(end);
    }
    if let Some(end) = match_prefixed_token(bytes, i, b"torch.", is_lower_digit_or_underscore) {
        return Some(end);
    }
    if is_ident_start(bytes[i]) {
        let mut j = i + 1;
        while j < bytes.len() && is_ident_cont(bytes[j]) {
            j += 1;
        }
        if j >= i + 2 {
            return Some(j);
        }
    }
    None
}

fn prompt_length_bucket(text: &str) -> &'static str {
    let n_chars = text.trim().chars().count();
    if n_chars < 220 {
        "__len_short__"
    } else if n_chars < 700 {
        "__len_med__"
    } else {
        "__len_long__"
    }
}

/// Extract deterministic lexical + structural code-marker tokens strictly from raw prompt text.
///
/// Strips `Task ID:` / `Domain:` header lines and pool-specific ID tokens before emitting lexical
/// markers, optional SplitMix64 `2..=3`-gram Engram hashes, and coarse prompt-length bucket tags.
#[must_use]
pub fn tokenize_prompt_features(prompt: &str, engram_mode: EngramMode) -> Vec<String> {
    let text = strip_metadata_headers(prompt);
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut feats: Vec<String> = Vec::new();
    let mut i = 0usize;

    while i < len && feats.len() < MAX_TOKENS_PER_PROMPT {
        if let Some(end) = match_next_feature_token(bytes, i) {
            if let Some(slice) = text.get(i..end) {
                let clean = collapse_whitespace(slice);
                if !clean.is_empty() && !is_pool_metadata_token(&clean) {
                    feats.push(clean);
                }
            }
            i = end;
        } else {
            let step = text
                .get(i..)
                .and_then(|s| s.chars().next())
                .map_or(1, char::len_utf8);
            i += step;
        }
    }

    if engram_mode.is_enabled() {
        let ngrams = splitmix64_ngram_hashes(&feats, DEFAULT_ENGRAM_MAX_N, DEFAULT_ENGRAM_BUCKETS);
        feats.extend(ngrams);
    }

    feats.push(prompt_length_bucket(&text).to_string());
    feats
}

// ---------------------------------------------------------------------------
// TF-IDF Centroid Fitting, Leak-Free Stratified CV, Sealing & Routing
// ---------------------------------------------------------------------------

#[must_use]
fn round6(v: f64) -> f64 {
    let r = (v * 1_000_000.0).round() / 1_000_000.0;
    if r == 0.0 { 0.0 } else { r }
}

type CentroidMap = BTreeMap<DomainClass, BTreeMap<String, f64>>;
type TermFreqMap = BTreeMap<String, usize>;
type TokenizedDocs = Vec<(DomainClass, TermFreqMap)>;

fn build_idf_and_tf(
    docs: &[(DomainClass, &str)],
    max_vocab: usize,
    engram_mode: EngramMode,
) -> (BTreeMap<String, f64>, TokenizedDocs) {
    let n_docs = docs.len();
    let eff_vocab = max_vocab.max(1);
    let mut df: TermFreqMap = BTreeMap::new();
    let mut tokenized: TokenizedDocs = Vec::with_capacity(n_docs);

    for &(cls, prompt) in docs {
        let toks = tokenize_prompt_features(prompt, engram_mode);
        let mut tf: TermFreqMap = BTreeMap::new();
        for t in toks {
            *tf.entry(t).or_insert(0) += 1;
        }
        for term in tf.keys() {
            *df.entry(term.clone()).or_insert(0) += 1;
        }
        tokenized.push((cls, tf));
    }

    let mut ranked_terms: Vec<(String, usize)> = df.into_iter().collect();
    ranked_terms.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    ranked_terms.truncate(eff_vocab);

    let n_docs_f = n_docs as f64;
    let mut idf: BTreeMap<String, f64> = BTreeMap::new();
    for (term, freq) in ranked_terms {
        let w = ((n_docs_f + 1.0) / (freq as f64 + 1.0)).ln() + 1.0;
        idf.insert(term, round6(w));
    }
    (idf, tokenized)
}

fn build_class_centroids(
    tokenized: &[(DomainClass, TermFreqMap)],
    idf: &BTreeMap<String, f64>,
) -> CentroidMap {
    let mut sums_by_class: BTreeMap<DomainClass, BTreeMap<String, f64>> = BTreeMap::new();
    let mut counts_by_class: BTreeMap<DomainClass, usize> = BTreeMap::new();

    for (cls, tf) in tokenized {
        let mut vec_terms: Vec<(&String, f64)> = Vec::with_capacity(tf.len());
        let mut norm_sq = 0.0_f64;
        for (term, &cnt) in tf {
            if let Some(&w_idf) = idf.get(term) {
                let val = (1.0 + (cnt as f64).ln()) * w_idf;
                norm_sq += val * val;
                vec_terms.push((term, val));
            }
        }
        if norm_sq <= 0.0 {
            continue;
        }
        let inv_n = 1.0 / norm_sq.sqrt();
        let acc = sums_by_class.entry(*cls).or_default();
        for (term, val) in vec_terms {
            *acc.entry(term.clone()).or_insert(0.0) += val * inv_n;
        }
        *counts_by_class.entry(*cls).or_insert(0) += 1;
    }

    let mut centroids: CentroidMap = BTreeMap::new();
    for (cls, acc) in sums_by_class {
        let c_cnt = counts_by_class.get(&cls).copied().unwrap_or(1).max(1) as f64;
        let mean_v: Vec<(String, f64)> = acc.into_iter().map(|(t, v)| (t, v / c_cnt)).collect();
        let norm_sq: f64 = mean_v.iter().map(|(_, v)| v * v).sum();
        if norm_sq <= 0.0 {
            continue;
        }
        let inv_n = 1.0 / norm_sq.sqrt();
        let mut ranked = mean_v;
        ranked.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()).then_with(|| a.0.cmp(&b.0)));
        ranked.truncate(MAX_CENTROID_TERMS);
        let mut cent = BTreeMap::new();
        for (t, v) in ranked {
            cent.insert(t, round6(v * inv_n));
        }
        centroids.insert(cls, cent);
    }
    centroids
}

fn fit_tfidf_centroids(
    docs: &[(DomainClass, &str)],
    max_vocab: usize,
    engram_mode: EngramMode,
) -> Result<(BTreeMap<String, f64>, CentroidMap), RouterError> {
    if docs.is_empty() {
        return Err(RouterError::EmptyCorpus);
    }
    let (idf, tokenized) = build_idf_and_tf(docs, max_vocab, engram_mode);
    let centroids = build_class_centroids(&tokenized, &idf);
    Ok((idf, centroids))
}

fn score_prompt_against_centroids(
    prompt: &str,
    idf: &BTreeMap<String, f64>,
    centroids: &CentroidMap,
    engram_mode: EngramMode,
) -> Vec<(DomainClass, f64)> {
    let toks = tokenize_prompt_features(prompt, engram_mode);
    let mut tf: BTreeMap<String, usize> = BTreeMap::new();
    for t in toks {
        if idf.contains_key(&t) {
            *tf.entry(t).or_insert(0) += 1;
        }
    }

    if tf.is_empty() {
        return centroids.keys().map(|&c| (c, 0.0)).collect();
    }

    let mut vec_terms: Vec<(&String, f64)> = Vec::with_capacity(tf.len());
    let mut norm_sq = 0.0_f64;
    for (term, &cnt) in &tf {
        if let Some(&w_idf) = idf.get(term) {
            let val = (1.0 + (cnt as f64).ln()) * w_idf;
            norm_sq += val * val;
            vec_terms.push((term, val));
        }
    }
    let inv_n = 1.0 / norm_sq.max(1e-12).sqrt();

    let mut scores: Vec<(DomainClass, f64)> = Vec::with_capacity(centroids.len());
    for (&cls, cent) in centroids {
        let mut dot = 0.0_f64;
        for &(term, val) in &vec_terms {
            if let Some(&cw) = cent.get(term) {
                dot += (val * inv_n) * cw;
            }
        }
        scores.push((cls, dot));
    }

    scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    scores
}

fn canonical_sha256_without_seal(state: &RouterState) -> Result<String, RouterError> {
    let mut val = serde_json::to_value(state)?;
    if let Some(obj) = val.as_object_mut() {
        obj.remove("router_sha256");
    }
    let raw = serde_json::to_vec(&val)?;
    Ok(sha256_bytes(&raw))
}

fn canonical_sha256_of_json_object(val: &serde_json::Value) -> Result<String, RouterError> {
    let Some(obj) = val.as_object() else {
        return Err(RouterError::InvalidSchema {
            actual: "<non-object>".to_string(),
        });
    };
    let mut body = serde_json::Map::new();
    for (k, v) in obj {
        if k != "router_sha256" {
            body.insert(k.clone(), v.clone());
        }
    }
    let raw = serde_json::to_vec(&serde_json::Value::Object(body))?;
    Ok(sha256_bytes(&raw))
}

type GroupedDocs<'a> = (
    Vec<(DomainClass, &'a str)>,
    BTreeMap<DomainClass, Vec<(DomainClass, &'a str)>>,
);

struct CvEvaluation {
    eff_folds: usize,
    correct: usize,
    total: usize,
    accuracy: f64,
    by_slot: BTreeMap<DomainSlot, SlotCvStats>,
}

fn validate_fit_config(
    training_rows_len: usize,
    config: &RouterFitConfig,
) -> Result<(), RouterError> {
    if training_rows_len > MAX_CORPUS_DOCS {
        return Err(RouterError::CapacityExceeded {
            kind: "training_rows",
            limit: MAX_CORPUS_DOCS,
        });
    }
    if !(0.0..=1.0).contains(&config.min_cv_accuracy) || !config.min_cv_accuracy.is_finite() {
        return Err(RouterError::InvalidParam {
            message: format!(
                "min_cv_accuracy must be in [0, 1], got {}",
                config.min_cv_accuracy
            ),
        });
    }
    if config.n_folds < 2 {
        return Err(RouterError::InvalidParam {
            message: format!("n_folds must be >= 2, got {}", config.n_folds),
        });
    }
    if config.max_vocab == 0 {
        return Err(RouterError::InvalidParam {
            message: "max_vocab must be >= 1".to_string(),
        });
    }
    Ok(())
}

fn group_and_validate_dev_docs<'a>(
    training_rows: &'a [TrainingRow],
) -> Result<GroupedDocs<'a>, RouterError> {
    let mut docs: Vec<(DomainClass, &'a str)> = Vec::new();
    for row in training_rows {
        let dom_str = row.domain.trim();
        let prompt_str = row.prompt.trim();
        if prompt_str.is_empty() {
            continue;
        }
        if let Some(cls) = DomainClass::from_str_exact(dom_str) {
            docs.push((cls, prompt_str));
        }
    }
    if docs.is_empty() {
        return Err(RouterError::EmptyCorpus);
    }

    let mut by_class: BTreeMap<DomainClass, Vec<(DomainClass, &'a str)>> = BTreeMap::new();
    for &doc in &docs {
        by_class.entry(doc.0).or_default().push(doc);
    }

    let missing_classes: Vec<String> = DomainClass::ALL
        .iter()
        .filter(|cls| !by_class.contains_key(cls))
        .map(|cls| cls.as_str().to_string())
        .collect();
    if !missing_classes.is_empty() {
        let present = by_class.keys().map(|c| c.as_str().to_string()).collect();
        return Err(RouterError::MissingClasses {
            missing: missing_classes,
            present,
        });
    }

    let insufficient: Vec<(String, usize)> = DomainClass::ALL
        .iter()
        .filter_map(|cls| {
            let count = by_class.get(cls).map_or(0, Vec::len);
            (count < 2).then(|| (cls.as_str().to_string(), count))
        })
        .collect();
    if !insufficient.is_empty() {
        return Err(RouterError::TooFewDocsPerClass { insufficient });
    }

    Ok((docs, by_class))
}

fn run_stratified_cv(
    by_class: &BTreeMap<DomainClass, Vec<(DomainClass, &str)>>,
    config: &RouterFitConfig,
    engram_mode: EngramMode,
    split_pyfix_sys: bool,
) -> Result<CvEvaluation, RouterError> {
    let min_class_count = by_class.values().map(Vec::len).min().unwrap_or(0);
    let eff_folds = config.n_folds.min(min_class_count);

    let mut total = 0usize;
    let mut correct = 0usize;
    let mut by_slot: BTreeMap<DomainSlot, SlotCvStats> = BTreeMap::new();
    let active_slots: &[DomainSlot] = if split_pyfix_sys {
        &DomainSlot::SLOTS_4
    } else {
        &DomainSlot::SLOTS_3
    };
    for &slot in active_slots {
        by_slot.insert(slot, SlotCvStats::default());
    }

    for fold_idx in 0..eff_folds {
        let mut train_fold: Vec<(DomainClass, &str)> = Vec::new();
        let mut val_fold: Vec<(DomainClass, &str)> = Vec::new();
        for items in by_class.values() {
            for (i, &item) in items.iter().enumerate() {
                if i % eff_folds == fold_idx {
                    val_fold.push(item);
                } else {
                    train_fold.push(item);
                }
            }
        }
        let (f_idf, f_cent) = fit_tfidf_centroids(&train_fold, config.max_vocab, engram_mode)?;
        for &(true_cls, prompt) in &val_fold {
            let scores = score_prompt_against_centroids(prompt, &f_idf, &f_cent, engram_mode);
            let Some(&(pred_cls, _)) = scores.first() else {
                return Err(RouterError::EmptyCentroids);
            };
            let true_slot = true_cls.slot_with_split(split_pyfix_sys);
            total += 1;
            let entry = by_slot.entry(true_slot).or_default();
            entry.total += 1;
            if pred_cls.slot_with_split(split_pyfix_sys) == true_slot {
                correct += 1;
                entry.correct += 1;
            }
        }
    }

    let accuracy = (correct as f64) / (total.max(1) as f64);
    if accuracy < config.min_cv_accuracy {
        return Err(RouterError::CvBelowThreshold {
            folds: eff_folds,
            accuracy,
            min_accuracy: config.min_cv_accuracy,
        });
    }
    Ok(CvEvaluation {
        eff_folds,
        correct,
        total,
        accuracy,
        by_slot,
    })
}

/// Resolve and validate the active slot set dynamically from `state.class_to_slot`.
///
/// Accepts strictly either the 3-specialist set (`{Nssa, Triton, PyfixSys, B0Frozen}`)
/// or the 4-specialist set (`{Nssa, Triton, Pyfix, Sysmeta, B0Frozen}`).
fn required_slots_for_state(state: &RouterState) -> Result<BTreeSet<DomainSlot>, RouterError> {
    let slot_set: BTreeSet<DomainSlot> = state.class_to_slot.values().copied().collect();
    let slots_3: BTreeSet<DomainSlot> = DomainSlot::SLOTS_3.into_iter().collect();
    let slots_4: BTreeSet<DomainSlot> = DomainSlot::SLOTS_4.into_iter().collect();
    if slot_set != slots_3 && slot_set != slots_4 {
        let got: Vec<&str> = slot_set.iter().map(|s| s.as_str()).collect();
        return Err(RouterError::InvalidParam {
            message: format!(
                "class_to_slot values must equal 3-slot {{b0_frozen, nssa, pyfix_sys, triton}} or 4-slot {{b0_frozen, nssa, pyfix, sysmeta, triton}}, got {got:?}"
            ),
        });
    }
    Ok(slot_set)
}

/// Fit a prompt-only TF-IDF (+ optional SplitMix64 Engram) domain specialist router strictly on
/// DEV rows, verify leak-free stratified K-fold CV accuracy, and seal with `router_sha256`.
pub fn fit_domain_specialist_router(
    training_rows: &[TrainingRow],
    config: &RouterFitConfig,
) -> Result<RouterState, RouterError> {
    validate_fit_config(training_rows.len(), config)?;
    let split_pyfix_sys = config.candidate_adapters.is_4slot();
    if split_pyfix_sys != config.placebo_adapters.is_4slot() {
        return Err(RouterError::InvalidParam {
            message: "candidate_adapters and placebo_adapters must use the same 3-slot or 4-slot layout"
                .to_string(),
        });
    }
    let candidate_adapters = config
        .candidate_adapters
        .validate_and_expand(RouterRole::Candidate, &config.frozen_adapter)?;
    let placebo_adapters = config
        .placebo_adapters
        .validate_and_expand(RouterRole::Placebo, &config.frozen_adapter)?;

    let (docs, by_class) = group_and_validate_dev_docs(training_rows)?;
    let engram_mode = EngramMode::from_bool(config.include_engram_ngrams);
    let cv = run_stratified_cv(&by_class, config, engram_mode, split_pyfix_sys)?;
    let (idf, centroids) = fit_tfidf_centroids(&docs, config.max_vocab, engram_mode)?;

    let mut class_counts = BTreeMap::new();
    let mut class_to_slot = BTreeMap::new();
    for cls in DomainClass::ALL {
        let count = by_class.get(&cls).map_or(0, Vec::len);
        class_counts.insert(cls, count);
        class_to_slot.insert(cls, cls.slot_with_split(split_pyfix_sys));
    }

    let mut state = RouterState {
        schema: SCHEMA_ROUTER_STATE.to_string(),
        prompt_only: true,
        oracle_metadata_used: false,
        include_engram_ngrams: config.include_engram_ngrams,
        n_dev_docs: docs.len(),
        class_counts,
        class_to_slot,
        candidate_adapters,
        placebo_adapters,
        frozen_adapter: config.frozen_adapter.clone(),
        dev_cv_folds: cv.eff_folds,
        dev_cv_correct: cv.correct,
        dev_cv_total: cv.total,
        dev_cv_slot_accuracy: round6(cv.accuracy),
        dev_cv_by_slot: cv.by_slot,
        idf,
        centroids,
        router_sha256: String::new(),
        extra_fields: BTreeMap::new(),
    };
    state.router_sha256 = canonical_sha256_without_seal(&state)?;
    Ok(state)
}

/// Fail-closed verification of schema, SHA-256 seal, centroids, and required adapter maps
/// (accepting both 3-slot `PyfixSys` and 4-slot `Pyfix` + `Sysmeta` layouts).
pub fn verify_router_state(state: &RouterState) -> Result<(), RouterError> {
    if state.schema != SCHEMA_ROUTER_STATE {
        return Err(RouterError::InvalidSchema {
            actual: state.schema.clone(),
        });
    }
    if state.router_sha256.len() != 64
        || !state
            .router_sha256
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return Err(RouterError::MissingSha);
    }
    let actual = canonical_sha256_without_seal(state)?;
    if actual != state.router_sha256 {
        return Err(RouterError::ShaMismatch {
            expected: state.router_sha256.clone(),
            actual,
        });
    }
    let required_slots = required_slots_for_state(state)?;
    for slot in required_slots {
        let cand_ok = state
            .candidate_adapters
            .get(&slot)
            .is_some_and(|s| !s.trim().is_empty());
        if !cand_ok {
            return Err(RouterError::AdapterMissingInState {
                role: RouterRole::Candidate,
                slot,
            });
        }
        let plac_ok = state
            .placebo_adapters
            .get(&slot)
            .is_some_and(|s| !s.trim().is_empty());
        if !plac_ok {
            return Err(RouterError::AdapterMissingInState {
                role: RouterRole::Placebo,
                slot,
            });
        }
    }
    if state.centroids.is_empty() {
        return Err(RouterError::EmptyCentroids);
    }
    for cls in state.centroids.keys() {
        if !state.class_to_slot.contains_key(cls) {
            return Err(RouterError::UnknownClass {
                class_name: cls.as_str().to_string(),
            });
        }
    }
    Ok(())
}

/// Persist a verified [`RouterState`] to disk as pretty-printed canonical JSON.
pub fn save_router_state(path: &Path, state: &RouterState) -> Result<(), RouterError> {
    verify_router_state(state)?;
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|source| RouterError::Io {
            path: parent.display().to_string(),
            source,
        })?;
    }
    let val = serde_json::to_value(state)?;
    let mut rendered = serde_json::to_string_pretty(&val)?;
    rendered.push('\n');
    fs::write(path, rendered.as_bytes()).map_err(|source| RouterError::Io {
        path: path.display().to_string(),
        source,
    })?;
    Ok(())
}

/// Load and fail-closed verify a [`RouterState`] JSON artifact from disk.
///
/// Verifies both the raw JSON object SHA-256 digest (catching tampering even in unknown fields)
/// and the typed [`RouterState`] invariants.
pub fn load_router_state(path: &Path) -> Result<RouterState, RouterError> {
    if !path.is_file() {
        return Err(RouterError::FileMissing {
            path: path.display().to_string(),
        });
    }
    let raw = fs::read_to_string(path).map_err(|source| RouterError::Io {
        path: path.display().to_string(),
        source,
    })?;
    let val: serde_json::Value = serde_json::from_str(&raw)?;
    let claimed_schema = val
        .get("schema")
        .and_then(serde_json::Value::as_str)
        .unwrap_or_default();
    if claimed_schema != SCHEMA_ROUTER_STATE {
        return Err(RouterError::InvalidSchema {
            actual: claimed_schema.to_string(),
        });
    }
    let claimed_sha = val
        .get("router_sha256")
        .and_then(serde_json::Value::as_str)
        .unwrap_or_default();
    if claimed_sha.len() != 64
        || !claimed_sha
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return Err(RouterError::MissingSha);
    }
    let actual_raw_sha = canonical_sha256_of_json_object(&val)?;
    if actual_raw_sha != claimed_sha {
        return Err(RouterError::ShaMismatch {
            expected: claimed_sha.to_string(),
            actual: actual_raw_sha,
        });
    }
    let state: RouterState = serde_json::from_value(val)?;
    verify_router_state(&state)?;
    Ok(state)
}

/// Return sorted unique adapter IDs required for `role` (`Candidate` or `Placebo`).
pub fn required_adapters_for_role(
    state: &RouterState,
    role: RouterRole,
) -> Result<Vec<String>, RouterError> {
    verify_router_state(state)?;
    let required_slots = required_slots_for_state(state)?;
    let amap = match role {
        RouterRole::Candidate => &state.candidate_adapters,
        RouterRole::Placebo => &state.placebo_adapters,
    };
    let mut uniq = BTreeSet::new();
    for slot in required_slots {
        let Some(adapter) = amap.get(&slot).filter(|s| !s.trim().is_empty()) else {
            return Err(RouterError::AdapterMissingInState { role, slot });
        };
        uniq.insert(adapter.clone());
    }
    Ok(uniq.into_iter().collect())
}

/// Route a raw prompt string strictly from its text (zero oracle labels) for `role`.
pub fn route_prompt(
    state: &RouterState,
    prompt: &str,
    role: RouterRole,
) -> Result<RouteDecision, RouterError> {
    if state.centroids.is_empty() {
        return Err(RouterError::EmptyCentroids);
    }
    let _required_slots = required_slots_for_state(state)?;
    let amap = match role {
        RouterRole::Candidate => &state.candidate_adapters,
        RouterRole::Placebo => &state.placebo_adapters,
    };
    let scores = score_prompt_against_centroids(
        prompt,
        &state.idf,
        &state.centroids,
        EngramMode::from_bool(state.include_engram_ngrams),
    );
    let Some(&(best_cls, best_score)) = scores.first() else {
        return Err(RouterError::EmptyCentroids);
    };
    let second_score = scores.get(1).map_or(0.0, |&(_, s)| s);
    let Some(&slot) = state.class_to_slot.get(&best_cls) else {
        return Err(RouterError::UnknownClass {
            class_name: best_cls.as_str().to_string(),
        });
    };
    let Some(adapter) = amap.get(&slot).filter(|s| !s.trim().is_empty()) else {
        return Err(RouterError::AdapterMissingInState { role, slot });
    };
    Ok(RouteDecision {
        adapter_name: adapter.clone(),
        slot,
        centroid: best_cls,
        score: round6(best_score),
        margin: round6(best_score - second_score),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_dev_corpus() -> Vec<TrainingRow> {
        let mut rows = Vec::new();
        for i in 0..10 {
            rows.push(TrainingRow::new(
                "latest_noble_nssa_kernels",
                format!(
                    "Task ID: arena_dw1_nssa_{i:03}\nDomain: latest_noble_nssa_kernels\n\
                     Write a Noble NSSA kernel function using ```nssa\n/// @kernel\n\
                     fn reduce_{i}(buf.u8 %io, buf.i64 %out) -> i64 {{\n\
                     %acc = i64.add %x, %y\n%res = i64.mul %acc, %z\nret %res\n}}```"
                ),
            ));
            rows.push(TrainingRow::new(
                "triton_blackwell_kernels",
                format!(
                    "Task ID: arena_dw1_triton_{i:03}\nDomain: triton_blackwell_kernels\n\
                     Implement a Blackwell Triton GPU kernel in ```python\n@triton.jit\n\
                     def matmul_kernel_{i}(a_ptr, b_ptr, c_ptr, BLOCK_M: tl.constexpr):\n\
                     pid = tl.program_id(0)\noffs = tl.arange(0, BLOCK_M)\n\
                     x = tl.load(a_ptr + offs)\ntl.store(c_ptr + offs, tl.dot(x, x))\n\
                     out = torch.empty_like(x)\n```"
                ),
            ));
            rows.push(TrainingRow::new(
                "multifile_python_bugfix",
                format!(
                    "Task ID: arena_dw1_pyfix_{i:03}\nDomain: multifile_python_bugfix\n\
                     Fix the failing pytest suite across repository modules pkg/parser_{i}.py and pkg/validator.py.\n\
                     ```python\ndef parse_manifest(payload: dict) -> list[str]:\n\
                     raise ValueError('regression in traceback fixture')\n```\n\
                     Ensure unit tests and type annotations pass cleanly."
                ),
            ));
            rows.push(TrainingRow::new(
                "systems_and_meta_policy",
                format!(
                    "Task ID: arena_dw1_sys_{i:03}\nDomain: systems_and_meta_policy\n\
                     Design a lock-free deterministic scheduler and systemd cgroup memory quota policy\n\
                     for distributed epoch checkpointing, WAL fsync durability, and quorum consensus round {i}.\n\
                     Analyze tail latency, backpressure invariants, and failover recovery steps."
                ),
            ));
            rows.push(TrainingRow::new(
                "v58_dev_noble_replay",
                format!(
                    "Task ID: noble_dw1_v58_{i:03}\nDomain: v58_dev_noble_replay\n\
                     Implement safe Rust ownership and Noble frontend syntax with ```rust\n\
                     pub struct RingBuffer_{i}<const N: usize> {{ head: usize, tail: usize }}\n\
                     impl<const N: usize> RingBuffer_{i}<N> {{ pub fn push(&mut self, item: u32) -> Option<u32> {{ None }} }}\n```"
                ),
            ));
            rows.push(TrainingRow::new(
                "oof_36_chat_replay",
                format!(
                    "Explain briefly in two sentences how photosynthesis converts sunlight {i} into glucose."
                ),
            ));
        }
        rows
    }

    fn default_fit_config(include_engram_ngrams: bool) -> RouterFitConfig {
        let mut cfg = RouterFitConfig::new(
            SpecialistAdapters::new("B1_nssa", "B1_triton", "B1_pyfix_sys"),
            SpecialistAdapters::new(
                "placebo_B1_nssa",
                "placebo_B1_triton",
                "placebo_B1_pyfix_sys",
            ),
        );
        cfg.include_engram_ngrams = include_engram_ngrams;
        cfg
    }

    #[test]
    fn header_stripping_removes_metadata_and_pool_ids() {
        let prompt = "Task ID: arena_vw2_nssa_001\n\
                      Domain: latest_noble_nssa_kernels\n\
                      fn foo(buf.u8 %io) -> i64 { %a = i64.add %x, %y }";
        let toks = tokenize_prompt_features(prompt, EngramMode::Disabled);
        assert!(!toks.iter().any(|t| t == "latest_noble_nssa_kernels"));
        assert!(!toks.iter().any(|t| t == "domain"));
        assert!(!toks.iter().any(|t| t.starts_with("arena_vw2_")));
        assert!(toks.iter().any(|t| t == "buf.u8"));
        assert!(toks.iter().any(|t| t == "i64.add"));
        assert!(toks.iter().any(|t| t == "__len_short__"));
    }

    #[test]
    fn blake2b_64_matches_rfc7693_python_reference() {
        // Verified against `b2sum -l 64` (identical to hashlib.blake2b(s, digest_size=8)):
        //   ""      -> e4a6a0577479b2b4 -> le u64 = 0xb4b2_7974_57a0_a6e4
        //   "abc"   -> d8bb14d833d59559 -> le u64 = 0x5995_d533_d814_bbd8
        //   "buf.u8"-> 43b5b98c8dbf4d9a -> le u64 = 0x9a4d_bf8d_8cb9_b543
        assert_eq!(blake2b_64_le(b""), 0xb4b2_7974_57a0_a6e4);
        assert_eq!(blake2b_64_le(b"abc"), 0x5995_d533_d814_bbd8);
        assert_eq!(blake2b_64_le(b"buf.u8"), 0x9a4d_bf8d_8cb9_b543);
        // Verify deterministic splitmix64_ngram_hashes formatting
        let toks = vec![
            "buf.u8".to_string(),
            "i64.add".to_string(),
            "ret".to_string(),
        ];
        let ngrams = splitmix64_ngram_hashes(&toks, 3, 4096);
        assert_eq!(ngrams.len(), 3); // 2 bigrams + 1 trigram
        assert!(ngrams[0].starts_with("__eng2_"));
        assert!(ngrams[1].starts_with("__eng2_"));
        assert!(ngrams[2].starts_with("__eng3_"));
    }

    #[test]
    fn missing_any_of_six_classes_fails_closed() {
        let rows: Vec<TrainingRow> = synthetic_dev_corpus()
            .into_iter()
            .filter(|r| r.domain != "v58_dev_noble_replay")
            .collect();
        let err = fit_domain_specialist_router(&rows, &default_fit_config(false))
            .expect_err("omitting a required DEV class must fail closed");
        assert_eq!(err.code(), "E_ROUTER_MISSING_CLASSES");
        match err {
            RouterError::MissingClasses { missing, .. } => {
                assert_eq!(missing, vec!["v58_dev_noble_replay".to_string()]);
            }
            other => panic!("unexpected error variant: {other:?}"),
        }
    }

    #[test]
    fn single_document_class_fails_closed_for_stratified_cv() {
        let mut rows: Vec<TrainingRow> = Vec::new();
        for cls in DomainClass::ALL {
            rows.push(TrainingRow::new(
                cls.as_str(),
                format!("unique token for {}", cls.as_str()),
            ));
            if cls != DomainClass::LatestNobleNssaKernels {
                rows.push(TrainingRow::new(
                    cls.as_str(),
                    format!("second unique token for {}", cls.as_str()),
                ));
            }
        }
        let err = fit_domain_specialist_router(&rows, &default_fit_config(false))
            .expect_err("class with < 2 docs must fail closed");
        assert_eq!(err.code(), "E_ROUTER_TOO_FEW_DOCS_PER_CLASS");
        match err {
            RouterError::TooFewDocsPerClass { insufficient } => {
                assert_eq!(
                    insufficient,
                    vec![("latest_noble_nssa_kernels".to_string(), 1)]
                );
            }
            other => panic!("unexpected error variant: {other:?}"),
        }
    }

    #[test]
    fn low_cv_accuracy_fails_closed() {
        let mut rows = Vec::new();
        // Identical prompts across all 6 classes -> impossible to separate -> CV ~ 1/4 < 0.98
        for cls in DomainClass::ALL {
            for _ in 0..6 {
                rows.push(TrainingRow::new(
                    cls.as_str(),
                    "completely identical ambiguous prompt text with zero domain cues",
                ));
            }
        }
        let err = fit_domain_specialist_router(&rows, &default_fit_config(false))
            .expect_err("unseparable corpus must fail CV gate");
        assert_eq!(err.code(), "E_ROUTER_CV_TOO_LOW");
    }

    #[test]
    fn sha_seal_roundtrip_and_tamper_detection() {
        let rows = synthetic_dev_corpus();
        let state = fit_domain_specialist_router(&rows, &default_fit_config(false)).unwrap();
        assert_eq!(state.schema, SCHEMA_ROUTER_STATE);
        assert_eq!(state.router_sha256.len(), 64);
        assert!(verify_router_state(&state).is_ok());

        let tmp_dir = std::env::temp_dir().join(format!(
            "rsi_tools_domain_router_test_{}",
            std::process::id()
        ));
        let path = tmp_dir.join("router_state.json");
        save_router_state(&path, &state).unwrap();
        let loaded = load_router_state(&path).unwrap();
        assert_eq!(loaded.router_sha256, state.router_sha256);

        // In-memory tamper check
        let mut tampered = loaded.clone();
        tampered.frozen_adapter = "TAMPERED".to_string();
        let err_mem = verify_router_state(&tampered).expect_err("tampered state must fail");
        assert_eq!(err_mem.code(), "E_ROUTER_SHA_MISMATCH");

        // On-disk tamper check
        let bad_path = tmp_dir.join("bad_router_state.json");
        let bad_json = serde_json::to_string_pretty(&tampered).unwrap();
        fs::write(&bad_path, bad_json).unwrap();
        let err_disk = load_router_state(&bad_path).expect_err("tampered file must fail");
        assert_eq!(err_disk.code(), "E_ROUTER_SHA_MISMATCH");

        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn routing_accuracy_100_percent_with_and_without_engrams_and_symmetric_roles() {
        let dev_rows = synthetic_dev_corpus();
        let unseen_prompts: Vec<(DomainSlot, &str)> = vec![
            (
                DomainSlot::Nssa,
                "Task ID: arena_vw2_nssa_999\nDomain: latest_noble_nssa_kernels\n\
                 Write ```nssa\n/// @kernel\nfn sum_vec(buf.u8 %src, buf.i64 %dst) -> i64 { %r = i64.add %a, %b ret %r }```",
            ),
            (
                DomainSlot::Triton,
                "Task ID: arena_vw2_triton_999\nDomain: triton_blackwell_kernels\n\
                 Write ```python\n@triton.jit\ndef fused_op(x_ptr, y_ptr, BLOCK: tl.constexpr):\n\
                 pid = tl.program_id(0)\nval = tl.load(x_ptr + tl.arange(0, BLOCK))\ntl.store(y_ptr, tl.dot(val, val))\n\
                 z = torch.zeros_like(val)\n```",
            ),
            (
                DomainSlot::PyfixSys,
                "Fix the failing pytest unit tests in pkg/loader.py where ValueError traceback breaks manifest parsing.",
            ),
            (
                DomainSlot::PyfixSys,
                "Design a lock-free deterministic scheduler and systemd cgroup memory quota policy with WAL fsync durability and quorum consensus.",
            ),
            (
                DomainSlot::B0Frozen,
                "Implement safe Rust ownership with ```rust\npub struct RingBuffer<const N: usize> { head: usize }\nimpl<const N: usize> RingBuffer<N> { pub fn push(&mut self, item: u32) -> Option<u32> { None } }\n```",
            ),
            (
                DomainSlot::B0Frozen,
                "Explain briefly in two sentences how photosynthesis converts sunlight into glucose.",
            ),
        ];

        for include_engrams in [false, true] {
            let state =
                fit_domain_specialist_router(&dev_rows, &default_fit_config(include_engrams))
                    .unwrap();
            assert_eq!(state.include_engram_ngrams, include_engrams);
            assert!((state.dev_cv_slot_accuracy - 1.0).abs() < 1e-9);

            let cand_req = required_adapters_for_role(&state, RouterRole::Candidate).unwrap();
            assert_eq!(
                cand_req,
                vec!["B0_v58_blend", "B1_nssa", "B1_pyfix_sys", "B1_triton"]
            );
            let plac_req = required_adapters_for_role(&state, RouterRole::Placebo).unwrap();
            assert_eq!(
                plac_req,
                vec![
                    "B0_v58_blend",
                    "placebo_B1_nssa",
                    "placebo_B1_pyfix_sys",
                    "placebo_B1_triton",
                ]
            );

            for &(expected_slot, prompt) in &unseen_prompts {
                let dc = route_prompt(&state, prompt, RouterRole::Candidate).unwrap();
                let dp = route_prompt(&state, prompt, RouterRole::Placebo).unwrap();
                assert_eq!(dc.slot, expected_slot);
                assert_eq!(dp.slot, expected_slot);
                assert_eq!(dc.centroid, dp.centroid);
                assert!((dc.score - dp.score).abs() < 1e-12);
                match expected_slot {
                    DomainSlot::Nssa => {
                        assert_eq!(dc.adapter_name, "B1_nssa");
                        assert_eq!(dp.adapter_name, "placebo_B1_nssa");
                    }
                    DomainSlot::Triton => {
                        assert_eq!(dc.adapter_name, "B1_triton");
                        assert_eq!(dp.adapter_name, "placebo_B1_triton");
                    }
                    DomainSlot::PyfixSys => {
                        assert_eq!(dc.adapter_name, "B1_pyfix_sys");
                        assert_eq!(dp.adapter_name, "placebo_B1_pyfix_sys");
                    }
                    DomainSlot::Pyfix | DomainSlot::Sysmeta => {
                        panic!("unexpected 4-slot variant in 3-slot test: {expected_slot:?}");
                    }
                    DomainSlot::B0Frozen => {
                        assert_eq!(dc.adapter_name, "B0_v58_blend");
                        assert_eq!(dp.adapter_name, "B0_v58_blend");
                    }
                }
            }
        }
    }

    #[test]
    fn four_slot_router_state_verifies_roundtrips_and_routes_distinct_pyfix_and_sysmeta() {
        let dev_rows = synthetic_dev_corpus();
        let mut cfg = RouterFitConfig::new(
            SpecialistAdapters::new_4slot("B2c_nssa", "B2c_triton", "B2c_pyfix", "B2c_sysmeta"),
            SpecialistAdapters::new_4slot(
                "placebo_B2c_nssa",
                "placebo_B2c_triton",
                "placebo_B2c_pyfix",
                "placebo_B2c_sysmeta",
            ),
        );
        cfg.include_engram_ngrams = true;

        let mut state = fit_domain_specialist_router(&dev_rows, &cfg)
            .expect("4-slot fit must pass stratified CV");
        // Verify forward-compatible metadata fields survive disk round-trip & SHA seal.
        state
            .extra_fields
            .insert("split_pyfix_sys".to_string(), serde_json::Value::Bool(true));
        state.router_sha256 = canonical_sha256_without_seal(&state).unwrap();
        assert!(verify_router_state(&state).is_ok());
        assert!((state.dev_cv_slot_accuracy - 1.0).abs() < 1e-9);

        let tmp_dir = std::env::temp_dir().join(format!(
            "rsi_tools_domain_router_4slot_test_{}",
            std::process::id()
        ));
        let path = tmp_dir.join("router_state.json");
        save_router_state(&path, &state).unwrap();
        let loaded = load_router_state(&path).unwrap();
        assert_eq!(loaded.router_sha256, state.router_sha256);

        let cand_req = required_adapters_for_role(&loaded, RouterRole::Candidate).unwrap();
        assert_eq!(
            cand_req,
            vec![
                "B0_v58_blend",
                "B2c_nssa",
                "B2c_pyfix",
                "B2c_sysmeta",
                "B2c_triton",
            ]
        );
        let plac_req = required_adapters_for_role(&loaded, RouterRole::Placebo).unwrap();
        assert_eq!(
            plac_req,
            vec![
                "B0_v58_blend",
                "placebo_B2c_nssa",
                "placebo_B2c_pyfix",
                "placebo_B2c_sysmeta",
                "placebo_B2c_triton",
            ]
        );

        let cases: Vec<(DomainSlot, &str, &str, &str)> = vec![
            (
                DomainSlot::Pyfix,
                "B2c_pyfix",
                "placebo_B2c_pyfix",
                "Fix the failing pytest unit tests in pkg/loader.py where ValueError traceback breaks manifest parsing.",
            ),
            (
                DomainSlot::Sysmeta,
                "B2c_sysmeta",
                "placebo_B2c_sysmeta",
                "Design a lock-free deterministic scheduler and systemd cgroup memory quota policy with WAL fsync durability and quorum consensus.",
            ),
            (
                DomainSlot::Nssa,
                "B2c_nssa",
                "placebo_B2c_nssa",
                "Task ID: arena_vw5_nssa_001\nDomain: latest_noble_nssa_kernels\n\
                 Write ```nssa\n/// @kernel\nfn sum_vec(buf.u8 %src, buf.i64 %dst) -> i64 { %r = i64.add %a, %b ret %r }```",
            ),
            (
                DomainSlot::Triton,
                "B2c_triton",
                "placebo_B2c_triton",
                "Task ID: arena_vw5_triton_001\nDomain: triton_blackwell_kernels\n\
                 Write ```python\n@triton.jit\ndef fused_op(x_ptr, y_ptr, BLOCK: tl.constexpr):\n\
                 pid = tl.program_id(0)\nval = tl.load(x_ptr + tl.arange(0, BLOCK))\ntl.store(y_ptr, tl.dot(val, val))\n\
                 z = torch.zeros_like(val)\n```",
            ),
            (
                DomainSlot::B0Frozen,
                "B0_v58_blend",
                "B0_v58_blend",
                "Implement safe Rust ownership with ```rust\npub struct RingBuffer<const N: usize> { head: usize }\nimpl<const N: usize> RingBuffer<N> { pub fn push(&mut self, item: u32) -> Option<u32> { None } }\n```",
            ),
            (
                DomainSlot::B0Frozen,
                "B0_v58_blend",
                "B0_v58_blend",
                "Explain briefly in two sentences how photosynthesis converts sunlight into glucose.",
            ),
        ];

        for (expected_slot, expected_cand, expected_placebo, prompt) in cases {
            let dc = route_prompt(&loaded, prompt, RouterRole::Candidate).unwrap();
            let dp = route_prompt(&loaded, prompt, RouterRole::Placebo).unwrap();
            assert_eq!(dc.slot, expected_slot);
            assert_eq!(dp.slot, expected_slot);
            assert_eq!(dc.adapter_name, expected_cand);
            assert_eq!(dp.adapter_name, expected_placebo);
        }

        // Fail-closed: missing `sysmeta` adapter in a 4-slot state must fail with E_ROUTER_ADAPTER_MISSING.
        let mut missing_sysmeta = loaded.clone();
        missing_sysmeta.candidate_adapters.remove(&DomainSlot::Sysmeta);
        missing_sysmeta.router_sha256 = canonical_sha256_without_seal(&missing_sysmeta).unwrap();
        let err_missing = verify_router_state(&missing_sysmeta)
            .expect_err("missing sysmeta adapter in 4-slot state must fail closed");
        assert_eq!(err_missing.code(), "E_ROUTER_ADAPTER_MISSING");

        // Fail-closed: mixed 3-slot/4-slot `class_to_slot` (PyfixSys + Sysmeta) must fail closed.
        let mut mixed = loaded;
        mixed
            .class_to_slot
            .insert(DomainClass::MultifilePythonBugfix, DomainSlot::PyfixSys);
        mixed.router_sha256 = canonical_sha256_without_seal(&mixed).unwrap();
        let err_mixed = verify_router_state(&mixed)
            .expect_err("mixed 3-slot/4-slot class_to_slot must fail closed");
        assert_eq!(err_mixed.code(), "E_ROUTER_INVALID_PARAM");

        let _ = fs::remove_dir_all(&tmp_dir);
    }
}

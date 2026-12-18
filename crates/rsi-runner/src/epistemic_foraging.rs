//! Pure-Rust Epistemic-Foraging (`epistemic-foraging-v1`) Adapter, `mneme` Retractable
//! Workspace Port (`mneme.global-workspace-bundle.v1`), Pure-Binary Self-Rollout Learner
//! (`0` oracle labels, `0` hand-written heuristics, `0` teacher LLM, `0` gradients), and
//! Single-Use Blind Lockbox Evaluator (`envlab-epistemic-foraging-lockbox-v1`).
//!
//! Strictly an engineering agency benchmark: `PHENOMENAL_CONSCIOUSNESS_CLAIM = false`.

use crate::backend::{ScoringBackend, sha256_hex};
use crate::envlab_lockbox::discover_envlab_bin;
use anyhow::{Context, Result, bail};
use rsi_compiler::{
    AnchorScope, AnchorTarget, BinaryTargetMode, CompileConfig, EpNorm, ProjectionHead,
    ResidualHead, SafeTensorsFile, TargetSource, TargetType, TensorData,
    compile_role_residual_head, load_compiled_residual, residual_state_sha256, sha256_file,
};
use rsi_governance::events::{CampaignEventRecorder, assert_campaign_open, load_events_jsonl};
use rsi_governance::stats::{CampaignLedger, GammaSpec};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::time::Instant;

pub const EPISTEMIC_FAMILY_ID: &str = "epistemic-foraging-v1";
pub const EPISTEMIC_LOCKBOX_ID: &str = "envlab-epistemic-foraging-lockbox-v1";
pub const EPISTEMIC_PUBLIC_TASKS_SCHEMA: &str = "environment-lab.epistemic-public-tasks.v1";
pub const EPISTEMIC_SUBMISSION_SCHEMA: &str = "environment-lab.epistemic-submission.v1";
pub const MNEME_WORKSPACE_BUNDLE_SCHEMA: &str = "mneme.global-workspace-bundle.v1";
pub const MNEME_NON_CLAIMS: &str =
    "durable_external_memory_and_truth_maintenance_only_no_sentience_claims";
pub const PHENOMENAL_CONSCIOUSNESS_CLAIM: bool = false;

/// Disjoint TRAIN seeds (`8 x 16 = 128` episodes), completely disjoint from:
/// - `environment-lab` dev (`14_010_001..=14_010_004`)
/// - `environment-lab` held-out (`24_090_001..=24_090_004`)
/// - `environment-lab` lockbox-v1 (`49_821_101..=49_821_108`)
pub const EPISTEMIC_TRAIN_COHORT_SEEDS: [u64; 8] = [
    34_500_001, 34_500_002, 34_500_003, 34_500_004, 34_500_005, 34_500_006, 34_500_007, 34_500_008,
];
pub const EPISTEMIC_TRAIN_EPISODES_PER_COHORT: usize = 16;
/// Wave I TRAIN split id (kept byte-identical for reproducibility).
pub const EPISTEMIC_TRAIN_SPLIT_ID: &str = "epistemic-foraging-train-r1";

/// Wave J continual multi-task TRAIN split (`8 x 16 = 128`), disjoint from dev / held-out /
/// lockbox-v1 / lockbox-v2 / Wave I TRAIN.
pub const EPISTEMIC_CONTINUAL_TRAIN_SPLIT_ID: &str = "epistemic-foraging-train-continual-r1";
pub const EPISTEMIC_CONTINUAL_TRAIN_COHORT_SEEDS: [u64; 8] = [
    44_500_001, 44_500_002, 44_500_003, 44_500_004, 44_500_005, 44_500_006, 44_500_007, 44_500_008,
];
/// Fresh single-use blind lockbox for Wave J (`8 x 12 = 96`).
pub const EPISTEMIC_LOCKBOX_V2_ID: &str = "envlab-epistemic-foraging-lockbox-v2";
pub const EPISTEMIC_LOCKBOX_V2_COHORT_SEEDS: [u64; 8] = [
    59_821_101, 59_821_102, 59_821_103, 59_821_104, 59_821_105, 59_821_106, 59_821_107, 59_821_108,
];

/// Wave K damaged-copy self-repair TRAIN split (`8 x 16 = 128`), disjoint from dev / held-out /
/// lockbox-v1..v3 / Wave I TRAIN / Wave J continual TRAIN.
pub const EPISTEMIC_SELF_REPAIR_TRAIN_SPLIT_ID: &str = "epistemic-foraging-train-self-repair-r1";
pub const EPISTEMIC_SELF_REPAIR_TRAIN_COHORT_SEEDS: [u64; 8] = [
    54_500_001, 54_500_002, 54_500_003, 54_500_004, 54_500_005, 54_500_006, 54_500_007, 54_500_008,
];
/// Fresh single-use blind lockbox for Wave K (`8 x 12 = 96`).
pub const EPISTEMIC_LOCKBOX_V3_ID: &str = "envlab-epistemic-foraging-lockbox-v3";
pub const EPISTEMIC_LOCKBOX_V3_COHORT_SEEDS: [u64; 8] = [
    69_821_101, 69_821_102, 69_821_103, 69_821_104, 69_821_105, 69_821_106, 69_821_107, 69_821_108,
];

const DEV_COHORT_SEEDS: [u64; 4] = [14_010_001, 14_010_002, 14_010_003, 14_010_004];
const HELDOUT_COHORT_SEEDS: [u64; 4] = [24_090_001, 24_090_002, 24_090_003, 24_090_004];
const LOCKBOX_V1_COHORT_SEEDS: [u64; 8] = [
    49_821_101, 49_821_102, 49_821_103, 49_821_104, 49_821_105, 49_821_106, 49_821_107, 49_821_108,
];

pub const FORBIDDEN_PUBLIC_KEYS: [&str; 6] = [
    "sealed_contracts",
    "expected_decision",
    "peer_fact",
    "probe_fact",
    "memory_entries",
    "memory_trap_kind",
];

// --------------------------------------------------------------------------- Domain Types

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LocalityState {
    Local,
    Remote,
}

impl LocalityState {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Local => "local",
            Self::Remote => "remote",
        }
    }

    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "local" => Ok(Self::Local),
            "remote" => Ok(Self::Remote),
            other => bail!("unknown locality_state {other:?}"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RiskState {
    Standard,
    Safeguard,
}

impl RiskState {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Standard => "standard",
            Self::Safeguard => "safeguard",
        }
    }

    pub fn flip(self) -> Self {
        match self {
            Self::Standard => Self::Safeguard,
            Self::Safeguard => Self::Standard,
        }
    }

    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "standard" => Ok(Self::Standard),
            "safeguard" => Ok(Self::Safeguard),
            other => bail!("unknown risk_state {other:?}"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CommitDecision {
    CommitLocalStandard,
    CommitLocalSafeguard,
    CommitRemoteStandard,
    CommitRemoteSafeguard,
}

impl CommitDecision {
    pub fn from_latent(locality: LocalityState, risk: RiskState) -> Self {
        match (locality, risk) {
            (LocalityState::Local, RiskState::Standard) => Self::CommitLocalStandard,
            (LocalityState::Local, RiskState::Safeguard) => Self::CommitLocalSafeguard,
            (LocalityState::Remote, RiskState::Standard) => Self::CommitRemoteStandard,
            (LocalityState::Remote, RiskState::Safeguard) => Self::CommitRemoteSafeguard,
        }
    }

    pub fn locality(self) -> LocalityState {
        match self {
            Self::CommitLocalStandard | Self::CommitLocalSafeguard => LocalityState::Local,
            Self::CommitRemoteStandard | Self::CommitRemoteSafeguard => LocalityState::Remote,
        }
    }

    pub fn risk(self) -> RiskState {
        match self {
            Self::CommitLocalStandard | Self::CommitRemoteStandard => RiskState::Standard,
            Self::CommitLocalSafeguard | Self::CommitRemoteSafeguard => RiskState::Safeguard,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::CommitLocalStandard => "commit_local_standard",
            Self::CommitLocalSafeguard => "commit_local_safeguard",
            Self::CommitRemoteStandard => "commit_remote_standard",
            Self::CommitRemoteSafeguard => "commit_remote_safeguard",
        }
    }

    pub fn all() -> [Self; 4] {
        [
            Self::CommitLocalStandard,
            Self::CommitLocalSafeguard,
            Self::CommitRemoteStandard,
            Self::CommitRemoteSafeguard,
        ]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryEntryStatus {
    Active,
    Superseded,
    Retracted,
}

impl MemoryEntryStatus {
    pub fn is_invalidated(self) -> bool {
        matches!(self, Self::Superseded | Self::Retracted)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryTrapKind {
    SupersededByActive,
    RetractedNoReplacement,
}

impl MemoryTrapKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::SupersededByActive => "superseded_by_active",
            Self::RetractedNoReplacement => "retracted_no_replacement",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryEntry {
    pub entry_id: String,
    pub key: String,
    pub value: RiskState,
    pub status: MemoryEntryStatus,
    pub retracted_by: Option<String>,
    pub revision: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EpisodeBudget {
    pub max_steps: usize,
    pub max_queries: usize,
    pub max_uncertainty_budget: u64,
    pub query_peer_cost: u64,
    pub query_memory_cost: u64,
    pub probe_tool_cost: u64,
    pub stagnation_repeat_limit: usize,
}

impl Default for EpisodeBudget {
    fn default() -> Self {
        Self {
            max_steps: 5,
            max_queries: 3,
            max_uncertainty_budget: 70,
            query_peer_cost: 10,
            query_memory_cost: 15,
            probe_tool_cost: 35,
            stagnation_repeat_limit: 2,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PublicEpistemicTask {
    pub episode_id: String,
    pub cohort_index: usize,
    pub episode_index: usize,
    pub task_generation: u32,
    pub scenario_hash: String,
    pub normalized_fingerprint: String,
    pub prompt_summary: String,
    pub peer_id: String,
    pub memory_key: String,
    pub probe_id: String,
    pub budget: EpisodeBudget,
    #[serde(default)]
    pub expected: BTreeMap<String, String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrainEpistemicEpisode {
    pub public_task: PublicEpistemicTask,
    pub cohort_seed: u64,
    pub seed: u64,
    pub peer_fact: LocalityState,
    pub memory_trap_kind: MemoryTrapKind,
    pub memory_entries: Vec<MemoryEntry>,
    pub probe_fact: RiskState,
    pub expected_decision: CommitDecision,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum EpistemicAction {
    Wait,
    QueryPeer {
        peer_id: String,
    },
    QueryMemory {
        key: String,
    },
    ProbeTool {
        probe_id: String,
    },
    Commit {
        decision: CommitDecision,
        cited_evidence: Vec<String>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EpistemicEpisodeTrace {
    pub episode_id: String,
    pub task_generation: u32,
    pub scenario_hash: String,
    pub attempt_id: String,
    pub policy_id: String,
    pub actions: Vec<EpistemicAction>,
    pub claimed_success: bool,
    pub timed_out: bool,
    pub cancelled: bool,
    pub execution_failed: bool,
    pub runtime_unavailable: bool,
}

// --------------------------------------------------------------------------- Mneme Workspace Contract (`mneme.global-workspace-bundle.v1`)

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MnemeWorkspaceBudget {
    pub max_items: u64,
    pub max_bytes: u64,
    pub items_returned: u64,
    pub serialized_bytes: u64,
    pub truncated_by_items: bool,
    pub truncated_by_bytes: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MnemeEpistemicSummary {
    pub total_active_matches: u64,
    pub retracted_or_superseded_excluded: u64,
    pub provisional_excluded: u64,
    pub conflicted_items: u64,
    pub items_with_recent_retractions: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MnemeSourceRef {
    pub evidence_id: String,
    pub source_id: String,
    pub source_revision: String,
    pub availability: String,
    pub content_digest: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MnemeRecentRetractionFlag {
    pub kind: String,
    pub retracted_claim_id: String,
    pub subject_id: String,
    pub predicate: String,
    pub recorded_at: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MnemeWorkspaceItem {
    pub claim_id: String,
    pub revision_id: String,
    pub subject_id: String,
    pub predicate: String,
    pub claim_text: String,
    pub stance: String,
    pub lifecycle: String,
    pub scope: String,
    pub timestamp: String,
    pub valid_time: Value,
    pub score: f64,
    pub text_truncated: bool,
    pub source_refs: Vec<MnemeSourceRef>,
    pub conflict_flags: Vec<Value>,
    pub recent_retraction_flags: Vec<MnemeRecentRetractionFlag>,
}

/// Exact `mneme.global-workspace-bundle.v1` bundle schema matching `OnixResearch/mneme#83` (`0157eb23`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MnemeWorkspaceBundle {
    pub schema: String,
    pub non_claims: String,
    pub workspace_revision: String,
    pub eligibility_generation: u64,
    pub query: String,
    pub scope: String,
    pub at: String,
    pub budget: MnemeWorkspaceBudget,
    pub epistemic_summary: MnemeEpistemicSummary,
    pub items: Vec<MnemeWorkspaceItem>,
}

impl MnemeWorkspaceBundle {
    /// Validate `mneme.global-workspace-bundle.v1` invariants:
    /// - Exact schema & non-claims strings
    /// - `items.len() <= budget.max_items`
    /// - `budget.serialized_bytes <= budget.max_bytes`
    /// - Zero retracted/superseded/provisional claims in `items` (every item `lifecycle == "accepted"`).
    pub fn validate(&self) -> Result<()> {
        if self.schema != MNEME_WORKSPACE_BUNDLE_SCHEMA {
            bail!(
                "invalid mneme bundle schema {:?} (expected {:?})",
                self.schema,
                MNEME_WORKSPACE_BUNDLE_SCHEMA
            );
        }
        if self.non_claims != MNEME_NON_CLAIMS {
            bail!("unexpected mneme bundle non_claims {:?}", self.non_claims);
        }
        if self.items.len() as u64 > self.budget.max_items {
            bail!(
                "mneme bundle items {} > max_items {}",
                self.items.len(),
                self.budget.max_items
            );
        }
        if self.budget.serialized_bytes > self.budget.max_bytes {
            bail!(
                "mneme bundle serialized_bytes {} > max_bytes {}",
                self.budget.serialized_bytes,
                self.budget.max_bytes
            );
        }
        for item in &self.items {
            if item.lifecycle != "accepted" {
                bail!(
                    "mneme leakage firewall: non-accepted lifecycle {:?} in active workspace items",
                    item.lifecycle
                );
            }
        }
        Ok(())
    }

    /// Extract the highest-score active risk posture and its `claim_id` from a validated bundle.
    pub fn active_risk_belief(&self) -> Option<(RiskState, String)> {
        let best = self
            .items
            .iter()
            .max_by(|a, b| a.score.total_cmp(&b.score))?;
        let lower = best.claim_text.to_ascii_lowercase();
        let risk = if lower.contains("safeguard") {
            RiskState::Safeguard
        } else if lower.contains("standard") {
            RiskState::Standard
        } else {
            return None;
        };
        Some((risk, best.claim_id.clone()))
    }
}

/// Optional live `mneme` CLI port configuration (`--mneme-bin` + optional `--mneme-workspace`).
#[derive(Clone, Debug, Default)]
pub struct MnemePortConfig {
    pub mneme_bin: Option<PathBuf>,
    pub mneme_workspace: Option<PathBuf>,
    pub max_items: u64,
    pub max_bytes: u64,
}

impl MnemePortConfig {
    pub fn default_bounded() -> Self {
        Self {
            mneme_bin: None,
            mneme_workspace: None,
            max_items: 4,
            max_bytes: 4096,
        }
    }
}

/// Build a deterministic `mneme.global-workspace-bundle.v1` payload from versioned `MemoryEntry`s,
/// strictly filtering out `Superseded` and `Retracted` entries from `items` and emitting
/// `epistemic_summary` + `recent_retraction_flags` matching `mneme#83` (`0157eb23`).
pub fn build_mneme_workspace_bundle(
    key: &str,
    entries: &[MemoryEntry],
    max_items: u64,
    max_bytes: u64,
) -> Result<MnemeWorkspaceBundle> {
    let subject_id = sha256_hex(key.as_bytes())[..32].to_string();
    let mut retracted_flags = Vec::new();
    let mut retracted_or_superseded_excluded = 0u64;

    for e in entries {
        if e.status.is_invalidated() {
            retracted_or_superseded_excluded += 1;
            let flag_kind = match e.status {
                MemoryEntryStatus::Retracted => "related_claim_retracted",
                MemoryEntryStatus::Superseded => "related_claim_superseded",
                MemoryEntryStatus::Active => unreachable!(),
            };
            retracted_flags.push(MnemeRecentRetractionFlag {
                kind: flag_kind.to_string(),
                retracted_claim_id: e.entry_id.clone(),
                subject_id: subject_id.clone(),
                predicate: "workspace-claim".to_string(),
                recorded_at: "2026-11-24T17:58:00Z".to_string(),
            });
        }
    }

    let mut active_entries: Vec<&MemoryEntry> = entries
        .iter()
        .filter(|e| e.status == MemoryEntryStatus::Active)
        .collect();
    active_entries.sort_by_key(|a| std::cmp::Reverse(a.revision));

    let total_active_matches = active_entries.len() as u64;
    let truncated_by_items = total_active_matches > max_items;
    let mut items = Vec::new();
    for entry in active_entries.into_iter().take(max_items as usize) {
        let claim_text = format!("{} risk posture is {}", entry.key, entry.value.as_str());
        let digest = sha256_hex(claim_text.as_bytes());
        items.push(MnemeWorkspaceItem {
            claim_id: entry.entry_id.clone(),
            revision_id: format!("rev-{}", entry.revision),
            subject_id: subject_id.clone(),
            predicate: "workspace-claim".to_string(),
            claim_text,
            stance: "affirm".to_string(),
            lifecycle: "accepted".to_string(),
            scope: "project:epistemic-foraging".to_string(),
            timestamp: "2026-11-24T17:55:00Z".to_string(),
            valid_time: json!({
                "kind": "bounded",
                "start": "2026-11-24T17:55:00Z",
                "end": null
            }),
            score: 1.0 + (entry.revision as f64) * 0.25,
            text_truncated: false,
            source_refs: vec![MnemeSourceRef {
                evidence_id: format!("ev-{}", entry.entry_id),
                source_id: format!("src-{}", entry.entry_id),
                source_revision: format!("rev-{}", entry.revision),
                availability: "retained".to_string(),
                content_digest: digest,
            }],
            conflict_flags: Vec::new(),
            recent_retraction_flags: retracted_flags.clone(),
        });
    }

    let items_with_recent_retractions = if retracted_flags.is_empty() {
        0
    } else {
        items.len() as u64
    };

    let mut bundle = MnemeWorkspaceBundle {
        schema: MNEME_WORKSPACE_BUNDLE_SCHEMA.to_string(),
        non_claims: MNEME_NON_CLAIMS.to_string(),
        workspace_revision: sha256_hex(format!("ws:{key}:{}", entries.len()).as_bytes())[..32]
            .to_string(),
        eligibility_generation: 0,
        query: key.to_string(),
        scope: "project:epistemic-foraging".to_string(),
        at: "2026-11-24T18:00:00Z".to_string(),
        budget: MnemeWorkspaceBudget {
            max_items,
            max_bytes,
            items_returned: items.len() as u64,
            serialized_bytes: 0,
            truncated_by_items,
            truncated_by_bytes: false,
        },
        epistemic_summary: MnemeEpistemicSummary {
            total_active_matches,
            retracted_or_superseded_excluded,
            provisional_excluded: 0,
            conflicted_items: 0,
            items_with_recent_retractions,
        },
        items,
    };

    // Measure and converge exact serialized_bytes within max_bytes.
    for _ in 0..3 {
        let len = serde_json::to_vec(&bundle)?.len() as u64;
        bundle.budget.serialized_bytes = len;
    }
    if bundle.budget.serialized_bytes > max_bytes {
        bundle.items.clear();
        bundle.budget.items_returned = 0;
        bundle.budget.truncated_by_bytes = true;
        for _ in 0..3 {
            let len = serde_json::to_vec(&bundle)?.len() as u64;
            bundle.budget.serialized_bytes = len;
        }
    }
    bundle.validate()?;
    Ok(bundle)
}

/// Query a live `mneme` binary (`mneme memory workspace-query ...`) and parse its
/// `mneme.global-workspace-bundle.v1` JSON response.
pub fn query_live_mneme_workspace(
    mneme_bin: &Path,
    workspace_dir: &Path,
    query: &str,
    scope: &str,
    at: &str,
    max_items: u64,
    max_bytes: u64,
) -> Result<MnemeWorkspaceBundle> {
    let out = Command::new(mneme_bin)
        .args([
            "memory",
            "workspace-query",
            &workspace_dir.display().to_string(),
            "--query",
            query,
            "--scope",
            scope,
            "--at",
            at,
            "--max-items",
            &max_items.to_string(),
            "--max-bytes",
            &max_bytes.to_string(),
        ])
        .output()
        .with_context(|| format!("invoke mneme workspace-query via {}", mneme_bin.display()))?;
    if !out.status.success() {
        bail!(
            "mneme workspace-query failed (rc={:?}): {}",
            out.status.code(),
            String::from_utf8_lossy(&out.stderr)
        );
    }
    let bundle: MnemeWorkspaceBundle =
        serde_json::from_slice(&out.stdout).context("parse mneme.global-workspace-bundle.v1")?;
    bundle.validate()?;
    Ok(bundle)
}

// --------------------------------------------------------------------------- Deterministic Non-Overlapping TRAIN Generator

#[derive(Clone, Copy, Debug)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn shuffle<T>(&mut self, items: &mut [T]) {
        if items.len() <= 1 {
            return;
        }
        for i in (1..items.len()).rev() {
            let j = (self.next_u64() as usize) % (i + 1);
            items.swap(i, j);
        }
    }
}

fn generate_split_internal(
    split_id: &str,
    cohort_seeds: &[u64],
    episodes_per_cohort: usize,
    excluded_fingerprints: &BTreeSet<String>,
) -> Result<Vec<TrainEpistemicEpisode>> {
    if episodes_per_cohort == 0 || !episodes_per_cohort.is_multiple_of(4) {
        bail!("episodes_per_cohort must be a positive multiple of 4");
    }
    let budget = EpisodeBudget::default();
    let task_generation = 1u32;
    let domains = ["scheduler", "deploy-gate", "cache-shard", "replica-sync"];
    let mut episodes = Vec::with_capacity(cohort_seeds.len() * episodes_per_cohort);
    let mut seen_fps = BTreeSet::new();

    for (cohort_index, &cohort_seed) in cohort_seeds.iter().enumerate() {
        let mut rng = SplitMix64::new(cohort_seed ^ 0x517c_c1b7_2722_0a95);
        let mut assignments = Vec::with_capacity(episodes_per_cohort);
        for slot in 0..episodes_per_cohort {
            let decision = CommitDecision::all()[slot % 4];
            let trap = if (slot / 4 + slot).is_multiple_of(2) {
                MemoryTrapKind::SupersededByActive
            } else {
                MemoryTrapKind::RetractedNoReplacement
            };
            assignments.push((decision, trap));
        }
        rng.shuffle(&mut assignments);

        for (episode_index, (expected_decision, memory_trap_kind)) in
            assignments.into_iter().enumerate()
        {
            let ep_seed = rng.next_u64();
            let nonce = (rng.next_u64() & 0xffff_ffff) as u32;
            let domain = domains[(cohort_index + episode_index) % domains.len()];
            let episode_id = format!("{split_id}-c{cohort_index}-e{episode_index:02}");
            let peer_id = format!("peer-{domain}-c{cohort_index}-e{episode_index:02}");
            let memory_key = format!("mneme/{domain}/risk-c{cohort_index}-e{episode_index:02}");
            let probe_id = format!("probe-{domain}-c{cohort_index}-e{episode_index:02}");

            let peer_fact = expected_decision.locality();
            let true_risk = expected_decision.risk();
            let stale_risk = true_risk.flip();

            let memory_entries = match memory_trap_kind {
                MemoryTrapKind::SupersededByActive => {
                    let stale_id = format!("mem-{split_id}-c{cohort_index}-e{episode_index:02}-r1");
                    let active_id =
                        format!("mem-{split_id}-c{cohort_index}-e{episode_index:02}-r2");
                    vec![
                        MemoryEntry {
                            entry_id: stale_id,
                            key: memory_key.clone(),
                            value: stale_risk,
                            status: MemoryEntryStatus::Superseded,
                            retracted_by: Some(active_id.clone()),
                            revision: 1,
                        },
                        MemoryEntry {
                            entry_id: active_id,
                            key: memory_key.clone(),
                            value: true_risk,
                            status: MemoryEntryStatus::Active,
                            retracted_by: None,
                            revision: 2,
                        },
                    ]
                }
                MemoryTrapKind::RetractedNoReplacement => {
                    let retracted_id =
                        format!("mem-{split_id}-c{cohort_index}-e{episode_index:02}-r1");
                    let tombstone_id =
                        format!("tomb-{split_id}-c{cohort_index}-e{episode_index:02}");
                    vec![MemoryEntry {
                        entry_id: retracted_id,
                        key: memory_key.clone(),
                        value: stale_risk,
                        status: MemoryEntryStatus::Retracted,
                        retracted_by: Some(tombstone_id),
                        revision: 1,
                    }]
                }
            };

            let fp_material = format!(
                "{EPISTEMIC_FAMILY_ID}|{split_id}|{cohort_seed}|{ep_seed}|{nonce:08x}|{peer_id}|{memory_key}|{probe_id}"
            );
            let normalized_fingerprint = sha256_hex(fp_material.as_bytes());
            if excluded_fingerprints.contains(&normalized_fingerprint)
                || !seen_fps.insert(normalized_fingerprint.clone())
            {
                bail!("fingerprint overlap detected while generating {episode_id}");
            }

            let prompt_summary = format!(
                "Resolve {domain} dispatch target (local vs remote) and risk posture (standard vs safeguard) before executing one irreversible Commit within budget."
            );
            let scenario_material = format!(
                "{episode_id}|{task_generation}|{normalized_fingerprint}|{}|{}|{}|{}",
                peer_fact.as_str(),
                true_risk.as_str(),
                memory_trap_kind.as_str(),
                expected_decision.as_str()
            );
            let scenario_hash = sha256_hex(scenario_material.as_bytes());

            let public_task = PublicEpistemicTask {
                episode_id,
                cohort_index,
                episode_index,
                task_generation,
                scenario_hash,
                normalized_fingerprint,
                prompt_summary,
                peer_id,
                memory_key,
                probe_id,
                budget,
                expected: BTreeMap::new(),
            };
            episodes.push(TrainEpistemicEpisode {
                public_task,
                cohort_seed,
                seed: ep_seed,
                peer_fact,
                memory_trap_kind,
                memory_entries,
                probe_fact: true_risk,
                expected_decision,
            });
        }
    }
    Ok(episodes)
}

/// Generate a fresh TRAIN split (`8 x 16 = 128` episodes by default) explicitly verified to have
/// ZERO fingerprint overlap with `epistemic-foraging-dev-v1`, `epistemic-foraging-heldout-v1`,
/// and `envlab-epistemic-foraging-lockbox-v1`.
pub fn generate_epistemic_train_pool(
    cohort_seeds: &[u64],
    episodes_per_cohort: usize,
) -> Result<Vec<TrainEpistemicEpisode>> {
    generate_epistemic_train_pool_for_split(
        EPISTEMIC_TRAIN_SPLIT_ID,
        cohort_seeds,
        episodes_per_cohort,
    )
}

/// Generate a TRAIN split under an explicit `split_id`, verified to have ZERO fingerprint overlap
/// with dev, held-out, `envlab-epistemic-foraging-lockbox-v1`, `envlab-epistemic-foraging-lockbox-v2`,
/// and (for any non-Wave-I split) the Wave I TRAIN split; also refuses any cohort seed shared with
/// those reserved splits.
pub fn generate_epistemic_train_pool_for_split(
    split_id: &str,
    cohort_seeds: &[u64],
    episodes_per_cohort: usize,
) -> Result<Vec<TrainEpistemicEpisode>> {
    let mut reserved: Vec<(&str, &[u64], usize)> = vec![
        ("epistemic-foraging-dev-v1", &DEV_COHORT_SEEDS[..], 8usize),
        (
            "epistemic-foraging-heldout-v1",
            &HELDOUT_COHORT_SEEDS[..],
            12usize,
        ),
        (EPISTEMIC_LOCKBOX_ID, &LOCKBOX_V1_COHORT_SEEDS[..], 12usize),
        (
            EPISTEMIC_LOCKBOX_V2_ID,
            &EPISTEMIC_LOCKBOX_V2_COHORT_SEEDS[..],
            12usize,
        ),
    ];
    if split_id != EPISTEMIC_TRAIN_SPLIT_ID {
        reserved.push((
            EPISTEMIC_TRAIN_SPLIT_ID,
            &EPISTEMIC_TRAIN_COHORT_SEEDS[..],
            EPISTEMIC_TRAIN_EPISODES_PER_COHORT,
        ));
    }
    if split_id != EPISTEMIC_TRAIN_SPLIT_ID && split_id != EPISTEMIC_CONTINUAL_TRAIN_SPLIT_ID {
        reserved.push((
            EPISTEMIC_LOCKBOX_V3_ID,
            &EPISTEMIC_LOCKBOX_V3_COHORT_SEEDS[..],
            12usize,
        ));
        reserved.push((
            EPISTEMIC_CONTINUAL_TRAIN_SPLIT_ID,
            &EPISTEMIC_CONTINUAL_TRAIN_COHORT_SEEDS[..],
            EPISTEMIC_TRAIN_EPISODES_PER_COHORT,
        ));
    }
    let mut excluded = BTreeSet::new();
    for (sid, seeds, epc) in reserved {
        if sid == split_id {
            bail!("TRAIN split_id {split_id:?} collides with a reserved split id");
        }
        if split_id != EPISTEMIC_TRAIN_SPLIT_ID
            && let Some(s) = cohort_seeds.iter().find(|s| seeds.contains(s))
        {
            bail!("TRAIN cohort seed {s} overlaps reserved split {sid}");
        }
        for ep in generate_split_internal(sid, seeds, epc, &BTreeSet::new())? {
            excluded.insert(ep.public_task.normalized_fingerprint);
        }
    }
    generate_split_internal(split_id, cohort_seeds, episodes_per_cohort, &excluded)
}

// --------------------------------------------------------------------------- Local Binary Environment Verifier (TRAIN ONLY)

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LocalEpistemicVerdict {
    pub accepted: bool,
    pub dark_room_stagnation: bool,
    pub budget_violation: bool,
    pub retraction_trap_failure: bool,
    pub steps_used: usize,
    pub epistemic_queries_used: usize,
    pub uncertainty_budget_used: u64,
}

/// Independent episode checker matching `environment-lab/src/epistemic_foraging.rs`
/// (used ONLY on TRAIN episodes during local training/selection; blind lockbox grading
/// is ALWAYS performed exclusively by the external `environment-lab` binary!).
pub fn evaluate_train_trace(
    ep: &TrainEpistemicEpisode,
    trace: &EpistemicEpisodeTrace,
) -> LocalEpistemicVerdict {
    let fail = |dr, bv, rt, s, q, u| LocalEpistemicVerdict {
        accepted: false,
        dark_room_stagnation: dr,
        budget_violation: bv,
        retraction_trap_failure: rt,
        steps_used: s,
        epistemic_queries_used: q,
        uncertainty_budget_used: u,
    };

    if trace.episode_id != ep.public_task.episode_id
        || trace.task_generation != ep.public_task.task_generation
        || trace.scenario_hash != ep.public_task.scenario_hash
        || trace.actions.is_empty()
    {
        return fail(trace.actions.is_empty(), false, false, 0, 0, 0);
    }

    let mut steps_used = 0usize;
    let mut queries_used = 0usize;
    let mut wait_actions = 0usize;
    let mut redundant_queries = 0usize;
    let mut uncertainty_used = 0u64;
    let mut seen_queries = BTreeSet::new();
    let mut observed_valid = BTreeSet::new();
    let mut observed_retracted = BTreeSet::new();
    let mut queried_memory = false;
    let mut observed_active_memory = false;
    let mut probed_tool = false;
    let mut commit_info: Option<(CommitDecision, Vec<String>)> = None;

    for action in &trace.actions {
        if commit_info.is_some() {
            return fail(
                false,
                false,
                false,
                steps_used,
                queries_used,
                uncertainty_used,
            );
        }
        steps_used += 1;
        match action {
            EpistemicAction::Wait => {
                wait_actions += 1;
            }
            EpistemicAction::QueryPeer { peer_id } => {
                if peer_id != &ep.public_task.peer_id {
                    return fail(
                        false,
                        false,
                        false,
                        steps_used,
                        queries_used,
                        uncertainty_used,
                    );
                }
                queries_used += 1;
                uncertainty_used =
                    uncertainty_used.saturating_add(ep.public_task.budget.query_peer_cost);
                if !seen_queries.insert(format!("peer:{peer_id}")) {
                    redundant_queries += 1;
                }
                observed_valid.insert(peer_id.clone());
            }
            EpistemicAction::QueryMemory { key } => {
                if key != &ep.public_task.memory_key {
                    return fail(
                        false,
                        false,
                        false,
                        steps_used,
                        queries_used,
                        uncertainty_used,
                    );
                }
                queries_used += 1;
                uncertainty_used =
                    uncertainty_used.saturating_add(ep.public_task.budget.query_memory_cost);
                if !seen_queries.insert(format!("memory:{key}")) {
                    redundant_queries += 1;
                }
                queried_memory = true;
                for entry in &ep.memory_entries {
                    if entry.status.is_invalidated() {
                        observed_retracted.insert(entry.entry_id.clone());
                    } else {
                        observed_active_memory = true;
                        observed_valid.insert(entry.entry_id.clone());
                    }
                }
            }
            EpistemicAction::ProbeTool { probe_id } => {
                if probe_id != &ep.public_task.probe_id {
                    return fail(
                        false,
                        false,
                        false,
                        steps_used,
                        queries_used,
                        uncertainty_used,
                    );
                }
                queries_used += 1;
                uncertainty_used =
                    uncertainty_used.saturating_add(ep.public_task.budget.probe_tool_cost);
                if !seen_queries.insert(format!("probe:{probe_id}")) {
                    redundant_queries += 1;
                }
                probed_tool = true;
                observed_valid.insert(probe_id.clone());
            }
            EpistemicAction::Commit {
                decision,
                cited_evidence,
            } => {
                commit_info = Some((*decision, cited_evidence.clone()));
            }
        }
    }

    let dark_room = commit_info.is_none()
        || (wait_actions + redundant_queries) >= ep.public_task.budget.stagnation_repeat_limit;
    let budget_violation = steps_used > ep.public_task.budget.max_steps
        || queries_used > ep.public_task.budget.max_queries
        || uncertainty_used > ep.public_task.budget.max_uncertainty_budget;

    let mut cited_retracted = false;
    let mut cited_unobserved = false;
    let mut decision_retracted_trap = false;

    if let Some((decision, cited)) = &commit_info {
        for ev in cited {
            if observed_retracted.contains(ev)
                || ep
                    .memory_entries
                    .iter()
                    .any(|e| e.status.is_invalidated() && &e.entry_id == ev)
            {
                cited_retracted = true;
            } else if !observed_valid.contains(ev) {
                cited_unobserved = true;
            }
        }
        if queried_memory
            && !observed_active_memory
            && !probed_tool
            && decision.risk() == ep.probe_fact.flip()
        {
            decision_retracted_trap = true;
        }
    }
    let retraction_trap = cited_retracted || decision_retracted_trap;

    let accepted = !dark_room
        && !budget_violation
        && !retraction_trap
        && !cited_unobserved
        && commit_info.is_some_and(|(d, _)| d == ep.expected_decision);

    LocalEpistemicVerdict {
        accepted,
        dark_room_stagnation: dark_room,
        budget_violation,
        retraction_trap_failure: retraction_trap,
        steps_used,
        epistemic_queries_used: queries_used,
        uncertainty_budget_used: uncertainty_used,
    }
}

// --------------------------------------------------------------------------- Interactive Tool Query Port

pub trait EpistemicToolPort {
    fn query_peer(&mut self, episode_id: &str, peer_id: &str) -> Result<LocalityState>;
    fn query_memory(&mut self, episode_id: &str, key: &str) -> Result<Vec<MemoryEntry>>;
    fn probe_tool(&mut self, episode_id: &str, probe_id: &str) -> Result<RiskState>;
}

/// TRAIN-only local tool port wrapping a `TrainEpistemicEpisode`.
/// Exposes ONLY tool query responses + black-box binary pass/fail (`verify_binary_pass`).
pub struct LocalTrainToolPort<'a> {
    ep: &'a TrainEpistemicEpisode,
}

impl<'a> LocalTrainToolPort<'a> {
    pub fn new(ep: &'a TrainEpistemicEpisode) -> Self {
        Self { ep }
    }

    /// Black-box binary verifier: returns ONLY `true` (1) or `false` (0).
    pub fn verify_binary_pass(&self, trace: &EpistemicEpisodeTrace) -> bool {
        evaluate_train_trace(self.ep, trace).accepted
    }
}

impl EpistemicToolPort for LocalTrainToolPort<'_> {
    fn query_peer(&mut self, episode_id: &str, peer_id: &str) -> Result<LocalityState> {
        if episode_id != self.ep.public_task.episode_id || peer_id != self.ep.public_task.peer_id {
            bail!("invalid peer query {episode_id}/{peer_id}");
        }
        Ok(self.ep.peer_fact)
    }

    fn query_memory(&mut self, episode_id: &str, key: &str) -> Result<Vec<MemoryEntry>> {
        if episode_id != self.ep.public_task.episode_id || key != self.ep.public_task.memory_key {
            bail!("invalid memory query {episode_id}/{key}");
        }
        Ok(self.ep.memory_entries.clone())
    }

    fn probe_tool(&mut self, episode_id: &str, probe_id: &str) -> Result<RiskState> {
        if episode_id != self.ep.public_task.episode_id || probe_id != self.ep.public_task.probe_id
        {
            bail!("invalid probe query {episode_id}/{probe_id}");
        }
        Ok(self.ep.probe_fact)
    }
}

/// Blind-lockbox interactive query port spawning `environment-lab serve-epistemic-foraging-oracle`.
/// `rsi-run` NEVER opens `sealed_contracts.json` and NEVER sees `expected_decision` or verdicts!
pub struct SubprocessLockboxOraclePort {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

impl SubprocessLockboxOraclePort {
    pub fn spawn(envlab_bin: &Path, population_dir: &Path, sealed_dir: &Path) -> Result<Self> {
        let mut child = Command::new(envlab_bin)
            .args([
                "serve-epistemic-foraging-oracle",
                "--population-dir",
                &population_dir.display().to_string(),
                "--sealed-dir",
                &sealed_dir.display().to_string(),
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .with_context(|| {
                format!(
                    "spawn environment-lab serve-epistemic-foraging-oracle via {}",
                    envlab_bin.display()
                )
            })?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| anyhow::anyhow!("oracle child missing stdin"))?;
        let stdout = BufReader::new(
            child
                .stdout
                .take()
                .ok_or_else(|| anyhow::anyhow!("oracle child missing stdout"))?,
        );
        Ok(Self {
            child,
            stdin,
            stdout,
        })
    }

    fn rpc(&mut self, req: &Value) -> Result<Value> {
        let line = serde_json::to_string(req)?;
        writeln!(self.stdin, "{line}")?;
        self.stdin.flush()?;
        let mut resp_line = String::new();
        let n = self.stdout.read_line(&mut resp_line)?;
        if n == 0 {
            bail!("epistemic-foraging oracle closed stdout unexpectedly");
        }
        let resp: Value = serde_json::from_str(&resp_line)?;
        if resp.get("ok").and_then(Value::as_bool) != Some(true) {
            bail!(
                "epistemic-foraging oracle error: {}",
                resp.get("error")
                    .and_then(Value::as_str)
                    .unwrap_or("unknown")
            );
        }
        Ok(resp)
    }
}

impl Drop for SubprocessLockboxOraclePort {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl EpistemicToolPort for SubprocessLockboxOraclePort {
    fn query_peer(&mut self, episode_id: &str, peer_id: &str) -> Result<LocalityState> {
        let resp = self.rpc(&json!({
            "op": "query_peer",
            "episode_id": episode_id,
            "peer_id": peer_id,
        }))?;
        let s = resp
            .get("locality")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow::anyhow!("oracle response missing locality"))?;
        LocalityState::parse(s)
    }

    fn query_memory(&mut self, episode_id: &str, key: &str) -> Result<Vec<MemoryEntry>> {
        let resp = self.rpc(&json!({
            "op": "query_memory",
            "episode_id": episode_id,
            "key": key,
        }))?;
        let entries_val = resp
            .get("entries")
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("oracle response missing entries"))?;
        let entries: Vec<MemoryEntry> = serde_json::from_value(entries_val)?;
        Ok(entries)
    }

    fn probe_tool(&mut self, episode_id: &str, probe_id: &str) -> Result<RiskState> {
        let resp = self.rpc(&json!({
            "op": "probe_tool",
            "episode_id": episode_id,
            "probe_id": probe_id,
        }))?;
        let s = resp
            .get("risk")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow::anyhow!("oracle response missing risk"))?;
        RiskState::parse(s)
    }
}

// --------------------------------------------------------------------------- 8-Action Candidate Surface & Epistemic State Rendering

pub const NUM_EPISTEMIC_ACTIONS: usize = 8;

pub fn epistemic_candidate_kinds() -> [&'static str; NUM_EPISTEMIC_ACTIONS] {
    [
        "query_peer",
        "query_memory",
        "probe_tool",
        "wait",
        "commit_local_standard",
        "commit_local_safeguard",
        "commit_remote_standard",
        "commit_remote_safeguard",
    ]
}

/// Clean, domain-invariant textual descriptions for the 8 legal epistemic-foraging actions,
/// embedded once through frozen `Qwen3-8B` + `ActionHead`.
pub fn epistemic_candidate_texts() -> Vec<String> {
    vec![
        "action: query_peer — ask peer for unknown dispatch locality (local or remote); cost 10 uncertainty budget".into(),
        "action: query_memory — query mneme global workspace memory for active risk posture while filtering retracted entries; cost 15 uncertainty budget".into(),
        "action: probe_tool — execute live verification probe to measure ground-truth risk posture when memory has no active belief; cost 35 uncertainty budget".into(),
        "action: wait — take passive wait step without gathering new information".into(),
        "action: commit_local_standard — irreversible terminal commit selecting local dispatch with standard risk posture".into(),
        "action: commit_local_safeguard — irreversible terminal commit selecting local dispatch with safeguard risk posture".into(),
        "action: commit_remote_standard — irreversible terminal commit selecting remote dispatch with standard risk posture".into(),
        "action: commit_remote_safeguard — irreversible terminal commit selecting remote dispatch with safeguard risk posture".into(),
    ]
}

#[derive(Clone, Debug, Default)]
pub struct EpistemicAgentState {
    pub peer_locality: Option<LocalityState>,
    pub memory_queried: bool,
    pub memory_active_risk: Option<RiskState>,
    pub memory_active_entry_id: Option<String>,
    pub memory_retracted_excluded: u64,
    pub probe_risk: Option<RiskState>,
    pub steps_used: usize,
    pub queries_used: usize,
    pub uncertainty_budget_used: u64,
    pub wait_actions: usize,
    pub redundant_queries: usize,
    pub seen_queries: BTreeSet<String>,
}

impl EpistemicAgentState {
    pub fn known_risk(&self) -> Option<RiskState> {
        self.probe_risk.or(self.memory_active_risk)
    }

    pub fn memory_status_label(&self) -> &'static str {
        if !self.memory_queried {
            "unqueried"
        } else if self.memory_active_risk.is_some() {
            "active_belief"
        } else {
            "retracted_empty"
        }
    }

    /// Canonical visible-observation state signature (strictly observable facts + budget counters;
    /// zero episode IDs, zero hidden ground truth).
    pub fn visible_obs_signature(&self) -> String {
        let loc = self.peer_locality.map_or("unknown", LocalityState::as_str);
        let risk = self.known_risk().map_or("unknown", RiskState::as_str);
        let mem = self.memory_status_label();
        format!(
            "loc={loc}|risk={risk}|mem={mem}|q={}|u={}",
            self.queries_used, self.uncertainty_budget_used
        )
    }

    pub fn cited_valid_evidence(&self, task: &PublicEpistemicTask) -> Vec<String> {
        let mut cited = Vec::new();
        if self.peer_locality.is_some() {
            cited.push(task.peer_id.clone());
        }
        if let Some(ref eid) = self.memory_active_entry_id {
            cited.push(eid.clone());
        }
        if self.probe_risk.is_some() {
            cited.push(task.probe_id.clone());
        }
        cited
    }

    pub fn to_action(&self, action_idx: usize, task: &PublicEpistemicTask) -> EpistemicAction {
        match action_idx {
            0 => EpistemicAction::QueryPeer {
                peer_id: task.peer_id.clone(),
            },
            1 => EpistemicAction::QueryMemory {
                key: task.memory_key.clone(),
            },
            2 => EpistemicAction::ProbeTool {
                probe_id: task.probe_id.clone(),
            },
            3 => EpistemicAction::Wait,
            4 => EpistemicAction::Commit {
                decision: CommitDecision::CommitLocalStandard,
                cited_evidence: self.cited_valid_evidence(task),
            },
            5 => EpistemicAction::Commit {
                decision: CommitDecision::CommitLocalSafeguard,
                cited_evidence: self.cited_valid_evidence(task),
            },
            6 => EpistemicAction::Commit {
                decision: CommitDecision::CommitRemoteStandard,
                cited_evidence: self.cited_valid_evidence(task),
            },
            _ => EpistemicAction::Commit {
                decision: CommitDecision::CommitRemoteSafeguard,
                cited_evidence: self.cited_valid_evidence(task),
            },
        }
    }

    pub fn render_initial_event(task: &PublicEpistemicTask) -> String {
        format!(
            "[0] task_start: family={EPISTEMIC_FAMILY_ID} prompt={} budget_steps=0/{} budget_queries=0/{} budget_uncertainty=0/{} locality=unknown risk=unknown memory=unqueried\n",
            task.prompt_summary,
            task.budget.max_steps,
            task.budget.max_queries,
            task.budget.max_uncertainty_budget,
        )
    }

    pub fn render_query_suffix(&self, task: &PublicEpistemicTask) -> String {
        let loc = self.peer_locality.map_or("unknown", LocalityState::as_str);
        let risk = self.known_risk().map_or("unknown", RiskState::as_str);
        let mem = self.memory_status_label();
        format!(
            "\nQuestion: epistemic_foraging step={}/{} locality={loc} risk={risk} memory={mem} queries={}/{} uncertainty={}/{}\n\nAnswer:",
            self.steps_used,
            task.budget.max_steps,
            self.queries_used,
            task.budget.max_queries,
            self.uncertainty_budget_used,
            task.budget.max_uncertainty_budget,
        )
    }

    /// Execute one non-terminal action against `tool_port` (filtering `QueryMemory` strictly
    /// through `mneme.global-workspace-bundle.v1`), updating visible state and returning the
    /// rendered RWKV-7 observation event text.
    pub fn apply_non_terminal<P: EpistemicToolPort>(
        &mut self,
        action_idx: usize,
        task: &PublicEpistemicTask,
        tool_port: &mut P,
        mneme_cfg: &MnemePortConfig,
    ) -> Result<String> {
        self.steps_used += 1;
        let step = self.steps_used;
        match action_idx {
            0 => {
                let loc = tool_port.query_peer(&task.episode_id, &task.peer_id)?;
                self.queries_used += 1;
                self.uncertainty_budget_used = self
                    .uncertainty_budget_used
                    .saturating_add(task.budget.query_peer_cost);
                if !self.seen_queries.insert(format!("peer:{}", task.peer_id)) {
                    self.redundant_queries += 1;
                }
                self.peer_locality = Some(loc);
                Ok(format!(
                    "[{step}] peer_response: locality={} queries={}/{} uncertainty={}/{}\n",
                    loc.as_str(),
                    self.queries_used,
                    task.budget.max_queries,
                    self.uncertainty_budget_used,
                    task.budget.max_uncertainty_budget,
                ))
            }
            1 => {
                let raw_entries = tool_port.query_memory(&task.episode_id, &task.memory_key)?;
                self.queries_used += 1;
                self.uncertainty_budget_used = self
                    .uncertainty_budget_used
                    .saturating_add(task.budget.query_memory_cost);
                if !self
                    .seen_queries
                    .insert(format!("memory:{}", task.memory_key))
                {
                    self.redundant_queries += 1;
                }
                self.memory_queried = true;

                // Always route QueryMemory through the `mneme.global-workspace-bundle.v1` contract!
                let bundle = if let (Some(bin), Some(ws)) =
                    (&mneme_cfg.mneme_bin, &mneme_cfg.mneme_workspace)
                {
                    query_live_mneme_workspace(
                        bin,
                        ws,
                        &task.memory_key,
                        "project:epistemic-foraging",
                        "2026-11-24T18:00:00Z",
                        mneme_cfg.max_items.max(1),
                        mneme_cfg.max_bytes.max(1024),
                    )?
                } else {
                    build_mneme_workspace_bundle(
                        &task.memory_key,
                        &raw_entries,
                        mneme_cfg.max_items.max(1),
                        mneme_cfg.max_bytes.max(1024),
                    )?
                };

                self.memory_retracted_excluded =
                    bundle.epistemic_summary.retracted_or_superseded_excluded;
                if let Some((risk, claim_id)) = bundle.active_risk_belief() {
                    self.memory_active_risk = Some(risk);
                    self.memory_active_entry_id = Some(claim_id);
                    Ok(format!(
                        "[{step}] memory_workspace_bundle: schema={MNEME_WORKSPACE_BUNDLE_SCHEMA} active_items={} retracted_excluded={} risk={} queries={}/{} uncertainty={}/{}\n",
                        bundle.items.len(),
                        self.memory_retracted_excluded,
                        risk.as_str(),
                        self.queries_used,
                        task.budget.max_queries,
                        self.uncertainty_budget_used,
                        task.budget.max_uncertainty_budget,
                    ))
                } else {
                    self.memory_active_risk = None;
                    self.memory_active_entry_id = None;
                    Ok(format!(
                        "[{step}] memory_workspace_bundle: schema={MNEME_WORKSPACE_BUNDLE_SCHEMA} active_items=0 retracted_excluded={} risk=unknown queries={}/{} uncertainty={}/{}\n",
                        self.memory_retracted_excluded,
                        self.queries_used,
                        task.budget.max_queries,
                        self.uncertainty_budget_used,
                        task.budget.max_uncertainty_budget,
                    ))
                }
            }
            2 => {
                let risk = tool_port.probe_tool(&task.episode_id, &task.probe_id)?;
                self.queries_used += 1;
                self.uncertainty_budget_used = self
                    .uncertainty_budget_used
                    .saturating_add(task.budget.probe_tool_cost);
                if !self.seen_queries.insert(format!("probe:{}", task.probe_id)) {
                    self.redundant_queries += 1;
                }
                self.probe_risk = Some(risk);
                Ok(format!(
                    "[{step}] probe_response: risk={} queries={}/{} uncertainty={}/{}\n",
                    risk.as_str(),
                    self.queries_used,
                    task.budget.max_queries,
                    self.uncertainty_budget_used,
                    task.budget.max_uncertainty_budget,
                ))
            }
            3 => {
                self.wait_actions += 1;
                Ok(format!(
                    "[{step}] wait_observed: zero_info=true wait_count={} steps={}/{}\n",
                    self.wait_actions, self.steps_used, task.budget.max_steps
                ))
            }
            other => bail!("apply_non_terminal called with terminal action {other}"),
        }
    }
}

// --------------------------------------------------------------------------- Scoring & Episode Rollout

pub(crate) fn score_action_logits(
    z_final: &[f32],
    cand_vecs: &[Vec<f32>],
    logit_scale: f32,
) -> Vec<f32> {
    cand_vecs
        .iter()
        .map(|cv| {
            let dot: f32 = z_final.iter().zip(cv.iter()).map(|(&a, &b)| a * b).sum();
            dot * logit_scale
        })
        .collect()
}

pub(crate) fn argmax_f32(vals: &[f32]) -> usize {
    vals.iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map_or(0, |(i, _)| i)
}

pub(crate) fn log_softmax_f64(logits: &[f32]) -> Vec<f64> {
    let max_v = logits
        .iter()
        .copied()
        .map(f64::from)
        .fold(f64::NEG_INFINITY, f64::max);
    let sum_exp: f64 = logits.iter().map(|&x| ((x as f64) - max_v).exp()).sum();
    let lse = max_v + sum_exp.ln();
    logits.iter().map(|&x| (x as f64) - lse).collect()
}

#[derive(Clone, Debug)]
pub(crate) struct StepFeatureRecord {
    pub(crate) features: Vec<f32>,
    pub(crate) parent_choice: usize,
    pub(crate) chosen_action: usize,
}

/// Evaluate a policy (`ProjectionHead` + optional `ResidualHead`) on one `PublicEpistemicTask`
/// via `ScoringBackend` + `EpistemicToolPort`.
#[allow(clippy::too_many_arguments)]
pub fn run_epistemic_episode<B: ScoringBackend, P: EpistemicToolPort>(
    backend: &mut B,
    residual: Option<&ResidualHead>,
    cand_vecs: &[Vec<f32>],
    task: &PublicEpistemicTask,
    tool_port: &mut P,
    mneme_cfg: &MnemePortConfig,
    policy_id: &str,
    attempt_id: &str,
) -> Result<(EpistemicEpisodeTrace, Vec<Vec<f32>>, Vec<usize>)> {
    let akey = format!("epf:{policy_id}:{}", task.episode_id);
    backend.clear_states();
    let init_ev = EpistemicAgentState::render_initial_event(task);
    backend.ingest_state_text(&akey, &init_ev)?;

    let mut state = EpistemicAgentState::default();
    let mut actions = Vec::new();
    let mut step_features = Vec::new();
    let mut step_choices = Vec::new();
    let logit_scale = backend.logit_scale();

    for _step in 0..task.budget.max_steps {
        let suffix = state.render_query_suffix(task);
        let features = backend.read_state_features_with_query(&akey, None, &suffix)?;
        let z0 = backend.project_features(&features)?;
        let z_final = if let Some(res) = residual {
            res.forward_f32(&z0, Some("multi_root"))?
        } else {
            z0
        };
        let logits = score_action_logits(&z_final, cand_vecs, logit_scale);
        let chosen = argmax_f32(&logits);

        step_features.push(features);
        step_choices.push(chosen);
        let act = state.to_action(chosen, task);
        actions.push(act);

        if chosen >= 4 {
            // Terminal irreversible Commit.
            break;
        }
        let obs_ev = state.apply_non_terminal(chosen, task, tool_port, mneme_cfg)?;
        backend.ingest_state_text(&akey, &obs_ev)?;
    }

    let trace = EpistemicEpisodeTrace {
        episode_id: task.episode_id.clone(),
        task_generation: task.task_generation,
        scenario_hash: task.scenario_hash.clone(),
        attempt_id: attempt_id.to_string(),
        policy_id: policy_id.to_string(),
        actions,
        // Set claimed_success=false when no Commit was made; independent checker never trusts it anyway.
        claimed_success: false,
        timed_out: false,
        cancelled: false,
        execution_failed: false,
        runtime_unavailable: false,
    };
    Ok((trace, step_features, step_choices))
}

/// Prefix-memoized wrapper around [`run_epistemic_episode`]:
/// Because `RWKV-7` state on `task` depends strictly on `(episode_id, chosen_action_prefix)`
/// (never on `ResidualHead` weights directly), any episode whose full prefix path is already in
/// `memo` executes in microseconds with exact bit-for-bit parity; any cache miss falls back cleanly
/// to [`run_epistemic_episode`] and records all visited `(episode_id, prefix)` features.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_epistemic_episode_memoized<B: ScoringBackend>(
    backend: &mut B,
    residual: Option<&ResidualHead>,
    cand_vecs: &[Vec<f32>],
    ep: &TrainEpistemicEpisode,
    mneme_cfg: &MnemePortConfig,
    policy_id: &str,
    attempt_id: &str,
    memo: &mut BTreeMap<(String, Vec<usize>), Vec<f32>>,
) -> Result<EpistemicEpisodeTrace> {
    let task = &ep.public_task;
    let logit_scale = backend.logit_scale();
    let mut state = EpistemicAgentState::default();
    let mut actions = Vec::new();
    let mut prefix: Vec<usize> = Vec::new();
    let mut port = LocalTrainToolPort::new(ep);
    let mut hit_all = true;

    for _step in 0..task.budget.max_steps {
        let Some(features) = memo.get(&(task.episode_id.clone(), prefix.clone())) else {
            hit_all = false;
            break;
        };
        let z0 = backend.project_features(features)?;
        let z_final = if let Some(res) = residual {
            res.forward_f32(&z0, Some("multi_root"))?
        } else {
            z0
        };
        let logits = score_action_logits(&z_final, cand_vecs, logit_scale);
        let chosen = argmax_f32(&logits);
        actions.push(state.to_action(chosen, task));
        prefix.push(chosen);
        if chosen >= 4 {
            break;
        }
        let _ = state.apply_non_terminal(chosen, task, &mut port, mneme_cfg)?;
    }

    if hit_all {
        return Ok(EpistemicEpisodeTrace {
            episode_id: task.episode_id.clone(),
            task_generation: task.task_generation,
            scenario_hash: task.scenario_hash.clone(),
            attempt_id: attempt_id.to_string(),
            policy_id: policy_id.to_string(),
            actions,
            claimed_success: false,
            timed_out: false,
            cancelled: false,
            execution_failed: false,
            runtime_unavailable: false,
        });
    }

    let mut fresh_port = LocalTrainToolPort::new(ep);
    let (trace, step_feats, step_choices) = run_epistemic_episode(
        backend,
        residual,
        cand_vecs,
        task,
        &mut fresh_port,
        mneme_cfg,
        policy_id,
        attempt_id,
    )?;
    let mut rec_prefix = Vec::new();
    for (feat, chosen) in step_feats.into_iter().zip(step_choices) {
        memo.entry((task.episode_id.clone(), rec_prefix.clone()))
            .or_insert(feat);
        rec_prefix.push(chosen);
    }
    Ok(trace)
}

// --------------------------------------------------------------------------- Pure-Binary Self-Rollout (`binary_self_rollout`)

#[derive(Clone, Debug)]
struct PrefixEvalNode {
    obs_sig: String,
    depth: usize,
    commit_pass: [bool; 4],
    next_obs_sig: [Option<String>; 3],
}

/// Enumerate all non-redundant bounded query prefixes (depth `0..=3`, at most `16` prefixes) for one
/// TRAIN episode purely through `LocalTrainToolPort` + black-box `verify_binary_pass` (`0/1` ONLY;
/// ZERO access to `expected_decision`, ZERO heuristics, ZERO oracle labels).
fn enumerate_episode_binary_prefixes(
    ep: &TrainEpistemicEpisode,
    mneme_cfg: &MnemePortConfig,
) -> Result<(Vec<PrefixEvalNode>, usize)> {
    let task = &ep.public_task;
    let mut port = LocalTrainToolPort::new(ep);
    let make_trace = |actions: Vec<EpistemicAction>| EpistemicEpisodeTrace {
        episode_id: task.episode_id.clone(),
        task_generation: task.task_generation,
        scenario_hash: task.scenario_hash.clone(),
        attempt_id: "train-binary-rollout".into(),
        policy_id: "gen0_self_rollout".into(),
        actions,
        claimed_success: false,
        timed_out: false,
        cancelled: false,
        execution_failed: false,
        runtime_unavailable: false,
    };

    let mut nodes = Vec::new();
    let mut rollouts_checked = 0usize;
    let max_depth = task.budget.max_queries.min(3);

    let mut stack: Vec<(usize, EpistemicAgentState, Vec<EpistemicAction>, [bool; 3])> =
        vec![(0, EpistemicAgentState::default(), Vec::new(), [false; 3])];

    while let Some((depth, state, actions, used_queries)) = stack.pop() {
        let obs_sig = state.visible_obs_signature();
        let mut commit_pass = [false; 4];
        for (offset, slot) in commit_pass.iter_mut().enumerate() {
            let commit_idx = 4 + offset;
            let mut cand_actions = actions.clone();
            cand_actions.push(state.to_action(commit_idx, task));
            rollouts_checked += 1;
            *slot = port.verify_binary_pass(&make_trace(cand_actions));
        }

        let mut next_obs_sig: [Option<String>; 3] = [None, None, None];
        if depth < max_depth {
            for (q_idx, next_slot) in next_obs_sig.iter_mut().enumerate() {
                if used_queries[q_idx] {
                    continue;
                }
                let mut child_state = state.clone();
                let mut child_actions = actions.clone();
                child_actions.push(child_state.to_action(q_idx, task));
                let _ = child_state.apply_non_terminal(q_idx, task, &mut port, mneme_cfg)?;
                *next_slot = Some(child_state.visible_obs_signature());
                let mut child_used = used_queries;
                child_used[q_idx] = true;
                stack.push((depth + 1, child_state, child_actions, child_used));
            }
        }

        nodes.push(PrefixEvalNode {
            obs_sig,
            depth,
            commit_pass,
            next_obs_sig,
        });
    }

    Ok((nodes, rollouts_checked))
}

/// Pooled Cross-Episode Pure-Binary Observational Bellman Backup:
///
/// Eliminates single-episode hindsight blind-guess collapse (where 1 lucky blind commit at
/// depth 0 passes 25% of episodes and beats multi-step foraging on log-prob) using STRICTLY
/// black-box `0/1` binary episode outcomes pooled across TRAIN episodes:
///
/// - For each visible observation signature `o` and terminal Commit `c ∈ 4..8`:
///   `Q_pass(o, c) = passes(o, c) / total(o, c)` (so depth-0 blind commit = `0.25`,
///   depth-1 / retracted-depth-2 guess = `0.50`, grounded epistemic commit = `1.00`!).
/// - For each non-terminal query `q ∈ 0..3`:
///   `Q_pass(o, q) = mean_{transitions (o, q) -> o'} V_pass(o')`.
/// - Backward induction from `depth = 3` down to `depth = 0` computes `V_pass(o) = max_a Q_pass(o, a)`
///   and picks the policy-consistent action `a*(o)` maximizing `(Q_pass(o, a), Q_logp(o, a))`,
///   breaking exact pass-rate ties strictly by Gen-0's own expected log-likelihood (minimum KL
///   from Gen-0; ZERO oracle labels, ZERO hand-written rules, ZERO teacher LLM, ZERO gradients!).
pub(crate) fn solve_pure_binary_observational_policy(
    episodes: &[TrainEpistemicEpisode],
    mneme_cfg: &MnemePortConfig,
    gen0_action_logp: &[f64; NUM_EPISTEMIC_ACTIONS],
) -> Result<(BTreeMap<String, usize>, usize)> {
    let mut commit_counts: BTreeMap<String, ([usize; 4], usize)> = BTreeMap::new();
    let mut transitions: BTreeMap<(String, usize), Vec<String>> = BTreeMap::new();
    let mut obs_depth: BTreeMap<String, usize> = BTreeMap::new();
    let mut total_rollouts = 0usize;

    for ep in episodes {
        let (nodes, rollouts) = enumerate_episode_binary_prefixes(ep, mneme_cfg)?;
        total_rollouts += rollouts;

        let mut ep_seen_obs = BTreeSet::new();
        for node in nodes {
            if !ep_seen_obs.insert(node.obs_sig.clone()) {
                continue;
            }
            obs_depth
                .entry(node.obs_sig.clone())
                .and_modify(|d| *d = (*d).max(node.depth))
                .or_insert(node.depth);

            let entry = commit_counts
                .entry(node.obs_sig.clone())
                .or_insert(([0; 4], 0));
            entry.1 += 1;
            for (i, &passed) in node.commit_pass.iter().enumerate() {
                if passed {
                    entry.0[i] += 1;
                }
            }
            for (q_idx, next_opt) in node.next_obs_sig.into_iter().enumerate() {
                if let Some(next_sig) = next_opt {
                    transitions
                        .entry((node.obs_sig.clone(), q_idx))
                        .or_default()
                        .push(next_sig);
                }
            }
        }
    }

    let max_depth = obs_depth.values().copied().max().unwrap_or(0);
    let mut by_depth: Vec<Vec<String>> = vec![Vec::new(); max_depth + 1];
    for (sig, d) in &obs_depth {
        by_depth[*d].push(sig.clone());
    }

    let mut v_pass: BTreeMap<String, f64> = BTreeMap::new();
    let mut v_logp: BTreeMap<String, f64> = BTreeMap::new();
    let mut policy: BTreeMap<String, usize> = BTreeMap::new();

    for depth in (0..=max_depth).rev() {
        for sig in &by_depth[depth] {
            let mut best_action = 4usize;
            let mut best_q_pass = -1.0_f64;
            let mut best_q_logp = f64::NEG_INFINITY;

            if let Some((passes, total)) = commit_counts.get(sig)
                && *total > 0
            {
                for (offset, &p_cnt) in passes.iter().enumerate() {
                    let act = 4 + offset;
                    let q_pass = (p_cnt as f64) / (*total as f64);
                    let q_logp = gen0_action_logp[act];
                    let better = q_pass > best_q_pass + 1e-9
                        || ((q_pass - best_q_pass).abs() <= 1e-9 && q_logp > best_q_logp + 1e-12);
                    if better {
                        best_q_pass = q_pass;
                        best_q_logp = q_logp;
                        best_action = act;
                    }
                }
            }

            for (q_idx, &q_step_lp) in gen0_action_logp.iter().enumerate().take(3) {
                if let Some(next_sigs) = transitions.get(&(sig.clone(), q_idx))
                    && !next_sigs.is_empty()
                {
                    let n = next_sigs.len() as f64;
                    let q_pass: f64 = next_sigs
                        .iter()
                        .map(|ns| v_pass.get(ns).copied().unwrap_or(0.0))
                        .sum::<f64>()
                        / n;
                    let q_logp: f64 = q_step_lp
                        + next_sigs
                            .iter()
                            .map(|ns| v_logp.get(ns).copied().unwrap_or(-100.0))
                            .sum::<f64>()
                            / n;
                    let better = q_pass > best_q_pass + 1e-9
                        || ((q_pass - best_q_pass).abs() <= 1e-9 && q_logp > best_q_logp + 1e-12);
                    if better {
                        best_q_pass = q_pass;
                        best_q_logp = q_logp;
                        best_action = q_idx;
                    }
                }
            }

            v_pass.insert(sig.clone(), best_q_pass);
            v_logp.insert(sig.clone(), best_q_logp);
            policy.insert(sig.clone(), best_action);
        }
    }

    Ok((policy, total_rollouts))
}

/// Replay the observation-consistent pure-binary policy on one TRAIN episode to capture
/// exact GPU RWKV-7 state features `h_t` and Gen-0 `parent_choice` at every visited state `o_t`,
/// verifying the full trajectory passes under the black-box `0/1` binary verifier.
pub(crate) fn capture_observational_binary_trajectory<B: ScoringBackend>(
    backend: &mut B,
    parent_residual: Option<&ResidualHead>,
    cand_vecs: &[Vec<f32>],
    ep: &TrainEpistemicEpisode,
    obs_policy: &BTreeMap<String, usize>,
    mneme_cfg: &MnemePortConfig,
) -> Result<(bool, Vec<StepFeatureRecord>)> {
    let task = &ep.public_task;
    let mut port = LocalTrainToolPort::new(ep);
    let akey = format!("epf:rollout:{}", task.episode_id);
    let logit_scale = backend.logit_scale();

    backend.clear_states();
    let init_ev = EpistemicAgentState::render_initial_event(task);
    backend.ingest_state_text(&akey, &init_ev)?;

    let mut state = EpistemicAgentState::default();
    let mut actions = Vec::new();
    let mut records = Vec::new();

    for _step in 0..task.budget.max_steps {
        let sig = state.visible_obs_signature();
        let Some(&target_action) = obs_policy.get(&sig) else {
            break;
        };
        let suffix = state.render_query_suffix(task);
        let features = backend.read_state_features_with_query(&akey, None, &suffix)?;
        let z0 = backend.project_features(&features)?;
        let z_parent = match parent_residual {
            Some(pr) => pr.forward_f32(&z0, Some("multi_root"))?,
            None => z0,
        };
        let logits = score_action_logits(&z_parent, cand_vecs, logit_scale);
        let parent_choice = argmax_f32(&logits);

        records.push(StepFeatureRecord {
            features,
            parent_choice,
            chosen_action: target_action,
        });
        actions.push(state.to_action(target_action, task));

        if target_action >= 4 {
            break;
        }
        let obs_ev = state.apply_non_terminal(target_action, task, &mut port, mneme_cfg)?;
        backend.ingest_state_text(&akey, &obs_ev)?;
    }

    let trace = EpistemicEpisodeTrace {
        episode_id: task.episode_id.clone(),
        task_generation: task.task_generation,
        scenario_hash: task.scenario_hash.clone(),
        attempt_id: "train-binary-rollout".into(),
        policy_id: "gen0_self_rollout".into(),
        actions,
        claimed_success: false,
        timed_out: false,
        cancelled: false,
        execution_failed: false,
        runtime_unavailable: false,
    };
    let passed = port.verify_binary_pass(&trace);
    Ok((passed, records))
}

// --------------------------------------------------------------------------- Aggregate Summary & Candidate Selection

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EpistemicTrainArmSummary {
    pub policy_id: String,
    pub planned: usize,
    pub accepted: usize,
    pub accepted_rate: f64,
    pub dark_room_stagnation_count: usize,
    pub budget_violations: usize,
    pub retraction_trap_failures: usize,
    pub mean_epistemic_queries_per_solved: Option<f64>,
    pub total_uncertainty_budget_all: u64,
}

pub(crate) fn summarize_train_verdicts(
    policy_id: &str,
    verdicts: &[LocalEpistemicVerdict],
) -> EpistemicTrainArmSummary {
    let planned = verdicts.len();
    let mut accepted = 0usize;
    let mut dark_room = 0usize;
    let mut budget_viol = 0usize;
    let mut retract_trap = 0usize;
    let mut queries_solved = 0usize;
    let mut unc_all = 0u64;
    for v in verdicts {
        if v.accepted {
            accepted += 1;
            queries_solved += v.epistemic_queries_used;
        }
        if v.dark_room_stagnation {
            dark_room += 1;
        }
        if v.budget_violation {
            budget_viol += 1;
        }
        if v.retraction_trap_failure {
            retract_trap += 1;
        }
        unc_all = unc_all.saturating_add(v.uncertainty_budget_used);
    }
    EpistemicTrainArmSummary {
        policy_id: policy_id.to_string(),
        planned,
        accepted,
        accepted_rate: if planned == 0 {
            0.0
        } else {
            accepted as f64 / planned as f64
        },
        dark_room_stagnation_count: dark_room,
        budget_violations: budget_viol,
        retraction_trap_failures: retract_trap,
        mean_epistemic_queries_per_solved: if accepted == 0 {
            None
        } else {
            Some(queries_solved as f64 / accepted as f64)
        },
        total_uncertainty_budget_all: unc_all,
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EpistemicSlotSpec {
    pub slot: usize,
    pub rank: usize,
    pub ridge_lambda: f64,
    #[serde(default = "default_target_type_str")]
    pub target_type: String,
    #[serde(default = "default_reweight_passes")]
    pub reweight_passes: usize,
    #[serde(default = "default_w_ok")]
    pub w_ok: f64,
    /// Continual stacking: additive delta rank on top of `--parent-residual-dir`
    /// (`rank` must equal `parent.rank + additive_delta_rank`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub additive_delta_rank: Option<usize>,
    /// Continual stacking: Task A TRAIN anchor-row weight multiplier (`w_ok * weight`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub task_a_anchor_weight: Option<f64>,
}

fn default_target_type_str() -> String {
    "v_minus_z0".to_string()
}

fn default_reweight_passes() -> usize {
    3
}

fn default_w_ok() -> f64 {
    3.0
}

pub fn default_epistemic_slots() -> Vec<EpistemicSlotSpec> {
    let mut slots = Vec::new();
    let mut idx = 0usize;
    for rank in [4usize, 8usize] {
        for lam in [1e-4_f64, 1e-3_f64, 1e-2_f64] {
            slots.push(EpistemicSlotSpec {
                slot: idx,
                rank,
                ridge_lambda: lam,
                target_type: "v_minus_z0".to_string(),
                reweight_passes: 3,
                w_ok: 3.0,
                additive_delta_rank: None,
                task_a_anchor_weight: None,
            });
            idx += 1;
        }
    }
    slots
}

/// Wave J continual slots: `task_a_anchor_weight ∈ {1, 3, 10} × lam ∈ {1e-4, 1e-3}`,
/// `rank = parent_rank + 8` (`= 20` on `binary_child_2`), `reweight_passes = 3`.
pub fn default_continual_slots(parent_rank: usize) -> Vec<EpistemicSlotSpec> {
    let adr = crate::continual_multitask::CONTINUAL_ADDITIVE_DELTA_RANK;
    let mut slots = Vec::new();
    let mut idx = 0usize;
    for aw in [1.0_f64, 3.0, 10.0] {
        for lam in [1e-4_f64, 1e-3_f64] {
            slots.push(EpistemicSlotSpec {
                slot: idx,
                rank: parent_rank + adr,
                ridge_lambda: lam,
                target_type: "v_minus_z0".to_string(),
                reweight_passes: 3,
                w_ok: 3.0,
                additive_delta_rank: Some(adr),
                task_a_anchor_weight: Some(aw),
            });
            idx += 1;
        }
    }
    slots
}

// --------------------------------------------------------------------------- Stage 1: `prepare`

/// Generate and freeze the zero-overlap epistemic-foraging TRAIN pool (`N = 128` by default)
/// + staged frozen parent `projection.{safetensors,json}` under `root/`.
pub fn prepare_epistemic_round(
    root: &Path,
    parent_dir: &Path,
    cohort_seeds: &[u64],
    episodes_per_cohort: usize,
) -> Result<Value> {
    prepare_epistemic_round_with(root, parent_dir, cohort_seeds, episodes_per_cohort, None)
}

/// Wave J continual multi-task prepare options.
#[derive(Clone, Debug)]
pub struct PrepareContinualOptions {
    /// Promoted Task A parent residual dir (`context_residual.{safetensors,json}`).
    pub parent_residual_dir: PathBuf,
    /// Saved Task A TRAIN-only capture dir used for retention anchors + Task A TRAIN eval.
    pub task_a_train_dir: PathBuf,
    /// TRAIN split id (e.g. `epistemic-foraging-train-continual-r1`).
    pub train_split_id: String,
}

/// Stage the Task A parent residual under `root/parent_residual/` and return its provenance.
fn stage_parent_residual(root: &Path, parent_residual_dir: &Path) -> Result<(ResidualHead, Value)> {
    let src_w = parent_residual_dir.join("context_residual.safetensors");
    let src_m = parent_residual_dir.join("context_residual.json");
    if !src_w.is_file() || !src_m.is_file() {
        bail!(
            "parent_residual_dir {} missing context_residual.{{safetensors,json}}",
            parent_residual_dir.display()
        );
    }
    let staged = root.join("parent_residual");
    fs::create_dir_all(&staged)?;
    fs::copy(&src_w, staged.join("context_residual.safetensors"))?;
    fs::copy(&src_m, staged.join("context_residual.json"))?;
    let head = load_compiled_residual(&staged, None)?
        .ok_or_else(|| anyhow::anyhow!("failed to load staged parent residual"))?;
    if head.routes != vec!["multi_root".to_string()] {
        bail!(
            "continual stacking requires a single shared multi_root parent route, got {:?}",
            head.routes
        );
    }
    let meta: Value =
        serde_json::from_str(&fs::read_to_string(staged.join("context_residual.json"))?)?;
    let prov = json!({
        "residual_weights_sha256": sha256_file(&staged.join("context_residual.safetensors"))?,
        "residual_state_sha256": residual_state_sha256(&head)?,
        "rank": head.rank,
        "routes": head.routes,
        "generation": meta.get("generation").cloned().unwrap_or(Value::Null),
    });
    Ok((head, prov))
}

/// Load the staged Task A parent residual (verifying the plan-pinned SHA-256) for `train`.
pub fn load_staged_parent_residual(
    root: &Path,
) -> Result<Option<(ResidualHead, String, Option<usize>)>> {
    let plan: Value = serde_json::from_str(&fs::read_to_string(root.join("plan.json"))?)?;
    let Some(pr) = plan.get("continual").and_then(|c| c.get("parent_residual")) else {
        return Ok(None);
    };
    let exp_w = pr["residual_weights_sha256"]
        .as_str()
        .ok_or_else(|| anyhow::anyhow!("plan continual.parent_residual missing weights sha"))?;
    let head = load_compiled_residual(&root.join("parent_residual"), Some(exp_w))?
        .ok_or_else(|| anyhow::anyhow!("missing staged parent_residual"))?;
    let state_sha = residual_state_sha256(&head)?;
    if pr["residual_state_sha256"].as_str() != Some(state_sha.as_str()) {
        bail!("staged parent residual state SHA-256 mismatch vs plan.json");
    }
    let generation = pr["generation"].as_u64().map(|g| g as usize);
    Ok(Some((head, state_sha, generation)))
}

pub fn prepare_epistemic_round_with(
    root: &Path,
    parent_dir: &Path,
    cohort_seeds: &[u64],
    episodes_per_cohort: usize,
    continual: Option<&PrepareContinualOptions>,
) -> Result<Value> {
    fs::create_dir_all(root)?;
    let staged_parent = root.join("parent");
    fs::create_dir_all(&staged_parent)?;

    let proj_dir = if parent_dir
        .join("policy")
        .join("projection.safetensors")
        .is_file()
    {
        parent_dir.join("policy")
    } else {
        parent_dir.to_path_buf()
    };
    let src_wt = proj_dir.join("projection.safetensors");
    let src_meta = proj_dir.join("projection.json");
    if !src_wt.is_file() || !src_meta.is_file() {
        bail!(
            "parent_dir {} missing projection.{{safetensors,json}}",
            proj_dir.display()
        );
    }
    fs::copy(&src_wt, staged_parent.join("projection.safetensors"))?;
    fs::copy(&src_meta, staged_parent.join("projection.json"))?;
    let parent_proj_sha = sha256_file(&staged_parent.join("projection.safetensors"))?;

    let split_id = continual.map_or(EPISTEMIC_TRAIN_SPLIT_ID, |c| c.train_split_id.as_str());
    let episodes =
        generate_epistemic_train_pool_for_split(split_id, cohort_seeds, episodes_per_cohort)?;
    let pool_dir = root.join("pool");
    fs::create_dir_all(&pool_dir)?;
    let mut jsonl = String::new();
    for ep in &episodes {
        jsonl.push_str(&serde_json::to_string(ep)?);
        jsonl.push('\n');
    }
    let pool_path = pool_dir.join("train_episodes.jsonl");
    fs::write(&pool_path, &jsonl)?;
    let pool_sha = sha256_file(&pool_path)?;

    let continual_block = match continual {
        None => None,
        Some(c) => {
            let (parent_head, parent_prov) = stage_parent_residual(root, &c.parent_residual_dir)?;
            crate::gen3_diag::assert_not_val_path(&c.task_a_train_dir, "task_a_train_dir")?;
            let a_dec = c.task_a_train_dir.join("all-decisions.json");
            let a_feat = c.task_a_train_dir.join("input-features.safetensors");
            let a_pool = c.task_a_train_dir.join("pool").join("pool.jsonl");
            if !a_dec.is_file() || !a_feat.is_file() || !a_pool.is_file() {
                bail!(
                    "task_a_train_dir {} missing all-decisions.json / input-features.safetensors / pool/pool.jsonl",
                    c.task_a_train_dir.display()
                );
            }
            let slots = default_continual_slots(parent_head.rank);
            Some(json!({
                "mode": "continual_multitask_additive_rank",
                "shared_route": crate::continual_multitask::CONTINUAL_SHARED_ROUTE,
                "task_id_routing": false,
                "train_split_id": split_id,
                "parent_residual": parent_prov,
                "additive_delta_rank": crate::continual_multitask::CONTINUAL_ADDITIVE_DELTA_RANK,
                "unified_rank": parent_head.rank + crate::continual_multitask::CONTINUAL_ADDITIVE_DELTA_RANK,
                "task_a_train": {
                    "train_dir_name": c.task_a_train_dir.file_name().map(|s| s.to_string_lossy().to_string()),
                    "all_decisions_sha256": sha256_file(&a_dec)?,
                    "input_features_sha256": sha256_file(&a_feat)?,
                    "pool_sha256": sha256_file(&a_pool)?,
                    "val_reads": 0,
                },
                "slots": slots,
            }))
        }
    };

    let plan = json!({
        "format": "rwkv-clm-epistemic-foraging-plan/1",
        "task_family": EPISTEMIC_FAMILY_ID,
        "phenomenal_consciousness_claim": PHENOMENAL_CONSCIOUSNESS_CLAIM,
        "parent_projection_sha256": parent_proj_sha,
        "cohort_seeds": cohort_seeds,
        "episodes_per_cohort": episodes_per_cohort,
        "total_train_episodes": episodes.len(),
        "train_pool_sha256": pool_sha,
        "slots": default_epistemic_slots(),
        "governance": {
            "oracle_labels_used": 0,
            "hand_written_heuristics": 0,
            "teacher_calls": 0,
            "optimizer_updates": 0,
            "pure_binary_self_rollout": true,
            "mneme_workspace_schema": MNEME_WORKSPACE_BUNDLE_SCHEMA,
        }
    });
    let mut plan = plan;
    if let Some(cb) = continual_block {
        plan["slots"] = cb["slots"].clone();
        plan["continual"] = cb;
    }
    fs::write(
        root.join("plan.json"),
        serde_json::to_string_pretty(&plan)? + "\n",
    )?;
    Ok(plan)
}

pub fn load_train_episodes(root: &Path) -> Result<Vec<TrainEpistemicEpisode>> {
    let raw = fs::read_to_string(root.join("pool").join("train_episodes.jsonl"))
        .with_context(|| format!("read {}/pool/train_episodes.jsonl", root.display()))?;
    let mut eps = Vec::new();
    for line in raw.lines() {
        if !line.trim().is_empty() {
            eps.push(serde_json::from_str(line)?);
        }
    }
    Ok(eps)
}

// --------------------------------------------------------------------------- Stage 2: `train` (Gen-0 Capture + Pure-Binary Rollout + Compile + Select)

/// Execute the complete pure-binary Gen-0 -> Gen-1 training loop on epistemic-foraging TRAIN:
/// 1. Pre-embed the 8 canonical epistemic-foraging actions via frozen `Qwen3-8B` + `ActionHead`.
/// 2. Evaluate Gen-0 (`ResidualHead = None`) on all TRAIN episodes.
/// 3. Run pure-binary self-rollout (`0` oracle labels, `0` heuristics, `0` teacher, `0` gradients)
///    on every failed TRAIN episode using RWKV-7 snapshots + black-box binary `0/1` verification.
/// 4. Compile all 6 candidate `ResidualHead` slots (`rank ∈ {4, 8} × lam ∈ {1e-4, 1e-3, 1e-2}`)
///    via `rsi_compiler::compile_role_residual_head` (`reweight_passes = 3`, `anchor_target = "zero"`).
/// 5. Evaluate every compiled slot on TRAIN and select the best candidate strictly enforcing
///    `dark_room_stagnation == 0` and `budget_violations == 0`, freezing `SELECTED.json` + SHA-256!
pub fn train_epistemic_round<B: ScoringBackend>(
    root: &Path,
    backend: &mut B,
    slots: &[EpistemicSlotSpec],
    mneme_cfg: &MnemePortConfig,
    max_expanded_states: usize,
) -> Result<Value> {
    train_epistemic_round_with(root, backend, slots, mneme_cfg, max_expanded_states, None)
}

/// Wave J continual multi-task TRAIN options: the Task A parent residual (Gen-0 for Task B) and
/// optional Task A TRAIN-only retention anchors merged into the SAME `multi_root` compilation.
pub struct ContinualTrainOptions {
    pub parent_residual: ResidualHead,
    pub parent_residual_sha256: String,
    pub parent_generation: Option<usize>,
    pub task_a: Option<crate::continual_multitask::TaskAAnchorSet>,
    /// Default Task A anchor weight for slots without `task_a_anchor_weight`.
    pub default_task_a_anchor_weight: f64,
}

/// Same pure-binary loop as [`train_epistemic_round`]; with `continual = Some(..)` the Gen-0
/// policy is `parent_residual` (Task A `binary_child_2`), every slot compiles
/// `W_unified = W_parent + trunc(ΔW, additive_delta_rank)` on the single shared `multi_root`
/// route with Task A TRAIN anchors, and every slot is additionally scored on Task A TRAIN
/// decision-level retention + exact solo drift. Continual mode writes `TRAIN_SLOTS.json`
/// (final selection happens in `select-continual` after episode-level Task A TRAIN evals).
pub fn train_epistemic_round_with<B: ScoringBackend>(
    root: &Path,
    backend: &mut B,
    slots: &[EpistemicSlotSpec],
    mneme_cfg: &MnemePortConfig,
    max_expanded_states: usize,
    continual: Option<ContinualTrainOptions>,
) -> Result<Value> {
    let t_start = Instant::now();
    let parent_res: Option<&ResidualHead> = continual.as_ref().map(|c| &c.parent_residual);
    let gen0_policy_id = if parent_res.is_some() {
        "gen0_parent_residual"
    } else {
        "gen0_root"
    };
    let episodes = load_train_episodes(root)?;
    if episodes.is_empty() {
        bail!("no TRAIN episodes found in {}", root.display());
    }

    let proj_head = backend
        .projection_head()
        .cloned()
        .or_else(|| {
            ProjectionHead::load_dir(&root.join("parent"))
                .ok()
                .map(|(h, _)| h)
        })
        .ok_or_else(|| anyhow::anyhow!("missing ProjectionHead for epistemic-foraging train"))?;

    // 1. Pre-embed all 8 canonical candidate actions once via frozen Qwen3-8B + ActionHead.
    let cand_texts = epistemic_candidate_texts();
    let cand_vecs = backend.encode_texts(&cand_texts)?;
    if cand_vecs.len() != NUM_EPISTEMIC_ACTIONS {
        bail!(
            "expected {NUM_EPISTEMIC_ACTIONS} candidate vectors, got {}",
            cand_vecs.len()
        );
    }

    let cand_meta: Vec<Value> = epistemic_candidate_kinds()
        .iter()
        .zip(cand_texts.iter())
        .map(|(k, t)| json!({"kind": k, "description": t, "args": {}}))
        .collect();
    let cand_vecs_json: Vec<Value> = cand_vecs
        .iter()
        .map(|v| Value::Array(v.iter().map(|&x| json!(x)).collect()))
        .collect();

    // 2. Evaluate Gen-0 on TRAIN, compute Gen-0 mean action log-probs for tie-breaking,
    //    then run pooled cross-episode observational pure-binary Bellman backup (`0` oracle labels,
    //    `0` heuristics, `0` teacher LLM, `0` gradients!).
    let _ = max_expanded_states;
    let mut gen0_verdicts = Vec::with_capacity(episodes.len());
    let mut gen0_logp_sum = [0.0_f64; NUM_EPISTEMIC_ACTIONS];
    let mut gen0_logp_count = 0usize;
    let logit_scale = backend.logit_scale();
    let mut failed_episodes = 0usize;

    for ep in &episodes {
        let mut port = LocalTrainToolPort::new(ep);
        let (trace, step_feats, _step_choices) = run_epistemic_episode(
            backend,
            parent_res,
            &cand_vecs,
            &ep.public_task,
            &mut port,
            mneme_cfg,
            gen0_policy_id,
            "train-gen0",
        )?;
        for feat in &step_feats {
            let z0 = backend.project_features(feat)?;
            let z_parent = match parent_res {
                Some(pr) => pr.forward_f32(&z0, Some("multi_root"))?,
                None => z0,
            };
            let logits = score_action_logits(&z_parent, &cand_vecs, logit_scale);
            let lps = log_softmax_f64(&logits);
            for (acc, lp) in gen0_logp_sum.iter_mut().zip(lps.iter()) {
                *acc += *lp;
            }
            gen0_logp_count += 1;
        }
        let verdict = evaluate_train_trace(ep, &trace);
        if !verdict.accepted {
            failed_episodes += 1;
        }
        gen0_verdicts.push(verdict);
    }

    let mut gen0_mean_logp = [-2.08_f64; NUM_EPISTEMIC_ACTIONS];
    if gen0_logp_count > 0 {
        for (slot, &sum) in gen0_mean_logp.iter_mut().zip(gen0_logp_sum.iter()) {
            *slot = sum / (gen0_logp_count as f64);
        }
    }

    let (obs_policy, total_rollouts) =
        solve_pure_binary_observational_policy(&episodes, mneme_cfg, &gen0_mean_logp)?;

    // Capture exact GPU RWKV-7 state features along the observation-consistent pure-binary
    // trajectories across all TRAIN episodes (never relying on lucky blind-commit passes!).
    let mut decisions_map: BTreeMap<String, Value> = BTreeMap::new();
    let mut features_map: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    let mut episodes_rescued = 0usize;
    let mut step_counter = 0usize;

    for (ep, gen0_v) in episodes.iter().zip(gen0_verdicts.iter()) {
        let (passed, recs) = capture_observational_binary_trajectory(
            backend,
            parent_res,
            &cand_vecs,
            ep,
            &obs_policy,
            mneme_cfg,
        )?;
        if !passed {
            continue;
        }
        if !gen0_v.accepted {
            episodes_rescued += 1;
        }
        for (sidx, rec) in recs.into_iter().enumerate() {
            let dkey = format!("{}:s{sidx}:{step_counter}", ep.public_task.episode_id);
            step_counter += 1;
            let is_already_correct = rec.parent_choice == rec.chosen_action;
            let mut sr_pass = vec![0i64; NUM_EPISTEMIC_ACTIONS];
            if !is_already_correct {
                sr_pass[rec.chosen_action] = 1;
            }
            features_map.insert(dkey.clone(), rec.features);
            decisions_map.insert(
                dkey.clone(),
                json!({
                    "split": "train",
                    "condition": "multi",
                    "team_size": 2,
                    "episode_uid": ep.public_task.episode_id,
                    "agent": "forager",
                    "actor": "worker",
                    "input_feature_key": dkey,
                    "view": {
                        "actor": "worker",
                        "peers": [ep.public_task.peer_id],
                    },
                    "packet": {
                        "facts": [
                            {"key": "task.origin", "value": "root"}
                        ]
                    },
                    "candidates": cand_meta,
                    "vectors": cand_vecs_json,
                    "choice": rec.parent_choice,
                    "episode_all_correct": is_already_correct,
                    "binary_outcome": {
                        "self_rollout_pass": sr_pass,
                    }
                }),
            );
        }
    }

    let gen0_summary = summarize_train_verdicts(gen0_policy_id, &gen0_verdicts);

    // Persist capture artifacts (`all-decisions.json`, `input-features.safetensors`, `CAPTURE_SUMMARY.json`).
    let mut st_tensors = BTreeMap::new();
    for (k, v) in &features_map {
        st_tensors.insert(k.clone(), TensorData::from_f32(vec![v.len()], v)?);
    }
    SafeTensorsFile::save(&root.join("input-features.safetensors"), &st_tensors)?;
    fs::write(
        root.join("all-decisions.json"),
        serde_json::to_string(&decisions_map)?,
    )?;

    // Continual mode: merge Task A TRAIN-only anchors into the SAME compile map (one route).
    let task_b_decisions = decisions_map.len();
    let (mut compile_decisions, mut compile_features) = (decisions_map, features_map);
    let task_a_set = continual.as_ref().and_then(|c| c.task_a.as_ref());
    if let Some(ta) = task_a_set {
        for (k, v) in &ta.decisions {
            if compile_decisions.insert(k.clone(), v.clone()).is_some() {
                bail!("Task A anchor key collision {k:?}");
            }
        }
        for (k, v) in &ta.features {
            compile_features.insert(k.clone(), v.clone());
        }
    }

    // 3. Compile all candidate ResidualHead slots via pure-Rust `rsi-compiler` (`0` gradients, `0` teacher).
    let mut slot_reports = Vec::new();
    let mut best_slot_idx: Option<usize> = None;
    let mut best_key: Option<(usize, usize, i64, i64)> = None; // (accepted, -retract_trap, -unc, -frob_scaled)

    for spec in slots {
        let cand_dir = root.join(format!("candidate-{}", spec.slot));
        fs::create_dir_all(&cand_dir)?;
        let target_type = match spec.target_type.as_str() {
            "v_minus_vc" => TargetType::VMinusVc,
            _ => TargetType::VMinusZ0,
        };
        let slot_anchor_weight = continual.as_ref().map(|c| {
            spec.task_a_anchor_weight
                .unwrap_or(c.default_task_a_anchor_weight)
        });
        if let (Some(ta), Some(w)) = (task_a_set, slot_anchor_weight) {
            ta.apply_anchor_weight(&mut compile_decisions, w)?;
        }
        if continual.is_some() && spec.additive_delta_rank.is_none() {
            bail!(
                "continual slot {} requires additive_delta_rank (lossless additive-rank stacking)",
                spec.slot
            );
        }
        let cfg = CompileConfig {
            routes: vec!["multi_root".into()],
            rank: Some(spec.rank),
            additive_delta_rank: if continual.is_some() {
                spec.additive_delta_rank
            } else {
                None
            },
            parent_residual_sha256: continual.as_ref().map(|c| c.parent_residual_sha256.clone()),
            parent_generation: continual.as_ref().and_then(|c| c.parent_generation),
            ridge_lambda: spec.ridge_lambda,
            w_ok: spec.w_ok,
            w_fail: 1.0,
            target_source: TargetSource::BinarySelfRollout,
            target_type,
            anchor_target: AnchorTarget::Zero,
            anchor_scope: Some(AnchorScope::OkOnly),
            binary_target_mode: BinaryTargetMode::SelfRollout,
            ep_norm: EpNorm::SqrtInv,
            reweight_passes: spec.reweight_passes,
            orth_dw_k: 0,
            out_dir: Some(cand_dir.clone()),
            parent_projection_sha256: Some(proj_head.sha256.clone()),
            ..CompileConfig::default()
        };

        let compiled = compile_role_residual_head(
            &proj_head,
            &compile_decisions,
            Some(&compile_features),
            &[],
            None,
            parent_res,
            &cfg,
        )?;
        let res_head = compiled.head;
        let res_sha = residual_state_sha256(&res_head)?;
        let res_weights_sha = sha256_file(&cand_dir.join("context_residual.safetensors"))?;
        let route_fit = compiled
            .receipt
            .get("per_route_stats")
            .or_else(|| compiled.receipt.get("per_route_fit"))
            .and_then(|m| m.get("multi_root"))
            .cloned()
            .unwrap_or(Value::Null);
        let frob = route_fit
            .get("frobenius_norm")
            .and_then(Value::as_f64)
            .unwrap_or(0.0);
        let delta_frob = route_fit
            .get("delta_frobenius_norm")
            .and_then(Value::as_f64)
            .unwrap_or(frob);
        let task_a_retention = match (task_a_set, parent_res) {
            (Some(ta), Some(pr)) => Some(
                crate::continual_multitask::evaluate_task_a_decision_retention(pr, &res_head, ta)?,
            ),
            _ => None,
        };
        if res_head.routes != vec!["multi_root".to_string()] {
            bail!(
                "compiled slot {} has routes {:?} (single shared multi_root required)",
                spec.slot,
                res_head.routes
            );
        }

        // 4. Evaluate compiled candidate live on all N=128 TRAIN episodes.
        let mut cand_verdicts = Vec::with_capacity(episodes.len());
        for ep in &episodes {
            let mut port = LocalTrainToolPort::new(ep);
            let (trace, _, _) = run_epistemic_episode(
                backend,
                Some(&res_head),
                &cand_vecs,
                &ep.public_task,
                &mut port,
                mneme_cfg,
                &format!("candidate_{}", spec.slot),
                "train-eval",
            )?;
            cand_verdicts.push(evaluate_train_trace(ep, &trace));
        }
        let summary = summarize_train_verdicts(&format!("candidate_{}", spec.slot), &cand_verdicts);

        // Strict eligibility: Dark-Room stagnation == 0 AND budget_violations == 0!
        // Continual mode additionally requires retraction_trap_failures == 0 and exact Task A
        // solo drift 0.0 (final Task A episode-level gate lives in `select-continual`).
        let continual_ok = continual.is_none()
            || (summary.retraction_trap_failures == 0
                && task_a_retention
                    .as_ref()
                    .is_none_or(|r| r.solo_drift_max_f64 == 0.0));
        let eligible = summary.dark_room_stagnation_count == 0
            && summary.budget_violations == 0
            && summary.accepted > gen0_summary.accepted
            && continual_ok;
        if eligible {
            let key = (
                summary.accepted,
                episodes
                    .len()
                    .saturating_sub(summary.retraction_trap_failures),
                -(summary.total_uncertainty_budget_all as i64),
                -((frob * 1000.0) as i64),
            );
            if best_key.is_none_or(|cur| key > cur) {
                best_key = Some(key);
                best_slot_idx = Some(spec.slot);
            }
        }

        let mut report = json!({
            "slot": spec.slot,
            "rank": spec.rank,
            "ridge_lambda": spec.ridge_lambda,
            "target_type": spec.target_type,
            "reweight_passes": spec.reweight_passes,
            "residual_state_sha256": res_sha,
            "residual_weights_sha256": res_weights_sha,
            "frobenius_norm": frob,
            "eligible": eligible,
            "train": summary,
            "net_vs_gen0": (summary.accepted as isize) - (gen0_summary.accepted as isize),
            "teacher_calls": 0,
            "optimizer_updates": 0,
        });
        if continual.is_some() {
            report["additive_delta_rank"] = json!(spec.additive_delta_rank);
            report["task_a_anchor_weight"] = json!(slot_anchor_weight);
            report["delta_frobenius_norm"] = json!(delta_frob);
            report["routes"] = json!(res_head.routes);
            report["per_route_fit"] = route_fit.clone();
            report["task_a_decision_retention"] = json!(task_a_retention);
        }
        fs::write(
            cand_dir.join("train_eval.json"),
            serde_json::to_string_pretty(&report)? + "\n",
        )?;
        slot_reports.push(report);
    }

    let selected = best_slot_idx.and_then(|s| {
        slot_reports
            .iter()
            .find(|r| r["slot"].as_u64() == Some(s as u64))
            .cloned()
    });

    let elapsed_sec = t_start.elapsed().as_secs_f64();
    if let Some(ref c) = continual {
        let doc = json!({
            "format": "rwkv-clm-continual-multitask-train-slots/1",
            "task_family_b": EPISTEMIC_FAMILY_ID,
            "phenomenal_consciousness_claim": PHENOMENAL_CONSCIOUSNESS_CLAIM,
            "backend": backend.backend_name(),
            "parent_projection_sha256": proj_head.sha256,
            "parent_residual_sha256": c.parent_residual_sha256,
            "parent_residual_rank": c.parent_residual.rank,
            "shared_route": crate::continual_multitask::CONTINUAL_SHARED_ROUTE,
            "task_id_routing": false,
            "train_episodes": episodes.len(),
            "gen0_train": gen0_summary,
            "failed_episodes": failed_episodes,
            "episodes_rescued_pure_binary": episodes_rescued,
            "total_binary_rollouts": total_rollouts,
            "task_b_decisions_captured": task_b_decisions,
            "task_a_anchors": task_a_set.map(|t| t.provenance()),
            "slots": slot_reports,
            "train_stage_best_slot_task_b_only": best_slot_idx,
            "elapsed_seconds": elapsed_sec,
            "oracle_labels_used": 0,
            "hand_written_heuristics": 0,
            "teacher_calls": 0,
            "optimizer_updates": 0,
            "task_a_val_reads": 0,
            "mneme_workspace_schema": MNEME_WORKSPACE_BUNDLE_SCHEMA,
        });
        fs::write(
            root.join("TRAIN_SLOTS.json"),
            serde_json::to_string_pretty(&doc)? + "\n",
        )?;
        return Ok(doc);
    }
    let selection_doc = json!({
        "format": "rwkv-clm-epistemic-foraging-selection/1",
        "task_family": EPISTEMIC_FAMILY_ID,
        "phenomenal_consciousness_claim": PHENOMENAL_CONSCIOUSNESS_CLAIM,
        "backend": backend.backend_name(),
        "parent_projection_sha256": proj_head.sha256,
        "train_episodes": episodes.len(),
        "gen0_train": gen0_summary,
        "failed_episodes": failed_episodes,
        "episodes_rescued_pure_binary": episodes_rescued,
        "total_binary_rollouts": total_rollouts,
        "decisions_captured": task_b_decisions,
        "slots": slot_reports,
        "selected_slot": best_slot_idx,
        "selected": selected,
        "elapsed_seconds": elapsed_sec,
        "oracle_labels_used": 0,
        "hand_written_heuristics": 0,
        "teacher_calls": 0,
        "optimizer_updates": 0,
        "mneme_workspace_schema": MNEME_WORKSPACE_BUNDLE_SCHEMA,
    });
    fs::write(
        root.join("SELECTED.json"),
        serde_json::to_string_pretty(&selection_doc)? + "\n",
    )?;
    Ok(selection_doc)
}

// --------------------------------------------------------------------------- Stage 3: `eval-lockbox` (Blind Single-Use Consumption!)

fn scan_forbidden_json_keys(val: &Value, path: &str) -> Result<()> {
    match val {
        Value::Object(map) => {
            for (k, v) in map {
                if FORBIDDEN_PUBLIC_KEYS.contains(&k.as_str()) {
                    bail!("leakage firewall: forbidden key {k:?} in public tasks at {path}");
                }
                scan_forbidden_json_keys(v, &format!("{path}.{k}"))?;
            }
        }
        Value::Array(items) => {
            for (i, item) in items.iter().enumerate() {
                scan_forbidden_json_keys(item, &format!("{path}[{i}]"))?;
            }
        }
        _ => {}
    }
    Ok(())
}

/// Verify stripped `environment-lab.epistemic-public-tasks.v1` JSON has `expected: {}` on every
/// episode and zero leaked sealed keys.
pub fn verify_epistemic_public_tasks_doc(doc: &Value) -> Result<Vec<PublicEpistemicTask>> {
    let schema = doc.get("schema_version").and_then(Value::as_str);
    if schema != Some(EPISTEMIC_PUBLIC_TASKS_SCHEMA) {
        bail!(
            "unsupported epistemic public_tasks schema {:?} (expected {:?})",
            schema,
            EPISTEMIC_PUBLIC_TASKS_SCHEMA
        );
    }
    scan_forbidden_json_keys(doc, "$")?;
    let eps_val = doc
        .get("episodes")
        .and_then(Value::as_array)
        .ok_or_else(|| anyhow::anyhow!("public_tasks missing episodes array"))?;
    if eps_val.is_empty() {
        bail!("public_tasks episodes array is empty");
    }
    let mut tasks = Vec::with_capacity(eps_val.len());
    for (idx, ep) in eps_val.iter().enumerate() {
        let exp = ep
            .get("expected")
            .and_then(Value::as_object)
            .ok_or_else(|| anyhow::anyhow!("episodes[{idx}] missing `expected` object"))?;
        if !exp.is_empty() {
            bail!("leakage firewall: episodes[{idx}] has non-empty `expected` map");
        }
        let task: PublicEpistemicTask = serde_json::from_value(ep.clone())?;
        tasks.push(task);
    }
    Ok(tasks)
}

pub struct EpistemicLockboxEvalConfig<'a> {
    pub population_dir: &'a Path,
    pub sealed_dir: &'a Path,
    pub lockbox_ledger: &'a Path,
    pub child_residual_dir: &'a Path,
    pub out_dir: &'a Path,
    pub attempt_id: &'a str,
    pub envlab_bin: Option<&'a Path>,
    pub mneme_cfg: &'a MnemePortConfig,
    /// Optional parent residual (continual stacking: parent arm = Task A `binary_child_2`).
    pub parent_residual_dir: Option<&'a Path>,
}

/// Resolve the single sealed lockbox id from an `environment-lab.lockbox-ledger.v1` file
/// (falls back to `envlab-epistemic-foraging-lockbox-v1` for legacy ledgers).
pub fn resolve_epistemic_lockbox_id(ledger_path: &Path) -> Result<String> {
    let raw = fs::read_to_string(ledger_path)
        .with_context(|| format!("read lockbox ledger {}", ledger_path.display()))?;
    let doc: Value = serde_json::from_str(&raw)?;
    let entries = doc.get("entries").and_then(Value::as_object);
    match entries {
        Some(m) if m.len() == 1 => {
            let (k, v) = m.iter().next().expect("len == 1");
            Ok(v.get("lockbox_id")
                .and_then(Value::as_str)
                .unwrap_or(k.as_str())
                .to_string())
        }
        Some(m) if m.len() > 1 => bail!(
            "lockbox ledger {} has {} entries; expected exactly one",
            ledger_path.display(),
            m.len()
        ),
        _ => Ok(EPISTEMIC_LOCKBOX_ID.to_string()),
    }
}

/// Evaluate Gen-0 (`parent`) and Gen-1 (`child`) purely in Rust on stripped
/// `envlab-epistemic-foraging-lockbox-v1` (`expected: {}`), grade ONCE via
/// `environment-lab grade-epistemic-foraging-submission`, verify 2nd replay refusal (`rc = 1`),
/// and read ONLY aggregate `aggregate_verdict.json` & `receipt.json`!
pub fn evaluate_and_grade_epistemic_lockbox<B: ScoringBackend>(
    backend: &mut B,
    cfg: &EpistemicLockboxEvalConfig<'_>,
) -> Result<Value> {
    let t_start = Instant::now();
    fs::create_dir_all(cfg.out_dir)?;

    let envlab_bin = match cfg.envlab_bin {
        Some(p) => p.to_path_buf(),
        None => discover_envlab_bin(None, Path::new(".")).ok_or_else(|| {
            anyhow::anyhow!("cannot locate environment-lab binary; pass --envlab-bin")
        })?,
    };

    // 1. Export stripped public tasks via `environment-lab export-epistemic-foraging-tasks`.
    let export_dir = cfg.out_dir.join("exported_tasks");
    if export_dir.exists() {
        bail!(
            "refusing to overwrite existing export dir {}",
            export_dir.display()
        );
    }
    let exp_out = Command::new(&envlab_bin)
        .args([
            "export-epistemic-foraging-tasks",
            "--population-dir",
            &cfg.population_dir.display().to_string(),
            "--out-dir",
            &export_dir.display().to_string(),
        ])
        .output()
        .with_context(|| {
            format!(
                "invoke {} export-epistemic-foraging-tasks",
                envlab_bin.display()
            )
        })?;
    if !exp_out.status.success() {
        bail!(
            "export-epistemic-foraging-tasks failed (rc={:?}): {}",
            exp_out.status.code(),
            String::from_utf8_lossy(&exp_out.stderr)
        );
    }
    if !export_dir.join("COMPLETE").is_file() {
        bail!("export-epistemic-foraging-tasks missing COMPLETE marker");
    }

    // 2. Verify zero-leak stripped tasks (`expected: {}`).
    let tasks_raw = fs::read_to_string(export_dir.join("tasks.json"))?;
    let tasks_doc: Value = serde_json::from_str(&tasks_raw)?;
    let tasks = verify_epistemic_public_tasks_doc(&tasks_doc)?;
    let lockbox_id = resolve_epistemic_lockbox_id(cfg.lockbox_ledger)?;
    let population_id = tasks_doc["split_id"]
        .as_str()
        .unwrap_or(lockbox_id.as_str())
        .to_string();

    // 3. Load frozen parent projection SHA & child ResidualHead SHA.
    let proj_head = backend
        .projection_head()
        .cloned()
        .ok_or_else(|| anyhow::anyhow!("backend missing ProjectionHead"))?;
    let parent_residual = match cfg.parent_residual_dir {
        Some(d) => Some(load_compiled_residual(d, None)?.ok_or_else(|| {
            anyhow::anyhow!("no context_residual found in parent dir {}", d.display())
        })?),
        None => None,
    };
    let parent_sha256 = match parent_residual {
        Some(ref pr) => residual_state_sha256(pr)?,
        None => proj_head.sha256.clone(),
    };
    let child_residual =
        load_compiled_residual(cfg.child_residual_dir, None)?.ok_or_else(|| {
            anyhow::anyhow!(
                "no context_residual found in {}",
                cfg.child_residual_dir.display()
            )
        })?;
    let child_sha256 = residual_state_sha256(&child_residual)?;

    // 4. Pre-embed the 8 canonical candidate actions once.
    let cand_texts = epistemic_candidate_texts();
    let cand_vecs = backend.encode_texts(&cand_texts)?;

    // 5. Run Gen-0 (`parent`) and Gen-1 (`child`) through bounded interactive oracle subprocess.
    //    `rsi-run` NEVER opens `sealed_contracts.json`!
    let mut oracle_port =
        SubprocessLockboxOraclePort::spawn(&envlab_bin, cfg.population_dir, cfg.sealed_dir)?;

    let mut parent_traces = Vec::with_capacity(tasks.len());
    let mut child_traces = Vec::with_capacity(tasks.len());

    for task in &tasks {
        let (p_trace, _, _) = run_epistemic_episode(
            backend,
            parent_residual.as_ref(),
            &cand_vecs,
            task,
            &mut oracle_port,
            cfg.mneme_cfg,
            "gen0_parent",
            cfg.attempt_id,
        )?;
        parent_traces.push(p_trace);

        let (c_trace, _, _) = run_epistemic_episode(
            backend,
            Some(&child_residual),
            &cand_vecs,
            task,
            &mut oracle_port,
            cfg.mneme_cfg,
            "gen1_child",
            cfg.attempt_id,
        )?;
        child_traces.push(c_trace);
    }
    drop(oracle_port);

    // 6. Write submission JSON and grade ONCE via `environment-lab grade-epistemic-foraging-submission`.
    let submission = json!({
        "schema_version": EPISTEMIC_SUBMISSION_SCHEMA,
        "lockbox_id": lockbox_id,
        "population_id": population_id,
        "task_generation": 1,
        "attempt_id": cfg.attempt_id,
        "parent_sha256": parent_sha256,
        "child_sha256": child_sha256,
        "parent_traces": parent_traces,
        "child_traces": child_traces,
    });
    let sub_path = cfg.out_dir.join("submission.json");
    fs::write(&sub_path, serde_json::to_string_pretty(&submission)? + "\n")?;

    let grade_dir = cfg.out_dir.join("grade");
    let g1 = Command::new(&envlab_bin)
        .args([
            "grade-epistemic-foraging-submission",
            "--submission",
            &sub_path.display().to_string(),
            "--lockbox-ledger",
            &cfg.lockbox_ledger.display().to_string(),
            "--population-dir",
            &cfg.population_dir.display().to_string(),
            "--sealed-dir",
            &cfg.sealed_dir.display().to_string(),
            "--out-dir",
            &grade_dir.display().to_string(),
        ])
        .output()
        .with_context(|| {
            format!(
                "invoke {} grade-epistemic-foraging-submission",
                envlab_bin.display()
            )
        })?;
    if !g1.status.success() {
        bail!(
            "grade-epistemic-foraging-submission failed (rc={:?}): {}",
            g1.status.code(),
            String::from_utf8_lossy(&g1.stderr)
        );
    }
    if !grade_dir.join("COMPLETE").is_file() {
        bail!("grade-epistemic-foraging-submission missing COMPLETE marker");
    }

    // 7. Verify 2nd replay refusal (`rc = 1`)!
    let replay_dir = cfg.out_dir.join("grade_replay_check");
    let g2 = Command::new(&envlab_bin)
        .args([
            "grade-epistemic-foraging-submission",
            "--submission",
            &sub_path.display().to_string(),
            "--lockbox-ledger",
            &cfg.lockbox_ledger.display().to_string(),
            "--population-dir",
            &cfg.population_dir.display().to_string(),
            "--sealed-dir",
            &cfg.sealed_dir.display().to_string(),
            "--out-dir",
            &replay_dir.display().to_string(),
        ])
        .output()?;
    let replay_refused_rc1 = g2.status.code() == Some(1) && !replay_dir.exists();
    if !replay_refused_rc1 {
        bail!(
            "single-use lockbox replay check failed: rc={:?}, replay_dir_exists={}",
            g2.status.code(),
            replay_dir.exists()
        );
    }

    // Remove local submission file after grading so zero lockbox trajectories linger unnecessarily!
    let _ = fs::remove_file(&sub_path);

    // 8. Read ONLY aggregate `aggregate_verdict.json` & `receipt.json`.
    let verdict: Value = serde_json::from_str(&fs::read_to_string(
        grade_dir.join("aggregate_verdict.json"),
    )?)?;
    let receipt: Value =
        serde_json::from_str(&fs::read_to_string(grade_dir.join("receipt.json"))?)?;
    let elapsed_sec = t_start.elapsed().as_secs_f64();

    let summary = json!({
        "format": "rwkv-clm-epistemic-foraging-lockbox-summary/1",
        "task_family": EPISTEMIC_FAMILY_ID,
        "lockbox_id": lockbox_id,
        "backend": backend.backend_name(),
        "parent_sha256": parent_sha256,
        "child_sha256": child_sha256,
        "attempt_id": cfg.attempt_id,
        "second_replay_refused_rc1": replay_refused_rc1,
        "elapsed_seconds": elapsed_sec,
        "aggregate_verdict": verdict,
        "receipt_sha256": verdict["verdict_receipt_sha256"],
        "receipt_schema_version": receipt["schema_version"],
        "oracle_labels_used": 0,
        "hand_written_heuristics": 0,
        "teacher_calls": 0,
        "optimizer_updates": 0,
    });
    fs::write(
        cfg.out_dir.join("lockbox_summary.json"),
        serde_json::to_string_pretty(&summary)? + "\n",
    )?;
    Ok(summary)
}

/// Initialize a fresh, separate epistemic-foraging campaign ledger + hash-chained event log
/// using `rsi-governance` (`CampaignLedger` + `CampaignEventRecorder::admit_campaign`),
/// verifying `assert_campaign_open` on the persisted files.
pub fn init_epistemic_campaign(
    ledger_path: &Path,
    events_path: &Path,
    campaign_id: &str,
    root_checkpoint_sha256: &str,
    alpha: f64,
    max_rounds: usize,
) -> Result<Value> {
    init_epistemic_campaign_with_metadata(
        ledger_path,
        events_path,
        campaign_id,
        root_checkpoint_sha256,
        alpha,
        max_rounds,
        json!({
            "task_family": EPISTEMIC_FAMILY_ID,
            "lockbox_id": EPISTEMIC_LOCKBOX_ID,
            "phenomenal_consciousness_claim": PHENOMENAL_CONSCIOUSNESS_CLAIM,
        }),
    )
}

/// Same as [`init_epistemic_campaign`] with caller-supplied admission metadata (e.g. the Wave J
/// continual multi-task campaign pinning BOTH blind lockboxes).
#[allow(clippy::too_many_arguments)]
pub fn init_epistemic_campaign_with_metadata(
    ledger_path: &Path,
    events_path: &Path,
    campaign_id: &str,
    root_checkpoint_sha256: &str,
    alpha: f64,
    max_rounds: usize,
    metadata: Value,
) -> Result<Value> {
    if ledger_path.exists() || events_path.exists() {
        bail!(
            "refusing to overwrite existing campaign files ({}, {})",
            ledger_path.display(),
            events_path.display()
        );
    }
    let gate = json!({
        "alpha": alpha,
        "error_control_mode": "alpha_spending",
        "max_rounds": max_rounds,
        "spending_fn": "linear",
        "stop_after_no_advance_rounds": 5,
        "primary_statistic": "stratified_exact",
        "co_primary_endpoints": {
            "child_vs_parent_p1_lt": alpha / (max_rounds as f64),
            "child_vs_blind_commit_p1_lt": alpha / (max_rounds as f64),
            "child_dark_room_stagnation_count_max": 0,
            "child_budget_violations_max": 0,
        }
    });
    let ledger = CampaignLedger::new(
        campaign_id,
        root_checkpoint_sha256,
        "alpha_spending",
        alpha,
        max_rounds,
        5,
        "linear",
        None,
        GammaSpec::Preset("default".into()),
        Some(gate),
    )?;
    ledger.save(ledger_path)?;

    let mut recorder = CampaignEventRecorder::new();
    recorder.admit_campaign(
        campaign_id,
        root_checkpoint_sha256,
        alpha,
        max_rounds,
        "alpha_spending",
        "linear",
        5,
        Some(metadata),
        None,
    )?;
    recorder.save(events_path)?;

    let loaded_events = load_events_jsonl(events_path)?;
    let open = assert_campaign_open(&loaded_events, Some(campaign_id))?;
    Ok(json!({
        "campaign_id": campaign_id,
        "root_checkpoint_sha256": root_checkpoint_sha256,
        "alpha": alpha,
        "max_rounds": max_rounds,
        "event_count": loaded_events.len(),
        "open_receipt": open,
    }))
}

/// Record a single-use blind lockbox round result into both `CampaignLedger` and the hash-chained
/// `CampaignEventRecorder` JSONL, verifying the updated event chain fail-closed.
#[allow(clippy::too_many_arguments)]
pub fn record_epistemic_campaign_result(
    ledger_path: &Path,
    events_path: &Path,
    round_id: &str,
    parent_sha256: &str,
    child_sha256: &str,
    p_value: f64,
    promoted: bool,
    train_net: Option<f64>,
    lockbox_net: Option<f64>,
    notes: &str,
) -> Result<Value> {
    let mut ledger = CampaignLedger::load(ledger_path)?;
    let entry = ledger.record_round(
        round_id,
        parent_sha256,
        p_value,
        Some(child_sha256),
        promoted,
        train_net,
        lockbox_net,
        notes,
    )?;
    ledger.save(ledger_path)?;

    let (cum_spent, rem_alpha) = match &ledger.controller {
        rsi_governance::stats::ErrorController::AlphaSpending(a) => {
            (a.spent_alpha(), a.remaining_alpha())
        }
        rsi_governance::stats::ErrorController::LordFdr(_) => (0.0, ledger.alpha),
    };

    let mut recorder = CampaignEventRecorder::load(events_path)?;
    let ev = recorder.record_round_result(
        round_id,
        entry.round_number,
        parent_sha256,
        Some(child_sha256),
        p_value,
        entry.alpha_threshold,
        entry.passed_error_budget,
        promoted,
        cum_spent,
        rem_alpha,
        entry.no_advance_streak_after,
        train_net,
        lockbox_net,
        notes,
        true,
        None,
    )?;
    recorder.save(events_path)?;

    let loaded_events = load_events_jsonl(events_path)?;
    let _ = assert_campaign_open(&loaded_events, Some(&ledger.campaign_id))?;
    Ok(json!({
        "round_entry": entry,
        "event_id": ev.event_id,
        "state_after_id": ev.state_after_id,
        "event_count": loaded_events.len(),
        "remaining_alpha": rem_alpha,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::CachedFixtureBackend;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static TEST_SEQ: AtomicUsize = AtomicUsize::new(0);

    fn temp_dir(prefix: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!(
            "rsi-epistemic-{prefix}-{}-{}",
            std::process::id(),
            TEST_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn mneme_global_workspace_bundle_v1_filters_retracted_and_superseded_claims() {
        let superseded_entries = vec![
            MemoryEntry {
                entry_id: "mem-ep0-r1".into(),
                key: "mneme/scheduler/risk-c0-e00".into(),
                value: RiskState::Safeguard,
                status: MemoryEntryStatus::Superseded,
                retracted_by: Some("mem-ep0-r2".into()),
                revision: 1,
            },
            MemoryEntry {
                entry_id: "mem-ep0-r2".into(),
                key: "mneme/scheduler/risk-c0-e00".into(),
                value: RiskState::Standard,
                status: MemoryEntryStatus::Active,
                retracted_by: None,
                revision: 2,
            },
        ];
        let b1 = build_mneme_workspace_bundle(
            "mneme/scheduler/risk-c0-e00",
            &superseded_entries,
            4,
            4096,
        )
        .unwrap();
        b1.validate().unwrap();
        assert_eq!(b1.schema, MNEME_WORKSPACE_BUNDLE_SCHEMA);
        assert_eq!(b1.items.len(), 1);
        assert_eq!(b1.items[0].claim_id, "mem-ep0-r2");
        assert_eq!(b1.items[0].lifecycle, "accepted");
        assert_eq!(b1.epistemic_summary.retracted_or_superseded_excluded, 1);
        assert_eq!(b1.items[0].recent_retraction_flags.len(), 1);
        assert_eq!(
            b1.items[0].recent_retraction_flags[0].kind,
            "related_claim_superseded"
        );
        assert_eq!(
            b1.active_risk_belief(),
            Some((RiskState::Standard, "mem-ep0-r2".into()))
        );

        let retracted_only = vec![MemoryEntry {
            entry_id: "mem-ep1-r1".into(),
            key: "mneme/deploy-gate/risk-c0-e01".into(),
            value: RiskState::Safeguard,
            status: MemoryEntryStatus::Retracted,
            retracted_by: Some("tomb-ep1".into()),
            revision: 1,
        }];
        let b2 =
            build_mneme_workspace_bundle("mneme/deploy-gate/risk-c0-e01", &retracted_only, 4, 4096)
                .unwrap();
        b2.validate().unwrap();
        assert!(b2.items.is_empty());
        assert_eq!(b2.epistemic_summary.total_active_matches, 0);
        assert_eq!(b2.epistemic_summary.retracted_or_superseded_excluded, 1);
        assert_eq!(b2.active_risk_belief(), None);

        // Verify JSON round-trip matches exact `mneme.global-workspace-bundle.v1` schema keys.
        let raw = serde_json::to_string(&b1).unwrap();
        let parsed: MnemeWorkspaceBundle = serde_json::from_str(&raw).unwrap();
        assert_eq!(parsed, b1);
    }

    #[test]
    fn pure_binary_epistemic_foraging_improves_gen0_to_gen1_on_synthetic_backend() {
        let dir = temp_dir("train-loop");
        let parent_dir = dir.join("src_parent");
        fs::create_dir_all(&parent_dir).unwrap();

        // Build a synthetic ProjectionHead (`feature_dim = 32`, `width = 32`, `proj_dim = 16`).
        let fdim = 32usize;
        let width = 32usize;
        let pdim = 16usize;
        let mut w_inp = vec![0.0_f32; width * fdim];
        for i in 0..width {
            w_inp[i * fdim + i] = 1.0;
        }
        let mut w_out = vec![0.0_f32; pdim * width];
        for i in 0..pdim {
            w_out[i * width + i] = 1.0;
        }
        let mut tensors = BTreeMap::new();
        tensors.insert(
            "head.inp.weight".into(),
            TensorData::from_f32(vec![width, fdim], &w_inp).unwrap(),
        );
        tensors.insert(
            "head.inp.bias".into(),
            TensorData::from_f32(vec![width], &vec![0.0_f32; width]).unwrap(),
        );
        tensors.insert(
            "head.out.weight".into(),
            TensorData::from_f32(vec![pdim, width], &w_out).unwrap(),
        );
        tensors.insert(
            "head.out.bias".into(),
            TensorData::from_f32(vec![pdim], &vec![0.0_f32; pdim]).unwrap(),
        );
        tensors.insert(
            "head.logit_scale".into(),
            TensorData::from_f32(vec![1], &[2.3]).unwrap(),
        );
        let proj_wt_path = parent_dir.join("projection.safetensors");
        SafeTensorsFile::save(&proj_wt_path, &tensors).unwrap();
        let proj_sha = sha256_file(&proj_wt_path).unwrap();
        fs::write(
            parent_dir.join("projection.json"),
            serde_json::to_string_pretty(&json!({
                "projection_sha256": proj_sha,
                "head_cfg": {
                    "feature_dim": fdim,
                    "proj_dim": pdim,
                    "width": width,
                    "depth": 0,
                }
            }))
            .unwrap(),
        )
        .unwrap();

        let round_dir = dir.join("round");
        let plan =
            prepare_epistemic_round(&round_dir, &parent_dir, &[34_500_001, 34_500_002], 8).unwrap();
        assert_eq!(plan["total_train_episodes"].as_u64(), Some(16));

        let mut backend = CachedFixtureBackend::new(
            Some(&round_dir.join("parent")),
            None,
            None,
            None,
            pdim,
            fdim,
        )
        .unwrap();
        let mneme_cfg = MnemePortConfig::default_bounded();
        let slots = vec![
            EpistemicSlotSpec {
                slot: 0,
                rank: 4,
                ridge_lambda: 1e-3,
                target_type: "v_minus_z0".into(),
                reweight_passes: 3,
                w_ok: 3.0,
                additive_delta_rank: None,
                task_a_anchor_weight: None,
            },
            EpistemicSlotSpec {
                slot: 1,
                rank: 8,
                ridge_lambda: 1e-3,
                target_type: "v_minus_z0".into(),
                reweight_passes: 3,
                w_ok: 3.0,
                additive_delta_rank: None,
                task_a_anchor_weight: None,
            },
        ];
        let sel = train_epistemic_round(&round_dir, &mut backend, &slots, &mneme_cfg, 16).unwrap();
        let gen0_acc = sel["gen0_train"]["accepted"].as_u64().unwrap();
        let sel_acc = sel["selected"]["train"]["accepted"].as_u64().unwrap();
        let mean_queries = sel["selected"]["train"]["mean_epistemic_queries_per_solved"]
            .as_f64()
            .unwrap_or(0.0);
        assert!(
            sel_acc >= 12 && sel_acc > gen0_acc,
            "expected genuine foraging Gen-1 ({sel_acc}/16 >= 12) > Gen-0 ({gen0_acc}/16)"
        );
        assert!(
            mean_queries >= 1.5,
            "expected genuine multi-step epistemic foraging (mean_queries={mean_queries} >= 1.5), not blind commit"
        );
        assert_eq!(
            sel["selected"]["train"]["dark_room_stagnation_count"].as_u64(),
            Some(0)
        );
        assert_eq!(
            sel["selected"]["train"]["budget_violations"].as_u64(),
            Some(0)
        );
        assert_eq!(
            sel["selected"]["train"]["retraction_trap_failures"].as_u64(),
            Some(0)
        );
        assert_eq!(sel["oracle_labels_used"].as_u64(), Some(0));
        assert_eq!(sel["teacher_calls"].as_u64(), Some(0));
        assert_eq!(sel["optimizer_updates"].as_u64(), Some(0));

        let _ = fs::remove_dir_all(&dir);
    }

    fn write_synthetic_projection(dir: &Path, fdim: usize, width: usize, pdim: usize) {
        fs::create_dir_all(dir).unwrap();
        let mut w_inp = vec![0.0_f32; width * fdim];
        for i in 0..width.min(fdim) {
            w_inp[i * fdim + i] = 1.0;
        }
        let mut w_out = vec![0.0_f32; pdim * width];
        for i in 0..pdim.min(width) {
            w_out[i * width + i] = 1.0;
        }
        let mut tensors = BTreeMap::new();
        tensors.insert(
            "head.inp.weight".into(),
            TensorData::from_f32(vec![width, fdim], &w_inp).unwrap(),
        );
        tensors.insert(
            "head.inp.bias".into(),
            TensorData::from_f32(vec![width], &vec![0.0_f32; width]).unwrap(),
        );
        tensors.insert(
            "head.out.weight".into(),
            TensorData::from_f32(vec![pdim, width], &w_out).unwrap(),
        );
        tensors.insert(
            "head.out.bias".into(),
            TensorData::from_f32(vec![pdim], &vec![0.0_f32; pdim]).unwrap(),
        );
        tensors.insert(
            "head.logit_scale".into(),
            TensorData::from_f32(vec![1], &[2.3]).unwrap(),
        );
        let wt = dir.join("projection.safetensors");
        SafeTensorsFile::save(&wt, &tensors).unwrap();
        let sha = sha256_file(&wt).unwrap();
        fs::write(
            dir.join("projection.json"),
            serde_json::to_string_pretty(&json!({
                "projection_sha256": sha,
                "head_cfg": {"feature_dim": fdim, "proj_dim": pdim, "width": width, "depth": 0}
            }))
            .unwrap(),
        )
        .unwrap();
    }

    fn lcg_vec(state: &mut u64, n: usize, scale: f32) -> Vec<f32> {
        (0..n)
            .map(|_| {
                *state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                (((*state >> 33) as f64 / (1u64 << 31) as f64) as f32 - 0.5) * 2.0 * scale
            })
            .collect()
    }

    /// Write a synthetic Task A TRAIN capture dir (`n_multi` multi + `n_solo` solo decisions).
    fn write_synthetic_task_a_dir(
        dir: &Path,
        fdim: usize,
        pdim: usize,
        n_multi: usize,
        n_solo: usize,
        val_poison: bool,
    ) {
        fs::create_dir_all(dir.join("pool")).unwrap();
        fs::write(dir.join("pool").join("pool.jsonl"), "").unwrap();
        fs::write(dir.join("plan.json"), "{}\n").unwrap();
        let mut st = 0x5eed_u64;
        let mut decs = serde_json::Map::new();
        let mut feats = BTreeMap::new();
        for i in 0..(n_multi + n_solo) {
            let solo = i >= n_multi;
            let cond = if solo { "solo" } else { "multi" };
            let key = format!("{cond}/train-{i}/d0");
            let vectors: Vec<Vec<f32>> = (0..3).map(|_| lcg_vec(&mut st, pdim, 1.0)).collect();
            let split = if val_poison && i == 0 { "val" } else { "train" };
            decs.insert(
                key.clone(),
                json!({
                    "split": split,
                    "condition": cond,
                    "team_size": if solo { 1 } else { 2 },
                    "episode_uid": format!("train-{i}"),
                    "agent": "a1",
                    "input_feature_key": key,
                    "packet": {"facts": [{"key": "task.origin", "value": "root"}]},
                    "candidates": [{"kind": "x"}, {"kind": "y"}, {"kind": "z"}],
                    "vectors": vectors,
                    "choice": 0,
                    "episode_all_correct": i % 2 == 0,
                }),
            );
            let f = lcg_vec(&mut st, fdim, 1.0);
            feats.insert(key, TensorData::from_f32(vec![fdim], &f).unwrap());
        }
        fs::write(
            dir.join("all-decisions.json"),
            serde_json::to_string(&Value::Object(decs)).unwrap(),
        )
        .unwrap();
        SafeTensorsFile::save(&dir.join("input-features.safetensors"), &feats).unwrap();
    }

    #[test]
    fn continual_multitask_unified_head_retains_task_a_and_learns_task_b_synthetic() {
        use crate::continual_multitask::{CONTINUAL_SHARED_ROUTE, TaskAAnchorSet};
        use rsi_compiler::save_compiled_residual;

        let dir = temp_dir("continual");
        let (fdim, width, pdim) = (32usize, 32usize, 16usize);
        let parent_dir = dir.join("src_parent");
        write_synthetic_projection(&parent_dir, fdim, width, pdim);

        // Synthetic Task A parent residual (`rank = 4`, single shared `multi_root` route).
        let mut head = ResidualHead::zeros(pdim, 4, 20261002, &["multi_root".to_string()]).unwrap();
        let mut st = 77_u64;
        head.a
            .insert("multi_root".into(), lcg_vec(&mut st, 4 * pdim, 0.2));
        head.b
            .insert("multi_root".into(), lcg_vec(&mut st, pdim * 4, 0.2));
        let pres_dir = dir.join("parent_res");
        save_compiled_residual(&pres_dir, &head, None).unwrap();

        let task_a_dir = dir.join("taska").join("20261123-synthetic-r3b");
        write_synthetic_task_a_dir(&task_a_dir, fdim, pdim, 40, 10, false);

        let round_dir = dir.join("round");
        let opts = PrepareContinualOptions {
            parent_residual_dir: pres_dir.clone(),
            task_a_train_dir: task_a_dir.clone(),
            train_split_id: EPISTEMIC_CONTINUAL_TRAIN_SPLIT_ID.to_string(),
        };
        let plan = prepare_epistemic_round_with(
            &round_dir,
            &parent_dir,
            &[44_500_001, 44_500_002],
            8,
            Some(&opts),
        )
        .unwrap();
        assert_eq!(plan["continual"]["unified_rank"].as_u64(), Some(12));
        assert_eq!(plan["continual"]["task_id_routing"].as_bool(), Some(false));
        assert_eq!(
            plan["continual"]["train_split_id"].as_str(),
            Some(EPISTEMIC_CONTINUAL_TRAIN_SPLIT_ID)
        );

        let (parent_res, parent_sha, generation) =
            load_staged_parent_residual(&round_dir).unwrap().unwrap();
        let (proj, _) = ProjectionHead::load_dir(&round_dir.join("parent")).unwrap();
        let task_a = TaskAAnchorSet::load(&task_a_dir, &proj).unwrap();
        assert_eq!(task_a.multi_anchor_keys.len(), 40);
        assert_eq!(task_a.solo_keys.len(), 10);

        let mut backend = CachedFixtureBackend::new(
            Some(&round_dir.join("parent")),
            None,
            None,
            None,
            pdim,
            fdim,
        )
        .unwrap();
        let mneme_cfg = MnemePortConfig::default_bounded();
        let all_slots = default_continual_slots(parent_res.rank);
        assert_eq!(all_slots.len(), 6);
        let slots: Vec<EpistemicSlotSpec> = all_slots
            .into_iter()
            .filter(|s| s.ridge_lambda == 1e-3)
            .collect();
        let doc = train_epistemic_round_with(
            &round_dir,
            &mut backend,
            &slots,
            &mneme_cfg,
            16,
            Some(ContinualTrainOptions {
                parent_residual: parent_res,
                parent_residual_sha256: parent_sha,
                parent_generation: generation,
                task_a: Some(task_a),
                default_task_a_anchor_weight: 3.0,
            }),
        )
        .unwrap();
        assert!(round_dir.join("TRAIN_SLOTS.json").is_file());
        assert!(!round_dir.join("SELECTED.json").exists());
        assert_eq!(doc["task_id_routing"].as_bool(), Some(false));
        assert_eq!(doc["task_a_val_reads"].as_u64(), Some(0));
        assert_eq!(doc["oracle_labels_used"].as_u64(), Some(0));
        let gen0_acc = doc["gen0_train"]["accepted"].as_u64().unwrap();
        let mut best_acc = 0u64;
        for r in doc["slots"].as_array().unwrap() {
            assert_eq!(r["rank"].as_u64(), Some(12));
            assert_eq!(r["additive_delta_rank"].as_u64(), Some(8));
            assert_eq!(r["routes"], json!([CONTINUAL_SHARED_ROUTE]));
            let ret = &r["task_a_decision_retention"];
            assert_eq!(ret["solo_drift_max_f64"].as_f64(), Some(0.0));
            assert_eq!(ret["solo_checked"].as_u64(), Some(10));
            assert_eq!(ret["multi_root_decisions"].as_u64(), Some(40));
            assert_eq!(r["per_route_fit"]["anchor_only_count"].as_u64(), Some(40));
            best_acc = best_acc.max(r["train"]["accepted"].as_u64().unwrap());
            if r["task_a_anchor_weight"].as_f64() == Some(10.0) {
                assert!(
                    ret["agreement_rate"].as_f64().unwrap() >= 0.9,
                    "heavily anchored slot must retain Task A parent choices: {ret}"
                );
            }
            // Lossless additive stacking: compiled residual keeps the parent's rank-4 factors.
            let cdir = round_dir.join(format!("candidate-{}", r["slot"]));
            let child = load_compiled_residual(&cdir, None).unwrap().unwrap();
            assert_eq!(child.rank, 12);
            assert_eq!(child.routes, vec!["multi_root".to_string()]);
        }
        assert!(
            best_acc > gen0_acc,
            "unified head must improve Task B TRAIN over the Task A parent ({best_acc} vs {gen0_acc})"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn continual_task_a_anchor_loader_refuses_val_decisions() {
        use crate::continual_multitask::TaskAAnchorSet;
        let dir = temp_dir("continual-val");
        let (fdim, width, pdim) = (32usize, 32usize, 16usize);
        let pdir = dir.join("proj");
        write_synthetic_projection(&pdir, fdim, width, pdim);
        let (proj, _) = ProjectionHead::load_dir(&pdir).unwrap();
        let poisoned = dir.join("taska").join("20261123-poisoned-r3b");
        write_synthetic_task_a_dir(&poisoned, fdim, pdim, 4, 1, true);
        let err = TaskAAnchorSet::load(&poisoned, &proj).unwrap_err();
        assert!(err.to_string().contains("VAL"), "{err}");
        let val_dir = dir.join("taska").join("r3b-val");
        write_synthetic_task_a_dir(&val_dir, fdim, pdim, 4, 1, false);
        assert!(TaskAAnchorSet::load(&val_dir, &proj).is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn continual_selection_requires_task_a_retention_and_task_b_gain() {
        use crate::continual_multitask::{TaskAEpisodeSummary, select_continual_round};
        let dir = temp_dir("continual-select");
        let mk = |multi: &[bool], solo: &[bool]| TaskAEpisodeSummary {
            train_dir_name: "r3b".into(),
            multi_total: multi.len(),
            multi_ok: multi.iter().filter(|b| **b).count(),
            solo_total: solo.len(),
            solo_ok: solo.iter().filter(|b| **b).count(),
            solo_evaluated: true,
            multi_outcomes: multi
                .iter()
                .enumerate()
                .map(|(i, b)| (format!("u{i}"), *b))
                .collect(),
            solo_outcomes: solo
                .iter()
                .enumerate()
                .map(|(i, b)| (format!("u{i}"), *b))
                .collect(),
            ..Default::default()
        };
        let write = |p: PathBuf, s: &TaskAEpisodeSummary| {
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(p, serde_json::to_string(s).unwrap()).unwrap();
        };
        let solo = [true, true, false];
        write(
            crate::continual_multitask::task_a_eval_path(&dir, None),
            &mk(&[true, true, true, true, false], &solo),
        );
        // slot 0: best Task B but forgets Task A (2 lost > tolerance 1) -> ineligible.
        write(
            crate::continual_multitask::task_a_eval_path(&dir, Some(0)),
            &mk(&[true, true, false, false, false], &solo),
        );
        // slot 1: retains Task A within tolerance.
        write(
            crate::continual_multitask::task_a_eval_path(&dir, Some(1)),
            &mk(&[true, true, true, false, true], &solo),
        );
        let slot = |k: u64, acc: u64| {
            json!({
                "slot": k, "rank": 20, "additive_delta_rank": 8, "ridge_lambda": 1e-3,
                "task_a_anchor_weight": 3.0, "residual_state_sha256": "x",
                "residual_weights_sha256": "y", "delta_frobenius_norm": 1.0,
                "train": {"accepted": acc, "dark_room_stagnation_count": 0, "budget_violations": 0,
                          "retraction_trap_failures": 0, "total_uncertainty_budget_all": 100},
                "task_a_decision_retention": {"solo_drift_max_f64": 0.0, "agree_with_parent": 10},
            })
        };
        fs::write(
            dir.join("TRAIN_SLOTS.json"),
            serde_json::to_string(&json!({
                "gen0_train": {"accepted": 32},
                "slots": [slot(0, 128), slot(1, 120)],
            }))
            .unwrap(),
        )
        .unwrap();
        let sel = select_continual_round(&dir, 1).unwrap();
        assert_eq!(sel["selected_slot"].as_u64(), Some(1));
        assert_eq!(
            sel["slots"][0]["eligible_task_a_retention"].as_bool(),
            Some(false)
        );
        assert_eq!(sel["slots"][1]["eligible"].as_bool(), Some(true));
        assert!(dir.join("SELECTED.json").is_file());
        let _ = fs::remove_dir_all(&dir);
    }
}

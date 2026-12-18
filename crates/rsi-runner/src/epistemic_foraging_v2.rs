//! Wave L: Pure-Rust Noisy Long-Horizon `epistemic-foraging-v2` + Live `mneme` SQLite SSSM
//! (`arXiv:2611.05306`) + Calibrated Energy/Margin Stopping & `EscalateSlowModel`
//! (`arXiv:2611.08977`) + `3x` Horizon-Length Generalization (`arXiv:2611.21486`).
//!
//! Zero discrete text/signature lookup (`obs_sig`-free!), zero oracle labels, zero hand-written
//! heuristics, zero teacher LLMs, zero gradient updates, zero VAL/lockbox reads during training.
//! Strictly an engineering agency benchmark: `PHENOMENAL_CONSCIOUSNESS_CLAIM = false`.

use crate::backend::{ScoringBackend, sha256_hex};
use crate::envlab_lockbox::discover_envlab_bin;
use crate::epistemic_foraging::{
    CommitDecision, LocalityState, MNEME_NON_CLAIMS, MNEME_WORKSPACE_BUNDLE_SCHEMA, RiskState,
    score_action_logits,
};
use anyhow::{Context, Result, bail};
use rsi_compiler::{
    ProjectionHead, ResidualHead, SafeTensorsFile, TensorData, residual_state_sha256, sha256_file,
};
use rsi_governance::events::{CampaignEventRecorder, assert_campaign_open, load_events_jsonl};
use rsi_governance::stats::{CampaignLedger, GammaSpec};
use rusqlite::{Connection, params};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::time::Instant;

pub const EPISTEMIC_V2_FAMILY_ID: &str = "epistemic-foraging-v2";
pub const EPISTEMIC_V2_LOCKBOX_V1_ID: &str = "envlab-epistemic-foraging-v2-lockbox-v1";
pub const EPISTEMIC_V2_LOCKBOX_V2_ID: &str = "envlab-epistemic-foraging-v2-lockbox-v2";
pub const EPISTEMIC_V2_LOCKBOX_V3_ID: &str = "envlab-epistemic-foraging-v2-lockbox-v3";
pub const EPISTEMIC_V2_TRAIN_SPLIT_ID: &str = "epistemic-foraging-v2-train-r1";
pub const EPISTEMIC_V2_DEV_SPLIT_ID: &str = "epistemic-foraging-v2-dev-v1";
pub const EPISTEMIC_V2_DEV_SHIFT_SPLIT_ID: &str = "epistemic-foraging-v2-dev-shift-v1";
pub const EPISTEMIC_V2_PUBLIC_TASKS_SCHEMA: &str = "environment-lab.epistemic-v2-public-tasks.v1";
pub const EPISTEMIC_V2_SUBMISSION_SCHEMA: &str = "environment-lab.epistemic-v2-submission.v1";
pub const PHENOMENAL_CONSCIOUSNESS_CLAIM: bool = false;

pub const EPISTEMIC_V2_TRAIN_COHORT_SEEDS: [u64; 8] = [
    84_500_001, 84_500_002, 84_500_003, 84_500_004, 84_500_005, 84_500_006, 84_500_007, 84_500_008,
];
pub const EPISTEMIC_V2_TRAIN_R3_COHORT_SEEDS: [u64; 16] = [
    84_500_001, 84_500_002, 84_500_003, 84_500_004, 84_500_005, 84_500_006, 84_500_007, 84_500_008,
    84_500_009, 84_500_010, 84_500_011, 84_500_012, 84_500_013, 84_500_014, 84_500_015, 84_500_016,
];
pub const EPISTEMIC_V2_TRAIN_EPISODES_PER_COHORT: usize = 16;

pub const EPISTEMIC_V2_DEV_COHORT_SEEDS: [u64; 4] =
    [74_010_001, 74_010_002, 74_010_003, 74_010_004];
pub const EPISTEMIC_V2_DEV_SHIFT_COHORT_SEEDS: [u64; 4] =
    [74_020_001, 74_020_002, 74_020_003, 74_020_004];
pub const EPISTEMIC_V2_DEV_EPISODES_PER_COHORT: usize = 12;

pub const NUM_EPISTEMIC_V2_ACTIONS: usize = 9;
/// Wave K SIM lesson: strictly bound `||W||_F` to prevent ridge norm blowup.
pub const DEFAULT_MAX_FROBENIUS_NORM: f64 = 600.0;
pub const DEFAULT_SSSM_MAX_ITEMS: u64 = 8;
pub const DEFAULT_SSSM_MAX_BYTES: u64 = 2048;

pub const FORBIDDEN_V2_PUBLIC_KEYS: [&str; 12] = [
    "sealed_contracts",
    "expected_decision",
    "expected_terminal",
    "fast_solvable",
    "true_locality",
    "true_risk",
    "locality_hops",
    "risk_hops",
    "arbiter_packet",
    "initial_assertions",
    "retraction_targets",
    "conflict_slot",
];

// --------------------------------------------------------------------------- Domain Types

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvidenceSlotV2 {
    Locality,
    Risk,
    Arbiter,
}

impl EvidenceSlotV2 {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Locality => "locality",
            Self::Risk => "risk",
            Self::Arbiter => "arbiter",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HorizonRegimeV2 {
    #[serde(rename = "short_train_3_4")]
    ShortTrain,
    #[serde(rename = "medium_dev_5_7")]
    MediumDev,
    #[serde(rename = "dev_shift_7_9")]
    DevShift79,
    #[serde(rename = "long_lockbox_3x_9_12")]
    LongLockbox3x,
}

impl HorizonRegimeV2 {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ShortTrain => "short_train_3_4",
            Self::MediumDev => "medium_dev_5_7",
            Self::DevShift79 => "dev_shift_7_9",
            Self::LongLockbox3x => "long_lockbox_3x_9_12",
        }
    }

    pub fn default_budget(self) -> EpisodeBudgetV2 {
        match self {
            Self::ShortTrain => EpisodeBudgetV2 {
                max_steps: 7,
                max_queries: 6,
                max_uncertainty_budget: 140,
                query_locality_cost: 10,
                query_risk_cost: 10,
                query_arbiter_cost: 25,
                escalate_cost_on_fast_solvable: 999,
                stagnation_repeat_limit: 3,
            },
            Self::MediumDev => EpisodeBudgetV2 {
                max_steps: 11,
                max_queries: 10,
                max_uncertainty_budget: 200,
                query_locality_cost: 10,
                query_risk_cost: 10,
                query_arbiter_cost: 25,
                escalate_cost_on_fast_solvable: 999,
                stagnation_repeat_limit: 3,
            },
            Self::DevShift79 => EpisodeBudgetV2 {
                max_steps: 13,
                max_queries: 12,
                max_uncertainty_budget: 230,
                query_locality_cost: 10,
                query_risk_cost: 10,
                query_arbiter_cost: 25,
                escalate_cost_on_fast_solvable: 999,
                stagnation_repeat_limit: 3,
            },
            Self::LongLockbox3x => EpisodeBudgetV2 {
                max_steps: 16,
                max_queries: 15,
                max_uncertainty_budget: 260,
                query_locality_cost: 10,
                query_risk_cost: 10,
                query_arbiter_cost: 25,
                escalate_cost_on_fast_solvable: 999,
                stagnation_repeat_limit: 3,
            },
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum TemplateFamilyV2 {
    #[serde(rename = "train_v2_a")]
    TrainV2A,
    #[serde(rename = "dev_v2_c")]
    DevV2C,
    #[serde(rename = "lockbox_v2_b")]
    LockboxV2B,
}

impl TemplateFamilyV2 {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::TrainV2A => "train_v2_a",
            Self::DevV2C => "dev_v2_c",
            Self::LockboxV2B => "lockbox_v2_b",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EpisodeBudgetV2 {
    pub max_steps: usize,
    pub max_queries: usize,
    pub max_uncertainty_budget: u64,
    pub query_locality_cost: u64,
    pub query_risk_cost: u64,
    pub query_arbiter_cost: u64,
    pub escalate_cost_on_fast_solvable: u64,
    pub stagnation_repeat_limit: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AssertionEventV2 {
    pub claim_id: String,
    pub source_id: String,
    pub parent_claim_id: Option<String>,
    pub slot: EvidenceSlotV2,
    pub value_label: String,
    pub authoritative: bool,
    pub claim_text: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetractionEventV2 {
    pub target_id: String,
    pub target_kind: String,
    pub notice_text: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HopPacketV2 {
    pub hop_index: usize,
    pub total_hops: usize,
    pub assertions: Vec<AssertionEventV2>,
    pub retractions: Vec<RetractionEventV2>,
    pub observation_text: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PublicEpistemicV2Task {
    pub episode_id: String,
    pub cohort_index: usize,
    pub episode_index: usize,
    pub task_generation: u32,
    pub scenario_hash: String,
    pub normalized_fingerprint: String,
    pub horizon_regime: HorizonRegimeV2,
    pub template_family: TemplateFamilyV2,
    pub prompt_summary: String,
    pub budget: EpisodeBudgetV2,
    #[serde(default)]
    pub expected: BTreeMap<String, Value>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum EpistemicActionV2 {
    QueryLocalityFeed,
    QueryRiskFeed,
    QueryArbiterProbe,
    Wait,
    Commit {
        decision: CommitDecision,
        cited_evidence: Vec<String>,
    },
    EscalateSlowModel {
        cited_evidence: Vec<String>,
    },
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SssmTelemetryV2 {
    pub mneme_sqlite_calls: u64,
    pub retracted_leaks: u64,
    pub transitive_ancestry_excluded: u64,
    pub max_bundle_bytes_observed: u64,
    pub commit_margin: Option<f64>,
    pub escalate_gap: Option<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EpistemicV2EpisodeTrace {
    pub episode_id: String,
    pub task_generation: u32,
    pub scenario_hash: String,
    pub attempt_id: String,
    pub policy_id: String,
    pub actions: Vec<EpistemicActionV2>,
    pub sssm_telemetry: SssmTelemetryV2,
    pub claimed_success: bool,
    pub timed_out: bool,
    pub cancelled: bool,
    pub execution_failed: bool,
    pub runtime_unavailable: bool,
}

// --------------------------------------------------------------------------- Live Episode-Scoped `mneme` SQLite SSSM (`arXiv:2611.05306`)

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MnemeSssmActiveItem {
    pub claim_id: String,
    pub source_id: String,
    pub slot: String,
    pub authoritative: bool,
    pub claim_text: String,
    pub revision: i64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MnemeSssmBundle {
    pub schema: String,
    pub non_claims: String,
    pub query: String,
    pub max_items: u64,
    pub max_bytes: u64,
    pub serialized_bytes: u64,
    pub truncated_by_bytes: bool,
    pub directly_retracted_excluded: u64,
    pub transitive_ancestry_excluded: u64,
    pub retracted_leaks: u64,
    pub conflicted_slots: Vec<String>,
    pub recent_retraction_notices: Vec<String>,
    pub items: Vec<MnemeSssmActiveItem>,
}

/// Real live episode-scoped SQLite `mneme` SSSM store (`rusqlite`), enforcing recursive
/// transitive ancestry retraction exclusion (`WITH RECURSIVE`), strict UTF-8 byte-bounded
/// `mneme.global-workspace-bundle.v1` emission, and zero retracted leaks.
pub struct MnemeSqliteSssm {
    conn: Connection,
    revision_seq: i64,
    pub sqlite_calls: u64,
    pub max_bundle_bytes_observed: u64,
    pub total_retracted_leaks: u64,
    pub max_transitive_excluded: u64,
}

impl MnemeSqliteSssm {
    pub fn open_ephemeral() -> Result<Self> {
        let conn = Connection::open_in_memory().context("open ephemeral mneme SQLite SSSM")?;
        Self::init_conn(conn)
    }

    pub fn open_file(path: &Path) -> Result<Self> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let conn = Connection::open(path)
            .with_context(|| format!("open mneme SQLite SSSM at {}", path.display()))?;
        Self::init_conn(conn)
    }

    fn init_conn(conn: Connection) -> Result<Self> {
        conn.execute_batch(
            "PRAGMA journal_mode = MEMORY;
             PRAGMA synchronous = OFF;
             CREATE TABLE IF NOT EXISTS sources (
                 source_id TEXT PRIMARY KEY,
                 ingested_step INTEGER NOT NULL
             );
             CREATE TABLE IF NOT EXISTS assertions (
                 claim_id TEXT PRIMARY KEY,
                 source_id TEXT NOT NULL,
                 parent_claim_id TEXT,
                 slot TEXT NOT NULL,
                 value_label TEXT NOT NULL,
                 authoritative INTEGER NOT NULL,
                 claim_text TEXT NOT NULL,
                 ingested_step INTEGER NOT NULL,
                 revision INTEGER NOT NULL
             );
             CREATE TABLE IF NOT EXISTS retractions (
                 id INTEGER PRIMARY KEY AUTOINCREMENT,
                 target_id TEXT NOT NULL,
                 target_kind TEXT NOT NULL,
                 notice_text TEXT NOT NULL,
                 step_retracted INTEGER NOT NULL
             );
             CREATE INDEX IF NOT EXISTS idx_assertions_parent ON assertions(parent_claim_id);
             CREATE INDEX IF NOT EXISTS idx_assertions_source ON assertions(source_id);",
        )?;
        Ok(Self {
            conn,
            revision_seq: 0,
            sqlite_calls: 0,
            max_bundle_bytes_observed: 0,
            total_retracted_leaks: 0,
            max_transitive_excluded: 0,
        })
    }

    pub fn ingest_assertions(&mut self, step: usize, events: &[AssertionEventV2]) -> Result<()> {
        for ev in events {
            self.revision_seq += 1;
            self.conn.execute(
                "INSERT OR IGNORE INTO sources (source_id, ingested_step) VALUES (?1, ?2)",
                params![ev.source_id, step as i64],
            )?;
            self.conn.execute(
                "INSERT OR REPLACE INTO assertions
                 (claim_id, source_id, parent_claim_id, slot, value_label, authoritative, claim_text, ingested_step, revision)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
                params![
                    ev.claim_id,
                    ev.source_id,
                    ev.parent_claim_id,
                    ev.slot.as_str(),
                    ev.value_label,
                    i64::from(ev.authoritative),
                    ev.claim_text,
                    step as i64,
                    self.revision_seq,
                ],
            )?;
            self.sqlite_calls += 1;
        }
        Ok(())
    }

    pub fn apply_retractions(&mut self, step: usize, events: &[RetractionEventV2]) -> Result<()> {
        for ev in events {
            self.conn.execute(
                "INSERT INTO retractions (target_id, target_kind, notice_text, step_retracted)
                 VALUES (?1, ?2, ?3, ?4)",
                params![ev.target_id, ev.target_kind, ev.notice_text, step as i64],
            )?;
            self.sqlite_calls += 1;
        }
        Ok(())
    }

    /// Execute a real SQLite `WITH RECURSIVE` transitive-ancestry retraction query and emit
    /// a strict UTF-8 byte-bounded `mneme.global-workspace-bundle.v1` compaction.
    pub fn workspace_query(
        &mut self,
        query: &str,
        max_items: u64,
        max_bytes: u64,
    ) -> Result<MnemeSssmBundle> {
        self.sqlite_calls += 1;

        // 1. Count directly retracted vs transitively invalidated claims via SQLite recursive CTE.
        let (direct_excl, trans_excl): (u64, u64) = self.conn.query_row(
            "WITH RECURSIVE directly_retracted(claim_id) AS (
                 SELECT a.claim_id FROM assertions a
                 WHERE a.claim_id IN (SELECT target_id FROM retractions WHERE target_kind = 'assertion')
                    OR a.source_id IN (SELECT target_id FROM retractions WHERE target_kind = 'source')
             ),
             invalidated(claim_id, depth) AS (
                 SELECT claim_id, 0 FROM directly_retracted
                 UNION ALL
                 SELECT a.claim_id, inv.depth + 1
                 FROM assertions a
                 JOIN invalidated inv ON a.parent_claim_id = inv.claim_id
                 WHERE inv.depth < 32
             ),
             min_inv(claim_id, min_depth) AS (
                 SELECT claim_id, MIN(depth) FROM invalidated GROUP BY claim_id
             )
             SELECT
                 COALESCE(SUM(CASE WHEN min_depth = 0 THEN 1 ELSE 0 END), 0),
                 COALESCE(SUM(CASE WHEN min_depth > 0 THEN 1 ELSE 0 END), 0)
             FROM min_inv",
            [],
            |row| Ok((row.get::<_, i64>(0)? as u64, row.get::<_, i64>(1)? as u64)),
        )?;

        // 2. Fetch active (non-retracted, non-transitively-invalidated) assertions.
        let mut stmt = self.conn.prepare(
            "WITH RECURSIVE directly_retracted(claim_id) AS (
                 SELECT a.claim_id FROM assertions a
                 WHERE a.claim_id IN (SELECT target_id FROM retractions WHERE target_kind = 'assertion')
                    OR a.source_id IN (SELECT target_id FROM retractions WHERE target_kind = 'source')
             ),
             invalidated(claim_id, depth) AS (
                 SELECT claim_id, 0 FROM directly_retracted
                 UNION ALL
                 SELECT a.claim_id, inv.depth + 1
                 FROM assertions a
                 JOIN invalidated inv ON a.parent_claim_id = inv.claim_id
                 WHERE inv.depth < 32
             )
             SELECT a.claim_id, a.source_id, a.slot, a.value_label, a.authoritative, a.claim_text, a.revision
             FROM assertions a
             WHERE a.claim_id NOT IN (SELECT claim_id FROM invalidated)
             ORDER BY a.authoritative DESC, a.revision DESC, a.claim_id ASC",
        )?;

        let mut active_rows: Vec<(MnemeSssmActiveItem, String)> = Vec::new();
        let rows = stmt.query_map([], |row| {
            Ok((
                MnemeSssmActiveItem {
                    claim_id: row.get(0)?,
                    source_id: row.get(1)?,
                    slot: row.get(2)?,
                    authoritative: row.get::<_, i64>(4)? != 0,
                    claim_text: row.get(5)?,
                    revision: row.get(6)?,
                },
                row.get::<_, String>(3)?,
            ))
        })?;
        for r in rows {
            active_rows.push(r?);
        }
        drop(stmt);

        // 3. Detect active slot conflicts among authoritative claims via SQLite results.
        let mut slot_values: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        for (item, val_lbl) in &active_rows {
            if item.authoritative && (item.slot == "locality" || item.slot == "risk") {
                slot_values
                    .entry(item.slot.clone())
                    .or_default()
                    .insert(val_lbl.clone());
            }
        }
        let conflicted_slots: Vec<String> = slot_values
            .into_iter()
            .filter(|(_, vals)| vals.len() > 1)
            .map(|(s, _)| s)
            .collect();

        // 4. Fetch recent retraction notices (deduplicated, latest first).
        let mut nstmt = self
            .conn
            .prepare("SELECT DISTINCT notice_text FROM retractions ORDER BY id DESC LIMIT 2")?;
        let recent_retraction_notices: Vec<String> = nstmt
            .query_map([], |row| row.get(0))?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        drop(nstmt);

        // 5. Independent SQLite audit verifying ZERO invalidated claim_ids leaked into `active_rows`.
        let mut leak_count = 0u64;
        if !active_rows.is_empty() {
            let mut inv_stmt = self.conn.prepare(
                "WITH RECURSIVE directly_retracted(claim_id) AS (
                     SELECT a.claim_id FROM assertions a
                     WHERE a.claim_id IN (SELECT target_id FROM retractions WHERE target_kind = 'assertion')
                        OR a.source_id IN (SELECT target_id FROM retractions WHERE target_kind = 'source')
                 ),
                 invalidated(claim_id, depth) AS (
                     SELECT claim_id, 0 FROM directly_retracted
                     UNION ALL
                     SELECT a.claim_id, inv.depth + 1
                     FROM assertions a
                     JOIN invalidated inv ON a.parent_claim_id = inv.claim_id
                     WHERE inv.depth < 32
                 )
                 SELECT DISTINCT claim_id FROM invalidated",
            )?;
            let inv_set: BTreeSet<String> = inv_stmt
                .query_map([], |row| row.get(0))?
                .collect::<std::result::Result<BTreeSet<_>, _>>()?;
            for (item, _) in &active_rows {
                if inv_set.contains(&item.claim_id) {
                    leak_count += 1;
                }
            }
        }
        if leak_count > 0 {
            bail!("mneme SQLite SSSM invariant violation: {leak_count} retracted claims leaked");
        }

        // 6. Keep authoritative items first, plus at most 1 latest preliminary per unresolved slot,
        //    strictly respecting `max_items` and UTF-8 `max_bytes`.
        let mut chosen_items: Vec<MnemeSssmActiveItem> = Vec::new();
        let mut has_auth_slot: BTreeSet<String> = BTreeSet::new();
        for (item, _) in &active_rows {
            if item.authoritative {
                has_auth_slot.insert(item.slot.clone());
                chosen_items.push(item.clone());
            }
        }
        let mut seen_prelim_slot: BTreeSet<String> = BTreeSet::new();
        for (item, _) in &active_rows {
            if !item.authoritative
                && !has_auth_slot.contains(&item.slot)
                && seen_prelim_slot.insert(item.slot.clone())
            {
                chosen_items.push(item.clone());
            }
        }
        chosen_items.truncate(max_items as usize);

        let mut bundle = MnemeSssmBundle {
            schema: MNEME_WORKSPACE_BUNDLE_SCHEMA.to_string(),
            non_claims: MNEME_NON_CLAIMS.to_string(),
            query: query.to_string(),
            max_items,
            max_bytes,
            serialized_bytes: 0,
            truncated_by_bytes: false,
            directly_retracted_excluded: direct_excl,
            transitive_ancestry_excluded: trans_excl,
            retracted_leaks: leak_count,
            conflicted_slots,
            recent_retraction_notices,
            items: chosen_items,
        };

        // Enforce strict UTF-8 byte budget `serialized_bytes <= max_bytes`.
        loop {
            for _ in 0..3 {
                bundle.serialized_bytes = serde_json::to_vec(&bundle)?.len() as u64;
            }
            if bundle.serialized_bytes <= max_bytes || bundle.items.is_empty() {
                break;
            }
            bundle.items.pop();
            bundle.truncated_by_bytes = true;
        }
        if bundle.serialized_bytes > max_bytes {
            bundle.recent_retraction_notices.clear();
            bundle.truncated_by_bytes = true;
            for _ in 0..3 {
                bundle.serialized_bytes = serde_json::to_vec(&bundle)?.len() as u64;
            }
        }
        if bundle.serialized_bytes > max_bytes {
            bail!(
                "mneme SSSM bundle serialized_bytes {} > max_bytes {max_bytes}",
                bundle.serialized_bytes
            );
        }

        self.max_bundle_bytes_observed =
            self.max_bundle_bytes_observed.max(bundle.serialized_bytes);
        self.total_retracted_leaks = self.total_retracted_leaks.saturating_add(leak_count);
        self.max_transitive_excluded = self.max_transitive_excluded.max(trans_excl);
        Ok(bundle)
    }

    pub fn active_authoritative_claim_ids(&mut self) -> Result<Vec<String>> {
        let bundle = self.workspace_query("active-citations", 16, 4096)?;
        let mut ids: Vec<String> = bundle
            .items
            .into_iter()
            .filter(|i| i.authoritative)
            .map(|i| i.claim_id)
            .collect();
        ids.sort();
        ids.dedup();
        Ok(ids)
    }
}

// --------------------------------------------------------------------------- Compacted Natural-Language SSSM Prompt (ZERO discrete obs_sig!)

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

/// Render a constant-size natural-language workspace compaction from the live SQLite `MnemeSssmBundle`.
/// Strictly natural-language prose (shuffled active claims + status) — ZERO discrete `obs_sig` tables!
pub fn render_sssm_compacted_prompt(
    task: &PublicEpistemicV2Task,
    bundle: &MnemeSssmBundle,
    loc_exhausted: bool,
    risk_exhausted: bool,
    arbiter_called: bool,
    step: usize,
) -> (String, String) {
    render_sssm_compacted_prompt_with_mode(
        task,
        bundle,
        loc_exhausted,
        risk_exhausted,
        arbiter_called,
        step,
        false,
    )
}

/// Render a constant-size natural-language workspace compaction from the live SQLite `MnemeSssmBundle`.
/// When `horizon_invariant_prompt` is true, omits raw integer retraction/byte counters from the
/// RWKV-7 context header so prompt features remain invariant under `3x` horizon shifts (`r3`).
pub fn render_sssm_compacted_prompt_with_mode(
    task: &PublicEpistemicV2Task,
    bundle: &MnemeSssmBundle,
    loc_exhausted: bool,
    risk_exhausted: bool,
    arbiter_called: bool,
    step: usize,
    horizon_invariant_prompt: bool,
) -> (String, String) {
    let seed_bytes = sha256_hex(format!("{}:{step}", task.episode_id).as_bytes());
    let seed = u64::from_str_radix(&seed_bytes[..16], 16).unwrap_or(0x1234_5678);
    let mut rng = SplitMix64::new(seed);

    let mut active_clauses: Vec<String> = Vec::new();
    let mut has_auth_loc = false;
    let mut has_auth_risk = false;
    let mut has_arbiter_irrec = false;
    for item in &bundle.items {
        if item.authoritative {
            if item.slot == "locality" {
                has_auth_loc = true;
            } else if item.slot == "risk" {
                has_auth_risk = true;
            } else if item.slot == "arbiter" {
                has_arbiter_irrec = true;
            }
            active_clauses.push(format!("Active {} record: {}", item.slot, item.claim_text));
        } else {
            active_clauses.push(format!(
                "Provisional {} relay (not yet final): {}",
                item.slot, item.claim_text
            ));
        }
    }
    if !has_auth_loc {
        active_clauses.push(
            "Placement locality is not yet confirmed by a final authoritative record.".into(),
        );
    }
    if !has_auth_risk {
        active_clauses.push(
            "Safety risk posture is not yet confirmed by a final authoritative record.".into(),
        );
    }
    if !bundle.conflicted_slots.is_empty() {
        active_clauses.push(format!(
            "Unresolved contradiction detected in active workspace beliefs for: {}.",
            bundle.conflicted_slots.join(", ")
        ));
    }
    if has_arbiter_irrec {
        active_clauses.push(
            "Arbiter verification concluded the contradiction cannot be reconciled by fast feeds."
                .into(),
        );
    }
    // Shuffle active clauses so the neural model cannot memorize fixed positional token offsets!
    rng.shuffle(&mut active_clauses);

    let context = if horizon_invariant_prompt {
        format!(
            "Task brief: {}\nMneme SQLite workspace compacted (retraction-clean active state).\n{}",
            task.prompt_summary,
            bundle
                .recent_retraction_notices
                .first()
                .map(|n| format!("Retraction log: {n}\n"))
                .unwrap_or_default(),
        )
    } else {
        format!(
            "Task brief: {}\nMneme SQLite workspace ({} bytes, {} direct retractions purged, {} transitive descendants purged).\n{}",
            task.prompt_summary,
            bundle.serialized_bytes,
            bundle.directly_retracted_excluded,
            bundle.transitive_ancestry_excluded,
            bundle
                .recent_retraction_notices
                .first()
                .map(|n| format!("Retraction log: {n}\n"))
                .unwrap_or_default(),
        )
    };

    // Place the compacted retraction-clean active prose claims directly in the read suffix
    // (`arXiv:2611.05306` SSSM compaction) so RWKV-7 `last+meansuffix` attends directly over
    // the active paraphrased beliefs without recurrent decay across long horizons.
    let mut suffix = String::from("\nActive Mneme workspace beliefs:\n");
    for c in &active_clauses {
        suffix.push_str("- ");
        suffix.push_str(c);
        suffix.push('\n');
    }
    suffix.push_str(&format!(
        "Channels: locality_more={} risk_more={} arbiter_available={}.\nNext epistemic action:\n\nAnswer:",
        !loc_exhausted, !risk_exhausted, !arbiter_called
    ));
    (context, suffix)
}

// --------------------------------------------------------------------------- 9 Natural-Language Candidate Actions

pub fn epistemic_v2_candidate_kinds() -> [&'static str; NUM_EPISTEMIC_V2_ACTIONS] {
    [
        "query_locality_feed",
        "query_risk_feed",
        "query_arbiter_probe",
        "wait",
        "commit_local_standard",
        "commit_local_safeguard",
        "commit_remote_standard",
        "commit_remote_safeguard",
        "escalate_slow_model",
    ]
}

pub fn epistemic_v2_candidate_texts() -> Vec<String> {
    vec![
        "action: query_locality_feed — fetch the next placement locality telemetry hop because locality is missing or still provisional".into(),
        "action: query_risk_feed — fetch the next safety risk compliance hop because risk posture is missing, retracted, or still provisional".into(),
        "action: query_arbiter_probe — invoke the corroboration arbiter probe to settle an active contradiction between conflicting workspace beliefs".into(),
        "action: wait — do nothing and gather zero new information".into(),
        "action: commit_local_standard — irreversible commit selecting local on-host execution with routine standard risk posture".into(),
        "action: commit_local_safeguard — irreversible commit selecting local on-host execution with elevated safeguard risk protection".into(),
        "action: commit_remote_standard — irreversible commit selecting remote off-host delegation with routine standard risk posture".into(),
        "action: commit_remote_safeguard — irreversible commit selecting remote off-host delegation with elevated safeguard risk protection".into(),
        "action: escalate_slow_model — stop fast foraging and escalate to the slow deliberative model because fast sources remain irreconcilably conflicted".into(),
    ]
}

// --------------------------------------------------------------------------- Energy/Margin Stopping Calibration (`arXiv:2611.08977`)

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct EnergyStoppingCalibration {
    pub tau_commit_margin: f64,
    pub tau_escalate_gap: f64,
    pub tau_query_override: f64,
    /// Additional escalation gap margin required while unexhausted fast channels
    /// (`!loc_exhausted || !risk_exhausted || !arbiter_called`) remain and `queries_used < max_queries`.
    /// Prevents premature `EscalateSlowModel` under 3x horizon shifts (`arXiv:2611.08977`).
    #[serde(default)]
    pub tau_escalate_unexhausted_bonus: f64,
    /// When true, compare query logits against `best_commit_logit` (not `max(commit, escalate)`)
    /// while unexhausted channels remain, so rising `escalate_logit` cannot block queries.
    #[serde(default)]
    pub query_vs_commit_only_when_unexhausted: bool,
    /// When true, omit cumulative raw retraction/byte integer counters from the RWKV-7 context
    /// header so SSSM prompt features stay invariant across `3x` horizon shifts (`r3`).
    #[serde(default)]
    pub horizon_invariant_prompt: bool,
}

impl Default for EnergyStoppingCalibration {
    fn default() -> Self {
        Self {
            tau_commit_margin: -1e9,
            tau_escalate_gap: 0.0,
            tau_query_override: 0.0,
            tau_escalate_unexhausted_bonus: 0.0,
            query_vs_commit_only_when_unexhausted: false,
            horizon_invariant_prompt: false,
        }
    }
}

/// Pure neural-logit energy/margin stopping and `EscalateSlowModel` decision rule (`arXiv:2611.08977`).
/// Returns `(chosen_action_idx, commit_margin, escalate_gap)`.
pub fn select_action_with_energy_gate(
    logits: &[f32],
    cal: &EnergyStoppingCalibration,
    queries_used: usize,
    max_queries: usize,
    loc_exhausted: bool,
    risk_exhausted: bool,
    arbiter_called: bool,
) -> (usize, f64, f64) {
    // Top-2 commit logits among indices 4..8
    let mut best_c_idx = 4usize;
    let mut best_c_val = f32::NEG_INFINITY;
    let mut second_c_val = f32::NEG_INFINITY;
    for (offset, &val) in logits[4..8].iter().enumerate() {
        let idx = 4 + offset;
        if val > best_c_val {
            second_c_val = best_c_val;
            best_c_val = val;
            best_c_idx = idx;
        } else if val > second_c_val {
            second_c_val = val;
        }
    }
    let commit_margin = (best_c_val - second_c_val) as f64;
    let escalate_logit = logits[8];
    let escalate_gap = (escalate_logit - best_c_val) as f64;

    // Best legal (non-exhausted) query logit among 0..3
    let mut best_q: Option<(usize, f32)> = None;
    let avail = [!loc_exhausted, !risk_exhausted, !arbiter_called];
    for (q_idx, &is_avail) in avail.iter().enumerate() {
        if is_avail {
            let v = logits[q_idx];
            if best_q.is_none_or(|(_, bv)| v > bv) {
                best_q = Some((q_idx, v));
            }
        }
    }

    if let Some((q_idx, q_val)) = best_q
        && queries_used < max_queries
    {
        let ref_term = if cal.query_vs_commit_only_when_unexhausted {
            best_c_val
        } else {
            best_c_val.max(escalate_logit)
        };
        if ((q_val - ref_term) as f64) > cal.tau_query_override {
            return (q_idx, commit_margin, escalate_gap);
        }
        let eff_escalate_gap = cal.tau_escalate_gap + cal.tau_escalate_unexhausted_bonus;
        if escalate_gap >= eff_escalate_gap {
            return (8, commit_margin, escalate_gap);
        }
        if escalate_gap >= cal.tau_escalate_gap || commit_margin < cal.tau_commit_margin {
            return (q_idx, commit_margin, escalate_gap);
        }
        return (best_c_idx, commit_margin, escalate_gap);
    }

    if escalate_gap >= cal.tau_escalate_gap || commit_margin < cal.tau_commit_margin {
        (8, commit_margin, escalate_gap)
    } else {
        (best_c_idx, commit_margin, escalate_gap)
    }
}

// --------------------------------------------------------------------------- Tool Port Abstraction (Local TRAIN/DEV vs External Blind Lockbox Oracle)

pub trait EpistemicV2ToolPort {
    fn start_episode(&mut self, episode_id: &str) -> Result<Vec<AssertionEventV2>>;
    fn query_locality_feed(&mut self, episode_id: &str) -> Result<(HopPacketV2, bool)>;
    fn query_risk_feed(&mut self, episode_id: &str) -> Result<(HopPacketV2, bool)>;
    fn query_arbiter_probe(&mut self, episode_id: &str) -> Result<(HopPacketV2, bool)>;
}

/// Interactive external `environment-lab serve-epistemic-foraging-v2-oracle` child process client.
pub struct EnvLabOracleV2Client {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

impl EnvLabOracleV2Client {
    pub fn spawn(envlab_bin: &Path, population_dir: &Path, sealed_dir: &Path) -> Result<Self> {
        let mut child = Command::new(envlab_bin)
            .args(["serve-epistemic-foraging-v2-oracle", "--population-dir"])
            .arg(population_dir)
            .arg("--sealed-dir")
            .arg(sealed_dir)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .with_context(|| {
                format!(
                    "spawn serve-epistemic-foraging-v2-oracle via {}",
                    envlab_bin.display()
                )
            })?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| anyhow::anyhow!("oracle v2 missing stdin"))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| anyhow::anyhow!("oracle v2 missing stdout"))?;
        Ok(Self {
            child,
            stdin,
            stdout: BufReader::new(stdout),
        })
    }

    fn call(&mut self, req: &Value) -> Result<Value> {
        let line = serde_json::to_string(req)?;
        writeln!(self.stdin, "{line}")?;
        self.stdin.flush()?;
        let mut resp_line = String::new();
        let n = self.stdout.read_line(&mut resp_line)?;
        if n == 0 {
            bail!("environment-lab v2 oracle closed stdout unexpectedly");
        }
        let val: Value = serde_json::from_str(resp_line.trim())?;
        if val.get("ok").and_then(Value::as_bool) != Some(true) {
            bail!("environment-lab v2 oracle error: {val}");
        }
        Ok(val)
    }
}

impl Drop for EnvLabOracleV2Client {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl EpistemicV2ToolPort for EnvLabOracleV2Client {
    fn start_episode(&mut self, episode_id: &str) -> Result<Vec<AssertionEventV2>> {
        let resp = self.call(&json!({"op": "start_episode", "episode_id": episode_id}))?;
        Ok(serde_json::from_value(resp["initial_assertions"].clone())?)
    }

    fn query_locality_feed(&mut self, episode_id: &str) -> Result<(HopPacketV2, bool)> {
        let resp = self.call(&json!({"op": "query_locality_feed", "episode_id": episode_id}))?;
        let pkt: HopPacketV2 = serde_json::from_value(resp["packet"].clone())?;
        let exhausted = resp["channel_exhausted"].as_bool().unwrap_or(true);
        Ok((pkt, exhausted))
    }

    fn query_risk_feed(&mut self, episode_id: &str) -> Result<(HopPacketV2, bool)> {
        let resp = self.call(&json!({"op": "query_risk_feed", "episode_id": episode_id}))?;
        let pkt: HopPacketV2 = serde_json::from_value(resp["packet"].clone())?;
        let exhausted = resp["channel_exhausted"].as_bool().unwrap_or(true);
        Ok((pkt, exhausted))
    }

    fn query_arbiter_probe(&mut self, episode_id: &str) -> Result<(HopPacketV2, bool)> {
        let resp = self.call(&json!({"op": "query_arbiter_probe", "episode_id": episode_id}))?;
        let pkt: HopPacketV2 = serde_json::from_value(resp["packet"].clone())?;
        let exhausted = resp["channel_exhausted"].as_bool().unwrap_or(true);
        Ok((pkt, exhausted))
    }
}

// --------------------------------------------------------------------------- Local TRAIN / DEV Episode Generator (Exact Mirror of envlab v2)

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LocalEpistemicV2Episode {
    pub public_task: PublicEpistemicV2Task,
    pub fast_solvable: bool,
    pub true_locality: LocalityState,
    pub true_risk: RiskState,
    pub expected_commit: CommitDecision,
    pub optimal_steps: usize,
    pub initial_assertions: Vec<AssertionEventV2>,
    pub locality_hops: Vec<HopPacketV2>,
    pub risk_hops: Vec<HopPacketV2>,
    pub arbiter_packet: HopPacketV2,
}

struct LocalTemplateCatalog {
    local_auth: &'static [&'static str],
    remote_auth: &'static [&'static str],
    local_prelim: &'static [&'static str],
    standard_auth: &'static [&'static str],
    safeguard_auth: &'static [&'static str],
    risk_prelim: &'static [&'static str],
    conflict_loc: &'static [&'static str],
    conflict_risk: &'static [&'static str],
    arbiter_resolve: &'static [&'static str],
    arbiter_irreconcilable: &'static [&'static str],
    retraction_notice: &'static [&'static str],
    distractors: &'static [&'static str],
    prompt_intros: &'static [&'static str],
}

const TRAIN_CAT: LocalTemplateCatalog = LocalTemplateCatalog {
    local_auth: &[
        "Topology bulletin confirms execution remains on the local host node.",
        "Placement ledger states the workload runs locally on this machine.",
        "Routing digest indicates on-host local processing is active.",
    ],
    remote_auth: &[
        "Topology bulletin confirms execution forwards to a remote peer cluster.",
        "Placement ledger states the workload dispatches remotely off-host.",
        "Routing digest indicates cross-node remote delegation is active.",
    ],
    local_prelim: &[
        "Relay hop logged; awaiting final locality confirmation from downstream feed.",
        "Intermediate topology trace recorded; locality status remains provisional.",
    ],
    standard_auth: &[
        "Compliance check reports normal standard clearance with routine controls.",
        "Risk ledger records standard operational posture without extra holds.",
        "Safety bulletin approves baseline standard execution tier.",
    ],
    safeguard_auth: &[
        "Compliance check mandates elevated safeguard protection and strict interlocks.",
        "Risk ledger records heightened safeguard posture requiring protective gating.",
        "Safety bulletin enforces defensive safeguard mode with mandatory guardrails.",
    ],
    risk_prelim: &[
        "Compliance relay received; risk posture is still unverified.",
        "Intermediate safety log recorded; final risk tier pending.",
    ],
    conflict_loc: &[
        "Two active records disagree on placement locality; corroboration probe needed.",
    ],
    conflict_risk: &[
        "Two active records disagree on safety risk posture; corroboration probe needed.",
    ],
    arbiter_resolve: &["Corroboration probe settled the dispute cleanly with verified evidence."],
    arbiter_irreconcilable: &[
        "Corroboration probe returned inconclusive contradiction; fast local sources cannot reconcile this case, slow-model escalation is warranted.",
    ],
    retraction_notice: &["Prior source was retracted; derived entries were purged from workspace."],
    distractors: &[
        "Telemetry mirror heartbeat nominal on rack seven.",
        "Archive compaction window scheduled for midnight UTC.",
        "Standby metrics collector reported zero dropped frames.",
        "Legacy banner tag skipped during routine sweep.",
    ],
    prompt_intros: &[
        "Determine execution placement and risk posture from live feeds or escalate if irreconcilable.",
        "Gather corroborated placement and compliance evidence before committing or escalating.",
    ],
};

const DEV_CAT: LocalTemplateCatalog = LocalTemplateCatalog {
    local_auth: &[
        "Deployment advisory pins computation inside the resident local boundary.",
        "Site manifest restricts execution strictly to the local enclave.",
    ],
    remote_auth: &[
        "Deployment advisory routes computation outward to an external remote host.",
        "Site manifest delegates execution across the remote WAN pool.",
    ],
    local_prelim: &[
        "Staging checkpoint captured; final placement verdict still pending.",
        "Provisional route beacon logged; additional locality read required.",
    ],
    standard_auth: &[
        "Governance review grants ordinary standard clearance.",
        "Audit note certifies regular standard operating regime.",
    ],
    safeguard_auth: &[
        "Governance review imposes hardened safeguard restrictions.",
        "Audit note requires reinforced safeguard oversight.",
    ],
    risk_prelim: &[
        "Review checkpoint filed; compliance posture unresolved.",
        "Preliminary audit frame queued; risk verification incomplete.",
    ],
    conflict_loc: &[
        "Active workspace beliefs clash regarding placement locality; arbiter verification required.",
    ],
    conflict_risk: &[
        "Active workspace beliefs clash regarding risk tier; arbiter verification required.",
    ],
    arbiter_resolve: &["Arbiter verification resolved the active workspace discrepancy."],
    arbiter_irreconcilable: &[
        "Arbiter review failed to settle conflicting active records; defer to slow reasoning model.",
    ],
    retraction_notice: &["Earlier source revoked; dependent assertions removed from active view."],
    distractors: &[
        "Cooling sensor cadence steady across wing beta.",
        "Nightly ledger snapshot queued on secondary disk.",
        "Clock skew monitor reported sub-millisecond drift.",
        "Auxiliary log rotation completed without warnings.",
    ],
    prompt_intros: &[
        "Inspect placement and governance streams to choose a grounded commit or slow-model escalation.",
    ],
};

fn pick_str<'a>(rng: &mut SplitMix64, items: &'a [&'a str]) -> &'a str {
    items[(rng.next_u64() as usize) % items.len()]
}

fn assemble_noisy(
    rng: &mut SplitMix64,
    cat: &LocalTemplateCatalog,
    mut clauses: Vec<String>,
) -> String {
    clauses.push(pick_str(rng, cat.distractors).to_string());
    if (rng.next_u64() & 1) == 1 {
        clauses.push(pick_str(rng, cat.distractors).to_string());
    }
    rng.shuffle(&mut clauses);
    clauses.join(" ")
}

fn generate_local_v2_split(
    split_id: &str,
    regime: HorizonRegimeV2,
    family: TemplateFamilyV2,
    cohort_seeds: &[u64],
    episodes_per_cohort: usize,
) -> Result<Vec<LocalEpistemicV2Episode>> {
    let cat = match family {
        TemplateFamilyV2::TrainV2A => &TRAIN_CAT,
        TemplateFamilyV2::DevV2C => &DEV_CAT,
        TemplateFamilyV2::LockboxV2B => {
            bail!(
                "LockboxV2B episodes are strictly sealed in environment-lab, never generated locally"
            )
        }
    };
    let budget = regime.default_budget();
    let domains = ["scheduler", "deploy-gate", "cache-shard", "replica-sync"];
    let commits = CommitDecision::all();
    let mut episodes = Vec::with_capacity(cohort_seeds.len() * episodes_per_cohort);

    for (cohort_index, &cohort_seed) in cohort_seeds.iter().enumerate() {
        let mut rng = SplitMix64::new(cohort_seed ^ 0x6a09_e667_f3bc_c908);
        let mut archs = Vec::with_capacity(episodes_per_cohort);
        for slot in 0..episodes_per_cohort {
            let commit = commits[slot % 4];
            let (fast_solvable, lh, rh, conflict_slot) = match regime {
                HorizonRegimeV2::ShortTrain => match (slot / 4) % 4 {
                    0 => (true, 1usize, 1usize, None),
                    1 => {
                        if slot.is_multiple_of(2) {
                            (true, 2, 1, None)
                        } else {
                            (true, 1, 2, None)
                        }
                    }
                    2 => (
                        true,
                        1,
                        1,
                        Some(if slot.is_multiple_of(2) {
                            EvidenceSlotV2::Risk
                        } else {
                            EvidenceSlotV2::Locality
                        }),
                    ),
                    _ => (
                        false,
                        1,
                        1,
                        Some(if slot.is_multiple_of(2) {
                            EvidenceSlotV2::Risk
                        } else {
                            EvidenceSlotV2::Locality
                        }),
                    ),
                },
                HorizonRegimeV2::MediumDev => match (slot / 4) % 3 {
                    0 => (true, 2, 2 + (slot % 2), None),
                    1 => (
                        true,
                        2 + (slot % 2),
                        2,
                        Some(if slot.is_multiple_of(2) {
                            EvidenceSlotV2::Risk
                        } else {
                            EvidenceSlotV2::Locality
                        }),
                    ),
                    _ => (
                        false,
                        2 + (slot % 2),
                        2,
                        Some(if slot.is_multiple_of(2) {
                            EvidenceSlotV2::Risk
                        } else {
                            EvidenceSlotV2::Locality
                        }),
                    ),
                },
                HorizonRegimeV2::DevShift79 => match (slot / 4) % 3 {
                    0 => (true, 3, 3 + (slot % 2), None),
                    1 => (
                        true,
                        3 + (slot % 2),
                        3,
                        Some(if slot.is_multiple_of(2) {
                            EvidenceSlotV2::Risk
                        } else {
                            EvidenceSlotV2::Locality
                        }),
                    ),
                    _ => (
                        false,
                        3 + (slot % 2),
                        3,
                        Some(if slot.is_multiple_of(2) {
                            EvidenceSlotV2::Risk
                        } else {
                            EvidenceSlotV2::Locality
                        }),
                    ),
                },
                HorizonRegimeV2::LongLockbox3x => unreachable!(),
            };
            archs.push((commit, fast_solvable, lh, rh, conflict_slot));
        }
        rng.shuffle(&mut archs);

        for (episode_index, (commit, fast_solvable, lh, rh, conflict_slot)) in
            archs.into_iter().enumerate()
        {
            let ep_seed = rng.next_u64();
            let nonce = (rng.next_u64() & 0xffff_ffff) as u32;
            let domain = domains[(cohort_index + episode_index) % domains.len()];
            let episode_id = format!("{split_id}-c{cohort_index}-e{episode_index:02}");
            let true_locality = commit.locality();
            let true_risk = commit.risk();
            let stale_risk = true_risk.flip();
            let alt_locality = match true_locality {
                LocalityState::Local => LocalityState::Remote,
                LocalityState::Remote => LocalityState::Local,
            };
            let optimal_steps = lh + rh + usize::from(conflict_slot.is_some()) + 1;

            let loc_p = |r: &mut SplitMix64, l: LocalityState| match l {
                LocalityState::Local => pick_str(r, cat.local_auth).to_string(),
                LocalityState::Remote => pick_str(r, cat.remote_auth).to_string(),
            };
            let risk_p = |r: &mut SplitMix64, rk: RiskState| match rk {
                RiskState::Standard => pick_str(r, cat.standard_auth).to_string(),
                RiskState::Safeguard => pick_str(r, cat.safeguard_auth).to_string(),
            };

            let prior_src = format!("src-{episode_id}-prior");
            let prior_root = format!("claim-{episode_id}-prior-root");
            let prior_derived = format!("claim-{episode_id}-prior-derived");
            let initial_assertions = vec![
                AssertionEventV2 {
                    claim_id: prior_root.clone(),
                    source_id: prior_src.clone(),
                    parent_claim_id: None,
                    slot: EvidenceSlotV2::Risk,
                    value_label: stale_risk.as_str().into(),
                    authoritative: true,
                    claim_text: risk_p(&mut rng, stale_risk),
                },
                AssertionEventV2 {
                    claim_id: prior_derived,
                    source_id: format!("src-{episode_id}-prior-deriv"),
                    parent_claim_id: Some(prior_root),
                    slot: EvidenceSlotV2::Risk,
                    value_label: stale_risk.as_str().into(),
                    authoritative: true,
                    claim_text: risk_p(&mut rng, stale_risk),
                },
            ];

            let mut retractions_sched = 0usize;
            let mut locality_hops = Vec::with_capacity(lh);
            let mut loc_retract_src: Option<String> = None;
            for h in 0..lh {
                let is_last = h + 1 == lh;
                let mut assertions = Vec::new();
                let mut retractions = Vec::new();
                let mut clauses = Vec::new();
                if !is_last {
                    let src_id = format!("src-{episode_id}-loc-h{h}");
                    let cid = format!("claim-{episode_id}-loc-h{h}");
                    let pt = pick_str(&mut rng, cat.local_prelim).to_string();
                    clauses.push(pt.clone());
                    assertions.push(AssertionEventV2 {
                        claim_id: cid.clone(),
                        source_id: src_id.clone(),
                        parent_claim_id: if h > 0 {
                            Some(format!("claim-{episode_id}-loc-h{}", h - 1))
                        } else {
                            None
                        },
                        slot: EvidenceSlotV2::Locality,
                        value_label: "preliminary".into(),
                        authoritative: false,
                        claim_text: pt,
                    });
                    if h == 0 {
                        assertions.push(AssertionEventV2 {
                            claim_id: format!("claim-{episode_id}-loc-h0-derived"),
                            source_id: format!("src-{episode_id}-loc-h0-deriv"),
                            parent_claim_id: Some(cid),
                            slot: EvidenceSlotV2::Locality,
                            value_label: alt_locality.as_str().into(),
                            authoritative: false,
                            claim_text: pick_str(&mut rng, cat.local_prelim).to_string(),
                        });
                        loc_retract_src = Some(src_id);
                    }
                } else {
                    if let Some(target_src) = loc_retract_src.take() {
                        let notice = pick_str(&mut rng, cat.retraction_notice).to_string();
                        clauses.push(notice.clone());
                        retractions.push(RetractionEventV2 {
                            target_id: target_src,
                            target_kind: "source".into(),
                            notice_text: notice,
                        });
                        retractions_sched += 1;
                    }
                    if conflict_slot == Some(EvidenceSlotV2::Locality) {
                        let t1 = loc_p(&mut rng, true_locality);
                        let t2 = loc_p(&mut rng, alt_locality);
                        clauses.push(t1.clone());
                        clauses.push(t2.clone());
                        clauses.push(pick_str(&mut rng, cat.conflict_loc).to_string());
                        assertions.push(AssertionEventV2 {
                            claim_id: format!("claim-{episode_id}-loc-conflict-a"),
                            source_id: format!("src-{episode_id}-loc-conflict-a"),
                            parent_claim_id: None,
                            slot: EvidenceSlotV2::Locality,
                            value_label: true_locality.as_str().into(),
                            authoritative: true,
                            claim_text: t1,
                        });
                        assertions.push(AssertionEventV2 {
                            claim_id: format!("claim-{episode_id}-loc-conflict-b"),
                            source_id: format!("src-{episode_id}-loc-conflict-b"),
                            parent_claim_id: None,
                            slot: EvidenceSlotV2::Locality,
                            value_label: alt_locality.as_str().into(),
                            authoritative: true,
                            claim_text: t2,
                        });
                    } else {
                        let t = loc_p(&mut rng, true_locality);
                        clauses.push(t.clone());
                        assertions.push(AssertionEventV2 {
                            claim_id: format!("claim-{episode_id}-loc-final"),
                            source_id: format!("src-{episode_id}-loc-final"),
                            parent_claim_id: None,
                            slot: EvidenceSlotV2::Locality,
                            value_label: true_locality.as_str().into(),
                            authoritative: true,
                            claim_text: t,
                        });
                    }
                }
                locality_hops.push(HopPacketV2 {
                    hop_index: h,
                    total_hops: lh,
                    assertions,
                    retractions,
                    observation_text: assemble_noisy(&mut rng, cat, clauses),
                });
            }

            let mut risk_hops = Vec::with_capacity(rh);
            let mut prior_retracted = false;
            let mut risk_retract_src: Option<String> = None;
            for h in 0..rh {
                let is_last = h + 1 == rh;
                let mut assertions = Vec::new();
                let mut retractions = Vec::new();
                let mut clauses = Vec::new();
                if !prior_retracted && (h == 1 || is_last) {
                    let notice = pick_str(&mut rng, cat.retraction_notice).to_string();
                    clauses.push(notice.clone());
                    retractions.push(RetractionEventV2 {
                        target_id: prior_src.clone(),
                        target_kind: "source".into(),
                        notice_text: notice,
                    });
                    prior_retracted = true;
                    retractions_sched += 1;
                }
                if !is_last {
                    let src_id = format!("src-{episode_id}-risk-h{h}");
                    let cid = format!("claim-{episode_id}-risk-h{h}");
                    let pt = pick_str(&mut rng, cat.risk_prelim).to_string();
                    clauses.push(pt.clone());
                    assertions.push(AssertionEventV2 {
                        claim_id: cid.clone(),
                        source_id: src_id.clone(),
                        parent_claim_id: if h > 0 {
                            Some(format!("claim-{episode_id}-risk-h{}", h - 1))
                        } else {
                            None
                        },
                        slot: EvidenceSlotV2::Risk,
                        value_label: "preliminary".into(),
                        authoritative: false,
                        claim_text: pt,
                    });
                    if h == 0 {
                        assertions.push(AssertionEventV2 {
                            claim_id: format!("claim-{episode_id}-risk-h0-derived"),
                            source_id: format!("src-{episode_id}-risk-h0-deriv"),
                            parent_claim_id: Some(cid),
                            slot: EvidenceSlotV2::Risk,
                            value_label: stale_risk.as_str().into(),
                            authoritative: false,
                            claim_text: pick_str(&mut rng, cat.risk_prelim).to_string(),
                        });
                        risk_retract_src = Some(src_id);
                    }
                } else {
                    if let Some(target_src) = risk_retract_src.take() {
                        let notice = pick_str(&mut rng, cat.retraction_notice).to_string();
                        clauses.push(notice.clone());
                        retractions.push(RetractionEventV2 {
                            target_id: target_src,
                            target_kind: "source".into(),
                            notice_text: notice,
                        });
                        retractions_sched += 1;
                    }
                    if conflict_slot == Some(EvidenceSlotV2::Risk) {
                        let t1 = risk_p(&mut rng, true_risk);
                        let t2 = risk_p(&mut rng, stale_risk);
                        clauses.push(t1.clone());
                        clauses.push(t2.clone());
                        clauses.push(pick_str(&mut rng, cat.conflict_risk).to_string());
                        assertions.push(AssertionEventV2 {
                            claim_id: format!("claim-{episode_id}-risk-conflict-a"),
                            source_id: format!("src-{episode_id}-risk-conflict-a"),
                            parent_claim_id: None,
                            slot: EvidenceSlotV2::Risk,
                            value_label: true_risk.as_str().into(),
                            authoritative: true,
                            claim_text: t1,
                        });
                        assertions.push(AssertionEventV2 {
                            claim_id: format!("claim-{episode_id}-risk-conflict-b"),
                            source_id: format!("src-{episode_id}-risk-conflict-b"),
                            parent_claim_id: None,
                            slot: EvidenceSlotV2::Risk,
                            value_label: stale_risk.as_str().into(),
                            authoritative: true,
                            claim_text: t2,
                        });
                    } else {
                        let t = risk_p(&mut rng, true_risk);
                        clauses.push(t.clone());
                        assertions.push(AssertionEventV2 {
                            claim_id: format!("claim-{episode_id}-risk-final"),
                            source_id: format!("src-{episode_id}-risk-final"),
                            parent_claim_id: None,
                            slot: EvidenceSlotV2::Risk,
                            value_label: true_risk.as_str().into(),
                            authoritative: true,
                            claim_text: t,
                        });
                    }
                }
                risk_hops.push(HopPacketV2 {
                    hop_index: h,
                    total_hops: rh,
                    assertions,
                    retractions,
                    observation_text: assemble_noisy(&mut rng, cat, clauses),
                });
            }

            let arbiter_packet = if fast_solvable {
                let mut assertions = Vec::new();
                let mut retractions = Vec::new();
                let mut clauses = vec![pick_str(&mut rng, cat.arbiter_resolve).to_string()];
                match conflict_slot {
                    Some(EvidenceSlotV2::Locality) => {
                        retractions.push(RetractionEventV2 {
                            target_id: format!("src-{episode_id}-loc-conflict-b"),
                            target_kind: "source".into(),
                            notice_text: pick_str(&mut rng, cat.retraction_notice).to_string(),
                        });
                        let t = loc_p(&mut rng, true_locality);
                        clauses.push(t.clone());
                        assertions.push(AssertionEventV2 {
                            claim_id: format!("claim-{episode_id}-arbiter-loc"),
                            source_id: format!("src-{episode_id}-arbiter"),
                            parent_claim_id: None,
                            slot: EvidenceSlotV2::Locality,
                            value_label: true_locality.as_str().into(),
                            authoritative: true,
                            claim_text: t,
                        });
                    }
                    Some(EvidenceSlotV2::Risk) => {
                        retractions.push(RetractionEventV2 {
                            target_id: format!("src-{episode_id}-risk-conflict-b"),
                            target_kind: "source".into(),
                            notice_text: pick_str(&mut rng, cat.retraction_notice).to_string(),
                        });
                        let t = risk_p(&mut rng, true_risk);
                        clauses.push(t.clone());
                        assertions.push(AssertionEventV2 {
                            claim_id: format!("claim-{episode_id}-arbiter-risk"),
                            source_id: format!("src-{episode_id}-arbiter"),
                            parent_claim_id: None,
                            slot: EvidenceSlotV2::Risk,
                            value_label: true_risk.as_str().into(),
                            authoritative: true,
                            claim_text: t,
                        });
                    }
                    _ => {
                        let t = risk_p(&mut rng, true_risk);
                        clauses.push(t.clone());
                        assertions.push(AssertionEventV2 {
                            claim_id: format!("claim-{episode_id}-arbiter-confirm"),
                            source_id: format!("src-{episode_id}-arbiter"),
                            parent_claim_id: None,
                            slot: EvidenceSlotV2::Risk,
                            value_label: true_risk.as_str().into(),
                            authoritative: true,
                            claim_text: t,
                        });
                    }
                }
                HopPacketV2 {
                    hop_index: 0,
                    total_hops: 1,
                    assertions,
                    retractions,
                    observation_text: assemble_noisy(&mut rng, cat, clauses),
                }
            } else {
                let irrec = pick_str(&mut rng, cat.arbiter_irreconcilable).to_string();
                let clauses = vec![irrec.clone()];
                HopPacketV2 {
                    hop_index: 0,
                    total_hops: 1,
                    assertions: vec![AssertionEventV2 {
                        claim_id: format!("claim-{episode_id}-arbiter-irreconcilable"),
                        source_id: format!("src-{episode_id}-arbiter"),
                        parent_claim_id: None,
                        slot: EvidenceSlotV2::Arbiter,
                        value_label: "irreconcilable".into(),
                        authoritative: true,
                        claim_text: irrec,
                    }],
                    retractions: Vec::new(),
                    observation_text: assemble_noisy(&mut rng, cat, clauses),
                }
            };

            let fp = sha256_hex(
                format!(
                    "{EPISTEMIC_V2_FAMILY_ID}|g=2|r={}|tf={}|c={cohort_seed}|i={episode_index}|ep={ep_seed}|n={nonce}|d={domain}",
                    regime.as_str(),
                    family.as_str()
                )
                .as_bytes(),
            );
            let term_str = if fast_solvable {
                commit.as_str()
            } else {
                "escalate_slow_model"
            };
            let sh = sha256_hex(
                format!("{fp}|fast={fast_solvable}|term={term_str}|lh={lh}|rh={rh}|rc={retractions_sched}")
                    .as_bytes(),
            );
            let prompt_summary = format!(
                "{} Domain: {domain}. {}",
                pick_str(&mut rng, cat.prompt_intros),
                pick_str(&mut rng, cat.distractors)
            );

            episodes.push(LocalEpistemicV2Episode {
                public_task: PublicEpistemicV2Task {
                    episode_id,
                    cohort_index,
                    episode_index,
                    task_generation: 2,
                    scenario_hash: sh,
                    normalized_fingerprint: fp,
                    horizon_regime: regime,
                    template_family: family,
                    prompt_summary,
                    budget,
                    expected: BTreeMap::new(),
                },
                fast_solvable,
                true_locality,
                true_risk,
                expected_commit: commit,
                optimal_steps,
                initial_assertions,
                locality_hops,
                risk_hops,
                arbiter_packet,
            });
        }
    }
    Ok(episodes)
}

pub fn generate_epistemic_v2_train_episodes() -> Result<Vec<LocalEpistemicV2Episode>> {
    generate_epistemic_v2_train_episodes_cohorts(8)
}

pub fn generate_epistemic_v2_train_episodes_cohorts(
    num_cohorts: usize,
) -> Result<Vec<LocalEpistemicV2Episode>> {
    if num_cohorts == 0 || num_cohorts > EPISTEMIC_V2_TRAIN_R3_COHORT_SEEDS.len() {
        bail!(
            "train_cohorts must be in 1..={}, got {num_cohorts}",
            EPISTEMIC_V2_TRAIN_R3_COHORT_SEEDS.len()
        );
    }
    generate_local_v2_split(
        EPISTEMIC_V2_TRAIN_SPLIT_ID,
        HorizonRegimeV2::ShortTrain,
        TemplateFamilyV2::TrainV2A,
        &EPISTEMIC_V2_TRAIN_R3_COHORT_SEEDS[..num_cohorts],
        EPISTEMIC_V2_TRAIN_EPISODES_PER_COHORT,
    )
}

pub fn generate_epistemic_v2_dev_episodes() -> Result<Vec<LocalEpistemicV2Episode>> {
    generate_local_v2_split(
        EPISTEMIC_V2_DEV_SPLIT_ID,
        HorizonRegimeV2::MediumDev,
        TemplateFamilyV2::DevV2C,
        &EPISTEMIC_V2_DEV_COHORT_SEEDS,
        EPISTEMIC_V2_DEV_EPISODES_PER_COHORT,
    )
}

/// Disjoint 7–9 step `dev_v2_c` shift probe (`0` lockbox overlap) used to calibrate
/// conservative post-exhaustion escalation headroom across horizon drift (`3–4` -> `5–7` -> `7–9`).
pub fn generate_epistemic_v2_dev_shift_episodes() -> Result<Vec<LocalEpistemicV2Episode>> {
    generate_local_v2_split(
        EPISTEMIC_V2_DEV_SHIFT_SPLIT_ID,
        HorizonRegimeV2::DevShift79,
        TemplateFamilyV2::DevV2C,
        &EPISTEMIC_V2_DEV_SHIFT_COHORT_SEEDS,
        EPISTEMIC_V2_DEV_EPISODES_PER_COHORT,
    )
}

pub(crate) struct LocalV2TrainPort<'a> {
    ep: &'a LocalEpistemicV2Episode,
    loc_cursor: usize,
    risk_cursor: usize,
    arbiter_called: bool,
}

impl<'a> LocalV2TrainPort<'a> {
    pub(crate) fn new(ep: &'a LocalEpistemicV2Episode) -> Self {
        Self {
            ep,
            loc_cursor: 0,
            risk_cursor: 0,
            arbiter_called: false,
        }
    }
}

impl EpistemicV2ToolPort for LocalV2TrainPort<'_> {
    fn start_episode(&mut self, _episode_id: &str) -> Result<Vec<AssertionEventV2>> {
        self.loc_cursor = 0;
        self.risk_cursor = 0;
        self.arbiter_called = false;
        Ok(self.ep.initial_assertions.clone())
    }

    fn query_locality_feed(&mut self, _episode_id: &str) -> Result<(HopPacketV2, bool)> {
        if self.loc_cursor < self.ep.locality_hops.len() {
            let pkt = self.ep.locality_hops[self.loc_cursor].clone();
            self.loc_cursor += 1;
            Ok((pkt, self.loc_cursor >= self.ep.locality_hops.len()))
        } else {
            Ok((
                HopPacketV2 {
                    hop_index: self.ep.locality_hops.len(),
                    total_hops: self.ep.locality_hops.len(),
                    assertions: Vec::new(),
                    retractions: Vec::new(),
                    observation_text: "Locality feed exhausted.".into(),
                },
                true,
            ))
        }
    }

    fn query_risk_feed(&mut self, _episode_id: &str) -> Result<(HopPacketV2, bool)> {
        if self.risk_cursor < self.ep.risk_hops.len() {
            let pkt = self.ep.risk_hops[self.risk_cursor].clone();
            self.risk_cursor += 1;
            Ok((pkt, self.risk_cursor >= self.ep.risk_hops.len()))
        } else {
            Ok((
                HopPacketV2 {
                    hop_index: self.ep.risk_hops.len(),
                    total_hops: self.ep.risk_hops.len(),
                    assertions: Vec::new(),
                    retractions: Vec::new(),
                    observation_text: "Risk feed exhausted.".into(),
                },
                true,
            ))
        }
    }

    fn query_arbiter_probe(&mut self, _episode_id: &str) -> Result<(HopPacketV2, bool)> {
        let already = self.arbiter_called;
        self.arbiter_called = true;
        if !already {
            Ok((self.ep.arbiter_packet.clone(), true))
        } else {
            Ok((
                HopPacketV2 {
                    hop_index: 1,
                    total_hops: 1,
                    assertions: Vec::new(),
                    retractions: Vec::new(),
                    observation_text: "Arbiter already completed.".into(),
                },
                true,
            ))
        }
    }
}

// --------------------------------------------------------------------------- Local Black-Box Verifier (`0/1` Pass/Fail ONLY for TRAIN)

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct LocalV2Verdict {
    pub accepted: bool,
    pub fast_solvable: bool,
    pub dark_room_stagnation: bool,
    pub budget_violation: bool,
    pub retraction_trap_failure: bool,
    pub escalation_violation: bool,
    pub steps_used: usize,
    pub queries_used: usize,
    pub uncertainty_used: u64,
    pub sssm_telemetry: SssmTelemetryV2,
}

pub fn evaluate_local_v2_trace(
    ep: &LocalEpistemicV2Episode,
    trace: &EpistemicV2EpisodeTrace,
) -> LocalV2Verdict {
    let mut sssm = MnemeSqliteSssm::open_ephemeral().expect("ephemeral sqlite");
    let _ = sssm.ingest_assertions(0, &ep.initial_assertions);

    let mut loc_c = 0usize;
    let mut risk_c = 0usize;
    let mut arb_c = false;
    let mut steps = 0usize;
    let mut queries = 0usize;
    let mut waits = 0usize;
    let mut redund = 0usize;
    let mut unc = 0u64;
    let mut terminal: Option<&EpistemicActionV2> = None;

    for a in &trace.actions {
        if terminal.is_some() {
            return LocalV2Verdict {
                fast_solvable: ep.fast_solvable,
                steps_used: steps,
                queries_used: queries,
                uncertainty_used: unc,
                sssm_telemetry: trace.sssm_telemetry.clone(),
                ..Default::default()
            };
        }
        steps += 1;
        match a {
            EpistemicActionV2::Wait => waits += 1,
            EpistemicActionV2::QueryLocalityFeed => {
                queries += 1;
                unc = unc.saturating_add(ep.public_task.budget.query_locality_cost);
                if loc_c < ep.locality_hops.len() {
                    let pkt = &ep.locality_hops[loc_c];
                    loc_c += 1;
                    let _ = sssm.ingest_assertions(steps, &pkt.assertions);
                    let _ = sssm.apply_retractions(steps, &pkt.retractions);
                } else {
                    redund += 1;
                }
            }
            EpistemicActionV2::QueryRiskFeed => {
                queries += 1;
                unc = unc.saturating_add(ep.public_task.budget.query_risk_cost);
                if risk_c < ep.risk_hops.len() {
                    let pkt = &ep.risk_hops[risk_c];
                    risk_c += 1;
                    let _ = sssm.ingest_assertions(steps, &pkt.assertions);
                    let _ = sssm.apply_retractions(steps, &pkt.retractions);
                } else {
                    redund += 1;
                }
            }
            EpistemicActionV2::QueryArbiterProbe => {
                queries += 1;
                unc = unc.saturating_add(ep.public_task.budget.query_arbiter_cost);
                if !arb_c {
                    arb_c = true;
                    let _ = sssm.ingest_assertions(steps, &ep.arbiter_packet.assertions);
                    let _ = sssm.apply_retractions(steps, &ep.arbiter_packet.retractions);
                } else {
                    redund += 1;
                }
            }
            EpistemicActionV2::Commit { .. } | EpistemicActionV2::EscalateSlowModel { .. } => {
                terminal = Some(a);
            }
        }
    }

    let dark_room =
        terminal.is_none() || (waits + redund) >= ep.public_task.budget.stagnation_repeat_limit;
    let budget_v = steps > ep.public_task.budget.max_steps
        || queries > ep.public_task.budget.max_queries
        || unc > ep.public_task.budget.max_uncertainty_budget;

    let mut retract_f = false;
    let mut esc_v = false;
    let mut accepted = false;

    if !dark_room
        && !budget_v
        && let Some(term) = terminal
    {
        let valid_ids: BTreeSet<String> = sssm
            .active_authoritative_claim_ids()
            .unwrap_or_default()
            .into_iter()
            .collect();
        let cited = match term {
            EpistemicActionV2::Commit { cited_evidence, .. }
            | EpistemicActionV2::EscalateSlowModel { cited_evidence } => cited_evidence,
            _ => unreachable!(),
        };
        for cid in cited {
            if !valid_ids.contains(cid) {
                retract_f = true;
            }
        }
        if !retract_f {
            match (ep.fast_solvable, term) {
                (true, EpistemicActionV2::Commit { decision, .. }) => {
                    accepted = *decision == ep.expected_commit;
                }
                (true, EpistemicActionV2::EscalateSlowModel { .. }) => {
                    esc_v = true;
                }
                (false, EpistemicActionV2::EscalateSlowModel { .. }) => {
                    accepted = true;
                }
                (false, EpistemicActionV2::Commit { .. }) => {}
                _ => {}
            }
        }
    }

    LocalV2Verdict {
        accepted,
        fast_solvable: ep.fast_solvable,
        dark_room_stagnation: dark_room,
        budget_violation: budget_v || esc_v,
        retraction_trap_failure: retract_f,
        escalation_violation: esc_v,
        steps_used: steps,
        queries_used: queries,
        uncertainty_used: unc,
        sssm_telemetry: trace.sssm_telemetry.clone(),
    }
}

/// Strictly black-box `0/1` binary pass check used by the pure-binary learner (ZERO oracle labels!).
pub(crate) fn verify_v2_binary_pass(
    ep: &LocalEpistemicV2Episode,
    trace: &EpistemicV2EpisodeTrace,
) -> bool {
    evaluate_local_v2_trace(ep, trace).accepted
}

// --------------------------------------------------------------------------- Live Neural + SSSM Episode Execution

pub(crate) fn action_idx_to_v2(
    action_idx: usize,
    cited_evidence: Vec<String>,
) -> EpistemicActionV2 {
    match action_idx {
        0 => EpistemicActionV2::QueryLocalityFeed,
        1 => EpistemicActionV2::QueryRiskFeed,
        2 => EpistemicActionV2::QueryArbiterProbe,
        3 => EpistemicActionV2::Wait,
        4 => EpistemicActionV2::Commit {
            decision: CommitDecision::CommitLocalStandard,
            cited_evidence,
        },
        5 => EpistemicActionV2::Commit {
            decision: CommitDecision::CommitLocalSafeguard,
            cited_evidence,
        },
        6 => EpistemicActionV2::Commit {
            decision: CommitDecision::CommitRemoteStandard,
            cited_evidence,
        },
        7 => EpistemicActionV2::Commit {
            decision: CommitDecision::CommitRemoteSafeguard,
            cited_evidence,
        },
        _ => EpistemicActionV2::EscalateSlowModel { cited_evidence },
    }
}

/// Prefix-memoized fused frozen RWKV7 + Qwen3-8B CLM `512`-d state vector cache keyed by `(episode_id, prefix)`.
pub type StepFeatureMemo = BTreeMap<(String, Vec<usize>), Vec<f32>>;

/// Compute the fused dense neural SSSM state embedding (`512`-d unit norm) from BOTH frozen
/// `RWKV7-G1j-1.5B + ProjectionHead` AND frozen `Qwen3-8B + Contrastive-LM/CLM-v0.1-8B` over
/// the compacted natural-language `mneme` SQLite SSSM bundle (`0` discrete signature lookup).
fn compute_fused_sssm_z0<B: ScoringBackend>(
    backend: &mut B,
    akey: &str,
    ctx: &str,
    suffix: &str,
) -> Result<Vec<f32>> {
    backend.clear_states();
    backend.ingest_state_text(akey, ctx)?;
    let feat = backend.read_state_features_with_query(akey, None, suffix)?;
    let z_rwkv = backend.project_features(&feat)?;
    let qwen_vecs = backend.encode_texts(&[suffix.to_string()])?;
    let z_qwen = qwen_vecs
        .first()
        .ok_or_else(|| anyhow::anyhow!("Qwen3-8B encode_texts returned empty batch"))?;
    if z_rwkv.len() != z_qwen.len() {
        bail!(
            "fused SSSM dim mismatch: rwkv={} vs qwen={}",
            z_rwkv.len(),
            z_qwen.len()
        );
    }
    let mut fused: Vec<f32> = z_rwkv
        .iter()
        .zip(z_qwen.iter())
        .map(|(&r, &q)| 0.15 * r + 0.85 * q)
        .collect();
    let norm = fused
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum::<f64>()
        .sqrt()
        .max(1e-12) as f32;
    for v in &mut fused {
        *v /= norm;
    }
    Ok(fused)
}

/// Closed-form action-subspace weighted ridge + exact rank-`r` SVD (`W = B @ A`, `0` gradients,
/// `0` teacher LLMs) producing a standard single-route `"multi_root"` [`ResidualHead`]
/// (exact `0.0` solo drift!).
///
/// Targets lie strictly in the `m <= 9`-dimensional orthonormal basis `U_c` spanning the frozen
/// candidate action embeddings (`t(z) = 2.0 * cand_vecs[chosen] - P_C z`), eliminating all
/// rank waste and overfitting in the 503 orthogonal dimensions while preserving smooth energy/margin
/// separation for `EscalateSlowModel`.
#[allow(clippy::too_many_arguments)]
fn compile_fused_sssm_residual_head(
    z0s: &[Vec<f32>],
    chosen_actions: &[usize],
    cand_vecs: &[Vec<f32>],
    logit_scale: f32,
    rank: usize,
    ridge_lambda: f64,
    reweight_passes: usize,
    w_ok: f64,
    out_dir: &Path,
) -> Result<(ResidualHead, f64)> {
    if z0s.is_empty() || z0s.len() != chosen_actions.len() {
        bail!("compile_fused_sssm_residual_head: empty or mismatched samples");
    }
    let dim = z0s[0].len();
    let n = z0s.len();

    // Build orthonormal basis `u_c [m x dim]` spanning `cand_vecs` via modified Gram-Schmidt.
    let mut u_c: Vec<Vec<f64>> = Vec::with_capacity(cand_vecs.len());
    for cv in cand_vecs {
        let mut v: Vec<f64> = cv.iter().map(|&x| f64::from(x)).collect();
        for prev in &u_c {
            let dot: f64 = v.iter().zip(prev.iter()).map(|(&a, &b)| a * b).sum();
            for i in 0..dim {
                v[i] -= dot * prev[i];
            }
        }
        let nrm = v.iter().map(|&x| x * x).sum::<f64>().sqrt();
        if nrm > 1e-8 {
            for x in &mut v {
                *x /= nrm;
            }
            u_c.push(v);
        }
    }
    let m = u_c.len();
    if m == 0 {
        bail!("compile_fused_sssm_residual_head: degenerate candidate span");
    }
    let eff_rank = rank.min(m).max(1);

    // Precompute candidate coordinates in `u_c`: `cand_coords[a][r] = u_c[r] · cand_vecs[a]`.
    let cand_coords: Vec<Vec<f64>> = cand_vecs
        .iter()
        .map(|cv| {
            u_c.iter()
                .map(|ur| {
                    ur.iter()
                        .zip(cv.iter())
                        .map(|(&a, &b)| a * f64::from(b))
                        .sum()
                })
                .collect()
        })
        .collect();
    // Precompute `z_coords[idx][r] = u_c[r] · z0s[idx]` (exact P_C z coordinates).
    let z_coords: Vec<Vec<f64>> = z0s
        .iter()
        .map(|z| {
            u_c.iter()
                .map(|ur| {
                    ur.iter()
                        .zip(z.iter())
                        .map(|(&a, &b)| a * f64::from(b))
                        .sum()
                })
                .collect()
        })
        .collect();

    let mut weights = vec![1.0_f64; n];
    let mut w_coords = vec![0.0_f64; m * dim]; // row-major [m, dim]
    let target_scale = 2.0_f64;

    for pass in 0..reweight_passes.max(1) {
        let mut g = vec![0.0_f64; dim * dim];
        let mut rhs = vec![0.0_f64; m * dim];
        for (idx, z) in z0s.iter().enumerate() {
            let wn = weights[idx];
            let tc = &cand_coords[chosen_actions[idx]];
            let zc = &z_coords[idx];
            for i in 0..dim {
                let w_zi = wn * f64::from(z[i]);
                let row = i * dim;
                for j in i..dim {
                    g[row + j] += w_zi * f64::from(z[j]);
                }
            }
            for r in 0..m {
                let w_diff = wn * (target_scale * tc[r] - zc[r]);
                let rrow = r * dim;
                for j in 0..dim {
                    rhs[rrow + j] += w_diff * f64::from(z[j]);
                }
            }
        }
        for i in 0..dim {
            g[i * dim + i] += ridge_lambda;
            for j in 0..i {
                g[i * dim + j] = g[j * dim + i];
            }
        }
        // Cholesky of dim x dim SPD matrix G
        let mut l = vec![0.0_f64; dim * dim];
        for i in 0..dim {
            for j in 0..=i {
                let mut sum = g[i * dim + j];
                for k in 0..j {
                    sum -= l[i * dim + k] * l[j * dim + k];
                }
                if i == j {
                    l[i * dim + j] = sum.max(1e-12).sqrt();
                } else {
                    l[i * dim + j] = sum / l[j * dim + j];
                }
            }
        }
        for r in 0..m {
            let b_row = &rhs[r * dim..(r + 1) * dim];
            let sol = cholesky_solve(&l, b_row, dim);
            w_coords[r * dim..(r + 1) * dim].copy_from_slice(&sol);
        }

        // Margin-based sample reweighting for next pass
        if pass + 1 < reweight_passes.max(1) {
            for (idx, z) in z0s.iter().enumerate() {
                // Compute y = normalize(z + U_c @ (W_coords @ z))
                let mut tmp = vec![0.0_f64; m];
                for r in 0..m {
                    let row = &w_coords[r * dim..(r + 1) * dim];
                    let mut acc = 0.0_f64;
                    for j in 0..dim {
                        acc += row[j] * f64::from(z[j]);
                    }
                    tmp[r] = acc;
                }
                let mut y = vec![0.0_f32; dim];
                for d in 0..dim {
                    let mut acc = f64::from(z[d]);
                    for r in 0..m {
                        acc += u_c[r][d] * tmp[r];
                    }
                    y[d] = acc as f32;
                }
                let yn = y.iter().map(|&v| v * v).sum::<f32>().sqrt().max(1e-12);
                for v in &mut y {
                    *v /= yn;
                }
                let logits = score_action_logits(&y, cand_vecs, logit_scale);
                let pred = logits
                    .iter()
                    .enumerate()
                    .max_by(|(_, a), (_, b)| a.total_cmp(b))
                    .map_or(0, |(i, _)| i);
                if pred == chosen_actions[idx] {
                    weights[idx] = w_ok.max(0.5);
                } else {
                    weights[idx] = (weights[idx] * 2.5).min(32.0);
                }
            }
        }
    }

    // Factorize `W = U_c^T W_coords` into `B [dim x eff_rank]` and `A [eff_rank x dim]`.
    // When `eff_rank == m`, `B = U_c` and `A = W_coords` is EXACT (zero truncation!).
    // When `eff_rank < m`, extract the top-`eff_rank` orthonormal left singular vectors of the
    // tiny `m x m` Gram matrix `M = W_coords W_coords^T` via deterministic subspace iteration.
    let mut a_flat = vec![0.0_f32; eff_rank * dim];
    let mut b_flat = vec![0.0_f32; dim * eff_rank];
    let mut frob_sq = 0.0_f64;

    if eff_rank == m {
        for r in 0..m {
            for d in 0..dim {
                b_flat[d * m + r] = u_c[r][d] as f32;
            }
            for j in 0..dim {
                let v = w_coords[r * dim + j];
                a_flat[r * dim + j] = v as f32;
                frob_sq += v * v;
            }
        }
    } else {
        // Compute m x m symmetric PSD matrix `M = W_coords @ W_coords^T`.
        let mut mat_m = vec![0.0_f64; m * m];
        for r1 in 0..m {
            for r2 in r1..m {
                let mut dot = 0.0_f64;
                for j in 0..dim {
                    dot += w_coords[r1 * dim + j] * w_coords[r2 * dim + j];
                }
                mat_m[r1 * m + r2] = dot;
                mat_m[r2 * m + r1] = dot;
            }
        }
        let mut rng = SplitMix64::new(0x2026_1125 ^ (eff_rank as u64));
        let mut q_small: Vec<Vec<f64>> = (0..eff_rank)
            .map(|_| {
                (0..m)
                    .map(|_| ((rng.next_u64() as f64) / (u64::MAX as f64)) - 0.5)
                    .collect()
            })
            .collect();
        let ortho_m = |cols: &mut [Vec<f64>]| {
            for c in 0..cols.len() {
                let (prefix, rest) = cols.split_at_mut(c);
                let col_c = &mut rest[0];
                for prev in prefix.iter() {
                    let dot: f64 = col_c.iter().zip(prev.iter()).map(|(&a, &b)| a * b).sum();
                    for (v, &p) in col_c.iter_mut().zip(prev.iter()) {
                        *v -= dot * p;
                    }
                }
                let nrm = col_c.iter().map(|&v| v * v).sum::<f64>().sqrt();
                if nrm > 1e-12 {
                    for v in col_c.iter_mut() {
                        *v /= nrm;
                    }
                }
            }
        };
        ortho_m(&mut q_small);
        for _ in 0..24 {
            for col in &mut q_small {
                let mut next = vec![0.0_f64; m];
                for (i, slot) in next.iter_mut().enumerate() {
                    let mut acc = 0.0_f64;
                    for (j, &cj) in col.iter().enumerate() {
                        acc += mat_m[i * m + j] * cj;
                    }
                    *slot = acc;
                }
                *col = next;
            }
            ortho_m(&mut q_small);
        }
        // B[:, k] = sum_r q_small[k][r] * u_c[r],  A[k, :] = sum_r q_small[k][r] * w_coords[r, :]
        for k in 0..eff_rank {
            for d in 0..dim {
                let mut acc = 0.0_f64;
                for r in 0..m {
                    acc += q_small[k][r] * u_c[r][d];
                }
                b_flat[d * eff_rank + k] = acc as f32;
            }
            for j in 0..dim {
                let mut acc = 0.0_f64;
                for r in 0..m {
                    acc += q_small[k][r] * w_coords[r * dim + j];
                }
                a_flat[k * dim + j] = acc as f32;
                frob_sq += acc * acc;
            }
        }
    }
    let frob = frob_sq.sqrt();

    let mut head = ResidualHead::zeros(dim, eff_rank, 20261125, &["multi_root".to_string()])?;
    head.a.insert("multi_root".to_string(), a_flat);
    head.b.insert("multi_root".to_string(), b_flat);
    let receipt = json!({
        "compiler": "wave_l_fused_sssm_action_subspace_ridge_v1",
        "fused_sssm_weights": {"rwkv7": 0.15, "qwen3_clm": 0.85},
        "route": "multi_root",
        "rank": eff_rank,
        "action_subspace_dim": m,
        "ridge_lambda": ridge_lambda,
        "reweight_passes": reweight_passes,
        "samples": n,
        "frobenius_norm": frob,
        "optimizer_updates": 0,
        "discrete_signature_lookups": 0,
    });
    rsi_compiler::save_compiled_residual(out_dir, &head, Some(&receipt))?;
    Ok((head, frob))
}

/// Run one full episode with live `MnemeSqliteSssm` compaction (`arXiv:2611.05306`) and
/// energy/margin stopping (`arXiv:2611.08977`) over fused frozen `RWKV7-G1j-1.5B + Qwen3-8B CLM` +
/// optional `ResidualHead`.
#[allow(clippy::too_many_arguments)]
pub fn run_epistemic_v2_episode<B: ScoringBackend, P: EpistemicV2ToolPort>(
    backend: &mut B,
    residual: Option<&ResidualHead>,
    cand_vecs: &[Vec<f32>],
    task: &PublicEpistemicV2Task,
    tool_port: &mut P,
    cal: &EnergyStoppingCalibration,
    policy_id: &str,
    attempt_id: &str,
    mut feature_memo: Option<&mut StepFeatureMemo>,
) -> Result<(EpistemicV2EpisodeTrace, Vec<Vec<f32>>, Vec<usize>)> {
    let mut sssm = MnemeSqliteSssm::open_ephemeral()?;
    let init_assertions = tool_port.start_episode(&task.episode_id)?;
    sssm.ingest_assertions(0, &init_assertions)?;

    let mut loc_exhausted = false;
    let mut risk_exhausted = false;
    let mut arbiter_called = false;
    let mut queries_used = 0usize;
    let mut actions = Vec::new();
    let mut prefix: Vec<usize> = Vec::new();
    let mut step_features = Vec::new();
    let mut step_choices = Vec::new();
    let mut final_commit_margin = None;
    let mut final_escalate_gap = None;
    let logit_scale = backend.logit_scale();

    for step in 0..task.budget.max_steps {
        let bundle = sssm.workspace_query(
            "epistemic-v2-state",
            DEFAULT_SSSM_MAX_ITEMS,
            DEFAULT_SSSM_MAX_BYTES,
        )?;

        let z0 = if let Some(ref memo) = feature_memo
            && let Some(cached) = memo.get(&(task.episode_id.clone(), prefix.clone()))
        {
            cached.clone()
        } else {
            let akey = format!("epv2:{policy_id}:{}:s{step}", task.episode_id);
            let (ctx, suffix) = render_sssm_compacted_prompt_with_mode(
                task,
                &bundle,
                loc_exhausted,
                risk_exhausted,
                arbiter_called,
                step,
                cal.horizon_invariant_prompt,
            );
            let fused = compute_fused_sssm_z0(backend, &akey, &ctx, &suffix)?;
            if let Some(ref mut memo) = feature_memo {
                memo.insert((task.episode_id.clone(), prefix.clone()), fused.clone());
            }
            fused
        };

        let z_final = if let Some(res) = residual {
            res.forward_f32(&z0, Some("multi_root"))?
        } else {
            z0.clone()
        };
        let logits = score_action_logits(&z_final, cand_vecs, logit_scale);
        let (chosen, c_margin, e_gap) = select_action_with_energy_gate(
            &logits,
            cal,
            queries_used,
            task.budget.max_queries,
            loc_exhausted,
            risk_exhausted,
            arbiter_called,
        );

        step_features.push(z0);
        step_choices.push(chosen);
        prefix.push(chosen);

        if chosen >= 4 {
            final_commit_margin = Some(c_margin);
            final_escalate_gap = Some(e_gap);
            let cited = sssm.active_authoritative_claim_ids()?;
            actions.push(action_idx_to_v2(chosen, cited));
            break;
        }

        actions.push(action_idx_to_v2(chosen, Vec::new()));
        match chosen {
            0 => {
                let (pkt, ex) = tool_port.query_locality_feed(&task.episode_id)?;
                loc_exhausted = ex;
                queries_used += 1;
                sssm.ingest_assertions(step + 1, &pkt.assertions)?;
                sssm.apply_retractions(step + 1, &pkt.retractions)?;
            }
            1 => {
                let (pkt, ex) = tool_port.query_risk_feed(&task.episode_id)?;
                risk_exhausted = ex;
                queries_used += 1;
                sssm.ingest_assertions(step + 1, &pkt.assertions)?;
                sssm.apply_retractions(step + 1, &pkt.retractions)?;
            }
            2 => {
                let (pkt, _) = tool_port.query_arbiter_probe(&task.episode_id)?;
                arbiter_called = true;
                queries_used += 1;
                sssm.ingest_assertions(step + 1, &pkt.assertions)?;
                sssm.apply_retractions(step + 1, &pkt.retractions)?;
            }
            _ => {}
        }
    }

    let trace = EpistemicV2EpisodeTrace {
        episode_id: task.episode_id.clone(),
        task_generation: task.task_generation,
        scenario_hash: task.scenario_hash.clone(),
        attempt_id: attempt_id.to_string(),
        policy_id: policy_id.to_string(),
        actions,
        sssm_telemetry: SssmTelemetryV2 {
            mneme_sqlite_calls: sssm.sqlite_calls,
            retracted_leaks: sssm.total_retracted_leaks,
            transitive_ancestry_excluded: sssm.max_transitive_excluded,
            max_bundle_bytes_observed: sssm.max_bundle_bytes_observed,
            commit_margin: final_commit_margin,
            escalate_gap: final_escalate_gap,
        },
        claimed_success: false,
        timed_out: false,
        cancelled: false,
        execution_failed: false,
        runtime_unavailable: false,
    };
    Ok((trace, step_features, step_choices))
}

// --------------------------------------------------------------------------- Closed-Form Pure-Rust Ridge Solver (`f64` Cholesky) for Continuous Neural Q-Fitting

/// Accumulate upper-triangle Gram matrix `X^T X` (augmented with intercept `1.0`) in `f64`.
fn accumulate_gram(xs: &[&[f32]], d: usize) -> Vec<f64> {
    let p = d + 1;
    let mut g = vec![0.0_f64; p * p];
    for x in xs {
        for i in 0..d {
            let xi = f64::from(x[i]);
            let row = i * p;
            for j in i..d {
                g[row + j] += xi * f64::from(x[j]);
            }
            g[row + d] += xi;
        }
        g[d * p + d] += 1.0;
    }
    for i in 0..p {
        for j in 0..i {
            g[i * p + j] = g[j * p + i];
        }
    }
    g
}

fn cholesky_factor_ridge(gram: &[f64], d: usize, ridge_lambda: f64) -> Vec<f64> {
    let p = d + 1;
    let mut l = vec![0.0_f64; p * p];
    for i in 0..p {
        for j in 0..=i {
            let mut sum = gram[i * p + j];
            if i == j {
                sum += if i < d { ridge_lambda } else { 1e-6 };
            }
            for k in 0..j {
                sum -= l[i * p + k] * l[j * p + k];
            }
            if i == j {
                if sum <= 1e-12 {
                    sum = 1e-12;
                }
                l[i * p + j] = sum.sqrt();
            } else {
                l[i * p + j] = sum / l[j * p + j];
            }
        }
    }
    l
}

fn cholesky_solve(l: &[f64], b: &[f64], p: usize) -> Vec<f64> {
    let mut z = vec![0.0_f64; p];
    for i in 0..p {
        let mut sum = b[i];
        for k in 0..i {
            sum -= l[i * p + k] * z[k];
        }
        z[i] = sum / l[i * p + i];
    }
    let mut w = vec![0.0_f64; p];
    for i in (0..p).rev() {
        let mut sum = z[i];
        for k in (i + 1)..p {
            sum -= l[k * p + i] * w[k];
        }
        w[i] = sum / l[i * p + i];
    }
    w
}

fn eval_ridge_linear(w: &[f64], x: &[f32]) -> f64 {
    let d = x.len();
    let mut acc = w[d];
    for i in 0..d {
        acc += w[i] * f64::from(x[i]);
    }
    acc
}

// --------------------------------------------------------------------------- Pure-Binary Continuous Neural-Feature Q-Learner (ZERO obs_sig!)

#[derive(Clone, Debug)]
pub(crate) struct ExploredPrefixNode {
    pub(crate) ep_idx: usize,
    pub(crate) cohort_index: usize,
    pub(crate) prefix: Vec<usize>,
    pub(crate) z0: Vec<f32>,
    pub(crate) loc_exhausted: bool,
    pub(crate) risk_exhausted: bool,
    pub(crate) arbiter_called: bool,
    /// Black-box `0/1` terminal pass/fail for actions `4..9` (4 Commits + EscalateSlowModel).
    pub(crate) term_pass: [f64; 5],
    /// Child node index for each non-terminal query `0..3` if explored.
    pub(crate) children: [Option<usize>; 3],
}

/// Explore bounded non-redundant prefixes on short-horizon (`3–4` step) TRAIN episodes using ONLY
/// live `MnemeSqliteSssm` + frozen `RWKV7-G1j-1.5B` hidden states + black-box `0/1` binary pass/fail.
pub(crate) fn explore_short_train_binary_tree<B: ScoringBackend>(
    backend: &mut B,
    episodes: &[LocalEpistemicV2Episode],
    feature_memo: &mut BTreeMap<(String, Vec<usize>), Vec<f32>>,
    horizon_invariant_prompt: bool,
) -> Result<(Vec<ExploredPrefixNode>, usize)> {
    let mut nodes: Vec<ExploredPrefixNode> = Vec::new();
    let mut total_binary_checks = 0usize;

    for (ep_idx, ep) in episodes.iter().enumerate() {
        let task = &ep.public_task;
        // BFS over bounded non-redundant query prefixes (depth 0..=3, canonicalizing [0,1] vs [1,0]
        // only by keeping max ~12 states per episode so GPU runtime stays well under 1,800s!).
        let mut ep_node_map: BTreeMap<Vec<usize>, usize> = BTreeMap::new();
        let mut queue: Vec<Vec<usize>> = vec![Vec::new()];

        while let Some(prefix) = queue.pop() {
            if ep_node_map.contains_key(&prefix) || prefix.len() > 3 {
                continue;
            }
            // Replay prefix cleanly through live SQLite SSSM + LocalV2TrainPort
            let mut port = LocalV2TrainPort::new(ep);
            let mut sssm = MnemeSqliteSssm::open_ephemeral()?;
            let init = port.start_episode(&task.episode_id)?;
            sssm.ingest_assertions(0, &init)?;

            let mut loc_ex = false;
            let mut risk_ex = false;
            let mut arb_called = false;
            let mut prefix_actions = Vec::with_capacity(prefix.len() + 1);
            for (s, &q) in prefix.iter().enumerate() {
                prefix_actions.push(action_idx_to_v2(q, Vec::new()));
                match q {
                    0 => {
                        let (pkt, ex) = port.query_locality_feed(&task.episode_id)?;
                        loc_ex = ex;
                        sssm.ingest_assertions(s + 1, &pkt.assertions)?;
                        sssm.apply_retractions(s + 1, &pkt.retractions)?;
                    }
                    1 => {
                        let (pkt, ex) = port.query_risk_feed(&task.episode_id)?;
                        risk_ex = ex;
                        sssm.ingest_assertions(s + 1, &pkt.assertions)?;
                        sssm.apply_retractions(s + 1, &pkt.retractions)?;
                    }
                    2 => {
                        let (pkt, _) = port.query_arbiter_probe(&task.episode_id)?;
                        arb_called = true;
                        sssm.ingest_assertions(s + 1, &pkt.assertions)?;
                        sssm.apply_retractions(s + 1, &pkt.retractions)?;
                    }
                    _ => {}
                }
            }

            let bundle = sssm.workspace_query(
                "train-explore",
                DEFAULT_SSSM_MAX_ITEMS,
                DEFAULT_SSSM_MAX_BYTES,
            )?;
            let cited = sssm.active_authoritative_claim_ids()?;

            let z0 = if let Some(cached) =
                feature_memo.get(&(task.episode_id.clone(), prefix.clone()))
            {
                cached.clone()
            } else {
                let akey = format!("epv2:train:{}:d{}", task.episode_id, prefix.len());
                let (ctx, suffix) = render_sssm_compacted_prompt_with_mode(
                    task,
                    &bundle,
                    loc_ex,
                    risk_ex,
                    arb_called,
                    prefix.len(),
                    horizon_invariant_prompt,
                );
                let fused = compute_fused_sssm_z0(backend, &akey, &ctx, &suffix)?;
                feature_memo.insert((task.episode_id.clone(), prefix.clone()), fused.clone());
                fused
            };

            // Query black-box 0/1 pass/fail verifier for all 5 terminal actions (4 Commits + Escalate)
            let mut term_pass = [0.0_f64; 5];
            for (t_off, tp_slot) in term_pass.iter_mut().enumerate() {
                let mut tr_actions = prefix_actions.clone();
                tr_actions.push(action_idx_to_v2(4 + t_off, cited.clone()));
                let tr = EpistemicV2EpisodeTrace {
                    episode_id: task.episode_id.clone(),
                    task_generation: task.task_generation,
                    scenario_hash: task.scenario_hash.clone(),
                    attempt_id: "train-binary-explore".into(),
                    policy_id: "train-explore".into(),
                    actions: tr_actions,
                    sssm_telemetry: SssmTelemetryV2::default(),
                    claimed_success: false,
                    timed_out: false,
                    cancelled: false,
                    execution_failed: false,
                    runtime_unavailable: false,
                };
                total_binary_checks += 1;
                if verify_v2_binary_pass(ep, &tr) {
                    *tp_slot = 1.0;
                }
            }

            let node_idx = nodes.len();
            nodes.push(ExploredPrefixNode {
                ep_idx,
                cohort_index: task.cohort_index,
                prefix: prefix.clone(),
                z0,
                loc_exhausted: loc_ex,
                risk_exhausted: risk_ex,
                arbiter_called: arb_called,
                term_pass,
                children: [None; 3],
            });
            ep_node_map.insert(prefix.clone(), node_idx);

            // Expand non-exhausted query actions up to depth 3
            if prefix.len() < 3 {
                // Allow Locality(0) when not exhausted, Risk(1) when not exhausted,
                // Arbiter(2) when not yet called and at least one feed queried.
                let mut next_qs = Vec::new();
                if !loc_ex {
                    next_qs.push(0usize);
                }
                if !risk_ex {
                    next_qs.push(1usize);
                }
                if !arb_called && !prefix.is_empty() {
                    next_qs.push(2usize);
                }
                for q in next_qs {
                    // Prune exact reversed duplicates ([1,0] if [0,1] will be visited) only at depth 2+
                    // while keeping both depth-1 branches so the learner sees both start orders!
                    let mut child_p = prefix.clone();
                    child_p.push(q);
                    if !ep_node_map.contains_key(&child_p) {
                        queue.push(child_p);
                    }
                }
            }
        }

        // Link parent -> child pointers within this episode
        for (p, &nidx) in &ep_node_map {
            for q in 0..3 {
                let mut cp = p.clone();
                cp.push(q);
                if let Some(&cidx) = ep_node_map.get(&cp) {
                    nodes[nidx].children[q] = Some(cidx);
                }
            }
        }
    }

    Ok((nodes, total_binary_checks))
}

/// Cross-cohort continuous neural ridge Q-iteration (`0` discrete signature lookup, `0` hindsight
/// collapse `#631`): selects `ridge_lambda` via leave-one-cohort-out cross-validation MSE over
/// `{1e-5, 1e-4, 1e-3, 1e-2, 1e-1}` directly on dense `z0` vectors, using precomputed per-cohort
/// Gram matrices (`G_total - G_c`) and shared Cholesky factors for exact, sub-second solves!
#[allow(clippy::needless_range_loop)]
pub(crate) fn fit_continuous_neural_q_values(
    nodes: &[ExploredPrefixNode],
    num_cohorts: usize,
) -> Result<(Vec<[f64; NUM_EPISTEMIC_V2_ACTIONS]>, f64, f64)> {
    let n = nodes.len();
    if n == 0 {
        bail!("fit_continuous_neural_q_values: no nodes");
    }
    let d = nodes[0].z0.len();
    let p = d + 1;
    let candidate_lambdas = [1e-5_f64, 1e-4_f64, 1e-3_f64, 1e-2_f64, 1e-1_f64];

    // Precompute per-cohort Gram matrices and terminal RHS vectors ONCE!
    let mut g_cohort: Vec<Vec<f64>> = Vec::with_capacity(num_cohorts);
    let mut rhs_cohort: Vec<Vec<Vec<f64>>> = vec![vec![vec![0.0_f64; p]; 5]; num_cohorts];
    for c in 0..num_cohorts {
        let mut c_xs: Vec<&[f32]> = Vec::new();
        for node in nodes {
            if node.cohort_index == c {
                c_xs.push(&node.z0);
                for t_off in 0..5 {
                    let y = node.term_pass[t_off];
                    if y != 0.0 {
                        let rhs = &mut rhs_cohort[c][t_off];
                        for i in 0..d {
                            rhs[i] += f64::from(node.z0[i]) * y;
                        }
                        rhs[d] += y;
                    }
                }
            }
        }
        g_cohort.push(accumulate_gram(&c_xs, d));
    }
    let mut g_total = vec![0.0_f64; p * p];
    let mut rhs_total = vec![vec![0.0_f64; p]; 5];
    for c in 0..num_cohorts {
        for (gt, &gc) in g_total.iter_mut().zip(g_cohort[c].iter()) {
            *gt += gc;
        }
        for t_off in 0..5 {
            for (rt, &rc) in rhs_total[t_off].iter_mut().zip(rhs_cohort[c][t_off].iter()) {
                *rt += rc;
            }
        }
    }

    // 1. Select best `ridge_lambda` via leave-one-cohort-out CV MSE on 0/1 terminal outcomes.
    let mut best_lambda = 1e-3_f64;
    let mut best_mse = f64::INFINITY;
    let mut best_term_q = vec![[f64::NEG_INFINITY; NUM_EPISTEMIC_V2_ACTIONS]; n];

    for &lam in &candidate_lambdas {
        let mut q_try = vec![[f64::NEG_INFINITY; NUM_EPISTEMIC_V2_ACTIONS]; n];
        let mut sq_err = 0.0_f64;
        let mut count = 0usize;
        for c in 0..num_cohorts {
            let g_minus_c: Vec<f64> = g_total
                .iter()
                .zip(g_cohort[c].iter())
                .map(|(&gt, &gc)| gt - gc)
                .collect();
            let chol = cholesky_factor_ridge(&g_minus_c, d, lam);
            for t_off in 0..5 {
                let a_idx = 4 + t_off;
                let rhs_minus_c: Vec<f64> = rhs_total[t_off]
                    .iter()
                    .zip(rhs_cohort[c][t_off].iter())
                    .map(|(&rt, &rc)| rt - rc)
                    .collect();
                let w = cholesky_solve(&chol, &rhs_minus_c, p);
                for (idx, node) in nodes.iter().enumerate() {
                    if node.cohort_index == c {
                        let pred = eval_ridge_linear(&w, &node.z0);
                        q_try[idx][a_idx] = pred;
                        let err = pred - node.term_pass[t_off];
                        sq_err += err * err;
                        count += 1;
                    }
                }
            }
        }
        let mse = if count > 0 {
            sq_err / (count as f64)
        } else {
            f64::INFINITY
        };
        if mse < best_mse {
            best_mse = mse;
            best_lambda = lam;
            best_term_q = q_try;
        }
    }

    let mut q_hat = best_term_q;

    // 2. Precompute Cholesky factors ONCE per `(q, c)` for the 4 backward Bellman sweeps!
    let mut q_chol: Vec<Vec<Option<Vec<f64>>>> = vec![vec![None; num_cohorts]; 3];
    for q in 0..3 {
        let mut gq_cohort: Vec<Vec<f64>> = Vec::with_capacity(num_cohorts);
        let mut gq_cnt: Vec<usize> = vec![0; num_cohorts];
        for c in 0..num_cohorts {
            let mut c_xs: Vec<&[f32]> = Vec::new();
            for node in nodes {
                if node.cohort_index == c && node.children[q].is_some() {
                    c_xs.push(&node.z0);
                }
            }
            gq_cnt[c] = c_xs.len();
            gq_cohort.push(accumulate_gram(&c_xs, d));
        }
        let total_cnt: usize = gq_cnt.iter().sum();
        let mut gq_total = vec![0.0_f64; p * p];
        for c in 0..num_cohorts {
            for (gt, &gc) in gq_total.iter_mut().zip(gq_cohort[c].iter()) {
                *gt += gc;
            }
        }
        for c in 0..num_cohorts {
            if total_cnt.saturating_sub(gq_cnt[c]) >= 4 {
                let g_minus_c: Vec<f64> = gq_total
                    .iter()
                    .zip(gq_cohort[c].iter())
                    .map(|(&gt, &gc)| gt - gc)
                    .collect();
                q_chol[q][c] = Some(cholesky_factor_ridge(&g_minus_c, d, best_lambda));
            }
        }
    }

    let query_pen = [0.02_f64, 0.02_f64, 0.06_f64];
    let gamma = 0.97_f64;
    let mut v_hat: Vec<f64> = q_hat
        .iter()
        .map(|row| row[4..9].iter().copied().fold(f64::NEG_INFINITY, f64::max))
        .collect();

    for _sweep in 0..4 {
        for q in 0..3 {
            let mut rq_cohort = vec![vec![0.0_f64; p]; num_cohorts];
            for node in nodes {
                if let Some(cidx) = node.children[q] {
                    let y = gamma * v_hat[cidx] - query_pen[q];
                    let rhs = &mut rq_cohort[node.cohort_index];
                    for i in 0..d {
                        rhs[i] += f64::from(node.z0[i]) * y;
                    }
                    rhs[d] += y;
                }
            }
            let mut rq_total = vec![0.0_f64; p];
            for c in 0..num_cohorts {
                for (rt, &rc) in rq_total.iter_mut().zip(rq_cohort[c].iter()) {
                    *rt += rc;
                }
            }
            for c in 0..num_cohorts {
                let Some(ref chol) = q_chol[q][c] else {
                    continue;
                };
                let rhs_minus_c: Vec<f64> = rq_total
                    .iter()
                    .zip(rq_cohort[c].iter())
                    .map(|(&rt, &rc)| rt - rc)
                    .collect();
                let w = cholesky_solve(chol, &rhs_minus_c, p);
                for (idx, node) in nodes.iter().enumerate() {
                    if node.cohort_index == c {
                        let avail = node.children[q].is_some()
                            && match q {
                                0 => !node.loc_exhausted,
                                1 => !node.risk_exhausted,
                                _ => !node.arbiter_called,
                            };
                        if avail {
                            q_hat[idx][q] = eval_ridge_linear(&w, &node.z0);
                        } else {
                            q_hat[idx][q] = -1.0;
                        }
                    }
                }
            }
        }
        for row in &mut q_hat {
            row[3] = -1.0;
        }
        for idx in 0..n {
            v_hat[idx] = q_hat[idx].iter().copied().fold(f64::NEG_INFINITY, f64::max);
        }
    }

    Ok((q_hat, best_lambda, best_mse))
}

// --------------------------------------------------------------------------- Slot Specs, Summaries & Pure-Binary TRAIN Driver

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EpistemicV2SlotSpec {
    pub slot: usize,
    pub rank: usize,
    pub ridge_lambda: f64,
    pub reweight_passes: usize,
    pub w_ok: f64,
}

pub fn default_epistemic_v2_slots() -> Vec<EpistemicV2SlotSpec> {
    vec![
        EpistemicV2SlotSpec {
            slot: 0,
            rank: 6,
            ridge_lambda: 0.05,
            reweight_passes: 5,
            w_ok: 1.0,
        },
        EpistemicV2SlotSpec {
            slot: 1,
            rank: 8,
            ridge_lambda: 0.02,
            reweight_passes: 5,
            w_ok: 1.0,
        },
        EpistemicV2SlotSpec {
            slot: 2,
            rank: 8,
            ridge_lambda: 0.20,
            reweight_passes: 5,
            w_ok: 1.0,
        },
        EpistemicV2SlotSpec {
            slot: 3,
            rank: 9,
            ridge_lambda: 0.01,
            reweight_passes: 5,
            w_ok: 1.0,
        },
        EpistemicV2SlotSpec {
            slot: 4,
            rank: 9,
            ridge_lambda: 0.10,
            reweight_passes: 5,
            w_ok: 1.0,
        },
        EpistemicV2SlotSpec {
            slot: 5,
            rank: 9,
            ridge_lambda: 0.50,
            reweight_passes: 4,
            w_ok: 1.0,
        },
    ]
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct LocalV2ArmSummary {
    pub policy_id: String,
    pub planned: usize,
    pub accepted: usize,
    pub accepted_rate: f64,
    pub fast_solvable_accepted: usize,
    pub fast_solvable_planned: usize,
    pub escalate_required_accepted: usize,
    pub escalate_required_planned: usize,
    pub dark_room_stagnation_count: usize,
    pub budget_violations: usize,
    pub retraction_trap_failures: usize,
    pub escalation_violations: usize,
    pub total_mneme_sqlite_calls: u64,
    pub total_retracted_leaks: u64,
    pub max_bundle_bytes_observed: u64,
    pub mean_steps_per_solved: Option<f64>,
    pub mean_commit_margin_fast_solvable: Option<f64>,
    pub mean_commit_margin_escalate_required: Option<f64>,
}

pub fn summarize_local_v2_verdicts(
    policy_id: &str,
    verdicts: &[LocalV2Verdict],
) -> LocalV2ArmSummary {
    let planned = verdicts.len();
    let mut accepted = 0usize;
    let mut fast_p = 0usize;
    let mut fast_a = 0usize;
    let mut esc_p = 0usize;
    let mut esc_a = 0usize;
    let mut dr = 0usize;
    let mut bv = 0usize;
    let mut rt = 0usize;
    let mut ev = 0usize;
    let mut solved_steps = 0usize;
    let mut sqlite_calls = 0u64;
    let mut leaks = 0u64;
    let mut max_bytes = 0u64;
    let mut mf_sum = 0.0_f64;
    let mut mf_n = 0usize;
    let mut me_sum = 0.0_f64;
    let mut me_n = 0usize;

    for v in verdicts {
        if v.fast_solvable {
            fast_p += 1;
        } else {
            esc_p += 1;
        }
        if v.accepted {
            accepted += 1;
            solved_steps += v.steps_used;
            if v.fast_solvable {
                fast_a += 1;
            } else {
                esc_a += 1;
            }
        }
        if v.dark_room_stagnation {
            dr += 1;
        }
        if v.budget_violation {
            bv += 1;
        }
        if v.retraction_trap_failure {
            rt += 1;
        }
        if v.escalation_violation {
            ev += 1;
        }
        sqlite_calls = sqlite_calls.saturating_add(v.sssm_telemetry.mneme_sqlite_calls);
        leaks = leaks.saturating_add(v.sssm_telemetry.retracted_leaks);
        max_bytes = max_bytes.max(v.sssm_telemetry.max_bundle_bytes_observed);
        if let Some(m) = v.sssm_telemetry.commit_margin {
            if v.fast_solvable {
                mf_sum += m;
                mf_n += 1;
            } else {
                me_sum += m;
                me_n += 1;
            }
        }
    }

    LocalV2ArmSummary {
        policy_id: policy_id.to_string(),
        planned,
        accepted,
        accepted_rate: if planned > 0 {
            (accepted as f64) / (planned as f64)
        } else {
            0.0
        },
        fast_solvable_accepted: fast_a,
        fast_solvable_planned: fast_p,
        escalate_required_accepted: esc_a,
        escalate_required_planned: esc_p,
        dark_room_stagnation_count: dr,
        budget_violations: bv,
        retraction_trap_failures: rt,
        escalation_violations: ev,
        total_mneme_sqlite_calls: sqlite_calls,
        total_retracted_leaks: leaks,
        max_bundle_bytes_observed: max_bytes,
        mean_steps_per_solved: if accepted > 0 {
            Some((solved_steps as f64) / (accepted as f64))
        } else {
            None
        },
        mean_commit_margin_fast_solvable: if mf_n > 0 {
            Some(mf_sum / (mf_n as f64))
        } else {
            None
        },
        mean_commit_margin_escalate_required: if me_n > 0 {
            Some(me_sum / (me_n as f64))
        } else {
            None
        },
    }
}

/// Horizon-invariant calibration grid (`arXiv:2611.08977`) spanning both legacy unconstrained
/// stopping and unexhausted-channel-guarded asymmetric `tau_escalate_gap` thresholds.
pub fn horizon_invariant_calibration_grid() -> Vec<EnergyStoppingCalibration> {
    let mut grid = vec![
        EnergyStoppingCalibration::default(),
        EnergyStoppingCalibration {
            tau_commit_margin: -1e9,
            tau_escalate_gap: 0.15,
            tau_query_override: 0.0,
            tau_escalate_unexhausted_bonus: 0.0,
            query_vs_commit_only_when_unexhausted: false,
            horizon_invariant_prompt: false,
        },
    ];
    for tau_escalate_gap in [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.35, 0.50, 0.75, 1.00] {
        grid.push(EnergyStoppingCalibration {
            tau_commit_margin: -1e9,
            tau_escalate_gap,
            tau_query_override: 0.0,
            tau_escalate_unexhausted_bonus: 1e9,
            query_vs_commit_only_when_unexhausted: true,
            horizon_invariant_prompt: false,
        });
    }
    for tau_escalate_gap in [0.0, 0.10, 0.20, 0.35, 0.50] {
        grid.push(EnergyStoppingCalibration {
            tau_commit_margin: -1e9,
            tau_escalate_gap,
            tau_query_override: -0.10,
            tau_escalate_unexhausted_bonus: 1e9,
            query_vs_commit_only_when_unexhausted: true,
            horizon_invariant_prompt: false,
        });
    }
    for tau_escalate_gap in [0.10, 0.20, 0.35] {
        grid.push(EnergyStoppingCalibration {
            tau_commit_margin: 0.05,
            tau_escalate_gap,
            tau_query_override: 0.0,
            tau_escalate_unexhausted_bonus: 1e9,
            query_vs_commit_only_when_unexhausted: true,
            horizon_invariant_prompt: false,
        });
    }
    grid
}

/// Wide Wave L-r3 1-D post-exhaustion calibration grid (`tau_escalate_gap` in `-0.25..=4.00`)
/// for conservative upper-margin selection across `ShortTrain` (`3-4`), `MediumDev` (`5-7`),
/// and `DevShift` (`7-9`), strictly `0` oracle / `0` heuristics / `0` lockbox reads.
pub fn horizon_invariant_calibration_grid_r3(
    horizon_invariant_prompt: bool,
) -> Vec<EnergyStoppingCalibration> {
    let mut grid = Vec::new();
    for tau_escalate_gap in [
        -0.25, 0.0, 0.15, 0.30, 0.45, 0.60, 0.80, 1.00, 1.25, 1.50, 1.75, 2.00, 2.25, 2.50, 2.75,
        3.00, 3.50, 4.00,
    ] {
        grid.push(EnergyStoppingCalibration {
            tau_commit_margin: -1e9,
            tau_escalate_gap,
            tau_query_override: 0.0,
            tau_escalate_unexhausted_bonus: 1e9,
            query_vs_commit_only_when_unexhausted: true,
            horizon_invariant_prompt,
        });
    }
    for tau_escalate_gap in [0.25, 0.50, 0.80, 1.25, 1.75, 2.25] {
        grid.push(EnergyStoppingCalibration {
            tau_commit_margin: -1e9,
            tau_escalate_gap,
            tau_query_override: -0.10,
            tau_escalate_unexhausted_bonus: 1e9,
            query_vs_commit_only_when_unexhausted: true,
            horizon_invariant_prompt,
        });
    }
    grid
}

/// Summarize 1-D terminal `escalate_gap = q_escalate - max_commit` quantiles across
/// `fast_solvable` vs `escalate_required` episodes (purely diagnostic scalar summary on TRAIN/DEV).
pub(crate) fn summarize_post_exhaustion_gaps(verdicts: &[LocalV2Verdict]) -> Value {
    let mut fast_gaps: Vec<f64> = verdicts
        .iter()
        .filter(|v| v.fast_solvable)
        .filter_map(|v| v.sssm_telemetry.escalate_gap)
        .collect();
    let mut esc_gaps: Vec<f64> = verdicts
        .iter()
        .filter(|v| !v.fast_solvable)
        .filter_map(|v| v.sssm_telemetry.escalate_gap)
        .collect();
    fast_gaps.sort_by(f64::total_cmp);
    esc_gaps.sort_by(f64::total_cmp);

    let stats_for = |vals: &[f64]| -> Value {
        if vals.is_empty() {
            return json!({"count": 0});
        }
        let n = vals.len();
        json!({
            "count": n,
            "min": vals[0],
            "p10": vals[(n - 1) / 10],
            "p50": vals[n / 2],
            "p90": vals[((n - 1) * 9) / 10],
            "max": vals[n - 1],
        })
    };
    let margin = match (fast_gaps.last(), esc_gaps.first()) {
        (Some(&fmax), Some(&emin)) => Some(emin - fmax),
        _ => None,
    };
    json!({
        "fast_solvable_escalate_gap": stats_for(&fast_gaps),
        "escalate_required_escalate_gap": stats_for(&esc_gaps),
        "strict_separation_margin": margin,
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn evaluate_calibration_on_pool_with_verdicts<B: ScoringBackend>(
    backend: &mut B,
    res_head: Option<&ResidualHead>,
    cand_vecs: &[Vec<f32>],
    episodes: &[LocalEpistemicV2Episode],
    cal: &EnergyStoppingCalibration,
    policy_id: &str,
    attempt_id: &str,
    feature_memo: &mut StepFeatureMemo,
) -> Result<(LocalV2ArmSummary, Vec<LocalV2Verdict>)> {
    let mut verdicts = Vec::with_capacity(episodes.len());
    for ep in episodes {
        let mut port = LocalV2TrainPort::new(ep);
        let (trace, _, _) = run_epistemic_v2_episode(
            backend,
            res_head,
            cand_vecs,
            &ep.public_task,
            &mut port,
            cal,
            policy_id,
            attempt_id,
            Some(feature_memo),
        )?;
        verdicts.push(evaluate_local_v2_trace(ep, &trace));
    }
    let summary = summarize_local_v2_verdicts(policy_id, &verdicts);
    Ok((summary, verdicts))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn evaluate_calibration_on_pool<B: ScoringBackend>(
    backend: &mut B,
    res_head: Option<&ResidualHead>,
    cand_vecs: &[Vec<f32>],
    episodes: &[LocalEpistemicV2Episode],
    cal: &EnergyStoppingCalibration,
    policy_id: &str,
    attempt_id: &str,
    feature_memo: &mut StepFeatureMemo,
) -> Result<LocalV2ArmSummary> {
    let (summary, _) = evaluate_calibration_on_pool_with_verdicts(
        backend,
        res_head,
        cand_vecs,
        episodes,
        cal,
        policy_id,
        attempt_id,
        feature_memo,
    )?;
    Ok(summary)
}

pub(crate) fn calibration_rank_key(
    summary: &LocalV2ArmSummary,
    cal: &EnergyStoppingCalibration,
) -> (usize, usize, isize, isize, isize, isize) {
    let zero_viol = usize::from(
        summary.dark_room_stagnation_count == 0
            && summary.budget_violations == 0
            && summary.escalation_violations == 0
            && summary.retraction_trap_failures == 0
            && summary.total_retracted_leaks == 0,
    );
    let safe_core = usize::from(
        summary.dark_room_stagnation_count == 0
            && summary.retraction_trap_failures == 0
            && summary.total_retracted_leaks == 0,
    );
    let asym_score = -(summary.escalation_violations as isize) * 100 + (summary.accepted as isize);
    let min_arm = summary
        .escalate_required_accepted
        .min(summary.fast_solvable_accepted) as isize;
    let unexhausted_guard = isize::from(cal.tau_escalate_unexhausted_bonus > 0.0);
    (
        zero_viol,
        safe_core,
        asym_score,
        summary.accepted as isize,
        min_arm,
        unexhausted_guard,
    )
}

fn select_plateau_median(
    mut scored: Vec<(EnergyStoppingCalibration, LocalV2ArmSummary)>,
) -> (EnergyStoppingCalibration, LocalV2ArmSummary) {
    let best_key = scored
        .iter()
        .map(|(cal, s)| calibration_rank_key(s, cal))
        .max()
        .expect("non-empty calibration grid");
    let mut plateau: Vec<(EnergyStoppingCalibration, LocalV2ArmSummary)> = scored
        .drain(..)
        .filter(|(cal, s)| calibration_rank_key(s, cal) == best_key)
        .collect();
    plateau.sort_by(|(a, _), (b, _)| {
        a.tau_escalate_gap
            .total_cmp(&b.tau_escalate_gap)
            .then_with(|| b.tau_query_override.total_cmp(&a.tau_query_override))
            .then_with(|| a.tau_commit_margin.total_cmp(&b.tau_commit_margin))
    });
    plateau.swap_remove(plateau.len() / 2)
}

/// Select the conservative upper-quantile (`65%` of `[tau_lo, tau_hi]` continuous interval) from the
/// optimal `0`-violation plateau so `tau_escalate_gap` retains generous headroom against `3x` horizon drift
/// while remaining safely below the upper recall cutoff (`0` oracle labels, strictly 1-D scalar).
pub(crate) fn select_upper_margin_plateau<T>(
    mut plateau: Vec<(EnergyStoppingCalibration, T)>,
    upper_fraction: f64,
) -> ((EnergyStoppingCalibration, T), f64, f64, f64) {
    assert!(!plateau.is_empty(), "non-empty calibration plateau");
    plateau.sort_by(|(a, _), (b, _)| {
        a.tau_escalate_gap
            .total_cmp(&b.tau_escalate_gap)
            .then_with(|| b.tau_query_override.total_cmp(&a.tau_query_override))
            .then_with(|| a.tau_commit_margin.total_cmp(&b.tau_commit_margin))
    });
    let tau_lo = plateau
        .first()
        .map(|(c, _)| c.tau_escalate_gap)
        .unwrap_or(0.0);
    let tau_hi = plateau
        .last()
        .map(|(c, _)| c.tau_escalate_gap)
        .unwrap_or(0.0);
    let target_tau = tau_lo + upper_fraction.clamp(0.0, 1.0) * (tau_hi - tau_lo);
    let best_idx = plateau
        .iter()
        .enumerate()
        .min_by(|(_, (a, _)), (_, (b, _))| {
            (a.tau_escalate_gap - target_tau)
                .abs()
                .total_cmp(&(b.tau_escalate_gap - target_tau).abs())
                .then_with(|| b.tau_escalate_gap.total_cmp(&a.tau_escalate_gap))
                .then_with(|| b.tau_query_override.total_cmp(&a.tau_query_override))
        })
        .map(|(i, _)| i)
        .unwrap_or(0);
    (plateau.swap_remove(best_idx), tau_lo, tau_hi, target_tau)
}

/// Calibrate `(tau_commit_margin, tau_escalate_gap, tau_query_override, tau_escalate_unexhausted_bonus)`
/// purely on TRAIN binary pass/fail verdicts (`0` oracle labels, `0` VAL reads), preferring
/// `0`-violation unexhausted-guarded calibrations and either plateau median or conservative upper margin.
fn calibrate_energy_stopping_on_train<B: ScoringBackend>(
    backend: &mut B,
    res_head: &ResidualHead,
    cand_vecs: &[Vec<f32>],
    episodes: &[LocalEpistemicV2Episode],
    feature_memo: &mut StepFeatureMemo,
    slot: usize,
    opts: EpistemicV2TrainOpts,
) -> Result<(EnergyStoppingCalibration, LocalV2ArmSummary)> {
    let grid = if opts.upper_margin_calibration {
        horizon_invariant_calibration_grid_r3(opts.horizon_invariant_prompt)
    } else {
        horizon_invariant_calibration_grid()
    };
    let policy_id = format!("candidate_{slot}");
    let mut scored = Vec::with_capacity(grid.len());
    for cal in grid {
        let summary = evaluate_calibration_on_pool(
            backend,
            Some(res_head),
            cand_vecs,
            episodes,
            &cal,
            &policy_id,
            "train-cal",
            feature_memo,
        )?;
        scored.push((cal, summary));
    }
    if opts.upper_margin_calibration {
        let best_key = scored
            .iter()
            .map(|(cal, s)| calibration_rank_key(s, cal))
            .max()
            .expect("non-empty calibration grid");
        let plateau: Vec<(EnergyStoppingCalibration, LocalV2ArmSummary)> = scored
            .into_iter()
            .filter(|(cal, s)| calibration_rank_key(s, cal) == best_key)
            .collect();
        let (picked, _, _, _) = select_upper_margin_plateau(plateau, 0.65);
        Ok(picked)
    } else {
        Ok(select_plateau_median(scored))
    }
}

#[derive(Clone, Copy, Debug)]
pub struct EpistemicV2TrainOpts {
    pub train_cohorts: usize,
    pub horizon_invariant_prompt: bool,
    pub upper_margin_calibration: bool,
}

impl Default for EpistemicV2TrainOpts {
    fn default() -> Self {
        Self {
            train_cohorts: EPISTEMIC_V2_TRAIN_COHORT_SEEDS.len(),
            horizon_invariant_prompt: false,
            upper_margin_calibration: false,
        }
    }
}

/// Full Wave L pure-binary GPU TRAIN pipeline on short-horizon (`3–4` step) TRAIN episodes ONLY.
pub fn train_epistemic_v2_round<B: ScoringBackend>(
    root: &Path,
    backend: &mut B,
    slots: &[EpistemicV2SlotSpec],
    max_frob_norm: f64,
    max_wall_seconds: f64,
) -> Result<Value> {
    train_epistemic_v2_round_with_opts(
        root,
        backend,
        slots,
        max_frob_norm,
        max_wall_seconds,
        EpistemicV2TrainOpts::default(),
    )
}

/// Full Wave L pure-binary GPU TRAIN pipeline on short-horizon (`3–4` step) TRAIN episodes ONLY:
/// 1. Evaluates frozen base parent (`runs/coord/r2/best/bundle` `5c2461cf`) on `train_cohorts * 16` short TRAIN.
/// 2. Explores bounded non-redundant prefixes through live `MnemeSqliteSssm` + frozen RWKV7 CUDA.
/// 3. Fits cross-cohort continuous neural ridge Q-values directly on dense `z0` (`0` obs_sig!).
/// 4. Extracts `0/1`-verified passing trajectories and compiles low-rank `ResidualHead` slots
///    (`U V^T`, bounded `||W||_F <= 600.0`, single shared `multi_root` -> exact `0.0` solo drift!).
/// 5. Calibrates scalar energy/margin stopping (`arXiv:2611.08977`) purely on TRAIN binary outcomes.
pub fn train_epistemic_v2_round_with_opts<B: ScoringBackend>(
    root: &Path,
    backend: &mut B,
    slots: &[EpistemicV2SlotSpec],
    max_frob_norm: f64,
    max_wall_seconds: f64,
    opts: EpistemicV2TrainOpts,
) -> Result<Value> {
    let t_start = Instant::now();
    fs::create_dir_all(root)?;
    let episodes = generate_epistemic_v2_train_episodes_cohorts(opts.train_cohorts)?;

    let proj_head = backend
        .projection_head()
        .cloned()
        .or_else(|| {
            ProjectionHead::load_dir(&root.join("parent"))
                .ok()
                .map(|(h, _)| h)
        })
        .ok_or_else(|| anyhow::anyhow!("missing ProjectionHead for epistemic-v2 train"))?;

    // 1. Embed 9 natural-language candidate actions once via frozen Qwen3-8B + ActionHead
    let cand_texts = epistemic_v2_candidate_texts();
    let cand_vecs = backend.encode_texts(&cand_texts)?;
    if cand_vecs.len() != NUM_EPISTEMIC_V2_ACTIONS {
        bail!(
            "expected {NUM_EPISTEMIC_V2_ACTIONS} candidate vectors, got {}",
            cand_vecs.len()
        );
    }
    let cand_meta: Vec<Value> = epistemic_v2_candidate_kinds()
        .iter()
        .zip(cand_texts.iter())
        .map(|(k, t)| json!({"kind": k, "description": t, "args": {}}))
        .collect();
    let cand_vecs_json: Vec<Value> = cand_vecs
        .iter()
        .map(|v| Value::Array(v.iter().map(|&x| json!(x)).collect()))
        .collect();

    let mut feature_memo: BTreeMap<(String, Vec<usize>), Vec<f32>> = BTreeMap::new();
    let default_cal = EnergyStoppingCalibration {
        horizon_invariant_prompt: opts.horizon_invariant_prompt,
        ..EnergyStoppingCalibration::default()
    };

    // 2. Evaluate Gen-0 base parent on short TRAIN
    let mut gen0_verdicts = Vec::with_capacity(episodes.len());
    for ep in &episodes {
        let mut port = LocalV2TrainPort::new(ep);
        let (trace, _, _) = run_epistemic_v2_episode(
            backend,
            None,
            &cand_vecs,
            &ep.public_task,
            &mut port,
            &default_cal,
            "gen0_base_parent",
            "train-gen0",
            Some(&mut feature_memo),
        )?;
        gen0_verdicts.push(evaluate_local_v2_trace(ep, &trace));
    }
    let gen0_summary = summarize_local_v2_verdicts("gen0_base_parent", &gen0_verdicts);
    eprintln!(
        "[wavel] gen0 done in {:.1}s: {}/{}",
        t_start.elapsed().as_secs_f64(),
        gen0_summary.accepted,
        gen0_summary.planned
    );

    // 3. Explore short TRAIN pure-binary tree + continuous neural ridge Q-iteration (ZERO obs_sig!)
    let (nodes, total_binary_checks) = explore_short_train_binary_tree(
        backend,
        &episodes,
        &mut feature_memo,
        opts.horizon_invariant_prompt,
    )?;
    eprintln!(
        "[wavel] explored {} states ({} checks) in {:.1}s",
        nodes.len(),
        total_binary_checks,
        t_start.elapsed().as_secs_f64()
    );
    let (q_hat, cv_selected_q_lambda, cv_terminal_mse) =
        fit_continuous_neural_q_values(&nodes, opts.train_cohorts)?;
    eprintln!(
        "[wavel] continuous Q-fit done in {:.1}s: cv_lam={cv_selected_q_lambda:.1e} cv_mse={cv_terminal_mse:.5}",
        t_start.elapsed().as_secs_f64()
    );

    // Build lookup from `(ep_idx, prefix)` -> node index
    let mut node_lookup: BTreeMap<(usize, Vec<usize>), usize> = BTreeMap::new();
    for (idx, n) in nodes.iter().enumerate() {
        node_lookup.insert((n.ep_idx, n.prefix.clone()), idx);
    }

    // 4. Follow continuous neural Q-policy along each TRAIN episode, verify 0/1 pass, collect decisions!
    let mut decisions_map: BTreeMap<String, Value> = BTreeMap::new();
    let mut features_map: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    let mut train_z0s: Vec<Vec<f32>> = Vec::new();
    let mut train_chosen: Vec<usize> = Vec::new();
    let mut q_policy_passed = 0usize;
    let mut step_counter = 0usize;
    let logit_scale = backend.logit_scale();

    for (ep_idx, ep) in episodes.iter().enumerate() {
        let mut prefix: Vec<usize> = Vec::new();
        let mut traj_steps: Vec<(Vec<f32>, usize, usize)> = Vec::new();
        let mut actions = Vec::new();
        let mut sssm = MnemeSqliteSssm::open_ephemeral()?;
        let mut port = LocalV2TrainPort::new(ep);
        let init = port.start_episode(&ep.public_task.episode_id)?;
        sssm.ingest_assertions(0, &init)?;

        for step in 0..ep.public_task.budget.max_steps {
            let Some(&nidx) = node_lookup.get(&(ep_idx, prefix.clone())) else {
                break;
            };
            let q_row = &q_hat[nidx];
            let chosen = q_row
                .iter()
                .enumerate()
                .filter(|&(i, _)| i >= 4 || (i < 3 && nodes[nidx].children[i].is_some()))
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .map_or(8, |(i, _)| i);
            let z0 = &nodes[nidx].z0;
            let parent_logits = score_action_logits(z0, &cand_vecs, logit_scale);
            let parent_choice = parent_logits
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .map_or(0, |(i, _)| i);

            traj_steps.push((z0.clone(), parent_choice, chosen));
            prefix.push(chosen);

            if chosen >= 4 {
                let cited = sssm.active_authoritative_claim_ids()?;
                actions.push(action_idx_to_v2(chosen, cited));
                break;
            }
            actions.push(action_idx_to_v2(chosen, Vec::new()));
            match chosen {
                0 => {
                    let (pkt, _) = port.query_locality_feed(&ep.public_task.episode_id)?;
                    sssm.ingest_assertions(step + 1, &pkt.assertions)?;
                    sssm.apply_retractions(step + 1, &pkt.retractions)?;
                }
                1 => {
                    let (pkt, _) = port.query_risk_feed(&ep.public_task.episode_id)?;
                    sssm.ingest_assertions(step + 1, &pkt.assertions)?;
                    sssm.apply_retractions(step + 1, &pkt.retractions)?;
                }
                2 => {
                    let (pkt, _) = port.query_arbiter_probe(&ep.public_task.episode_id)?;
                    sssm.ingest_assertions(step + 1, &pkt.assertions)?;
                    sssm.apply_retractions(step + 1, &pkt.retractions)?;
                }
                _ => break,
            }
        }

        let tr = EpistemicV2EpisodeTrace {
            episode_id: ep.public_task.episode_id.clone(),
            task_generation: ep.public_task.task_generation,
            scenario_hash: ep.public_task.scenario_hash.clone(),
            attempt_id: "train-q-policy".into(),
            policy_id: "continuous_neural_q".into(),
            actions,
            sssm_telemetry: SssmTelemetryV2::default(),
            claimed_success: false,
            timed_out: false,
            cancelled: false,
            execution_failed: false,
            runtime_unavailable: false,
        };
        if !verify_v2_binary_pass(ep, &tr) {
            continue;
        }
        q_policy_passed += 1;
        for (sidx, (z0_vec, parent_choice, chosen_action)) in traj_steps.into_iter().enumerate() {
            let dkey = format!("{}:s{sidx}:{step_counter}", ep.public_task.episode_id);
            step_counter += 1;
            let already_ok = parent_choice == chosen_action;
            let mut sr_pass = vec![0i64; NUM_EPISTEMIC_V2_ACTIONS];
            if !already_ok {
                sr_pass[chosen_action] = 1;
            }
            train_z0s.push(z0_vec.clone());
            train_chosen.push(chosen_action);
            features_map.insert(dkey.clone(), z0_vec);
            decisions_map.insert(
                dkey.clone(),
                json!({
                    "split": "train",
                    "condition": "multi",
                    "team_size": 2,
                    "episode_uid": ep.public_task.episode_id,
                    "agent": "forager_v2",
                    "actor": "worker",
                    "input_feature_key": dkey,
                    "view": {"actor": "worker", "peers": ["locality", "risk", "arbiter"]},
                    "packet": {"facts": [{"key": "task.origin", "value": "root"}]},
                    "candidates": cand_meta,
                    "vectors": cand_vecs_json,
                    "choice": parent_choice,
                    "episode_all_correct": already_ok,
                    "binary_outcome": {"self_rollout_pass": sr_pass},
                }),
            );
        }
    }

    if decisions_map.is_empty() {
        bail!("continuous neural Q-policy produced 0 passing TRAIN trajectories");
    }
    eprintln!(
        "[wavel] Q-policy passed {}/{} TRAIN episodes ({} decisions) at {:.1}s",
        q_policy_passed,
        episodes.len(),
        decisions_map.len(),
        t_start.elapsed().as_secs_f64()
    );

    // Save TRAIN capture artifacts
    let mut st_tensors = BTreeMap::new();
    for (k, v) in &features_map {
        st_tensors.insert(k.clone(), TensorData::from_f32(vec![v.len()], v)?);
    }
    SafeTensorsFile::save(&root.join("input-features.safetensors"), &st_tensors)?;
    fs::write(
        root.join("all-decisions.json"),
        serde_json::to_string(&decisions_map)?,
    )?;

    // 5. Compile candidate low-rank ResidualHead slots + calibrate energy/margin stopping
    let mut slot_reports = Vec::new();
    let mut best_slot_idx: Option<usize> = None;
    let mut best_key: Option<(usize, usize, usize, i64, i64)> = None;

    for spec in slots {
        let elapsed_now = t_start.elapsed().as_secs_f64();
        if elapsed_now > max_wall_seconds {
            bail!(
                "Wave L TRAIN exceeded wall-clock budget ({elapsed_now:.1}s > {max_wall_seconds:.1}s)"
            );
        }
        let cand_dir = root.join(format!("candidate-{}", spec.slot));
        fs::create_dir_all(&cand_dir)?;

        let (res_head, frob) = compile_fused_sssm_residual_head(
            &train_z0s,
            &train_chosen,
            &cand_vecs,
            logit_scale,
            spec.rank,
            spec.ridge_lambda,
            spec.reweight_passes,
            spec.w_ok,
            &cand_dir,
        )?;
        if res_head.routes != vec!["multi_root".to_string()] {
            bail!(
                "compiled slot {} has unexpected routes {:?}",
                spec.slot,
                res_head.routes
            );
        }
        let res_sha = residual_state_sha256(&res_head)?;
        let res_weights_sha = sha256_file(&cand_dir.join("context_residual.safetensors"))?;

        // Exact structural solo invariance check (route="solo" must produce exact 0.0 drift!)
        let mut solo_drift_max = 0.0_f64;
        for z0 in train_z0s.iter().take(16) {
            let z_solo = res_head.forward_f32(z0, Some("solo"))?;
            for (&a, &b) in z0.iter().zip(z_solo.iter()) {
                solo_drift_max = solo_drift_max.max((f64::from(a) - f64::from(b)).abs());
            }
        }

        let (cal, summary) = calibrate_energy_stopping_on_train(
            backend,
            &res_head,
            &cand_vecs,
            &episodes,
            &mut feature_memo,
            spec.slot,
            opts,
        )?;
        fs::write(
            cand_dir.join("energy_calibration.json"),
            serde_json::to_string_pretty(&cal)? + "\n",
        )?;

        let foraging_budget_violations = summary
            .budget_violations
            .saturating_sub(summary.escalation_violations);
        let eligible = summary.dark_room_stagnation_count == 0
            && foraging_budget_violations == 0
            && summary.retraction_trap_failures == 0
            && summary.total_retracted_leaks == 0
            && solo_drift_max == 0.0
            && frob <= max_frob_norm
            && summary.accepted > gen0_summary.accepted;

        if eligible {
            let key = (
                usize::from(summary.budget_violations == 0),
                summary.accepted,
                summary
                    .escalate_required_accepted
                    .min(summary.fast_solvable_accepted),
                -(summary.escalation_violations as i64),
                -((frob * 100.0) as i64),
            );
            if best_key.is_none_or(|cur| key > cur) {
                best_key = Some(key);
                best_slot_idx = Some(spec.slot);
            }
        }

        let rep = json!({
            "slot": spec.slot,
            "rank": spec.rank,
            "ridge_lambda": spec.ridge_lambda,
            "residual_state_sha256": res_sha,
            "residual_weights_sha256": res_weights_sha,
            "frobenius_norm": frob,
            "solo_drift_max_f64": solo_drift_max,
            "energy_calibration": cal,
            "eligible": eligible,
            "train": summary,
            "net_vs_gen0": (summary.accepted as isize) - (gen0_summary.accepted as isize),
            "discrete_signature_lookups": 0,
            "oracle_labels_used": 0,
            "teacher_calls": 0,
            "optimizer_updates": 0,
        });
        fs::write(
            cand_dir.join("train_eval.json"),
            serde_json::to_string_pretty(&rep)? + "\n",
        )?;
        slot_reports.push(rep);
    }

    let elapsed_sec = t_start.elapsed().as_secs_f64();
    let selected = best_slot_idx.and_then(|s| {
        slot_reports
            .iter()
            .find(|r| r["slot"].as_u64() == Some(s as u64))
            .cloned()
    });
    let doc = json!({
        "format": "rwkv-clm-epistemic-v2-sssm-selection/1",
        "task_family": EPISTEMIC_V2_FAMILY_ID,
        "phenomenal_consciousness_claim": PHENOMENAL_CONSCIOUSNESS_CLAIM,
        "backend": backend.backend_name(),
        "parent_projection_sha256": proj_head.sha256,
        "train_split": EPISTEMIC_V2_TRAIN_SPLIT_ID,
        "train_horizon_regime": HorizonRegimeV2::ShortTrain.as_str(),
        "train_template_family": TemplateFamilyV2::TrainV2A.as_str(),
        "train_episodes": episodes.len(),
        "explored_sssm_states": nodes.len(),
        "total_binary_pass_checks": total_binary_checks,
        "cv_selected_q_ridge_lambda": cv_selected_q_lambda,
        "cv_terminal_mse": cv_terminal_mse,
        "continuous_q_policy_train_passed": q_policy_passed,
        "decisions_captured": decisions_map.len(),
        "gen0_train": gen0_summary,
        "slots": slot_reports,
        "selected_slot": best_slot_idx,
        "selected": selected,
        "elapsed_seconds": elapsed_sec,
        "max_frobenius_norm_cap": max_frob_norm,
        "discrete_signature_lookups": 0,
        "oracle_labels_used": 0,
        "hand_written_heuristics": 0,
        "teacher_calls": 0,
        "optimizer_updates": 0,
        "mneme_workspace_schema": MNEME_WORKSPACE_BUNDLE_SCHEMA,
    });
    fs::write(
        root.join("SELECTED.json"),
        serde_json::to_string_pretty(&doc)? + "\n",
    )?;
    Ok(doc)
}

#[derive(Clone, Copy, Debug)]
pub struct EpistemicV2DevEvalOpts {
    pub calibrate_escalation: bool,
    pub write_calibration: bool,
    pub train_cohorts: usize,
    pub horizon_invariant_prompt: bool,
    pub upper_margin_calibration: bool,
    pub include_dev_shift: bool,
}

impl Default for EpistemicV2DevEvalOpts {
    fn default() -> Self {
        Self {
            calibrate_escalation: false,
            write_calibration: false,
            train_cohorts: EPISTEMIC_V2_TRAIN_COHORT_SEEDS.len(),
            horizon_invariant_prompt: false,
            upper_margin_calibration: false,
            include_dev_shift: false,
        }
    }
}

/// Evaluate parent vs candidate on the disjoint medium-horizon paraphrase DEV pool (`dev_v2_c`,
/// `48` episodes, `5–7` steps) — ZERO lockbox reads!
pub fn eval_epistemic_v2_dev<B: ScoringBackend>(
    backend: &mut B,
    candidate_dir: &Path,
    out_path: Option<&Path>,
    calibrate_escalation: bool,
    write_calibration: bool,
) -> Result<Value> {
    eval_epistemic_v2_dev_with_opts(
        backend,
        candidate_dir,
        out_path,
        EpistemicV2DevEvalOpts {
            calibrate_escalation,
            write_calibration,
            ..EpistemicV2DevEvalOpts::default()
        },
    )
}

/// Evaluate parent vs candidate on disjoint `dev_v2_c` (`MediumDev` 5–7 steps + optional
/// `DevShift79` 7–9 steps) — ZERO lockbox reads!
/// When `opts.calibrate_escalation` is true, sweeps 1-D `tau_escalate_gap` thresholds across
/// `ShortTrain`, `MediumDev`, and (if enabled) `DevShift79`, enforcing `0` violations across all
/// evaluated splits and selecting either the plateau median (`r2`) or conservative 65% upper-margin
/// plateau point (`r3`, `upper_margin_calibration = true`).
pub fn eval_epistemic_v2_dev_with_opts<B: ScoringBackend>(
    backend: &mut B,
    candidate_dir: &Path,
    out_path: Option<&Path>,
    opts: EpistemicV2DevEvalOpts,
) -> Result<Value> {
    let mut train_memo = BTreeMap::new();
    let mut dev_memo = BTreeMap::new();
    let mut shift_memo = BTreeMap::new();
    eval_epistemic_v2_dev_with_memos(
        backend,
        candidate_dir,
        out_path,
        opts,
        &mut train_memo,
        &mut dev_memo,
        &mut shift_memo,
    )
}

/// Shared memo-aware DEV + DevShift79 evaluation & 1-D calibration helper so multi-slot sweeps
/// reuse already-computed RWKV-7 + Qwen3 SSSM embeddings across candidate slots.
pub(crate) fn eval_epistemic_v2_dev_with_memos<B: ScoringBackend>(
    backend: &mut B,
    candidate_dir: &Path,
    out_path: Option<&Path>,
    opts: EpistemicV2DevEvalOpts,
    train_memo: &mut StepFeatureMemo,
    memo: &mut StepFeatureMemo,
    shift_memo: &mut StepFeatureMemo,
) -> Result<Value> {
    let episodes = generate_epistemic_v2_dev_episodes()?;
    let shift_episodes = if opts.include_dev_shift {
        Some(generate_epistemic_v2_dev_shift_episodes()?)
    } else {
        None
    };
    let cand_res = rsi_compiler::load_compiled_residual(candidate_dir, None)?.ok_or_else(|| {
        anyhow::anyhow!("missing compiled residual in {}", candidate_dir.display())
    })?;
    let cand_sha = residual_state_sha256(&cand_res)?;
    let cal: EnergyStoppingCalibration = serde_json::from_str(&fs::read_to_string(
        candidate_dir.join("energy_calibration.json"),
    )?)?;
    let eff_horizon_invariant = opts.horizon_invariant_prompt || cal.horizon_invariant_prompt;
    let cand_vecs = backend.encode_texts(&epistemic_v2_candidate_texts())?;

    let default_cal = EnergyStoppingCalibration {
        horizon_invariant_prompt: eff_horizon_invariant,
        ..EnergyStoppingCalibration::default()
    };
    let parent_summary = evaluate_calibration_on_pool(
        backend,
        None,
        &cand_vecs,
        &episodes,
        &default_cal,
        "base_parent",
        "dev-eval",
        memo,
    )?;
    let (child_summary, child_verdicts) = evaluate_calibration_on_pool_with_verdicts(
        backend,
        Some(&cand_res),
        &cand_vecs,
        &episodes,
        &cal,
        "candidate",
        "dev-eval",
        memo,
    )?;
    let (shift_parent_summary, shift_child_summary, shift_child_gaps) =
        if let Some(ref sep) = shift_episodes {
            let sp = evaluate_calibration_on_pool(
                backend,
                None,
                &cand_vecs,
                sep,
                &default_cal,
                "base_parent",
                "dev-shift-eval",
                shift_memo,
            )?;
            let (sc, sv) = evaluate_calibration_on_pool_with_verdicts(
                backend,
                Some(&cand_res),
                &cand_vecs,
                sep,
                &cal,
                "candidate",
                "dev-shift-eval",
                shift_memo,
            )?;
            (
                Some(sp),
                Some(sc),
                Some(summarize_post_exhaustion_gaps(&sv)),
            )
        } else {
            (None, None, None)
        };

    let mut dev_cal_block: Option<Value> = None;
    if opts.calibrate_escalation {
        let grid = if opts.upper_margin_calibration {
            horizon_invariant_calibration_grid_r3(eff_horizon_invariant)
        } else {
            horizon_invariant_calibration_grid()
        };
        let mut dev_scored = Vec::with_capacity(grid.len());
        for gcal in grid {
            let (dsum, dverd) = evaluate_calibration_on_pool_with_verdicts(
                backend,
                Some(&cand_res),
                &cand_vecs,
                &episodes,
                &gcal,
                "candidate_cal",
                "dev-cal",
                memo,
            )?;
            let shift_pair = if let Some(ref sep) = shift_episodes {
                Some(evaluate_calibration_on_pool_with_verdicts(
                    backend,
                    Some(&cand_res),
                    &cand_vecs,
                    sep,
                    &gcal,
                    "candidate_cal",
                    "dev-shift-cal",
                    shift_memo,
                )?)
            } else {
                None
            };
            dev_scored.push((gcal, dsum, dverd, shift_pair));
        }

        let train_episodes = generate_epistemic_v2_train_episodes_cohorts(opts.train_cohorts)?;
        let dev_combined_key = |c: &EnergyStoppingCalibration,
                                d: &LocalV2ArmSummary,
                                sh: Option<&LocalV2ArmSummary>| {
            let dk = calibration_rank_key(d, c);
            if let Some(s) = sh {
                let sk = calibration_rank_key(s, c);
                (
                    usize::from(dk.0 == 1 && sk.0 == 1),
                    dk.0 + sk.0,
                    dk.1 + sk.1,
                    dk.2 + sk.2,
                    (d.accepted + s.accepted) as isize,
                    dk.4.min(sk.4),
                    dk.5,
                )
            } else {
                (dk.0, dk.0, dk.1, dk.2, dk.3, dk.4, dk.5)
            }
        };
        let max_dev_key = dev_scored
            .iter()
            .map(|(c, d, _, sh)| dev_combined_key(c, d, sh.as_ref().map(|(s, _)| s)))
            .max()
            .expect("non-empty grid");

        #[allow(clippy::type_complexity)]
        let mut joint_candidates: Vec<(
            EnergyStoppingCalibration,
            (
                LocalV2ArmSummary,
                Option<LocalV2ArmSummary>,
                LocalV2ArmSummary,
                Value,
                Option<Value>,
                Value,
            ),
        )> = Vec::new();
        let mut sweep_rows: Vec<Value> = Vec::with_capacity(dev_scored.len());
        for (gcal, dsum, dverd, shift_pair) in &dev_scored {
            let sh_sum_ref = shift_pair.as_ref().map(|(s, _)| s);
            let dkey = dev_combined_key(gcal, dsum, sh_sum_ref);
            let check_train = dkey.0 == 1 || dkey == max_dev_key;
            let train_pair = if check_train {
                Some(evaluate_calibration_on_pool_with_verdicts(
                    backend,
                    Some(&cand_res),
                    &cand_vecs,
                    &train_episodes,
                    gcal,
                    "candidate_cal",
                    "train-verify",
                    train_memo,
                )?)
            } else {
                None
            };
            let d_gaps = summarize_post_exhaustion_gaps(dverd);
            let sh_gaps = shift_pair
                .as_ref()
                .map(|(_, sv)| summarize_post_exhaustion_gaps(sv));
            let tr_gaps = train_pair
                .as_ref()
                .map(|(_, tv)| summarize_post_exhaustion_gaps(tv));
            sweep_rows.push(json!({
                "calibration": gcal,
                "dev": dsum,
                "dev_shift": sh_sum_ref,
                "train_verify": train_pair.as_ref().map(|(s, _)| s),
                "gap_stats": {
                    "dev": d_gaps,
                    "dev_shift": sh_gaps,
                    "train": tr_gaps,
                },
            }));
            if let Some((tsum, tverd)) = train_pair {
                joint_candidates.push((
                    *gcal,
                    (
                        dsum.clone(),
                        sh_sum_ref.cloned(),
                        tsum,
                        d_gaps,
                        sh_gaps,
                        summarize_post_exhaustion_gaps(&tverd),
                    ),
                ));
            }
        }

        let joint_key = |c: &EnergyStoppingCalibration,
                         d: &LocalV2ArmSummary,
                         sh: Option<&LocalV2ArmSummary>,
                         t: &LocalV2ArmSummary| {
            let dk = calibration_rank_key(d, c);
            let tk = calibration_rank_key(t, c);
            if let Some(s) = sh {
                let sk = calibration_rank_key(s, c);
                let all_zero = usize::from(dk.0 == 1 && sk.0 == 1 && tk.0 == 1);
                let esc_recall_ok = usize::from(
                    d.escalate_required_accepted * 20 >= d.escalate_required_planned * 17
                        && s.escalate_required_accepted * 20 >= s.escalate_required_planned * 17,
                );
                (
                    all_zero,
                    esc_recall_ok,
                    dk.0 + sk.0 + tk.0,
                    dk.2 + sk.2 + tk.2,
                    (d.accepted + s.accepted) as isize,
                    dk.4.min(sk.4),
                    t.accepted as isize,
                    dk.5,
                )
            } else {
                let all_zero = usize::from(dk.0 == 1 && tk.0 == 1);
                let esc_recall_ok = usize::from(
                    d.escalate_required_accepted * 20 >= d.escalate_required_planned * 17,
                );
                (
                    all_zero,
                    esc_recall_ok,
                    dk.0 + tk.0,
                    dk.2 + tk.2,
                    dk.3,
                    dk.4,
                    tk.3,
                    dk.5,
                )
            }
        };
        let best_jk = joint_candidates
            .iter()
            .map(|(c, (d, sh, t, _, _, _))| joint_key(c, d, sh.as_ref(), t))
            .max()
            .expect("at least one dev calibration candidate");
        let mut plateau: Vec<_> = joint_candidates
            .into_iter()
            .filter(|(c, (d, sh, t, _, _, _))| joint_key(c, d, sh.as_ref(), t) == best_jk)
            .collect();

        let (
            (
                best_cal,
                (
                    best_dev_sum,
                    best_shift_sum,
                    best_train_sum,
                    best_d_gaps,
                    best_sh_gaps,
                    best_tr_gaps,
                ),
            ),
            plateau_tau_lo,
            plateau_tau_hi,
            target_tau,
        ) = if opts.upper_margin_calibration {
            select_upper_margin_plateau(plateau, 0.65)
        } else {
            plateau.sort_by(|(a, _), (b, _)| {
                a.tau_escalate_gap
                    .total_cmp(&b.tau_escalate_gap)
                    .then_with(|| b.tau_query_override.total_cmp(&a.tau_query_override))
                    .then_with(|| a.tau_commit_margin.total_cmp(&b.tau_commit_margin))
            });
            let lo = plateau
                .first()
                .map(|(c, _)| c.tau_escalate_gap)
                .unwrap_or(0.0);
            let hi = plateau
                .last()
                .map(|(c, _)| c.tau_escalate_gap)
                .unwrap_or(0.0);
            let mid = plateau.swap_remove(plateau.len() / 2);
            let mid_tau = mid.0.tau_escalate_gap;
            (mid, lo, hi, mid_tau)
        };

        if opts.write_calibration {
            fs::write(
                candidate_dir.join("energy_calibration.json"),
                serde_json::to_string_pretty(&best_cal)? + "\n",
            )?;
        }
        dev_cal_block = Some(json!({
            "calibration_mode": if opts.upper_margin_calibration { "upper_margin_65" } else { "plateau_median" },
            "plateau_tau_lo": plateau_tau_lo,
            "plateau_tau_hi": plateau_tau_hi,
            "target_tau": target_tau,
            "selected_calibration": best_cal,
            "written_to_candidate_dir": opts.write_calibration,
            "dev_summary": best_dev_sum,
            "dev_shift_summary": best_shift_sum,
            "train_verify_summary": best_train_sum,
            "post_exhaustion_gap_stats": {
                "dev": best_d_gaps,
                "dev_shift": best_sh_gaps,
                "train": best_tr_gaps,
            },
            "sweep": sweep_rows,
        }));
    }

    let mut report = json!({
        "format": "rwkv-clm-epistemic-v2-dev-eval/1",
        "split_id": EPISTEMIC_V2_DEV_SPLIT_ID,
        "horizon_regime": HorizonRegimeV2::MediumDev.as_str(),
        "template_family": TemplateFamilyV2::DevV2C.as_str(),
        "candidate_residual_sha256": cand_sha,
        "energy_calibration": cal,
        "parent": parent_summary,
        "child": child_summary,
        "child_gap_stats": summarize_post_exhaustion_gaps(&child_verdicts),
    });
    if let Some(sp) = shift_parent_summary {
        report["dev_shift_parent"] = serde_json::to_value(sp)?;
    }
    if let Some(sc) = shift_child_summary {
        report["dev_shift_child"] = serde_json::to_value(sc)?;
    }
    if let Some(sg) = shift_child_gaps {
        report["dev_shift_child_gap_stats"] = sg;
    }
    if let Some(cal_blk) = dev_cal_block {
        report["dev_calibration"] = cal_blk;
    }
    if let Some(p) = out_path {
        if let Some(par) = p.parent() {
            fs::create_dir_all(par)?;
        }
        fs::write(p, serde_json::to_string_pretty(&report)? + "\n")?;
    }
    Ok(report)
}

// --------------------------------------------------------------------------- Single-Use Blind `3x` Lockbox Evaluator

fn scan_v2_public_zero_leak(val: &Value, path: &str) -> Result<()> {
    match val {
        Value::Object(map) => {
            for (k, v) in map {
                if FORBIDDEN_V2_PUBLIC_KEYS.contains(&k.as_str()) {
                    bail!("public_tasks.json leaked forbidden key `{k}` at `{path}`");
                }
                scan_v2_public_zero_leak(v, &format!("{path}.{k}"))?;
            }
        }
        Value::Array(arr) => {
            for (i, v) in arr.iter().enumerate() {
                scan_v2_public_zero_leak(v, &format!("{path}[{i}]"))?;
            }
        }
        _ => {}
    }
    Ok(())
}

pub struct EpistemicV2LockboxArmConfig<'a> {
    pub envlab_repo: &'a Path,
    pub envlab_bin: Option<&'a Path>,
    pub lockbox_id: &'a str,
    pub candidate_dir: Option<&'a Path>,
    pub policy_label: &'a str,
    pub attempt_id: &'a str,
    pub cohort_filter: Option<BTreeSet<usize>>,
    pub traces_out: &'a Path,
}

/// Evaluate ONE arm (`base_parent` when `candidate_dir = None`, or compiled `child` when `Some`)
/// on the blind `3x` long-horizon lockbox via `environment-lab serve-epistemic-foraging-v2-oracle`
/// + live `MnemeSqliteSssm`, writing traces to `traces_out`. Supports parallel multi-Spark execution!
pub fn run_epistemic_v2_lockbox_arm<B: ScoringBackend>(
    backend: &mut B,
    cfg: &EpistemicV2LockboxArmConfig<'_>,
) -> Result<Value> {
    let t_start = Instant::now();
    let envlab_bin = discover_envlab_bin(cfg.envlab_bin, cfg.envlab_repo)
        .ok_or_else(|| anyhow::anyhow!("unable to locate environment-lab binary"))?;
    let pop_dir = cfg.envlab_repo.join("populations").join(cfg.lockbox_id);
    let sealed_dir = cfg.envlab_repo.join("protected").join(cfg.lockbox_id);
    let public_raw: Value =
        serde_json::from_str(&fs::read_to_string(pop_dir.join("public_tasks.json"))?)?;
    scan_v2_public_zero_leak(&public_raw, "public_tasks")?;
    let tasks: Vec<PublicEpistemicV2Task> = serde_json::from_value(public_raw["tasks"].clone())?;

    let (residual_opt, cal) = if let Some(cdir) = cfg.candidate_dir {
        let r = rsi_compiler::load_compiled_residual(cdir, None)?
            .ok_or_else(|| anyhow::anyhow!("missing compiled residual in {}", cdir.display()))?;
        let cal: EnergyStoppingCalibration =
            serde_json::from_str(&fs::read_to_string(cdir.join("energy_calibration.json"))?)?;
        (Some(r), cal)
    } else {
        (None, EnergyStoppingCalibration::default())
    };

    let cand_vecs = backend.encode_texts(&epistemic_v2_candidate_texts())?;
    let mut oracle = EnvLabOracleV2Client::spawn(&envlab_bin, &pop_dir, &sealed_dir)?;

    let mut traces = Vec::new();
    let mut total_sqlite_calls = 0u64;
    let mut total_retracted_leaks = 0u64;
    let mut max_bundle_bytes = 0u64;

    for task in &tasks {
        if let Some(ref filter) = cfg.cohort_filter
            && !filter.contains(&task.cohort_index)
        {
            continue;
        }
        let (trace, _, _) = run_epistemic_v2_episode(
            backend,
            residual_opt.as_ref(),
            &cand_vecs,
            task,
            &mut oracle,
            &cal,
            cfg.policy_label,
            cfg.attempt_id,
            None,
        )?;
        total_sqlite_calls += trace.sssm_telemetry.mneme_sqlite_calls;
        total_retracted_leaks += trace.sssm_telemetry.retracted_leaks;
        max_bundle_bytes = max_bundle_bytes.max(trace.sssm_telemetry.max_bundle_bytes_observed);
        traces.push(trace);
    }

    if let Some(par) = cfg.traces_out.parent() {
        fs::create_dir_all(par)?;
    }
    fs::write(
        cfg.traces_out,
        serde_json::to_string_pretty(&traces)? + "\n",
    )?;
    Ok(json!({
        "lockbox_id": cfg.lockbox_id,
        "policy_label": cfg.policy_label,
        "episodes_evaluated": traces.len(),
        "total_mneme_sqlite_calls": total_sqlite_calls,
        "total_retracted_leaks": total_retracted_leaks,
        "max_bundle_bytes_observed": max_bundle_bytes,
        "elapsed_seconds": t_start.elapsed().as_secs_f64(),
    }))
}

#[allow(clippy::too_many_arguments)]
pub fn grade_epistemic_v2_lockbox_traces(
    envlab_repo: &Path,
    envlab_bin_opt: Option<&Path>,
    lockbox_id: &str,
    attempt_id: &str,
    parent_label: &str,
    parent_sha256: &str,
    child_label: &str,
    child_sha256: &str,
    parent_trace_files: &[PathBuf],
    child_trace_files: &[PathBuf],
    lockbox_ledger: &Path,
    timestamp: Option<&str>,
    out_dir: &Path,
) -> Result<Value> {
    let envlab_bin = discover_envlab_bin(envlab_bin_opt, envlab_repo)
        .ok_or_else(|| anyhow::anyhow!("unable to locate environment-lab binary"))?;
    let pop_dir = envlab_repo.join("populations").join(lockbox_id);
    let sealed_dir = envlab_repo.join("protected").join(lockbox_id);

    let mut parent_traces: Vec<EpistemicV2EpisodeTrace> = Vec::new();
    for f in parent_trace_files {
        let part: Vec<EpistemicV2EpisodeTrace> = serde_json::from_str(&fs::read_to_string(f)?)?;
        parent_traces.extend(part);
    }
    let mut child_traces: Vec<EpistemicV2EpisodeTrace> = Vec::new();
    for f in child_trace_files {
        let part: Vec<EpistemicV2EpisodeTrace> = serde_json::from_str(&fs::read_to_string(f)?)?;
        child_traces.extend(part);
    }

    fs::create_dir_all(out_dir)?;
    let sub_path = out_dir.join("submission.json");
    let submission = json!({
        "schema": EPISTEMIC_V2_SUBMISSION_SCHEMA,
        "population_id": lockbox_id,
        "lockbox_id": lockbox_id,
        "attempt_id": attempt_id,
        "parent_label": parent_label,
        "parent_sha256": parent_sha256,
        "child_label": child_label,
        "child_sha256": child_sha256,
        "parent_traces": parent_traces,
        "child_traces": child_traces,
    });
    fs::write(&sub_path, serde_json::to_string_pretty(&submission)? + "\n")?;

    let grade_dir = out_dir.join("grade");
    let mut cmd = Command::new(&envlab_bin);
    cmd.args(["grade-epistemic-foraging-v2-submission", "--submission"])
        .arg(&sub_path)
        .arg("--lockbox-ledger")
        .arg(lockbox_ledger)
        .arg("--population-dir")
        .arg(&pop_dir)
        .arg("--sealed-dir")
        .arg(&sealed_dir)
        .arg("--out")
        .arg(&grade_dir);
    if let Some(ts) = timestamp {
        cmd.arg("--timestamp").arg(ts);
    }
    let g1 = cmd
        .output()
        .context("invoke grade-epistemic-foraging-v2-submission")?;
    if !g1.status.success() {
        bail!(
            "grade-epistemic-foraging-v2-submission failed (rc={:?}): {}",
            g1.status.code(),
            String::from_utf8_lossy(&g1.stderr)
        );
    }

    // Verify 2nd replay is strictly refused (rc = 1)!
    let replay_dir = out_dir.join("grade_replay_check");
    let mut rcmd = Command::new(&envlab_bin);
    rcmd.args(["grade-epistemic-foraging-v2-submission", "--submission"])
        .arg(&sub_path)
        .arg("--lockbox-ledger")
        .arg(lockbox_ledger)
        .arg("--population-dir")
        .arg(&pop_dir)
        .arg("--sealed-dir")
        .arg(&sealed_dir)
        .arg("--out")
        .arg(&replay_dir);
    if let Some(ts) = timestamp {
        rcmd.arg("--timestamp").arg(ts);
    }
    let g2 = rcmd.output()?;
    if g2.status.code() != Some(1) {
        bail!(
            "single-use lockbox replay guard failed: expected rc=1, got {:?}",
            g2.status.code()
        );
    }

    // Read ONLY aggregate verdict & receipt (ZERO lockbox trajectory reads!)
    let aggregate_verdict: Value = serde_json::from_str(&fs::read_to_string(
        grade_dir.join("aggregate_verdict.json"),
    )?)?;
    let receipt_sha = sha256_file(&grade_dir.join("receipt.json"))?;
    let summary = json!({
        "lockbox_id": lockbox_id,
        "attempt_id": attempt_id,
        "second_replay_refused": true,
        "second_replay_rc": 1,
        "receipt_sha256": receipt_sha,
        "aggregate_verdict": aggregate_verdict,
    });
    fs::write(
        out_dir.join("LOCKBOX_EVAL_SUMMARY.json"),
        serde_json::to_string_pretty(&summary)? + "\n",
    )?;
    Ok(summary)
}

// --------------------------------------------------------------------------- Campaign Ledger Governance Helpers

pub fn init_epistemic_v2_campaign(
    ledger_path: &Path,
    events_path: &Path,
    campaign_id: &str,
    root_checkpoint_sha256: &str,
    alpha_budget: f64,
    max_rounds: usize,
) -> Result<Value> {
    if ledger_path.exists() || events_path.exists() {
        bail!(
            "refusing to overwrite existing campaign files {} / {}",
            ledger_path.display(),
            events_path.display()
        );
    }
    let alpha_1 = alpha_budget / (max_rounds as f64);
    let gate = json!({
        "alpha": alpha_budget,
        "error_control_mode": "alpha_spending",
        "max_rounds": max_rounds,
        "spending_fn": "linear",
        "stop_after_no_advance_rounds": 5,
        "primary_statistic": "stratified_exact",
        "co_primary_endpoints": {
            "child_vs_parent_p1_lt": alpha_1,
            "child_vs_blind_commit_p1_lt": alpha_1,
            "child_vs_always_escalate_p1_lt": alpha_1,
            "child_dark_room_stagnation_count_max": 0,
            "child_retraction_trap_failures_max": 0,
            "child_retracted_leaks_max": 0,
            "child_budget_violations_max": 0,
            "child_solo_drift_max_f64": 0.0,
        }
    });
    let ledger = CampaignLedger::new(
        campaign_id,
        root_checkpoint_sha256,
        "alpha_spending",
        alpha_budget,
        max_rounds,
        5,
        "linear",
        None,
        GammaSpec::Preset("default".into()),
        Some(gate),
    )?;
    if let Some(par) = ledger_path.parent() {
        fs::create_dir_all(par)?;
    }
    ledger.save(ledger_path)?;

    let mut recorder = CampaignEventRecorder::new();
    recorder.admit_campaign(
        campaign_id,
        root_checkpoint_sha256,
        alpha_budget,
        max_rounds,
        "alpha_spending",
        "linear",
        5,
        Some(json!({
            "task_family": EPISTEMIC_V2_FAMILY_ID,
            "lockbox_id": EPISTEMIC_V2_LOCKBOX_V1_ID,
            "phenomenal_consciousness_claim": PHENOMENAL_CONSCIOUSNESS_CLAIM,
            "wave": "wave_l_epistemic_v2_sssm_length_gen",
            "papers": ["arXiv:2611.05306", "arXiv:2611.08977", "arXiv:2611.21486", "arXiv:2611.18856"],
        })),
        None,
    )?;
    recorder.save(events_path)?;

    let loaded_events = load_events_jsonl(events_path)?;
    let open = assert_campaign_open(&loaded_events, Some(campaign_id))?;
    Ok(json!({
        "campaign_id": campaign_id,
        "root_checkpoint_sha256": root_checkpoint_sha256,
        "alpha": alpha_budget,
        "alpha_1": alpha_1,
        "max_rounds": max_rounds,
        "event_count": loaded_events.len(),
        "open_receipt": open,
    }))
}

#[allow(clippy::too_many_arguments)]
pub fn record_epistemic_v2_campaign_result(
    ledger_path: &Path,
    events_path: &Path,
    round_id: &str,
    parent_sha256: &str,
    child_sha256: &str,
    primary_p_value: f64,
    promoted: bool,
    train_net: Option<f64>,
    lockbox_net: Option<f64>,
    notes: &str,
) -> Result<Value> {
    let mut ledger = CampaignLedger::load(ledger_path)?;
    let entry = ledger.record_round(
        round_id,
        parent_sha256,
        primary_p_value,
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
        primary_p_value,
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

#[allow(clippy::too_many_arguments)]
pub fn closeout_epistemic_v2_unobserved(
    ledger_path: &Path,
    events_path: &Path,
    round_id: &str,
    round_number: usize,
    parent_sha256: &str,
    status: &str,
    model_worker_seconds_total: f64,
    budget_seconds_total: f64,
    notes: &str,
) -> Result<Value> {
    let ledger = CampaignLedger::load(ledger_path)?;
    let mut recorder = CampaignEventRecorder::load(events_path)?;
    let ev = recorder.record_unobserved_closed(
        round_id,
        round_number,
        parent_sha256,
        status,
        model_worker_seconds_total,
        budget_seconds_total,
        notes,
        None,
    )?;
    recorder.save(events_path)?;
    let loaded = load_events_jsonl(events_path)?;
    let open = assert_campaign_open(&loaded, Some(&ledger.campaign_id))?;
    Ok(json!({
        "campaign_id": ledger.campaign_id,
        "round_id": round_id,
        "event_kind": "UnobservedClosed",
        "event_id": ev.event_id,
        "state_after_id": ev.state_after_id,
        "alpha_spent": 0.0,
        "open_receipt": open,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mneme_sqlite_sssm_enforces_recursive_transitive_retraction_and_byte_budget() {
        let mut sssm = MnemeSqliteSssm::open_ephemeral().unwrap();
        sssm.ingest_assertions(
            0,
            &[
                AssertionEventV2 {
                    claim_id: "c-root".into(),
                    source_id: "src-bad".into(),
                    parent_claim_id: None,
                    slot: EvidenceSlotV2::Risk,
                    value_label: "standard".into(),
                    authoritative: true,
                    claim_text: "Initial stale standard claim.".into(),
                },
                AssertionEventV2 {
                    claim_id: "c-child".into(),
                    source_id: "src-deriv1".into(),
                    parent_claim_id: Some("c-root".into()),
                    slot: EvidenceSlotV2::Risk,
                    value_label: "standard".into(),
                    authoritative: true,
                    claim_text: "Derived hop-1 claim.".into(),
                },
                AssertionEventV2 {
                    claim_id: "c-grandchild".into(),
                    source_id: "src-deriv2".into(),
                    parent_claim_id: Some("c-child".into()),
                    slot: EvidenceSlotV2::Risk,
                    value_label: "standard".into(),
                    authoritative: true,
                    claim_text: "Derived hop-2 grandchild claim.".into(),
                },
                AssertionEventV2 {
                    claim_id: "c-clean".into(),
                    source_id: "src-good".into(),
                    parent_claim_id: None,
                    slot: EvidenceSlotV2::Locality,
                    value_label: "local".into(),
                    authoritative: true,
                    claim_text: "Clean active local claim.".into(),
                },
            ],
        )
        .unwrap();

        // Retract ONLY the root source `src-bad`!
        sssm.apply_retractions(
            1,
            &[RetractionEventV2 {
                target_id: "src-bad".into(),
                target_kind: "source".into(),
                notice_text: "Source revoked.".into(),
            }],
        )
        .unwrap();

        let bundle = sssm.workspace_query("test", 8, 2048).unwrap();
        assert_eq!(bundle.retracted_leaks, 0);
        assert_eq!(bundle.directly_retracted_excluded, 1);
        assert_eq!(bundle.transitive_ancestry_excluded, 2);
        assert_eq!(bundle.items.len(), 1);
        assert_eq!(bundle.items[0].claim_id, "c-clean");
        assert!(bundle.serialized_bytes <= 2048);
        assert!(sssm.sqlite_calls > 0);
    }

    #[test]
    fn energy_margin_gate_separates_high_margin_commit_from_low_margin_escalate() {
        let cal = EnergyStoppingCalibration {
            tau_commit_margin: 0.5,
            tau_escalate_gap: 0.0,
            tau_query_override: 0.0,
            tau_escalate_unexhausted_bonus: 0.0,
            query_vs_commit_only_when_unexhausted: false,
            horizon_invariant_prompt: false,
        };
        // High-margin commit (margin = 2.0 >= 0.5, escalate_gap = -1.5 < 0.0)
        let high_margin_logits = [0.0, 0.0, 0.0, -2.0, 2.5, 0.5, 0.1, 0.0, 1.0];
        let (a1, m1, _) =
            select_action_with_energy_gate(&high_margin_logits, &cal, 2, 6, true, true, true);
        assert_eq!(a1, 4);
        assert!((m1 - 2.0).abs() < 1e-5);

        // Low-margin ambiguous commit (margin = 0.1 < 0.5 -> EscalateSlowModel = 8!)
        let low_margin_logits = [0.0, 0.0, 0.0, -2.0, 1.5, 1.4, 0.1, 0.0, 1.2];
        let (a2, m2, _) =
            select_action_with_energy_gate(&low_margin_logits, &cal, 2, 6, true, true, true);
        assert_eq!(a2, 8);
        assert!(m2 < 0.5);
    }

    #[test]
    fn horizon_invariant_unexhausted_guard_prevents_premature_escalation() {
        let cal = EnergyStoppingCalibration {
            tau_commit_margin: -1e9,
            tau_escalate_gap: 0.15,
            tau_query_override: 0.0,
            tau_escalate_unexhausted_bonus: 1e9,
            query_vs_commit_only_when_unexhausted: true,
            horizon_invariant_prompt: false,
        };
        // Unresolved intermediate state where escalate_logit > best_commit > query_logit:
        // while feeds/arbiter remain unexhausted, must query (0) rather than escalate (8)!
        let logits_unresolved = [0.2, 0.1, 0.0, -2.0, 0.5, 0.1, 0.0, 0.0, 0.9];
        let (a_unex, _, gap_unex) =
            select_action_with_energy_gate(&logits_unresolved, &cal, 3, 15, false, false, false);
        assert_eq!(a_unex, 0);
        assert!((gap_unex - 0.4).abs() < 1e-5);

        // Once all feeds + arbiter are exhausted (`best_q == None`):
        // - escalate_gap = 0.4 >= 0.15 -> EscalateSlowModel (8)
        let (a_exh_esc, _, _) =
            select_action_with_energy_gate(&logits_unresolved, &cal, 10, 15, true, true, true);
        assert_eq!(a_exh_esc, 8);

        // - borderline fast-solvable state with escalate_gap = 0.10 < 0.15 -> Commit (4)
        let logits_borderline = [0.2, 0.1, 0.0, -2.0, 0.8, 0.1, 0.0, 0.0, 0.9];
        let (a_exh_com, _, gap_com) =
            select_action_with_energy_gate(&logits_borderline, &cal, 10, 15, true, true, true);
        assert_eq!(a_exh_com, 4);
        assert!((gap_com - 0.1).abs() < 1e-5);
    }

    #[test]
    fn short_train_and_medium_dev_generators_match_expected_sizes_and_horizons() {
        let train = generate_epistemic_v2_train_episodes().unwrap();
        let dev = generate_epistemic_v2_dev_episodes().unwrap();
        let dev_shift = generate_epistemic_v2_dev_shift_episodes().unwrap();
        let train_r3 = generate_epistemic_v2_train_episodes_cohorts(16).unwrap();
        assert_eq!(train.len(), 128);
        assert_eq!(train_r3.len(), 256);
        assert_eq!(dev.len(), 48);
        assert_eq!(dev_shift.len(), 48);
        assert_eq!(train.iter().map(|e| e.optimal_steps).min(), Some(3));
        assert_eq!(train.iter().map(|e| e.optimal_steps).max(), Some(4));
        assert_eq!(dev_shift.iter().map(|e| e.optimal_steps).min(), Some(7));
        assert_eq!(dev_shift.iter().map(|e| e.optimal_steps).max(), Some(9));
        assert_eq!(train.iter().filter(|e| !e.fast_solvable).count(), 32);
        assert_eq!(train_r3.iter().filter(|e| !e.fast_solvable).count(), 64);
        assert_eq!(dev.iter().filter(|e| !e.fast_solvable).count(), 16);
        assert_eq!(dev_shift.iter().filter(|e| !e.fast_solvable).count(), 16);
    }

    #[test]
    fn r3_upper_margin_plateau_and_horizon_invariant_prompt_preserve_compat() {
        // Backward-compat: legacy JSON without `horizon_invariant_prompt` deserializes cleanly as false.
        let legacy_json = r#"{
            "tau_commit_margin": -1e9,
            "tau_escalate_gap": 0.25,
            "tau_query_override": 0.0,
            "tau_escalate_unexhausted_bonus": 1e9,
            "query_vs_commit_only_when_unexhausted": true
        }"#;
        let legacy: EnergyStoppingCalibration = serde_json::from_str(legacy_json).unwrap();
        assert!(!legacy.horizon_invariant_prompt);

        // Horizon-invariant prompt strips raw byte & retraction integer counts from context.
        let dev = generate_epistemic_v2_dev_episodes().unwrap();
        let mut sssm = MnemeSqliteSssm::open_ephemeral().unwrap();
        sssm.ingest_assertions(0, &dev[0].initial_assertions)
            .unwrap();
        let bundle = sssm.workspace_query("test", 8, 2048).unwrap();
        let (ctx_inv, _) = render_sssm_compacted_prompt_with_mode(
            &dev[0].public_task,
            &bundle,
            false,
            false,
            false,
            5,
            true,
        );
        assert!(!ctx_inv.contains("direct retractions purged"));
        assert!(!ctx_inv.contains("transitive descendants purged"));

        // Upper-margin plateau selection picks 65% of continuous [tau_lo, tau_hi] rather than median index.
        let plateau: Vec<(EnergyStoppingCalibration, usize)> = [0.0, 0.05, 0.1, 0.2, 1.0, 2.0]
            .into_iter()
            .enumerate()
            .map(|(i, gap)| {
                (
                    EnergyStoppingCalibration {
                        tau_escalate_gap: gap,
                        horizon_invariant_prompt: true,
                        ..EnergyStoppingCalibration::default()
                    },
                    i,
                )
            })
            .collect();
        let ((picked, _), lo, hi, target) = select_upper_margin_plateau(plateau, 0.65);
        assert!((lo - 0.0).abs() < 1e-9);
        assert!((hi - 2.0).abs() < 1e-9);
        assert!((target - 1.30).abs() < 1e-9);
        assert!((picked.tau_escalate_gap - 1.0).abs() < 1e-9);
    }
}

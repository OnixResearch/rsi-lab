#![forbid(unsafe_code)]
//! Pure-Rust Data Lab & Mneme / Albi cross-lab artifact bridge (`lab-bridge`).
//!
//! Architecture (Functional Core / Imperative Shell):
//! - **Pure Functional Core**: canonical lineage/SFT projection, per-`(domain, archetype)`
//!   survival & wipeout accounting, quantitative hygiene bounds evaluation, `mneme.lab-run.v1`
//!   outcome & `mneme rsi record` verdict classification, and deterministic Prolog/Datalog
//!   Albi fact synthesis.
//! - **Imperative Shell**: bounded JSON/JSONL file I/O strictly adhering to `AGENTS.md §3`
//!   (metadata-only reads on optional `VAL`/`LOCKBOX` pool manifests; aggregate-receipt-only
//!   reads for wave packing and cross-wave summarization — NEVER reading `evals/*_lane.json`,
//!   `VAL`, or `LOCKBOX` response/trajectory files), and atomic `COMPLETE`-last bundle emission.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use clap::Subcommand;
use serde::{Deserialize, Serialize};

// ---------------------------------------------------------------------------
// Constants & Schemas
// ---------------------------------------------------------------------------

/// Universal Mneme lab-run receipt schema identifier.
pub const MNEME_LAB_RUN_SCHEMA: &str = "mneme.lab-run.v1";
/// Archetype survival & coverage report schema identifier.
pub const ARCHETYPE_COVERAGE_SCHEMA: &str = "rsi-lab.lab-bridge.archetype-coverage.v1";
/// Export summary schema identifier returned by `export-data-lab`.
pub const DATA_LAB_EXPORT_SCHEMA: &str = "rsi-lab.lab-bridge.data-lab-export.v1";
/// `mneme rsi record` payload schema identifier.
pub const RSI_RECORD_PAYLOAD_SCHEMA: &str = "rsi-lab.lab-bridge.rsi-record-payload.v1";
/// Cross-wave Albi summary schema identifier.
pub const ALBI_SUMMARY_SCHEMA: &str = "rsi-lab.lab-bridge.albi-summary.v1";

/// Maximum permitted G0 smoke wall-clock runtime in seconds before flagging hygiene bound.
pub const MAX_G0_SMOKE_WALL_S: f64 = 90.0;
/// Maximum permitted non-placebo training `mean_kl` before flagging hygiene bound.
pub const MAX_NON_PLACEBO_MEAN_KL: f64 = 0.50;
/// Maximum permitted candidate truncation rate before flagging hygiene bound.
pub const MAX_TRUNC_RATE: f64 = 0.05;
/// Maximum permitted trainer total elapsed runtime in seconds before flagging hygiene bound.
pub const MAX_TRAINER_ELAPSED_S: f64 = 6_000.0;
/// Maximum permitted cumulative DEV wall-clock runtime (`g0_smoke + trainer`) in seconds.
pub const MAX_DEV_CAP_S: f64 = 7_200.0;
/// Threshold for Triton `E_KERNEL_RUNTIME_ERROR` corpus rejects (`>= 5` flags hygiene bound).
pub const MIN_TRITON_REJECTS_FOR_BOUND: u64 = 5;

const MAX_RECEIPT_BYTES: u64 = 32 * 1024 * 1024;
const MAX_JSONL_BYTES: u64 = 64 * 1024 * 1024;
const MAX_JSONL_RECORDS: usize = 200_000;
const MAX_DIR_ENTRIES: usize = 10_000;

// ---------------------------------------------------------------------------
// CLI Interface
// ---------------------------------------------------------------------------

/// Pure-Rust Data Lab & Mneme / Albi cross-lab bridge subcommands (`rsi-tools lab-bridge`).
#[derive(Debug, Clone, Subcommand)]
pub enum LabBridgeCmd {
    /// Export DEV/SFT/split pools into canonical `data-lab` lineage & Noble SFT hygiene files
    /// with fail-closed per-`(domain, archetype)` survival & wipeout verification.
    ExportDataLab {
        /// One or more DEV pool JSONL manifests (repeatable, e.g. `--dev-pool DEV_W1.jsonl --dev-pool DEV_W2.jsonl`).
        #[arg(long = "dev-pool", required = true)]
        dev_pools: Vec<PathBuf>,
        /// Directory containing `sft_*.jsonl` files (non-placebo files are scanned).
        #[arg(long)]
        sft_dir: PathBuf,
        /// Optional held-out DEV split JSONL (`dev_hold.jsonl`).
        #[arg(long)]
        dev_hold: Option<PathBuf>,
        /// Optional VAL pool manifest JSONL (metadata fields ONLY; never responses/trajectories).
        #[arg(long)]
        val_pool: Option<PathBuf>,
        /// Optional LOCKBOX pool manifest JSONL (metadata fields ONLY; never responses/trajectories).
        #[arg(long)]
        lockbox_pool: Option<PathBuf>,
        /// Output directory for canonical Data Lab JSONL files and `archetype_coverage_report.json`.
        #[arg(long)]
        out_dir: PathBuf,
        /// Minimum required per-`(domain, archetype)` survival percentage (`0..=100`).
        #[arg(long, default_value_t = 50)]
        min_archetype_survival_pct: u32,
        /// Fail closed with `E_ARCHETYPE_WIPEOUT` if any archetype is wiped out or below threshold.
        #[arg(
            long,
            default_value_t = true,
            default_missing_value = "true",
            num_args = 0..=1,
            action = clap::ArgAction::Set
        )]
        fail_on_wipeout: bool,
    },
    /// Pack aggregate-only wave receipts into an atomic `mneme.lab-run.v1` bundle (`COMPLETE` last).
    PackWaveRun {
        /// Wave workspace directory (e.g. `data/evidence/neon_bootstrap_v1/wave_2_routed`).
        #[arg(long)]
        wave_dir: PathBuf,
        /// Output bundle directory ready for `mneme lab ingest`.
        #[arg(long)]
        out_dir: PathBuf,
        /// Target repository recorded in `inputs.json` / `results.json`.
        #[arg(long, default_value = "OnixResearch/rsi-lab")]
        target_repo: String,
        /// Target git revision recorded in `inputs.json` / `results.json` (`auto` / `HEAD` / empty resolves per-wave frozen `git_rev`).
        #[arg(long, default_value = "HEAD")]
        target_rev: String,
    },
    /// Summarize all discovered `wave_*` aggregate receipts under an evidence root into cross-wave
    /// parity progression, hygiene bounds rollups, and deterministic Prolog/Datalog Albi facts.
    EmitAlbiSummary {
        /// Evidence root directory containing `wave_*` subdirectories.
        #[arg(long)]
        evidence_root: PathBuf,
        /// Output path for the JSON Albi summary artifact.
        #[arg(long)]
        out: PathBuf,
    },
}

/// Dispatch a [`LabBridgeCmd`] and return its canonical pretty-printed JSON result string.
pub fn execute_lab_bridge_cmd(cmd: LabBridgeCmd) -> Result<String> {
    match cmd {
        LabBridgeCmd::ExportDataLab {
            dev_pools,
            sft_dir,
            dev_hold,
            val_pool,
            lockbox_pool,
            out_dir,
            min_archetype_survival_pct,
            fail_on_wipeout,
        } => {
            let summary = execute_export_data_lab(ExportDataLabConfig {
                dev_pools,
                sft_dir,
                dev_hold,
                val_pool,
                lockbox_pool,
                out_dir,
                min_archetype_survival_pct,
                fail_on_wipeout,
            })?;
            serde_json::to_string_pretty(&summary)
                .context("failed to serialize export-data-lab summary JSON")
        }
        LabBridgeCmd::PackWaveRun {
            wave_dir,
            out_dir,
            target_repo,
            target_rev,
        } => {
            let summary = execute_pack_wave_run(&wave_dir, &out_dir, &target_repo, &target_rev)?;
            serde_json::to_string_pretty(&summary)
                .context("failed to serialize pack-wave-run summary JSON")
        }
        LabBridgeCmd::EmitAlbiSummary { evidence_root, out } => {
            let summary = execute_emit_albi_summary(&evidence_root, &out)?;
            serde_json::to_string_pretty(&summary)
                .context("failed to serialize emit-albi-summary JSON")
        }
    }
}

// ---------------------------------------------------------------------------
// Core Typed Enums & Data Structures
// ---------------------------------------------------------------------------

/// Quantitative hygiene bound codes evaluated across wave receipts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum BoundsViolationCode {
    G0SmokeOver90s,
    G0SmokeFailed,
    MeanKlOver0p5,
    TruncOver5Pct,
    DevHoldB0TruncOver5Pct,
    TrainerOver6000s,
    DevCapOver7200s,
    CustodyNotRestored,
    TritonRejectsHigh,
}

impl BoundsViolationCode {
    /// Canonical stable error code string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::G0SmokeOver90s => "E_BOUND_G0_SMOKE_OVER_90S",
            Self::G0SmokeFailed => "E_BOUND_G0_SMOKE_FAILED",
            Self::MeanKlOver0p5 => "E_BOUND_MEAN_KL_OVER_0P5",
            Self::TruncOver5Pct => "E_BOUND_TRUNC_OVER_5PCT",
            Self::DevHoldB0TruncOver5Pct => "E_BOUND_DEV_HOLD_B0_TRUNC_OVER_5PCT",
            Self::TrainerOver6000s => "E_BOUND_TRAINER_OVER_6000S",
            Self::DevCapOver7200s => "E_BOUND_DEV_CAP_OVER_7200S",
            Self::CustodyNotRestored => "E_BOUND_CUSTODY_NOT_RESTORED",
            Self::TritonRejectsHigh => "E_BOUND_TRITON_REJECTS_HIGH",
        }
    }
}

/// Detailed diagnostic record for a single triggered quantitative hygiene bound.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BoundsViolationDetail {
    pub code: String,
    pub observed: f64,
    pub threshold: f64,
    pub detail: String,
}

/// Canonical `mneme.lab-run.v1` outcome classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LabRunOutcome {
    Verified,
    Falsified,
    Inconclusive,
}

impl LabRunOutcome {
    /// Canonical lowercase `mneme.lab-run.v1` outcome string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Verified => "verified",
            Self::Falsified => "falsified",
            Self::Inconclusive => "inconclusive",
        }
    }
}

/// Canonical `mneme rsi record` verdict classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RsiRecordVerdict {
    Pass,
    Fail,
}

impl RsiRecordVerdict {
    /// Canonical lowercase `mneme rsi record --verdict` value.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "pass",
            Self::Fail => "fail",
        }
    }
}

// ---------------------------------------------------------------------------
// ExportDataLab Domain Types (Metadata-Only Pool Parsing)
// ---------------------------------------------------------------------------

/// Configuration for [`execute_export_data_lab`].
#[derive(Debug, Clone)]
pub struct ExportDataLabConfig {
    pub dev_pools: Vec<PathBuf>,
    pub sft_dir: PathBuf,
    pub dev_hold: Option<PathBuf>,
    pub val_pool: Option<PathBuf>,
    pub lockbox_pool: Option<PathBuf>,
    pub out_dir: PathBuf,
    pub min_archetype_survival_pct: u32,
    pub fail_on_wipeout: bool,
}

/// Strict metadata-only task record extracted from pool manifests (`AGENTS.md §3` compliant:
/// response/trajectory/completion fields are never deserialized or inspected).
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct PoolTaskMeta {
    pub task_id: String,
    #[serde(default)]
    pub domain: String,
    #[serde(default)]
    pub archetype: String,
    #[serde(default)]
    pub normalized_prompt_sha256: String,
}

impl PoolTaskMeta {
    #[must_use]
    fn canonical_domain(&self) -> &str {
        let trimmed = self.domain.trim();
        if trimmed.is_empty() {
            "unknown"
        } else {
            trimmed
        }
    }

    #[must_use]
    fn canonical_family(&self) -> &str {
        let arch = self.archetype.trim();
        if !arch.is_empty() {
            arch
        } else {
            self.canonical_domain()
        }
    }
}

/// SFT row parsed from non-placebo `sft_*.jsonl` files in `--sft-dir`.
#[derive(Debug, Clone, Deserialize)]
struct SftRowInput {
    task_id: String,
    #[serde(default)]
    source: String,
    #[serde(default)]
    teacher_calls: u64,
    #[serde(default)]
    completion: Option<String>,
    #[serde(default)]
    rejected: Option<String>,
    #[serde(default)]
    orpo_rejected: Option<String>,
}

/// Canonical lineage row emitted for `data-lab audit-multigen-lineage`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DataLabLineageRow {
    pub id: String,
    pub task_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub family: Option<String>,
    pub domain: String,
    pub scope: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub provenance: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub teacher_calls: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bootstrap_teacher_calls: Option<u64>,
    pub normalized_parent: String,
}

/// Canonical Noble SFT row emitted into `nssa_sft.jsonl` for `data-lab lint-noble-sft`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct NobleSftLintRow {
    id: String,
    task_id: String,
    domain: String,
    completion: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    rejected: Option<String>,
}

/// Per-`(domain, archetype)` survival row in `archetype_coverage_report.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArchetypeSurvivalEntry {
    pub domain: String,
    pub archetype: String,
    pub expected_count: usize,
    pub survived_count: usize,
    pub survival_pct: f64,
    pub wiped_out: bool,
    pub under_threshold: bool,
}

/// Complete archetype survival coverage report written to `archetype_coverage_report.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArchetypeCoverageReport {
    pub schema: String,
    pub min_archetype_survival_pct: u32,
    pub total_dev_tasks: usize,
    pub total_unique_survived_dev_tasks: usize,
    pub total_sft_rows: usize,
    pub unmatched_sft_rows: usize,
    pub total_archetypes: usize,
    pub wiped_out_count: usize,
    pub under_threshold_count: usize,
    pub passed: bool,
    pub wiped_out_archetypes: Vec<String>,
    pub under_threshold_archetypes: Vec<String>,
    pub survival_table: Vec<ArchetypeSurvivalEntry>,
}

/// Summary object returned by `export-data-lab`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DataLabExportSummary {
    pub schema: String,
    pub ok: bool,
    pub sft_files_scanned: Vec<String>,
    pub gen_train_rows: usize,
    pub dev_hold_rows: Option<usize>,
    pub val_eval_rows: Option<usize>,
    pub lockbox_rows: Option<usize>,
    pub nssa_sft_rows: Option<usize>,
    pub coverage: ArchetypeCoverageReport,
}

// ---------------------------------------------------------------------------
// Wave Aggregate Receipt Schemas (Strict Aggregate-Only Deserializers)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
struct G0SmokeReceipt {
    #[serde(default)]
    schema: Option<String>,
    #[serde(default)]
    passed: Option<bool>,
    #[serde(default)]
    wall_s: Option<f64>,
    #[serde(default)]
    truncation_rate: Option<f64>,
    #[serde(default)]
    positive_control_rate: Option<f64>,
    #[serde(default)]
    live_vllm_trunc_count: Option<u64>,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    mode: Option<String>,
    #[serde(default)]
    git_rev: Option<String>,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
struct DevCorpusReceipt {
    #[serde(default)]
    schema: Option<String>,
    #[serde(default)]
    wave: Option<u64>,
    #[serde(default)]
    regime: Option<String>,
    #[serde(default)]
    is_rsi_claim_eligible: Option<bool>,
    #[serde(default)]
    passed: Option<bool>,
    #[serde(default)]
    n_candidates: Option<u64>,
    #[serde(default)]
    n_verified: Option<u64>,
    #[serde(default)]
    n_rejected: Option<u64>,
    #[serde(default)]
    n_self_wins: Option<u64>,
    #[serde(default)]
    self_win_fraction: Option<f64>,
    #[serde(default)]
    teacher_calls: Option<u64>,
    #[serde(default)]
    routed_specialists: Option<bool>,
    #[serde(default)]
    router_sha256: Option<String>,
    #[serde(default)]
    trainer_manifest_sha256: Option<String>,
    #[serde(default)]
    rejected_by_reason: BTreeMap<String, u64>,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
struct TrainerJobReceipt {
    #[serde(default)]
    adapter_name: String,
    #[serde(default)]
    mean_kl: Option<f64>,
    #[serde(default)]
    final_loss: Option<f64>,
    #[serde(default)]
    delta_frob: Option<f64>,
    #[serde(default)]
    executed_steps: Option<u64>,
    #[serde(default)]
    placebo_shuffled: Option<bool>,
    #[serde(default)]
    skipped: Option<bool>,
    #[serde(default)]
    weights_sha256: Option<String>,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
struct TrainerReceipt {
    #[serde(default)]
    schema: Option<String>,
    #[serde(default)]
    pre_eval_gate_verdict: Option<String>,
    #[serde(default)]
    total_elapsed_secs: Option<f64>,
    #[serde(default)]
    total_train_secs: Option<f64>,
    #[serde(default)]
    total_train_steps: Option<u64>,
    #[serde(default)]
    jobs: Vec<TrainerJobReceipt>,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
struct DevHoldGateReceipt {
    #[serde(default)]
    schema: Option<String>,
    #[serde(default)]
    pool_id: Option<String>,
    #[serde(default)]
    decision: Option<String>,
    #[serde(default)]
    proceed: Option<bool>,
    #[serde(default)]
    n_tasks: Option<u64>,
    #[serde(default)]
    b0_passed: Option<u64>,
    #[serde(default)]
    cand_passed: Option<u64>,
    #[serde(default)]
    net_gain: Option<i64>,
    #[serde(default)]
    hard_domain_cand_passed: Option<u64>,
    #[serde(default)]
    hard_domain_net_gain: Option<i64>,
    #[serde(default)]
    cand_trunc_rate: Option<f64>,
    #[serde(default)]
    b0_trunc_rate: Option<f64>,
    #[serde(default)]
    failure_reasons: Vec<String>,
    #[serde(default)]
    receipt_sha256: Option<String>,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
struct DevHoldPreflightVerdict {
    #[serde(default)]
    schema: Option<String>,
    #[serde(default)]
    decision: Option<String>,
    #[serde(default)]
    proceed: Option<bool>,
    #[serde(default)]
    net_gain: Option<i64>,
    #[serde(default)]
    hard_domain_cand_passed: Option<u64>,
    #[serde(default)]
    val_pool_burned: Option<bool>,
    #[serde(default)]
    failure_reasons: Vec<String>,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
struct WaveCustodySummary {
    #[serde(default)]
    schema: Option<String>,
    #[serde(default)]
    mode: Option<String>,
    #[serde(default)]
    wave: Option<u64>,
    #[serde(default)]
    fleet_custody: Option<String>,
    #[serde(default)]
    promoted: Option<bool>,
    #[serde(default)]
    held: Option<bool>,
    #[serde(default)]
    git_rev: Option<String>,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
struct ScoreboardComparator {
    #[serde(default)]
    comparator_passed: Option<u64>,
    #[serde(default)]
    comparator_rate: Option<f64>,
    #[serde(default)]
    wins: Option<u64>,
    #[serde(default)]
    losses: Option<u64>,
    #[serde(default)]
    net_gain: Option<i64>,
    #[serde(default)]
    mcnemar_p_onesided: Option<f64>,
    #[serde(default)]
    significant: Option<bool>,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
struct ScoreboardRetentionBlock {
    #[serde(default)]
    ok: Option<bool>,
    #[serde(default)]
    parent_passed: Option<u64>,
    #[serde(default)]
    candidate_passed: Option<u64>,
    #[serde(default)]
    paired_losses: Option<u64>,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
struct ScoreboardRetention {
    #[serde(default)]
    held_out_retention_24: Option<ScoreboardRetentionBlock>,
    #[serde(default)]
    v58_anchors_16: Option<ScoreboardRetentionBlock>,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
struct WaveScoreboardReceipt {
    #[serde(default)]
    schema: Option<String>,
    #[serde(default)]
    wave: Option<u64>,
    #[serde(default)]
    pool_id: Option<String>,
    #[serde(default)]
    pool_sha256: Option<String>,
    #[serde(default)]
    decision: Option<String>,
    #[serde(default)]
    verdict: Option<String>,
    #[serde(default)]
    promote: Option<bool>,
    #[serde(default)]
    n_tasks: Option<u64>,
    #[serde(default)]
    candidate_passed: Option<u64>,
    #[serde(default)]
    candidate_solve_rate: Option<f64>,
    #[serde(default)]
    neon_passed: Option<u64>,
    #[serde(default)]
    neon_solve_rate: Option<f64>,
    #[serde(default)]
    parity_ratio: Option<f64>,
    #[serde(default)]
    target_parity: Option<f64>,
    #[serde(default)]
    truncation_rate: Option<f64>,
    #[serde(default)]
    cand_trunc_rate: Option<f64>,
    #[serde(default)]
    failed_gates: Vec<String>,
    #[serde(default)]
    vs_parent: Option<ScoreboardComparator>,
    #[serde(default)]
    vs_placebo: Option<ScoreboardComparator>,
    #[serde(default)]
    retention: Option<ScoreboardRetention>,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
struct WaveLineageReceipt {
    #[serde(default)]
    schema: Option<String>,
    #[serde(default)]
    wave: Option<u64>,
    #[serde(default)]
    promoted_arm: Option<String>,
    #[serde(default)]
    parent_arm: Option<String>,
    #[serde(default)]
    pool_id: Option<String>,
    #[serde(default)]
    routed_specialists: Option<bool>,
    #[serde(default)]
    adapter_sha256: Option<String>,
    #[serde(default)]
    decision: Option<String>,
    #[serde(default)]
    git_rev: Option<String>,
}

/// Collection of strictly aggregate-only wave receipts loaded from one `wave_*` directory.
#[derive(Debug, Clone, Default)]
struct WaveAggregateReceipts {
    wave_dir_name: String,
    receipts_loaded: Vec<String>,
    g0_smoke: Option<G0SmokeReceipt>,
    dev_corpus: Option<DevCorpusReceipt>,
    trainer: Option<TrainerReceipt>,
    dev_hold_gate: Option<DevHoldGateReceipt>,
    dev_hold_preflight: Option<DevHoldPreflightVerdict>,
    custody: Option<WaveCustodySummary>,
    scoreboard: Option<WaveScoreboardReceipt>,
    lineage: Option<WaveLineageReceipt>,
}

impl WaveAggregateReceipts {
    #[must_use]
    fn wave_number(&self) -> Option<u64> {
        self.scoreboard
            .as_ref()
            .and_then(|s| s.wave)
            .or_else(|| self.custody.as_ref().and_then(|c| c.wave))
            .or_else(|| self.dev_corpus.as_ref().and_then(|d| d.wave))
            .or_else(|| self.lineage.as_ref().and_then(|l| l.wave))
    }

    #[must_use]
    fn is_rsi_claim_eligible(&self) -> Option<bool> {
        self.dev_corpus
            .as_ref()
            .and_then(|d| d.is_rsi_claim_eligible)
    }

    #[must_use]
    fn max_non_placebo_mean_kl(&self) -> Option<f64> {
        let trainer = self.trainer.as_ref()?;
        let mut max_kl: Option<f64> = None;
        for job in &trainer.jobs {
            if is_non_placebo_trained_job(job)
                && let Some(kl) = job.mean_kl
                && kl.is_finite()
            {
                max_kl = Some(match max_kl {
                    Some(prev) => prev.max(kl),
                    None => kl,
                });
            }
        }
        max_kl
    }

    #[must_use]
    fn triton_kernel_runtime_errors(&self) -> u64 {
        self.dev_corpus
            .as_ref()
            .and_then(|d| d.rejected_by_reason.get("E_KERNEL_RUNTIME_ERROR"))
            .copied()
            .unwrap_or(0)
    }

    #[must_use]
    fn effective_pool_id(&self) -> Option<String> {
        self.scoreboard
            .as_ref()
            .and_then(|s| s.pool_id.clone())
            .or_else(|| self.lineage.as_ref().and_then(|l| l.pool_id.clone()))
            .or_else(|| self.dev_hold_gate.as_ref().and_then(|g| g.pool_id.clone()))
    }
}

/// Summary returned by `pack-wave-run`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PackWaveRunSummary {
    pub schema: String,
    pub wave_name: String,
    pub target_rev: String,
    pub outcome: String,
    pub rsi_verdict: String,
    pub decision: String,
    pub promoted: bool,
    pub receipts_loaded: Vec<String>,
    pub bounds_violations: Vec<String>,
    pub files_written: Vec<String>,
    pub complete_marker_written: bool,
}

/// Structured payload emitted into `rsi_record_payload.json` for `mneme rsi record`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RsiRecordPayload {
    pub schema: String,
    pub target_id: String,
    pub kind: String,
    pub verdict: String,
    pub target_repo: String,
    pub target_rev: String,
    pub summary: String,
    pub metrics: BTreeMap<String, f64>,
    pub non_claims: Vec<String>,
}

/// Per-wave aggregate rollup entry inside `EmitAlbiSummary`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AlbiWaveSummary {
    pub wave_dir_name: String,
    pub wave: Option<u64>,
    pub outcome: String,
    pub rsi_verdict: String,
    pub decision: String,
    pub promoted: bool,
    pub pool_id: Option<String>,
    pub parity_ratio: Option<f64>,
    pub candidate_solve_rate: Option<f64>,
    pub neon_solve_rate: Option<f64>,
    pub vs_parent_net_gain: Option<i64>,
    pub mcnemar_p_onesided: Option<f64>,
    pub vs_placebo_net_gain: Option<i64>,
    pub vs_placebo_mcnemar_p_onesided: Option<f64>,
    pub dev_hold_decision: Option<String>,
    pub dev_hold_net_gain: Option<i64>,
    pub g0_smoke_wall_s: Option<f64>,
    pub max_non_placebo_mean_kl: Option<f64>,
    pub triton_kernel_runtime_errors: u64,
    pub fleet_custody: Option<String>,
    pub is_rsi_claim_eligible: Option<bool>,
    pub bounds_violations: Vec<String>,
    pub receipts_loaded: Vec<String>,
}

/// Ordered parity progression step across waves that produced a scoreboard.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParityProgressionEntry {
    pub wave_dir_name: String,
    pub wave: Option<u64>,
    pub pool_id: Option<String>,
    pub parity_ratio: f64,
    pub candidate_solve_rate: Option<f64>,
    pub neon_solve_rate: Option<f64>,
    pub delta_from_previous_parity_ratio: Option<f64>,
    pub promoted: bool,
}

/// Complete cross-wave summary and Albi observation facts artifact.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AlbiSummaryReport {
    pub schema: String,
    pub total_waves_discovered: usize,
    pub promoted_waves: Vec<String>,
    pub best_parity_wave: Option<String>,
    pub best_parity_ratio: Option<f64>,
    pub latest_parity_ratio: Option<f64>,
    pub parity_progression: Vec<ParityProgressionEntry>,
    pub bounds_violations_counts: BTreeMap<String, usize>,
    pub waves: Vec<AlbiWaveSummary>,
    pub albi_facts: Vec<String>,
}

// ---------------------------------------------------------------------------
// Pure Functional Core
// ---------------------------------------------------------------------------

#[must_use]
fn is_non_placebo_trained_job(job: &TrainerJobReceipt) -> bool {
    let is_placebo_flag = job.placebo_shuffled == Some(true);
    let is_placebo_name = job.adapter_name.to_ascii_lowercase().contains("placebo");
    let is_skipped = job.skipped == Some(true);
    !is_placebo_flag && !is_placebo_name && !is_skipped
}

#[must_use]
fn round_pct_2dp(numerator: usize, denominator: usize) -> f64 {
    if denominator == 0 {
        return 0.0;
    }
    let raw = (numerator as f64) * 100.0 / (denominator as f64);
    (raw * 100.0).round() / 100.0
}

/// Pure per-`(domain, archetype)` survival & wipeout analyzer.
pub fn compute_archetype_coverage(
    dev_tasks: &[PoolTaskMeta],
    survived_dev_task_ids: &BTreeSet<String>,
    total_sft_rows: usize,
    unmatched_sft_rows: usize,
    min_archetype_survival_pct: u32,
) -> Result<ArchetypeCoverageReport> {
    if min_archetype_survival_pct > 100 {
        bail!(
            "min_archetype_survival_pct must be in 0..=100, got {min_archetype_survival_pct}"
        );
    }

    let mut grouped: BTreeMap<(String, String), (usize, usize)> = BTreeMap::new();
    let mut unique_dev_ids: BTreeSet<&str> = BTreeSet::new();

    for task in dev_tasks {
        if !unique_dev_ids.insert(task.task_id.as_str()) {
            continue;
        }
        let key = (
            task.canonical_domain().to_owned(),
            task.canonical_family().to_owned(),
        );
        let entry = grouped.entry(key).or_insert((0, 0));
        entry.0 = entry.0.saturating_add(1);
        if survived_dev_task_ids.contains(&task.task_id) {
            entry.1 = entry.1.saturating_add(1);
        }
    }

    let mut survival_table = Vec::with_capacity(grouped.len());
    let mut wiped_out_archetypes = Vec::new();
    let mut under_threshold_archetypes = Vec::new();
    let min_pct_u128 = u128::from(min_archetype_survival_pct);

    for ((domain, archetype), (expected_count, survived_count)) in grouped {
        let wiped_out = survived_count == 0;
        let under_threshold = (survived_count as u128).saturating_mul(100)
            < (expected_count as u128).saturating_mul(min_pct_u128);
        let label = format!("{domain}/{archetype} {survived_count}/{expected_count}");
        if wiped_out {
            wiped_out_archetypes.push(label.clone());
        }
        if under_threshold {
            under_threshold_archetypes.push(label);
        }
        survival_table.push(ArchetypeSurvivalEntry {
            domain,
            archetype,
            expected_count,
            survived_count,
            survival_pct: round_pct_2dp(survived_count, expected_count),
            wiped_out,
            under_threshold,
        });
    }

    let wiped_out_count = wiped_out_archetypes.len();
    let under_threshold_count = under_threshold_archetypes.len();
    let passed = wiped_out_count == 0 && under_threshold_count == 0;

    Ok(ArchetypeCoverageReport {
        schema: ARCHETYPE_COVERAGE_SCHEMA.to_owned(),
        min_archetype_survival_pct,
        total_dev_tasks: unique_dev_ids.len(),
        total_unique_survived_dev_tasks: survived_dev_task_ids.len(),
        total_sft_rows,
        unmatched_sft_rows,
        total_archetypes: survival_table.len(),
        wiped_out_count,
        under_threshold_count,
        passed,
        wiped_out_archetypes,
        under_threshold_archetypes,
        survival_table,
    })
}

#[must_use]
fn non_empty_known_rev(opt: Option<&str>) -> Option<&str> {
    opt.map(str::trim)
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("unknown"))
}

#[must_use]
fn historical_wave_freeze_rev(wave_dir_name: &str) -> Option<&'static str> {
    match wave_dir_name {
        "wave_1c_routed" => Some("f4cdb46a"),
        "wave_1d_routed" => Some("d962398f"),
        "wave_2_routed" => Some("1f6a2040"),
        "wave_2b_routed" => Some("234ea934"),
        _ => None,
    }
}

/// Resolve the per-wave frozen git revision when `requested_rev` is `"auto"`, `"HEAD"`, or empty.
#[must_use]
fn resolve_wave_target_rev(receipts: &WaveAggregateReceipts, requested_rev: &str) -> String {
    let trimmed = requested_rev.trim();
    let needs_auto = trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("auto")
        || trimmed.eq_ignore_ascii_case("HEAD");
    if !needs_auto {
        return trimmed.to_owned();
    }
    if let Some(rev) =
        non_empty_known_rev(receipts.custody.as_ref().and_then(|c| c.git_rev.as_deref()))
    {
        return rev.to_owned();
    }
    if let Some(rev) =
        non_empty_known_rev(receipts.g0_smoke.as_ref().and_then(|g| g.git_rev.as_deref()))
    {
        return rev.to_owned();
    }
    if let Some(rev) =
        non_empty_known_rev(receipts.lineage.as_ref().and_then(|l| l.git_rev.as_deref()))
    {
        return rev.to_owned();
    }
    if let Some(rev) = historical_wave_freeze_rev(&receipts.wave_dir_name) {
        return rev.to_owned();
    }
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
        "unknown".to_owned()
    } else {
        trimmed.to_owned()
    }
}

/// Pure quantitative hygiene bounds evaluator across aggregate wave receipts.
fn evaluate_wave_bounds(receipts: &WaveAggregateReceipts) -> Vec<BoundsViolationDetail> {
    let mut violations = Vec::new();

    if let Some(g0) = receipts.g0_smoke.as_ref() {
        if let Some(wall_s) = g0.wall_s
            && wall_s.is_finite()
            && wall_s > MAX_G0_SMOKE_WALL_S
        {
            violations.push(BoundsViolationDetail {
                code: BoundsViolationCode::G0SmokeOver90s.as_str().to_owned(),
                observed: wall_s,
                threshold: MAX_G0_SMOKE_WALL_S,
                detail: format!(
                    "g0_smoke.wall_s={wall_s:.3}s exceeds {MAX_G0_SMOKE_WALL_S:.1}s ceiling"
                ),
            });
        }

        let passed_false = g0.passed == Some(false);
        let trunc_over = g0
            .truncation_rate
            .filter(|v| v.is_finite() && *v > MAX_TRUNC_RATE);
        match (passed_false, trunc_over) {
            (true, Some(tr)) => violations.push(BoundsViolationDetail {
                code: BoundsViolationCode::G0SmokeFailed.as_str().to_owned(),
                observed: tr,
                threshold: MAX_TRUNC_RATE,
                detail: format!(
                    "g0_smoke.passed=false and g0_smoke.truncation_rate={tr:.4} exceeds {MAX_TRUNC_RATE:.2}"
                ),
            }),
            (true, None) => violations.push(BoundsViolationDetail {
                code: BoundsViolationCode::G0SmokeFailed.as_str().to_owned(),
                observed: 0.0,
                threshold: 1.0,
                detail: "g0_smoke.passed=false".to_owned(),
            }),
            (false, Some(tr)) => violations.push(BoundsViolationDetail {
                code: BoundsViolationCode::G0SmokeFailed.as_str().to_owned(),
                observed: tr,
                threshold: MAX_TRUNC_RATE,
                detail: format!(
                    "g0_smoke.truncation_rate={tr:.4} exceeds {MAX_TRUNC_RATE:.2} (5% cap)"
                ),
            }),
            (false, None) => {}
        }
    }

    if let Some(trainer) = receipts.trainer.as_ref() {
        let mut offending_jobs: Vec<String> = Vec::new();
        let mut worst_kl: f64 = 0.0;
        for job in &trainer.jobs {
            if is_non_placebo_trained_job(job)
                && let Some(kl) = job.mean_kl
                && kl.is_finite()
                && kl > MAX_NON_PLACEBO_MEAN_KL
            {
                if kl > worst_kl {
                    worst_kl = kl;
                }
                let name = if job.adapter_name.trim().is_empty() {
                    "unnamed_adapter"
                } else {
                    job.adapter_name.as_str()
                };
                offending_jobs.push(format!("{name}={kl:.4}"));
            }
        }
        if !offending_jobs.is_empty() {
            violations.push(BoundsViolationDetail {
                code: BoundsViolationCode::MeanKlOver0p5.as_str().to_owned(),
                observed: worst_kl,
                threshold: MAX_NON_PLACEBO_MEAN_KL,
                detail: format!(
                    "non-placebo mean_kl exceeded {MAX_NON_PLACEBO_MEAN_KL:.2}: {}",
                    offending_jobs.join(", ")
                ),
            });
        }

        if let Some(elapsed) = trainer.total_elapsed_secs
            && elapsed.is_finite()
            && elapsed > MAX_TRAINER_ELAPSED_S
        {
            violations.push(BoundsViolationDetail {
                code: BoundsViolationCode::TrainerOver6000s.as_str().to_owned(),
                observed: elapsed,
                threshold: MAX_TRAINER_ELAPSED_S,
                detail: format!(
                    "trainer.total_elapsed_secs={elapsed:.3}s exceeds {MAX_TRAINER_ELAPSED_S:.1}s ceiling"
                ),
            });
        }
    }

    let g0_wall_s = receipts
        .g0_smoke
        .as_ref()
        .and_then(|g| g.wall_s)
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(0.0);
    let trainer_elapsed_s = receipts
        .trainer
        .as_ref()
        .and_then(|t| t.total_elapsed_secs)
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(0.0);
    let dev_cap_total_s = g0_wall_s + trainer_elapsed_s;
    if dev_cap_total_s.is_finite() && dev_cap_total_s > MAX_DEV_CAP_S {
        violations.push(BoundsViolationDetail {
            code: BoundsViolationCode::DevCapOver7200s.as_str().to_owned(),
            observed: dev_cap_total_s,
            threshold: MAX_DEV_CAP_S,
            detail: format!(
                "g0_smoke.wall_s({g0_wall_s:.3}s) + trainer.total_elapsed_secs({trainer_elapsed_s:.3}s) = {dev_cap_total_s:.3}s exceeds {MAX_DEV_CAP_S:.1}s DEV cap"
            ),
        });
    }

    let scoreboard_trunc = receipts
        .scoreboard
        .as_ref()
        .and_then(|s| s.cand_trunc_rate.or(s.truncation_rate))
        .filter(|v| v.is_finite());
    let dev_hold_trunc = receipts
        .dev_hold_gate
        .as_ref()
        .and_then(|g| g.cand_trunc_rate)
        .filter(|v| v.is_finite());
    let max_trunc = match (scoreboard_trunc, dev_hold_trunc) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    };
    if let Some(trunc) = max_trunc
        && trunc > MAX_TRUNC_RATE
    {
        violations.push(BoundsViolationDetail {
            code: BoundsViolationCode::TruncOver5Pct.as_str().to_owned(),
            observed: trunc,
            threshold: MAX_TRUNC_RATE,
            detail: format!(
                "cand_trunc_rate={trunc:.4} exceeds {MAX_TRUNC_RATE:.2} (5% cap)"
            ),
        });
    }

    if let Some(b0_trunc) = receipts
        .dev_hold_gate
        .as_ref()
        .and_then(|g| g.b0_trunc_rate)
        .filter(|v| v.is_finite() && *v > MAX_TRUNC_RATE)
    {
        violations.push(BoundsViolationDetail {
            code: BoundsViolationCode::DevHoldB0TruncOver5Pct
                .as_str()
                .to_owned(),
            observed: b0_trunc,
            threshold: MAX_TRUNC_RATE,
            detail: format!(
                "dev_hold.b0_trunc_rate={b0_trunc:.4} exceeds {MAX_TRUNC_RATE:.2} (5% cap)"
            ),
        });
    }

    if let Some(custody) = receipts.custody.as_ref() {
        let state = custody
            .fleet_custody
            .as_deref()
            .map(str::trim)
            .unwrap_or("missing");
        if state != "restored" {
            violations.push(BoundsViolationDetail {
                code: BoundsViolationCode::CustodyNotRestored.as_str().to_owned(),
                observed: 0.0,
                threshold: 1.0,
                detail: format!("fleet_custody={state:?} (expected \"restored\")"),
            });
        }
    }

    let triton_rejects = receipts.triton_kernel_runtime_errors();
    if triton_rejects >= MIN_TRITON_REJECTS_FOR_BOUND {
        violations.push(BoundsViolationDetail {
            code: BoundsViolationCode::TritonRejectsHigh.as_str().to_owned(),
            observed: triton_rejects as f64,
            threshold: MIN_TRITON_REJECTS_FOR_BOUND as f64,
            detail: format!(
                "rejected_by_reason.E_KERNEL_RUNTIME_ERROR={triton_rejects} >= {MIN_TRITON_REJECTS_FOR_BOUND}"
            ),
        });
    }

    violations
}

#[must_use]
fn contains_falsification_marker(s: &str) -> bool {
    let upper = s.to_ascii_uppercase();
    upper.contains("E_ANCHOR_REGRESSION")
        || upper.contains("ANCHOR_REGRESSION")
        || upper.contains("E_RETENTION_REGRESSION")
        || upper.contains("RETENTION_REGRESSION")
        || upper.contains("E_TRUNCATION_CAP_EXCEEDED")
        || upper.contains("TRUNCATION_CAP_EXCEEDED")
        || upper.contains("E_VOID_RULE_SOLVABLE")
        || upper.contains("VOID_RULE_SOLVABLE")
}

#[must_use]
fn has_falsification_gate_failure(receipts: &WaveAggregateReceipts) -> bool {
    if let Some(sb) = receipts.scoreboard.as_ref() {
        if sb
            .failed_gates
            .iter()
            .any(|g| contains_falsification_marker(g))
        {
            return true;
        }
        if sb
            .decision
            .as_deref()
            .is_some_and(contains_falsification_marker)
            || sb
                .verdict
                .as_deref()
                .is_some_and(contains_falsification_marker)
        {
            return true;
        }
        if let Some(ret) = sb.retention.as_ref()
            && (ret
                .held_out_retention_24
                .as_ref()
                .is_some_and(|b| b.ok == Some(false))
                || ret
                    .v58_anchors_16
                    .as_ref()
                    .is_some_and(|b| b.ok == Some(false)))
        {
            return true;
        }
    }
    if let Some(dh) = receipts.dev_hold_gate.as_ref()
        && (dh
            .failure_reasons
            .iter()
            .any(|r| contains_falsification_marker(r))
            || dh
                .decision
                .as_deref()
                .is_some_and(contains_falsification_marker))
    {
        return true;
    }
    if let Some(pf) = receipts.dev_hold_preflight.as_ref()
        && (pf
            .failure_reasons
            .iter()
            .any(|r| contains_falsification_marker(r))
            || pf
                .decision
                .as_deref()
                .is_some_and(contains_falsification_marker))
    {
        return true;
    }
    if let Some(lin) = receipts.lineage.as_ref()
        && lin
            .decision
            .as_deref()
            .is_some_and(contains_falsification_marker)
    {
        return true;
    }
    false
}

/// Classify wave receipts into `mneme.lab-run.v1` outcome, `mneme rsi record` verdict,
/// canonical decision label, and promoted boolean.
#[must_use]
fn classify_wave_outcome(
    receipts: &WaveAggregateReceipts,
    violations: &[BoundsViolationDetail],
) -> (LabRunOutcome, RsiRecordVerdict, String, bool) {
    let scoreboard_promoted = receipts.scoreboard.as_ref().is_some_and(|s| {
        s.promote == Some(true)
            || s.decision
                .as_deref()
                .is_some_and(|d| d.eq_ignore_ascii_case("PROMOTE"))
    });
    let custody_failed = violations
        .iter()
        .any(|v| v.code == BoundsViolationCode::CustodyNotRestored.as_str());
    let g0_smoke_failed = violations
        .iter()
        .any(|v| v.code == BoundsViolationCode::G0SmokeFailed.as_str());
    let falsification_gate_tripped = has_falsification_gate_failure(receipts);

    let decision = receipts
        .scoreboard
        .as_ref()
        .and_then(|s| s.decision.clone().or_else(|| s.verdict.clone()))
        .or_else(|| {
            receipts
                .dev_hold_preflight
                .as_ref()
                .and_then(|p| p.decision.clone())
        })
        .or_else(|| {
            receipts
                .dev_hold_gate
                .as_ref()
                .and_then(|g| g.decision.clone())
        })
        .or_else(|| {
            receipts
                .lineage
                .as_ref()
                .and_then(|l| l.decision.clone())
        })
        .unwrap_or_else(|| {
            if scoreboard_promoted {
                "PROMOTE".to_owned()
            } else {
                "UNKNOWN".to_owned()
            }
        });

    let outcome = if falsification_gate_tripped || custody_failed || g0_smoke_failed {
        LabRunOutcome::Falsified
    } else if scoreboard_promoted {
        LabRunOutcome::Verified
    } else {
        LabRunOutcome::Inconclusive
    };

    let promoted = scoreboard_promoted && outcome == LabRunOutcome::Verified;
    let rsi_verdict = if promoted {
        RsiRecordVerdict::Pass
    } else {
        RsiRecordVerdict::Fail
    };

    (outcome, rsi_verdict, decision, promoted)
}

#[must_use]
fn build_non_claims(receipts: &WaveAggregateReceipts) -> Vec<String> {
    let mut non_claims = Vec::new();
    let is_teacher_bootstrap = receipts.is_rsi_claim_eligible() == Some(false)
        || (receipts.is_rsi_claim_eligible().is_none()
            && receipts
                .dev_corpus
                .as_ref()
                .and_then(|d| d.regime.as_deref())
                == Some("teacher_bootstrap_distillation"));
    if is_teacher_bootstrap {
        non_claims.push("teacher_bootstrap_distillation_not_zero_teacher_rsi".to_owned());
    }
    non_claims.push("lockbox_arena_untouched".to_owned());
    non_claims.push("production_bundle_untouched".to_owned());
    non_claims
}

#[must_use]
fn build_rsi_record_metrics(
    receipts: &WaveAggregateReceipts,
    violations: &[BoundsViolationDetail],
) -> BTreeMap<String, f64> {
    let mut metrics = BTreeMap::new();
    if let Some(sb) = receipts.scoreboard.as_ref() {
        if let Some(v) = sb.parity_ratio {
            metrics.insert("parity_ratio".to_owned(), v);
        }
        if let Some(v) = sb.candidate_solve_rate {
            metrics.insert("candidate_solve_rate".to_owned(), v);
        }
        if let Some(v) = sb.neon_solve_rate {
            metrics.insert("neon_solve_rate".to_owned(), v);
        }
        if let Some(vp) = sb.vs_parent.as_ref() {
            if let Some(ng) = vp.net_gain {
                metrics.insert("vs_parent_net_gain".to_owned(), ng as f64);
            }
            if let Some(p) = vp.mcnemar_p_onesided
                && p.is_finite()
            {
                metrics.insert("vs_parent_mcnemar_p_onesided".to_owned(), p);
            }
        }
        if let Some(vpl) = sb.vs_placebo.as_ref() {
            if let Some(ng) = vpl.net_gain {
                metrics.insert("vs_placebo_net_gain".to_owned(), ng as f64);
            }
            if let Some(p) = vpl.mcnemar_p_onesided
                && p.is_finite()
            {
                metrics.insert("vs_placebo_mcnemar_p_onesided".to_owned(), p);
            }
        }
    }
    if let Some(dh) = receipts.dev_hold_gate.as_ref() {
        if let Some(ng) = dh.net_gain {
            metrics.insert("dev_hold_net_gain".to_owned(), ng as f64);
        }
        if let Some(tr) = dh.cand_trunc_rate {
            metrics.insert("dev_hold_cand_trunc_rate".to_owned(), tr);
        }
    }
    if let Some(wall_s) = receipts.g0_smoke.as_ref().and_then(|g| g.wall_s) {
        metrics.insert("g0_smoke_wall_s".to_owned(), wall_s);
    }
    if let Some(max_kl) = receipts.max_non_placebo_mean_kl() {
        metrics.insert("max_non_placebo_mean_kl".to_owned(), max_kl);
    }
    metrics.insert(
        "triton_kernel_runtime_errors".to_owned(),
        receipts.triton_kernel_runtime_errors() as f64,
    );
    metrics.insert("bounds_violation_count".to_owned(), violations.len() as f64);
    metrics
}

#[must_use]
fn prolog_atom(raw: &str) -> String {
    let mut escaped = String::with_capacity(raw.len().saturating_add(2));
    escaped.push('\'');
    for ch in raw.chars() {
        match ch {
            '\'' => escaped.push_str("\\'"),
            '\\' => escaped.push_str("\\\\"),
            '\n' => escaped.push_str("\\n"),
            '\r' => escaped.push_str("\\r"),
            other => escaped.push(other),
        }
    }
    escaped.push('\'');
    escaped
}

#[must_use]
fn build_albi_facts(
    waves: &[AlbiWaveSummary],
    parity_progression: &[ParityProgressionEntry],
) -> Vec<String> {
    let mut facts = Vec::new();
    for w in waves {
        let wave_atom = prolog_atom(&w.wave_dir_name);
        let wave_num = w.wave.map_or_else(|| "none".to_owned(), |n| n.to_string());
        facts.push(format!(
            "wave_observed({wave_atom}, {wave_num}, {}, {}).",
            prolog_atom(&w.outcome),
            prolog_atom(&w.decision)
        ));
        if w.promoted {
            facts.push(format!("wave_promoted({wave_atom})."));
        }
        if let Some(parity) = w.parity_ratio {
            let pool_atom = prolog_atom(w.pool_id.as_deref().unwrap_or("unknown"));
            facts.push(format!(
                "wave_parity({wave_atom}, {pool_atom}, {parity:.6})."
            ));
        }
        if let Some(ref dh_dec) = w.dev_hold_decision {
            let ng = w.dev_hold_net_gain.unwrap_or(0);
            facts.push(format!(
                "wave_dev_hold({wave_atom}, {}, {ng}).",
                prolog_atom(dh_dec)
            ));
        }
        if let Some(wall_s) = w.g0_smoke_wall_s {
            facts.push(format!("wave_smoke_wall_s({wave_atom}, {wall_s:.3})."));
        }
        if let Some(max_kl) = w.max_non_placebo_mean_kl {
            facts.push(format!("wave_max_mean_kl({wave_atom}, {max_kl:.6})."));
        }
        if let Some(ref custody) = w.fleet_custody {
            facts.push(format!(
                "wave_custody({wave_atom}, {}).",
                prolog_atom(custody)
            ));
        }
        if let Some(eligible) = w.is_rsi_claim_eligible {
            facts.push(format!("wave_rsi_claim_eligible({wave_atom}, {eligible})."));
        }
        for code in &w.bounds_violations {
            facts.push(format!(
                "wave_bounds_violation({wave_atom}, {}).",
                prolog_atom(code)
            ));
        }
    }

    for pair in parity_progression.windows(2) {
        let prev = &pair[0];
        let curr = &pair[1];
        let delta = curr.parity_ratio - prev.parity_ratio;
        facts.push(format!(
            "parity_step({}, {}, {delta:.6}).",
            prolog_atom(&prev.wave_dir_name),
            prolog_atom(&curr.wave_dir_name)
        ));
    }

    facts
}

#[must_use]
fn render_wave_summary_markdown(
    receipts: &WaveAggregateReceipts,
    target_rev: &str,
    outcome: LabRunOutcome,
    rsi_verdict: RsiRecordVerdict,
    decision: &str,
    violations: &[BoundsViolationDetail],
    non_claims: &[String],
) -> String {
    let mut md = String::new();
    let _ = writeln!(md, "# Wave Run Summary: `{}`", receipts.wave_dir_name);
    let _ = writeln!(md);
    let _ = writeln!(md, "- **Schema**: `{MNEME_LAB_RUN_SCHEMA}`");
    let _ = writeln!(md, "- **Target Rev**: `{target_rev}`");
    let _ = writeln!(md, "- **Outcome**: `{}`", outcome.as_str());
    let _ = writeln!(md, "- **Decision**: `{decision}`");
    let _ = writeln!(md, "- **RSI Record Verdict**: `{}`", rsi_verdict.as_str());
    if let Some(wave_num) = receipts.wave_number() {
        let _ = writeln!(md, "- **Wave**: `{wave_num}`");
    }
    if let Some(pool_id) = receipts.effective_pool_id() {
        let _ = writeln!(md, "- **Pool**: `{pool_id}`");
    }
    if let Some(sb) = receipts.scoreboard.as_ref()
        && let Some(parity) = sb.parity_ratio
    {
        let _ = writeln!(
            md,
            "- **Parity Ratio**: `{parity:.4}` (candidate={:?}/{:?}, neon={:?}/{:?})",
            sb.candidate_passed, sb.n_tasks, sb.neon_passed, sb.n_tasks
        );
    }
    if let Some(dh) = receipts.dev_hold_gate.as_ref() {
        let _ = writeln!(
            md,
            "- **DEV_HOLD Gate**: decision=`{}`, net_gain=`{:?}`, cand_trunc_rate=`{:?}`",
            dh.decision.as_deref().unwrap_or("unknown"),
            dh.net_gain,
            dh.cand_trunc_rate
        );
    }
    if let Some(wall_s) = receipts.g0_smoke.as_ref().and_then(|g| g.wall_s) {
        let _ = writeln!(md, "- **G0 Smoke Wall Time**: `{wall_s:.3}s`");
    }
    if let Some(max_kl) = receipts.max_non_placebo_mean_kl() {
        let _ = writeln!(md, "- **Max Non-Placebo Mean KL**: `{max_kl:.4}`");
    }
    if let Some(custody) = receipts
        .custody
        .as_ref()
        .and_then(|c| c.fleet_custody.as_deref())
    {
        let _ = writeln!(md, "- **Fleet Custody**: `{custody}`");
    }
    let _ = writeln!(md);
    let _ = writeln!(md, "## Quantitative Hygiene Bounds");
    if violations.is_empty() {
        let _ = writeln!(md, "- None triggered.");
    } else {
        for v in violations {
            let _ = writeln!(md, "- `{}`: {}", v.code, v.detail);
        }
    }
    let _ = writeln!(md);
    let _ = writeln!(md, "## Non-Claims");
    for nc in non_claims {
        let _ = writeln!(md, "- `{nc}`");
    }
    let _ = writeln!(md);
    let _ = writeln!(md, "## Aggregate Receipts Loaded");
    for rel in &receipts.receipts_loaded {
        let _ = writeln!(md, "- `{rel}`");
    }
    md
}

// ---------------------------------------------------------------------------
// Imperative Shell: Bounded File & Directory I/O
// ---------------------------------------------------------------------------

fn read_bounded_string(path: &Path, max_bytes: u64) -> Result<String> {
    let meta = fs::metadata(path)
        .with_context(|| format!("failed to stat {}", path.display()))?;
    if !meta.is_file() {
        bail!("expected regular file at {}", path.display());
    }
    if meta.len() > max_bytes {
        bail!(
            "file {} exceeds bounded size cap ({} > {} bytes)",
            path.display(),
            meta.len(),
            max_bytes
        );
    }
    fs::read_to_string(path).with_context(|| format!("failed to read {}", path.display()))
}

fn read_pool_metadata_jsonl(path: &Path) -> Result<Vec<PoolTaskMeta>> {
    let raw = read_bounded_string(path, MAX_JSONL_BYTES)?;
    let mut tasks = Vec::new();
    for (idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if tasks.len() >= MAX_JSONL_RECORDS {
            bail!(
                "pool file {} exceeds MAX_JSONL_RECORDS ({MAX_JSONL_RECORDS})",
                path.display()
            );
        }
        let meta: PoolTaskMeta = serde_json::from_str(trimmed).with_context(|| {
            format!(
                "failed to parse metadata JSONL row {} in {}",
                idx + 1,
                path.display()
            )
        })?;
        if meta.task_id.trim().is_empty() {
            bail!(
                "missing non-empty task_id at row {} in {}",
                idx + 1,
                path.display()
            );
        }
        tasks.push(meta);
    }
    Ok(tasks)
}

fn write_jsonl_lines<T: Serialize>(path: &Path, rows: &[T]) -> Result<()> {
    let mut buf = String::new();
    for row in rows {
        let line = serde_json::to_string(row)
            .with_context(|| format!("failed to serialize JSONL row for {}", path.display()))?;
        buf.push_str(&line);
        buf.push('\n');
    }
    fs::write(path, buf).with_context(|| format!("failed to write {}", path.display()))
}

fn write_pretty_json<T: Serialize>(path: &Path, value: &T) -> Result<()> {
    let mut body = serde_json::to_string_pretty(value)
        .with_context(|| format!("failed to serialize JSON for {}", path.display()))?;
    body.push('\n');
    fs::write(path, body).with_context(|| format!("failed to write {}", path.display()))
}

fn discover_non_placebo_sft_files(sft_dir: &Path) -> Result<Vec<PathBuf>> {
    if !sft_dir.is_dir() {
        bail!("--sft-dir is not a directory: {}", sft_dir.display());
    }
    let mut found = Vec::new();
    let entries = fs::read_dir(sft_dir)
        .with_context(|| format!("failed to read sft_dir {}", sft_dir.display()))?;
    for (count, entry_res) in entries.enumerate() {
        if count >= MAX_DIR_ENTRIES {
            bail!(
                "directory {} exceeded MAX_DIR_ENTRIES ({MAX_DIR_ENTRIES})",
                sft_dir.display()
            );
        }
        let entry = entry_res
            .with_context(|| format!("failed to read dir entry in {}", sft_dir.display()))?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let lower = name.to_ascii_lowercase();
        if name.starts_with("sft_") && name.ends_with(".jsonl") && !lower.contains("placebo") {
            found.push(path);
        }
    }
    found.sort();
    if found.is_empty() {
        bail!(
            "no non-placebo sft_*.jsonl files found in {}",
            sft_dir.display()
        );
    }
    Ok(found)
}

fn map_pool_to_lineage_rows(
    tasks: &[PoolTaskMeta],
    split_tag: &str,
    include_family: bool,
) -> Vec<DataLabLineageRow> {
    tasks
        .iter()
        .map(|t| {
            let domain = t.canonical_domain().to_owned();
            DataLabLineageRow {
                id: t.task_id.clone(),
                task_id: t.task_id.clone(),
                family: include_family.then(|| t.canonical_family().to_owned()),
                scope: format!("{split_tag}:{domain}"),
                domain,
                provenance: None,
                teacher_calls: Some(0),
                bootstrap_teacher_calls: None,
                normalized_parent: t.normalized_prompt_sha256.clone(),
            }
        })
        .collect()
}

/// Execute `rsi-tools lab-bridge export-data-lab`.
pub fn execute_export_data_lab(cfg: ExportDataLabConfig) -> Result<DataLabExportSummary> {
    if cfg.min_archetype_survival_pct > 100 {
        bail!(
            "min_archetype_survival_pct must be in 0..=100, got {}",
            cfg.min_archetype_survival_pct
        );
    }
    if cfg.dev_pools.is_empty() {
        bail!("at least one --dev-pool manifest must be supplied");
    }

    let mut dev_tasks: Vec<PoolTaskMeta> = Vec::new();
    let mut seen_dev_ids: BTreeSet<String> = BTreeSet::new();
    for dev_pool_path in &cfg.dev_pools {
        let pool_tasks = read_pool_metadata_jsonl(dev_pool_path)?;
        for task in pool_tasks {
            if seen_dev_ids.insert(task.task_id.clone()) {
                if dev_tasks.len() >= MAX_JSONL_RECORDS {
                    bail!(
                        "merged --dev-pool manifests exceeded MAX_JSONL_RECORDS ({MAX_JSONL_RECORDS})"
                    );
                }
                dev_tasks.push(task);
            }
        }
    }
    if dev_tasks.is_empty() {
        bail!(
            "--dev-pool manifests contained zero tasks across {} file(s)",
            cfg.dev_pools.len()
        );
    }
    let dev_by_id: BTreeMap<String, &PoolTaskMeta> = dev_tasks
        .iter()
        .map(|t| (t.task_id.clone(), t))
        .collect();

    let sft_files = discover_non_placebo_sft_files(&cfg.sft_dir)?;

    const MAX_UNMATCHED_SAMPLES: usize = 8;
    let mut sft_files_scanned = Vec::with_capacity(sft_files.len());
    let mut gen_train_rows: Vec<DataLabLineageRow> = Vec::new();
    let mut nssa_rows: Vec<NobleSftLintRow> = Vec::new();
    let mut has_nssa_file = false;
    let mut survived_dev_task_ids: BTreeSet<String> = BTreeSet::new();
    let mut unmatched_sft_rows: usize = 0;
    let mut unmatched_samples: Vec<String> = Vec::new();

    for sft_path in &sft_files {
        let filename = sft_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("sft.jsonl")
            .to_owned();
        let is_nssa = filename.to_ascii_lowercase().contains("nssa");
        if is_nssa {
            has_nssa_file = true;
        }
        sft_files_scanned.push(filename);

        let raw = read_bounded_string(sft_path, MAX_JSONL_BYTES)?;
        for (idx, line) in raw.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if gen_train_rows.len() >= MAX_JSONL_RECORDS {
                bail!(
                    "SFT corpus exceeded MAX_JSONL_RECORDS ({MAX_JSONL_RECORDS}) while reading {}",
                    sft_path.display()
                );
            }
            let row: SftRowInput = serde_json::from_str(trimmed).with_context(|| {
                format!(
                    "failed to parse SFT row {} in {}",
                    idx + 1,
                    sft_path.display()
                )
            })?;
            if row.task_id.trim().is_empty() {
                bail!(
                    "missing task_id at SFT row {} in {}",
                    idx + 1,
                    sft_path.display()
                );
            }

            let provenance = {
                let s = row.source.trim();
                if s.is_empty() {
                    "verified_sft".to_owned()
                } else {
                    s.to_owned()
                }
            };

            let (family, scope, normalized_parent) = if let Some(meta) = dev_by_id.get(&row.task_id)
            {
                if meta.normalized_prompt_sha256.trim().is_empty() {
                    bail!(
                        "E_EMPTY_NORMALIZED_PARENT: matched DEV task '{}' has empty normalized_prompt_sha256",
                        row.task_id
                    );
                }
                survived_dev_task_ids.insert(row.task_id.clone());
                (
                    meta.canonical_family().to_owned(),
                    meta.canonical_domain().to_owned(),
                    meta.normalized_prompt_sha256.clone(),
                )
            } else {
                unmatched_sft_rows = unmatched_sft_rows.saturating_add(1);
                if unmatched_samples.len() < MAX_UNMATCHED_SAMPLES {
                    unmatched_samples.push(row.task_id.clone());
                }
                continue;
            };

            let (teacher_calls, bootstrap_teacher_calls) = if row.teacher_calls == 0 {
                (Some(0), None)
            } else {
                (None, Some(row.teacher_calls))
            };
            gen_train_rows.push(DataLabLineageRow {
                id: row.task_id.clone(),
                task_id: row.task_id.clone(),
                family: Some(family),
                domain: scope.clone(),
                scope: format!("gen_train:{scope}"),
                provenance: Some(provenance),
                teacher_calls,
                bootstrap_teacher_calls,
                normalized_parent,
            });

            if is_nssa {
                let rejected = row.rejected.or(row.orpo_rejected);
                nssa_rows.push(NobleSftLintRow {
                    id: row.task_id.clone(),
                    task_id: row.task_id,
                    domain: scope,
                    completion: row.completion.unwrap_or_default(),
                    rejected,
                });
            }
        }
    }

    if unmatched_sft_rows > 0 {
        bail!(
            "E_UNMATCHED_SFT_ROWS: {unmatched_sft_rows} SFT row(s) had task_id absent from all {} supplied --dev-pool manifest(s) (samples: [{}]); pass every contributing --dev-pool manifest",
            cfg.dev_pools.len(),
            unmatched_samples.join(", ")
        );
    }

    fs::create_dir_all(&cfg.out_dir)
        .with_context(|| format!("failed to create out_dir {}", cfg.out_dir.display()))?;

    write_jsonl_lines(&cfg.out_dir.join("gen_train.jsonl"), &gen_train_rows)?;

    let dev_hold_rows = if let Some(ref path) = cfg.dev_hold {
        let tasks = read_pool_metadata_jsonl(path)?;
        let rows = map_pool_to_lineage_rows(&tasks, "dev_hold", true);
        write_jsonl_lines(&cfg.out_dir.join("dev_hold.jsonl"), &rows)?;
        Some(rows.len())
    } else {
        None
    };

    let val_eval_rows = if let Some(ref path) = cfg.val_pool {
        // AGENTS.md §3: strictly metadata-only read (`PoolTaskMeta`), never trajectories/responses.
        let tasks = read_pool_metadata_jsonl(path)?;
        let rows = map_pool_to_lineage_rows(&tasks, "val_eval", true);
        write_jsonl_lines(&cfg.out_dir.join("val_eval.jsonl"), &rows)?;
        Some(rows.len())
    } else {
        None
    };

    let lockbox_rows = if let Some(ref path) = cfg.lockbox_pool {
        // AGENTS.md §3: strictly metadata-only read (`PoolTaskMeta`), never trajectories/responses.
        // Omit `family` on lockbox rows because `data-lab audit-multigen-lineage` enforces
        // unconditional LockboxFamily disjointness while parametric LOCKBOX_ARENA shares
        // archetypes across splits and verifies 0% exact id/normalized_parent/content overlap.
        let tasks = read_pool_metadata_jsonl(path)?;
        let rows = map_pool_to_lineage_rows(&tasks, "lockbox", false);
        write_jsonl_lines(&cfg.out_dir.join("lockbox.jsonl"), &rows)?;
        Some(rows.len())
    } else {
        None
    };

    let nssa_sft_rows = if has_nssa_file {
        write_jsonl_lines(&cfg.out_dir.join("nssa_sft.jsonl"), &nssa_rows)?;
        Some(nssa_rows.len())
    } else {
        None
    };

    let coverage = compute_archetype_coverage(
        &dev_tasks,
        &survived_dev_task_ids,
        gen_train_rows.len(),
        unmatched_sft_rows,
        cfg.min_archetype_survival_pct,
    )?;

    write_pretty_json(&cfg.out_dir.join("archetype_coverage_report.json"), &coverage)?;

    if cfg.fail_on_wipeout
        && (!coverage.wiped_out_archetypes.is_empty()
            || !coverage.under_threshold_archetypes.is_empty())
    {
        bail!(
            "E_ARCHETYPE_WIPEOUT: wiped_out=[{}], under_threshold(<{}%)=[{}]",
            coverage.wiped_out_archetypes.join(", "),
            cfg.min_archetype_survival_pct,
            coverage.under_threshold_archetypes.join(", ")
        );
    }

    Ok(DataLabExportSummary {
        schema: DATA_LAB_EXPORT_SCHEMA.to_owned(),
        ok: true,
        sft_files_scanned,
        gen_train_rows: gen_train_rows.len(),
        dev_hold_rows,
        val_eval_rows,
        lockbox_rows,
        nssa_sft_rows,
        coverage,
    })
}

// ---------------------------------------------------------------------------
// Imperative Shell: Aggregate-Only Wave Receipt Discovery & Loading
// ---------------------------------------------------------------------------

fn find_matching_files_sorted(
    dir: &Path,
    prefix: &str,
    suffix: &str,
) -> Result<Vec<PathBuf>> {
    if !dir.is_dir() {
        return Ok(Vec::new());
    }
    let mut matches = Vec::new();
    let entries = fs::read_dir(dir)
        .with_context(|| format!("failed to list directory {}", dir.display()))?;
    for (count, entry_res) in entries.enumerate() {
        if count >= MAX_DIR_ENTRIES {
            bail!(
                "directory {} exceeded MAX_DIR_ENTRIES ({MAX_DIR_ENTRIES})",
                dir.display()
            );
        }
        let entry =
            entry_res.with_context(|| format!("failed to read dir entry in {}", dir.display()))?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if name.starts_with(prefix) && name.ends_with(suffix) {
            matches.push(path);
        }
    }
    matches.sort();
    Ok(matches)
}

fn find_corpus_dirs_sorted(wave_dir: &Path) -> Result<Vec<PathBuf>> {
    let mut dirs = Vec::new();
    let entries = fs::read_dir(wave_dir)
        .with_context(|| format!("failed to list wave_dir {}", wave_dir.display()))?;
    for (count, entry_res) in entries.enumerate() {
        if count >= MAX_DIR_ENTRIES {
            bail!(
                "directory {} exceeded MAX_DIR_ENTRIES ({MAX_DIR_ENTRIES})",
                wave_dir.display()
            );
        }
        let entry = entry_res
            .with_context(|| format!("failed to read entry in {}", wave_dir.display()))?;
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if name.starts_with("corpus_w") {
            dirs.push(path);
        }
    }
    dirs.sort();
    Ok(dirs)
}

fn read_json_receipt<T: for<'de> Deserialize<'de>>(path: &Path) -> Result<T> {
    let raw = read_bounded_string(path, MAX_RECEIPT_BYTES)?;
    serde_json::from_str(&raw)
        .with_context(|| format!("failed to parse aggregate receipt {}", path.display()))
}

fn rel_display(wave_dir: &Path, path: &Path) -> String {
    path.strip_prefix(wave_dir)
        .map(|p| p.to_string_lossy().replace('\\', "/"))
        .unwrap_or_else(|_| {
            path.file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| "receipt.json".to_owned())
        })
}

/// Strictly aggregate-only wave receipt loader (`AGENTS.md §3`: NEVER touches `*_lane.json`,
/// `VAL*`, or `LOCKBOX*` files).
fn load_wave_aggregate_receipts(wave_dir: &Path) -> Result<WaveAggregateReceipts> {
    if !wave_dir.is_dir() {
        bail!("wave_dir is not a directory: {}", wave_dir.display());
    }

    let wave_dir_name = wave_dir
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or("wave")
        .to_owned();

    let mut out = WaveAggregateReceipts {
        wave_dir_name,
        ..WaveAggregateReceipts::default()
    };

    let g0_path = wave_dir.join("g0_smoke_receipt.json");
    if g0_path.is_file() {
        out.g0_smoke = Some(read_json_receipt(&g0_path)?);
        out.receipts_loaded.push(rel_display(wave_dir, &g0_path));
    }

    let corpus_dirs = find_corpus_dirs_sorted(wave_dir)?;
    for corpus_dir in &corpus_dirs {
        if out.dev_corpus.is_none()
            && let Some(path) =
                find_matching_files_sorted(corpus_dir, "dev_corpus_receipt_w", ".json")?
                    .into_iter()
                    .next()
        {
            out.dev_corpus = Some(read_json_receipt(&path)?);
            out.receipts_loaded.push(rel_display(wave_dir, &path));
        }
        if out.trainer.is_none()
            && let Some(path) =
                find_matching_files_sorted(corpus_dir, "trainer_receipt_w", ".json")?
                    .into_iter()
                    .next()
        {
            out.trainer = Some(read_json_receipt(&path)?);
            out.receipts_loaded.push(rel_display(wave_dir, &path));
        }
    }

    let dh_gate_path = wave_dir.join("dev_hold_gate_receipt.json");
    if dh_gate_path.is_file() {
        out.dev_hold_gate = Some(read_json_receipt(&dh_gate_path)?);
        out.receipts_loaded
            .push(rel_display(wave_dir, &dh_gate_path));
    }

    let dh_preflight_path = wave_dir.join("dev_hold_preflight_verdict.json");
    if dh_preflight_path.is_file() {
        out.dev_hold_preflight = Some(read_json_receipt(&dh_preflight_path)?);
        out.receipts_loaded
            .push(rel_display(wave_dir, &dh_preflight_path));
    }

    let custody_path = wave_dir.join("wave_custody_summary.json");
    if custody_path.is_file() {
        out.custody = Some(read_json_receipt(&custody_path)?);
        out.receipts_loaded
            .push(rel_display(wave_dir, &custody_path));
    }

    // Scoreboard: check `evals/wave_*_scoreboard.json` first, then top-level `wave_*_scoreboard.json`.
    let evals_dir = wave_dir.join("evals");
    let scoreboard_path = find_matching_files_sorted(&evals_dir, "wave_", "_scoreboard.json")?
        .into_iter()
        .next()
        .or_else(|| {
            find_matching_files_sorted(wave_dir, "wave_", "_scoreboard.json")
                .ok()
                .and_then(|v| v.into_iter().next())
        });
    if let Some(sb_path) = scoreboard_path {
        out.scoreboard = Some(read_json_receipt(&sb_path)?);
        out.receipts_loaded.push(rel_display(wave_dir, &sb_path));
    }

    let lineage_path = wave_dir.join("wave_lineage_receipt.json");
    if lineage_path.is_file() {
        out.lineage = Some(read_json_receipt(&lineage_path)?);
        out.receipts_loaded
            .push(rel_display(wave_dir, &lineage_path));
    }

    out.receipts_loaded.sort();
    Ok(out)
}

/// Execute `rsi-tools lab-bridge pack-wave-run`.
pub fn execute_pack_wave_run(
    wave_dir: &Path,
    out_dir: &Path,
    target_repo: &str,
    target_rev: &str,
) -> Result<PackWaveRunSummary> {
    if target_repo.trim().is_empty() {
        bail!("--target-repo must be non-empty");
    }

    let receipts = load_wave_aggregate_receipts(wave_dir)?;
    if receipts.receipts_loaded.is_empty() {
        bail!(
            "no recognized aggregate receipts found in wave_dir {}",
            wave_dir.display()
        );
    }

    let resolved_target_rev = resolve_wave_target_rev(&receipts, target_rev);
    let violation_details = evaluate_wave_bounds(&receipts);
    let bounds_violations: Vec<String> = violation_details
        .iter()
        .map(|v| v.code.clone())
        .collect();
    let (outcome, rsi_verdict, decision, promoted) =
        classify_wave_outcome(&receipts, &violation_details);
    let non_claims = build_non_claims(&receipts);

    let suite = format!("rsi-lab.wave.{}", receipts.wave_dir_name);
    let inputs_doc = serde_json::json!({
        "schema": MNEME_LAB_RUN_SCHEMA,
        "suite": suite,
        "wave_name": receipts.wave_dir_name,
        "wave": receipts.wave_number(),
        "target_repo": target_repo,
        "target_rev": resolved_target_rev,
        "receipts_loaded": receipts.receipts_loaded,
        "regime": receipts.dev_corpus.as_ref().and_then(|d| d.regime.clone()),
        "is_rsi_claim_eligible": receipts.is_rsi_claim_eligible(),
        "pool_id": receipts.effective_pool_id(),
        "pool_sha256": receipts.scoreboard.as_ref().and_then(|s| s.pool_sha256.clone()),
        "teacher_calls": receipts.dev_corpus.as_ref().and_then(|d| d.teacher_calls),
        "routed_specialists": receipts.dev_corpus.as_ref().and_then(|d| d.routed_specialists),
        "router_sha256": receipts.dev_corpus.as_ref().and_then(|d| d.router_sha256.clone()),
        "trainer_manifest_sha256": receipts.dev_corpus.as_ref().and_then(|d| d.trainer_manifest_sha256.clone()),
    });

    let training_summary = receipts.trainer.as_ref().map(|t| {
        let non_placebo_jobs: Vec<serde_json::Value> = t
            .jobs
            .iter()
            .filter(|j| is_non_placebo_trained_job(j))
            .map(|j| {
                serde_json::json!({
                    "adapter_name": j.adapter_name,
                    "mean_kl": j.mean_kl,
                    "final_loss": j.final_loss,
                    "delta_frob": j.delta_frob,
                    "executed_steps": j.executed_steps,
                    "weights_sha256": j.weights_sha256,
                })
            })
            .collect();
        serde_json::json!({
            "pre_eval_gate_verdict": t.pre_eval_gate_verdict,
            "total_elapsed_secs": t.total_elapsed_secs,
            "total_train_secs": t.total_train_secs,
            "total_train_steps": t.total_train_steps,
            "max_non_placebo_mean_kl": receipts.max_non_placebo_mean_kl(),
            "non_placebo_jobs": non_placebo_jobs,
        })
    });

    let results_doc = serde_json::json!({
        "schema": MNEME_LAB_RUN_SCHEMA,
        "suite": suite,
        "wave_name": receipts.wave_dir_name,
        "wave": receipts.wave_number(),
        "target_repo": target_repo,
        "target_rev": resolved_target_rev,
        "outcome": outcome.as_str(),
        "rsi_verdict": rsi_verdict.as_str(),
        "decision": decision,
        "promoted": promoted,
        "pool_id": receipts.effective_pool_id(),
        "parity_ratio": receipts.scoreboard.as_ref().and_then(|s| s.parity_ratio),
        "candidate_passed": receipts.scoreboard.as_ref().and_then(|s| s.candidate_passed),
        "n_tasks": receipts.scoreboard.as_ref().and_then(|s| s.n_tasks),
        "candidate_solve_rate": receipts.scoreboard.as_ref().and_then(|s| s.candidate_solve_rate),
        "neon_passed": receipts.scoreboard.as_ref().and_then(|s| s.neon_passed),
        "neon_solve_rate": receipts.scoreboard.as_ref().and_then(|s| s.neon_solve_rate),
        "vs_parent": receipts.scoreboard.as_ref().and_then(|s| s.vs_parent.clone()),
        "vs_placebo": receipts.scoreboard.as_ref().and_then(|s| s.vs_placebo.clone()),
        "retention": receipts.scoreboard.as_ref().and_then(|s| s.retention.clone()),
        "dev_hold": receipts.dev_hold_gate,
        "dev_hold_preflight": receipts.dev_hold_preflight,
        "g0_smoke": receipts.g0_smoke,
        "corpus": receipts.dev_corpus.as_ref().map(|d| serde_json::json!({
            "regime": d.regime,
            "is_rsi_claim_eligible": d.is_rsi_claim_eligible,
            "n_candidates": d.n_candidates,
            "n_verified": d.n_verified,
            "n_rejected": d.n_rejected,
            "n_self_wins": d.n_self_wins,
            "self_win_fraction": d.self_win_fraction,
            "teacher_calls": d.teacher_calls,
            "rejected_by_reason": d.rejected_by_reason,
        })),
        "training": training_summary,
        "custody": receipts.custody.as_ref().map(|c| serde_json::json!({
            "mode": c.mode,
            "wave": c.wave,
            "fleet_custody": c.fleet_custody,
            "promoted": c.promoted,
            "held": c.held,
            "git_rev": c.git_rev,
        })),
        "lineage": receipts.lineage,
        "bounds_violations": bounds_violations,
        "bounds_violation_details": violation_details,
        "non_claims": non_claims,
    });

    let summary_md = render_wave_summary_markdown(
        &receipts,
        &resolved_target_rev,
        outcome,
        rsi_verdict,
        &decision,
        &violation_details,
        &non_claims,
    );

    let rsi_summary_text = format!(
        "rev={resolved_target_rev} wave={} outcome={} decision={} promoted={} bounds_violations={}",
        receipts.wave_dir_name,
        outcome.as_str(),
        decision,
        promoted,
        bounds_violations.len()
    );
    let rsi_payload = RsiRecordPayload {
        schema: RSI_RECORD_PAYLOAD_SCHEMA.to_owned(),
        target_id: format!("rsi-lab:{}", receipts.wave_dir_name),
        kind: "parity_arena_wave".to_owned(),
        verdict: rsi_verdict.as_str().to_owned(),
        target_repo: target_repo.to_owned(),
        target_rev: resolved_target_rev.clone(),
        summary: rsi_summary_text,
        metrics: build_rsi_record_metrics(&receipts, &violation_details),
        non_claims,
    };

    fs::create_dir_all(out_dir)
        .with_context(|| format!("failed to create bundle out_dir {}", out_dir.display()))?;

    // If re-packing into an existing directory, clear COMPLETE first so partial writes fail closed.
    let complete_path = out_dir.join("COMPLETE");
    if complete_path.exists() {
        fs::remove_file(&complete_path)
            .with_context(|| format!("failed to clear stale {}", complete_path.display()))?;
    }

    write_pretty_json(&out_dir.join("inputs.json"), &inputs_doc)?;
    write_pretty_json(&out_dir.join("results.json"), &results_doc)?;
    fs::write(out_dir.join("summary.md"), summary_md)
        .with_context(|| format!("failed to write {}/summary.md", out_dir.display()))?;
    write_pretty_json(&out_dir.join("rsi_record_payload.json"), &rsi_payload)?;
    // Write empty `COMPLETE` marker strictly LAST per `mneme.lab-run.v1` contract.
    fs::write(&complete_path, "")
        .with_context(|| format!("failed to write COMPLETE marker {}", complete_path.display()))?;

    Ok(PackWaveRunSummary {
        schema: MNEME_LAB_RUN_SCHEMA.to_owned(),
        wave_name: receipts.wave_dir_name,
        target_rev: resolved_target_rev,
        outcome: outcome.as_str().to_owned(),
        rsi_verdict: rsi_verdict.as_str().to_owned(),
        decision,
        promoted,
        receipts_loaded: receipts.receipts_loaded,
        bounds_violations,
        files_written: vec![
            "inputs.json".to_owned(),
            "results.json".to_owned(),
            "summary.md".to_owned(),
            "rsi_record_payload.json".to_owned(),
            "COMPLETE".to_owned(),
        ],
        complete_marker_written: true,
    })
}

fn has_discoverable_wave_receipt(wave_dir: &Path) -> Result<bool> {
    if wave_dir.join("g0_smoke_receipt.json").is_file()
        || wave_dir.join("wave_custody_summary.json").is_file()
    {
        return Ok(true);
    }
    if !find_matching_files_sorted(&wave_dir.join("evals"), "wave_", "_scoreboard.json")?
        .is_empty()
    {
        return Ok(true);
    }
    if !find_matching_files_sorted(wave_dir, "wave_", "_scoreboard.json")?.is_empty() {
        return Ok(true);
    }
    Ok(false)
}

/// Execute `rsi-tools lab-bridge emit-albi-summary`.
pub fn execute_emit_albi_summary(evidence_root: &Path, out: &Path) -> Result<AlbiSummaryReport> {
    if !evidence_root.is_dir() {
        bail!(
            "--evidence-root is not a directory: {}",
            evidence_root.display()
        );
    }

    let mut wave_dirs = Vec::new();
    let entries = fs::read_dir(evidence_root).with_context(|| {
        format!(
            "failed to read evidence_root {}",
            evidence_root.display()
        )
    })?;
    for (count, entry_res) in entries.enumerate() {
        if count >= MAX_DIR_ENTRIES {
            bail!(
                "evidence_root {} exceeded MAX_DIR_ENTRIES ({MAX_DIR_ENTRIES})",
                evidence_root.display()
            );
        }
        let entry = entry_res
            .with_context(|| format!("failed to read entry in {}", evidence_root.display()))?;
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if name.starts_with("wave_") && has_discoverable_wave_receipt(&path)? {
            wave_dirs.push(path);
        }
    }
    wave_dirs.sort();

    let mut waves = Vec::with_capacity(wave_dirs.len());
    let mut promoted_waves = Vec::new();
    let mut parity_progression: Vec<ParityProgressionEntry> = Vec::new();
    let mut bounds_violations_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut best_parity_wave: Option<String> = None;
    let mut best_parity_ratio: Option<f64> = None;
    let mut prev_parity: Option<f64> = None;

    for wave_dir in &wave_dirs {
        let receipts = load_wave_aggregate_receipts(wave_dir)?;
        let violation_details = evaluate_wave_bounds(&receipts);
        let bounds_violations: Vec<String> = violation_details
            .iter()
            .map(|v| v.code.clone())
            .collect();
        for code in &bounds_violations {
            let entry = bounds_violations_counts.entry(code.clone()).or_insert(0);
            *entry = entry.saturating_add(1);
        }

        let (outcome, rsi_verdict, decision, promoted) =
            classify_wave_outcome(&receipts, &violation_details);
        if promoted {
            promoted_waves.push(receipts.wave_dir_name.clone());
        }

        let parity_ratio = receipts.scoreboard.as_ref().and_then(|s| s.parity_ratio);
        let candidate_solve_rate = receipts
            .scoreboard
            .as_ref()
            .and_then(|s| s.candidate_solve_rate);
        let neon_solve_rate = receipts.scoreboard.as_ref().and_then(|s| s.neon_solve_rate);
        let vs_parent_net_gain = receipts
            .scoreboard
            .as_ref()
            .and_then(|s| s.vs_parent.as_ref())
            .and_then(|vp| vp.net_gain);
        let mcnemar_p_onesided = receipts
            .scoreboard
            .as_ref()
            .and_then(|s| s.vs_parent.as_ref())
            .and_then(|vp| vp.mcnemar_p_onesided);
        let vs_placebo_net_gain = receipts
            .scoreboard
            .as_ref()
            .and_then(|s| s.vs_placebo.as_ref())
            .and_then(|vp| vp.net_gain);
        let vs_placebo_mcnemar_p_onesided = receipts
            .scoreboard
            .as_ref()
            .and_then(|s| s.vs_placebo.as_ref())
            .and_then(|vp| vp.mcnemar_p_onesided);
        let pool_id = receipts.effective_pool_id();

        if let Some(pr) = parity_ratio
            && pr.is_finite()
        {
            let delta = prev_parity.map(|p| ((pr - p) * 1_000_000.0).round() / 1_000_000.0);
            if best_parity_ratio.is_none_or(|best| pr > best) {
                best_parity_ratio = Some(pr);
                best_parity_wave = Some(receipts.wave_dir_name.clone());
            }
            parity_progression.push(ParityProgressionEntry {
                wave_dir_name: receipts.wave_dir_name.clone(),
                wave: receipts.wave_number(),
                pool_id: pool_id.clone(),
                parity_ratio: pr,
                candidate_solve_rate,
                neon_solve_rate,
                delta_from_previous_parity_ratio: delta,
                promoted,
            });
            prev_parity = Some(pr);
        }

        waves.push(AlbiWaveSummary {
            wave_dir_name: receipts.wave_dir_name.clone(),
            wave: receipts.wave_number(),
            outcome: outcome.as_str().to_owned(),
            rsi_verdict: rsi_verdict.as_str().to_owned(),
            decision,
            promoted,
            pool_id,
            parity_ratio,
            candidate_solve_rate,
            neon_solve_rate,
            vs_parent_net_gain,
            mcnemar_p_onesided,
            vs_placebo_net_gain,
            vs_placebo_mcnemar_p_onesided,
            dev_hold_decision: receipts
                .dev_hold_gate
                .as_ref()
                .and_then(|g| g.decision.clone())
                .or_else(|| {
                    receipts
                        .dev_hold_preflight
                        .as_ref()
                        .and_then(|p| p.decision.clone())
                }),
            dev_hold_net_gain: receipts
                .dev_hold_gate
                .as_ref()
                .and_then(|g| g.net_gain)
                .or_else(|| {
                    receipts
                        .dev_hold_preflight
                        .as_ref()
                        .and_then(|p| p.net_gain)
                }),
            g0_smoke_wall_s: receipts.g0_smoke.as_ref().and_then(|g| g.wall_s),
            max_non_placebo_mean_kl: receipts.max_non_placebo_mean_kl(),
            triton_kernel_runtime_errors: receipts.triton_kernel_runtime_errors(),
            fleet_custody: receipts
                .custody
                .as_ref()
                .and_then(|c| c.fleet_custody.clone()),
            is_rsi_claim_eligible: receipts.is_rsi_claim_eligible(),
            bounds_violations,
            receipts_loaded: receipts.receipts_loaded,
        });
    }

    let latest_parity_ratio = parity_progression.last().map(|p| p.parity_ratio);
    let albi_facts = build_albi_facts(&waves, &parity_progression);

    let report = AlbiSummaryReport {
        schema: ALBI_SUMMARY_SCHEMA.to_owned(),
        total_waves_discovered: waves.len(),
        promoted_waves,
        best_parity_wave,
        best_parity_ratio,
        latest_parity_ratio,
        parity_progression,
        bounds_violations_counts,
        waves,
        albi_facts,
    };

    if let Some(parent) = out.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create parent dir {}", parent.display()))?;
    }
    write_pretty_json(out, &report)?;

    Ok(report)
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

    fn fresh_temp_dir(label: &str) -> PathBuf {
        let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let dir = std::env::temp_dir().join(format!("rsi_lab_bridge_test_{label}_{pid}_{seq}"));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp test dir");
        dir
    }

    fn write_jsonl_values(path: &Path, rows: &[serde_json::Value]) {
        let mut s = String::new();
        for row in rows {
            s.push_str(&serde_json::to_string(row).expect("serialize row"));
            s.push('\n');
        }
        fs::write(path, s).expect("write jsonl");
    }

    #[test]
    fn test_export_data_lab_catches_archetype_wipeout() {
        let root = fresh_temp_dir("wipeout");
        let dev_pool = root.join("dev_train.jsonl");
        let sft_dir = root.join("corpus_w2");
        let out_dir = root.join("out");
        fs::create_dir_all(&sft_dir).expect("create sft_dir");

        // Reproduce Wave 2's exact `triton_blackwell_kernels/swiglu_mlp 0/6` wipeout
        // alongside surviving archetypes.
        let mut dev_rows = Vec::new();
        let mut sft_triton_rows = Vec::new();
        let mut sft_placebo_rows = Vec::new();

        for i in 0..6 {
            let tid = format!("dw2_swiglu_{i:02}");
            dev_rows.push(serde_json::json!({
                "task_id": tid,
                "domain": "triton_blackwell_kernels",
                "archetype": "swiglu_mlp",
                "normalized_prompt_sha256": format!("sha_swiglu_{i:02}"),
            }));
            // Even if placebo mentions swiglu_mlp, placebo files MUST be excluded!
            sft_placebo_rows.push(serde_json::json!({
                "task_id": tid,
                "domain": "triton_blackwell_kernels",
                "source": "placebo",
                "teacher_calls": 1,
                "completion": "placebo_code",
            }));
        }
        for i in 0..6 {
            let tid = format!("dw2_rmsnorm_{i:02}");
            dev_rows.push(serde_json::json!({
                "task_id": tid,
                "domain": "triton_blackwell_kernels",
                "archetype": "fused_rmsnorm",
                "normalized_prompt_sha256": format!("sha_rms_{i:02}"),
            }));
            if i < 4 {
                sft_triton_rows.push(serde_json::json!({
                    "task_id": tid,
                    "domain": "triton_blackwell_kernels",
                    "source": "gemini_neon",
                    "teacher_calls": 1,
                    "completion": "def fused_rmsnorm(): pass",
                }));
            }
        }

        write_jsonl_values(&dev_pool, &dev_rows);
        write_jsonl_values(&sft_dir.join("sft_b2_triton.jsonl"), &sft_triton_rows);
        write_jsonl_values(
            &sft_dir.join("sft_placebo_b2_triton.jsonl"),
            &sft_placebo_rows,
        );

        let err = execute_export_data_lab(ExportDataLabConfig {
            dev_pools: vec![dev_pool],
            sft_dir,
            dev_hold: None,
            val_pool: None,
            lockbox_pool: None,
            out_dir: out_dir.clone(),
            min_archetype_survival_pct: 50,
            fail_on_wipeout: true,
        })
        .expect_err("expected fail-closed E_ARCHETYPE_WIPEOUT");

        let msg = err.to_string();
        assert!(
            msg.contains("E_ARCHETYPE_WIPEOUT"),
            "missing E_ARCHETYPE_WIPEOUT in error: {msg}"
        );
        assert!(
            msg.contains("triton_blackwell_kernels/swiglu_mlp 0/6"),
            "expected exact wiped-out archetype in error, got: {msg}"
        );

        // Coverage report must still have been persisted on disk for diagnosis.
        let report_raw =
            fs::read_to_string(out_dir.join("archetype_coverage_report.json")).expect("read report");
        let report: ArchetypeCoverageReport =
            serde_json::from_str(&report_raw).expect("parse coverage report");
        assert!(!report.passed);
        assert_eq!(report.wiped_out_count, 1);
        assert_eq!(
            report.wiped_out_archetypes,
            vec!["triton_blackwell_kernels/swiglu_mlp 0/6".to_owned()]
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_export_data_lab_passes_balanced_corpus_and_emits_canonical_keys() {
        let root = fresh_temp_dir("balanced");
        let dev_pool = root.join("dev_train.jsonl");
        let dev_hold = root.join("dev_hold.jsonl");
        let val_pool = root.join("VAL_W4.jsonl");
        let lockbox_pool = root.join("LOCKBOX_ARENA.jsonl");
        let sft_dir = root.join("corpus_w2b");
        let out_dir = root.join("out");
        fs::create_dir_all(&sft_dir).expect("create sft_dir");

        write_jsonl_values(
            &dev_pool,
            &[
                serde_json::json!({
                    "task_id": "t_triton_0",
                    "domain": "triton_blackwell_kernels",
                    "archetype": "swiglu_mlp",
                    "normalized_prompt_sha256": "np_triton_0",
                }),
                serde_json::json!({
                    "task_id": "t_triton_1",
                    "domain": "triton_blackwell_kernels",
                    "archetype": "swiglu_mlp",
                    "normalized_prompt_sha256": "np_triton_1",
                }),
                serde_json::json!({
                    "task_id": "t_nssa_0",
                    "domain": "latest_noble_nssa_kernels",
                    "archetype": "ct_xor_fold",
                    "normalized_prompt_sha256": "np_nssa_0",
                }),
                serde_json::json!({
                    "task_id": "t_sys_0",
                    "domain": "systems_and_meta_policy",
                    "archetype": "",
                    "normalized_prompt_sha256": "np_sys_0",
                }),
            ],
        );

        write_jsonl_values(
            &dev_hold,
            &[serde_json::json!({
                "task_id": "dh_0",
                "domain": "triton_blackwell_kernels",
                "archetype": "swiglu_mlp",
                "normalized_prompt_sha256": "np_dh_0",
            })],
        );
        write_jsonl_values(
            &val_pool,
            &[serde_json::json!({
                "task_id": "val_0",
                "domain": "triton_blackwell_kernels",
                "archetype": "fused_rmsnorm",
                "normalized_prompt_sha256": "np_val_0",
                "extra_ignored_field": "never_read",
            })],
        );
        write_jsonl_values(
            &lockbox_pool,
            &[serde_json::json!({
                "task_id": "lb_0",
                "domain": "latest_noble_nssa_kernels",
                "archetype": "ct_xor_fold",
                "normalized_prompt_sha256": "np_lb_0",
            })],
        );

        write_jsonl_values(
            &sft_dir.join("sft_b2b_triton.jsonl"),
            &[
                serde_json::json!({
                    "task_id": "t_triton_0",
                    "domain": "triton_blackwell_kernels",
                    "source": "gemini_neon",
                    "teacher_calls": 1,
                    "completion": "def swiglu(): pass",
                }),
                serde_json::json!({
                    "task_id": "t_sys_0",
                    "domain": "systems_and_meta_policy",
                    "source": "",
                    "completion": "def policy(): pass",
                }),
            ],
        );
        write_jsonl_values(
            &sft_dir.join("sft_b2b_nssa.jsonl"),
            &[serde_json::json!({
                "task_id": "t_nssa_0",
                "domain": "latest_noble_nssa_kernels",
                "source": "self_win_parent",
                "teacher_calls": 0,
                "completion": "fn ct_xor() -> i64 { 0 }",
                "orpo_rejected": "fn bad() -> i64 { while true {} }",
            })],
        );
        // Placebo file must be skipped completely.
        write_jsonl_values(
            &sft_dir.join("sft_placebo_b2b_nssa.jsonl"),
            &[serde_json::json!({
                "task_id": "t_nssa_0",
                "domain": "latest_noble_nssa_kernels",
                "source": "placebo",
                "completion": "placebo_should_be_ignored",
            })],
        );

        let summary = execute_export_data_lab(ExportDataLabConfig {
            dev_pools: vec![dev_pool],
            sft_dir,
            dev_hold: Some(dev_hold),
            val_pool: Some(val_pool),
            lockbox_pool: Some(lockbox_pool),
            out_dir: out_dir.clone(),
            min_archetype_survival_pct: 50,
            fail_on_wipeout: true,
        })
        .expect("balanced corpus should pass");

        assert!(summary.ok);
        assert!(summary.coverage.passed);
        assert_eq!(summary.gen_train_rows, 3);
        assert_eq!(summary.dev_hold_rows, Some(1));
        assert_eq!(summary.val_eval_rows, Some(1));
        assert_eq!(summary.lockbox_rows, Some(1));
        assert_eq!(summary.nssa_sft_rows, Some(1));
        assert_eq!(
            summary.sft_files_scanned,
            vec!["sft_b2b_nssa.jsonl", "sft_b2b_triton.jsonl"]
        );

        // Verify canonical keys in gen_train.jsonl
        let gen_raw = fs::read_to_string(out_dir.join("gen_train.jsonl")).expect("read gen_train");
        let gen_rows: Vec<serde_json::Value> = gen_raw
            .lines()
            .map(|l| serde_json::from_str(l).expect("parse gen_train row"))
            .collect();
        assert_eq!(gen_rows.len(), 3);
        assert_eq!(gen_rows[0]["id"], "t_nssa_0");
        assert_eq!(gen_rows[0]["task_id"], "t_nssa_0");
        assert_eq!(gen_rows[0]["family"], "ct_xor_fold");
        assert_eq!(gen_rows[0]["domain"], "latest_noble_nssa_kernels");
        assert_eq!(gen_rows[0]["scope"], "gen_train:latest_noble_nssa_kernels");
        assert_eq!(gen_rows[0]["provenance"], "self_win_parent");
        assert_eq!(gen_rows[0]["teacher_calls"], 0);
        assert_eq!(gen_rows[0]["normalized_parent"], "np_nssa_0");

        // Verify fallback family -> domain and fallback provenance -> "verified_sft"
        let sys_row = gen_rows
            .iter()
            .find(|r| r["task_id"] == "t_sys_0")
            .expect("sys row");
        assert_eq!(sys_row["family"], "systems_and_meta_policy");
        assert_eq!(sys_row["provenance"], "verified_sft");
        assert_eq!(sys_row["teacher_calls"], 0);

        // Verify val_eval.jsonl and lockbox.jsonl canonical metadata keys
        let val_raw = fs::read_to_string(out_dir.join("val_eval.jsonl")).expect("read val_eval");
        let val_row: serde_json::Value =
            serde_json::from_str(val_raw.trim()).expect("parse val row");
        assert_eq!(val_row["id"], "val_0");
        assert_eq!(val_row["family"], "fused_rmsnorm");
        assert_eq!(val_row["domain"], "triton_blackwell_kernels");
        assert_eq!(val_row["scope"], "val_eval:triton_blackwell_kernels");
        assert_eq!(val_row["normalized_parent"], "np_val_0");
        assert_eq!(val_row["teacher_calls"], 0);
        assert!(val_row.get("extra_ignored_field").is_none());

        let lb_raw = fs::read_to_string(out_dir.join("lockbox.jsonl")).expect("read lockbox");
        let lb_row: serde_json::Value =
            serde_json::from_str(lb_raw.trim()).expect("parse lockbox row");
        assert!(lb_row.get("family").is_none());
        assert_eq!(lb_row["scope"], "lockbox:latest_noble_nssa_kernels");

        // Verify nssa_sft.jsonl exists for `data-lab lint-noble-sft`
        let nssa_raw = fs::read_to_string(out_dir.join("nssa_sft.jsonl")).expect("read nssa_sft");
        let nssa_row: serde_json::Value =
            serde_json::from_str(nssa_raw.trim()).expect("parse nssa row");
        assert_eq!(nssa_row["task_id"], "t_nssa_0");
        assert_eq!(nssa_row["completion"], "fn ct_xor() -> i64 { 0 }");
        assert_eq!(nssa_row["rejected"], "fn bad() -> i64 { while true {} }");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_pack_wave_run_emits_complete_mneme_bundle_and_flags_bounds() {
        let root = fresh_temp_dir("pack_wave");

        // Case 1: PROMOTE wave (clean bounds -> verified + pass)
        let w1_dir = root.join("wave_1d_routed");
        let w1_corpus = w1_dir.join("corpus_w1");
        let w1_evals = w1_dir.join("evals");
        fs::create_dir_all(&w1_corpus).expect("mkdir w1_corpus");
        fs::create_dir_all(&w1_evals).expect("mkdir w1_evals");

        write_pretty_json(
            &w1_dir.join("g0_smoke_receipt.json"),
            &serde_json::json!({"passed": true, "wall_s": 62.5, "truncation_rate": 0.0}),
        )
        .expect("write g0");
        write_pretty_json(
            &w1_corpus.join("dev_corpus_receipt_w1.json"),
            &serde_json::json!({
                "wave": 1,
                "regime": "teacher_bootstrap_distillation",
                "is_rsi_claim_eligible": false,
                "n_verified": 144,
                "teacher_calls": 160,
                "rejected_by_reason": {"E_KERNEL_RUNTIME_ERROR": 2}
            }),
        )
        .expect("write corpus");
        write_pretty_json(
            &w1_corpus.join("trainer_receipt_w1.json"),
            &serde_json::json!({
                "jobs": [
                    {"adapter_name": "B1d_triton", "mean_kl": 0.14, "placebo_shuffled": false},
                    {"adapter_name": "placebo_B1d_triton", "mean_kl": 9.99, "placebo_shuffled": true}
                ]
            }),
        )
        .expect("write trainer");
        write_pretty_json(
            &w1_dir.join("wave_custody_summary.json"),
            &serde_json::json!({"wave": 1, "fleet_custody": "restored", "promoted": true}),
        )
        .expect("write custody");
        write_pretty_json(
            &w1_evals.join("wave_1_scoreboard.json"),
            &serde_json::json!({
                "wave": 1,
                "pool_id": "VAL_W3",
                "decision": "PROMOTE",
                "promote": true,
                "n_tasks": 48,
                "candidate_passed": 29,
                "candidate_solve_rate": 0.604167,
                "neon_passed": 40,
                "neon_solve_rate": 0.833333,
                "parity_ratio": 0.725,
                "truncation_rate": 0.0,
                "failed_gates": [],
                "vs_parent": {"net_gain": 15, "mcnemar_p_onesided": 0.000137}
            }),
        )
        .expect("write scoreboard");
        // Write a poisoned lane file that MUST NEVER be read!
        fs::write(w1_evals.join("cand_lane.json"), "{not valid json!!!")
            .expect("write sentinel lane file");

        let w1_out = root.join("bundle_w1");
        let w1_summary = execute_pack_wave_run(
            &w1_dir,
            &w1_out,
            "OnixResearch/rsi-lab",
            "abc1234",
        )
        .expect("pack w1");

        assert_eq!(w1_summary.outcome, "verified");
        assert_eq!(w1_summary.rsi_verdict, "pass");
        assert!(w1_summary.promoted);
        assert!(w1_summary.bounds_violations.is_empty());
        assert!(w1_out.join("COMPLETE").is_file());
        assert_eq!(
            fs::read_to_string(w1_out.join("COMPLETE")).expect("read COMPLETE"),
            ""
        );

        let w1_rsi: RsiRecordPayload = serde_json::from_str(
            &fs::read_to_string(w1_out.join("rsi_record_payload.json")).expect("read rsi payload"),
        )
        .expect("parse rsi payload");
        assert_eq!(w1_rsi.verdict, "pass");
        assert!(
            w1_rsi
                .non_claims
                .contains(&"teacher_bootstrap_distillation_not_zero_teacher_rsi".to_owned())
        );
        assert!(
            w1_rsi
                .non_claims
                .contains(&"lockbox_arena_untouched".to_owned())
        );
        assert!(
            w1_rsi
                .non_claims
                .contains(&"production_bundle_untouched".to_owned())
        );

        // Case 2: DEV_HOLD fast-fail wave with mean_kl = 4.03, g0_smoke = 119.6s,
        // high Triton rejects (17), and cand_trunc_rate = 0.08 -> inconclusive + fail + 4 bounds.
        let w2_dir = root.join("wave_2_routed");
        let w2_corpus = w2_dir.join("corpus_w2");
        fs::create_dir_all(&w2_corpus).expect("mkdir w2_corpus");

        write_pretty_json(
            &w2_dir.join("g0_smoke_receipt.json"),
            &serde_json::json!({"passed": true, "wall_s": 119.633, "truncation_rate": 0.0}),
        )
        .expect("write w2 g0");
        write_pretty_json(
            &w2_corpus.join("dev_corpus_receipt_w2.json"),
            &serde_json::json!({
                "wave": 2,
                "regime": "teacher_bootstrap_distillation",
                "is_rsi_claim_eligible": false,
                "n_verified": 127,
                "teacher_calls": 160,
                "rejected_by_reason": {"E_KERNEL_RUNTIME_ERROR": 17}
            }),
        )
        .expect("write w2 corpus");
        write_pretty_json(
            &w2_corpus.join("trainer_receipt_w2.json"),
            &serde_json::json!({
                "jobs": [
                    {"adapter_name": "B2_nssa", "mean_kl": 4.034294, "placebo_shuffled": false},
                    {"adapter_name": "placebo_B2_nssa", "mean_kl": 0.19874, "placebo_shuffled": true}
                ]
            }),
        )
        .expect("write w2 trainer");
        write_pretty_json(
            &w2_dir.join("dev_hold_gate_receipt.json"),
            &serde_json::json!({
                "pool_id": "DEV_W2_HOLD",
                "decision": "FAST_FAIL_NO_LEARNING",
                "proceed": false,
                "net_gain": 0,
                "cand_trunc_rate": 0.08,
                "failure_reasons": ["NET_GAIN_BELOW_MIN"]
            }),
        )
        .expect("write w2 dev_hold");
        write_pretty_json(
            &w2_dir.join("dev_hold_preflight_verdict.json"),
            &serde_json::json!({
                "decision": "FAST_FAIL_NO_LEARNING",
                "proceed": false,
                "net_gain": 0,
                "val_pool_burned": false,
                "failure_reasons": ["NET_GAIN_BELOW_MIN"]
            }),
        )
        .expect("write w2 preflight");
        write_pretty_json(
            &w2_dir.join("wave_custody_summary.json"),
            &serde_json::json!({"wave": 2, "fleet_custody": "restored", "promoted": false}),
        )
        .expect("write w2 custody");

        let w2_out = root.join("bundle_w2");
        let w2_summary = execute_pack_wave_run(
            &w2_dir,
            &w2_out,
            "OnixResearch/rsi-lab",
            "def5678",
        )
        .expect("pack w2");

        assert_eq!(w2_summary.outcome, "inconclusive");
        assert_eq!(w2_summary.rsi_verdict, "fail");
        assert!(!w2_summary.promoted);
        assert!(w2_out.join("COMPLETE").is_file());
        assert!(
            w2_summary
                .bounds_violations
                .contains(&"E_BOUND_G0_SMOKE_OVER_90S".to_owned())
        );
        assert!(
            w2_summary
                .bounds_violations
                .contains(&"E_BOUND_MEAN_KL_OVER_0P5".to_owned())
        );
        assert!(
            w2_summary
                .bounds_violations
                .contains(&"E_BOUND_TRUNC_OVER_5PCT".to_owned())
        );
        assert!(
            w2_summary
                .bounds_violations
                .contains(&"E_BOUND_TRITON_REJECTS_HIGH".to_owned())
        );

        let w2_results: serde_json::Value = serde_json::from_str(
            &fs::read_to_string(w2_out.join("results.json")).expect("read w2 results"),
        )
        .expect("parse w2 results");
        assert_eq!(w2_results["schema"], "mneme.lab-run.v1");
        assert_eq!(w2_results["outcome"], "inconclusive");

        // Case 3: Custody failure -> falsified
        write_pretty_json(
            &w2_dir.join("wave_custody_summary.json"),
            &serde_json::json!({"wave": 2, "fleet_custody": "degraded", "promoted": false}),
        )
        .expect("write degraded custody");
        let w2_custody_fail = execute_pack_wave_run(
            &w2_dir,
            &root.join("bundle_w2_custody_fail"),
            "OnixResearch/rsi-lab",
            "def5678",
        )
        .expect("pack w2 degraded");
        assert_eq!(w2_custody_fail.outcome, "falsified");
        assert!(
            w2_custody_fail
                .bounds_violations
                .contains(&"E_BOUND_CUSTODY_NOT_RESTORED".to_owned())
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_emit_albi_summary_aggregates_multiple_waves() {
        let root = fresh_temp_dir("albi_summary");

        // Wave 1c: HOLD at parity 0.575
        let w1c = root.join("wave_1c_routed");
        fs::create_dir_all(&w1c).expect("mkdir w1c");
        write_pretty_json(
            &w1c.join("wave_1_scoreboard.json"),
            &serde_json::json!({
                "wave": 1,
                "pool_id": "VAL_W2",
                "decision": "HOLD",
                "promote": false,
                "parity_ratio": 0.575,
                "candidate_solve_rate": 0.48,
                "neon_solve_rate": 0.833333
            }),
        )
        .expect("write w1c scoreboard");
        write_pretty_json(
            &w1c.join("wave_custody_summary.json"),
            &serde_json::json!({"wave": 1, "fleet_custody": "restored", "promoted": false}),
        )
        .expect("write w1c custody");

        // Wave 1d: PROMOTE at parity 0.725
        let w1d = root.join("wave_1d_routed");
        fs::create_dir_all(w1d.join("evals")).expect("mkdir w1d evals");
        write_pretty_json(
            &w1d.join("g0_smoke_receipt.json"),
            &serde_json::json!({"passed": true, "wall_s": 127.0}),
        )
        .expect("write w1d g0");
        write_pretty_json(
            &w1d.join("evals/wave_1_scoreboard.json"),
            &serde_json::json!({
                "wave": 1,
                "pool_id": "VAL_W3",
                "decision": "PROMOTE",
                "promote": true,
                "parity_ratio": 0.725,
                "candidate_solve_rate": 0.604167,
                "neon_solve_rate": 0.833333
            }),
        )
        .expect("write w1d scoreboard");
        write_pretty_json(
            &w1d.join("wave_custody_summary.json"),
            &serde_json::json!({"wave": 1, "fleet_custody": "restored", "promoted": true}),
        )
        .expect("write w1d custody");

        // Wave 2: DEV_HOLD fast fail (no scoreboard)
        let w2 = root.join("wave_2_routed");
        fs::create_dir_all(&w2).expect("mkdir w2");
        write_pretty_json(
            &w2.join("g0_smoke_receipt.json"),
            &serde_json::json!({"passed": true, "wall_s": 119.6}),
        )
        .expect("write w2 g0");
        write_pretty_json(
            &w2.join("dev_hold_gate_receipt.json"),
            &serde_json::json!({
                "pool_id": "DEV_W2_HOLD",
                "decision": "FAST_FAIL_NO_LEARNING",
                "proceed": false,
                "net_gain": 0
            }),
        )
        .expect("write w2 dh");

        // Non-wave dir and empty wave dir should be ignored cleanly.
        fs::create_dir_all(root.join("pools")).expect("mkdir pools");
        fs::create_dir_all(root.join("wave_empty")).expect("mkdir wave_empty");

        let out_json = root.join("albi_summary.json");
        let report = execute_emit_albi_summary(&root, &out_json).expect("emit albi summary");

        assert_eq!(report.schema, ALBI_SUMMARY_SCHEMA);
        assert_eq!(report.total_waves_discovered, 3);
        assert_eq!(report.promoted_waves, vec!["wave_1d_routed".to_owned()]);
        assert_eq!(report.best_parity_wave.as_deref(), Some("wave_1d_routed"));
        assert_eq!(report.best_parity_ratio, Some(0.725));
        assert_eq!(report.latest_parity_ratio, Some(0.725));
        assert_eq!(report.parity_progression.len(), 2);
        assert_eq!(
            report.parity_progression[1].delta_from_previous_parity_ratio,
            Some(0.15)
        );
        assert_eq!(
            report
                .bounds_violations_counts
                .get("E_BOUND_G0_SMOKE_OVER_90S"),
            Some(&2)
        );
        assert!(
            report
                .albi_facts
                .iter()
                .any(|f| f == "wave_promoted('wave_1d_routed').")
        );
        assert!(
            report
                .albi_facts
                .iter()
                .any(|f| f == "parity_step('wave_1c_routed', 'wave_1d_routed', 0.150000).")
        );
        assert!(
            report
                .albi_facts
                .iter()
                .any(|f| f == "wave_bounds_violation('wave_2_routed', 'E_BOUND_G0_SMOKE_OVER_90S').")
        );
        assert!(out_json.is_file());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_export_data_lab_merges_repeatable_dev_pools_and_parses_cli() {
        use clap::Parser;

        #[derive(Parser)]
        struct TestCli {
            #[command(subcommand)]
            cmd: LabBridgeCmd,
        }

        let parsed = TestCli::try_parse_from([
            "lab-bridge",
            "export-data-lab",
            "--dev-pool",
            "DEV_W1.jsonl",
            "--dev-pool",
            "DEV_W2.jsonl",
            "--sft-dir",
            "corpus_w2c",
            "--out-dir",
            "out_w2c",
        ])
        .expect("parse repeatable --dev-pool flags");
        match parsed.cmd {
            LabBridgeCmd::ExportDataLab { dev_pools, .. } => {
                assert_eq!(
                    dev_pools,
                    vec![PathBuf::from("DEV_W1.jsonl"), PathBuf::from("DEV_W2.jsonl")]
                );
            }
            _ => panic!("expected ExportDataLab variant"),
        }

        let root = fresh_temp_dir("repeatable_dev_pools");
        let dev_w1 = root.join("DEV_W1.jsonl");
        let dev_w2 = root.join("DEV_W2.jsonl");
        let sft_dir = root.join("corpus_w2c");
        let out_dir = root.join("out");
        fs::create_dir_all(&sft_dir).expect("mkdir sft_dir");

        write_jsonl_values(
            &dev_w1,
            &[
                serde_json::json!({
                    "task_id": "w1_triton_0",
                    "domain": "triton_blackwell_kernels",
                    "archetype": "swiglu_mlp",
                    "normalized_prompt_sha256": "np_w1_0",
                }),
                serde_json::json!({
                    "task_id": "shared_task_0",
                    "domain": "triton_blackwell_kernels",
                    "archetype": "swiglu_mlp",
                    "normalized_prompt_sha256": "np_shared_w1",
                }),
            ],
        );
        write_jsonl_values(
            &dev_w2,
            &[
                // Duplicate task_id should deduplicate deterministically (first-seen wins).
                serde_json::json!({
                    "task_id": "shared_task_0",
                    "domain": "triton_blackwell_kernels",
                    "archetype": "swiglu_mlp",
                    "normalized_prompt_sha256": "np_shared_w2_ignored",
                }),
                serde_json::json!({
                    "task_id": "w2_triton_0",
                    "domain": "triton_blackwell_kernels",
                    "archetype": "fused_rmsnorm",
                    "normalized_prompt_sha256": "np_w2_0",
                }),
            ],
        );
        write_jsonl_values(
            &sft_dir.join("sft_b2c_triton.jsonl"),
            &[
                serde_json::json!({
                    "task_id": "w1_triton_0",
                    "source": "gemini_neon",
                    "teacher_calls": 1,
                    "completion": "def swiglu_w1(): pass",
                }),
                serde_json::json!({
                    "task_id": "shared_task_0",
                    "source": "self_win_parent",
                    "teacher_calls": 0,
                    "completion": "def shared(): pass",
                }),
                serde_json::json!({
                    "task_id": "w2_triton_0",
                    "source": "gemini_neon",
                    "teacher_calls": 1,
                    "completion": "def rms_w2(): pass",
                }),
            ],
        );

        let summary = execute_export_data_lab(ExportDataLabConfig {
            dev_pools: vec![dev_w1, dev_w2],
            sft_dir,
            dev_hold: None,
            val_pool: None,
            lockbox_pool: None,
            out_dir: out_dir.clone(),
            min_archetype_survival_pct: 50,
            fail_on_wipeout: true,
        })
        .expect("merged DEV_W1 + DEV_W2 should pass");

        assert!(summary.ok);
        assert_eq!(summary.gen_train_rows, 3);
        assert_eq!(summary.coverage.total_dev_tasks, 3);
        assert_eq!(summary.coverage.unmatched_sft_rows, 0);

        let gen_raw = fs::read_to_string(out_dir.join("gen_train.jsonl")).expect("read gen_train");
        let gen_rows: Vec<serde_json::Value> = gen_raw
            .lines()
            .map(|l| serde_json::from_str(l).expect("parse row"))
            .collect();
        let shared = gen_rows
            .iter()
            .find(|r| r["task_id"] == "shared_task_0")
            .expect("shared row");
        assert_eq!(shared["normalized_parent"], "np_shared_w1");
        let w2 = gen_rows
            .iter()
            .find(|r| r["task_id"] == "w2_triton_0")
            .expect("w2 row");
        assert_eq!(w2["normalized_parent"], "np_w2_0");
        assert_eq!(w2["family"], "fused_rmsnorm");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_export_data_lab_fails_closed_on_unmatched_sft_rows() {
        let root = fresh_temp_dir("unmatched_sft");
        let dev_pool = root.join("DEV_W2.jsonl");
        let sft_dir = root.join("corpus_w2c");
        let out_dir = root.join("out");
        fs::create_dir_all(&sft_dir).expect("mkdir sft_dir");

        write_jsonl_values(
            &dev_pool,
            &[serde_json::json!({
                "task_id": "w2_known_0",
                "domain": "triton_blackwell_kernels",
                "archetype": "swiglu_mlp",
                "normalized_prompt_sha256": "np_w2_known_0",
            })],
        );
        write_jsonl_values(
            &sft_dir.join("sft_b2c_triton.jsonl"),
            &[
                serde_json::json!({
                    "task_id": "w2_known_0",
                    "source": "gemini_neon",
                    "teacher_calls": 1,
                    "completion": "def ok(): pass",
                }),
                serde_json::json!({
                    "task_id": "w1_orphan_99",
                    "source": "gemini_neon",
                    "teacher_calls": 1,
                    "completion": "def orphan(): pass",
                }),
            ],
        );

        let err = execute_export_data_lab(ExportDataLabConfig {
            dev_pools: vec![dev_pool.clone()],
            sft_dir: sft_dir.clone(),
            dev_hold: None,
            val_pool: None,
            lockbox_pool: None,
            out_dir: out_dir.clone(),
            min_archetype_survival_pct: 50,
            fail_on_wipeout: false,
        })
        .expect_err("expected fail-closed E_UNMATCHED_SFT_ROWS");

        let msg = err.to_string();
        assert!(
            msg.contains("E_UNMATCHED_SFT_ROWS"),
            "missing E_UNMATCHED_SFT_ROWS: {msg}"
        );
        assert!(
            msg.contains("w1_orphan_99"),
            "expected sample task_id in error: {msg}"
        );
        assert!(
            !out_dir.join("gen_train.jsonl").exists(),
            "gen_train.jsonl must never be written when unmatched SFT rows exist"
        );

        // Also fail closed when a matched DEV task has an empty normalized_prompt_sha256.
        let dev_empty_sha = root.join("DEV_empty_sha.jsonl");
        let sft_empty_sha = root.join("sft_empty_sha");
        fs::create_dir_all(&sft_empty_sha).expect("mkdir sft_empty_sha");
        write_jsonl_values(
            &dev_empty_sha,
            &[serde_json::json!({
                "task_id": "w2_no_sha",
                "domain": "triton_blackwell_kernels",
                "archetype": "swiglu_mlp",
                "normalized_prompt_sha256": "",
            })],
        );
        write_jsonl_values(
            &sft_empty_sha.join("sft_b2c_triton.jsonl"),
            &[serde_json::json!({
                "task_id": "w2_no_sha",
                "source": "gemini_neon",
                "teacher_calls": 1,
                "completion": "def ok(): pass",
            })],
        );
        let err_sha = execute_export_data_lab(ExportDataLabConfig {
            dev_pools: vec![dev_empty_sha],
            sft_dir: sft_empty_sha,
            dev_hold: None,
            val_pool: None,
            lockbox_pool: None,
            out_dir: root.join("out_empty_sha"),
            min_archetype_survival_pct: 50,
            fail_on_wipeout: false,
        })
        .expect_err("expected fail-closed E_EMPTY_NORMALIZED_PARENT");
        assert!(
            err_sha.to_string().contains("E_EMPTY_NORMALIZED_PARENT"),
            "unexpected error: {err_sha}"
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_pack_wave_run_resolves_per_wave_frozen_git_rev() {
        let root = fresh_temp_dir("git_rev_resolution");

        // 1) Historical fallback for wave_1d_routed when receipts lack git_rev and target_rev is "HEAD".
        let w1d = root.join("wave_1d_routed");
        fs::create_dir_all(&w1d).expect("mkdir w1d");
        write_pretty_json(
            &w1d.join("wave_custody_summary.json"),
            &serde_json::json!({"wave": 1, "fleet_custody": "restored", "promoted": true}),
        )
        .expect("write custody");
        let w1d_out = root.join("out_w1d");
        let w1d_sum = execute_pack_wave_run(&w1d, &w1d_out, "OnixResearch/rsi-lab", "HEAD")
            .expect("pack w1d");
        assert_eq!(w1d_sum.target_rev, "d962398f");

        let w1d_inputs: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(w1d_out.join("inputs.json")).expect("inputs"))
                .expect("parse inputs");
        let w1d_results: serde_json::Value = serde_json::from_str(
            &fs::read_to_string(w1d_out.join("results.json")).expect("results"),
        )
        .expect("parse results");
        let w1d_rsi: RsiRecordPayload = serde_json::from_str(
            &fs::read_to_string(w1d_out.join("rsi_record_payload.json")).expect("rsi payload"),
        )
        .expect("parse rsi payload");
        assert_eq!(w1d_inputs["target_rev"], "d962398f");
        assert_eq!(w1d_results["target_rev"], "d962398f");
        assert_eq!(w1d_rsi.target_rev, "d962398f");
        assert!(
            w1d_rsi.summary.starts_with("rev=d962398f "),
            "expected rev prefix in summary: {}",
            w1d_rsi.summary
        );

        // 2) Historical fallback for wave_2b_routed with target_rev = "auto" and "unknown" receipt git_rev.
        let w2b = root.join("wave_2b_routed");
        fs::create_dir_all(&w2b).expect("mkdir w2b");
        write_pretty_json(
            &w2b.join("wave_custody_summary.json"),
            &serde_json::json!({"wave": 2, "fleet_custody": "restored", "git_rev": "unknown"}),
        )
        .expect("write w2b custody");
        let w2b_out = root.join("out_w2b");
        let w2b_sum = execute_pack_wave_run(&w2b, &w2b_out, "OnixResearch/rsi-lab", "auto")
            .expect("pack w2b");
        assert_eq!(w2b_sum.target_rev, "234ea934");

        // 3) Receipt priority: custody > g0_smoke > lineage (tested with empty target_rev).
        let w3 = root.join("wave_3_routed");
        fs::create_dir_all(&w3).expect("mkdir w3");
        write_pretty_json(
            &w3.join("wave_lineage_receipt.json"),
            &serde_json::json!({"wave": 3, "decision": "HOLD", "git_rev": "lin33333"}),
        )
        .expect("write w3 lineage");
        let w3_out_lin = root.join("out_w3_lin");
        let s_lin = execute_pack_wave_run(&w3, &w3_out_lin, "OnixResearch/rsi-lab", "")
            .expect("pack w3 lineage");
        assert_eq!(s_lin.target_rev, "lin33333");

        write_pretty_json(
            &w3.join("g0_smoke_receipt.json"),
            &serde_json::json!({"passed": true, "wall_s": 50.0, "git_rev": "g0222222"}),
        )
        .expect("write w3 g0");
        let w3_out_g0 = root.join("out_w3_g0");
        let s_g0 = execute_pack_wave_run(&w3, &w3_out_g0, "OnixResearch/rsi-lab", "auto")
            .expect("pack w3 g0");
        assert_eq!(s_g0.target_rev, "g0222222");

        write_pretty_json(
            &w3.join("wave_custody_summary.json"),
            &serde_json::json!({"wave": 3, "fleet_custody": "restored", "git_rev": "cus11111"}),
        )
        .expect("write w3 custody");
        let w3_out_cus = root.join("out_w3_cus");
        let s_cus = execute_pack_wave_run(&w3, &w3_out_cus, "OnixResearch/rsi-lab", "HEAD")
            .expect("pack w3 custody");
        assert_eq!(s_cus.target_rev, "cus11111");

        // Explicit rev overrides auto-resolution.
        let w3_out_exp = root.join("out_w3_exp");
        let s_exp = execute_pack_wave_run(&w3, &w3_out_exp, "OnixResearch/rsi-lab", "deadbeef")
            .expect("pack w3 explicit");
        assert_eq!(s_exp.target_rev, "deadbeef");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_pack_wave_run_and_albi_emit_vs_placebo_metrics() {
        let root = fresh_temp_dir("vs_placebo_metrics");
        let w = root.join("wave_2b_routed");
        fs::create_dir_all(w.join("evals")).expect("mkdir evals");

        write_pretty_json(
            &w.join("wave_custody_summary.json"),
            &serde_json::json!({"wave": 2, "fleet_custody": "restored", "promoted": true}),
        )
        .expect("write custody");
        write_pretty_json(
            &w.join("evals/wave_2_scoreboard.json"),
            &serde_json::json!({
                "wave": 2,
                "pool_id": "VAL_W4",
                "decision": "PROMOTE",
                "promote": true,
                "parity_ratio": 0.80,
                "candidate_solve_rate": 0.6667,
                "neon_solve_rate": 0.8333,
                "vs_parent": {"net_gain": 6, "mcnemar_p_onesided": 0.015625},
                "vs_placebo": {"net_gain": 12, "mcnemar_p_onesided": 0.000488}
            }),
        )
        .expect("write scoreboard");

        let out_bundle = root.join("bundle");
        execute_pack_wave_run(&w, &out_bundle, "OnixResearch/rsi-lab", "auto")
            .expect("pack wave");
        let rsi: RsiRecordPayload = serde_json::from_str(
            &fs::read_to_string(out_bundle.join("rsi_record_payload.json")).expect("read rsi"),
        )
        .expect("parse rsi");
        assert_eq!(rsi.metrics.get("vs_placebo_net_gain"), Some(&12.0));
        assert_eq!(
            rsi.metrics.get("vs_placebo_mcnemar_p_onesided"),
            Some(&0.000488)
        );

        let albi_out = root.join("albi_summary.json");
        let albi = execute_emit_albi_summary(&root, &albi_out).expect("emit albi");
        assert_eq!(albi.waves.len(), 1);
        assert_eq!(albi.waves[0].vs_placebo_net_gain, Some(12));
        assert_eq!(albi.waves[0].vs_placebo_mcnemar_p_onesided, Some(0.000488));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_pack_wave_run_hygiene_bounds_and_falsified_outcomes() {
        let root = fresh_temp_dir("bounds_and_falsified");

        // Case A: E_RETENTION_REGRESSION -> falsified, plus TrainerOver6000s, DevCapOver7200s,
        // DevHoldB0TruncOver5Pct.
        let w_ret = root.join("wave_9a_routed");
        fs::create_dir_all(w_ret.join("corpus_w9")).expect("mkdir corpus");
        fs::create_dir_all(w_ret.join("evals")).expect("mkdir evals");

        write_pretty_json(
            &w_ret.join("g0_smoke_receipt.json"),
            &serde_json::json!({"passed": true, "wall_s": 1300.0, "truncation_rate": 0.02}),
        )
        .expect("write g0");
        write_pretty_json(
            &w_ret.join("corpus_w9/trainer_receipt_w9.json"),
            &serde_json::json!({
                "total_elapsed_secs": 6100.0,
                "jobs": [{"adapter_name": "B9_triton", "mean_kl": 0.12, "placebo_shuffled": false}]
            }),
        )
        .expect("write trainer");
        write_pretty_json(
            &w_ret.join("dev_hold_gate_receipt.json"),
            &serde_json::json!({
                "pool_id": "DEV_W9_HOLD",
                "decision": "PROCEED",
                "proceed": true,
                "net_gain": 4,
                "cand_trunc_rate": 0.02,
                "b0_trunc_rate": 0.09
            }),
        )
        .expect("write dev_hold");
        write_pretty_json(
            &w_ret.join("wave_custody_summary.json"),
            &serde_json::json!({"wave": 9, "fleet_custody": "restored", "promoted": false}),
        )
        .expect("write custody");
        write_pretty_json(
            &w_ret.join("evals/wave_9_scoreboard.json"),
            &serde_json::json!({
                "wave": 9,
                "pool_id": "VAL_W9",
                "decision": "HOLD",
                "promote": false,
                "failed_gates": ["E_RETENTION_REGRESSION"]
            }),
        )
        .expect("write scoreboard");

        let sum_ret = execute_pack_wave_run(
            &w_ret,
            &root.join("out_ret"),
            "OnixResearch/rsi-lab",
            "auto",
        )
        .expect("pack w_ret");
        assert_eq!(sum_ret.outcome, "falsified");
        assert_eq!(sum_ret.rsi_verdict, "fail");
        assert!(!sum_ret.promoted);
        assert!(
            sum_ret
                .bounds_violations
                .contains(&"E_BOUND_TRAINER_OVER_6000S".to_owned())
        );
        assert!(
            sum_ret
                .bounds_violations
                .contains(&"E_BOUND_DEV_CAP_OVER_7200S".to_owned())
        );
        assert!(
            sum_ret
                .bounds_violations
                .contains(&"E_BOUND_DEV_HOLD_B0_TRUNC_OVER_5PCT".to_owned())
        );

        // Case B: G0SmokeFailed (passed=false) -> E_BOUND_G0_SMOKE_FAILED + falsified even if scoreboard says PROMOTE.
        let w_g0 = root.join("wave_9b_routed");
        fs::create_dir_all(&w_g0).expect("mkdir w_g0");
        write_pretty_json(
            &w_g0.join("g0_smoke_receipt.json"),
            &serde_json::json!({"passed": false, "wall_s": 40.0, "truncation_rate": 0.01}),
        )
        .expect("write g0 fail");
        write_pretty_json(
            &w_g0.join("wave_9_scoreboard.json"),
            &serde_json::json!({"wave": 9, "decision": "PROMOTE", "promote": true}),
        )
        .expect("write scoreboard");
        let sum_g0 = execute_pack_wave_run(
            &w_g0,
            &root.join("out_g0"),
            "OnixResearch/rsi-lab",
            "auto",
        )
        .expect("pack w_g0");
        assert_eq!(sum_g0.outcome, "falsified");
        assert!(!sum_g0.promoted);
        assert!(
            sum_g0
                .bounds_violations
                .contains(&"E_BOUND_G0_SMOKE_FAILED".to_owned())
        );

        // Case C: G0SmokeFailed triggered by truncation_rate > 0.05 even when passed=true.
        let w_g0_trunc = root.join("wave_9c_routed");
        fs::create_dir_all(&w_g0_trunc).expect("mkdir w_g0_trunc");
        write_pretty_json(
            &w_g0_trunc.join("g0_smoke_receipt.json"),
            &serde_json::json!({"passed": true, "wall_s": 45.0, "truncation_rate": 0.08}),
        )
        .expect("write g0 trunc");
        let sum_g0_trunc = execute_pack_wave_run(
            &w_g0_trunc,
            &root.join("out_g0_trunc"),
            "OnixResearch/rsi-lab",
            "auto",
        )
        .expect("pack w_g0_trunc");
        assert_eq!(sum_g0_trunc.outcome, "falsified");
        assert!(
            sum_g0_trunc
                .bounds_violations
                .contains(&"E_BOUND_G0_SMOKE_FAILED".to_owned())
        );

        // Case D: E_TRUNCATION_CAP_EXCEEDED and E_VOID_RULE_SOLVABLE -> falsified.
        for (idx, marker) in ["E_TRUNCATION_CAP_EXCEEDED", "E_VOID_RULE_SOLVABLE"]
            .iter()
            .enumerate()
        {
            let wd = root.join(format!("wave_9d_{idx}"));
            fs::create_dir_all(&wd).expect("mkdir wd");
            write_pretty_json(
                &wd.join("wave_9_scoreboard.json"),
                &serde_json::json!({
                    "wave": 9,
                    "decision": "HOLD",
                    "promote": false,
                    "failed_gates": [marker]
                }),
            )
            .expect("write scoreboard");
            let s = execute_pack_wave_run(
                &wd,
                &root.join(format!("out_9d_{idx}")),
                "OnixResearch/rsi-lab",
                "auto",
            )
            .expect("pack wd");
            assert_eq!(s.outcome, "falsified", "marker {marker} must be falsified");
        }

        let _ = fs::remove_dir_all(&root);
    }
}

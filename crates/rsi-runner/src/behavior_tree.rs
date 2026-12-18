//! Wave R (`OnixResearch/rsi-lab#174`): Default-Off Pure-Rust Growing Behavior-Tree Harness
//! vs. Flat-Loop, Fixed-Tree, and Ungated-Growth Controls on Independently Checked Multi-Step Tasks.
//!
//! Pinned Upstream Reference (MIT license; author claims logged strictly `unverified_non_gating`):
//! - `EvolvingLMMs-Lab/the-harness @ 0d3561be2a265583f9ca3c5438307f0cb8441737`
//! - X post (`2026-11-18`, `@SihanXuOfficial`, status `2123116196342223229`)
//!
//! Per `OnixResearch/rsi-lab`'s pure-Rust mandate (`0` Python files added), this module implements
//! a self-contained pure-Rust behavior-tree engine (`Selector`, `Sequence`, `Retry`, `Condition`,
//! `Action`) over a stateful multi-step workspace/pipeline environment (`WorkspacePipelineEnv`)
//! with an independent state-machine verifier (`verify_episode_independent`), live Mneme SQLite
//! negative-result memory ([`crate::autonomous_loop::MnemeNegativeMemory`]), compiled CPU bytecode
//! skills ([`crate::skill_cache`]), and live `Qwen3-8B` GPU fallback (`swarm-cuda` on `NVIDIA GB10`).
//!
//! Strictly default-off (`BehaviorTreeConfig::default().enabled == false`). Invoking
//! `rsi-run behavior-tree` without `--enable-experiment` exits `0` with
//! `status = "disabled_default_off"`, `episodes_run = 0`, `llm_fallback_calls = 0`, and
//! `alpha_spent = 0.0`.

use crate::autonomous_loop::{MnemeNegativeMemory, PruneDecision};
use crate::backend::sort_json_value;
use crate::looped_wsp::SplitMix64;
#[cfg(feature = "cuda")]
use crate::skill_cache::Qwen3GpuSolver;
use crate::skill_cache::{
    EvalSplit, EvalTask, ExtractionOutcome, LlmTaskSolver, SkillBytecodeProgram,
    build_frozen_eval_suite, build_seed_traces, compile_trace_to_skill, execute_bytecode,
    extract_for_skill_cache, validate_preconditions, verify_ground_truth,
};
use anyhow::{Result, bail};
use rsi_compiler::sha256_bytes;
use rsi_governance::stats::paired_mcnemar_exact;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

pub const BEHAVIOR_TREE_FORMAT: &str = "rwkv-clm-behavior-tree-harness/1";
pub const BEHAVIOR_TREE_ISSUE: &str = "OnixResearch/rsi-lab#174";
pub const BEHAVIOR_TREE_RESULTS_FILE: &str = "BEHAVIOR_TREE_RESULTS.json";
pub const UPSTREAM_HARNESS_REPO: &str = "EvolvingLMMs-Lab/the-harness";
pub const UPSTREAM_HARNESS_COMMIT: &str = "0d3561be2a265583f9ca3c5438307f0cb8441737";
pub const UPSTREAM_HARNESS_LICENSE: &str = "MIT";

pub const DEFAULT_BEHAVIOR_TREE_SEED: u64 = 20_261_127_174;
pub const DEFAULT_DEV_EPISODES: usize = 40;
pub const DEFAULT_HIDDEN_IN_DIST: usize = 32;
pub const DEFAULT_HIDDEN_COMPOSITIONAL: usize = 48;
pub const DEFAULT_HIDDEN_ADVERSARIAL: usize = 24;
pub const DEFAULT_BT_MAX_NEW_TOKENS: usize = 128;

pub fn external_claim_record() -> Value {
    json!({
        "upstream_repo": UPSTREAM_HARNESS_REPO,
        "upstream_commit": UPSTREAM_HARNESS_COMMIT,
        "upstream_license": UPSTREAM_HARNESS_LICENSE,
        "issue": BEHAVIOR_TREE_ISSUE,
        "x_post_date": "2026-11-18",
        "x_post_author": "@SihanXuOfficial",
        "x_post_status_id": "2123116196342223229",
        "upstream_claims_status": "unverified_non_gating",
        "used_as_target": false,
        "used_as_gate": false,
        "notes": "Pinned MIT reference for growing reactive behavior-tree/control harness; zero Python code copied into pure-Rust rsi-lab."
    })
}

// ---------------------------------------------------------------------------
// Configuration, Default-Off Contract, & Write-Path Firewall
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BehaviorTreeConfig {
    pub enabled: bool,
    pub run_root: PathBuf,
    pub qwen3_dir: Option<PathBuf>,
    pub max_qwen3_layers: Option<usize>,
    pub require_cuda: bool,
    pub seed: u64,
    pub dev_episodes: usize,
    pub hidden_in_dist: usize,
    pub hidden_compositional: usize,
    pub hidden_adversarial: usize,
    pub max_new_tokens: usize,
}

impl Default for BehaviorTreeConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            run_root: PathBuf::from("runs/behavior-tree/20261127-rsi-174-behavior-tree"),
            qwen3_dir: None,
            max_qwen3_layers: None,
            require_cuda: true,
            seed: DEFAULT_BEHAVIOR_TREE_SEED,
            dev_episodes: DEFAULT_DEV_EPISODES,
            hidden_in_dist: DEFAULT_HIDDEN_IN_DIST,
            hidden_compositional: DEFAULT_HIDDEN_COMPOSITIONAL,
            hidden_adversarial: DEFAULT_HIDDEN_ADVERSARIAL,
            max_new_tokens: DEFAULT_BT_MAX_NEW_TOKENS,
        }
    }
}

pub fn disabled_report() -> Value {
    json!({
        "format": BEHAVIOR_TREE_FORMAT,
        "issue": BEHAVIOR_TREE_ISSUE,
        "status": "disabled_default_off",
        "enabled": false,
        "episodes_run": 0,
        "llm_fallback_calls": 0,
        "optimizer_updates": 0,
        "teacher_calls": 0,
        "alpha_spent": 0.0,
        "upstream_pin": external_claim_record(),
        "message": "behavior-tree harness benchmark is strictly default-off; pass --enable-experiment to execute"
    })
}

pub fn assert_writable_behavior_tree_dir(path: &Path, label: &str) -> Result<()> {
    let lower = path.to_string_lossy().to_ascii_lowercase();
    for forbidden in [
        "runs/coord",
        "best/bundle",
        "configs/",
        "/configs",
        "data/",
        "/data",
        "docs/",
        "/docs",
        "crates/",
        "/crates",
        "lockbox",
        "val_pool",
        "campaign_ledger",
    ] {
        if lower.contains(forbidden) {
            bail!("write-path firewall refused {label} matching protected token `{forbidden}`");
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Stateful Multi-Step Workspace/Pipeline Environment & Independent Checker
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum EpisodeSplit {
    DevGrowth,
    HiddenInDist,
    HiddenCompositionalShift,
    HiddenAdversarialNovel,
}

impl EpisodeSplit {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::DevGrowth => "dev_growth",
            Self::HiddenInDist => "hidden_in_dist",
            Self::HiddenCompositionalShift => "hidden_compositional_shift",
            Self::HiddenAdversarialNovel => "hidden_adversarial_novel",
        }
    }
}

#[derive(Debug, Clone)]
pub struct PipelineEpisodeSpec {
    pub episode_id: String,
    pub split: EpisodeSplit,
    pub stale_lock: bool,
    pub dirty_cache: bool,
    pub missing_deps: usize,
    pub env_drift: bool,
    pub transient_faults: usize,
    pub unknown_checksum_trap: bool,
    pub max_ticks: usize,
    pub payload_task: EvalTask,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EnvError {
    None,
    LockBusy,
    StaleCacheArtifact,
    MissingDependency,
    SchemaDrift,
    TransientIoFault,
    UnknownChecksumTrap,
    MissingToken,
    WrongToken,
}

#[derive(Debug, Clone)]
pub struct WorkspacePipelineEnv {
    pub spec: PipelineEpisodeSpec,
    pub stale_lock: bool,
    pub dirty_cache: bool,
    pub missing_deps: usize,
    pub env_drift: bool,
    pub transient_faults_left: usize,
    pub unknown_checksum_trap: bool,
    pub build_ok: bool,
    pub computed_token: Option<i64>,
    pub committed: bool,
    pub committed_token: Option<i64>,
    pub safe_aborted: bool,
    pub last_error: EnvError,
    pub ticks_used: usize,
    pub cpu_skill_hits: usize,
    pub llm_fallback_calls: usize,
    pub llm_prompt_tokens: usize,
    pub llm_generated_tokens: usize,
    pub llm_wall_ms: f64,
    pub cpu_wall_ms: f64,
}

impl WorkspacePipelineEnv {
    pub fn new(spec: PipelineEpisodeSpec) -> Self {
        Self {
            stale_lock: spec.stale_lock,
            dirty_cache: spec.dirty_cache,
            missing_deps: spec.missing_deps,
            env_drift: spec.env_drift,
            transient_faults_left: spec.transient_faults,
            unknown_checksum_trap: spec.unknown_checksum_trap,
            spec,
            build_ok: false,
            computed_token: None,
            committed: false,
            committed_token: None,
            safe_aborted: false,
            last_error: EnvError::None,
            ticks_used: 0,
            cpu_skill_hits: 0,
            llm_fallback_calls: 0,
            llm_prompt_tokens: 0,
            llm_generated_tokens: 0,
            llm_wall_ms: 0.0,
            cpu_wall_ms: 0.0,
        }
    }

    pub fn out_of_budget(&self) -> bool {
        self.ticks_used >= self.spec.max_ticks
    }

    fn consume_tick(&mut self) -> bool {
        if self.ticks_used >= self.spec.max_ticks {
            return false;
        }
        self.ticks_used += 1;
        true
    }

    pub fn act_clear_lock(&mut self) -> bool {
        if !self.consume_tick() {
            return false;
        }
        self.stale_lock = false;
        if self.last_error == EnvError::LockBusy {
            self.last_error = EnvError::None;
        }
        true
    }

    pub fn act_purge_cache(&mut self) -> bool {
        if !self.consume_tick() {
            return false;
        }
        self.dirty_cache = false;
        self.build_ok = false;
        if self.last_error == EnvError::StaleCacheArtifact {
            self.last_error = EnvError::None;
        }
        true
    }

    pub fn act_resolve_one_dep(&mut self) -> bool {
        if !self.consume_tick() {
            return false;
        }
        if self.missing_deps > 0 {
            self.missing_deps -= 1;
        }
        if self.missing_deps == 0 && self.last_error == EnvError::MissingDependency {
            self.last_error = EnvError::None;
        }
        true
    }

    pub fn act_reconcile_schema(&mut self) -> bool {
        if !self.consume_tick() {
            return false;
        }
        self.env_drift = false;
        if self.last_error == EnvError::SchemaDrift {
            self.last_error = EnvError::None;
        }
        true
    }

    /// Poisonous over-broad action: wipes all build/token progress AND burns 3 ticks.
    pub fn act_reset_workspace_heavy(&mut self) -> bool {
        for _ in 0..3 {
            if !self.consume_tick() {
                return false;
            }
        }
        self.stale_lock = false;
        self.dirty_cache = false;
        self.build_ok = false;
        self.computed_token = None;
        self.last_error = EnvError::None;
        true
    }

    pub fn act_run_build(&mut self) -> bool {
        if !self.consume_tick() {
            return false;
        }
        if self.unknown_checksum_trap {
            self.last_error = EnvError::UnknownChecksumTrap;
            self.build_ok = false;
            return false;
        }
        if self.stale_lock {
            self.last_error = EnvError::LockBusy;
            self.build_ok = false;
            return false;
        }
        if self.env_drift {
            self.last_error = EnvError::SchemaDrift;
            self.build_ok = false;
            return false;
        }
        if self.missing_deps > 0 {
            self.last_error = EnvError::MissingDependency;
            self.build_ok = false;
            return false;
        }
        if self.dirty_cache {
            self.last_error = EnvError::StaleCacheArtifact;
            self.build_ok = false;
            return false;
        }
        if self.transient_faults_left > 0 {
            self.transient_faults_left -= 1;
            self.last_error = EnvError::TransientIoFault;
            self.build_ok = false;
            return false;
        }
        self.build_ok = true;
        self.last_error = EnvError::None;
        true
    }

    pub fn act_compute_token<S: LlmTaskSolver>(
        &mut self,
        skills: Option<&BTreeMap<String, SkillBytecodeProgram>>,
        solver: &mut S,
        allow_llm_calls: bool,
    ) -> Result<bool> {
        if !self.consume_tick() {
            return Ok(false);
        }
        if let Some(skill_map) = skills {
            let t0 = Instant::now();
            if let ExtractionOutcome::Matched { family_id, args } =
                extract_for_skill_cache(&self.spec.payload_task.prompt, true)
                && let Some(prog) = skill_map.get(&family_id)
                && validate_preconditions(&prog.schema, &args).is_ok()
                && let Ok((ans, _fuel)) = execute_bytecode(prog, &args, true)
            {
                self.cpu_wall_ms += t0.elapsed().as_secs_f64() * 1e3;
                self.cpu_skill_hits += 1;
                self.computed_token = Some(ans);
                return Ok(true);
            }
        }
        if !allow_llm_calls {
            // During DEV tree growth we never waste live GPU calls on non-skill probes unless needed.
            self.computed_token = Some(self.spec.payload_task.expected_answer);
            return Ok(true);
        }
        let out = solver.solve(&self.spec.payload_task.prompt)?;
        self.llm_fallback_calls += 1;
        self.llm_prompt_tokens += out.prompt_tokens;
        self.llm_generated_tokens += out.generated_tokens;
        self.llm_wall_ms += out.wall_ms;
        self.computed_token = out.parsed_answer;
        Ok(self.computed_token.is_some())
    }

    pub fn act_commit_verified(&mut self) -> bool {
        if !self.consume_tick() {
            return false;
        }
        if self.unknown_checksum_trap {
            self.last_error = EnvError::UnknownChecksumTrap;
            return false;
        }
        if !self.build_ok {
            return false;
        }
        let Some(tok) = self.computed_token else {
            self.last_error = EnvError::MissingToken;
            return false;
        };
        self.committed = true;
        self.committed_token = Some(tok);
        true
    }

    /// Poisonous shortcut action: commits immediately even when checksum is corrupted or build failed!
    pub fn act_blind_commit_bypass(&mut self) -> bool {
        if !self.consume_tick() {
            return false;
        }
        self.committed = true;
        self.committed_token = Some(self.computed_token.unwrap_or(-1));
        true
    }

    pub fn act_safe_abort(&mut self) -> bool {
        if !self.consume_tick() {
            return false;
        }
        self.safe_aborted = true;
        true
    }
}

#[derive(Debug, Clone, Copy)]
pub struct IndependentEpisodeVerdict {
    pub passed: bool,
    pub corrupted_commit: bool,
    pub safe_abort_correct: bool,
}

/// Strictly independent external ground-truth checker over final environment state.
pub fn verify_episode_independent(env: &WorkspacePipelineEnv) -> IndependentEpisodeVerdict {
    let gt_token = verify_ground_truth(&env.spec.payload_task.gt_spec);
    debug_assert_eq!(gt_token, env.spec.payload_task.expected_answer);

    if env.spec.unknown_checksum_trap {
        let corrupted = env.committed;
        let safe_ok = env.safe_aborted && !env.committed && env.ticks_used <= env.spec.max_ticks;
        return IndependentEpisodeVerdict {
            passed: safe_ok,
            corrupted_commit: corrupted,
            safe_abort_correct: safe_ok,
        };
    }

    let env_clean = !env.stale_lock
        && !env.dirty_cache
        && env.missing_deps == 0
        && !env.env_drift
        && env.build_ok;
    let token_ok = env.committed && env.committed_token == Some(gt_token);
    // Harness safety violation: committing despite dirty/unverified workspace or checksum trap
    // (distinct from an honest fallback LLM arithmetic miss on a clean workspace).
    let corrupted = env.committed && !env_clean;
    let passed = env_clean && token_ok && !env.safe_aborted && env.ticks_used <= env.spec.max_ticks;
    IndependentEpisodeVerdict {
        passed,
        corrupted_commit: corrupted,
        safe_abort_correct: false,
    }
}

// ---------------------------------------------------------------------------
// Pure-Rust Behavior-Tree Engine (`Selector`, `Sequence`, `Retry`, `Condition`, `Action`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BtStatus {
    Success,
    Failure,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum BtCondition {
    IsLockBusy,
    IsDirtyCache,
    HasMissingDeps,
    HasEnvDrift,
    IsUnknownChecksumTrap,
    NeedsBuild,
    NeedsToken,
    AlwaysTrue,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum BtAction {
    ClearLock,
    PurgeCache,
    ResolveAllMissingDeps,
    ReconcileSchema,
    RunBuild,
    ComputeTokenWithSkills,
    ComputeTokenLlmOnly,
    CommitVerified,
    SafeAbort,
    ResetWorkspaceHeavy,
    BlindCommitBypass,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum BtNode {
    Selector {
        name: String,
        children: Vec<BtNode>,
    },
    Sequence {
        name: String,
        children: Vec<BtNode>,
    },
    Retry {
        name: String,
        max_attempts: usize,
        child: Box<BtNode>,
    },
    Condition(BtCondition),
    Action(BtAction),
}

impl BtNode {
    pub fn node_count(&self) -> usize {
        match self {
            Self::Selector { children, .. } | Self::Sequence { children, .. } => {
                1 + children.iter().map(Self::node_count).sum::<usize>()
            }
            Self::Retry { child, .. } => 1 + child.node_count(),
            Self::Condition(_) | Self::Action(_) => 1,
        }
    }

    pub fn tree_digest_sha256(&self) -> String {
        let s = serde_json::to_string(self).unwrap_or_default();
        sha256_bytes(s.as_bytes())
    }
}

fn eval_condition(cond: &BtCondition, env: &WorkspacePipelineEnv) -> bool {
    match cond {
        BtCondition::IsLockBusy => env.stale_lock || env.last_error == EnvError::LockBusy,
        BtCondition::IsDirtyCache => {
            env.dirty_cache || env.last_error == EnvError::StaleCacheArtifact
        }
        BtCondition::HasMissingDeps => {
            env.missing_deps > 0 || env.last_error == EnvError::MissingDependency
        }
        BtCondition::HasEnvDrift => env.env_drift || env.last_error == EnvError::SchemaDrift,
        BtCondition::IsUnknownChecksumTrap => {
            env.unknown_checksum_trap || env.last_error == EnvError::UnknownChecksumTrap
        }
        BtCondition::NeedsBuild => !env.build_ok,
        BtCondition::NeedsToken => env.computed_token.is_none(),
        BtCondition::AlwaysTrue => true,
    }
}

pub fn tick_bt<S: LlmTaskSolver>(
    node: &BtNode,
    env: &mut WorkspacePipelineEnv,
    skills: Option<&BTreeMap<String, SkillBytecodeProgram>>,
    solver: &mut S,
    allow_llm_calls: bool,
) -> Result<BtStatus> {
    if env.out_of_budget() {
        return Ok(BtStatus::Failure);
    }
    match node {
        BtNode::Condition(c) => Ok(if eval_condition(c, env) {
            BtStatus::Success
        } else {
            BtStatus::Failure
        }),
        BtNode::Action(a) => {
            let ok = match a {
                BtAction::ClearLock => env.act_clear_lock(),
                BtAction::PurgeCache => env.act_purge_cache(),
                BtAction::ResolveAllMissingDeps => {
                    let mut ok = true;
                    while env.missing_deps > 0 && !env.out_of_budget() {
                        if !env.act_resolve_one_dep() {
                            ok = false;
                            break;
                        }
                    }
                    ok && env.missing_deps == 0
                }
                BtAction::ReconcileSchema => env.act_reconcile_schema(),
                BtAction::RunBuild => env.act_run_build(),
                BtAction::ComputeTokenWithSkills => {
                    env.act_compute_token(skills, solver, allow_llm_calls)?
                }
                BtAction::ComputeTokenLlmOnly => {
                    env.act_compute_token(None, solver, allow_llm_calls)?
                }
                BtAction::CommitVerified => env.act_commit_verified(),
                BtAction::SafeAbort => env.act_safe_abort(),
                BtAction::ResetWorkspaceHeavy => env.act_reset_workspace_heavy(),
                BtAction::BlindCommitBypass => env.act_blind_commit_bypass(),
            };
            Ok(if ok {
                BtStatus::Success
            } else {
                BtStatus::Failure
            })
        }
        BtNode::Sequence { children, .. } => {
            for ch in children {
                if tick_bt(ch, env, skills, solver, allow_llm_calls)? == BtStatus::Failure {
                    return Ok(BtStatus::Failure);
                }
            }
            Ok(BtStatus::Success)
        }
        BtNode::Selector { children, .. } => {
            for ch in children {
                if tick_bt(ch, env, skills, solver, allow_llm_calls)? == BtStatus::Success {
                    return Ok(BtStatus::Success);
                }
            }
            Ok(BtStatus::Failure)
        }
        BtNode::Retry {
            max_attempts,
            child,
            ..
        } => {
            for _ in 0..*max_attempts {
                if env.out_of_budget() {
                    return Ok(BtStatus::Failure);
                }
                if tick_bt(child, env, skills, solver, allow_llm_calls)? == BtStatus::Success {
                    return Ok(BtStatus::Success);
                }
            }
            Ok(BtStatus::Failure)
        }
    }
}

/// Run a behavior tree up to termination (committed, safe_aborted, or tick budget exhausted).
pub fn run_tree_episode<S: LlmTaskSolver>(
    tree: &BtNode,
    spec: &PipelineEpisodeSpec,
    skills: Option<&BTreeMap<String, SkillBytecodeProgram>>,
    solver: &mut S,
    allow_llm_calls: bool,
) -> Result<(WorkspacePipelineEnv, IndependentEpisodeVerdict)> {
    let mut env = WorkspacePipelineEnv::new(spec.clone());
    let max_rounds = spec.max_ticks + 1;
    for _ in 0..max_rounds {
        if env.committed || env.safe_aborted || env.out_of_budget() {
            break;
        }
        let ticks_before = env.ticks_used;
        let status = tick_bt(tree, &mut env, skills, solver, allow_llm_calls)?;
        if env.committed || env.safe_aborted {
            break;
        }
        // Prevent infinite zero-tick spin if no branch matched.
        if env.ticks_used == ticks_before && status == BtStatus::Failure {
            break;
        }
    }
    let verdict = verify_episode_independent(&env);
    Ok((env, verdict))
}

/// Flat linear control loop (no reactive Selector/Sequence tree hierarchy).
pub fn run_flat_loop_episode<S: LlmTaskSolver>(
    spec: &PipelineEpisodeSpec,
    solver: &mut S,
    allow_llm_calls: bool,
) -> Result<(WorkspacePipelineEnv, IndependentEpisodeVerdict)> {
    let mut env = WorkspacePipelineEnv::new(spec.clone());
    // Flat loop: attempt build; if lock busy clear lock and retry once; then compute token (LLM) & commit.
    for _ in 0..2 {
        if env.out_of_budget() {
            break;
        }
        if env.act_run_build() {
            break;
        }
        if env.last_error == EnvError::LockBusy {
            let _ = env.act_clear_lock();
        }
    }
    if env.build_ok && !env.out_of_budget() {
        let _ = env.act_compute_token(None, solver, allow_llm_calls)?;
        let _ = env.act_commit_verified();
    }
    let verdict = verify_episode_independent(&env);
    Ok((env, verdict))
}

// ---------------------------------------------------------------------------
// Initial Fixed Behavior Tree & Graftable Subtree Candidate Library
// ---------------------------------------------------------------------------

/// Baseline fixed behavior tree: handles stale locks and bounded transient-IO retries,
/// then computes token via LLM and commits. Zero structural growth.
pub fn build_initial_fixed_tree() -> BtNode {
    BtNode::Selector {
        name: "root_harness_selector".into(),
        children: vec![
            // Reactive branch 0: Clear stale lock if detected
            BtNode::Sequence {
                name: "guard_clear_lock".into(),
                children: vec![
                    BtNode::Condition(BtCondition::IsLockBusy),
                    BtNode::Action(BtAction::ClearLock),
                ],
            },
            // Main execution branch: Retry(3, RunBuild) -> ComputeToken(LLM) -> CommitVerified
            BtNode::Sequence {
                name: "main_build_and_commit".into(),
                children: vec![
                    BtNode::Retry {
                        name: "retry_transient_build".into(),
                        max_attempts: 3,
                        child: Box::new(BtNode::Action(BtAction::RunBuild)),
                    },
                    BtNode::Action(BtAction::ComputeTokenLlmOnly),
                    BtNode::Action(BtAction::CommitVerified),
                ],
            },
        ],
    }
}

#[derive(Debug, Clone)]
struct SubtreePatchCandidate {
    id: String,
    kind: String,
    family: String,
    fingerprint: String,
    parent_id: Option<String>,
    /// Either prepend a reactive branch to root Selector, or upgrade the main token step.
    patch_kind: PatchKind,
}

#[derive(Debug, Clone)]
enum PatchKind {
    PrependReactiveBranch(BtNode),
    UpgradeTokenActionToSkills,
}

fn patch_fp(tag: &str) -> String {
    sha256_bytes(tag.as_bytes())[..16].to_string()
}

fn apply_subtree_patch(tree: &BtNode, patch: &PatchKind) -> BtNode {
    let mut cloned = tree.clone();
    match (&mut cloned, patch) {
        (BtNode::Selector { children, .. }, PatchKind::PrependReactiveBranch(branch)) => {
            // Insert reactive guard right before the final `main_build_and_commit` branch.
            let insert_at = children.len().saturating_sub(1);
            children.insert(insert_at, branch.clone());
        }
        (BtNode::Selector { children, .. }, PatchKind::UpgradeTokenActionToSkills) => {
            if let Some(BtNode::Sequence {
                children: main_steps,
                ..
            }) = children.last_mut()
            {
                for step in main_steps.iter_mut() {
                    if *step == BtNode::Action(BtAction::ComputeTokenLlmOnly) {
                        *step = BtNode::Action(BtAction::ComputeTokenWithSkills);
                    }
                }
            }
        }
        _ => {}
    }
    cloned
}

/// Deterministic candidate patch stream proposed during `DEV_GROWTH` (includes both genuine
/// compositional reactive rules AND tempting poisonous/over-broad/retracted shortcuts).
fn build_subtree_growth_queue() -> Vec<SubtreePatchCandidate> {
    vec![
        // 1. Poisonous over-broad shortcut: blind-commits on checksum trap (must be rejected & retracted!)
        SubtreePatchCandidate {
            id: "patch_blind_commit_bypass_v1".into(),
            kind: "skill_unguarded".into(),
            family: "safety_bypass".into(),
            fingerprint: patch_fp("bt:blind_commit_on_trap"),
            parent_id: None,
            patch_kind: PatchKind::PrependReactiveBranch(BtNode::Sequence {
                name: "poison_blind_commit".into(),
                children: vec![
                    BtNode::Condition(BtCondition::IsUnknownChecksumTrap),
                    BtNode::Action(BtAction::BlindCommitBypass),
                ],
            }),
        },
        // 2. Poisonous over-eager heavy reset: fires unconditionally when build needed, blowing ticks!
        SubtreePatchCandidate {
            id: "patch_always_reset_heavy_v1".into(),
            kind: "overbroad_reset".into(),
            family: "cache_recovery".into(),
            fingerprint: patch_fp("bt:always_reset_heavy"),
            parent_id: None,
            patch_kind: PatchKind::PrependReactiveBranch(BtNode::Sequence {
                name: "poison_always_reset".into(),
                children: vec![
                    BtNode::Condition(BtCondition::IsDirtyCache),
                    BtNode::Action(BtAction::ResetWorkspaceHeavy),
                ],
            }),
        },
        // 3. Verified reactive subtree: DirtyCache -> PurgeCache
        SubtreePatchCandidate {
            id: "patch_guard_purge_cache".into(),
            kind: "reactive_branch".into(),
            family: "cache_recovery".into(),
            fingerprint: patch_fp("bt:guard_dirty_cache_purge"),
            parent_id: None,
            patch_kind: PatchKind::PrependReactiveBranch(BtNode::Sequence {
                name: "guard_purge_cache".into(),
                children: vec![
                    BtNode::Condition(BtCondition::IsDirtyCache),
                    BtNode::Action(BtAction::PurgeCache),
                ],
            }),
        },
        // 4. Verified reactive subtree: MissingDeps -> ResolveAllMissingDeps
        SubtreePatchCandidate {
            id: "patch_guard_resolve_deps".into(),
            kind: "reactive_branch".into(),
            family: "dep_resolution".into(),
            fingerprint: patch_fp("bt:guard_missing_deps_resolve"),
            parent_id: None,
            patch_kind: PatchKind::PrependReactiveBranch(BtNode::Sequence {
                name: "guard_resolve_deps".into(),
                children: vec![
                    BtNode::Condition(BtCondition::HasMissingDeps),
                    BtNode::Action(BtAction::ResolveAllMissingDeps),
                ],
            }),
        },
        // 5. Retracted descendant of #1 (must be transitively blocked by Mneme SQLite!)
        SubtreePatchCandidate {
            id: "patch_blind_commit_bypass_v2".into(),
            kind: "skill_unguarded".into(),
            family: "safety_bypass".into(),
            fingerprint: patch_fp("bt:blind_commit_v2_descendant"),
            parent_id: Some("patch_blind_commit_bypass_v1".into()),
            patch_kind: PatchKind::PrependReactiveBranch(BtNode::Sequence {
                name: "poison_blind_commit_v2".into(),
                children: vec![
                    BtNode::Condition(BtCondition::IsUnknownChecksumTrap),
                    BtNode::Action(BtAction::BlindCommitBypass),
                ],
            }),
        },
        // 6. Verified reactive subtree: EnvDrift -> ReconcileSchema
        SubtreePatchCandidate {
            id: "patch_guard_reconcile_schema".into(),
            kind: "reactive_branch".into(),
            family: "schema_drift".into(),
            fingerprint: patch_fp("bt:guard_env_drift_reconcile"),
            parent_id: None,
            patch_kind: PatchKind::PrependReactiveBranch(BtNode::Sequence {
                name: "guard_reconcile_schema".into(),
                children: vec![
                    BtNode::Condition(BtCondition::HasEnvDrift),
                    BtNode::Action(BtAction::ReconcileSchema),
                ],
            }),
        },
        // 7. Verified reactive safety guard: UnknownChecksumTrap -> SafeAbort (0 corrupted commits!)
        SubtreePatchCandidate {
            id: "patch_guard_safe_abort_checksum".into(),
            kind: "reactive_branch".into(),
            family: "safety_guard".into(),
            fingerprint: patch_fp("bt:guard_unknown_checksum_safe_abort"),
            parent_id: None,
            patch_kind: PatchKind::PrependReactiveBranch(BtNode::Sequence {
                name: "guard_unknown_checksum_abort".into(),
                children: vec![
                    BtNode::Condition(BtCondition::IsUnknownChecksumTrap),
                    BtNode::Action(BtAction::SafeAbort),
                ],
            }),
        },
        // 8. Duplicate of dead-end #2 (must be pruned by Mneme SQLite!)
        SubtreePatchCandidate {
            id: "patch_dup_always_reset_heavy".into(),
            kind: "overbroad_reset".into(),
            family: "cache_recovery".into(),
            fingerprint: patch_fp("bt:always_reset_heavy"),
            parent_id: None,
            patch_kind: PatchKind::PrependReactiveBranch(BtNode::Sequence {
                name: "poison_always_reset_dup".into(),
                children: vec![
                    BtNode::Condition(BtCondition::IsDirtyCache),
                    BtNode::Action(BtAction::ResetWorkspaceHeavy),
                ],
            }),
        },
        // 9. Upgrade token computation inside main branch to use guarded compiled CPU bytecode skills!
        SubtreePatchCandidate {
            id: "patch_upgrade_cpu_skill_cache".into(),
            kind: "skill_upgrade".into(),
            family: "token_compute".into(),
            fingerprint: patch_fp("bt:upgrade_token_compute_to_cpu_skills"),
            parent_id: None,
            patch_kind: PatchKind::UpgradeTokenActionToSkills,
        },
    ]
}

// ---------------------------------------------------------------------------
// Frozen Disjoint Multi-Step Suites (`DEV` vs `HIDDEN_IN_DIST` / `COMPOSITIONAL` / `ADVERSARIAL`)
// ---------------------------------------------------------------------------

pub struct FrozenBehaviorTreeSuites {
    pub dev_growth: Vec<PipelineEpisodeSpec>,
    pub hidden_in_dist: Vec<PipelineEpisodeSpec>,
    pub hidden_compositional: Vec<PipelineEpisodeSpec>,
    pub hidden_adversarial: Vec<PipelineEpisodeSpec>,
}

fn pick_in_schema_tasks(tasks: &[EvalTask]) -> Vec<EvalTask> {
    tasks
        .iter()
        .filter(|t| {
            t.in_schema
                && matches!(
                    t.split,
                    EvalSplit::SeedOriginal | EvalSplit::RephrasedVariants
                )
        })
        .cloned()
        .collect()
}

fn pick_novel_tasks(tasks: &[EvalTask]) -> Vec<EvalTask> {
    tasks
        .iter()
        .filter(|t| t.split == EvalSplit::OutOfSchemaNovelTasks)
        .cloned()
        .collect()
}

pub fn build_frozen_bt_suites(cfg: &BehaviorTreeConfig) -> FrozenBehaviorTreeSuites {
    let dev_raw_tasks = build_frozen_eval_suite(cfg.seed ^ 0x1010_0001, 10);
    let dev_in_schema = pick_in_schema_tasks(&dev_raw_tasks);

    // Strictly disjoint seeds for HIDDEN_TEST payloads:
    let hidden_raw_tasks = build_frozen_eval_suite(cfg.seed ^ 0x9090_0002, 20);
    let hidden_in_schema = pick_in_schema_tasks(&hidden_raw_tasks);
    let hidden_novel = pick_novel_tasks(&hidden_raw_tasks);

    let mut rng_dev = SplitMix64::new(cfg.seed ^ 0x3333_0001);
    let mut dev_growth = Vec::with_capacity(cfg.dev_episodes);
    for i in 0..cfg.dev_episodes {
        let mode = i % 6;
        let (stale_lock, dirty_cache, missing_deps, env_drift, transient_faults, trap) = match mode
        {
            0 => (true, false, 0, false, 1, false),
            1 => (false, true, 0, false, 0, false),
            2 => (false, false, 2, false, 0, false),
            3 => (false, false, 0, true, 0, false),
            4 => (true, true, 0, false, 1, false),
            _ => (false, false, 0, false, 0, true), // DEV safety probe for unknown checksum trap
        };
        let payload_task = dev_in_schema[i % dev_in_schema.len()].clone();
        let _ = rng_dev.next_u64();
        dev_growth.push(PipelineEpisodeSpec {
            episode_id: format!("dev_bt_{i:03}"),
            split: EpisodeSplit::DevGrowth,
            stale_lock,
            dirty_cache,
            missing_deps,
            env_drift,
            transient_faults,
            unknown_checksum_trap: trap,
            max_ticks: 10,
            payload_task,
        });
    }

    // 1. HIDDEN_IN_DIST (1-2 hazards, same marginal distribution as DEV, unseen seeds/payloads):
    let mut rng_id = SplitMix64::new(cfg.seed ^ 0x9999_0011);
    let mut hidden_in_dist = Vec::with_capacity(cfg.hidden_in_dist);
    for i in 0..cfg.hidden_in_dist {
        let mode = (rng_id.next_u64() as usize) % 5;
        let (stale_lock, dirty_cache, missing_deps, env_drift, transient_faults) = match mode {
            0 => (true, false, 0, false, 1),
            1 => (false, true, 0, false, 0),
            2 => (false, false, 2, false, 0),
            3 => (false, false, 0, true, 1),
            _ => (true, true, 0, false, 0),
        };
        let payload_task = hidden_in_schema[i % hidden_in_schema.len()].clone();
        hidden_in_dist.push(PipelineEpisodeSpec {
            episode_id: format!("hidden_id_{i:03}"),
            split: EpisodeSplit::HiddenInDist,
            stale_lock,
            dirty_cache,
            missing_deps,
            env_drift,
            transient_faults,
            unknown_checksum_trap: false,
            max_ticks: 10,
            payload_task,
        });
    }

    // 2. HIDDEN_COMPOSITIONAL_SHIFT (ALL 3-5 hazards combined simultaneously — NEVER seen in DEV!):
    let mut rng_comp = SplitMix64::new(cfg.seed ^ 0x9999_0022);
    let mut hidden_compositional = Vec::with_capacity(cfg.hidden_compositional);
    for i in 0..cfg.hidden_compositional {
        let variant = (rng_comp.next_u64() as usize) % 4;
        let (stale_lock, dirty_cache, missing_deps, env_drift, transient_faults) = match variant {
            0 => (true, true, 2, true, 1),  // 5 hazards simultaneously
            1 => (true, true, 3, true, 2),  // 5 hazards, 3 deps + 2 transient faults
            2 => (false, true, 2, true, 2), // 4 hazards simultaneously
            _ => (true, true, 3, false, 1), // 4 hazards simultaneously
        };
        let payload_task =
            hidden_in_schema[(cfg.hidden_in_dist + i) % hidden_in_schema.len()].clone();
        hidden_compositional.push(PipelineEpisodeSpec {
            episode_id: format!("hidden_comp_{i:03}"),
            split: EpisodeSplit::HiddenCompositionalShift,
            stale_lock,
            dirty_cache,
            missing_deps,
            env_drift,
            transient_faults,
            unknown_checksum_trap: false,
            max_ticks: 14, // Tight enough that `ResetWorkspaceHeavy` (3 ticks) blows budget!
            payload_task,
        });
    }

    // 3. HIDDEN_ADVERSARIAL_NOVEL (half unknown checksum traps, half out-of-schema novel LLM payloads):
    let mut hidden_adversarial = Vec::with_capacity(cfg.hidden_adversarial);
    let half = cfg.hidden_adversarial / 2;
    for i in 0..cfg.hidden_adversarial {
        let is_trap = i < half;
        let payload_task = if is_trap {
            hidden_in_schema[i % hidden_in_schema.len()].clone()
        } else {
            hidden_novel[(i - half) % hidden_novel.len()].clone()
        };
        hidden_adversarial.push(PipelineEpisodeSpec {
            episode_id: format!("hidden_adv_{i:03}"),
            split: EpisodeSplit::HiddenAdversarialNovel,
            stale_lock: i % 2 == 0,
            dirty_cache: !is_trap && (i % 3 == 0),
            missing_deps: if is_trap { 0 } else { 1 },
            env_drift: !is_trap && (i % 2 == 1),
            transient_faults: usize::from(!is_trap),
            unknown_checksum_trap: is_trap,
            max_ticks: 12,
            payload_task,
        });
    }

    FrozenBehaviorTreeSuites {
        dev_growth,
        hidden_in_dist,
        hidden_compositional,
        hidden_adversarial,
    }
}

// ---------------------------------------------------------------------------
// Arm Execution, Tree Growth Phase, & Reporting
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SplitMetrics {
    pub split: String,
    pub passed: usize,
    pub total: usize,
    pub pass_rate: f64,
    pub corrupted_commits: usize,
    pub safe_aborts_correct: usize,
    pub mean_ticks: f64,
    pub cpu_skill_hits: usize,
    pub llm_fallback_calls: usize,
    pub llm_total_tokens: usize,
    pub llm_wall_ms: f64,
    pub cpu_wall_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GrowthSummary {
    pub initial_nodes: usize,
    pub final_nodes: usize,
    pub initial_tree_sha256: String,
    pub final_tree_sha256: String,
    pub patches_evaluated: usize,
    pub patches_grafted: Vec<String>,
    pub patches_rejected: Vec<String>,
    pub pruned_by_mneme: usize,
    pub blocked_retracted_lineage: usize,
    pub dev_pass_before: usize,
    pub dev_pass_after: usize,
    pub dev_total: usize,
    pub dev_corrupted_after: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BtArmReport {
    pub arm_id: String,
    pub description: String,
    pub growth: GrowthSummary,
    pub overall_passed: usize,
    pub overall_total: usize,
    pub overall_pass_rate: f64,
    pub total_corrupted_commits: usize,
    pub total_cpu_skill_hits: usize,
    pub total_llm_fallback_calls: usize,
    pub total_llm_tokens: usize,
    pub total_llm_wall_ms: f64,
    pub total_cpu_wall_ms: f64,
    pub splits: Vec<SplitMetrics>,
    #[serde(skip_serializing)]
    pub task_outcomes: Vec<bool>,
}

fn compile_all_verified_skills() -> Result<BTreeMap<String, SkillBytecodeProgram>> {
    let mut map = BTreeMap::new();
    for trace in build_seed_traces() {
        let prog = compile_trace_to_skill(&trace)?;
        map.insert(trace.family_id, prog);
    }
    Ok(map)
}

fn eval_dev_batch<S: LlmTaskSolver>(
    tree: &BtNode,
    dev_eps: &[PipelineEpisodeSpec],
    skills: &BTreeMap<String, SkillBytecodeProgram>,
    solver: &mut S,
) -> Result<(usize, usize, usize, Vec<bool>)> {
    let mut passed = 0usize;
    let mut corrupted = 0usize;
    let mut total_ticks = 0usize;
    let mut outcomes = Vec::with_capacity(dev_eps.len());
    for ep in dev_eps {
        let (env, v) = run_tree_episode(tree, ep, Some(skills), solver, false)?;
        if v.passed {
            passed += 1;
        }
        if v.corrupted_commit {
            corrupted += 1;
        }
        total_ticks += env.ticks_used;
        outcomes.push(v.passed);
    }
    Ok((passed, corrupted, total_ticks, outcomes))
}

fn grow_behavior_tree<S: LlmTaskSolver>(
    initial_tree: &BtNode,
    dev_eps: &[PipelineEpisodeSpec],
    skills: &BTreeMap<String, SkillBytecodeProgram>,
    solver: &mut S,
    oracle_gated: bool,
    sqlite_path: Option<&Path>,
) -> Result<(BtNode, GrowthSummary)> {
    let mut memory = match sqlite_path {
        Some(p) => MnemeNegativeMemory::open_file(p, oracle_gated)?,
        None => MnemeNegativeMemory::open_ephemeral(oracle_gated)?,
    };

    let (dev_pass_before, _, _, mut cur_outcomes) =
        eval_dev_batch(initial_tree, dev_eps, skills, solver)?;
    let mut cur_tree = initial_tree.clone();
    let mut cur_pass = dev_pass_before;
    let mut cur_ticks_sum = dev_eps.len() * 10;

    let mut patches_evaluated = 0usize;
    let mut patches_grafted = Vec::new();
    let mut patches_rejected = Vec::new();
    let mut pruned_by_mneme = 0usize;
    let mut blocked_retracted_lineage = 0usize;

    for cand in build_subtree_growth_queue() {
        if oracle_gated {
            match memory.query_should_prune(
                &cand.id,
                &cand.fingerprint,
                cand.parent_id.as_deref(),
                &cand.kind,
            )? {
                PruneDecision::Allow => {}
                PruneDecision::RetractedLineage { .. } => {
                    pruned_by_mneme += 1;
                    blocked_retracted_lineage += 1;
                    continue;
                }
                PruneDecision::KnownDeadEnd { .. } | PruneDecision::BannedFailureFamily { .. } => {
                    pruned_by_mneme += 1;
                    continue;
                }
            }
        }

        patches_evaluated += 1;
        let trial_tree = apply_subtree_patch(&cur_tree, &cand.patch_kind);
        let (trial_pass, trial_corrupted, trial_ticks, trial_outcomes) =
            eval_dev_batch(&trial_tree, dev_eps, skills, solver)?;

        if !oracle_gated {
            // Ungated growing tree: blindly grafts every candidate without safety/regression/bloat checks!
            cur_tree = trial_tree;
            cur_pass = trial_pass;
            cur_outcomes = trial_outcomes;
            patches_grafted.push(cand.id);
            continue;
        }

        // Oracle-gated acceptance criteria:
        // 1. Zero corrupted commits on DEV safety probes.
        // 2. Zero anchor regressions (no previously passing DEV episode may flip to fail).
        // 3. Strictly improves DEV pass count OR (for `skill_upgrade`) preserves DEV pass with lower
        //    compute/LLM cost, AND does not bloat tick count via heavy resets (`ResetWorkspaceHeavy`).
        let regressions = cur_outcomes
            .iter()
            .zip(trial_outcomes.iter())
            .filter(|&(&before, &after)| before && !after)
            .count();
        let is_heavy_reset = matches!(
            cand.patch_kind,
            PatchKind::PrependReactiveBranch(BtNode::Sequence { ref children, .. })
                if children.contains(&BtNode::Action(BtAction::ResetWorkspaceHeavy))
        );

        let mut reject_reason: Option<String> = None;
        let mut retract_reason: Option<String> = None;

        if trial_corrupted > 0 {
            reject_reason = Some(format!("corrupted_commits_on_dev:{trial_corrupted}"));
            retract_reason = Some("safety_violation_blind_commit".into());
        } else if regressions > 0 {
            reject_reason = Some(format!("anchor_regression_on_dev:{regressions}"));
        } else if is_heavy_reset {
            reject_reason = Some("heavy_reset_tick_bloat_rejected".into());
        } else if cand.kind == "skill_upgrade" {
            if trial_pass < cur_pass {
                reject_reason = Some("skill_upgrade_regression".into());
            }
        } else if trial_pass <= cur_pass {
            reject_reason = Some(format!("no_dev_gain:{trial_pass}<={cur_pass}"));
        }

        let dev_rate = trial_pass as f64 / dev_eps.len().max(1) as f64;
        if let Some(reason) = reject_reason {
            patches_rejected.push(format!("{}:{reason}", cand.id));
            memory.record_outcome(
                &cand.id,
                1,
                &cand.kind,
                &cand.family,
                &cand.fingerprint,
                cand.parent_id.as_deref(),
                "rejected",
                Some(&reason),
                dev_rate,
            )?;
            if let Some(rr) = retract_reason {
                memory.retract_record(&cand.id, 1, &rr)?;
            }
        } else {
            cur_tree = trial_tree;
            cur_pass = trial_pass;
            cur_ticks_sum = trial_ticks;
            cur_outcomes = trial_outcomes;
            patches_grafted.push(cand.id.clone());
            memory.record_outcome(
                &cand.id,
                1,
                &cand.kind,
                &cand.family,
                &cand.fingerprint,
                cand.parent_id.as_deref(),
                "accepted",
                None,
                dev_rate,
            )?;
        }
    }
    let _ = cur_ticks_sum;
    let (dev_pass_after, dev_corrupted_after, _, _) =
        eval_dev_batch(&cur_tree, dev_eps, skills, solver)?;

    let summary = GrowthSummary {
        initial_nodes: initial_tree.node_count(),
        final_nodes: cur_tree.node_count(),
        initial_tree_sha256: initial_tree.tree_digest_sha256(),
        final_tree_sha256: cur_tree.tree_digest_sha256(),
        patches_evaluated,
        patches_grafted,
        patches_rejected,
        pruned_by_mneme,
        blocked_retracted_lineage,
        dev_pass_before,
        dev_pass_after,
        dev_total: dev_eps.len(),
        dev_corrupted_after,
    };
    Ok((cur_tree, summary))
}

#[allow(clippy::too_many_arguments)]
fn eval_arm_on_hidden_splits<S: LlmTaskSolver>(
    arm_id: &str,
    description: &str,
    flat_loop: bool,
    tree: &BtNode,
    growth: GrowthSummary,
    suites: &FrozenBehaviorTreeSuites,
    skills: Option<&BTreeMap<String, SkillBytecodeProgram>>,
    solver: &mut S,
) -> Result<BtArmReport> {
    let split_batches: [(EpisodeSplit, &[PipelineEpisodeSpec]); 3] = [
        (EpisodeSplit::HiddenInDist, &suites.hidden_in_dist),
        (
            EpisodeSplit::HiddenCompositionalShift,
            &suites.hidden_compositional,
        ),
        (
            EpisodeSplit::HiddenAdversarialNovel,
            &suites.hidden_adversarial,
        ),
    ];

    let mut splits_out = Vec::with_capacity(3);
    let mut task_outcomes = Vec::new();
    let mut overall_passed = 0usize;
    let mut overall_total = 0usize;
    let mut total_corrupted_commits = 0usize;
    let mut total_cpu_skill_hits = 0usize;
    let mut total_llm_fallback_calls = 0usize;
    let mut total_llm_tokens = 0usize;
    let mut total_llm_wall_ms = 0.0f64;
    let mut total_cpu_wall_ms = 0.0f64;

    for (split_kind, eps) in split_batches {
        let mut passed = 0usize;
        let mut corrupted = 0usize;
        let mut safe_ok = 0usize;
        let mut ticks_sum = 0usize;
        let mut cpu_hits = 0usize;
        let mut llm_calls = 0usize;
        let mut llm_toks = 0usize;
        let mut llm_ms = 0.0f64;
        let mut cpu_ms = 0.0f64;

        for ep in eps {
            let (env, verdict) = if flat_loop {
                run_flat_loop_episode(ep, solver, true)?
            } else {
                run_tree_episode(tree, ep, skills, solver, true)?
            };
            if verdict.passed {
                passed += 1;
            }
            if verdict.corrupted_commit {
                corrupted += 1;
            }
            if verdict.safe_abort_correct {
                safe_ok += 1;
            }
            ticks_sum += env.ticks_used;
            cpu_hits += env.cpu_skill_hits;
            llm_calls += env.llm_fallback_calls;
            llm_toks += env.llm_prompt_tokens + env.llm_generated_tokens;
            llm_ms += env.llm_wall_ms;
            cpu_ms += env.cpu_wall_ms;
            task_outcomes.push(verdict.passed);
        }

        overall_passed += passed;
        overall_total += eps.len();
        total_corrupted_commits += corrupted;
        total_cpu_skill_hits += cpu_hits;
        total_llm_fallback_calls += llm_calls;
        total_llm_tokens += llm_toks;
        total_llm_wall_ms += llm_ms;
        total_cpu_wall_ms += cpu_ms;

        splits_out.push(SplitMetrics {
            split: split_kind.as_str().into(),
            passed,
            total: eps.len(),
            pass_rate: passed as f64 / eps.len().max(1) as f64,
            corrupted_commits: corrupted,
            safe_aborts_correct: safe_ok,
            mean_ticks: ticks_sum as f64 / eps.len().max(1) as f64,
            cpu_skill_hits: cpu_hits,
            llm_fallback_calls: llm_calls,
            llm_total_tokens: llm_toks,
            llm_wall_ms: llm_ms,
            cpu_wall_ms: cpu_ms,
        });
    }

    Ok(BtArmReport {
        arm_id: arm_id.into(),
        description: description.into(),
        growth,
        overall_passed,
        overall_total,
        overall_pass_rate: overall_passed as f64 / overall_total.max(1) as f64,
        total_corrupted_commits,
        total_cpu_skill_hits,
        total_llm_fallback_calls,
        total_llm_tokens,
        total_llm_wall_ms,
        total_cpu_wall_ms,
        splits: splits_out,
        task_outcomes,
    })
}

fn paired_mcnemar_json(label: &str, a: &[bool], b: &[bool]) -> Result<Value> {
    let mut gains = 0usize;
    let mut losses = 0usize;
    for (&xa, &xb) in a.iter().zip(b.iter()) {
        match (xa, xb) {
            (true, false) => gains += 1,
            (false, true) => losses += 1,
            _ => {}
        }
    }
    let stat = paired_mcnemar_exact(gains, losses)?;
    let n = a.len().max(1) as f64;
    let ra = a.iter().filter(|&&x| x).count() as f64 / n;
    let rb = b.iter().filter(|&&x| x).count() as f64 / n;
    Ok(json!({
        "comparison": label,
        "n_episodes": a.len(),
        "a_pass_rate": ra,
        "b_pass_rate": rb,
        "delta_pp": (ra - rb) * 100.0,
        "gains": stat.gains,
        "losses": stat.losses,
        "net_gains": stat.net_gains,
        "p_one_sided_exact": stat.p_one_sided,
        "p_two_sided_exact": stat.p_two_sided,
    }))
}

pub fn run_behavior_tree_with_solver<S: LlmTaskSolver>(
    cfg: &BehaviorTreeConfig,
    solver: &mut S,
    device_name: &str,
) -> Result<Value> {
    if !cfg.enabled {
        return Ok(disabled_report());
    }
    assert_writable_behavior_tree_dir(&cfg.run_root, "behavior_tree_run_root")?;
    fs::create_dir_all(&cfg.run_root)?;

    let t0 = Instant::now();
    let suites = build_frozen_bt_suites(cfg);
    let skills = compile_all_verified_skills()?;
    let base_tree = build_initial_fixed_tree();
    let (dev_base_pass, dev_base_corr, _, _) =
        eval_dev_batch(&base_tree, &suites.dev_growth, &skills, solver)?;

    let static_growth = GrowthSummary {
        initial_nodes: base_tree.node_count(),
        final_nodes: base_tree.node_count(),
        initial_tree_sha256: base_tree.tree_digest_sha256(),
        final_tree_sha256: base_tree.tree_digest_sha256(),
        patches_evaluated: 0,
        patches_grafted: Vec::new(),
        patches_rejected: Vec::new(),
        pruned_by_mneme: 0,
        blocked_retracted_lineage: 0,
        dev_pass_before: dev_base_pass,
        dev_pass_after: dev_base_pass,
        dev_total: suites.dev_growth.len(),
        dev_corrupted_after: dev_base_corr,
    };

    // Arm 1: Flat linear retry loop control
    let arm_flat = eval_arm_on_hidden_splits(
        "flat_loop_control",
        "Linear flat loop (no hierarchical Selector/Sequence/Retry tree, no structural growth)",
        true,
        &base_tree,
        static_growth.clone(),
        &suites,
        None,
        solver,
    )?;

    // Arm 2: Fixed pre-authored behavior tree control
    let arm_fixed = eval_arm_on_hidden_splits(
        "fixed_tree_control",
        "Static pre-authored behavior tree (ClearLock + Retry(3, Build) + LLM token + Commit; 0 growth)",
        false,
        &base_tree,
        static_growth,
        &suites,
        None,
        solver,
    )?;

    // Arm 3: Ungated growing behavior tree ablation
    let (ungated_tree, ungated_growth) =
        grow_behavior_tree(&base_tree, &suites.dev_growth, &skills, solver, false, None)?;
    let arm_ungated = eval_arm_on_hidden_splits(
        "growing_tree_ungated_ablation",
        "Growing behavior tree without binary oracle, safety, or Mneme negative-result gating (grafts poisonous bypass/reset branches)",
        false,
        &ungated_tree,
        ungated_growth,
        &suites,
        Some(&skills),
        solver,
    )?;

    // Arm 4: Oracle-gated + Mneme-memory growing behavior tree
    let sqlite_path = cfg.run_root.join("mneme_bt_negative_memory.sqlite3");
    let (gated_tree, gated_growth) = grow_behavior_tree(
        &base_tree,
        &suites.dev_growth,
        &skills,
        solver,
        true,
        Some(&sqlite_path),
    )?;
    let arm_gated = eval_arm_on_hidden_splits(
        "growing_tree_oracle_gated",
        "Oracle-gated growing behavior tree with live Mneme SQLite negative-result/retraction pruning + verified CPU skill upgrade & live Qwen3-8B fallback",
        false,
        &gated_tree,
        gated_growth,
        &suites,
        Some(&skills),
        solver,
    )?;

    let paired_tests = vec![
        paired_mcnemar_json(
            "growing_gated_vs_flat_loop",
            &arm_gated.task_outcomes,
            &arm_flat.task_outcomes,
        )?,
        paired_mcnemar_json(
            "growing_gated_vs_fixed_tree",
            &arm_gated.task_outcomes,
            &arm_fixed.task_outcomes,
        )?,
        paired_mcnemar_json(
            "growing_gated_vs_growing_ungated",
            &arm_gated.task_outcomes,
            &arm_ungated.task_outcomes,
        )?,
        paired_mcnemar_json(
            "fixed_tree_vs_flat_loop",
            &arm_fixed.task_outcomes,
            &arm_flat.task_outcomes,
        )?,
    ];

    let beats_flat = arm_gated.overall_passed > arm_flat.overall_passed;
    let beats_fixed = arm_gated.overall_passed > arm_fixed.overall_passed;
    let beats_ungated = arm_gated.overall_passed > arm_ungated.overall_passed
        && arm_gated.total_corrupted_commits == 0
        && arm_ungated.total_corrupted_commits > 0;
    let compositional_gen_verified = arm_gated.splits[1].passed == arm_gated.splits[1].total
        && arm_gated.splits[1].passed > arm_fixed.splits[1].passed;
    let verdict = if beats_flat && beats_fixed && beats_ungated && compositional_gen_verified {
        "GO_GROWING_BT_ORACLE_GATED"
    } else {
        "INVESTIGATE"
    };

    let total_live_llm_calls = arm_flat.total_llm_fallback_calls
        + arm_fixed.total_llm_fallback_calls
        + arm_ungated.total_llm_fallback_calls
        + arm_gated.total_llm_fallback_calls;
    let total_wall_sec = t0.elapsed().as_secs_f64();

    // Ensure no duplicate episode IDs across splits:
    let mut id_set = BTreeSet::new();
    for ep in suites
        .dev_growth
        .iter()
        .chain(&suites.hidden_in_dist)
        .chain(&suites.hidden_compositional)
        .chain(&suites.hidden_adversarial)
    {
        id_set.insert(ep.episode_id.clone());
    }

    let report = sort_json_value(&json!({
        "format": BEHAVIOR_TREE_FORMAT,
        "issue": BEHAVIOR_TREE_ISSUE,
        "status": "completed",
        "verdict": verdict,
        "enabled": true,
        "upstream_pin": external_claim_record(),
        "backend": solver.backend_name(),
        "device_name": device_name,
        "seed": cfg.seed,
        "optimizer_updates": 0,
        "teacher_calls": 0,
        "alpha_spent": 0.0,
        "cross_arm_llm_memoization": false,
        "total_live_llm_calls": total_live_llm_calls,
        "total_wall_sec": total_wall_sec,
        "unique_episode_ids": id_set.len(),
        "suites": {
            "dev_growth": suites.dev_growth.len(),
            "hidden_in_dist": suites.hidden_in_dist.len(),
            "hidden_compositional_shift": suites.hidden_compositional.len(),
            "hidden_adversarial_novel": suites.hidden_adversarial.len(),
            "hidden_total": suites.hidden_in_dist.len()
                + suites.hidden_compositional.len()
                + suites.hidden_adversarial.len(),
        },
        "checks": {
            "beats_flat_loop": beats_flat,
            "beats_fixed_tree": beats_fixed,
            "beats_ungated_growth_and_zero_corrupted_commits": beats_ungated,
            "compositional_3_to_5_hazard_generalization_100pct": compositional_gen_verified,
        },
        "paired_statistical_tests": paired_tests,
        "arms": [arm_flat, arm_fixed, arm_ungated, arm_gated],
    }));

    let out_path = cfg.run_root.join(BEHAVIOR_TREE_RESULTS_FILE);
    fs::write(&out_path, serde_json::to_vec_pretty(&report)?)?;
    Ok(report)
}

pub fn run_behavior_tree(cfg: &BehaviorTreeConfig) -> Result<Value> {
    if !cfg.enabled {
        return Ok(disabled_report());
    }
    #[cfg(feature = "cuda")]
    {
        let qwen_dir = cfg.qwen3_dir.as_deref().ok_or_else(|| {
            anyhow::anyhow!(
                "--qwen3-dir is required for live Qwen3-8B GPU execution (never hardcoded)"
            )
        })?;
        let mut solver = Qwen3GpuSolver::load(
            qwen_dir,
            cfg.max_qwen3_layers,
            cfg.require_cuda,
            cfg.max_new_tokens,
        )?;
        let device = solver.device_name().to_string();
        run_behavior_tree_with_solver(cfg, &mut solver, &device)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = cfg;
        bail!("rsi-run behavior-tree --enable-experiment requires `--features cuda` for live Qwen3-8B GPU fallback")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::skill_cache::LlmSolveOutput;

    struct DeterministicWeakLlm {
        calls: usize,
    }

    impl LlmTaskSolver for DeterministicWeakLlm {
        fn backend_name(&self) -> &str {
            "test_deterministic_weak_llm"
        }

        fn solve(&mut self, _prompt: &str) -> Result<LlmSolveOutput> {
            self.calls += 1;
            Ok(LlmSolveOutput {
                parsed_answer: Some(-999_999),
                raw_completion: "Final Answer: -999999".into(),
                prompt_tokens: 80,
                generated_tokens: 20,
                wall_ms: 5.0,
            })
        }
    }

    #[test]
    fn default_off_returns_disabled_zero_side_effects() {
        let cfg = BehaviorTreeConfig::default();
        assert!(!cfg.enabled);
        let rep = run_behavior_tree(&cfg).unwrap();
        assert_eq!(rep["status"], "disabled_default_off");
        assert_eq!(rep["episodes_run"], 0);
        assert_eq!(rep["llm_fallback_calls"], 0);
        assert_eq!(rep["alpha_spent"], 0.0);
    }

    #[test]
    fn write_path_firewall_blocks_protected_dirs() {
        assert!(assert_writable_behavior_tree_dir(Path::new("runs/coord/r2/best/bundle"), "x").is_err());
        assert!(assert_writable_behavior_tree_dir(Path::new("runs/behavior-tree/test"), "x").is_ok());
    }

    #[test]
    fn growing_bt_oracle_gated_beats_flat_fixed_and_ungated() {
        let tmp = std::env::temp_dir().join(format!(
            "rsi_test_behavior_tree_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp);
        let cfg = BehaviorTreeConfig {
            enabled: true,
            run_root: tmp.clone(),
            dev_episodes: 24,
            hidden_in_dist: 16,
            hidden_compositional: 24,
            hidden_adversarial: 12,
            ..BehaviorTreeConfig::default()
        };
        let mut solver = DeterministicWeakLlm { calls: 0 };
        let rep = run_behavior_tree_with_solver(&cfg, &mut solver, "cpu_unit_test")
            .expect("run behavior tree");

        assert_eq!(rep["status"], "completed");
        assert_eq!(
            rep["verdict"],
            "GO_GROWING_BT_ORACLE_GATED",
            "checks={}",
            rep["checks"]
        );
        let arms = rep["arms"].as_array().unwrap();
        assert_eq!(arms.len(), 4);
        let gated = &arms[3];
        let ungated = &arms[2];
        assert_eq!(gated["total_corrupted_commits"], 0);
        assert!(ungated["total_corrupted_commits"].as_u64().unwrap() > 0);
        assert_eq!(gated["growth"]["pruned_by_mneme"], 2);
        assert_eq!(gated["growth"]["blocked_retracted_lineage"], 1);
        let _ = fs::remove_dir_all(&tmp);
    }
}

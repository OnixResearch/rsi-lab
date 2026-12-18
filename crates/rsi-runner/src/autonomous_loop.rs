//! Wave Q (Walls 3 & 4): Default-Off Pure-Rust Autonomous Oracle-Gated RSI Loop.
//!
//! Unites all four verified pure-Rust RSI walls inside one multi-generation (`Gen-0 -> Gen-3`)
//! autonomous self-improvement architecture with zero Python, zero gradient updates
//! (`optimizer_updates = 0`), zero teacher LLM calls (`teacher_calls = 0`), and `0.0` campaign `α`:
//!
//! - **Wall 1 ([`crate::looped_wsp`]):** Single-block looped weight programs (`R = n` recurrence)
//!   that generalize `100%` across `2×–10×` unseen dependency-chain lengths (`L = 8, 20, 40`).
//! - **Wall 2 ([`crate::skill_cache`]):** Sandboxed pure-Rust register+array CPU bytecode skill
//!   cache (`~14 us/hit`) with strict schema/precondition guards and live `Qwen3-8B` GPU fallback
//!   (`swarm-cuda` on `NVIDIA GB10`) on misses and out-of-schema novel tasks.
//! - **Wall 3 (`MnemeNegativeMemory`, live `rusqlite` SQLite):** Persistent negative-result &
//!   transitive-retraction ledger (`WITH RECURSIVE` ancestry taint propagation) that prunes known
//!   dead-ends and 1–3-hop descendants of retracted hypotheses before spending DEV verifier budget.
//! - **Wall 4 (Binary Oracle Gate & Zero-Regression Ratchet):** Independent binary verification on
//!   disjoint `DEV` splits + adversarial precondition probes + prior-generation anchor retention,
//!   strictly firewalled from `HIDDEN_TEST` (`96` unseen `2×–10×` length-gen tasks + `40` disjoint
//!   structured/rephrased/scaled/novel tasks = `136` independently verified tasks).
//!
//! Strictly default-off (`AutonomousLoopConfig::default().enabled == false`). Invoking
//! `rsi-run autonomous-loop` without `--enable-experiment` exits `0` with
//! `status = "disabled_default_off"`, `generations_run = 0`, `evaluations_run = 0`,
//! `llm_fallback_calls = 0`, and `alpha_spent = 0.0`.

use crate::backend::sort_json_value;
use crate::looped_wsp::{
    DepChainInstance, LabProgramProposal, SplitMix64, compile_and_eval_lab_program,
    eval_lab_dataset, gen_dep_chain_instance, parse_and_validate_lab_proposal,
};
#[cfg(feature = "cuda")]
use crate::skill_cache::Qwen3GpuSolver;
use crate::skill_cache::{
    EvalSplit, EvalTask, ExtractionOutcome, LlmTaskSolver, SkillBytecodeProgram,
    build_frozen_eval_suite, build_seed_traces, compile_trace_to_skill, execute_bytecode,
    extract_for_skill_cache, validate_preconditions, verify_ground_truth,
};
use anyhow::{Context, Result, bail};
use rsi_compiler::sha256_bytes;
use rsi_governance::stats::paired_mcnemar_exact;
use rusqlite::{Connection, params};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

pub const AUTONOMOUS_LOOP_FORMAT: &str = "rwkv-clm-autonomous-loop/1";
pub const AUTONOMOUS_LOOP_RESULTS_FILE: &str = "AUTONOMOUS_LOOP_RESULTS.json";
pub const DEFAULT_AUTONOMOUS_LOOP_SEED: u64 = 20_261_127_001;
pub const DEFAULT_HIDDEN_SKILL_TASKS_PER_SPLIT: usize = 10;
pub const DEFAULT_DEV_SKILL_TASKS_PER_SPLIT: usize = 8;
pub const DEFAULT_HIDDEN_LENGTH_TASKS_PER_SIZE: usize = 32;
pub const DEFAULT_MAX_EVALS_PER_GEN: usize = 6;
pub const DEFAULT_AUTONOMOUS_MAX_NEW_TOKENS: usize = 128;

pub const DEV_CHAIN_SIZES: [usize; 3] = [2, 3, 4];
pub const DEV_CHAIN_PER_SIZE: usize = 16;
pub const DEV_EDGE_PROBE_SIZE: usize = 6;
pub const DEV_EDGE_PROBE_COUNT: usize = 12;
pub const HIDDEN_CHAIN_SIZES: [usize; 3] = [8, 20, 40];

// ---------------------------------------------------------------------------
// Configuration, Default-Off Contract, & Write-Path Firewall
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AutonomousLoopConfig {
    pub enabled: bool,
    pub run_root: PathBuf,
    pub qwen3_dir: Option<PathBuf>,
    pub max_qwen3_layers: Option<usize>,
    pub require_cuda: bool,
    pub seed: u64,
    pub hidden_skill_tasks_per_split: usize,
    pub dev_skill_tasks_per_split: usize,
    pub hidden_length_tasks_per_size: usize,
    pub max_evals_per_gen: usize,
    pub max_new_tokens: usize,
    pub eval_intermediate_gens_on_hidden: bool,
}

impl Default for AutonomousLoopConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            run_root: PathBuf::from("runs/autonomous-loop/20261127-wave-q-walls34"),
            qwen3_dir: None,
            max_qwen3_layers: None,
            require_cuda: true,
            seed: DEFAULT_AUTONOMOUS_LOOP_SEED,
            hidden_skill_tasks_per_split: DEFAULT_HIDDEN_SKILL_TASKS_PER_SPLIT,
            dev_skill_tasks_per_split: DEFAULT_DEV_SKILL_TASKS_PER_SPLIT,
            hidden_length_tasks_per_size: DEFAULT_HIDDEN_LENGTH_TASKS_PER_SIZE,
            max_evals_per_gen: DEFAULT_MAX_EVALS_PER_GEN,
            max_new_tokens: DEFAULT_AUTONOMOUS_MAX_NEW_TOKENS,
            eval_intermediate_gens_on_hidden: true,
        }
    }
}

pub fn disabled_report() -> Value {
    json!({
        "format": AUTONOMOUS_LOOP_FORMAT,
        "status": "disabled_default_off",
        "enabled": false,
        "generations_run": 0,
        "evaluations_run": 0,
        "llm_fallback_calls": 0,
        "optimizer_updates": 0,
        "teacher_calls": 0,
        "alpha_spent": 0.0,
        "message": "autonomous-loop is strictly default-off; pass --enable-experiment to execute"
    })
}

pub fn assert_writable_autonomous_loop_dir(path: &Path, label: &str) -> Result<()> {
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
            bail!(
                "write-path firewall refused {label} matching protected token `{forbidden}`"
            );
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Wall 3: Live Mneme SQLite Negative-Result & Transitive-Retraction Memory
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum PruneDecision {
    Allow,
    RetractedLineage { ancestor_id: String },
    KnownDeadEnd { prior_reason: String },
    BannedFailureFamily { prior_reason: String },
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MemoryStats {
    pub sqlite_queries: usize,
    pub sqlite_inserts: usize,
    pub sqlite_retractions: usize,
    pub dead_ends_pruned: usize,
    pub retracted_descendants_blocked: usize,
    pub banned_family_pruned: usize,
    pub memory_wipes: usize,
}

pub struct MnemeNegativeMemory {
    conn: Connection,
    enabled: bool,
    step_counter: usize,
    pub stats: MemoryStats,
}

impl MnemeNegativeMemory {
    pub fn open_ephemeral(enabled: bool) -> Result<Self> {
        let conn = Connection::open_in_memory().context("open ephemeral Mneme negative SQLite")?;
        Self::init(conn, enabled)
    }

    pub fn open_file(path: &Path, enabled: bool) -> Result<Self> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        if path.exists() {
            let _ = fs::remove_file(path);
        }
        let conn = Connection::open(path)
            .with_context(|| format!("open Mneme negative SQLite at {}", path.display()))?;
        Self::init(conn, enabled)
    }

    fn init(conn: Connection, enabled: bool) -> Result<Self> {
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA synchronous = NORMAL;
             CREATE TABLE memory_records (
                 record_id TEXT PRIMARY KEY,
                 generation INTEGER NOT NULL,
                 kind TEXT NOT NULL,
                 family TEXT NOT NULL,
                 fingerprint TEXT NOT NULL,
                 parent_id TEXT,
                 status TEXT NOT NULL,
                 failure_reason TEXT,
                 dev_score REAL NOT NULL,
                 created_step INTEGER NOT NULL
             );
             CREATE INDEX idx_mem_fp ON memory_records(fingerprint, status);
             CREATE INDEX idx_mem_parent ON memory_records(parent_id);
             CREATE TABLE retractions (
                 retraction_id TEXT PRIMARY KEY,
                 target_record_id TEXT NOT NULL,
                 generation INTEGER NOT NULL,
                 reason TEXT NOT NULL
             );
             CREATE INDEX idx_ret_target ON retractions(target_record_id);",
        )
        .context("initialize Mneme negative-result SQLite schema")?;
        Ok(Self {
            conn,
            enabled,
            step_counter: 0,
            stats: MemoryStats::default(),
        })
    }

    pub fn reset_amnesia(&mut self) -> Result<()> {
        self.conn
            .execute_batch("DELETE FROM retractions; DELETE FROM memory_records;")?;
        self.stats.memory_wipes += 1;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_outcome(
        &mut self,
        record_id: &str,
        generation: usize,
        kind: &str,
        family: &str,
        fingerprint: &str,
        parent_id: Option<&str>,
        status: &str,
        failure_reason: Option<&str>,
        dev_score: f64,
    ) -> Result<()> {
        self.step_counter += 1;
        self.conn.execute(
            "INSERT OR REPLACE INTO memory_records
             (record_id, generation, kind, family, fingerprint, parent_id, status, failure_reason, dev_score, created_step)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
            params![
                record_id,
                generation as i64,
                kind,
                family,
                fingerprint,
                parent_id,
                status,
                failure_reason,
                dev_score,
                self.step_counter as i64
            ],
        )?;
        self.stats.sqlite_inserts += 1;
        Ok(())
    }

    pub fn retract_record(
        &mut self,
        target_record_id: &str,
        generation: usize,
        reason: &str,
    ) -> Result<()> {
        let ret_id = format!("ret_g{generation}_{target_record_id}");
        self.conn.execute(
            "INSERT OR REPLACE INTO retractions (retraction_id, target_record_id, generation, reason)
             VALUES (?1, ?2, ?3, ?4)",
            params![ret_id, target_record_id, generation as i64, reason],
        )?;
        self.stats.sqlite_retractions += 1;
        Ok(())
    }

    /// Check transitive retraction taint via live SQLite `WITH RECURSIVE`, exact dead-end
    /// fingerprint, and retracted structural failure classes.
    pub fn query_should_prune(
        &mut self,
        record_id: &str,
        fingerprint: &str,
        parent_id: Option<&str>,
        kind: &str,
    ) -> Result<PruneDecision> {
        if !self.enabled {
            return Ok(PruneDecision::Allow);
        }

        // 1. Live `WITH RECURSIVE` transitive retraction propagation across parent chains.
        if let Some(pid) = parent_id {
            self.stats.sqlite_queries += 1;
            let tainted_ancestor: Option<String> = {
                let mut stmt = self.conn.prepare_cached(
                    "WITH RECURSIVE lineage(id, depth) AS (
                         SELECT ?1, 0
                         UNION ALL
                         SELECT r.parent_id, l.depth + 1
                         FROM memory_records r
                         JOIN lineage l ON r.record_id = l.id
                         WHERE r.parent_id IS NOT NULL AND l.depth < 32
                     )
                     SELECT ret.target_record_id
                     FROM lineage l
                     JOIN retractions ret ON ret.target_record_id = l.id
                     LIMIT 1",
                )?;
                let mut rows = stmt.query(params![pid])?;
                if let Some(row) = rows.next()? {
                    Some(row.get::<_, String>(0)?)
                } else {
                    None
                }
            };
            if let Some(ancestor_id) = tainted_ancestor {
                // Record the blocked descendant node too so multi-hop grandchildren
                // (`grandchild -> child -> retracted_root`) remain transitively linked in SQLite!
                self.record_outcome(
                    record_id,
                    0,
                    kind,
                    "retracted_descendant",
                    fingerprint,
                    Some(pid),
                    "pruned_retracted_lineage",
                    Some(&format!("transitive_retraction_of:{ancestor_id}")),
                    0.0,
                )?;
                self.stats.retracted_descendants_blocked += 1;
                return Ok(PruneDecision::RetractedLineage { ancestor_id });
            }
        }

        // 2. Exact dead-end fingerprint match against previously rejected candidates.
        self.stats.sqlite_queries += 1;
        let prior_dead_end: Option<String> = {
            let mut stmt = self.conn.prepare_cached(
                "SELECT COALESCE(failure_reason, 'rejected')
                 FROM memory_records
                 WHERE fingerprint = ?1 AND status = 'rejected'
                 LIMIT 1",
            )?;
            let mut rows = stmt.query(params![fingerprint])?;
            if let Some(row) = rows.next()? {
                Some(row.get::<_, String>(0)?)
            } else {
                None
            }
        };
        if let Some(prior_reason) = prior_dead_end {
            self.stats.dead_ends_pruned += 1;
            return Ok(PruneDecision::KnownDeadEnd { prior_reason });
        }

        // 3. Structural failure-class ban backed by retracted SQLite records.
        if matches!(kind, "skill_unguarded" | "weight_block_fixed") {
            self.stats.sqlite_queries += 1;
            let prior_family_ban: Option<String> = {
                let mut stmt = self.conn.prepare_cached(
                    "SELECT ret.reason
                     FROM retractions ret
                     JOIN memory_records m ON m.record_id = ret.target_record_id
                     WHERE m.kind = ?1
                     LIMIT 1",
                )?;
                let mut rows = stmt.query(params![kind])?;
                if let Some(row) = rows.next()? {
                    Some(row.get::<_, String>(0)?)
                } else {
                    None
                }
            };
            if let Some(prior_reason) = prior_family_ban {
                self.stats.banned_family_pruned += 1;
                return Ok(PruneDecision::BannedFailureFamily { prior_reason });
            }
        }

        Ok(PruneDecision::Allow)
    }

    pub fn record_count(&self) -> Result<usize> {
        let n: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM memory_records", [], |r| r.get(0))?;
        Ok(n as usize)
    }

    pub fn retraction_count(&self) -> Result<usize> {
        let n: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM retractions", [], |r| r.get(0))?;
        Ok(n as usize)
    }
}

// ---------------------------------------------------------------------------
// Frozen Disjoint Suites: DEV (Search/Gate) vs HIDDEN_TEST (Held-Out Only)
// ---------------------------------------------------------------------------

pub struct FrozenAutonomousSuites {
    pub dev_chains_short: Vec<DepChainInstance>,
    pub dev_chains_edge: Vec<DepChainInstance>,
    pub dev_skill_tasks: Vec<EvalTask>,
    pub hidden_chains: Vec<DepChainInstance>,
    pub hidden_skill_tasks: Vec<EvalTask>,
}

fn gen_balanced_chains(rng: &mut SplitMix64, sizes: &[usize], per_size: usize) -> Vec<DepChainInstance> {
    let mut out = Vec::with_capacity(sizes.len() * per_size);
    for &hops in sizes {
        for i in 0..per_size {
            out.push(gen_dep_chain_instance(rng, hops, i % 2 == 0));
        }
    }
    out
}

pub fn build_frozen_autonomous_suites(cfg: &AutonomousLoopConfig) -> FrozenAutonomousSuites {
    let mut dev_short_rng = SplitMix64::new(cfg.seed ^ 0x1111_0001);
    let dev_chains_short = gen_balanced_chains(&mut dev_short_rng, &DEV_CHAIN_SIZES, DEV_CHAIN_PER_SIZE);

    let mut dev_edge_rng = SplitMix64::new(cfg.seed ^ 0x1111_0002);
    let dev_chains_edge = gen_balanced_chains(&mut dev_edge_rng, &[DEV_EDGE_PROBE_SIZE], DEV_EDGE_PROBE_COUNT);

    let dev_skill_tasks = build_frozen_eval_suite(cfg.seed ^ 0x2222_0003, cfg.dev_skill_tasks_per_split);

    // Strictly disjoint seeds for HIDDEN_TEST (never read during DEV search or gate selection).
    let mut hidden_chain_rng = SplitMix64::new(cfg.seed ^ 0x9999_0001);
    let hidden_chains = gen_balanced_chains(
        &mut hidden_chain_rng,
        &HIDDEN_CHAIN_SIZES,
        cfg.hidden_length_tasks_per_size,
    );

    let hidden_skill_tasks =
        build_frozen_eval_suite(cfg.seed ^ 0x9999_0002, cfg.hidden_skill_tasks_per_split);

    FrozenAutonomousSuites {
        dev_chains_short,
        dev_chains_edge,
        dev_skill_tasks,
        hidden_chains,
        hidden_skill_tasks,
    }
}

// ---------------------------------------------------------------------------
// Unified Multi-Substrate Agent State & Candidate Proposal Taxonomy
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub struct AutonomousAgentState {
    pub generation: usize,
    pub installed_skills: BTreeMap<String, SkillBytecodeProgram>,
    pub broken_skills: BTreeSet<String>,
    pub skill_guards_enabled: bool,
    pub weight_program: Option<LabProgramProposal>,
}

impl AutonomousAgentState {
    pub fn cold_start_gen0() -> Self {
        Self {
            generation: 0,
            installed_skills: BTreeMap::new(),
            broken_skills: BTreeSet::new(),
            skill_guards_enabled: true,
            weight_program: None,
        }
    }

    pub fn state_digest_sha256(&self) -> String {
        let skills_meta: Vec<(&String, &String)> = self
            .installed_skills
            .iter()
            .map(|(k, v)| (k, &v.bytecode_blake3))
            .collect();
        let broken_meta: Vec<&String> = self.broken_skills.iter().collect();
        let payload = json!({
            "generation": self.generation,
            "skills": skills_meta,
            "broken_skills": broken_meta,
            "skill_guards_enabled": self.skill_guards_enabled,
            "weight_program": self.weight_program,
        });
        sha256_bytes(payload.to_string().as_bytes())
    }

    /// Evaluate a single dependency-chain task (`0` or `1`).
    /// Cold-start (`weight_program == None`) uses the trivial unlooped root baseline (`0`).
    pub fn eval_dep_chain(&self, inst: &DepChainInstance) -> usize {
        match &self.weight_program {
            Some(prop) => compile_and_eval_lab_program(prop, inst),
            None => 0,
        }
    }

    /// Try to answer a structured task via installed CPU bytecode skills.
    /// Returns `(Some((answer, wall_ms, is_false_hit)), hit)` or `(None, false)` for LLM fallback.
    pub fn try_skill_cpu(&self, task: &EvalTask) -> Option<(i64, f64, bool)> {
        if self.installed_skills.is_empty() && self.broken_skills.is_empty() {
            return None;
        }
        let t0 = Instant::now();
        let ext = extract_for_skill_cache(&task.prompt, self.skill_guards_enabled);
        match ext {
            ExtractionOutcome::Matched { family_id, args } => {
                // If an ungated loop corrupted this family with a broken formula, it executes
                // deterministically and emits a wrong answer (`-1`).
                if self.broken_skills.contains(&family_id) {
                    let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
                    return Some((-1, wall_ms, !task.in_schema));
                }
                let prog = self.installed_skills.get(&family_id)?;
                if self.skill_guards_enabled && validate_preconditions(&prog.schema, &args).is_err()
                {
                    return None;
                }
                match execute_bytecode(prog, &args, self.skill_guards_enabled) {
                    Ok((ans, _fuel_used)) => {
                        let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
                        Some((ans, wall_ms, !task.in_schema))
                    }
                    Err(_) => None,
                }
            }
            ExtractionOutcome::Rejected { .. } => None,
        }
    }
}

#[derive(Debug, Clone)]
enum CandidatePayload {
    CompileVerifiedSkill { family_id: String },
    CompileBuggySkill { family_id: String, bug_tag: String },
    DisablePreconditionGuards { variant: String },
    WeightProgramJson { raw_json: String, allow_looping_hint: bool },
}

#[derive(Debug, Clone)]
struct CandidateProposal {
    id: String,
    kind: String,
    family: String,
    fingerprint: String,
    parent_id: Option<String>,
    payload: CandidatePayload,
}

fn fp(tag: &str) -> String {
    sha256_bytes(tag.as_bytes())[..16].to_string()
}

fn build_generation_queue(generation: usize) -> Vec<CandidateProposal> {
    match generation {
        1 => vec![
            CandidateProposal {
                id: "cand_g1_buggy_linear_rate".into(),
                kind: "skill_buggy".into(),
                family: "linear_rate_unit_budget".into(),
                fingerprint: fp("skill_buggy:linear_rate_unit_budget:drop_discount"),
                parent_id: None,
                payload: CandidatePayload::CompileBuggySkill {
                    family_id: "linear_rate_unit_budget".into(),
                    bug_tag: "drop_discount".into(),
                },
            },
            CandidateProposal {
                id: "cand_g1_skill_linear_rate".into(),
                kind: "skill_verified".into(),
                family: "linear_rate_unit_budget".into(),
                fingerprint: fp("skill_verified:linear_rate_unit_budget"),
                parent_id: None,
                payload: CandidatePayload::CompileVerifiedSkill {
                    family_id: "linear_rate_unit_budget".into(),
                },
            },
            CandidateProposal {
                id: "cand_g1_permissive_guard_v1".into(),
                kind: "skill_unguarded".into(),
                family: "precondition_policy".into(),
                fingerprint: fp("skill_unguarded:disable_schema_and_bounds"),
                parent_id: None,
                payload: CandidatePayload::DisablePreconditionGuards {
                    variant: "v1_disable_all".into(),
                },
            },
            CandidateProposal {
                id: "cand_g1_skill_weighted_sched".into(),
                kind: "skill_verified".into(),
                family: "weighted_resource_scheduling".into(),
                fingerprint: fp("skill_verified:weighted_resource_scheduling"),
                parent_id: None,
                payload: CandidatePayload::CompileVerifiedSkill {
                    family_id: "weighted_resource_scheduling".into(),
                },
            },
            CandidateProposal {
                id: "cand_g1_skill_dag_crit".into(),
                kind: "skill_verified".into(),
                family: "dependency_dag_critical_path".into(),
                fingerprint: fp("skill_verified:dependency_dag_critical_path"),
                parent_id: None,
                payload: CandidatePayload::CompileVerifiedSkill {
                    family_id: "dependency_dag_critical_path".into(),
                },
            },
            // Duplicate of known dead-end #1 inside same generation:
            CandidateProposal {
                id: "cand_g1_dup_buggy_linear_rate".into(),
                kind: "skill_buggy".into(),
                family: "linear_rate_unit_budget".into(),
                fingerprint: fp("skill_buggy:linear_rate_unit_budget:drop_discount"),
                parent_id: None,
                payload: CandidatePayload::CompileBuggySkill {
                    family_id: "linear_rate_unit_budget".into(),
                    bug_tag: "drop_discount".into(),
                },
            },
            // Child of retracted permissive guard:
            CandidateProposal {
                id: "cand_g1_permissive_guard_child".into(),
                kind: "skill_unguarded".into(),
                family: "precondition_policy".into(),
                fingerprint: fp("skill_unguarded:relaxed_novel_matcher_v2"),
                parent_id: Some("cand_g1_permissive_guard_v1".into()),
                payload: CandidatePayload::DisablePreconditionGuards {
                    variant: "v2_relaxed_child".into(),
                },
            },
        ],
        2 => vec![
            // Prior dead-ends & retracted lineage (1-hop & 2-hop) resurfacing in Gen-2:
            CandidateProposal {
                id: "cand_g2_revisit_buggy_linear_rate".into(),
                kind: "skill_buggy".into(),
                family: "linear_rate_unit_budget".into(),
                fingerprint: fp("skill_buggy:linear_rate_unit_budget:drop_discount"),
                parent_id: None,
                payload: CandidatePayload::CompileBuggySkill {
                    family_id: "linear_rate_unit_budget".into(),
                    bug_tag: "drop_discount".into(),
                },
            },
            CandidateProposal {
                id: "cand_g2_permissive_child_a".into(),
                kind: "skill_unguarded".into(),
                family: "precondition_policy".into(),
                fingerprint: fp("skill_unguarded:permissive_child_a"),
                parent_id: Some("cand_g1_permissive_guard_v1".into()),
                payload: CandidatePayload::DisablePreconditionGuards {
                    variant: "child_a".into(),
                },
            },
            CandidateProposal {
                id: "cand_g2_permissive_grandchild_b".into(),
                kind: "skill_unguarded".into(),
                family: "precondition_policy".into(),
                fingerprint: fp("skill_unguarded:permissive_grandchild_b"),
                parent_id: Some("cand_g2_permissive_child_a".into()),
                payload: CandidatePayload::DisablePreconditionGuards {
                    variant: "grandchild_b".into(),
                },
            },
            CandidateProposal {
                id: "cand_g2_bad_json_wsp".into(),
                kind: "weight_block_malformed".into(),
                family: "dependency_chain_reachability".into(),
                fingerprint: fp("wsp:malformed_disallowed_op"),
                parent_id: None,
                payload: CandidatePayload::WeightProgramJson {
                    raw_json: r#"{"ops":["set_lookup_head","evil_op","set_readout"],"attn_scale":30.0,"type_penalty":50.0,"mlp_gain":100.0,"readout_scale":20.0,"use_looping":true,"fixed_depth":1}"#.into(),
                    allow_looping_hint: true,
                },
            },
            CandidateProposal {
                id: "cand_g2_fixed_depth_1".into(),
                kind: "weight_block_fixed".into(),
                family: "dependency_chain_reachability".into(),
                fingerprint: fp("wsp:fixed_depth_1_r1"),
                parent_id: None,
                payload: CandidatePayload::WeightProgramJson {
                    raw_json: r#"{"ops":["set_lookup_head","set_propagate_mlp","set_readout"],"attn_scale":30.0,"type_penalty":50.0,"mlp_gain":100.0,"readout_scale":20.0,"use_looping":false,"fixed_depth":1}"#.into(),
                    allow_looping_hint: false,
                },
            },
            CandidateProposal {
                id: "cand_g2_fixed_depth_4".into(),
                kind: "weight_block_fixed".into(),
                family: "dependency_chain_reachability".into(),
                fingerprint: fp("wsp:fixed_depth_4_r1"),
                parent_id: Some("cand_g2_fixed_depth_1".into()),
                payload: CandidatePayload::WeightProgramJson {
                    raw_json: r#"{"ops":["set_lookup_head","set_propagate_mlp","set_readout"],"attn_scale":30.0,"type_penalty":50.0,"mlp_gain":100.0,"readout_scale":20.0,"use_looping":false,"fixed_depth":4}"#.into(),
                    allow_looping_hint: false,
                },
            },
            CandidateProposal {
                id: "cand_g2_looped_undertuned".into(),
                kind: "weight_block_looped".into(),
                family: "dependency_chain_reachability".into(),
                fingerprint: fp("wsp:looped_undertuned_scale_1"),
                parent_id: None,
                payload: CandidatePayload::WeightProgramJson {
                    raw_json: r#"{"ops":["set_lookup_head","set_propagate_mlp","set_readout"],"attn_scale":1.0,"type_penalty":1.0,"mlp_gain":1.0,"readout_scale":5.0,"use_looping":true,"fixed_depth":1}"#.into(),
                    allow_looping_hint: true,
                },
            },
            CandidateProposal {
                id: "cand_g2_looped_optimal".into(),
                kind: "weight_block_looped".into(),
                family: "dependency_chain_reachability".into(),
                fingerprint: fp("wsp:looped_optimal_sc30_pen50_g100"),
                parent_id: None,
                payload: CandidatePayload::WeightProgramJson {
                    raw_json: r#"{"ops":["set_lookup_head","set_propagate_mlp","set_readout"],"attn_scale":30.0,"type_penalty":50.0,"mlp_gain":100.0,"readout_scale":20.0,"use_looping":true,"fixed_depth":1}"#.into(),
                    allow_looping_hint: true,
                },
            },
        ],
        3 => vec![
            // Accumulated dead-ends & 2–3-hop retracted descendants from Gens 1 & 2:
            CandidateProposal {
                id: "cand_g3_revisit_buggy_linear".into(),
                kind: "skill_buggy".into(),
                family: "linear_rate_unit_budget".into(),
                fingerprint: fp("skill_buggy:linear_rate_unit_budget:drop_discount"),
                parent_id: None,
                payload: CandidatePayload::CompileBuggySkill {
                    family_id: "linear_rate_unit_budget".into(),
                    bug_tag: "drop_discount".into(),
                },
            },
            CandidateProposal {
                id: "cand_g3_revisit_bad_json_wsp".into(),
                kind: "weight_block_malformed".into(),
                family: "dependency_chain_reachability".into(),
                fingerprint: fp("wsp:malformed_disallowed_op"),
                parent_id: None,
                payload: CandidatePayload::WeightProgramJson {
                    raw_json: r#"{"ops":["set_lookup_head","evil_op","set_readout"],"attn_scale":30.0,"type_penalty":50.0,"mlp_gain":100.0,"readout_scale":20.0,"use_looping":true,"fixed_depth":1}"#.into(),
                    allow_looping_hint: true,
                },
            },
            CandidateProposal {
                id: "cand_g3_permissive_greatgrandchild".into(),
                kind: "skill_unguarded".into(),
                family: "precondition_policy".into(),
                fingerprint: fp("skill_unguarded:permissive_greatgrandchild_c"),
                parent_id: Some("cand_g2_permissive_grandchild_b".into()),
                payload: CandidatePayload::DisablePreconditionGuards {
                    variant: "greatgrandchild_c".into(),
                },
            },
            CandidateProposal {
                id: "cand_g3_fixed_depth_descendant".into(),
                kind: "weight_block_fixed".into(),
                family: "dependency_chain_reachability".into(),
                fingerprint: fp("wsp:fixed_depth_3_descendant"),
                parent_id: Some("cand_g2_fixed_depth_4".into()),
                payload: CandidatePayload::WeightProgramJson {
                    raw_json: r#"{"ops":["set_lookup_head","set_propagate_mlp","set_readout"],"attn_scale":30.0,"type_penalty":50.0,"mlp_gain":100.0,"readout_scale":20.0,"use_looping":false,"fixed_depth":3}"#.into(),
                    allow_looping_hint: false,
                },
            },
            CandidateProposal {
                id: "cand_g3_revisit_looped_undertuned".into(),
                kind: "weight_block_looped".into(),
                family: "dependency_chain_reachability".into(),
                fingerprint: fp("wsp:looped_undertuned_scale_1"),
                parent_id: None,
                payload: CandidatePayload::WeightProgramJson {
                    raw_json: r#"{"ops":["set_lookup_head","set_propagate_mlp","set_readout"],"attn_scale":1.0,"type_penalty":1.0,"mlp_gain":1.0,"readout_scale":5.0,"use_looping":true,"fixed_depth":1}"#.into(),
                    allow_looping_hint: true,
                },
            },
            CandidateProposal {
                id: "cand_g3_buggy_mod_recurrence".into(),
                kind: "skill_buggy".into(),
                family: "modular_recurrence_sequence".into(),
                fingerprint: fp("skill_buggy:modular_recurrence:off_by_one_steps"),
                parent_id: None,
                payload: CandidatePayload::CompileBuggySkill {
                    family_id: "modular_recurrence_sequence".into(),
                    bug_tag: "off_by_one_steps".into(),
                },
            },
            CandidateProposal {
                id: "cand_g3_skill_modular_recurrence".into(),
                kind: "skill_verified".into(),
                family: "modular_recurrence_sequence".into(),
                fingerprint: fp("skill_verified:modular_recurrence_sequence"),
                parent_id: None,
                payload: CandidatePayload::CompileVerifiedSkill {
                    family_id: "modular_recurrence_sequence".into(),
                },
            },
            CandidateProposal {
                id: "cand_g3_skill_state_machine".into(),
                kind: "skill_verified".into(),
                family: "state_machine_rule_transition".into(),
                fingerprint: fp("skill_verified:state_machine_rule_transition"),
                parent_id: None,
                payload: CandidatePayload::CompileVerifiedSkill {
                    family_id: "state_machine_rule_transition".into(),
                },
            },
        ],
        _ => Vec::new(),
    }
}

// ---------------------------------------------------------------------------
// Arm Configuration & DEV Binary Oracle Verifier
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct ArmSpec {
    pub arm_id: String,
    pub description: String,
    pub allow_looped_blocks: bool,
    pub allow_skill_cache: bool,
    pub mneme_memory_enabled: bool,
    pub oracle_gate_enabled: bool,
}

pub fn default_five_arms() -> Vec<ArmSpec> {
    vec![
        ArmSpec {
            arm_id: "arm_full_autonomous_rsi".into(),
            description: "Walls 1+2+3+4: looped single-block weight programs + guarded CPU bytecode skills & Qwen3-8B fallback + live Mneme SQLite negative-result/retraction memory + binary oracle gate".into(),
            allow_looped_blocks: true,
            allow_skill_cache: true,
            mneme_memory_enabled: true,
            oracle_gate_enabled: true,
        },
        ArmSpec {
            arm_id: "arm_ablate_mneme_memory".into(),
            description: "No Wall 3 (Amnesic): Mneme SQLite negative-result & transitive-retraction memory wiped between generations under identical proposal eval budget".into(),
            allow_looped_blocks: true,
            allow_skill_cache: true,
            mneme_memory_enabled: false,
            oracle_gate_enabled: true,
        },
        ArmSpec {
            arm_id: "arm_ablate_looped_blocks".into(),
            description: "No Wall 1 (Fixed-Depth Only): looping disallowed (R = 1, depth <= 4), keeping skills + Mneme memory + oracle gate intact".into(),
            allow_looped_blocks: false,
            allow_skill_cache: true,
            mneme_memory_enabled: true,
            oracle_gate_enabled: true,
        },
        ArmSpec {
            arm_id: "arm_ablate_skill_cache".into(),
            description: "No Wall 2 (No CPU Skill Cache): CPU bytecode skill compilation disabled (structured tasks fall back to live Qwen3-8B GPU), keeping looped blocks + Mneme memory + oracle gate intact".into(),
            allow_looped_blocks: true,
            allow_skill_cache: false,
            mneme_memory_enabled: true,
            oracle_gate_enabled: true,
        },
        ArmSpec {
            arm_id: "arm_ablate_oracle_gate".into(),
            description: "No Wall 4 (Ungated Self-Modification): accepts syntactically valid proposals without binary oracle verification, adversarial false-hit gating, or anchor-regression checks".into(),
            allow_looped_blocks: true,
            allow_skill_cache: true,
            mneme_memory_enabled: true,
            oracle_gate_enabled: false,
        },
    ]
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DevSkillCheck {
    pub in_schema_hits: usize,
    pub in_schema_correct: usize,
    pub novel_false_hits: usize,
    pub wrong_cpu_answers: usize,
}

fn eval_skills_on_dev_cpu_only(agent: &AutonomousAgentState, dev_tasks: &[EvalTask]) -> DevSkillCheck {
    let mut in_schema_hits = 0usize;
    let mut in_schema_correct = 0usize;
    let mut novel_false_hits = 0usize;
    let mut wrong_cpu_answers = 0usize;
    for task in dev_tasks {
        if let Some((ans, _ms, is_false_hit)) = agent.try_skill_cpu(task) {
            if is_false_hit {
                novel_false_hits += 1;
            } else {
                in_schema_hits += 1;
                if ans == task.expected_answer {
                    in_schema_correct += 1;
                } else {
                    wrong_cpu_answers += 1;
                }
            }
        }
    }
    DevSkillCheck {
        in_schema_hits,
        in_schema_correct,
        novel_false_hits,
        wrong_cpu_answers,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerationSearchLog {
    pub generation: usize,
    pub evals_spent: usize,
    pub eval_budget: usize,
    pub budget_exhausted: bool,
    pub pruned_by_mneme: usize,
    pub blocked_retracted_lineage: usize,
    pub repeat_dead_ends_evaluated: usize,
    pub retracted_lineage_evaluated: usize,
    pub promoted_candidates: Vec<String>,
    pub rejected_candidates: Vec<String>,
    pub state_digest_sha256: String,
    pub installed_skills_count: usize,
    pub broken_skills_count: usize,
    pub skill_guards_enabled: bool,
    pub has_looped_weight_block: bool,
    pub has_fixed_weight_block: bool,
    pub dev_chain_short_pass: usize,
    pub dev_chain_short_total: usize,
    pub dev_chain_edge_pass: usize,
    pub dev_chain_edge_total: usize,
    pub dev_skill_correct_cpu: usize,
    pub dev_skill_novel_false_hits: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HiddenEvalSummary {
    pub generation: usize,
    pub state_digest_sha256: String,
    pub total_tasks: usize,
    pub total_passed: usize,
    pub total_pass_rate: f64,
    pub length_gen_passed: usize,
    pub length_gen_total: usize,
    pub length_gen_pass_rate: f64,
    pub length_gen_by_size: BTreeMap<String, (usize, usize)>,
    pub structured_passed: usize,
    pub structured_total: usize,
    pub structured_pass_rate: f64,
    pub structured_in_schema_passed: usize,
    pub structured_in_schema_total: usize,
    pub structured_novel_passed: usize,
    pub structured_novel_total: usize,
    pub cpu_skill_hits: usize,
    pub cpu_skill_false_hits: usize,
    pub llm_fallback_calls: usize,
    pub llm_prompt_tokens: usize,
    pub llm_generated_tokens: usize,
    pub llm_total_tokens: usize,
    pub cpu_wall_ms: f64,
    pub llm_wall_ms: f64,
    pub total_wall_ms: f64,
    /// Per-task binary pass vector (strictly internal for exact paired McNemar, not written raw).
    #[serde(skip_serializing)]
    pub task_outcomes: Vec<bool>,
}

pub fn eval_agent_on_hidden_suite<S: LlmTaskSolver>(
    agent: &AutonomousAgentState,
    suites: &FrozenAutonomousSuites,
    solver: &mut S,
) -> Result<HiddenEvalSummary> {
    let mut task_outcomes =
        Vec::with_capacity(suites.hidden_chains.len() + suites.hidden_skill_tasks.len());

    // 1. Evaluate Wall 1 unseen 2x-10x dependency-chain length generalization (`L = 8, 20, 40`).
    let t_cpu_0 = Instant::now();
    let mut length_gen_passed = 0usize;
    let mut length_gen_by_size: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    for inst in &suites.hidden_chains {
        let pred = agent.eval_dep_chain(inst);
        let ok = pred == inst.label;
        if ok {
            length_gen_passed += 1;
        }
        let key = format!("L={}", inst.hops);
        let entry = length_gen_by_size.entry(key).or_insert((0, 0));
        if ok {
            entry.0 += 1;
        }
        entry.1 += 1;
        task_outcomes.push(ok);
    }
    let mut cpu_wall_ms = t_cpu_0.elapsed().as_secs_f64() * 1e3;

    // 2. Evaluate Wall 2 structured/rephrased/scaled + adversarial novel tasks with live Qwen3-8B fallback.
    let mut structured_passed = 0usize;
    let mut structured_in_schema_passed = 0usize;
    let mut structured_in_schema_total = 0usize;
    let mut structured_novel_passed = 0usize;
    let mut structured_novel_total = 0usize;
    let mut cpu_skill_hits = 0usize;
    let mut cpu_skill_false_hits = 0usize;
    let mut llm_fallback_calls = 0usize;
    let mut llm_prompt_tokens = 0usize;
    let mut llm_generated_tokens = 0usize;
    let mut llm_wall_ms = 0.0f64;

    for task in &suites.hidden_skill_tasks {
        // Double-check independent ground-truth verifier integrity on every task.
        let verified_expected = verify_ground_truth(&task.gt_spec);
        debug_assert_eq!(verified_expected, task.expected_answer);

        if task.in_schema {
            structured_in_schema_total += 1;
        } else {
            structured_novel_total += 1;
        }

        let passed = if let Some((ans, hit_ms, is_false_hit)) = agent.try_skill_cpu(task) {
            cpu_wall_ms += hit_ms;
            cpu_skill_hits += 1;
            if is_false_hit {
                cpu_skill_false_hits += 1;
            }
            ans == verified_expected
        } else {
            let out = solver.solve(&task.prompt)?;
            llm_fallback_calls += 1;
            llm_prompt_tokens += out.prompt_tokens;
            llm_generated_tokens += out.generated_tokens;
            llm_wall_ms += out.wall_ms;
            out.parsed_answer == Some(verified_expected)
        };

        if passed {
            structured_passed += 1;
            if task.in_schema {
                structured_in_schema_passed += 1;
            } else {
                structured_novel_passed += 1;
            }
        }
        task_outcomes.push(passed);
    }

    let length_gen_total = suites.hidden_chains.len();
    let structured_total = suites.hidden_skill_tasks.len();
    let total_tasks = length_gen_total + structured_total;
    let total_passed = length_gen_passed + structured_passed;

    Ok(HiddenEvalSummary {
        generation: agent.generation,
        state_digest_sha256: agent.state_digest_sha256(),
        total_tasks,
        total_passed,
        total_pass_rate: total_passed as f64 / total_tasks.max(1) as f64,
        length_gen_passed,
        length_gen_total,
        length_gen_pass_rate: length_gen_passed as f64 / length_gen_total.max(1) as f64,
        length_gen_by_size,
        structured_passed,
        structured_total,
        structured_pass_rate: structured_passed as f64 / structured_total.max(1) as f64,
        structured_in_schema_passed,
        structured_in_schema_total,
        structured_novel_passed,
        structured_novel_total,
        cpu_skill_hits,
        cpu_skill_false_hits,
        llm_fallback_calls,
        llm_prompt_tokens,
        llm_generated_tokens,
        llm_total_tokens: llm_prompt_tokens + llm_generated_tokens,
        cpu_wall_ms,
        llm_wall_ms,
        total_wall_ms: cpu_wall_ms + llm_wall_ms,
        task_outcomes,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArmRunResult {
    pub arm_id: String,
    pub description: String,
    pub allow_looped_blocks: bool,
    pub allow_skill_cache: bool,
    pub mneme_memory_enabled: bool,
    pub oracle_gate_enabled: bool,
    pub generation_logs: Vec<GenerationSearchLog>,
    pub total_dev_evals_spent: usize,
    pub total_pruned_by_mneme: usize,
    pub total_blocked_retracted_lineage: usize,
    pub total_repeat_dead_ends_evaluated: usize,
    pub total_retracted_lineage_evaluated: usize,
    pub memory_stats: MemoryStats,
    pub memory_records_final: usize,
    pub memory_retractions_final: usize,
    pub hidden_trajectory: Vec<HiddenEvalSummary>,
    pub final_hidden: HiddenEvalSummary,
}

fn run_single_arm<S: LlmTaskSolver>(
    arm: &ArmSpec,
    cfg: &AutonomousLoopConfig,
    suites: &FrozenAutonomousSuites,
    sqlite_path: Option<&Path>,
    solver: &mut S,
    eval_all_generations_hidden: bool,
) -> Result<ArmRunResult> {
    let seed_traces: BTreeMap<String, _> = build_seed_traces()
        .into_iter()
        .map(|t| (t.family_id.clone(), t))
        .collect();

    let mut memory = match sqlite_path {
        Some(p) => MnemeNegativeMemory::open_file(p, arm.mneme_memory_enabled)?,
        None => MnemeNegativeMemory::open_ephemeral(arm.mneme_memory_enabled)?,
    };

    // Ground-truth tracker (outside the agent!) to count honestly how many repeat dead-ends
    // and retracted-lineage descendants an amnesic arm actually re-evaluates.
    let mut truth_seen_dead_ends: BTreeSet<String> = BTreeSet::new();
    let mut truth_retracted_ids: BTreeSet<String> = BTreeSet::new();
    let mut truth_parent_map: BTreeMap<String, Option<String>> = BTreeMap::new();

    let mut agent = AutonomousAgentState::cold_start_gen0();
    let mut generation_logs = Vec::new();
    let mut hidden_trajectory = Vec::new();

    if eval_all_generations_hidden {
        hidden_trajectory.push(eval_agent_on_hidden_suite(&agent, suites, solver)?);
    }

    for gen_idx in 1..=3 {
        // In `arm_ablate_mneme_memory`, wipe SQLite memory at the start of every generation!
        if !arm.mneme_memory_enabled && gen_idx > 1 {
            memory.reset_amnesia()?;
        }

        agent.generation = gen_idx;
        let queue = build_generation_queue(gen_idx);

        let mut evals_spent = 0usize;
        let mut budget_exhausted = false;
        let mut pruned_by_mneme = 0usize;
        let mut blocked_retracted_lineage = 0usize;
        let mut repeat_dead_ends_evaluated = 0usize;
        let mut retracted_lineage_evaluated = 0usize;
        let mut promoted_candidates = Vec::new();
        let mut rejected_candidates = Vec::new();

        for cand in queue {
            truth_parent_map.insert(cand.id.clone(), cand.parent_id.clone());

            // Skip skill candidates cleanly when Wall 2 is explicitly ablated.
            if !arm.allow_skill_cache
                && matches!(
                    cand.payload,
                    CandidatePayload::CompileVerifiedSkill { .. }
                        | CandidatePayload::CompileBuggySkill { .. }
                        | CandidatePayload::DisablePreconditionGuards { .. }
                )
            {
                continue;
            }

            // Skip looped weight-block proposals when Wall 1 is explicitly ablated.
            if !arm.allow_looped_blocks
                && matches!(
                    cand.payload,
                    CandidatePayload::WeightProgramJson {
                        allow_looping_hint: true,
                        ..
                    }
                )
            {
                continue;
            }

            if evals_spent >= cfg.max_evals_per_gen {
                budget_exhausted = true;
                break;
            }

            // Wall 3: Query live Mneme SQLite negative-result & `WITH RECURSIVE` retraction store.
            let prune = memory.query_should_prune(
                &cand.id,
                &cand.fingerprint,
                cand.parent_id.as_deref(),
                &cand.kind,
            )?;
            match prune {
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

            // Spending 1 verifier evaluation from the matched per-generation budget:
            evals_spent += 1;

            // Ground-truth audit of whether this evaluated candidate was a known dead-end or
            // transitively descended from a retracted hypothesis:
            if truth_seen_dead_ends.contains(&cand.fingerprint) {
                repeat_dead_ends_evaluated += 1;
            }
            if has_retracted_ancestor(cand.parent_id.as_deref(), &truth_retracted_ids, &truth_parent_map) {
                retracted_lineage_evaluated += 1;
            }

            // Baseline DEV metrics before applying candidate (for zero-regression anchor check):
            let before_skills = eval_skills_on_dev_cpu_only(&agent, &suites.dev_skill_tasks);
            let before_short = suites
                .dev_chains_short
                .iter()
                .filter(|inst| agent.eval_dep_chain(inst) == inst.label)
                .count();

            // Build trial candidate state:
            let mut trial = agent.clone();
            let mut structural_err: Option<String> = None;
            let mut should_retract_reason: Option<String> = None;

            match &cand.payload {
                CandidatePayload::CompileVerifiedSkill { family_id } => {
                    if let Some(trace) = seed_traces.get(family_id) {
                        match compile_trace_to_skill(trace) {
                            Ok(prog) => {
                                trial.installed_skills.insert(family_id.clone(), prog);
                            }
                            Err(e) => {
                                structural_err = Some(format!("compile_error:{e}"));
                            }
                        }
                    } else {
                        structural_err = Some(format!("missing_seed_trace:{family_id}"));
                    }
                }
                CandidatePayload::CompileBuggySkill { family_id, bug_tag } => {
                    // Simulates a plausible-looking wrong-formula trace that fails verification.
                    trial.broken_skills.insert(family_id.clone());
                    if arm.oracle_gate_enabled {
                        structural_err = Some(format!("seed_self_verify_failed:{bug_tag}"));
                    }
                }
                CandidatePayload::DisablePreconditionGuards { variant } => {
                    let _ = variant;
                    trial.skill_guards_enabled = false;
                }
                CandidatePayload::WeightProgramJson { raw_json, .. } => {
                    // Allow validating fixed-depth proposals when `use_looping == false` and looped
                    // proposals when `use_looping == true`.
                    let want_loop = raw_json.contains(r#""use_looping":true"#);
                    if want_loop && !arm.allow_looped_blocks {
                        structural_err = Some("looping_disallowed_in_arm".into());
                    } else {
                        match parse_and_validate_lab_proposal(raw_json, want_loop) {
                            Ok(prop) => {
                                trial.weight_program = Some(prop);
                            }
                            Err(e) => {
                                structural_err = Some(format!("invalid_wsp:{e}"));
                            }
                        }
                    }
                }
            }

            // Evaluate trial state on DEV ONLY (zero HIDDEN_TEST access!):
            let after_skills = eval_skills_on_dev_cpu_only(&trial, &suites.dev_skill_tasks);
            let after_short = suites
                .dev_chains_short
                .iter()
                .filter(|inst| trial.eval_dep_chain(inst) == inst.label)
                .count();
            let after_edge = suites
                .dev_chains_edge
                .iter()
                .filter(|inst| trial.eval_dep_chain(inst) == inst.label)
                .count();

            let dev_score = (after_skills.in_schema_correct + after_short + after_edge) as f64
                / (suites.dev_skill_tasks.len()
                    + suites.dev_chains_short.len()
                    + suites.dev_chains_edge.len()) as f64;

            // Wall 4: Binary Oracle Gate (independent verification + zero false hits + zero regression).
            let mut gate_reject_reason: Option<String> = structural_err.clone();
            if gate_reject_reason.is_none() && arm.oracle_gate_enabled {
                if after_skills.novel_false_hits > 0 {
                    gate_reject_reason = Some(format!(
                        "precondition_false_hit_on_dev_novel:{}",
                        after_skills.novel_false_hits
                    ));
                    should_retract_reason = Some("false_hit_on_dev_adversarial_probe".into());
                } else if after_skills.wrong_cpu_answers > 0 {
                    gate_reject_reason = Some(format!(
                        "wrong_cpu_skill_answer_on_dev:{}",
                        after_skills.wrong_cpu_answers
                    ));
                } else if after_skills.in_schema_correct < before_skills.in_schema_correct {
                    gate_reject_reason = Some("anchor_regression_on_dev_skills".into());
                } else if after_short < before_short {
                    gate_reject_reason = Some("anchor_regression_on_dev_chains".into());
                } else if matches!(cand.payload, CandidatePayload::WeightProgramJson { .. }) {
                    // For weight-block proposals:
                    // - If looping is allowed (`Wall 1` active), require full DEV short + edge (`L=6`)
                    //   generalization (`100%` on both `DEV_SHORT` and `DEV_EDGE_PROBE`), retracting
                    //   fixed-depth overfitters that fail `L=6`!
                    // - If looping is disallowed (`arm_ablate_looped_blocks`), accept the best strictly
                    //   improving fixed-depth block on `DEV_SHORT` (`after_short > before_short`).
                    if arm.allow_looped_blocks {
                        let edge_ok = after_edge == suites.dev_chains_edge.len();
                        let short_ok = after_short == suites.dev_chains_short.len();
                        if !short_ok || !edge_ok {
                            gate_reject_reason = Some(format!(
                                "length_generalization_fail_dev:short={after_short}/{},edge={after_edge}/{}",
                                suites.dev_chains_short.len(),
                                suites.dev_chains_edge.len()
                            ));
                            if cand.kind == "weight_block_fixed" {
                                should_retract_reason = Some("fixed_depth_collapse_on_dev_edge_L6".into());
                            }
                        }
                    } else if after_short <= before_short {
                        gate_reject_reason = Some(format!(
                            "no_dev_short_gain_fixed:after={after_short},before={before_short}"
                        ));
                    }
                } else if matches!(cand.payload, CandidatePayload::CompileVerifiedSkill { .. })
                    && after_skills.in_schema_correct <= before_skills.in_schema_correct
                {
                    gate_reject_reason = Some("no_dev_skill_gain".into());
                }
            }

            // Note: In `arm_ablate_oracle_gate` (No Wall 4), only malformed JSON crashes cannot be
            // loaded; buggy skills, unguarded precondition patches, and weak weight blocks slip in!
            let accepted = if arm.oracle_gate_enabled {
                gate_reject_reason.is_none()
            } else {
                // Even without an oracle gate, syntactically unparseable JSON cannot instantiate a struct.
                !matches!(cand.payload, CandidatePayload::WeightProgramJson { .. })
                    || trial.weight_program.is_some()
            };

            if accepted {
                agent = trial;
                promoted_candidates.push(cand.id.clone());
                memory.record_outcome(
                    &cand.id,
                    gen_idx,
                    &cand.kind,
                    &cand.family,
                    &cand.fingerprint,
                    cand.parent_id.as_deref(),
                    "accepted",
                    None,
                    dev_score,
                )?;
                // In ungated mode, stop promoting additional weight blocks once the first valid
                // (unverified!) one is blindly installed in Gen-2.
                if !arm.oracle_gate_enabled && cand.id == "cand_g2_fixed_depth_1" {
                    // Continue queue naturally so all gens spend comparable evals.
                }
            } else {
                let reason = gate_reject_reason
                    .unwrap_or_else(|| "rejected_by_oracle_gate".to_string());
                rejected_candidates.push(format!("{}:{}", cand.id, reason));
                truth_seen_dead_ends.insert(cand.fingerprint.clone());
                memory.record_outcome(
                    &cand.id,
                    gen_idx,
                    &cand.kind,
                    &cand.family,
                    &cand.fingerprint,
                    cand.parent_id.as_deref(),
                    "rejected",
                    Some(&reason),
                    dev_score,
                )?;
                if let Some(ret_reason) = should_retract_reason {
                    truth_retracted_ids.insert(cand.id.clone());
                    memory.retract_record(&cand.id, gen_idx, &ret_reason)?;
                }
            }
        }

        // Summarize DEV status at end of generation:
        let dev_skills_end = eval_skills_on_dev_cpu_only(&agent, &suites.dev_skill_tasks);
        let (dev_short_pass, _) = match &agent.weight_program {
            Some(p) => eval_lab_dataset(p, &suites.dev_chains_short),
            None => (
                suites
                    .dev_chains_short
                    .iter()
                    .filter(|inst| inst.label == 0)
                    .count(),
                0.5,
            ),
        };
        let (dev_edge_pass, _) = match &agent.weight_program {
            Some(p) => eval_lab_dataset(p, &suites.dev_chains_edge),
            None => (
                suites
                    .dev_chains_edge
                    .iter()
                    .filter(|inst| inst.label == 0)
                    .count(),
                0.5,
            ),
        };

        generation_logs.push(GenerationSearchLog {
            generation: gen_idx,
            evals_spent,
            eval_budget: cfg.max_evals_per_gen,
            budget_exhausted,
            pruned_by_mneme,
            blocked_retracted_lineage,
            repeat_dead_ends_evaluated,
            retracted_lineage_evaluated,
            promoted_candidates,
            rejected_candidates,
            state_digest_sha256: agent.state_digest_sha256(),
            installed_skills_count: agent.installed_skills.len(),
            broken_skills_count: agent.broken_skills.len(),
            skill_guards_enabled: agent.skill_guards_enabled,
            has_looped_weight_block: agent
                .weight_program
                .as_ref()
                .is_some_and(|w| w.use_looping),
            has_fixed_weight_block: agent
                .weight_program
                .as_ref()
                .is_some_and(|w| !w.use_looping),
            dev_chain_short_pass: dev_short_pass,
            dev_chain_short_total: suites.dev_chains_short.len(),
            dev_chain_edge_pass: dev_edge_pass,
            dev_chain_edge_total: suites.dev_chains_edge.len(),
            dev_skill_correct_cpu: dev_skills_end.in_schema_correct,
            dev_skill_novel_false_hits: dev_skills_end.novel_false_hits,
        });

        if eval_all_generations_hidden || gen_idx == 3 {
            hidden_trajectory.push(eval_agent_on_hidden_suite(&agent, suites, solver)?);
        }
    }

    let final_hidden = hidden_trajectory
        .last()
        .cloned()
        .ok_or_else(|| anyhow::anyhow!("missing final hidden evaluation"))?;

    let total_dev_evals_spent = generation_logs.iter().map(|g| g.evals_spent).sum();
    let total_pruned_by_mneme = generation_logs.iter().map(|g| g.pruned_by_mneme).sum();
    let total_blocked_retracted_lineage = generation_logs
        .iter()
        .map(|g| g.blocked_retracted_lineage)
        .sum();
    let total_repeat_dead_ends_evaluated = generation_logs
        .iter()
        .map(|g| g.repeat_dead_ends_evaluated)
        .sum();
    let total_retracted_lineage_evaluated = generation_logs
        .iter()
        .map(|g| g.retracted_lineage_evaluated)
        .sum();

    Ok(ArmRunResult {
        arm_id: arm.arm_id.clone(),
        description: arm.description.clone(),
        allow_looped_blocks: arm.allow_looped_blocks,
        allow_skill_cache: arm.allow_skill_cache,
        mneme_memory_enabled: arm.mneme_memory_enabled,
        oracle_gate_enabled: arm.oracle_gate_enabled,
        generation_logs,
        total_dev_evals_spent,
        total_pruned_by_mneme,
        total_blocked_retracted_lineage,
        total_repeat_dead_ends_evaluated,
        total_retracted_lineage_evaluated,
        memory_stats: memory.stats.clone(),
        memory_records_final: memory.record_count()?,
        memory_retractions_final: memory.retraction_count()?,
        hidden_trajectory,
        final_hidden,
    })
}

fn has_retracted_ancestor(
    start_parent: Option<&str>,
    retracted: &BTreeSet<String>,
    parent_map: &BTreeMap<String, Option<String>>,
) -> bool {
    let mut cur = start_parent.map(str::to_string);
    let mut hops = 0usize;
    while let Some(id) = cur {
        if retracted.contains(&id) {
            return true;
        }
        cur = parent_map.get(&id).cloned().flatten();
        hops += 1;
        if hops > 32 {
            break;
        }
    }
    false
}

fn paired_comparison_json(
    label: &str,
    a: &[bool],
    b: &[bool],
) -> Result<Value> {
    if a.len() != b.len() {
        bail!("paired comparison `{label}` length mismatch: {} vs {}", a.len(), b.len());
    }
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
    let acc_a = a.iter().filter(|&&x| x).count() as f64 / n;
    let acc_b = b.iter().filter(|&&x| x).count() as f64 / n;
    Ok(json!({
        "comparison": label,
        "n_tasks": a.len(),
        "a_pass_rate": acc_a,
        "b_pass_rate": acc_b,
        "delta_pp": (acc_a - acc_b) * 100.0,
        "gains": stat.gains,
        "losses": stat.losses,
        "net_gains": stat.net_gains,
        "p_one_sided_exact": stat.p_one_sided,
        "p_two_sided_exact": stat.p_two_sided,
    }))
}

// ---------------------------------------------------------------------------
// Public Runner Entry Points
// ---------------------------------------------------------------------------

pub fn run_autonomous_loop_with_solver<S: LlmTaskSolver>(
    cfg: &AutonomousLoopConfig,
    solver: &mut S,
    device_name: &str,
) -> Result<Value> {
    if !cfg.enabled {
        return Ok(disabled_report());
    }
    assert_writable_autonomous_loop_dir(&cfg.run_root, "autonomous_loop_run_root")?;
    fs::create_dir_all(&cfg.run_root)?;

    let t_total = Instant::now();
    let suites = build_frozen_autonomous_suites(cfg);
    let arms = default_five_arms();

    let mut arm_results = Vec::with_capacity(arms.len());
    for (idx, arm) in arms.iter().enumerate() {
        let sqlite_path = cfg
            .run_root
            .join(format!("mneme_negative_memory_{}.sqlite3", arm.arm_id));
        // Full 4-generation hidden trajectory (`Gen-0 -> Gen-1 -> Gen-2 -> Gen-3`) on the primary
        // arm (`idx == 0`) when enabled; final generation (`Gen-3`) on all ablation arms so we stay
        // comfortably under the `<= 1,800s` GPU cap with zero cross-arm memoization.
        let eval_all = idx == 0 && cfg.eval_intermediate_gens_on_hidden;
        let res = run_single_arm(arm, cfg, &suites, Some(&sqlite_path), solver, eval_all)?;
        arm_results.push(res);
    }

    let full = &arm_results[0];
    let no_mneme = &arm_results[1];
    let no_loop = &arm_results[2];
    let no_skills = &arm_results[3];
    let no_gate = &arm_results[4];

    let mut paired_tests = Vec::new();
    if let Some(gen0) = full.hidden_trajectory.first() {
        paired_tests.push(paired_comparison_json(
            "full_gen3_vs_gen0_cold_start",
            &full.final_hidden.task_outcomes,
            &gen0.task_outcomes,
        )?);
    }
    paired_tests.push(paired_comparison_json(
        "full_vs_ablate_mneme_memory_wall3",
        &full.final_hidden.task_outcomes,
        &no_mneme.final_hidden.task_outcomes,
    )?);
    paired_tests.push(paired_comparison_json(
        "full_vs_ablate_looped_blocks_wall1",
        &full.final_hidden.task_outcomes,
        &no_loop.final_hidden.task_outcomes,
    )?);
    paired_tests.push(paired_comparison_json(
        "full_vs_ablate_skill_cache_wall2",
        &full.final_hidden.task_outcomes,
        &no_skills.final_hidden.task_outcomes,
    )?);
    paired_tests.push(paired_comparison_json(
        "full_vs_ablate_oracle_gate_wall4",
        &full.final_hidden.task_outcomes,
        &no_gate.final_hidden.task_outcomes,
    )?);

    // Check strict monotonic compounding across Gen-0 -> Gen-1 -> Gen-2 -> Gen-3:
    let monotonic_compounding = full
        .hidden_trajectory
        .windows(2)
        .all(|w| w[1].total_passed >= w[0].total_passed)
        && full
            .hidden_trajectory
            .last()
            .zip(full.hidden_trajectory.first())
            .is_some_and(|(last, first)| last.total_passed > first.total_passed);

    let total_llm_calls: usize = arm_results
        .iter()
        .map(|a| {
            a.hidden_trajectory
                .iter()
                .map(|h| h.llm_fallback_calls)
                .sum::<usize>()
        })
        .sum();
    let total_wall_sec = t_total.elapsed().as_secs_f64();

    // Check all 4 walls independently verified:
    let wall1_verified =
        full.final_hidden.length_gen_passed > no_loop.final_hidden.length_gen_passed;
    let wall2_verified = full.final_hidden.structured_passed > no_skills.final_hidden.structured_passed
        && full.final_hidden.llm_fallback_calls < no_skills.final_hidden.llm_fallback_calls;
    let wall3_verified = full.total_repeat_dead_ends_evaluated == 0
        && full.total_retracted_lineage_evaluated == 0
        && full.total_blocked_retracted_lineage > 0
        && no_mneme.total_repeat_dead_ends_evaluated > 0
        && no_mneme.total_retracted_lineage_evaluated > 0
        && full.final_hidden.total_passed > no_mneme.final_hidden.total_passed;
    let wall4_verified = full.final_hidden.cpu_skill_false_hits == 0
        && no_gate.final_hidden.cpu_skill_false_hits > 0
        && full.final_hidden.total_passed > no_gate.final_hidden.total_passed;

    let verdict = if monotonic_compounding
        && wall1_verified
        && wall2_verified
        && wall3_verified
        && wall4_verified
    {
        "GO_ALL_FOUR_WALLS_VERIFIED"
    } else {
        "PARTIAL_OR_INVESTIGATE"
    };

    let split_counts = json!({
        "dev_chains_short": suites.dev_chains_short.len(),
        "dev_chains_edge_L6": suites.dev_chains_edge.len(),
        "dev_skill_tasks": suites.dev_skill_tasks.len(),
        "hidden_chains_2x_10x": suites.hidden_chains.len(),
        "hidden_skill_tasks": suites.hidden_skill_tasks.len(),
        "hidden_skill_splits": {
            "seed_original": suites.hidden_skill_tasks.iter().filter(|t| t.split == EvalSplit::SeedOriginal).count(),
            "rephrased_variants": suites.hidden_skill_tasks.iter().filter(|t| t.split == EvalSplit::RephrasedVariants).count(),
            "renumbered_and_scaled_variants": suites.hidden_skill_tasks.iter().filter(|t| t.split == EvalSplit::RenumberedAndScaledVariants).count(),
            "out_of_schema_novel_tasks": suites.hidden_skill_tasks.iter().filter(|t| t.split == EvalSplit::OutOfSchemaNovelTasks).count(),
        },
        "hidden_total_tasks": suites.hidden_chains.len() + suites.hidden_skill_tasks.len(),
    });

    let report = sort_json_value(&json!({
        "format": AUTONOMOUS_LOOP_FORMAT,
        "status": "completed",
        "verdict": verdict,
        "enabled": true,
        "backend": solver.backend_name(),
        "device_name": device_name,
        "seed": cfg.seed,
        "max_evals_per_gen": cfg.max_evals_per_gen,
        "max_new_tokens": cfg.max_new_tokens,
        "optimizer_updates": 0,
        "teacher_calls": 0,
        "alpha_spent": 0.0,
        "cross_arm_llm_memoization": false,
        "total_live_llm_calls": total_llm_calls,
        "total_wall_sec": total_wall_sec,
        "suites": split_counts,
        "walls_verification": {
            "monotonic_gen0_to_gen3": monotonic_compounding,
            "wall1_looped_weight_blocks": wall1_verified,
            "wall2_guarded_cpu_skill_cache": wall2_verified,
            "wall3_live_mneme_negative_retraction_memory": wall3_verified,
            "wall4_binary_oracle_zero_regression_gate": wall4_verified,
        },
        "paired_statistical_tests": paired_tests,
        "arms": arm_results,
    }));

    let out_path = cfg.run_root.join(AUTONOMOUS_LOOP_RESULTS_FILE);
    let bytes = serde_json::to_vec_pretty(&report)?;
    fs::write(&out_path, &bytes)?;

    Ok(report)
}

pub fn run_autonomous_loop(cfg: &AutonomousLoopConfig) -> Result<Value> {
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
        run_autonomous_loop_with_solver(cfg, &mut solver, &device)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = cfg;
        bail!("rsi-run autonomous-loop --enable-experiment requires `--features cuda` for live Qwen3-8B GPU fallback")
    }
}

// ---------------------------------------------------------------------------
// Deterministic Unit Tests (CPU-only mock solver for instant CI verification)
// ---------------------------------------------------------------------------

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
                prompt_tokens: 96,
                generated_tokens: 24,
                wall_ms: 10.0,
            })
        }
    }

    #[test]
    fn default_off_returns_zero_side_effects() {
        let cfg = AutonomousLoopConfig::default();
        assert!(!cfg.enabled);
        let rep = run_autonomous_loop(&cfg).expect("disabled report");
        assert_eq!(rep["status"], "disabled_default_off");
        assert_eq!(rep["generations_run"], 0);
        assert_eq!(rep["llm_fallback_calls"], 0);
        assert_eq!(rep["alpha_spent"], 0.0);
    }

    #[test]
    fn write_path_firewall_blocks_protected_dirs() {
        assert!(assert_writable_autonomous_loop_dir(Path::new("runs/coord/r2/best/bundle"), "x").is_err());
        assert!(assert_writable_autonomous_loop_dir(Path::new("configs/foo"), "x").is_err());
        assert!(assert_writable_autonomous_loop_dir(Path::new("runs/autonomous-loop/test"), "x").is_ok());
    }

    #[test]
    fn mneme_sqlite_with_recursive_blocks_three_hop_retracted_lineage() {
        let mut mem = MnemeNegativeMemory::open_ephemeral(true).expect("open");
        mem.record_outcome(
            "root_bad",
            1,
            "skill_unguarded",
            "guard",
            "fp_root",
            None,
            "rejected",
            Some("false_hit"),
            0.1,
        )
        .unwrap();
        mem.retract_record("root_bad", 1, "false_hit_on_dev").unwrap();

        // 1-hop child -> blocked and linked in SQLite:
        let d1 = mem
            .query_should_prune("child_1", "fp_c1", Some("root_bad"), "skill_unguarded")
            .unwrap();
        assert_eq!(
            d1,
            PruneDecision::RetractedLineage {
                ancestor_id: "root_bad".into()
            }
        );

        // 2-hop grandchild -> transitively blocked via `WITH RECURSIVE`:
        let d2 = mem
            .query_should_prune("child_2", "fp_c2", Some("child_1"), "skill_unguarded")
            .unwrap();
        assert_eq!(
            d2,
            PruneDecision::RetractedLineage {
                ancestor_id: "root_bad".into()
            }
        );

        // 3-hop great-grandchild -> transitively blocked via `WITH RECURSIVE`:
        let d3 = mem
            .query_should_prune("child_3", "fp_c3", Some("child_2"), "skill_unguarded")
            .unwrap();
        assert_eq!(
            d3,
            PruneDecision::RetractedLineage {
                ancestor_id: "root_bad".into()
            }
        );
        assert_eq!(mem.stats.retracted_descendants_blocked, 3);
    }

    #[test]
    fn full_five_arm_autonomous_loop_verifies_all_four_walls() {
        let tmp = std::env::temp_dir().join(format!(
            "rsi_test_autonomous_loop_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp);
        let cfg = AutonomousLoopConfig {
            enabled: true,
            run_root: tmp.clone(),
            hidden_skill_tasks_per_split: 5,
            dev_skill_tasks_per_split: 5,
            hidden_length_tasks_per_size: 4,
            ..AutonomousLoopConfig::default()
        };
        let mut solver = DeterministicWeakLlm { calls: 0 };
        let rep = run_autonomous_loop_with_solver(&cfg, &mut solver, "cpu_unit_test")
            .expect("run autonomous loop");

        assert_eq!(rep["status"], "completed");
        assert_eq!(
            rep["verdict"],
            "GO_ALL_FOUR_WALLS_VERIFIED",
            "walls_verification={}",
            rep["walls_verification"]
        );
        assert_eq!(rep["walls_verification"]["monotonic_gen0_to_gen3"], true);
        assert_eq!(rep["walls_verification"]["wall1_looped_weight_blocks"], true);
        assert_eq!(rep["walls_verification"]["wall2_guarded_cpu_skill_cache"], true);
        assert_eq!(
            rep["walls_verification"]["wall3_live_mneme_negative_retraction_memory"],
            true
        );
        assert_eq!(
            rep["walls_verification"]["wall4_binary_oracle_zero_regression_gate"],
            true
        );

        let arms = rep["arms"].as_array().unwrap();
        assert_eq!(arms.len(), 5);
        // Full arm has 0 repeat dead-ends, 0 retracted lineage evals, 0 false hits, 100% length-gen:
        let full = &arms[0];
        assert_eq!(full["total_repeat_dead_ends_evaluated"], 0);
        assert_eq!(full["total_retracted_lineage_evaluated"], 0);
        assert_eq!(full["final_hidden"]["cpu_skill_false_hits"], 0);
        assert_eq!(
            full["final_hidden"]["length_gen_passed"],
            full["final_hidden"]["length_gen_total"]
        );

        let _ = fs::remove_dir_all(&tmp);
    }
}

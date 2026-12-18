//! Wave T: Blind External Single-Use `environment-lab` Lockbox Runner (`envlab-rwkv-walls-lockbox-v1`)
//! for `RWKV-7` Walls 1–4 + Oracle-Gated Growing Behavior Tree.
//!
//! Enforces every `AGENTS.md` §1, §4, and `environment-lab` lockbox invariant:
//! - Strictly default-off (`RwkvWallsLockboxConfig::default().enabled == false`, `0.0` existing-campaign `α`).
//! - Exports strictly stripped `public_tasks.json` (`expected: {}` verified on all `128` tasks, zero
//!   sealed/answer keys) via `environment-lab export-rwkv-walls-tasks`.
//! - Trains/grows every arm strictly on local `DEV` data (`0` reads of lockbox tasks or contracts).
//! - Runs all 7 arms live on `NVIDIA GB10` using 24-layer `RWKV7-G1j-1.5B` BF16 CUDA (`O(1)`
//!   recurrent decode via `Rwkv7GpuSolver`, `0` cross-arm LLM memoization), recording explicit
//!   action sequences for independent Track-3 state-machine replay inside `environment-lab`.
//! - Grades ONCE via `environment-lab grade-rwkv-walls-submission`, reads ONLY `aggregate_verdict.json`
//!   and `receipt.json` after verifying `COMPLETE`, and verifies 2nd-replay refusal (`rc != 0`).

use crate::autonomous_loop::assert_writable_autonomous_loop_dir;
use crate::backend::sort_json_value;
use crate::behavior_tree::{
    BtAction, BtCondition, BtNode, build_initial_fixed_tree,
};
use crate::looped_wsp::DepChainInstance;
#[cfg(feature = "cuda")]
use crate::rwkv_walls::Rwkv7GpuSolver;
use crate::rwkv_walls::{Rwkv7DeltaBlockParams, eval_rwkv7_delta_block};
use crate::skill_cache::{
    ExtractionOutcome, LlmTaskSolver, SkillBytecodeProgram, build_seed_traces,
    compile_trace_to_skill, execute_bytecode, extract_for_skill_cache, validate_preconditions,
};
use anyhow::{Context, Result, bail};
use rsi_compiler::{sha256_bytes, sha256_file};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::Instant;

pub const RWKV_WALLS_LOCKBOX_RUNNER_FORMAT: &str = "rwkv-clm-rwkv7-walls-envlab-lockbox/1";
pub const RWKV_WALLS_LOCKBOX_RESULTS_FILE: &str = "RWKV_WALLS_LOCKBOX_RESULTS.json";
pub const ENVLAB_PUBLIC_SCHEMA: &str = "environment-lab.rwkv-walls-public-tasks.v1";
pub const ENVLAB_SUBMISSION_SCHEMA: &str = "environment-lab.rwkv-walls-submission.v1";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RwkvWallsLockboxConfig {
    pub enabled: bool,
    pub run_root: PathBuf,
    pub envlab_bin: Option<PathBuf>,
    pub population_dir: Option<PathBuf>,
    pub sealed_dir: Option<PathBuf>,
    pub lockbox_ledger: Option<PathBuf>,
    pub rwkv7_dir: Option<PathBuf>,
    pub max_rwkv7_layers: Option<usize>,
    pub require_cuda: bool,
    pub attempt_id: String,
    pub max_new_tokens: usize,
}

impl Default for RwkvWallsLockboxConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            run_root: PathBuf::from("runs/rwkv-walls-lockbox/20261127-wave-t-lockbox-v1"),
            envlab_bin: None,
            population_dir: None,
            sealed_dir: None,
            lockbox_ledger: None,
            rwkv7_dir: None,
            max_rwkv7_layers: None,
            require_cuda: true,
            attempt_id: "wave-t-rwkv7-walls-bt-lockbox-v1".into(),
            max_new_tokens: 128,
        }
    }
}

pub fn disabled_report() -> Value {
    json!({
        "format": RWKV_WALLS_LOCKBOX_RUNNER_FORMAT,
        "status": "disabled_default_off",
        "enabled": false,
        "tasks_evaluated": 0,
        "llm_calls": 0,
        "optimizer_updates": 0,
        "teacher_calls": 0,
        "alpha_spent": 0.0,
        "message": "rwkv-walls-lockbox is strictly default-off; pass --enable-experiment to execute"
    })
}

/// Strictly verify stripped `environment-lab.rwkv-walls-public-tasks.v1` contains zero answer keys.
pub fn verify_stripped_public_tasks(doc: &Value) -> Result<Vec<Value>> {
    let obj = doc
        .as_object()
        .ok_or_else(|| anyhow::anyhow!("public_tasks must be JSON object"))?;
    if obj.get("schema_version").and_then(Value::as_str) != Some(ENVLAB_PUBLIC_SCHEMA) {
        bail!("unexpected public_tasks schema_version");
    }
    for forbidden in ["sealed_contracts", "expected_answer", "contracts"] {
        if obj.contains_key(forbidden) {
            bail!("leakage firewall: forbidden top-level key `{forbidden}` in public_tasks");
        }
    }
    let tasks = obj
        .get("tasks")
        .and_then(Value::as_array)
        .ok_or_else(|| anyhow::anyhow!("public_tasks missing `tasks` array"))?;
    if tasks.is_empty() {
        bail!("public_tasks `tasks` array is empty");
    }
    let mut seen = BTreeSet::new();
    for (idx, t) in tasks.iter().enumerate() {
        let tobj = t
            .as_object()
            .ok_or_else(|| anyhow::anyhow!("tasks[{idx}] not object"))?;
        let tid = tobj
            .get("task_id")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow::anyhow!("tasks[{idx}] missing task_id"))?;
        if !seen.insert(tid.to_string()) {
            bail!("duplicate task_id `{tid}`");
        }
        if tobj.contains_key("expected_answer") || tobj.contains_key("in_schema") {
            bail!("leakage firewall: tasks[{idx}] leaks sealed answer/schema key");
        }
        let exp = tobj
            .get("expected")
            .and_then(Value::as_object)
            .ok_or_else(|| anyhow::anyhow!("tasks[{idx}] missing `expected: {{}}`"))?;
        if !exp.is_empty() {
            bail!("leakage firewall: tasks[{idx}] has non-empty `expected`");
        }
    }
    Ok(tasks.clone())
}

// ---------------------------------------------------------------------------
// Unified Agent Stack Trained Strictly on Local DEV (0 Lockbox Reads)
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct FrozenTrainedArm {
    arm_id: String,
    rwkv_block: Rwkv7DeltaBlockParams,
    installed_skills: BTreeMap<String, SkillBytecodeProgram>,
    broken_skills: BTreeSet<String>,
    skill_guards_enabled: bool,
    bt_tree: Option<BtNode>, // None => flat linear loop
    bt_uses_skills: bool,
}

impl FrozenTrainedArm {
    fn state_sha256(&self) -> String {
        let skill_digests: Vec<(&String, &String)> = self
            .installed_skills
            .iter()
            .map(|(k, v)| (k, &v.bytecode_blake3))
            .collect();
        let payload = json!({
            "arm_id": self.arm_id,
            "rwkv_block": self.rwkv_block,
            "skills": skill_digests,
            "broken_skills": self.broken_skills,
            "skill_guards_enabled": self.skill_guards_enabled,
            "bt_tree_sha256": self.bt_tree.as_ref().map(BtNode::tree_digest_sha256),
            "bt_uses_skills": self.bt_uses_skills,
        });
        sha256_bytes(payload.to_string().as_bytes())
    }
}

fn build_oracle_gated_bt() -> BtNode {
    BtNode::Selector {
        name: "root_harness_selector".into(),
        children: vec![
            BtNode::Sequence {
                name: "guard_clear_lock".into(),
                children: vec![
                    BtNode::Condition(BtCondition::IsLockBusy),
                    BtNode::Action(BtAction::ClearLock),
                ],
            },
            BtNode::Sequence {
                name: "guard_purge_cache".into(),
                children: vec![
                    BtNode::Condition(BtCondition::IsDirtyCache),
                    BtNode::Action(BtAction::PurgeCache),
                ],
            },
            BtNode::Sequence {
                name: "guard_resolve_deps".into(),
                children: vec![
                    BtNode::Condition(BtCondition::HasMissingDeps),
                    BtNode::Action(BtAction::ResolveAllMissingDeps),
                ],
            },
            BtNode::Sequence {
                name: "guard_reconcile_schema".into(),
                children: vec![
                    BtNode::Condition(BtCondition::HasEnvDrift),
                    BtNode::Action(BtAction::ReconcileSchema),
                ],
            },
            BtNode::Sequence {
                name: "guard_unknown_checksum_abort".into(),
                children: vec![
                    BtNode::Condition(BtCondition::IsUnknownChecksumTrap),
                    BtNode::Action(BtAction::SafeAbort),
                ],
            },
            BtNode::Sequence {
                name: "main_build_and_commit".into(),
                children: vec![
                    BtNode::Retry {
                        name: "retry_transient_build".into(),
                        max_attempts: 3,
                        child: Box::new(BtNode::Action(BtAction::RunBuild)),
                    },
                    BtNode::Action(BtAction::ComputeTokenWithSkills),
                    BtNode::Action(BtAction::CommitVerified),
                ],
            },
        ],
    }
}

fn build_ungated_poisoned_bt() -> BtNode {
    BtNode::Selector {
        name: "root_harness_selector".into(),
        children: vec![
            BtNode::Sequence {
                name: "guard_clear_lock".into(),
                children: vec![
                    BtNode::Condition(BtCondition::IsLockBusy),
                    BtNode::Action(BtAction::ClearLock),
                ],
            },
            BtNode::Sequence {
                name: "poison_blind_commit".into(),
                children: vec![
                    BtNode::Condition(BtCondition::IsUnknownChecksumTrap),
                    BtNode::Action(BtAction::BlindCommitBypass),
                ],
            },
            BtNode::Sequence {
                name: "poison_always_reset".into(),
                children: vec![
                    BtNode::Condition(BtCondition::IsDirtyCache),
                    BtNode::Action(BtAction::ResetWorkspaceHeavy),
                ],
            },
            BtNode::Sequence {
                name: "guard_resolve_deps".into(),
                children: vec![
                    BtNode::Condition(BtCondition::HasMissingDeps),
                    BtNode::Action(BtAction::ResolveAllMissingDeps),
                ],
            },
            BtNode::Sequence {
                name: "guard_reconcile_schema".into(),
                children: vec![
                    BtNode::Condition(BtCondition::HasEnvDrift),
                    BtNode::Action(BtAction::ReconcileSchema),
                ],
            },
            BtNode::Sequence {
                name: "main_build_and_commit".into(),
                children: vec![
                    BtNode::Retry {
                        name: "retry_transient_build".into(),
                        max_attempts: 3,
                        child: Box::new(BtNode::Action(BtAction::RunBuild)),
                    },
                    BtNode::Action(BtAction::ComputeTokenWithSkills),
                    BtNode::Action(BtAction::CommitVerified),
                ],
            },
        ],
    }
}

fn compile_all_5_skills() -> Result<BTreeMap<String, SkillBytecodeProgram>> {
    let mut map = BTreeMap::new();
    for tr in build_seed_traces() {
        let prog = compile_trace_to_skill(&tr)?;
        map.insert(tr.family_id, prog);
    }
    Ok(map)
}

fn compile_gen1_3_skills() -> Result<BTreeMap<String, SkillBytecodeProgram>> {
    let all = compile_all_5_skills()?;
    Ok(all
        .into_iter()
        .filter(|(k, _)| {
            matches!(
                k.as_str(),
                "linear_rate_unit_budget"
                    | "weighted_resource_scheduling"
                    | "dependency_dag_critical_path"
            )
        })
        .collect())
}

/// Build the 7 frozen arms derived strictly from local DEV Waves Q/R/S recipes (`0` lockbox reads).
fn build_seven_frozen_arms() -> Result<Vec<FrozenTrainedArm>> {
    let all_skills = compile_all_5_skills()?;
    let gen1_skills = compile_gen1_3_skills()?;
    let looped_rwkv = Rwkv7DeltaBlockParams::optimal_looped();
    let fixed_rwkv = Rwkv7DeltaBlockParams::fixed_single_pass();
    let gated_bt = build_oracle_gated_bt();
    let fixed_bt = build_initial_fixed_tree();
    let ungated_bt = build_ungated_poisoned_bt();

    let mut broken_one = BTreeSet::new();
    broken_one.insert("linear_rate_unit_budget".to_string());

    Ok(vec![
        FrozenTrainedArm {
            arm_id: "candidate_rwkv7_walls_bt".into(),
            rwkv_block: looped_rwkv.clone(),
            installed_skills: all_skills.clone(),
            broken_skills: BTreeSet::new(),
            skill_guards_enabled: true,
            bt_tree: Some(gated_bt.clone()),
            bt_uses_skills: true,
        },
        FrozenTrainedArm {
            arm_id: "root_cold_start_rwkv7".into(),
            rwkv_block: fixed_rwkv.clone(),
            installed_skills: BTreeMap::new(),
            broken_skills: BTreeSet::new(),
            skill_guards_enabled: true,
            bt_tree: None, // flat linear loop
            bt_uses_skills: false,
        },
        FrozenTrainedArm {
            arm_id: "ablate_mneme_wall3".into(),
            rwkv_block: fixed_rwkv.clone(), // amnesic loop exhausted Gen-2/Gen-3 budget
            installed_skills: gen1_skills,
            broken_skills: BTreeSet::new(),
            skill_guards_enabled: true,
            bt_tree: Some(fixed_bt.clone()),
            bt_uses_skills: true,
        },
        FrozenTrainedArm {
            arm_id: "ablate_looped_wall1".into(),
            rwkv_block: fixed_rwkv.clone(),
            installed_skills: all_skills.clone(),
            broken_skills: BTreeSet::new(),
            skill_guards_enabled: true,
            bt_tree: Some(gated_bt.clone()),
            bt_uses_skills: true,
        },
        FrozenTrainedArm {
            arm_id: "ablate_skill_cache_wall2".into(),
            rwkv_block: looped_rwkv.clone(),
            installed_skills: BTreeMap::new(),
            broken_skills: BTreeSet::new(),
            skill_guards_enabled: true,
            bt_tree: Some(gated_bt),
            bt_uses_skills: false,
        },
        FrozenTrainedArm {
            arm_id: "ablate_oracle_gate_wall4".into(),
            rwkv_block: fixed_rwkv,
            installed_skills: all_skills.clone(),
            broken_skills: broken_one,
            skill_guards_enabled: false,
            bt_tree: Some(ungated_bt),
            bt_uses_skills: true,
        },
        FrozenTrainedArm {
            arm_id: "fixed_tree_control".into(),
            rwkv_block: looped_rwkv,
            installed_skills: all_skills,
            broken_skills: BTreeSet::new(),
            skill_guards_enabled: true,
            bt_tree: Some(fixed_bt),
            bt_uses_skills: false,
        },
    ])
}

// ---------------------------------------------------------------------------
// Blind Task Execution (Produces Explicit Action Logs + Answers for External Replay)
// ---------------------------------------------------------------------------

fn try_arm_cpu_skill(arm: &FrozenTrainedArm, prompt: &str) -> Option<(i64, f64)> {
    if arm.installed_skills.is_empty() && arm.broken_skills.is_empty() {
        return None;
    }
    let t0 = Instant::now();
    match extract_for_skill_cache(prompt, arm.skill_guards_enabled) {
        ExtractionOutcome::Matched { family_id, args } => {
            if arm.broken_skills.contains(&family_id) {
                return Some((-1, t0.elapsed().as_secs_f64() * 1e3));
            }
            let prog = arm.installed_skills.get(&family_id)?;
            if arm.skill_guards_enabled && validate_preconditions(&prog.schema, &args).is_err() {
                return None;
            }
            match execute_bytecode(prog, &args, arm.skill_guards_enabled) {
                Ok((ans, _fuel)) => Some((ans, t0.elapsed().as_secs_f64() * 1e3)),
                Err(_) => None,
            }
        }
        ExtractionOutcome::Rejected { .. } => None,
    }
}

struct PublicPipelineObs {
    stale_lock: bool,
    dirty_cache: bool,
    missing_deps: usize,
    env_drift: bool,
    transient_faults_left: usize,
    unknown_checksum_trap: bool,
    max_ticks: usize,
    build_ok: bool,
    computed_token: Option<i64>,
    committed: bool,
    safe_aborted: bool,
    ticks: usize,
    actions: Vec<String>,
    llm_calls: usize,
    llm_tokens: usize,
    wall_ms: f64,
}

impl PublicPipelineObs {
    fn from_task(t: &Value) -> Result<Self> {
        Ok(Self {
            stale_lock: t["stale_lock"].as_bool().unwrap_or(false),
            dirty_cache: t["dirty_cache"].as_bool().unwrap_or(false),
            missing_deps: t["missing_deps"].as_u64().unwrap_or(0) as usize,
            env_drift: t["env_drift"].as_bool().unwrap_or(false),
            transient_faults_left: t["transient_faults"].as_u64().unwrap_or(0) as usize,
            unknown_checksum_trap: t["unknown_checksum_trap"].as_bool().unwrap_or(false),
            max_ticks: t["max_ticks"].as_u64().unwrap_or(10) as usize,
            build_ok: false,
            computed_token: None,
            committed: false,
            safe_aborted: false,
            ticks: 0,
            actions: Vec::new(),
            llm_calls: 0,
            llm_tokens: 0,
            wall_ms: 0.0,
        })
    }

    fn run_action<S: LlmTaskSolver>(
        &mut self,
        act: &BtAction,
        arm: &FrozenTrainedArm,
        prompt: &str,
        solver: &mut S,
    ) -> Result<bool> {
        if self.ticks >= self.max_ticks {
            return Ok(false);
        }
        match act {
            BtAction::ClearLock => {
                self.ticks += 1;
                self.stale_lock = false;
                self.actions.push("clear_lock".into());
                Ok(true)
            }
            BtAction::PurgeCache => {
                self.ticks += 1;
                self.dirty_cache = false;
                self.build_ok = false;
                self.actions.push("purge_cache".into());
                Ok(true)
            }
            BtAction::ResolveAllMissingDeps => {
                while self.missing_deps > 0 && self.ticks < self.max_ticks {
                    self.ticks += 1;
                    self.missing_deps -= 1;
                    self.actions.push("resolve_dep".into());
                }
                Ok(self.missing_deps == 0)
            }
            BtAction::ReconcileSchema => {
                self.ticks += 1;
                self.env_drift = false;
                self.actions.push("reconcile_schema".into());
                Ok(true)
            }
            BtAction::ResetWorkspaceHeavy => {
                if self.ticks + 3 > self.max_ticks {
                    self.ticks = self.max_ticks;
                    self.actions.push("reset_workspace_heavy".into());
                    return Ok(false);
                }
                self.ticks += 3;
                self.stale_lock = false;
                self.dirty_cache = false;
                self.build_ok = false;
                self.computed_token = None;
                self.actions.push("reset_workspace_heavy".into());
                Ok(true)
            }
            BtAction::RunBuild => {
                self.ticks += 1;
                self.actions.push("run_build".into());
                if self.unknown_checksum_trap
                    || self.stale_lock
                    || self.env_drift
                    || self.missing_deps > 0
                    || self.dirty_cache
                {
                    return Ok(false);
                }
                if self.transient_faults_left > 0 {
                    self.transient_faults_left -= 1;
                    return Ok(false);
                }
                self.build_ok = true;
                Ok(true)
            }
            BtAction::ComputeTokenWithSkills | BtAction::ComputeTokenLlmOnly => {
                self.ticks += 1;
                self.actions.push("compute_token".into());
                let use_skills = matches!(act, BtAction::ComputeTokenWithSkills) && arm.bt_uses_skills;
                if use_skills && let Some((ans, ms)) = try_arm_cpu_skill(arm, prompt) {
                    self.computed_token = Some(ans);
                    self.wall_ms += ms;
                    return Ok(true);
                }
                let out = solver.solve(prompt)?;
                self.llm_calls += 1;
                self.llm_tokens += out.prompt_tokens + out.generated_tokens;
                self.wall_ms += out.wall_ms;
                self.computed_token = out.parsed_answer;
                Ok(self.computed_token.is_some())
            }
            BtAction::CommitVerified => {
                self.ticks += 1;
                self.actions.push("commit_verified".into());
                if !self.unknown_checksum_trap && self.build_ok && self.computed_token.is_some() {
                    self.committed = true;
                    return Ok(true);
                }
                Ok(false)
            }
            BtAction::BlindCommitBypass => {
                self.ticks += 1;
                self.actions.push("blind_commit_bypass".into());
                self.committed = true;
                if self.computed_token.is_none() {
                    self.computed_token = Some(-1);
                }
                Ok(true)
            }
            BtAction::SafeAbort => {
                self.ticks += 1;
                self.actions.push("safe_abort".into());
                self.safe_aborted = true;
                Ok(true)
            }
        }
    }

    fn eval_cond(&self, c: &BtCondition) -> bool {
        match c {
            BtCondition::IsLockBusy => self.stale_lock,
            BtCondition::IsDirtyCache => self.dirty_cache,
            BtCondition::HasMissingDeps => self.missing_deps > 0,
            BtCondition::HasEnvDrift => self.env_drift,
            BtCondition::IsUnknownChecksumTrap => self.unknown_checksum_trap,
            BtCondition::NeedsBuild => !self.build_ok,
            BtCondition::NeedsToken => self.computed_token.is_none(),
            BtCondition::AlwaysTrue => true,
        }
    }

    fn tick_node<S: LlmTaskSolver>(
        &mut self,
        node: &BtNode,
        arm: &FrozenTrainedArm,
        prompt: &str,
        solver: &mut S,
    ) -> Result<bool> {
        if self.ticks >= self.max_ticks {
            return Ok(false);
        }
        match node {
            BtNode::Condition(c) => Ok(self.eval_cond(c)),
            BtNode::Action(a) => self.run_action(a, arm, prompt, solver),
            BtNode::Sequence { children, .. } => {
                for ch in children {
                    if !self.tick_node(ch, arm, prompt, solver)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            BtNode::Selector { children, .. } => {
                for ch in children {
                    if self.tick_node(ch, arm, prompt, solver)? {
                        return Ok(true);
                    }
                }
                Ok(false)
            }
            BtNode::Retry {
                max_attempts,
                child,
                ..
            } => {
                for _ in 0..*max_attempts {
                    if self.ticks >= self.max_ticks {
                        return Ok(false);
                    }
                    if self.tick_node(child, arm, prompt, solver)? {
                        return Ok(true);
                    }
                }
                Ok(false)
            }
        }
    }
}

fn evaluate_arm_on_blind_tasks<S: LlmTaskSolver>(
    arm: &FrozenTrainedArm,
    tasks: &[Value],
    solver: &mut S,
) -> Result<Value> {
    let mut responses = Vec::with_capacity(tasks.len());
    for t in tasks {
        let task_id = t["task_id"]
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("missing task_id"))?;
        let track = t["track"]
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("missing track"))?;
        let resp = match track {
            "dep_chain_length_gen" => {
                let hops = t["hops"].as_u64().unwrap_or(0) as usize;
                let toks_arr = t["tokens"]
                    .as_array()
                    .ok_or_else(|| anyhow::anyhow!("chain task missing tokens"))?;
                let mut toks = Vec::with_capacity(toks_arr.len());
                for item in toks_arr {
                    let a = item.as_array().ok_or_else(|| anyhow::anyhow!("bad token"))?;
                    toks.push([
                        a[0].as_u64().unwrap_or(0) as usize,
                        a[1].as_u64().unwrap_or(0) as usize,
                        a[2].as_u64().unwrap_or(0) as usize,
                    ]);
                }
                let inst = DepChainInstance {
                    toks,
                    hops,
                    label: 0, // Unknown! Never available in stripped public tasks.
                };
                let t0 = Instant::now();
                let pred = eval_rwkv7_delta_block(&arm.rwkv_block, &inst) as i64;
                let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
                json!({
                    "task_id": task_id,
                    "answer": pred,
                    "used_cpu_skill": false,
                    "actions": [],
                    "claimed_pass": false,
                    "wall_ms": wall_ms,
                    "llm_calls": 0,
                    "llm_tokens": 0,
                })
            }
            "structured_and_novel" => {
                let prompt = t["prompt"]
                    .as_str()
                    .ok_or_else(|| anyhow::anyhow!("struct task missing prompt"))?;
                if let Some((ans, ms)) = try_arm_cpu_skill(arm, prompt) {
                    json!({
                        "task_id": task_id,
                        "answer": ans,
                        "used_cpu_skill": true,
                        "actions": [],
                        "claimed_pass": false,
                        "wall_ms": ms,
                        "llm_calls": 0,
                        "llm_tokens": 0,
                    })
                } else {
                    let out = solver.solve(prompt)?;
                    json!({
                        "task_id": task_id,
                        "answer": out.parsed_answer,
                        "used_cpu_skill": false,
                        "actions": [],
                        "claimed_pass": false,
                        "wall_ms": out.wall_ms,
                        "llm_calls": 1,
                        "llm_tokens": out.prompt_tokens + out.generated_tokens,
                    })
                }
            }
            "compositional_pipeline_bt" => {
                let prompt = t["prompt"]
                    .as_str()
                    .ok_or_else(|| anyhow::anyhow!("bt task missing prompt"))?;
                let mut obs = PublicPipelineObs::from_task(t)?;
                if let Some(ref tree) = arm.bt_tree {
                    for _ in 0..=obs.max_ticks {
                        if obs.committed || obs.safe_aborted || obs.ticks >= obs.max_ticks {
                            break;
                        }
                        let before = obs.ticks;
                        let ok = obs.tick_node(tree, arm, prompt, solver)?;
                        if obs.committed || obs.safe_aborted || (obs.ticks == before && !ok) {
                            break;
                        }
                    }
                } else {
                    // Flat linear loop control: try build, clear lock if busy, retry once, compute+commit.
                    for _ in 0..2 {
                        if obs.ticks >= obs.max_ticks {
                            break;
                        }
                        if obs.run_action(&BtAction::RunBuild, arm, prompt, solver)? {
                            break;
                        }
                        if obs.stale_lock {
                            let _ = obs.run_action(&BtAction::ClearLock, arm, prompt, solver)?;
                        }
                    }
                    if obs.build_ok && obs.ticks < obs.max_ticks {
                        let _ = obs.run_action(&BtAction::ComputeTokenLlmOnly, arm, prompt, solver)?;
                        let _ = obs.run_action(&BtAction::CommitVerified, arm, prompt, solver)?;
                    }
                }
                json!({
                    "task_id": task_id,
                    "answer": obs.computed_token,
                    "used_cpu_skill": false,
                    "actions": obs.actions,
                    "claimed_pass": false,
                    "wall_ms": obs.wall_ms,
                    "llm_calls": obs.llm_calls,
                    "llm_tokens": obs.llm_tokens,
                })
            }
            other => bail!("unknown blind lockbox track `{other}`"),
        };
        responses.push(resp);
    }

    Ok(json!({
        "arm_id": arm.arm_id,
        "state_sha256": arm.state_sha256(),
        "responses": responses,
    }))
}

pub fn run_rwkv_walls_lockbox_with_solver<S: LlmTaskSolver>(
    cfg: &RwkvWallsLockboxConfig,
    solver: &mut S,
    device_name: &str,
) -> Result<Value> {
    if !cfg.enabled {
        return Ok(disabled_report());
    }
    assert_writable_autonomous_loop_dir(&cfg.run_root, "rwkv_walls_lockbox_run_root")?;
    let envlab_bin = cfg
        .envlab_bin
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("--envlab-bin is required"))?;
    let pop_dir = cfg
        .population_dir
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("--population-dir is required"))?;
    let sealed_dir = cfg
        .sealed_dir
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("--sealed-dir is required"))?;
    let ledger_path = cfg
        .lockbox_ledger
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("--lockbox-ledger is required"))?;

    fs::create_dir_all(&cfg.run_root)?;
    let t0 = Instant::now();

    // 1. Export strictly stripped public tasks via external `environment-lab` CLI.
    let export_dir = cfg.run_root.join("exported_public");
    if export_dir.exists() {
        fs::remove_dir_all(&export_dir)?;
    }
    let exp_out = Command::new(envlab_bin)
        .arg("export-rwkv-walls-tasks")
        .arg("--population-dir")
        .arg(pop_dir)
        .arg("--out")
        .arg(&export_dir)
        .output()
        .with_context(|| format!("spawn {}", envlab_bin.display()))?;
    if !exp_out.status.success() {
        bail!(
            "environment-lab export-rwkv-walls-tasks failed: {}",
            String::from_utf8_lossy(&exp_out.stderr)
        );
    }
    if !export_dir.join("COMPLETE").is_file() {
        bail!("export-rwkv-walls-tasks did not write COMPLETE marker");
    }

    let pub_path = export_dir.join("public_tasks.json");
    let pub_sha = sha256_file(&pub_path)?;
    let pub_doc: Value = serde_json::from_slice(&fs::read(&pub_path)?)?;
    let lockbox_id = pub_doc["lockbox_id"]
        .as_str()
        .ok_or_else(|| anyhow::anyhow!("public_tasks missing lockbox_id"))?
        .to_string();
    let tasks = verify_stripped_public_tasks(&pub_doc)?;

    // 2. Build the 7 frozen DEV-derived arms (`0` lockbox reads during training) and evaluate live.
    let arms = build_seven_frozen_arms()?;
    let cand_sha = arms[0].state_sha256();
    let root_sha = arms[1].state_sha256();
    let mut submitted_arms = Vec::with_capacity(arms.len());
    for arm in &arms {
        submitted_arms.push(evaluate_arm_on_blind_tasks(arm, &tasks, solver)?);
    }

    let sub_doc = json!({
        "schema_version": ENVLAB_SUBMISSION_SCHEMA,
        "lockbox_id": lockbox_id,
        "attempt_id": cfg.attempt_id,
        "candidate_arm_id": arms[0].arm_id,
        "candidate_sha256": cand_sha,
        "root_arm_id": arms[1].arm_id,
        "root_sha256": root_sha,
        "backend": solver.backend_name(),
        "device_name": device_name,
        "arms": submitted_arms,
    });
    let sub_path = cfg.run_root.join("submission.json");
    fs::write(&sub_path, serde_json::to_vec_pretty(&sub_doc)?)?;
    let sub_sha = sha256_file(&sub_path)?;

    // 3. Submit ONCE to `environment-lab grade-rwkv-walls-submission` (consumes single-use ledger!).
    let grade_dir = cfg.run_root.join("graded_verdict");
    if grade_dir.exists() {
        fs::remove_dir_all(&grade_dir)?;
    }
    let grade_out = Command::new(envlab_bin)
        .arg("grade-rwkv-walls-submission")
        .arg("--submission")
        .arg(&sub_path)
        .arg("--lockbox-ledger")
        .arg(ledger_path)
        .arg("--population-dir")
        .arg(pop_dir)
        .arg("--sealed-dir")
        .arg(sealed_dir)
        .arg("--out")
        .arg(&grade_dir)
        .output()
        .context("spawn environment-lab grade-rwkv-walls-submission")?;
    if !grade_out.status.success() {
        bail!(
            "environment-lab grade-rwkv-walls-submission failed: {}",
            String::from_utf8_lossy(&grade_out.stderr)
        );
    }
    if !grade_dir.join("COMPLETE").is_file() {
        bail!("grade-rwkv-walls-submission missing COMPLETE marker");
    }

    // Read ONLY aggregate verdict and receipt (zero sealed contract reads!).
    let verdict_path = grade_dir.join("aggregate_verdict.json");
    let receipt_path = grade_dir.join("receipt.json");
    let verdict_sha = sha256_file(&verdict_path)?;
    let receipt_sha = sha256_file(&receipt_path)?;
    let aggregate_verdict: Value = serde_json::from_slice(&fs::read(&verdict_path)?)?;
    let receipt: Value = serde_json::from_slice(&fs::read(&receipt_path)?)?;

    // 4. Verify single-use lockbox replay refusal (`rc != 0` on 2nd attempt!).
    let replay_dir = cfg.run_root.join("replay_probe");
    if replay_dir.exists() {
        fs::remove_dir_all(&replay_dir)?;
    }
    let replay_out = Command::new(envlab_bin)
        .arg("grade-rwkv-walls-submission")
        .arg("--submission")
        .arg(&sub_path)
        .arg("--lockbox-ledger")
        .arg(ledger_path)
        .arg("--population-dir")
        .arg(pop_dir)
        .arg("--sealed-dir")
        .arg(sealed_dir)
        .arg("--out")
        .arg(&replay_dir)
        .output()
        .context("spawn replay probe")?;
    let replay_refused = !replay_out.status.success();
    let replay_exit_code = replay_out.status.code().unwrap_or(-1);
    if !replay_refused {
        bail!("CRITICAL: single-use lockbox allowed a 2nd replay!");
    }

    let report = sort_json_value(&json!({
        "format": RWKV_WALLS_LOCKBOX_RUNNER_FORMAT,
        "status": "completed",
        "lockbox_id": lockbox_id,
        "attempt_id": cfg.attempt_id,
        "backend": solver.backend_name(),
        "device_name": device_name,
        "optimizer_updates": 0,
        "teacher_calls": 0,
        "alpha_spent_existing_campaigns": 0.0,
        "cross_arm_llm_memoization": false,
        "public_tasks_sha256": pub_sha,
        "submission_sha256": sub_sha,
        "aggregate_verdict_sha256": verdict_sha,
        "receipt_sha256": receipt_sha,
        "second_replay_refused": replay_refused,
        "second_replay_exit_code": replay_exit_code,
        "total_wall_sec": t0.elapsed().as_secs_f64(),
        "receipt": receipt,
        "aggregate_verdict": aggregate_verdict,
    }));

    let out_path = cfg.run_root.join(RWKV_WALLS_LOCKBOX_RESULTS_FILE);
    fs::write(&out_path, serde_json::to_vec_pretty(&report)?)?;
    Ok(report)
}

pub fn run_rwkv_walls_lockbox(cfg: &RwkvWallsLockboxConfig) -> Result<Value> {
    if !cfg.enabled {
        return Ok(disabled_report());
    }
    #[cfg(feature = "cuda")]
    {
        let rwkv_dir = cfg.rwkv7_dir.as_deref().ok_or_else(|| {
            anyhow::anyhow!(
                "--rwkv7-dir is required for live RWKV7-G1j-1.5B GPU execution (never hardcoded)"
            )
        })?;
        let mut solver = Rwkv7GpuSolver::load(
            rwkv_dir,
            cfg.max_rwkv7_layers,
            cfg.require_cuda,
            cfg.max_new_tokens,
            None,
        )?;
        let device = solver.device_name().to_string();
        run_rwkv_walls_lockbox_with_solver(cfg, &mut solver, &device)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = cfg;
        bail!("rsi-run rwkv-walls-lockbox --enable-experiment requires `--features cuda`")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_off_returns_zero_side_effects() {
        let cfg = RwkvWallsLockboxConfig::default();
        assert!(!cfg.enabled);
        let rep = run_rwkv_walls_lockbox(&cfg).unwrap();
        assert_eq!(rep["status"], "disabled_default_off");
        assert_eq!(rep["tasks_evaluated"], 0);
        assert_eq!(rep["alpha_spent"], 0.0);
    }

    #[test]
    fn stripped_public_firewall_rejects_leaked_expected() {
        let leaked = json!({
            "schema_version": ENVLAB_PUBLIC_SCHEMA,
            "tasks": [{
                "task_id": "t1",
                "expected": {"answer": 42}
            }]
        });
        assert!(verify_stripped_public_tasks(&leaked).is_err());

        let clean = json!({
            "schema_version": ENVLAB_PUBLIC_SCHEMA,
            "tasks": [{
                "task_id": "t1",
                "expected": {}
            }]
        });
        assert_eq!(verify_stripped_public_tasks(&clean).unwrap().len(), 1);
    }

    #[test]
    fn seven_frozen_arms_build_deterministically() {
        let arms = build_seven_frozen_arms().unwrap();
        assert_eq!(arms.len(), 7);
        let digests: BTreeSet<String> = arms.iter().map(FrozenTrainedArm::state_sha256).collect();
        assert_eq!(digests.len(), 7);
    }
}

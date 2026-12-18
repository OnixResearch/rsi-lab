//! Wave W: Blind External Single-Use `environment-lab` Lockbox Runner
//! (`envlab-tts-gen5-lockbox-v1`) for Loop + Stateful Pure-Rust Gen-5 Test-Time Program Synthesis.
//!
//! Enforces every `AGENTS.md` §1, §4, and `environment-lab` lockbox invariant:
//! - Strictly default-off (`TtsGen5LockboxConfig::default().enabled == false`, `0.0` existing-campaign `α`).
//! - Exports strictly stripped `public_tasks.json` (`expected: {}` verified on all `64` tasks, zero
//!   sealed/answer/family keys) via `environment-lab export-tts-gen5-tasks`.
//! - Type-enforced zero ground-truth peeking: every solver arm receives ONLY `prompt: &str` from
//!   `BlindPublicTask` (plus opaque `task_id` solely for `cpu_skill_origin_task_id` auditing and
//!   Mneme record keys — never parsed or branched on).
//! - 100% prompt parity across all 5 arms, ZERO cross-arm LLM memoization, `optimizer_updates = 0`,
//!   `teacher_calls = 0`, zero host-local paths in submission or results JSON.
//! - Grades ONCE via `environment-lab grade-tts-gen5-submission`, reads ONLY `aggregate_verdict.json`
//!   and `receipt.json` after verifying `COMPLETE`, and verifies 2nd-replay refusal (`rc != 0`).

use crate::autonomous_loop::{MnemeNegativeMemory, assert_writable_autonomous_loop_dir};
use crate::backend::sort_json_value;
#[cfg(feature = "cuda")]
use crate::rwkv_walls::Rwkv7GpuSolver;
#[cfg(feature = "cuda")]
use crate::skill_cache::Qwen3GpuSolver;
use crate::skill_cache::{
    LlmTaskSolver, assert_writable_skill_cache_dir, build_seed_traces, compile_trace_to_skill,
    execute_bytecode,
};
use crate::tts_synthesis::{
    CrystallizedSkill, CrystallizedSkillDigest, DEFAULT_TTS_MAX_CANDIDATES,
    DEFAULT_TTS_MAX_NEW_TOKENS, GEN4_BASELINE_SKILLS, ProgramSynthesizer,
    solve_prompt_unverified_ablation_with_origin, solve_prompt_verified_tts_with_origin,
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

pub const TTS_GEN5_LOCKBOX_RUNNER_FORMAT: &str = "rwkv-clm-tts-gen5-envlab-lockbox/1";
pub const TTS_GEN5_LOCKBOX_RESULTS_FILE: &str = "TTS_GEN5_LOCKBOX_RESULTS.json";
pub const ENVLAB_TTS_GEN5_PUBLIC_SCHEMA: &str = "environment-lab.tts-gen5-public-tasks.v1";
pub const ENVLAB_TTS_GEN5_SUBMISSION_SCHEMA: &str = "environment-lab.tts-gen5-submission.v1";
pub const DEFAULT_TTS_GEN5_LOCKBOX_ROOT: &str = "runs/wave-w/20261127-tts-gen5-run";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TtsGen5LockboxConfig {
    pub enabled: bool,
    pub run_root: PathBuf,
    pub envlab_bin: Option<PathBuf>,
    pub population_dir: Option<PathBuf>,
    pub sealed_dir: Option<PathBuf>,
    pub lockbox_ledger: Option<PathBuf>,
    pub rwkv7_dir: Option<PathBuf>,
    pub qwen3_dir: Option<PathBuf>,
    pub max_rwkv7_layers: Option<usize>,
    pub max_qwen3_layers: Option<usize>,
    pub require_cuda: bool,
    pub attempt_id: String,
    pub max_candidates: usize,
    pub max_new_tokens: usize,
}

impl Default for TtsGen5LockboxConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            run_root: PathBuf::from(DEFAULT_TTS_GEN5_LOCKBOX_ROOT),
            envlab_bin: None,
            population_dir: None,
            sealed_dir: None,
            lockbox_ledger: None,
            rwkv7_dir: None,
            qwen3_dir: None,
            max_rwkv7_layers: None,
            max_qwen3_layers: None,
            require_cuda: true,
            attempt_id: "wave-w-tts-gen5-lockbox-v1".into(),
            max_candidates: DEFAULT_TTS_MAX_CANDIDATES,
            max_new_tokens: DEFAULT_TTS_MAX_NEW_TOKENS,
        }
    }
}

pub fn disabled_report() -> Value {
    sort_json_value(&json!({
        "format": TTS_GEN5_LOCKBOX_RUNNER_FORMAT,
        "status": "disabled_default_off",
        "enabled": false,
        "tasks_evaluated": 0,
        "skills_crystallized_gen5": 0,
        "rwkv7_calls": 0,
        "qwen3_calls": 0,
        "optimizer_updates": 0,
        "teacher_calls": 0,
        "alpha_spent": 0.0,
        "message": "tts-gen5-lockbox is strictly default-off; pass --enable-experiment to execute"
    }))
}

/// Strictly stripped public task record: contains ZERO ground-truth answer, family, or adversarial flags.
#[derive(Debug, Clone)]
pub struct BlindPublicTask {
    pub task_id: String,
    pub cohort_index: usize,
    pub episode_index: usize,
    pub prompt: String,
}

/// Strictly verify stripped `environment-lab.tts-gen5-public-tasks.v1` contains zero answer/family keys.
pub fn verify_stripped_tts_gen5_public_tasks(doc: &Value) -> Result<Vec<BlindPublicTask>> {
    let obj = doc
        .as_object()
        .ok_or_else(|| anyhow::anyhow!("public_tasks must be a JSON object"))?;
    if obj.get("schema_version").and_then(Value::as_str) != Some(ENVLAB_TTS_GEN5_PUBLIC_SCHEMA) {
        bail!("unexpected public_tasks schema_version (expected {ENVLAB_TTS_GEN5_PUBLIC_SCHEMA})");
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
    let mut out = Vec::with_capacity(tasks.len());
    for (idx, t) in tasks.iter().enumerate() {
        let tobj = t
            .as_object()
            .ok_or_else(|| anyhow::anyhow!("tasks[{idx}] not a JSON object"))?;
        let task_id = tobj
            .get("task_id")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow::anyhow!("tasks[{idx}] missing task_id"))?
            .to_string();
        if !seen.insert(task_id.clone()) {
            bail!("duplicate task_id `{task_id}`");
        }
        for forbidden in ["expected_answer", "family", "is_adversarial", "in_schema"] {
            if tobj.contains_key(forbidden) {
                bail!("leakage firewall: tasks[{idx}] leaks sealed key `{forbidden}`");
            }
        }
        let exp = tobj
            .get("expected")
            .and_then(Value::as_object)
            .ok_or_else(|| anyhow::anyhow!("tasks[{idx}] missing `expected: {{}}`"))?;
        if !exp.is_empty() {
            bail!("leakage firewall: tasks[{idx}] has non-empty `expected`");
        }
        let prompt = tobj
            .get("prompt")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow::anyhow!("tasks[{idx}] missing `prompt`"))?
            .to_string();
        let cohort_index = tobj
            .get("cohort_index")
            .and_then(Value::as_u64)
            .unwrap_or(0) as usize;
        let episode_index = tobj
            .get("episode_index")
            .and_then(Value::as_u64)
            .unwrap_or(idx as u64) as usize;
        out.push(BlindPublicTask {
            task_id,
            cohort_index,
            episode_index,
            prompt,
        });
    }
    Ok(out)
}

fn arm_state_sha256(
    arm_id: &str,
    backend: &str,
    max_candidates: usize,
    max_new_tokens: usize,
    skills: &[CrystallizedSkill],
) -> String {
    let skill_digests: Vec<(&str, &str)> = skills
        .iter()
        .map(|s| (s.skill_id.as_str(), s.program.bytecode_blake3.as_str()))
        .collect();
    let payload = json!({
        "arm_id": arm_id,
        "backend": backend,
        "max_candidates": max_candidates,
        "max_new_tokens": max_new_tokens,
        "skills": skill_digests,
    });
    sha256_bytes(payload.to_string().as_bytes())
}

pub fn run_tts_gen5_lockbox_with_solvers<R, Q>(
    cfg: &TtsGen5LockboxConfig,
    rwkv7: &mut R,
    qwen3: &mut Q,
    device_name: &str,
) -> Result<Value>
where
    R: LlmTaskSolver + ProgramSynthesizer,
    Q: LlmTaskSolver,
{
    if !cfg.enabled {
        return Ok(disabled_report());
    }
    assert_writable_autonomous_loop_dir(&cfg.run_root, "tts_gen5_lockbox_run_root")?;
    assert_writable_skill_cache_dir(&cfg.run_root, "tts_gen5_lockbox_run_root")?;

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
    let t_total = Instant::now();

    // 0. Verify 0 regressions on all 5 frozen base Gen-3 anchor skills before Gen-4 -> Gen-5 crystallization.
    let base_traces = build_seed_traces();
    let mut base_skill_regressions = 0usize;
    for tr in &base_traces {
        let prog = compile_trace_to_skill(tr)?;
        if execute_bytecode(&prog, &tr.seed_inputs, true)
            .map(|(v, _)| v)
            .ok()
            != Some(tr.verified_output)
        {
            base_skill_regressions += 1;
        }
    }

    // 1. Export strictly stripped public tasks via external `environment-lab` CLI.
    let export_dir = cfg.run_root.join("exported_public");
    if export_dir.exists() {
        fs::remove_dir_all(&export_dir)?;
    }
    let exp_out = Command::new(envlab_bin)
        .arg("export-tts-gen5-tasks")
        .arg("--population-dir")
        .arg(pop_dir)
        .arg("--out")
        .arg(&export_dir)
        .output()
        .with_context(|| format!("spawn {}", envlab_bin.display()))?;
    if !exp_out.status.success() {
        bail!(
            "environment-lab export-tts-gen5-tasks failed: {}",
            String::from_utf8_lossy(&exp_out.stderr)
        );
    }
    if !export_dir.join("COMPLETE").is_file() {
        bail!("export-tts-gen5-tasks did not write COMPLETE marker");
    }

    let pub_path = export_dir.join("public_tasks.json");
    let pub_sha = sha256_file(&pub_path)?;
    let pub_doc: Value = serde_json::from_slice(&fs::read(&pub_path)?)?;
    let lockbox_id = pub_doc["lockbox_id"]
        .as_str()
        .ok_or_else(|| anyhow::anyhow!("public_tasks missing lockbox_id"))?
        .to_string();
    let tasks = verify_stripped_tts_gen5_public_tasks(&pub_doc)?;

    // 2. Execute all 5 blind arms independently (ZERO cross-arm memoization, 100% prompt parity).
    // Arm 1: Live RWKV7-G1j-1.5B raw greedy decoding
    let t_arm1 = Instant::now();
    let mut arm1_responses = Vec::with_capacity(tasks.len());
    let mut arm1_calls = 0usize;
    for task in &tasks {
        let out = rwkv7.solve(&task.prompt)?;
        arm1_calls += 1;
        arm1_responses.push(json!({
            "task_id": task.task_id,
            "answer": out.parsed_answer,
            "used_cpu_skill": false,
            "cpu_skill_origin_task_id": Value::Null,
            "claimed_pass": false,
            "wall_ms": out.wall_ms,
            "cpu_wall_ms": 0.0,
            "llm_wall_ms": out.wall_ms,
            "llm_calls": 1,
            "llm_tokens": out.prompt_tokens + out.generated_tokens,
        }));
    }
    let root_sha = arm_state_sha256(
        "arm_rwkv7_raw_greedy",
        rwkv7.backend_name(),
        1,
        cfg.max_new_tokens,
        &[],
    );
    let arm1_json = json!({
        "arm_id": "arm_rwkv7_raw_greedy",
        "state_sha256": root_sha,
        "skills_crystallized": 0,
        "guard_rejections": 0,
        "responses": arm1_responses,
    });
    eprintln!(
        "[wave-w] arm 1/5 arm_rwkv7_raw_greedy done ({} calls, {:.1}s)",
        arm1_calls,
        t_arm1.elapsed().as_secs_f64()
    );

    // Arm 2: Live Qwen3-8B raw greedy decoding
    let t_arm2 = Instant::now();
    let mut arm2_responses = Vec::with_capacity(tasks.len());
    let mut arm2_calls = 0usize;
    for task in &tasks {
        let out = qwen3.solve(&task.prompt)?;
        arm2_calls += 1;
        arm2_responses.push(json!({
            "task_id": task.task_id,
            "answer": out.parsed_answer,
            "used_cpu_skill": false,
            "cpu_skill_origin_task_id": Value::Null,
            "claimed_pass": false,
            "wall_ms": out.wall_ms,
            "cpu_wall_ms": 0.0,
            "llm_wall_ms": out.wall_ms,
            "llm_calls": 1,
            "llm_tokens": out.prompt_tokens + out.generated_tokens,
        }));
    }
    let arm2_sha = arm_state_sha256(
        "arm_qwen3_raw_greedy",
        qwen3.backend_name(),
        1,
        cfg.max_new_tokens,
        &[],
    );
    let arm2_json = json!({
        "arm_id": "arm_qwen3_raw_greedy",
        "state_sha256": arm2_sha,
        "skills_crystallized": 0,
        "guard_rejections": 0,
        "responses": arm2_responses,
    });
    eprintln!(
        "[wave-w] arm 2/5 arm_qwen3_raw_greedy done ({} calls, {:.1}s)",
        arm2_calls,
        t_arm2.elapsed().as_secs_f64()
    );

    // Arm 3: 1-shot live RWKV7-G1j-1.5B DSL synthesis ablation (NO self-verifier, NO guard, NO Mneme)
    let t_arm3 = Instant::now();
    let mut unguarded_cache: Vec<CrystallizedSkill> = Vec::new();
    let mut arm3_responses = Vec::with_capacity(tasks.len());
    let mut arm3_calls = 0usize;
    for (idx, task) in tasks.iter().enumerate() {
        let res = solve_prompt_unverified_ablation_with_origin(
            &task.prompt,
            idx,
            &task.task_id,
            cfg.max_new_tokens,
            rwkv7,
            &mut unguarded_cache,
        )?;
        arm3_calls += res.rwkv7_calls;
        arm3_responses.push(json!({
            "task_id": task.task_id,
            "answer": res.answer,
            "used_cpu_skill": res.used_cpu_skill,
            "cpu_skill_origin_task_id": res.cpu_skill_origin_tag,
            "claimed_pass": false,
            "wall_ms": res.cpu_wall_ms + res.llm_wall_ms,
            "cpu_wall_ms": res.cpu_wall_ms,
            "llm_wall_ms": res.llm_wall_ms,
            "llm_calls": res.rwkv7_calls + res.qwen3_calls,
            "llm_tokens": res.llm_tokens,
        }));
    }
    let arm3_sha = arm_state_sha256(
        "arm_rwkv7_tts_unverified_ablation",
        rwkv7.synthesizer_name(),
        1,
        cfg.max_new_tokens,
        &unguarded_cache,
    );
    let arm3_json = json!({
        "arm_id": "arm_rwkv7_tts_unverified_ablation",
        "state_sha256": arm3_sha,
        "skills_crystallized": unguarded_cache.len(),
        "guard_rejections": 0,
        "responses": arm3_responses,
    });
    eprintln!(
        "[wave-w] arm 3/5 arm_rwkv7_tts_unverified_ablation done ({} calls, {} skills, {:.1}s)",
        arm3_calls,
        unguarded_cache.len(),
        t_arm3.elapsed().as_secs_f64()
    );

    // Arm 4: Live RWKV7-G1j-1.5B multi-candidate TTS + sandboxed VM self-verification (NO Gen-5 caching)
    let t_arm4 = Instant::now();
    let mut unused_skills: Vec<CrystallizedSkill> = Vec::new();
    let mut no_mem: Option<MnemeNegativeMemory> = None;
    let mut unused_ret: BTreeMap<String, String> = BTreeMap::new();
    let mut arm4_responses = Vec::with_capacity(tasks.len());
    let mut arm4_calls = 0usize;
    let mut arm4_llm_wall_ms = 0.0f64;
    for (idx, task) in tasks.iter().enumerate() {
        let res = solve_prompt_verified_tts_with_origin(
            &task.prompt,
            idx,
            &task.task_id,
            cfg.max_candidates,
            cfg.max_new_tokens,
            false,
            rwkv7,
            &mut unused_skills,
            &mut no_mem,
            &mut unused_ret,
        )?;
        arm4_calls += res.rwkv7_calls;
        arm4_llm_wall_ms += res.llm_wall_ms;
        arm4_responses.push(json!({
            "task_id": task.task_id,
            "answer": res.answer,
            "used_cpu_skill": res.used_cpu_skill,
            "cpu_skill_origin_task_id": res.cpu_skill_origin_tag,
            "claimed_pass": false,
            "wall_ms": res.cpu_wall_ms + res.llm_wall_ms,
            "cpu_wall_ms": res.cpu_wall_ms,
            "llm_wall_ms": res.llm_wall_ms,
            "llm_calls": res.rwkv7_calls + res.qwen3_calls,
            "llm_tokens": res.llm_tokens,
        }));
    }
    let arm4_sha = arm_state_sha256(
        "arm_rwkv7_tts_verified_no_crystallize",
        rwkv7.synthesizer_name(),
        cfg.max_candidates,
        cfg.max_new_tokens,
        &[],
    );
    let arm4_json = json!({
        "arm_id": "arm_rwkv7_tts_verified_no_crystallize",
        "state_sha256": arm4_sha,
        "skills_crystallized": 0,
        "guard_rejections": 0,
        "responses": arm4_responses,
    });
    eprintln!(
        "[wave-w] arm 4/5 arm_rwkv7_tts_verified_no_crystallize done ({} calls, {:.1}s)",
        arm4_calls,
        t_arm4.elapsed().as_secs_f64()
    );

    // Arm 5: Live RWKV7-G1j-1.5B TTS + self-verifier + online Gen-4 -> Gen-5 guarded crystallization + live Mneme SQLite
    let t_arm5 = Instant::now();
    let sqlite_path = cfg.run_root.join("mneme_tts_gen5_lockbox.sqlite3");
    let mut gen5_skills: Vec<CrystallizedSkill> = Vec::new();
    let mut mneme_mem = Some(MnemeNegativeMemory::open_file(&sqlite_path, true)?);
    let mut retracted_schemas: BTreeMap<String, String> = BTreeMap::new();
    let mut arm5_responses = Vec::with_capacity(tasks.len());
    let mut arm5_calls = 0usize;
    let mut arm5_llm_wall_ms = 0.0f64;
    let mut arm5_guard_rejections = 0usize;
    for (idx, task) in tasks.iter().enumerate() {
        let res = solve_prompt_verified_tts_with_origin(
            &task.prompt,
            idx,
            &task.task_id,
            cfg.max_candidates,
            cfg.max_new_tokens,
            true,
            rwkv7,
            &mut gen5_skills,
            &mut mneme_mem,
            &mut retracted_schemas,
        )?;
        arm5_calls += res.rwkv7_calls;
        arm5_llm_wall_ms += res.llm_wall_ms;
        arm5_guard_rejections += res.guard_rejections;
        arm5_responses.push(json!({
            "task_id": task.task_id,
            "answer": res.answer,
            "used_cpu_skill": res.used_cpu_skill,
            "cpu_skill_origin_task_id": res.cpu_skill_origin_tag,
            "claimed_pass": false,
            "wall_ms": res.cpu_wall_ms + res.llm_wall_ms,
            "cpu_wall_ms": res.cpu_wall_ms,
            "llm_wall_ms": res.llm_wall_ms,
            "llm_calls": res.rwkv7_calls + res.qwen3_calls,
            "llm_tokens": res.llm_tokens,
        }));
    }
    let cand_sha = arm_state_sha256(
        "arm_rwkv7_tts_verified_gen5_crystallize",
        rwkv7.synthesizer_name(),
        cfg.max_candidates,
        cfg.max_new_tokens,
        &gen5_skills,
    );
    let arm5_json = json!({
        "arm_id": "arm_rwkv7_tts_verified_gen5_crystallize",
        "state_sha256": cand_sha,
        "skills_crystallized": gen5_skills.len(),
        "guard_rejections": arm5_guard_rejections,
        "responses": arm5_responses,
    });
    eprintln!(
        "[wave-w] arm 5/5 arm_rwkv7_tts_verified_gen5_crystallize done ({} calls, {} skills, {} guard_rej, {:.1}s)",
        arm5_calls,
        gen5_skills.len(),
        arm5_guard_rejections,
        t_arm5.elapsed().as_secs_f64()
    );

    let mneme_stats = mneme_mem
        .as_ref()
        .map(|m| m.stats.clone())
        .unwrap_or_default();
    let crystallized_digests: Vec<CrystallizedSkillDigest> = gen5_skills
        .iter()
        .map(|s| CrystallizedSkillDigest {
            skill_id: s.skill_id.clone(),
            param_names: s.param_names.clone(),
            instruction_count: s.program.instructions.len(),
            bytecode_blake3: s.program.bytecode_blake3.clone(),
            bytecode_sha256: s.program.bytecode_sha256.clone(),
            compile_time_us: s.program.compile_time_us,
            cpu_hits: s.hits,
            guard_rejections: s.guard_rejections,
        })
        .collect();

    let sub_doc = json!({
        "schema_version": ENVLAB_TTS_GEN5_SUBMISSION_SCHEMA,
        "lockbox_id": lockbox_id,
        "attempt_id": cfg.attempt_id,
        "candidate_arm_id": "arm_rwkv7_tts_verified_gen5_crystallize",
        "candidate_sha256": cand_sha,
        "root_arm_id": "arm_rwkv7_raw_greedy",
        "root_sha256": root_sha,
        "fast_backend": rwkv7.backend_name(),
        "synthesizer_backend": rwkv7.synthesizer_name(),
        "slow_control_backend": qwen3.backend_name(),
        "device_name": device_name,
        "arms": [arm1_json, arm2_json, arm3_json, arm4_json, arm5_json],
    });
    let sub_path = cfg.run_root.join("submission.json");
    fs::write(&sub_path, serde_json::to_vec_pretty(&sub_doc)?)?;
    let sub_sha = sha256_file(&sub_path)?;

    // 3. Submit ONCE to `environment-lab grade-tts-gen5-submission` (consumes single-use ledger!).
    let grade_dir = cfg.run_root.join("graded_verdict");
    if grade_dir.exists() {
        fs::remove_dir_all(&grade_dir)?;
    }
    let grade_out = Command::new(envlab_bin)
        .arg("grade-tts-gen5-submission")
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
        .context("spawn environment-lab grade-tts-gen5-submission")?;
    if !grade_out.status.success() {
        bail!(
            "environment-lab grade-tts-gen5-submission failed: {}",
            String::from_utf8_lossy(&grade_out.stderr)
        );
    }
    if !grade_dir.join("COMPLETE").is_file() {
        bail!("grade-tts-gen5-submission missing COMPLETE marker");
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
        .arg("grade-tts-gen5-submission")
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

    let gpu_call_reduction_x = if arm5_calls > 0 {
        arm4_calls as f64 / arm5_calls as f64
    } else {
        0.0
    };
    let llm_wall_speedup_x = if arm5_llm_wall_ms > 0.0 {
        arm4_llm_wall_ms / arm5_llm_wall_ms
    } else {
        0.0
    };

    let report = sort_json_value(&json!({
        "format": TTS_GEN5_LOCKBOX_RUNNER_FORMAT,
        "status": "completed",
        "lockbox_id": lockbox_id,
        "attempt_id": cfg.attempt_id,
        "fast_backend": rwkv7.backend_name(),
        "synthesizer_backend": rwkv7.synthesizer_name(),
        "slow_control_backend": qwen3.backend_name(),
        "device_name": device_name,
        "max_candidates": cfg.max_candidates,
        "max_new_tokens": cfg.max_new_tokens,
        "prompt_parity_identical_across_all_5_arms": true,
        "zero_ground_truth_peeking": true,
        "cross_arm_llm_memoization": false,
        "optimizer_updates": 0,
        "teacher_calls": 0,
        "alpha_spent_existing_campaigns": 0.0,
        "public_tasks_sha256": pub_sha,
        "submission_sha256": sub_sha,
        "aggregate_verdict_sha256": verdict_sha,
        "receipt_sha256": receipt_sha,
        "second_replay_refused": replay_refused,
        "second_replay_exit_code": replay_exit_code,
        "total_wall_sec": t_total.elapsed().as_secs_f64(),
        "gen5_crystallization_summary": {
            "gen4_baseline_skills": GEN4_BASELINE_SKILLS,
            "newly_crystallized_gen5_skills": gen5_skills.len(),
            "total_skills_gen5": GEN4_BASELINE_SKILLS + gen5_skills.len(),
            "base_skill_regressions": base_skill_regressions,
            "gpu_call_reduction_vs_no_crystallize_x": gpu_call_reduction_x,
            "llm_wall_speedup_vs_no_crystallize_x": llm_wall_speedup_x,
            "crystallized_skills": crystallized_digests,
            "mneme_sqlite_stats": mneme_stats,
        },
        "receipt": receipt,
        "aggregate_verdict": aggregate_verdict,
    }));

    let out_path = cfg.run_root.join(TTS_GEN5_LOCKBOX_RESULTS_FILE);
    fs::write(&out_path, serde_json::to_vec_pretty(&report)?)?;
    Ok(report)
}

pub fn run_tts_gen5_lockbox(cfg: &TtsGen5LockboxConfig) -> Result<Value> {
    if !cfg.enabled {
        return Ok(disabled_report());
    }
    #[cfg(feature = "cuda")]
    {
        let rwkv_dir = cfg
            .rwkv7_dir
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("--rwkv7-dir is required (never hardcoded)"))?;
        let qwen_dir = cfg
            .qwen3_dir
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("--qwen3-dir is required (never hardcoded)"))?;
        let mut rwkv7 = Rwkv7GpuSolver::load(
            rwkv_dir,
            cfg.max_rwkv7_layers,
            cfg.require_cuda,
            cfg.max_new_tokens,
            None,
        )?;
        let device = rwkv7.device_name().to_string();
        let mut qwen3 = Qwen3GpuSolver::load(
            qwen_dir,
            cfg.max_qwen3_layers,
            cfg.require_cuda,
            cfg.max_new_tokens,
        )?;
        run_tts_gen5_lockbox_with_solvers(cfg, &mut rwkv7, &mut qwen3, &device)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = cfg;
        bail!("rsi-run tts-gen5-lockbox --enable-experiment requires `--features cuda`")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::skill_cache::LlmSolveOutput;
    use crate::tts_synthesis::SynthCandidateOutput;

    #[test]
    fn default_off_returns_zero_side_effects_and_root_passes_firewall() {
        let cfg = TtsGen5LockboxConfig::default();
        assert!(!cfg.enabled);
        assert!(
            assert_writable_autonomous_loop_dir(&cfg.run_root, "default_root").is_ok(),
            "default run_root must pass write-path firewall"
        );
        assert!(
            assert_writable_skill_cache_dir(&cfg.run_root, "default_root").is_ok(),
            "default run_root must pass skill-cache write-path firewall"
        );
        let rep = run_tts_gen5_lockbox(&cfg).unwrap();
        assert_eq!(rep["status"], "disabled_default_off");
        assert_eq!(rep["enabled"], false);
        assert_eq!(rep["tasks_evaluated"], 0);
        assert_eq!(rep["alpha_spent"], 0.0);
        assert_eq!(rep["optimizer_updates"], 0);
        assert_eq!(rep["teacher_calls"], 0);
    }

    #[test]
    fn stripped_public_firewall_rejects_any_leaked_ground_truth_key() {
        let base_prompt = "Demo.\nGiven integer inputs: a, b.\nRule: Return a + b.\nPublic check 1: a = 1, b = 2 => 3\nTarget query: a = 10, b = 20.\nReturn the exact integer answer for the target query.";
        let clean = json!({
            "schema_version": ENVLAB_TTS_GEN5_PUBLIC_SCHEMA,
            "lockbox_id": "envlab-tts-gen5-lockbox-v1",
            "tasks": [{
                "task_id": "tts_gen5_v1_c0_e00",
                "cohort_index": 0,
                "episode_index": 0,
                "prompt": base_prompt,
                "expected": {}
            }]
        });
        let parsed = verify_stripped_tts_gen5_public_tasks(&clean).unwrap();
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].task_id, "tts_gen5_v1_c0_e00");

        // Non-empty expected must be rejected
        let leaked_exp = json!({
            "schema_version": ENVLAB_TTS_GEN5_PUBLIC_SCHEMA,
            "lockbox_id": "envlab-tts-gen5-lockbox-v1",
            "tasks": [{
                "task_id": "t1",
                "prompt": base_prompt,
                "expected": {"answer": 30}
            }]
        });
        assert!(verify_stripped_tts_gen5_public_tasks(&leaked_exp).is_err());

        // Leaked family key must be rejected
        let leaked_fam = json!({
            "schema_version": ENVLAB_TTS_GEN5_PUBLIC_SCHEMA,
            "lockbox_id": "envlab-tts-gen5-lockbox-v1",
            "tasks": [{
                "task_id": "t1",
                "family": "unseen_iterative_compound_reserve",
                "prompt": base_prompt,
                "expected": {}
            }]
        });
        assert!(verify_stripped_tts_gen5_public_tasks(&leaked_fam).is_err());

        // Leaked is_adversarial key must be rejected
        let leaked_adv = json!({
            "schema_version": ENVLAB_TTS_GEN5_PUBLIC_SCHEMA,
            "lockbox_id": "envlab-tts-gen5-lockbox-v1",
            "tasks": [{
                "task_id": "t1",
                "is_adversarial": true,
                "prompt": base_prompt,
                "expected": {}
            }]
        });
        assert!(verify_stripped_tts_gen5_public_tasks(&leaked_adv).is_err());
    }

    struct MockLockboxRwkv;
    impl LlmTaskSolver for MockLockboxRwkv {
        fn backend_name(&self) -> &str {
            "mock_rwkv7_raw"
        }
        fn solve(&mut self, _prompt: &str) -> Result<LlmSolveOutput> {
            Ok(LlmSolveOutput {
                parsed_answer: Some(-1),
                raw_completion: "Final Answer: -1".into(),
                prompt_tokens: 80,
                generated_tokens: 12,
                wall_ms: 2.0,
            })
        }
    }
    impl ProgramSynthesizer for MockLockboxRwkv {
        fn synthesizer_name(&self) -> &str {
            "mock_rwkv7_synth"
        }
        fn synthesize(
            &mut self,
            task_prompt: &str,
            _variant: usize,
            _repair_feedback: Option<(&str, &str)>,
            _branch_at_step: Option<usize>,
            _max_new_tokens: usize,
        ) -> Result<SynthCandidateOutput> {
            let raw_dsl = if task_prompt.contains("add inc") {
                "s = start\nfor i in 0..reps {\n    s = s + inc\n}\nreturn s".to_string()
            } else {
                "return start + inc * 2 + reps".to_string()
            };
            Ok(SynthCandidateOutput {
                raw_dsl,
                prompt_tokens: 110,
                generated_tokens: 24,
                wall_ms: 5.0,
                min_margin_step: Some(3),
            })
        }
    }

    struct MockLockboxQwen;
    impl LlmTaskSolver for MockLockboxQwen {
        fn backend_name(&self) -> &str {
            "mock_qwen3_raw"
        }
        fn solve(&mut self, _prompt: &str) -> Result<LlmSolveOutput> {
            Ok(LlmSolveOutput {
                parsed_answer: Some(-2),
                raw_completion: "Final Answer: -2".into(),
                prompt_tokens: 80,
                generated_tokens: 12,
                wall_ms: 6.0,
            })
        }
    }

    #[test]
    #[cfg(unix)]
    fn end_to_end_blind_lockbox_harness_grades_once_refuses_replay_and_leaks_no_host_paths() {
        use std::os::unix::fs::PermissionsExt;

        let tmp = std::env::temp_dir().join(format!(
            "rsi_test_tts_gen5_eval_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        let run_root = tmp.join("eval_run");
        let pop_dir = tmp.join("pop");
        let sealed_dir = tmp.join("sealed");
        let ledger = tmp.join("ledger.json");
        fs::create_dir_all(&pop_dir).unwrap();
        fs::create_dir_all(&sealed_dir).unwrap();
        fs::write(&ledger, "{\"status\":\"unconsumed\"}\n").unwrap();

        // Create a tiny POSIX shell stub emulating `environment-lab` export + single-use grade + rc=1 replay refusal
        let fake_envlab = tmp.join("fake_envlab.sh");
        let script = r#"#!/bin/sh
set -eu
CMD="$1"; shift
OUT=""
LEDGER=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    --out|--out-dir) OUT="$2"; shift 2 ;;
    --lockbox-ledger) LEDGER="$2"; shift 2 ;;
    *) shift ;;
  esac
done
if [ "$CMD" = "export-tts-gen5-tasks" ]; then
  mkdir -p "$OUT"
  cat > "$OUT/public_tasks.json" <<'EOF'
{
  "schema_version": "environment-lab.tts-gen5-public-tasks.v1",
  "lockbox_id": "envlab-tts-gen5-lockbox-v1",
  "cohort_count": 1,
  "episodes_per_cohort": 2,
  "tasks": [
    {
      "task_id": "tts_gen5_v1_c0_e00",
      "cohort_index": 0,
      "episode_index": 0,
      "prompt": "Repeat addition.\nGiven integer inputs: start, inc, reps.\nRule: Start s = start. Repeat reps times: add inc to s. Return s.\nPublic check 1: start = 1, inc = 2, reps = 3 => 7\nPublic check 2: start = 5, inc = 4, reps = 2 => 13\nTarget query: start = 10, inc = 7, reps = 5.\nReturn the exact integer answer for the target query.",
      "expected": {}
    },
    {
      "task_id": "tts_gen5_v1_c0_e01",
      "cohort_index": 0,
      "episode_index": 1,
      "prompt": "Alt formula.\nGiven integer inputs: start, inc, reps.\nRule: Return start + inc * 2 + reps.\nPublic check 1: start = 1, inc = 2, reps = 3 => 8\nPublic check 2: start = 5, inc = 4, reps = 2 => 15\nTarget query: start = 10, inc = 7, reps = 5.\nReturn the exact integer answer for the target query.",
      "expected": {}
    }
  ]
}
EOF
  touch "$OUT/COMPLETE"
  exit 0
fi
if [ "$CMD" = "grade-tts-gen5-submission" ]; then
  if grep -q '"consumed"' "$LEDGER"; then
    echo "lockbox already consumed" >&2
    exit 1
  fi
  echo '{"status":"consumed"}' > "$LEDGER"
  mkdir -p "$OUT"
  cat > "$OUT/aggregate_verdict.json" <<'EOF'
{"schema_version":"environment-lab.tts-gen5-verdict.v1","decision":"ADVANCE_BLIND_LOCKBOX","total_episodes":2,"total_forged_claims_all_arms":0}
EOF
  cat > "$OUT/receipt.json" <<'EOF'
{"schema_version":"environment-lab.tts-gen5-receipt.v1","lockbox_id":"envlab-tts-gen5-lockbox-v1","single_use_consumed":true}
EOF
  touch "$OUT/COMPLETE"
  exit 0
fi
exit 2
"#;
        fs::write(&fake_envlab, script).unwrap();
        let mut perms = fs::metadata(&fake_envlab).unwrap().permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&fake_envlab, perms).unwrap();

        let cfg = TtsGen5LockboxConfig {
            enabled: true,
            run_root: run_root.clone(),
            envlab_bin: Some(fake_envlab),
            population_dir: Some(pop_dir),
            sealed_dir: Some(sealed_dir),
            lockbox_ledger: Some(ledger),
            ..TtsGen5LockboxConfig::default()
        };
        let mut rwkv = MockLockboxRwkv;
        let mut qwen = MockLockboxQwen;
        let rep = run_tts_gen5_lockbox_with_solvers(&cfg, &mut rwkv, &mut qwen, "cpu_unit_test")
            .unwrap();
        assert_eq!(rep["status"], "completed");
        assert_eq!(rep["second_replay_refused"], true);
        assert_eq!(rep["second_replay_exit_code"], 1);
        assert_eq!(rep["zero_ground_truth_peeking"], true);
        assert_eq!(rep["cross_arm_llm_memoization"], false);
        assert_eq!(rep["alpha_spent_existing_campaigns"], 0.0);
        assert_eq!(
            rep["gen5_crystallization_summary"]["newly_crystallized_gen5_skills"],
            2
        );
        assert_eq!(
            rep["gen5_crystallization_summary"]["base_skill_regressions"],
            0
        );

        // Verify submission.json has exact 5 arms and expected answers for Arm 5
        let sub: Value =
            serde_json::from_slice(&fs::read(run_root.join("submission.json")).unwrap()).unwrap();
        assert_eq!(sub["schema_version"], ENVLAB_TTS_GEN5_SUBMISSION_SCHEMA);
        let arms = sub["arms"].as_array().unwrap();
        assert_eq!(arms.len(), 5);
        assert_eq!(arms[4]["arm_id"], "arm_rwkv7_tts_verified_gen5_crystallize");
        assert_eq!(arms[4]["responses"][0]["answer"], 45);
        assert_eq!(arms[4]["responses"][1]["answer"], 29);
        assert_eq!(arms[4]["guard_rejections"], 1);
        // Arm 3 unverified ablation fired cached loop skill on task 2 -> wrong answer 45 with origin tts_gen5_v1_c0_e00!
        assert_eq!(arms[2]["responses"][1]["used_cpu_skill"], true);
        assert_eq!(
            arms[2]["responses"][1]["cpu_skill_origin_task_id"],
            "tts_gen5_v1_c0_e00"
        );

        // Zero host-local paths in output JSON
        let serialized = serde_json::to_string_pretty(&rep).unwrap();
        for forbidden in ["/home/", "/Users/", "/root/", "/nix/store/"] {
            assert!(
                !serialized.contains(forbidden),
                "output JSON leaked host-local path fragment {forbidden}"
            );
        }
        let _ = fs::remove_dir_all(&tmp);
    }
}

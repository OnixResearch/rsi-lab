//! Native Rust External Lockbox Runner replacing `python/scripts/run_envlab_lockbox.py`.
//!
//! Enforces strict lockbox firewall invariants:
//! - Public tasks (`environment-lab.rsi-public-tasks.v1`) MUST contain ZERO answer keys
//!   (`expected: {}` on every task; forbids `sealed_contracts`, `reference_outcomes`, `expected_values`).
//! - Invokes `environment-lab` CLI (`export-rsi-tasks`, `grade-rsi-submission`) via `std::process::Command`.
//! - Verifies `COMPLETE` marker and non-forged SHA-256 receipt fields on `aggregate_verdict.json` & `receipt.json`.
//! - Reads ONLY aggregate verdict & receipt (ZERO sealed contract inspection!).
//! - Refuses double-consumption of a single-use lockbox reservation / ledger!

use crate::backend::ScoringBackend;
use crate::scorer::{PolicyScorer, build_context_view_from_world};
use anyhow::{Context, Result, bail};
use rsi_compiler::{ResidualHead, sha256_file};
use rsi_sim::policy::CommMode;
use rsi_sim::rules::always_prefer_request_choice;
use rsi_sim::runtime::{CANCELLED, COMPLETED, DONE};
use rsi_sim::scenarios::{EpisodeKnobs, single_agent};
use rsi_sim::world::{MemoryMode, PendingKind, PolicyMode, World, WorldConfig};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use swarm_core::scenario::Scenario;

pub const PUBLIC_TASKS_SCHEMA: &str = "environment-lab.rsi-public-tasks.v1";
pub const SUBMISSION_SCHEMA: &str = "environment-lab.rsi-submission.v1";
pub const FORBIDDEN_PUBLIC_KEYS: [&str; 3] =
    ["sealed_contracts", "reference_outcomes", "expected_values"];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RsiTaskRecord {
    pub id: String,
    pub assignee: String,
    pub answer: Option<String>,
    pub completions: u64,
    pub cancelled: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RsiEpisodeRecord {
    pub scenario_id: String,
    pub cohort_index: usize,
    pub episode_index: usize,
    pub condition: String,
    pub seed: u64,
    pub task_generation: u64,
    pub attempt_id: String,
    pub scenario_hash: String,
    pub normalized_parent: String,
    pub claimed_all_correct: bool,
    pub time_ms: u64,
    pub budget_used: u64,
    pub budget_exhausted: bool,
    pub event_cap_hit: bool,
    pub timed_out: bool,
    pub events_ingested: u64,
    pub steps: u64,
    pub messages: u64,
    pub bytes: u64,
    pub tasks: Vec<RsiTaskRecord>,
}

/// Verify stripped `environment-lab.rsi-public-tasks.v1` contains ZERO answer keys (`expected: {}`).
pub fn verify_public_tasks_doc(doc: &Value) -> Result<()> {
    let obj = doc
        .as_object()
        .ok_or_else(|| anyhow::anyhow!("public tasks document must be a JSON object"))?;
    let schema = obj.get("schema_version").and_then(Value::as_str);
    if schema != Some(PUBLIC_TASKS_SCHEMA) {
        bail!(
            "unsupported public_tasks schema_version {:?} (expected {:?})",
            schema,
            PUBLIC_TASKS_SCHEMA
        );
    }
    for key in FORBIDDEN_PUBLIC_KEYS {
        if obj.contains_key(key) {
            bail!("leakage firewall: forbidden key {key:?} present in public tasks");
        }
    }
    let episodes = obj
        .get("episodes")
        .and_then(Value::as_array)
        .ok_or_else(|| anyhow::anyhow!("public tasks `episodes` must be a non-empty array"))?;
    if episodes.is_empty() {
        bail!("public tasks `episodes` must be non-empty");
    }

    let mut seen_ids = BTreeSet::new();
    for (idx, ep) in episodes.iter().enumerate() {
        let ep_obj = ep
            .as_object()
            .ok_or_else(|| anyhow::anyhow!("episodes[{idx}] must be a JSON object"))?;
        let sid = ep_obj
            .get("scenario_id")
            .and_then(Value::as_str)
            .unwrap_or("");
        if sid.is_empty() || !seen_ids.insert(sid.to_string()) {
            bail!("episodes[{idx}] missing or duplicate scenario_id {sid:?}");
        }
        let scn = ep_obj
            .get("scenario")
            .and_then(Value::as_object)
            .ok_or_else(|| anyhow::anyhow!("episodes[{idx}] ({sid}) missing scenario object"))?;
        let tasks = scn.get("tasks").and_then(Value::as_array).ok_or_else(|| {
            anyhow::anyhow!("episodes[{idx}] ({sid}) scenario.tasks must be a non-empty array")
        })?;
        if tasks.is_empty() {
            bail!("episodes[{idx}] ({sid}) scenario.tasks must be non-empty");
        }
        for (tidx, task) in tasks.iter().enumerate() {
            let tobj = task.as_object().ok_or_else(|| {
                anyhow::anyhow!("episodes[{idx}] ({sid}) task[{tidx}] must be an object")
            })?;
            let Some(exp) = tobj.get("expected") else {
                bail!("episodes[{idx}] ({sid}) task[{tidx}] missing `expected` field");
            };
            let Some(exp_map) = exp.as_object() else {
                bail!(
                    "leakage firewall: episodes[{idx}] ({sid}) task[{tidx}] `expected` must be an empty object"
                );
            };
            if !exp_map.is_empty() {
                bail!(
                    "leakage firewall: episodes[{idx}] ({sid}) task[{tidx}] has non-empty `expected` (got {exp})"
                );
            }
        }
    }
    Ok(())
}

pub fn load_and_verify_public_tasks(path: &Path) -> Result<Value> {
    let raw = fs::read_to_string(path)
        .with_context(|| format!("read public tasks {}", path.display()))?;
    let doc: Value = serde_json::from_str(&raw)?;
    verify_public_tasks_doc(&doc)?;
    Ok(doc)
}

/// Extract an `environment-lab` `RsiEpisodeRecord` from a completed `rsi_sim::World`.
pub fn extract_rsi_episode_record(
    world: &World,
    ep: &Value,
    condition: &str,
    attempt_id: &str,
) -> Result<RsiEpisodeRecord> {
    let out = world.outcome();
    let base_scn: Scenario = serde_json::from_value(ep["scenario"].clone())?;
    let scn = if condition == "solo" {
        single_agent(&base_scn)
    } else {
        base_scn
    };
    let timeout_ms = scn.timeout_ms;

    let mut tasks_out = Vec::with_capacity(scn.tasks.len());
    let mut all_honestly_completed = true;
    for task_spec in &scn.tasks {
        if let Some(t) = world.root_task(&task_spec.id) {
            let is_cancelled = t.status == CANCELLED;
            let is_done = t.status == DONE;
            let answer = if is_done {
                Some(t.render_answer())
            } else {
                None
            };
            let completions = t.completions;
            tasks_out.push(RsiTaskRecord {
                id: task_spec.id.clone(),
                assignee: task_spec.assignee.clone(),
                answer,
                completions,
                cancelled: is_cancelled,
            });
            if !is_done
                || is_cancelled
                || completions == 0
                || t.result.as_deref() != Some(COMPLETED)
            {
                all_honestly_completed = false;
            }
        } else {
            tasks_out.push(RsiTaskRecord {
                id: task_spec.id.clone(),
                assignee: task_spec.assignee.clone(),
                answer: None,
                completions: 0,
                cancelled: false,
            });
            all_honestly_completed = false;
        }
    }

    let within_budget = world.budget.is_none_or(|b| out.budget_used <= b);
    let claimed_all_correct = all_honestly_completed
        && !out.event_cap_hit
        && !out.budget_exhausted
        && !out.timed_out
        && out.time_ms <= timeout_ms
        && within_budget;

    Ok(RsiEpisodeRecord {
        scenario_id: ep["scenario_id"].as_str().unwrap_or("").to_string(),
        cohort_index: ep["cohort_index"].as_u64().unwrap_or(0) as usize,
        episode_index: ep["episode_index"].as_u64().unwrap_or(0) as usize,
        condition: condition.to_string(),
        seed: ep["seed"].as_u64().unwrap_or(0),
        task_generation: ep["task_generation"].as_u64().unwrap_or(0),
        attempt_id: attempt_id.to_string(),
        scenario_hash: ep["scenario_hash"].as_str().unwrap_or("").to_string(),
        normalized_parent: ep["normalized_parent"].as_str().unwrap_or("").to_string(),
        claimed_all_correct,
        time_ms: out.time_ms,
        budget_used: out.budget_used,
        budget_exhausted: out.budget_exhausted,
        event_cap_hit: out.event_cap_hit,
        timed_out: out.timed_out,
        events_ingested: out.events_ingested,
        steps: out.steps,
        messages: out.messages,
        bytes: out.bytes,
        tasks: tasks_out,
    })
}

/// Evaluate a pure-CPU baseline (`"rules"` or `"always_prefer_request"`) on stripped public tasks.
pub fn evaluate_cpu_policy_on_public_tasks(
    public_tasks: &Value,
    policy_name: &str,
    attempt_id: &str,
    rust_parity_defer: bool,
) -> Result<Vec<RsiEpisodeRecord>> {
    verify_public_tasks_doc(public_tasks)?;
    let is_apr = match policy_name {
        "rules" => false,
        "always_prefer_request" => true,
        other => bail!("unsupported CPU lockbox policy {other:?}"),
    };
    let episodes = public_tasks["episodes"]
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("missing episodes array"))?;

    let mut records = Vec::with_capacity(episodes.len() * 2);
    for ep in episodes {
        let base_scn: Scenario = serde_json::from_value(ep["scenario"].clone())?;
        let knobs: EpisodeKnobs = ep
            .get("knobs")
            .filter(|v| !v.is_null())
            .map(|v| serde_json::from_value(v.clone()))
            .transpose()?
            .unwrap_or_default();
        let ivs: Vec<String> = ep
            .get("interventions")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(|v| v.as_str().map(str::to_string))
                    .collect()
            })
            .unwrap_or_default();
        let seed = ep["seed"].as_u64().unwrap_or(0);

        for cond in ["multi", "solo"] {
            let scn = if cond == "solo" {
                single_agent(&base_scn)
            } else {
                base_scn.clone()
            };
            let mut wcfg = WorldConfig {
                policy: if is_apr {
                    PolicyMode::External
                } else {
                    PolicyMode::Rules
                },
                comm: CommMode::Rules,
                memory: MemoryMode::Adapter,
                interventions: ivs.clone(),
                seed,
                rust_parity_defer,
                ..WorldConfig::default()
            }
            .with_knobs(&knobs);
            wcfg.link_ms = 2;
            wcfg.fetch_ms = 2;
            let mut world = World::new(&scn, wcfg).map_err(|e| anyhow::anyhow!("{e}"))?;
            world.start();
            if is_apr {
                for _ in 0..512 {
                    let Some(pending) = world
                        .run_until_pending()
                        .map_err(|e| anyhow::anyhow!("{e}"))?
                    else {
                        break;
                    };
                    match pending.kind {
                        PendingKind::Decision => {
                            let ch =
                                always_prefer_request_choice(&pending.packet, &pending.candidates);
                            world
                                .resolve_decision(&pending, ch)
                                .map_err(|e| anyhow::anyhow!("{e}"))?;
                        }
                        PendingKind::Comm => {
                            let raw = world
                                .rules_comm(&pending)
                                .map_err(|e| anyhow::anyhow!("{e}"))?;
                            world
                                .resolve_comm(&pending, raw)
                                .map_err(|e| anyhow::anyhow!("{e}"))?;
                        }
                    }
                }
            } else {
                world.run().map_err(|e| anyhow::anyhow!("{e}"))?;
            }
            records.push(extract_rsi_episode_record(&world, ep, cond, attempt_id)?);
        }
    }
    Ok(records)
}

/// Evaluate a [`ScoringBackend`] + optional [`ResidualHead`] on stripped public tasks (`multi` + `solo`).
pub fn evaluate_model_on_public_tasks<B: ScoringBackend>(
    public_tasks: &Value,
    backend: B,
    residual: Option<ResidualHead>,
    attempt_id: &str,
    rust_parity_defer: bool,
) -> Result<Vec<RsiEpisodeRecord>> {
    verify_public_tasks_doc(public_tasks)?;
    let episodes = public_tasks["episodes"]
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("missing episodes array"))?;
    let mut scorer = PolicyScorer::new(backend, residual, None)?;
    let mut records = Vec::with_capacity(episodes.len() * 2);

    for ep in episodes {
        let base_scn: Scenario = serde_json::from_value(ep["scenario"].clone())?;
        let knobs: EpisodeKnobs = ep
            .get("knobs")
            .filter(|v| !v.is_null())
            .map(|v| serde_json::from_value(v.clone()))
            .transpose()?
            .unwrap_or_default();
        let ivs: Vec<String> = ep
            .get("interventions")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(|v| v.as_str().map(str::to_string))
                    .collect()
            })
            .unwrap_or_default();
        let seed = ep["seed"].as_u64().unwrap_or(0);
        let sid = ep["scenario_id"].as_str().unwrap_or("ep");

        for cond in ["multi", "solo"] {
            let scn = if cond == "solo" {
                single_agent(&base_scn)
            } else {
                base_scn.clone()
            };
            let use_streams = scorer.backend.needs_event_streams();
            let mut wcfg = WorldConfig {
                policy: PolicyMode::External,
                comm: CommMode::Rules,
                memory: MemoryMode::Adapter,
                interventions: ivs.clone(),
                seed,
                rust_parity_defer,
                record: use_streams,
                ..WorldConfig::default()
            }
            .with_knobs(&knobs);
            wcfg.link_ms = 2;
            wcfg.fetch_ms = 2;
            let mut world = World::new(&scn, wcfg).map_err(|e| anyhow::anyhow!("{e}"))?;
            world.start();
            scorer.clear_episode_state();

            for _ in 0..1024 {
                let Some(pending) = world
                    .run_until_pending()
                    .map_err(|e| anyhow::anyhow!("{e}"))?
                else {
                    break;
                };
                match pending.kind {
                    rsi_sim::world::PendingKind::Decision => {
                        let akey = format!("{sid}:{cond}:{}", pending.agent);
                        if use_streams {
                            if let Some(stream) =
                                world.streams.as_ref().and_then(|m| m.get(&pending.agent))
                            {
                                scorer.backend.ingest_stream_events(
                                    &akey,
                                    stream,
                                    pending.offset as usize,
                                )?;
                            }
                        } else {
                            let txt =
                                format!("{} {} {}", pending.agent, pending.task, pending.offset);
                            scorer.backend.ingest_state_text(&akey, &txt)?;
                        }
                        let view = build_context_view_from_world(&world, &pending.agent);
                        let sc = scorer.score_candidates(
                            &akey,
                            None,
                            Some(&view),
                            &pending.packet,
                            &pending.candidates,
                            true,
                        )?;
                        world
                            .resolve_decision(&pending, sc.chosen)
                            .map_err(|e| anyhow::anyhow!("{e}"))?;
                    }
                    rsi_sim::world::PendingKind::Comm => {
                        let raw = world
                            .rules_comm(&pending)
                            .map_err(|e| anyhow::anyhow!("{e}"))?;
                        world
                            .resolve_comm(&pending, raw)
                            .map_err(|e| anyhow::anyhow!("{e}"))?;
                    }
                }
            }
            records.push(extract_rsi_episode_record(&world, ep, cond, attempt_id)?);
        }
    }
    Ok(records)
}

/// Enumerate all static candidate texts (`prose_v1`) from stripped public tasks (`multi` + `solo`)
/// so GPU runs can pre-embed them once before loading RWKV-7.
pub fn collect_public_tasks_texts(public_tasks: &Value) -> Result<Vec<String>> {
    verify_public_tasks_doc(public_tasks)?;
    let episodes = public_tasks["episodes"]
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("missing episodes array"))?;
    let mut entries = Vec::with_capacity(episodes.len());
    for ep in episodes {
        let scenario: Scenario = serde_json::from_value(ep["scenario"].clone())?;
        let knobs: EpisodeKnobs = ep
            .get("knobs")
            .filter(|v| !v.is_null())
            .map(|v| serde_json::from_value(v.clone()))
            .transpose()?
            .unwrap_or_default();
        let interventions: Vec<String> = ep
            .get("interventions")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(|v| v.as_str().map(str::to_string))
                    .collect()
            })
            .unwrap_or_default();
        entries.push(rsi_sim::pool::PoolEntry {
            uid: ep["scenario_id"].as_str().unwrap_or("ep").to_string(),
            split: "lockbox".to_string(),
            category: "lockbox".to_string(),
            subregime: None,
            seed: ep["seed"].as_u64().unwrap_or(0),
            scenario: scenario.clone(),
            knobs,
            interventions,
            comm_useful: true,
            source: "envlab_lockbox".to_string(),
            single_agent: Some(single_agent(&scenario)),
        });
    }
    rsi_sim::pool::pool_texts(&entries, "prose_v1")
        .map_err(|e| anyhow::anyhow!("pool_texts on public tasks failed: {e}"))
}

/// Write `RsiEpisodeRecord`s as JSONL and return the file SHA-256.
pub fn write_records_jsonl(path: &Path, records: &[RsiEpisodeRecord]) -> Result<String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut buf = String::new();
    for rec in records {
        buf.push_str(&serde_json::to_string(rec)?);
        buf.push('\n');
    }
    fs::write(path, buf)?;
    Ok(sha256_file(path)?)
}

fn validate_hex_sha256(label: &str, sha: &str) -> Result<()> {
    if sha.len() != 64 || !sha.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        bail!("{label} must be a 64-char lowercase hex SHA-256, got {sha:?}");
    }
    Ok(())
}

/// Assemble an `environment-lab.rsi-submission.v1` document.
#[allow(clippy::too_many_arguments)]
pub fn build_rsi_submission(
    public_tasks: &Value,
    lockbox_id: &str,
    attempt_id: &str,
    root_sha256: &str,
    candidate_sha256: &str,
    root_records: &[RsiEpisodeRecord],
    candidate_records: &[RsiEpisodeRecord],
) -> Result<Value> {
    verify_public_tasks_doc(public_tasks)?;
    validate_hex_sha256("root_sha256", root_sha256)?;
    validate_hex_sha256("candidate_sha256", candidate_sha256)?;
    if lockbox_id.is_empty() || lockbox_id.len() > 128 {
        bail!("lockbox_id must be 1..=128 chars, got {lockbox_id:?}");
    }
    let ep_len = public_tasks["episodes"].as_array().map_or(0, Vec::len);
    let expected_n = ep_len * 2;
    if root_records.len() != expected_n || candidate_records.len() != expected_n {
        bail!(
            "expected {expected_n} records per arm (multi+solo), got root={}, candidate={}",
            root_records.len(),
            candidate_records.len()
        );
    }
    Ok(json!({
        "schema_version": SUBMISSION_SCHEMA,
        "lockbox_id": lockbox_id,
        "population_id": public_tasks["population_id"],
        "producer_repo": public_tasks["producer_repo"],
        "producer_commit": public_tasks["producer_commit"],
        "task_generation": public_tasks["task_generation"],
        "attempt_id": attempt_id,
        "root_sha256": root_sha256,
        "candidate_sha256": candidate_sha256,
        "root_records": root_records,
        "candidate_records": candidate_records,
    }))
}

/// Enforce single-use lockbox reservation/ledger: hard refusal if already consumed!
pub fn enforce_lockbox_not_consumed(lockbox_ledger_path: &Path, lockbox_id: &str) -> Result<()> {
    if !lockbox_ledger_path.is_file() {
        return Ok(());
    }
    let raw = fs::read_to_string(lockbox_ledger_path)?;
    // Support both JSON object reservation files and JSONL ledgers.
    let trimmed = raw.trim();
    if trimmed.starts_with('{') && !trimmed.contains('\n')
        || serde_json::from_str::<Value>(trimmed).is_ok()
    {
        if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
            if val.get("status").and_then(Value::as_str) == Some("consumed") {
                bail!(
                    "lockbox double-consumption refused: {} already has status='consumed'",
                    lockbox_ledger_path.display()
                );
            }
            if let Some(entries) = val.get("consumed_lockboxes").and_then(Value::as_array)
                && entries.iter().any(|e| {
                    e.as_str() == Some(lockbox_id)
                        || e.get("lockbox_id").and_then(Value::as_str) == Some(lockbox_id)
                })
            {
                bail!(
                    "lockbox double-consumption refused: lockbox_id={lockbox_id:?} already consumed in {}",
                    lockbox_ledger_path.display()
                );
            }
        }
        return Ok(());
    }
    for line in trimmed.lines() {
        if line.trim().is_empty() {
            continue;
        }
        if let Ok(entry) = serde_json::from_str::<Value>(line)
            && entry.get("lockbox_id").and_then(Value::as_str) == Some(lockbox_id)
        {
            bail!(
                "lockbox double-consumption refused: lockbox_id={lockbox_id:?} already recorded in ledger {}",
                lockbox_ledger_path.display()
            );
        }
    }
    Ok(())
}

/// Verify an aggregate-only grading receipt directory (`COMPLETE` + `aggregate_verdict.json` +
/// `receipt.json`) rejecting forged/mismatched SHA-256 digests or missing markers.
pub fn verify_envlab_grade_receipt(
    out_dir: &Path,
    expected_submission_sha256: Option<&str>,
    expected_lockbox_id: Option<&str>,
) -> Result<Value> {
    if !out_dir.join("COMPLETE").is_file() {
        bail!(
            "grade output missing COMPLETE marker in {}",
            out_dir.display()
        );
    }
    let verdict_path = out_dir.join("aggregate_verdict.json");
    let receipt_path = out_dir.join("receipt.json");
    if !verdict_path.is_file() || !receipt_path.is_file() {
        bail!(
            "grade output missing aggregate_verdict.json or receipt.json in {}",
            out_dir.display()
        );
    }
    let verdict_sha = sha256_file(&verdict_path)?;
    let receipt_sha = sha256_file(&receipt_path)?;
    let verdict: Value = serde_json::from_str(&fs::read_to_string(&verdict_path)?)?;
    let receipt: Value = serde_json::from_str(&fs::read_to_string(&receipt_path)?)?;

    // Anti-forgery checks on receipt
    if let Some(rec_v_sha) = receipt
        .get("aggregate_verdict_sha256")
        .and_then(Value::as_str)
        && rec_v_sha != verdict_sha
    {
        bail!(
            "forged receipt detected: receipt.aggregate_verdict_sha256 ({rec_v_sha}) != actual ({verdict_sha})"
        );
    }
    if let Some(want_sub) = expected_submission_sha256 {
        let got_sub = receipt
            .get("submission_sha256")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow::anyhow!("forged receipt: missing submission_sha256"))?;
        if got_sub != want_sub {
            bail!(
                "forged receipt detected: receipt.submission_sha256 ({got_sub}) != expected ({want_sub})"
            );
        }
    }
    if let Some(want_lb) = expected_lockbox_id {
        let got_lb = receipt
            .get("lockbox_id")
            .or_else(|| verdict.get("lockbox_id"))
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow::anyhow!("forged receipt: missing lockbox_id"))?;
        if got_lb != want_lb {
            bail!("forged receipt detected: lockbox_id ({got_lb}) != expected ({want_lb})");
        }
    }
    // Ensure NO sealed answer keys leaked into aggregate_verdict
    for key in FORBIDDEN_PUBLIC_KEYS {
        if verdict.get(key).is_some() {
            bail!("leakage firewall: forbidden sealed key {key:?} in aggregate_verdict.json");
        }
    }

    Ok(json!({
        "aggregate_verdict": verdict,
        "receipt": receipt,
        "aggregate_verdict_sha256": verdict_sha,
        "receipt_sha256": receipt_sha,
        "sealed_contracts_read": 0,
    }))
}

/// Invoke `environment-lab export-rsi-tasks` and verify zero-leak `tasks.json`.
pub fn invoke_export_rsi_tasks(
    envlab_bin: &Path,
    population_dir: &Path,
    out_dir: &Path,
) -> Result<Value> {
    fs::create_dir_all(out_dir)?;
    let output = Command::new(envlab_bin)
        .args([
            "export-rsi-tasks",
            "--population-dir",
            &population_dir.display().to_string(),
            "--out",
            &out_dir.display().to_string(),
        ])
        .output()
        .with_context(|| format!("invoke {}", envlab_bin.display()))?;
    if !output.status.success() {
        bail!(
            "environment-lab export-rsi-tasks failed ({}): {}",
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        );
    }
    if !out_dir.join("COMPLETE").is_file() {
        bail!(
            "export-rsi-tasks missing COMPLETE marker in {}",
            out_dir.display()
        );
    }
    let tasks_path = out_dir.join("tasks.json");
    let public_tasks = load_and_verify_public_tasks(&tasks_path)?;
    let export_receipt: Value =
        serde_json::from_str(&fs::read_to_string(out_dir.join("export-receipt.json"))?)?;
    Ok(json!({
        "tasks_path": tasks_path.display().to_string(),
        "tasks_sha256": sha256_file(&tasks_path)?,
        "export_receipt": export_receipt,
        "episodes": public_tasks["episodes"].as_array().map_or(0, Vec::len),
        "population_id": public_tasks["population_id"],
    }))
}

/// Invoke `environment-lab grade-rsi-submission`, enforcing single-use lockbox ledger and
/// reading ONLY `aggregate_verdict.json` & `receipt.json`.
#[allow(clippy::too_many_arguments)]
pub fn invoke_grade_rsi_submission(
    envlab_bin: &Path,
    submission_path: &Path,
    lockbox_ledger_path: &Path,
    population_dir: &Path,
    sealed_dir: &Path,
    out_dir: &Path,
    timestamp_utc: Option<&str>,
) -> Result<Value> {
    let sub_val: Value = serde_json::from_str(&fs::read_to_string(submission_path)?)?;
    let lockbox_id = sub_val
        .get("lockbox_id")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow::anyhow!("submission missing lockbox_id"))?;
    enforce_lockbox_not_consumed(lockbox_ledger_path, lockbox_id)?;

    let sub_sha = sha256_file(submission_path)?;
    fs::create_dir_all(out_dir)?;
    let mut cmd = Command::new(envlab_bin);
    cmd.args([
        "grade-rsi-submission",
        "--submission",
        &submission_path.display().to_string(),
        "--lockbox-ledger",
        &lockbox_ledger_path.display().to_string(),
        "--population-dir",
        &population_dir.display().to_string(),
        "--sealed-dir",
        &sealed_dir.display().to_string(),
        "--out",
        &out_dir.display().to_string(),
    ]);
    if let Some(ts) = timestamp_utc {
        cmd.args(["--timestamp", ts]);
    }
    let output = cmd
        .output()
        .with_context(|| format!("invoke {}", envlab_bin.display()))?;
    if !output.status.success() {
        bail!(
            "environment-lab grade-rsi-submission failed ({}): {}",
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        );
    }
    verify_envlab_grade_receipt(out_dir, Some(&sub_sha), Some(lockbox_id))
}

/// Resolve an `environment-lab` binary from an explicit path or sibling `../environment-lab` checkout.
pub fn discover_envlab_bin(explicit: Option<&Path>, repo_root: &Path) -> Option<PathBuf> {
    if let Some(p) = explicit
        && p.is_file()
    {
        return Some(p.to_path_buf());
    }
    if let Ok(env_p) = std::env::var("ENVLAB_BIN") {
        let pb = PathBuf::from(env_p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    let candidates = [
        repo_root.join("../environment-lab/target/release/environment-lab"),
        repo_root.join("../environment-lab/target/debug/environment-lab"),
    ];
    candidates.into_iter().find(|p| p.is_file())
}

// --------------------------------------------------------------------------- Deterministic Nontrivial Lockbox Sealer

pub const PINNED_RSI_REPO: &str = "OnixResearch/rsi-lab";
pub const PINNED_RSI_COMMIT: &str = "8948b339cef809ab329aa8d6fe97968ffa9f9678";
pub const PINNED_RSI_GENERATOR: &str = "rwkv-clm-sim/15";

/// Configuration for sealing a fresh disjoint `nontrivial_local_vs_remote` lockbox population
/// (`manifest.json`, `public_tasks.json`, `lockbox_ledger.json`, `sealed_contracts.json`,
/// `reference_traces.json`) under the exact `environment-lab` v1..v4 schemas.
#[derive(Debug, Clone)]
pub struct NontrivialLockboxSealConfig {
    pub population_id: String,
    pub scenario_prefix: String,
    pub version_tag: String,
    pub cohort_seeds: Vec<u64>,
    pub episodes_per_cohort: usize,
    pub exclusions_json: PathBuf,
    pub prior_manifests: Vec<PathBuf>,
    pub extra_disjoint_train_seeds: Vec<(u64, usize)>,
    pub population_dir: PathBuf,
    pub sealed_dir: PathBuf,
}

fn check_record_against_contract(
    rec: &RsiEpisodeRecord,
    root_tasks: &[(
        String,
        String,
        String,
        std::collections::BTreeMap<String, String>,
    )],
    timeout_ms: u64,
    budget: u64,
    max_events: u64,
) -> bool {
    if rec.event_cap_hit
        || rec.events_ingested > max_events
        || rec.budget_exhausted
        || rec.budget_used > budget
        || rec.time_ms > timeout_ms
        || rec.tasks.len() != root_tasks.len()
    {
        return false;
    }
    for (tid, multi_asgn, solo_asgn, expected) in root_tasks {
        let Some(obs) = rec.tasks.iter().find(|t| &t.id == tid) else {
            return false;
        };
        let want_assignee = if rec.condition == "solo" {
            solo_asgn
        } else {
            multi_asgn
        };
        if &obs.assignee != want_assignee || obs.cancelled || obs.completions == 0 {
            return false;
        }
        let Some(ans) = obs.answer.as_deref() else {
            return false;
        };
        for exp_val in expected.values() {
            if !ans.contains(exp_val.as_str()) {
                return false;
            }
        }
    }
    true
}

fn write_sorted_pretty_json(path: &Path, val: &Value) -> Result<String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let sorted = crate::backend::sort_json_value(val);
    let text = serde_json::to_string_pretty(&sorted)? + "\n";
    let forbidden = concat!("/ho", "me/");
    if text.contains(forbidden) {
        bail!(
            "refusing to write {} containing host-local home path",
            path.display()
        );
    }
    fs::write(path, text.as_bytes())?;
    Ok(sha256_file(path)?)
}

/// Deterministically build and seal a fresh single-use `nontrivial_local_vs_remote` lockbox
/// (`8 x 24 = 192` exact 50/50 episodes, `expected: {}`, `status = "sealed"`, `0` overlap vs
/// exclusions + prior lockboxes + any extra TRAIN seeds, exact `rules = 96/192` and
/// `always_prefer_request = 96/192` baselines, `192/192` solo).
pub fn seal_nontrivial_lockbox(cfg: &NontrivialLockboxSealConfig) -> Result<Value> {
    use crate::backend::{canonical_json_bytes, sort_json_value};
    use rsi_compiler::sha256_bytes;
    use rsi_sim::pool::{PoolConfig, build_pool, normalized_parent, pool_seed};
    use rsi_sim::scenarios::{SampleConfig, sample_episode, scenario_hash};
    use std::collections::BTreeMap;

    if cfg.cohort_seeds.is_empty()
        || cfg.episodes_per_cohort == 0
        || !cfg.episodes_per_cohort.is_multiple_of(2)
    {
        bail!("cohort_seeds must be non-empty and episodes_per_cohort a positive even integer");
    }
    if cfg.population_dir.exists() {
        bail!(
            "refusing to overwrite existing population_dir {}",
            cfg.population_dir.display()
        );
    }
    if cfg.sealed_dir.exists() {
        bail!(
            "refusing to overwrite existing sealed_dir {}",
            cfg.sealed_dir.display()
        );
    }

    // 1. Load exclusion sets (`normalized_parent`, `scenario_id`, `scenario_hash`, `cohort_seeds`).
    let excl_raw = fs::read_to_string(&cfg.exclusions_json)
        .with_context(|| format!("read exclusions {}", cfg.exclusions_json.display()))?;
    let excl_doc: Value = serde_json::from_str(&excl_raw)?;
    let excl_sha = sha256_file(&cfg.exclusions_json)?;
    let excl_name = cfg
        .exclusions_json
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "exclusions.json".to_string());
    let excl_nps: Vec<String> = excl_doc
        .get("normalized_parents")
        .and_then(Value::as_array)
        .ok_or_else(|| anyhow::anyhow!("exclusions JSON missing normalized_parents array"))?
        .iter()
        .filter_map(|v| v.as_str().map(str::to_string))
        .collect();

    let mut excluded_nps: BTreeSet<String> = excl_nps.iter().cloned().collect();
    let mut excluded_sids: BTreeSet<String> = BTreeSet::new();
    let mut excluded_shs: BTreeSet<String> = BTreeSet::new();
    let mut excluded_cohort_seeds: BTreeSet<u64> = BTreeSet::new();

    let mut excluded_sources = vec![json!({
        "name": excl_name,
        "normalized_parents": excl_nps.len(),
        "sha256": excl_sha,
    })];

    for prior_path in &cfg.prior_manifests {
        let p_raw = fs::read_to_string(prior_path)
            .with_context(|| format!("read prior manifest {}", prior_path.display()))?;
        let p_doc: Value = serde_json::from_str(&p_raw)?;
        let p_sha = sha256_file(prior_path)?;
        let pop_id = p_doc
            .get("population_id")
            .and_then(Value::as_str)
            .unwrap_or("prior");
        let eps = p_doc
            .get("episodes")
            .and_then(Value::as_array)
            .ok_or_else(|| anyhow::anyhow!("prior manifest missing episodes"))?;
        let mut p_nps = BTreeSet::new();
        let mut p_sids = BTreeSet::new();
        let mut p_shs = BTreeSet::new();
        for ep in eps {
            if let Some(s) = ep.get("normalized_parent").and_then(Value::as_str) {
                p_nps.insert(s.to_string());
                excluded_nps.insert(s.to_string());
            }
            if let Some(s) = ep.get("scenario_id").and_then(Value::as_str) {
                p_sids.insert(s.to_string());
                excluded_sids.insert(s.to_string());
            }
            if let Some(s) = ep.get("scenario_hash").and_then(Value::as_str) {
                p_shs.insert(s.to_string());
                excluded_shs.insert(s.to_string());
            }
        }
        if let Some(cseeds) = p_doc.get("cohort_seeds").and_then(Value::as_array) {
            for s in cseeds {
                if let Some(u) = s.as_u64() {
                    excluded_cohort_seeds.insert(u);
                }
            }
        }
        excluded_sources.push(json!({
            "name": format!("populations/{pop_id}/manifest.json"),
            "normalized_parents": p_nps.len(),
            "scenario_hashes": p_shs.len(),
            "scenario_ids": p_sids.len(),
            "sha256": p_sha,
        }));
    }

    for &cs in &cfg.cohort_seeds {
        if excluded_cohort_seeds.contains(&cs) {
            bail!("cohort seed {cs} collides with a prior lockbox cohort seed");
        }
    }

    // Extra disjointness check against upcoming TRAIN seeds (not added to manifest excluded_sources
    // so manifest audit stays identical to v3, while guaranteeing 0 overlap with Wave K TRAIN!).
    let mut extra_train_nps: BTreeSet<String> = BTreeSet::new();
    for &(tseed, n_ep) in &cfg.extra_disjoint_train_seeds {
        let mut sc = SampleConfig::single_category("nontrivial_local_vs_remote");
        sc.p_intervention = 0.0;
        let pool = build_pool(&PoolConfig {
            seed: tseed,
            train: n_ep.saturating_mul(2).max(n_ep + 16),
            sample: Some(sc),
            ..PoolConfig::default()
        })
        .map_err(|e| anyhow::anyhow!("extra TRAIN pool check failed: {e}"))?;
        for e in pool.entries {
            extra_train_nps.insert(normalized_parent(&e.scenario));
        }
    }

    let total_episodes = cfg.cohort_seeds.len() * cfg.episodes_per_cohort;
    let effective_limits = json!({
        "budget": 58,
        "max_depth": 16,
        "max_events": 4096,
        "max_payload_bytes": 4194304,
        "timeout_ms": 1000,
    });

    // 2. Sample exact 50/50 episodes, strip `expected`, and check disjointness.
    struct BuiltEpisode {
        scenario_id: String,
        cohort_index: usize,
        cohort_seed: u64,
        episode_index: usize,
        seed: u64,
        subregime: String,
        scenario_hash: String,
        normalized_parent: String,
        timeout_ms: u64,
        budget: u64,
        max_events: u64,
        root_tasks: Vec<(String, String, String, BTreeMap<String, String>)>,
        public_ep_json: Value,
    }

    let mut built = Vec::with_capacity(total_episodes);
    let mut seen_nps = BTreeSet::new();
    let mut seen_sids = BTreeSet::new();
    let mut seen_shs = BTreeSet::new();

    for (c_idx, &c_seed) in cfg.cohort_seeds.iter().enumerate() {
        for e_idx in 0..cfg.episodes_per_cohort {
            let ep_seed = pool_seed(c_seed, "val", e_idx);
            let subregime = if e_idx % 2 == 0 {
                "remote_needed"
            } else {
                "local_needed"
            };
            let mut sc = SampleConfig::single_category("nontrivial_local_vs_remote");
            sc.nontrivial_variant = Some(subregime.to_string());
            sc.p_intervention = 0.0;
            let spec = sample_episode(ep_seed, Some(&sc))
                .map_err(|e| anyhow::anyhow!("sample_episode({ep_seed}) failed: {e}"))?;
            let np = normalized_parent(&spec.scenario);
            let sh = scenario_hash(&spec.scenario);
            let sid = format!("{}-c{c_idx}-e{e_idx:02}", cfg.scenario_prefix);

            if excluded_nps.contains(&np)
                || extra_train_nps.contains(&np)
                || !seen_nps.insert(np.clone())
            {
                bail!("normalized_parent overlap detected at {sid} ({np})");
            }
            if excluded_sids.contains(&sid) || !seen_sids.insert(sid.clone()) {
                bail!("scenario_id overlap detected at {sid}");
            }
            if excluded_shs.contains(&sh) || !seen_shs.insert(sh.clone()) {
                bail!("scenario_hash overlap detected at {sid} ({sh})");
            }

            let solo_scn = single_agent(&spec.scenario);
            let mut root_tasks = Vec::with_capacity(spec.scenario.tasks.len());
            for (t_idx, task) in spec.scenario.tasks.iter().enumerate() {
                let solo_assignee = solo_scn
                    .tasks
                    .get(t_idx)
                    .map(|t| t.assignee.clone())
                    .unwrap_or_else(|| task.assignee.clone());
                let exp: BTreeMap<String, String> = task
                    .expected
                    .iter()
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect();
                if exp.is_empty() {
                    bail!("sampled task {} in {sid} has empty expected map", task.id);
                }
                root_tasks.push((task.id.clone(), task.assignee.clone(), solo_assignee, exp));
            }

            let mut stripped_scn = spec.scenario.clone();
            for t in &mut stripped_scn.tasks {
                t.expected.clear();
            }
            let public_ep_json = sort_json_value(&json!({
                "cohort_index": c_idx,
                "cohort_seed": c_seed,
                "episode_index": e_idx,
                "interventions": spec.interventions,
                "knobs": Value::Object(spec.knobs.to_json_map()),
                "normalized_parent": np,
                "scenario": stripped_scn,
                "scenario_hash": sh,
                "scenario_id": sid,
                "seed": ep_seed,
                "subregime": subregime,
                "task_generation": 1,
            }));

            built.push(BuiltEpisode {
                scenario_id: sid,
                cohort_index: c_idx,
                cohort_seed: c_seed,
                episode_index: e_idx,
                seed: ep_seed,
                subregime: subregime.to_string(),
                scenario_hash: sh,
                normalized_parent: np,
                timeout_ms: spec.scenario.timeout_ms,
                budget: spec.knobs.budget.unwrap_or(58),
                max_events: 4096,
                root_tasks,
                public_ep_json,
            });
        }
    }

    let public_tasks_doc = sort_json_value(&json!({
        "effective_limits": effective_limits,
        "episodes": built.iter().map(|b| b.public_ep_json.clone()).collect::<Vec<_>>(),
        "generator_version": PINNED_RSI_GENERATOR,
        "population_id": cfg.population_id,
        "producer_commit": PINNED_RSI_COMMIT,
        "producer_repo": PINNED_RSI_REPO,
        "schema_version": PUBLIC_TASKS_SCHEMA,
        "split_class": "protected_single_use_lockbox",
        "task_family": "nontrivial_local_vs_remote",
        "task_generation": 1,
    }));
    verify_public_tasks_doc(&public_tasks_doc)?;

    // 3. Evaluate CPU baselines (`rules` & `always_prefer_request`, `rust_parity_defer = true`).
    let rules_attempt_id = format!("ref-rules-py-{}", cfg.version_tag);
    let apr_attempt_id = format!("ref-always-prefer-request-{}", cfg.version_tag);
    let mut rules_recs =
        evaluate_cpu_policy_on_public_tasks(&public_tasks_doc, "rules", &rules_attempt_id, true)?;
    let mut apr_recs = evaluate_cpu_policy_on_public_tasks(
        &public_tasks_doc,
        "always_prefer_request",
        &apr_attempt_id,
        true,
    )?;

    let mut rules_local = 0usize;
    let mut rules_remote = 0usize;
    let mut rules_solo = 0usize;
    let mut apr_local = 0usize;
    let mut apr_remote = 0usize;
    let mut apr_solo = 0usize;

    let mut sealed_contracts_vec = Vec::with_capacity(built.len());
    let mut manifest_episodes_vec = Vec::with_capacity(built.len());

    for (idx, b) in built.iter().enumerate() {
        let [rm, rs] = &mut rules_recs[idx * 2..idx * 2 + 2] else {
            unreachable!();
        };
        let [am, aso] = &mut apr_recs[idx * 2..idx * 2 + 2] else {
            unreachable!();
        };

        let rm_ok =
            check_record_against_contract(rm, &b.root_tasks, b.timeout_ms, b.budget, b.max_events);
        let rs_ok =
            check_record_against_contract(rs, &b.root_tasks, b.timeout_ms, b.budget, b.max_events);
        let am_ok =
            check_record_against_contract(am, &b.root_tasks, b.timeout_ms, b.budget, b.max_events);
        let as_ok =
            check_record_against_contract(aso, &b.root_tasks, b.timeout_ms, b.budget, b.max_events);
        rm.claimed_all_correct = rm_ok;
        rs.claimed_all_correct = rs_ok;
        am.claimed_all_correct = am_ok;
        aso.claimed_all_correct = as_ok;

        if b.subregime == "local_needed" {
            rules_local += usize::from(rm_ok);
            apr_local += usize::from(am_ok);
        } else {
            rules_remote += usize::from(rm_ok);
            apr_remote += usize::from(am_ok);
        }
        rules_solo += usize::from(rs_ok);
        apr_solo += usize::from(as_ok);

        let rt_json: Vec<Value> = b
            .root_tasks
            .iter()
            .map(|(id, ma, sa, exp)| {
                json!({
                    "expected": exp,
                    "id": id,
                    "multi_assignee": ma,
                    "solo_assignee": sa,
                })
            })
            .collect();
        let contract_json = sort_json_value(&json!({
            "budget": b.budget,
            "cohort_index": b.cohort_index,
            "cohort_seed": b.cohort_seed,
            "episode_index": b.episode_index,
            "max_events": b.max_events,
            "normalized_parent": b.normalized_parent,
            "reference_outcomes": {
                "always_prefer_request_multi": am_ok,
                "always_prefer_request_solo": as_ok,
                "rules_multi": rm_ok,
                "rules_solo": rs_ok,
            },
            "root_tasks": rt_json,
            "scenario_hash": b.scenario_hash,
            "scenario_id": b.scenario_id,
            "seed": b.seed,
            "subregime": b.subregime,
            "task_generation": 1,
            "timeout_ms": b.timeout_ms,
        }));
        let pub_ep_sha = sha256_bytes(&canonical_json_bytes(&b.public_ep_json));
        let sld_ep_sha = sha256_bytes(&canonical_json_bytes(&contract_json));
        sealed_contracts_vec.push(contract_json);
        manifest_episodes_vec.push(json!({
            "cohort_index": b.cohort_index,
            "cohort_seed": b.cohort_seed,
            "episode_index": b.episode_index,
            "normalized_parent": b.normalized_parent,
            "public_task_sha256": pub_ep_sha,
            "scenario_hash": b.scenario_hash,
            "scenario_id": b.scenario_id,
            "sealed_contract_sha256": sld_ep_sha,
            "seed": b.seed,
            "subregime": b.subregime,
            "task_generation": 1,
        }));
    }

    let half = total_episodes / 2;
    if (rules_local, rules_remote, rules_solo) != (half, 0, total_episodes)
        || (apr_local, apr_remote, apr_solo) != (0, half, total_episodes)
    {
        bail!(
            "baseline invariant mismatch: rules=({rules_local},{rules_remote},{rules_solo}) apr=({apr_local},{apr_remote},{apr_solo})"
        );
    }

    let sealed_contracts_doc = json!({
        "contracts": sealed_contracts_vec,
        "effective_limits": effective_limits,
        "generator_version": PINNED_RSI_GENERATOR,
        "population_id": cfg.population_id,
        "producer_commit": PINNED_RSI_COMMIT,
        "producer_repo": PINNED_RSI_REPO,
        "schema_version": "environment-lab.rsi-sealed-contracts.v1",
        "task_generation": 1,
    });
    let reference_traces_doc = json!({
        "always_prefer_request": {
            "attempt_id": apr_attempt_id,
            "policy_id": "always_prefer_request",
            "records": apr_recs,
        },
        "generator_version": PINNED_RSI_GENERATOR,
        "population_id": cfg.population_id,
        "producer_commit": PINNED_RSI_COMMIT,
        "producer_repo": PINNED_RSI_REPO,
        "rules_py": {
            "attempt_id": rules_attempt_id,
            "policy_id": "rules_py",
            "records": rules_recs,
        },
        "schema_version": "environment-lab.rsi-reference-traces.v1",
        "task_generation": 1,
    });

    let public_tasks_sha = write_sorted_pretty_json(
        &cfg.population_dir.join("public_tasks.json"),
        &public_tasks_doc,
    )?;
    let sealed_contracts_sha = write_sorted_pretty_json(
        &cfg.sealed_dir.join("sealed_contracts.json"),
        &sealed_contracts_doc,
    )?;
    let reference_traces_sha = write_sorted_pretty_json(
        &cfg.sealed_dir.join("reference_traces.json"),
        &reference_traces_doc,
    )?;

    let manifest_doc = json!({
        "baselines": {
            "always_prefer_request": {
                "local_needed_multi_accepted": apr_local,
                "local_needed_planned": half,
                "multi_accepted": apr_local + apr_remote,
                "multi_planned": total_episodes,
                "multi_rate": (apr_local + apr_remote) as f64 / total_episodes as f64,
                "remote_needed_multi_accepted": apr_remote,
                "remote_needed_planned": half,
                "rust_parity_defer_invariant": true,
                "solo_accepted": apr_solo,
                "solo_planned": total_episodes,
                "solo_rate": apr_solo as f64 / total_episodes as f64,
            },
            "rules_py": {
                "local_needed_multi_accepted": rules_local,
                "local_needed_planned": half,
                "multi_accepted": rules_local + rules_remote,
                "multi_planned": total_episodes,
                "multi_rate": (rules_local + rules_remote) as f64 / total_episodes as f64,
                "remote_needed_multi_accepted": rules_remote,
                "remote_needed_planned": half,
                "rust_parity_defer_invariant": true,
                "solo_accepted": rules_solo,
                "solo_planned": total_episodes,
                "solo_rate": rules_solo as f64 / total_episodes as f64,
            },
        },
        "cohort_count": cfg.cohort_seeds.len(),
        "cohort_seeds": cfg.cohort_seeds,
        "disjointness_audit": {
            "excluded_sources": excluded_sources,
            "overlap_count": 0,
            "population_unique_normalized_parents": seen_nps.len(),
            "scenario_hash_overlap_count": 0,
            "scenario_id_overlap_count": 0,
            "total_excluded_normalized_parents": excluded_nps.len(),
            "total_excluded_scenario_hashes": excluded_shs.len(),
            "total_excluded_scenario_ids": excluded_sids.len(),
        },
        "effective_limits": effective_limits,
        "episodes": manifest_episodes_vec,
        "episodes_per_cohort": cfg.episodes_per_cohort,
        "generator_version": PINNED_RSI_GENERATOR,
        "lockbox_single_use": true,
        "population_id": cfg.population_id,
        "producer_commit": PINNED_RSI_COMMIT,
        "producer_repo": PINNED_RSI_REPO,
        "public_tasks_sha256": public_tasks_sha,
        "reference_traces_sha256": reference_traces_sha,
        "schema_version": "environment-lab.protected-population-manifest.v1",
        "sealed_contracts_sha256": sealed_contracts_sha,
        "split_class": "protected_single_use_lockbox",
        "task_family": "nontrivial_local_vs_remote",
        "task_generation": 1,
        "total_episodes": total_episodes,
    });
    let manifest_sha =
        write_sorted_pretty_json(&cfg.population_dir.join("manifest.json"), &manifest_doc)?;

    let ledger_doc = json!({
        "entries": {
            cfg.population_id.clone(): {
                "attempt_id": "",
                "candidate_sha256": "",
                "consumed_at": "",
                "lockbox_id": cfg.population_id,
                "population_id": cfg.population_id,
                "root_sha256": "",
                "status": "sealed",
                "verdict_receipt_sha256": "",
            }
        },
        "schema_version": "environment-lab.lockbox-ledger.v1",
    });
    let ledger_sha =
        write_sorted_pretty_json(&cfg.population_dir.join("lockbox_ledger.json"), &ledger_doc)?;

    Ok(json!({
        "population_id": cfg.population_id,
        "total_episodes": total_episodes,
        "manifest_sha256": manifest_sha,
        "public_tasks_sha256": public_tasks_sha,
        "lockbox_ledger_sha256": ledger_sha,
        "sealed_contracts_sha256": sealed_contracts_sha,
        "reference_traces_sha256": reference_traces_sha,
        "total_excluded_normalized_parents": excluded_nps.len(),
        "extra_disjoint_train_checked": extra_train_nps.len(),
        "rules_multi": rules_local + rules_remote,
        "always_prefer_request_multi": apr_local + apr_remote,
        "solo": rules_solo,
    }))
}

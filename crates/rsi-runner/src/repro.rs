//! Native Rust Reproducibility Audit & Runtime Profile Engine replacing
//! `python/scripts/repro.py`.
//!
//! Provides:
//! - Runtime profile probing & comparison (`probe_runtime_profile`, `compare_runtime_profiles`,
//!   `profile_identity_sha256`).
//! - Receipt verification (`receipt_problems`): binds `outcome.json` to `launch.json` nonce + SHA-256,
//!   recomputes totals & per-episode outcomes from `eval.jsonl`, verifies trace path containment &
//!   presence on disk.
//! - Reproduction verification (`reproduction_problems`, `audit_run`): checks binary/adapter/bundle/
//!   liveness digests, scenario hashes, condition coverage, and bit-exact or tolerance-bounded metrics.

use crate::backend::canonical_digest;
use anyhow::{Context, Result};
use chrono::Utc;
use rsi_compiler::sha256_file;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

pub const PROFILE_FORMAT: &str = "rwkv-clm-runtime-profile/1";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ConditionMetrics {
    pub records: usize,
    pub success: usize,
    pub tasks_correct: i64,
    pub timed_out: usize,
    pub errors: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReproAuditResult {
    pub run_dir: String,
    pub passed: bool,
    pub role: Option<String>,
    pub receipt: Vec<String>,
    pub checks: Vec<String>,
    pub performed: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metrics: Option<BTreeMap<String, ConditionMetrics>>,
}

/// Probe the current host's pure-Rust runtime profile (`rwkv-clm-runtime-profile/1`).
pub fn probe_runtime_profile(backend: &str, repo_root: Option<&Path>) -> Result<Value> {
    let cargo_lock_sha = repo_root
        .map(|r| r.join("Cargo.lock"))
        .filter(|p| p.is_file())
        .map(|p| sha256_file(&p))
        .transpose()?;
    let profile_core = json!({
        "format": PROFILE_FORMAT,
        "runtime": "pure-rust",
        "backend": backend,
        "os": std::env::consts::OS,
        "arch": std::env::consts::ARCH,
        "cargo_lock_sha256": cargo_lock_sha,
        "deterministic_env": {
            "RUST_BACKTRACE": std::env::var("RUST_BACKTRACE").ok(),
            "CUDA_VISIBLE_DEVICES": std::env::var("CUDA_VISIBLE_DEVICES").ok(),
        },
    });
    let identity_sha = profile_identity_sha256(&profile_core);
    let mut full = profile_core;
    if let Some(obj) = full.as_object_mut() {
        obj.insert("probed_at".into(), Value::String(Utc::now().to_rfc3339()));
        obj.insert("identity_sha256".into(), Value::String(identity_sha));
    }
    Ok(full)
}

/// Deterministic SHA-256 of non-volatile runtime profile fields.
pub fn profile_identity_sha256(profile: &Value) -> String {
    let mut cleaned = profile.clone();
    if let Some(obj) = cleaned.as_object_mut() {
        obj.remove("probed_at");
        obj.remove("identity_sha256");
        obj.remove("nonce");
    }
    canonical_digest(&cleaned)
}

/// Compare two runtime profiles under `"exact"` or `"compatible"` policy.
pub fn compare_runtime_profiles(source: &Value, dest: &Value, policy: &str) -> Value {
    let src_id = profile_identity_sha256(source);
    let dst_id = profile_identity_sha256(dest);
    let mut diffs = Vec::new();
    for key in [
        "format",
        "runtime",
        "backend",
        "os",
        "arch",
        "cargo_lock_sha256",
    ] {
        if source.get(key) != dest.get(key) {
            diffs.push(json!({
                "field": key,
                "source": source.get(key),
                "dest": dest.get(key),
            }));
        }
    }
    let ok = match policy {
        "exact" => src_id == dst_id && diffs.is_empty(),
        _ => {
            source.get("format") == dest.get("format")
                && source.get("runtime") == dest.get("runtime")
                && source.get("arch") == dest.get("arch")
        }
    };
    json!({
        "ok": ok,
        "policy": policy,
        "source_identity_sha256": src_id,
        "dest_identity_sha256": dst_id,
        "differences": diffs,
    })
}

/// Aggregate per-condition episode metrics from `eval.jsonl` records.
pub fn per_condition_metrics(episodes: &[Value]) -> BTreeMap<String, ConditionMetrics> {
    let mut map: BTreeMap<String, ConditionMetrics> = BTreeMap::new();
    for ep in episodes {
        let cond = ep
            .get("condition")
            .and_then(Value::as_str)
            .unwrap_or("unknown")
            .to_string();
        let entry = map.entry(cond).or_insert(ConditionMetrics {
            records: 0,
            success: 0,
            tasks_correct: 0,
            timed_out: 0,
            errors: 0,
        });
        entry.records += 1;
        if ep.get("success").and_then(Value::as_bool).unwrap_or(false) {
            entry.success += 1;
        }
        entry.tasks_correct += ep.get("tasks_correct").and_then(Value::as_i64).unwrap_or(0);
        if ep
            .get("timed_out")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            entry.timed_out += 1;
        }
        if ep.get("error").is_some_and(|v| !v.is_null()) {
            entry.errors += 1;
        }
    }
    map
}

fn outcome_totals(episodes: &[Value]) -> Value {
    let records = episodes.len();
    let success = episodes
        .iter()
        .filter(|e| e.get("success").and_then(Value::as_bool).unwrap_or(false))
        .count();
    let tasks_correct: i64 = episodes
        .iter()
        .map(|e| e.get("tasks_correct").and_then(Value::as_i64).unwrap_or(0))
        .sum();
    let timed_out = episodes
        .iter()
        .filter(|e| e.get("timed_out").and_then(Value::as_bool).unwrap_or(false))
        .count();
    let errors = episodes
        .iter()
        .filter(|e| e.get("error").is_some_and(|v| !v.is_null()))
        .count();
    json!({
        "records": records,
        "success": success,
        "tasks_correct": tasks_correct,
        "timed_out": timed_out,
        "errors": errors,
    })
}

fn episode_key(e: &Value) -> (String, String, bool, i64) {
    (
        e.get("episode")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string(),
        e.get("condition")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string(),
        e.get("success").and_then(Value::as_bool).unwrap_or(false),
        e.get("tasks_correct").and_then(Value::as_i64).unwrap_or(0),
    )
}

/// Verify a run directory's own receipt (`launch.json`, `outcome.json`, `eval.jsonl`, `eval.jsonl.identity.json`).
pub fn receipt_problems(run_dir: &Path) -> Result<(Vec<String>, Option<Value>, Vec<Value>)> {
    let required = [
        "launch.json",
        "outcome.json",
        "eval.jsonl",
        "eval.jsonl.identity.json",
    ];
    let mut missing = Vec::new();
    for name in required {
        if !run_dir.join(name).is_file() {
            missing.push(format!("no {name}"));
        }
    }
    if !missing.is_empty() {
        return Ok((missing, None, Vec::new()));
    }

    let launch_path = run_dir.join("launch.json");
    let launch: Value = serde_json::from_str(&fs::read_to_string(&launch_path)?)?;
    let outcome: Value = serde_json::from_str(&fs::read_to_string(run_dir.join("outcome.json"))?)?;
    let eval_raw = fs::read_to_string(run_dir.join("eval.jsonl"))?;
    let mut episodes = Vec::new();
    for line in eval_raw.lines() {
        if line.trim().is_empty() {
            continue;
        }
        episodes.push(serde_json::from_str::<Value>(line)?);
    }

    let mut problems = Vec::new();
    let expected_launch_binding = json!({
        "nonce": launch.get("nonce"),
        "sha256": sha256_file(&launch_path)?,
    });
    if outcome.get("launch") != Some(&expected_launch_binding) {
        problems.push(
            "outcome.json was not written for this run's launch (copied from another run?)".into(),
        );
    }
    if outcome.get("totals") != Some(&outcome_totals(&episodes)) {
        problems.push("outcome.json's totals differ from its eval.jsonl (edited by hand?)".into());
    }

    let out_eps: Vec<(String, String, bool, i64)> = outcome
        .get("episodes")
        .and_then(Value::as_array)
        .map(|a| a.iter().map(episode_key).collect())
        .unwrap_or_default();
    let eval_eps: Vec<(String, String, bool, i64)> = episodes.iter().map(episode_key).collect();
    if out_eps != eval_eps {
        problems.push("outcome.json's episodes differ from its eval.jsonl".into());
    }

    let prefix = format!(
        "{}/",
        launch.get("run_dir").and_then(Value::as_str).unwrap_or("")
    );
    let mut outside = Vec::new();
    let mut absent = Vec::new();
    for ep in &episodes {
        if let Some(traces) = ep.get("traces").and_then(Value::as_array) {
            for t in traces.iter().filter_map(Value::as_str) {
                if !t.starts_with(&prefix) {
                    outside.push(t.to_string());
                } else {
                    let rel = &t[prefix.len()..];
                    if !run_dir.join(rel).is_file() {
                        absent.push(t.to_string());
                    }
                }
            }
        }
    }
    if !outside.is_empty() {
        problems.push(format!(
            "{} trace files eval.jsonl names lie outside this launch's run dir, e.g. {}",
            outside.len(),
            outside[0]
        ));
    }
    if !absent.is_empty() {
        problems.push(format!(
            "{} trace files eval.jsonl names are missing, e.g. {}",
            absent.len(),
            absent[0]
        ));
    }

    Ok((problems, Some(launch), episodes))
}

/// Verify a reproduction run against a frozen manifest (`repro.py::reproduction_problems`).
pub fn reproduction_problems(
    manifest: &Value,
    run_dir: &Path,
    episodes: &[Value],
) -> Result<Vec<String>> {
    let ident: Value = serde_json::from_str(&fs::read_to_string(
        run_dir.join("eval.jsonl.identity.json"),
    )?)?;
    let model = ident.get("backend_model").unwrap_or(&Value::Null);
    let mut problems = Vec::new();

    let checks = [
        (
            "swarm binary",
            ident.get("binary_sha256").and_then(Value::as_str),
            manifest
                .get("runtime")
                .and_then(|r| r.get("swarm_sha256"))
                .and_then(Value::as_str),
        ),
        (
            "adapter source",
            model.get("adapter_source_sha256").and_then(Value::as_str),
            manifest
                .get("runtime")
                .and_then(|r| r.get("adapter_source_sha256"))
                .and_then(Value::as_str),
        ),
        (
            "bundle",
            model
                .get("bundle")
                .and_then(|b| b.get("bundle_sha256"))
                .and_then(Value::as_str),
            manifest
                .get("bundle")
                .and_then(|b| b.get("bundle_sha256"))
                .and_then(Value::as_str),
        ),
        (
            "liveness calibration",
            model
                .get("liveness")
                .and_then(|l| l.get("sha256"))
                .and_then(Value::as_str),
            manifest
                .get("liveness")
                .and_then(|l| l.get("sha256"))
                .and_then(Value::as_str),
        ),
    ];
    for (what, have, want) in checks {
        if have != want {
            problems.push(format!("the {what} differs: {have:?} instead of {want:?}"));
        }
    }

    let want_eps: BTreeMap<String, Option<String>> = manifest
        .get("suite")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .map(|s| {
                    (
                        s["episode"].as_str().unwrap_or("").to_string(),
                        s.get("episode_hash")
                            .and_then(Value::as_str)
                            .map(str::to_string),
                    )
                })
                .collect()
        })
        .unwrap_or_default();
    let have_eps: BTreeMap<String, Option<String>> = episodes
        .iter()
        .map(|e| {
            (
                e["episode"].as_str().unwrap_or("").to_string(),
                e.get("episode_hash")
                    .and_then(Value::as_str)
                    .map(str::to_string),
            )
        })
        .collect();
    if have_eps != want_eps {
        problems.push("the scenarios differ from the manifest's (names or content hashes)".into());
    }

    let have = per_condition_metrics(episodes);
    let want_obj = manifest
        .get("expected")
        .and_then(|e| e.get("per_condition"))
        .and_then(Value::as_object);
    if let Some(want_map) = want_obj {
        let have_keys: BTreeSet<&str> = have.keys().map(String::as_str).collect();
        let want_keys: BTreeSet<&str> = want_map.keys().map(String::as_str).collect();
        if have_keys != want_keys {
            problems.push(format!(
                "the conditions differ: {have_keys:?} instead of {want_keys:?}"
            ));
            return Ok(problems);
        }
        let tol = manifest.get("tolerance").unwrap_or(&Value::Null);
        let tol_pc = tol.get("per_condition").and_then(Value::as_object);
        for (cond, wval) in want_map {
            let hm = &have[cond];
            if let Some(tpc) = tol_pc {
                for (metric, bound_v) in tpc {
                    let bound = bound_v.as_i64().unwrap_or(0);
                    let got_val = match metric.as_str() {
                        "success" => hm.success as i64,
                        "tasks_correct" => hm.tasks_correct,
                        "timed_out" => hm.timed_out as i64,
                        "errors" => hm.errors as i64,
                        _ => continue,
                    };
                    let want_val = wval.get(metric).and_then(Value::as_i64).unwrap_or(0);
                    if (got_val - want_val).abs() > bound {
                        problems.push(format!(
                            "{cond}: {metric} {got_val} vs expected {want_val} (tolerance +/-{bound})"
                        ));
                    }
                }
            }
        }
        if tol.get("kind").and_then(Value::as_str) == Some("bit-exact") {
            let mut got: Vec<(String, String, bool, i64)> =
                episodes.iter().map(episode_key).collect();
            got.sort();
            let mut expected_rows: Vec<(String, String, bool, i64)> = manifest
                .get("expected")
                .and_then(|e| e.get("episodes"))
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(|row| {
                            let a = row.as_array()?;
                            Some((
                                a.first()?.as_str()?.to_string(),
                                a.get(1)?.as_str()?.to_string(),
                                a.get(2)?.as_bool()?,
                                a.get(3)?.as_i64()?,
                            ))
                        })
                        .collect()
                })
                .unwrap_or_default();
            expected_rows.sort();
            if got != expected_rows {
                problems.push("bit-exact: some episode's outcome differs".into());
            }
        }
    }

    Ok(problems)
}

/// Audit a run directory against a manifest JSON file (`repro.py::cmd_audit`).
pub fn audit_run(manifest_path: &Path, run_dir: &Path) -> Result<ReproAuditResult> {
    let manifest: Value = serde_json::from_str(
        &fs::read_to_string(manifest_path)
            .with_context(|| format!("read manifest {}", manifest_path.display()))?,
    )?;
    let (receipt, launch, episodes) = receipt_problems(run_dir)?;
    let mut performed = vec![
        "receipt: launch.json, outcome.json, eval.jsonl and its identity are present".to_string(),
    ];
    let mut checks = Vec::new();
    let mut role = None;
    let mut metrics = None;

    if let Some(ref l) = launch {
        performed
            .push("receipt: outcome.json is bound to this run's launch (nonce and sha256)".into());
        performed.push(format!(
            "receipt: totals and {} episode outcomes recompute from eval.jsonl",
            episodes.len()
        ));
        let named = manifest.get("launch").and_then(|ml| ml.get("nonce")) == l.get("nonce");
        role = Some(if named {
            "the run the manifest names".to_string()
        } else {
            "a reproduction".to_string()
        });
        checks = reproduction_problems(&manifest, run_dir, &episodes)?;
        metrics = Some(per_condition_metrics(&episodes));
        performed.push(
            "inputs: binary, adapter source, bundle, liveness digests & scenario hashes".into(),
        );
    }

    let passed = receipt.is_empty() && checks.is_empty();
    Ok(ReproAuditResult {
        run_dir: run_dir.display().to_string(),
        passed,
        role,
        receipt,
        checks,
        performed,
        metrics,
    })
}

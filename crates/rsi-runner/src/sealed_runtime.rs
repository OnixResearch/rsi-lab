//! Native Rust Sealed Runtime Evaluator replacing `python/scripts/sealed_runtime_eval.py`.
//!
//! Provides:
//! - Live-Rust deterministic A/A (`0/N` flips) verification driving `swarm-server`'s
//!   `SwarmServerEngine` (`handle_frame` / UDS protocol) directly in pure Rust!
//! - Production `swarm-server` latency & solo verification client (measuring per-call latency p50/p95
//!   and verifying deterministic state digest / score repeatability across identical replays).
//! - Sealed `prepare` / `report` integrity checks matching `sealed_runtime_eval.py`
//!   (single-use unseal guard, paired `(group, scenario, condition, rep)` verification,
//!   binary & bundle SHA-256 verification).

use anyhow::{Context, Result, bail};
use chrono::Utc;
use rsi_compiler::{ProjectionHead, load_compiled_residual, residual_state_sha256, sha256_file};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;
use swarm_model::adapter::frame::{InFrame, Limits, encode_request};
use swarm_server::{MemoryKind, SwarmServerConfig, SwarmServerEngine};

/// Result of a live-Rust deterministic A/A check against `SwarmServerEngine`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeterministicAaReport {
    pub pairs_checked: usize,
    pub flips: usize,
    pub state_digest_mismatches: usize,
    pub max_score_abs_diff: f64,
    pub deterministic_ok: bool,
    pub latency_ms_mean: f64,
    pub latency_ms_p50: f64,
    pub latency_ms_p95: f64,
    pub memory_kind: String,
    pub teacher_calls: u64,
    pub optimizer_updates: u64,
}

fn send_inprocess_op(
    engine: &SwarmServerEngine,
    req_id: u64,
    op: &str,
    args: &Value,
) -> Result<Value> {
    let req_bytes = encode_request(req_id, op, args, &[])
        .map_err(|e| anyhow::anyhow!("encode_request({op}) failed: {e}"))?;
    let limits = Limits::default();
    let hlen = swarm_model::adapter::frame::HEADER_LEN;
    let req_hdr_arr: &[u8; swarm_model::adapter::frame::HEADER_LEN] = req_bytes[..hlen]
        .try_into()
        .map_err(|_| anyhow::anyhow!("short request header"))?;
    let header = swarm_model::adapter::frame::Header::decode(req_hdr_arr, &limits)
        .map_err(|e| anyhow::anyhow!("decode request header: {e}"))?;
    let meta_end = hlen + header.meta_len as usize;
    let blob_end = meta_end + header.blob_len as usize;
    let in_frame = InFrame::new(
        header,
        req_bytes[hlen..meta_end].to_vec(),
        req_bytes[meta_end..blob_end].to_vec(),
        &limits,
    )
    .map_err(|e| anyhow::anyhow!("InFrame::new: {e}"))?;

    let resp_bytes = engine.handle_frame(in_frame);
    if resp_bytes.len() < hlen {
        bail!(
            "short response frame ({} bytes) for op {op}",
            resp_bytes.len()
        );
    }
    let resp_hdr_arr: &[u8; swarm_model::adapter::frame::HEADER_LEN] = resp_bytes[..hlen]
        .try_into()
        .map_err(|_| anyhow::anyhow!("short response header"))?;
    let resp_hdr = swarm_model::adapter::frame::Header::decode(resp_hdr_arr, &limits)
        .map_err(|e| anyhow::anyhow!("decode response header: {e}"))?;
    let rmeta_end = hlen + resp_hdr.meta_len as usize;
    let rblob_end = rmeta_end + resp_hdr.blob_len as usize;
    let resp_frame = InFrame::new(
        resp_hdr,
        resp_bytes[hlen..rmeta_end].to_vec(),
        resp_bytes[rmeta_end..rblob_end].to_vec(),
        &limits,
    )
    .map_err(|e| anyhow::anyhow!("response InFrame::new: {e}"))?;
    let val: Value = resp_frame
        .meta_as()
        .map_err(|e| anyhow::anyhow!("decode response meta: {e}"))?;
    if let Some(err) = val.get("error") {
        bail!("swarm-server error on {op}: {err}");
    }
    Ok(val.get("result").cloned().unwrap_or(val))
}

/// Run a live-Rust deterministic A/A (`0/N` flips) and latency verification directly against
/// `swarm-server`'s [`SwarmServerEngine`].
pub fn run_swarm_server_aa_check(
    projection_dir: Option<&Path>,
    memory: MemoryKind,
    num_trials: usize,
) -> Result<DeterministicAaReport> {
    if num_trials == 0 {
        bail!("num_trials must be >= 1");
    }
    let cfg = SwarmServerConfig {
        projection_dir: projection_dir.map(Path::to_path_buf),
        memory,
        ..SwarmServerConfig::default()
    };
    let engine_a = SwarmServerEngine::new(cfg.clone())?;
    let engine_b = SwarmServerEngine::new(cfg)?;

    let mut flips = 0usize;
    let mut digest_mismatches = 0usize;
    let mut max_score_diff = 0.0_f64;
    let mut latencies_ms = Vec::with_capacity(num_trials);

    let candidates = json!([
        {"kind": "search_local", "description": "search local shard for target fact", "args": {"fact": "f0"}},
        {"kind": "request_information", "description": "request fact from remote peer", "args": {"fact": "f0", "peer": "a1"}},
        {"kind": "wait", "description": "wait for incoming responses", "args": {}},
        {"kind": "complete", "description": "complete task with gathered facts", "args": {}}
    ]);

    for trial in 0..num_trials {
        let agent_id = format!("aa-agent-{trial}");
        let mut req = (trial as u64) * 16 + 1;
        let t0 = Instant::now();

        let mut run_arm = |eng: &SwarmServerEngine| -> Result<(String, usize, Vec<f64>)> {
            send_inprocess_op(
                eng,
                req,
                "init_state",
                &json!({"agent": agent_id, "epoch": 0, "role": "root"}),
            )?;
            req += 1;
            send_inprocess_op(
                eng,
                req,
                "ingest",
                &json!({
                    "batches": [{
                        "agent": agent_id,
                        "events": [
                            {"offset": 0, "text": format!("task_assigned trial={trial} fact=f0")},
                            {"offset": 1, "text": format!("peer_status trial={trial} remote_ready=true")}
                        ]
                    }]
                }),
            )?;
            req += 1;
            let dig = send_inprocess_op(eng, req, "state_digest", &json!({"agent": agent_id}))?;
            req += 1;
            let snap = send_inprocess_op(eng, req, "snapshot", &json!({"agent": agent_id}))?;
            req += 1;
            let snap_id = snap["id"]
                .as_u64()
                .ok_or_else(|| anyhow::anyhow!("snapshot missing id"))?;
            let score = send_inprocess_op(
                eng,
                req,
                "score_hybrid",
                &json!({"snapshot": snap_id, "candidates": candidates}),
            )?;
            req += 1;
            let _ = send_inprocess_op(eng, req, "release_snapshot", &json!({"snapshot": snap_id}));
            req += 1;
            let _ = send_inprocess_op(eng, req, "drop_state", &json!({"agent": agent_id}));

            let scores_vec: Vec<f64> = score
                .get("scores")
                .or_else(|| score.get("logits"))
                .and_then(Value::as_array)
                .map(|arr| arr.iter().filter_map(Value::as_f64).collect())
                .unwrap_or_default();
            let chosen = scores_vec
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map_or(0, |(i, _)| i);
            let digest = dig["digest"].as_str().unwrap_or("").to_string();
            Ok((digest, chosen, scores_vec))
        };

        let (dig_a, ch_a, sc_a) = run_arm(&engine_a)?;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        latencies_ms.push(elapsed_ms);

        let (dig_b, ch_b, sc_b) = run_arm(&engine_b)?;
        if dig_a != dig_b {
            digest_mismatches += 1;
        }
        if ch_a != ch_b {
            flips += 1;
        }
        for (&x, &y) in sc_a.iter().zip(sc_b.iter()) {
            max_score_diff = max_score_diff.max((x - y).abs());
        }
    }

    latencies_ms.sort_by(|a, b| a.total_cmp(b));
    let mean = latencies_ms.iter().sum::<f64>() / latencies_ms.len() as f64;
    let p50 = latencies_ms[latencies_ms.len() / 2];
    let p95_idx = ((latencies_ms.len() as f64 * 0.95).ceil() as usize)
        .saturating_sub(1)
        .min(latencies_ms.len() - 1);
    let p95 = latencies_ms[p95_idx];

    Ok(DeterministicAaReport {
        pairs_checked: num_trials,
        flips,
        state_digest_mismatches: digest_mismatches,
        max_score_abs_diff: max_score_diff,
        deterministic_ok: flips == 0 && digest_mismatches == 0 && max_score_diff <= 1e-6,
        latency_ms_mean: mean,
        latency_ms_p50: p50,
        latency_ms_p95: p95,
        memory_kind: memory.as_str().to_string(),
        teacher_calls: 0,
        optimizer_updates: 0,
    })
}

/// Live-Rust `swarm-server` production latency, deterministic A/A, and structural solo-invariance
/// benchmark report for a `CandidateBundle` or served bundle.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProdBenchReport {
    pub bundle_dir: String,
    pub projection_dir: String,
    pub projection_sha256: String,
    pub residual_dir: Option<String>,
    pub residual_sha256: Option<String>,
    pub residual_rank: Option<usize>,
    pub aa_check: DeterministicAaReport,
    pub solo_probes_checked: usize,
    pub solo_drift_max_f64: f64,
    pub solo_invariance_ok: bool,
    pub routed_probes_checked: usize,
    pub routed_norm_max_err: f64,
    pub all_checks_ok: bool,
    pub teacher_calls: u64,
    pub optimizer_updates: u64,
}

/// Run a live-Rust `SwarmServerEngine` deterministic A/A + production latency + structural solo
/// invariance benchmark on a `CandidateBundle` (or served bundle directory).
pub fn run_candidate_bundle_prod_bench(
    bundle_dir: &Path,
    residual_dir: Option<&Path>,
    memory: MemoryKind,
    num_trials: usize,
) -> Result<ProdBenchReport> {
    let proj_dir = if bundle_dir
        .join("policy")
        .join("projection.safetensors")
        .is_file()
    {
        bundle_dir.join("policy")
    } else if bundle_dir.join("projection.safetensors").is_file() {
        bundle_dir.to_path_buf()
    } else {
        bail!(
            "no projection.safetensors found in {} or {}/policy",
            bundle_dir.display(),
            bundle_dir.display()
        );
    };
    let proj_sha = sha256_file(&proj_dir.join("projection.safetensors"))?;
    let (proj_head, _meta) = ProjectionHead::load_dir(&proj_dir)?;

    let eff_res_dir = residual_dir.map(Path::to_path_buf).or_else(|| {
        if bundle_dir.join("context_residual.safetensors").is_file() {
            Some(bundle_dir.to_path_buf())
        } else if proj_dir.join("context_residual.safetensors").is_file() {
            Some(proj_dir.clone())
        } else {
            None
        }
    });
    let residual = if let Some(ref rd) = eff_res_dir {
        load_compiled_residual(rd, None)?
    } else {
        None
    };
    let residual_sha = if let Some(ref r) = residual {
        Some(residual_state_sha256(r)?)
    } else {
        None
    };
    let residual_rank = residual.as_ref().map(|r| r.rank);

    let aa_check = run_swarm_server_aa_check(Some(&proj_dir), memory, num_trials)?;

    // Structural solo invariance + routed unit-norm verification across 16 deterministic probes
    let solo_probes = 16usize;
    let mut solo_drift_max_f64 = 0.0_f64;
    let mut routed_probes = 0usize;
    let mut routed_norm_max_err = 0.0_f64;
    let fdim = proj_head.feature_dim();

    for i in 0..solo_probes {
        let feat =
            crate::backend::deterministic_unit_vec("prod_bench_probe", &format!("p{i}"), fdim);
        let z0 = proj_head.project_f32(&feat)?;
        if let Some(ref res) = residual {
            let z_solo = res.forward_f32(&z0, None)?;
            for (&a, &b) in z0.iter().zip(z_solo.iter()) {
                let d = ((a as f64) - (b as f64)).abs();
                if d > solo_drift_max_f64 {
                    solo_drift_max_f64 = d;
                }
            }
            for route in &res.routes {
                let z_r = res.forward_f32(&z0, Some(route))?;
                let norm = z_r
                    .iter()
                    .map(|&x| (x as f64) * (x as f64))
                    .sum::<f64>()
                    .sqrt();
                routed_norm_max_err = routed_norm_max_err.max((norm - 1.0).abs());
                routed_probes += 1;
            }
        }
    }

    let solo_invariance_ok = solo_drift_max_f64 == 0.0;
    let all_checks_ok =
        aa_check.deterministic_ok && solo_invariance_ok && routed_norm_max_err < 1e-4;

    Ok(ProdBenchReport {
        bundle_dir: bundle_dir.display().to_string(),
        projection_dir: proj_dir.display().to_string(),
        projection_sha256: proj_sha,
        residual_dir: eff_res_dir.map(|p| p.display().to_string()),
        residual_sha256: residual_sha,
        residual_rank,
        aa_check,
        solo_probes_checked: solo_probes,
        solo_drift_max_f64,
        solo_invariance_ok,
        routed_probes_checked: routed_probes,
        routed_norm_max_err,
        all_checks_ok,
        teacher_calls: 0,
        optimizer_updates: 0,
    })
}

/// Configuration for sealing a paired runtime evaluation plan (`sealed_runtime_eval.py::prepare`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SealedPlanSpec {
    pub root: PathBuf,
    pub baseline_bin: PathBuf,
    pub candidate_bin: PathBuf,
    pub bundle_dir: PathBuf,
    #[serde(default)]
    pub candidate_bundle_dir: Option<PathBuf>,
    pub repeats: usize,
    pub allow_aa_control: bool,
    pub deterministic_eval: bool,
    pub groups: BTreeMap<String, SealedGroupSpec>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SealedGroupSpec {
    pub conditions: Vec<String>,
    pub scenarios: Vec<SealedScenarioRef>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SealedScenarioRef {
    pub name: String,
    pub path: String,
    pub sha256: String,
}

/// Irreversibly write a sealed runtime plan (`plan.json`), refusing to overwrite an existing seal.
pub fn prepare_sealed_plan(spec: &SealedPlanSpec) -> Result<Value> {
    let plan_path = spec.root.join("plan.json");
    if plan_path.exists() {
        bail!(
            "sealed plan already exists at {} (immutable)",
            plan_path.display()
        );
    }
    fs::create_dir_all(&spec.root)?;
    let base_sha = sha256_file(&spec.baseline_bin)?;
    let cand_sha = sha256_file(&spec.candidate_bin)?;
    let bundle_sha = sha256_file(&spec.bundle_dir.join("bundle.json"))?;
    let cand_bundle_sha = if let Some(ref cb) = spec.candidate_bundle_dir {
        Some(sha256_file(&cb.join("bundle.json"))?)
    } else {
        None
    };

    if spec.allow_aa_control && (base_sha != cand_sha || cand_bundle_sha.is_some()) {
        bail!("allow_aa_control requires identical baseline/candidate binaries and bundles");
    }

    let mut order = Vec::new();
    for (idx, group) in spec.groups.keys().enumerate() {
        if idx % 2 == 0 {
            order.push(json!([group, "baseline"]));
            order.push(json!([group, "candidate"]));
        } else {
            order.push(json!([group, "candidate"]));
            order.push(json!([group, "baseline"]));
        }
    }

    let plan = json!({
        "format": "rwkv-clm-sealed-runtime-eval/1",
        "created_at": Utc::now().to_rfc3339(),
        "run_kind": if spec.allow_aa_control { "aa_control" } else { "paired_candidate" },
        "repeats": spec.repeats,
        "deterministic_eval": spec.deterministic_eval,
        "arms": {
            "baseline": {"binary": spec.baseline_bin.display().to_string(), "sha256": base_sha},
            "candidate": {"binary": spec.candidate_bin.display().to_string(), "sha256": cand_sha},
        },
        "bundle": {"path": spec.bundle_dir.display().to_string(), "bundle_json_sha256": bundle_sha},
        "candidate_bundle": spec.candidate_bundle_dir.as_ref().map(|p| json!({
            "path": p.display().to_string(),
            "bundle_json_sha256": cand_bundle_sha,
        })),
        "groups": spec.groups,
        "order": order,
    });
    fs::write(&plan_path, serde_json::to_string_pretty(&plan)? + "\n")?;
    Ok(plan)
}

/// Unseal and verify a completed sealed runtime evaluation (`sealed_runtime_eval.py::report`),
/// enforcing single-use unseal (`report.json` cannot already exist) and full binary/adapter/pairing parity.
pub fn report_sealed_eval(root: &Path) -> Result<Value> {
    let report_path = root.join("report.json");
    if report_path.exists() {
        bail!(
            "already unsealed: {} exists (final evaluation can only be reported once)",
            report_path.display()
        );
    }
    let plan_path = root.join("plan.json");
    let plan: Value = serde_json::from_str(&fs::read_to_string(&plan_path)?)?;
    let plan_sha = sha256_file(&plan_path)?;

    let complete_path = root.join("run-complete.json");
    let complete: Value =
        serde_json::from_str(&fs::read_to_string(&complete_path).with_context(|| {
            format!("missing run-complete.json at {}", complete_path.display())
        })?)?;
    if complete.get("plan_sha256").and_then(Value::as_str) != Some(plan_sha.as_str()) {
        bail!("plan.json differs from completed run-complete.json");
    }

    let repeats = plan["repeats"].as_u64().unwrap_or(1) as usize;
    let det_eval = plan["deterministic_eval"].as_bool().unwrap_or(false);
    let groups = plan["groups"]
        .as_object()
        .ok_or_else(|| anyhow::anyhow!("plan.json missing groups"))?;

    let mut adapter_sources = BTreeSet::new();
    let mut rows: BTreeMap<(String, String, String, usize, String), Value> = BTreeMap::new();
    let mut files = BTreeMap::new();

    for (group, entry) in groups {
        let conditions: Vec<String> = entry["conditions"]
            .as_array()
            .map(|a| {
                a.iter()
                    .filter_map(|v| v.as_str().map(str::to_string))
                    .collect()
            })
            .unwrap_or_default();
        let scenarios: Vec<String> = entry["scenarios"]
            .as_array()
            .map(|a| {
                a.iter()
                    .filter_map(|v| v.get("name").and_then(Value::as_str).map(str::to_string))
                    .collect()
            })
            .unwrap_or_default();
        let expected: BTreeSet<(String, String)> = scenarios
            .iter()
            .flat_map(|s| conditions.iter().map(move |c| (s.clone(), c.clone())))
            .collect();

        for arm in ["baseline", "candidate"] {
            let want_bin_sha = plan["arms"][arm]["sha256"].as_str().unwrap_or("");
            for rep in 0..repeats {
                let folder = root
                    .join("results")
                    .join(arm)
                    .join(group)
                    .join(format!("rep-{rep}"));
                let marker = fs::read_to_string(folder.join("swarm.sha256"))?
                    .split_whitespace()
                    .next()
                    .unwrap_or("")
                    .to_string();
                if marker != want_bin_sha {
                    bail!(
                        "wrong runtime binary in {}: {marker} != {want_bin_sha}",
                        folder.display()
                    );
                }
                let info_path = folder.join("adapter_info.json");
                let info: Value = serde_json::from_str(&fs::read_to_string(&info_path)?)?;
                let src_sha = info
                    .get("adapter_source_sha256")
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        anyhow::anyhow!("missing adapter_source_sha256 in {}", info_path.display())
                    })?;
                if src_sha.len() != 64 {
                    bail!("invalid adapter_source_sha256 in {}", info_path.display());
                }
                adapter_sources.insert(src_sha.to_string());
                if det_eval
                    && info.get("deterministic_ingest").and_then(Value::as_bool) != Some(true)
                {
                    bail!(
                        "{arm} adapter_info missing deterministic_ingest=true in {}",
                        folder.display()
                    );
                }
                files.insert(
                    info_path
                        .strip_prefix(root)
                        .unwrap_or(&info_path)
                        .display()
                        .to_string(),
                    sha256_file(&info_path)?,
                );

                let eval_path = folder.join("eval.jsonl");
                let raw_eval = fs::read_to_string(&eval_path)?;
                let mut by_key: BTreeMap<(String, String), Value> = BTreeMap::new();
                let mut line_count = 0usize;
                for line in raw_eval.lines() {
                    if line.trim().is_empty() {
                        continue;
                    }
                    line_count += 1;
                    let r: Value = serde_json::from_str(line)?;
                    let ep = r["episode"].as_str().unwrap_or("").to_string();
                    let cond = r["condition"].as_str().unwrap_or("").to_string();
                    by_key.insert((ep, cond), r);
                }
                let actual_keys: BTreeSet<(String, String)> = by_key.keys().cloned().collect();
                if line_count != expected.len() || actual_keys != expected {
                    bail!(
                        "missing, duplicate, or unexpected episodes in {}",
                        eval_path.display()
                    );
                }
                files.insert(
                    eval_path
                        .strip_prefix(root)
                        .unwrap_or(&eval_path)
                        .display()
                        .to_string(),
                    sha256_file(&eval_path)?,
                );
                for ((ep, cond), r) in by_key {
                    rows.insert((group.clone(), ep, cond, rep, arm.to_string()), r);
                }
            }
        }
    }

    if adapter_sources.len() != 1 {
        bail!("baseline and candidate used different scorer sources: {adapter_sources:?}");
    }

    let mut metrics = serde_json::Map::new();
    let mut matched_pairs = 0usize;

    for (group, entry) in groups {
        let conditions: Vec<String> = entry["conditions"]
            .as_array()
            .map(|a| {
                a.iter()
                    .filter_map(|v| v.as_str().map(str::to_string))
                    .collect()
            })
            .unwrap_or_default();
        let scenarios: Vec<String> = entry["scenarios"]
            .as_array()
            .map(|a| {
                a.iter()
                    .filter_map(|v| v.get("name").and_then(Value::as_str).map(str::to_string))
                    .collect()
            })
            .unwrap_or_default();

        for cond in &conditions {
            let mut paired = Vec::new();
            for s in &scenarios {
                for rep in 0..repeats {
                    let b = &rows[&(
                        group.clone(),
                        s.clone(),
                        cond.clone(),
                        rep,
                        "baseline".to_string(),
                    )];
                    let c = &rows[&(
                        group.clone(),
                        s.clone(),
                        cond.clone(),
                        rep,
                        "candidate".to_string(),
                    )];
                    if b["episode_hash"] != c["episode_hash"] || b["tasks"] != c["tasks"] {
                        bail!("unpaired scenario: {group}/{s}/{cond}/{rep}");
                    }
                    paired.push((b, c));
                }
            }
            matched_pairs += paired.len();

            let arm_stats = |idx: usize| -> Value {
                let n = paired.len().max(1) as f64;
                let items: Vec<&Value> = paired
                    .iter()
                    .map(|p| if idx == 0 { p.0 } else { p.1 })
                    .collect();
                let successes = items
                    .iter()
                    .filter(|r| r["success"].as_bool().unwrap_or(false))
                    .count();
                let tasks_correct: i64 = items
                    .iter()
                    .map(|r| r["tasks_correct"].as_i64().unwrap_or(0))
                    .sum();
                let tasks_total: i64 = items.iter().map(|r| r["tasks"].as_i64().unwrap_or(0)).sum();
                let errors = items
                    .iter()
                    .filter(|r| !r.get("error").unwrap_or(&Value::Null).is_null())
                    .count();
                let timed_out = items
                    .iter()
                    .filter(|r| r["timed_out"].as_bool().unwrap_or(false))
                    .count();
                let mean_elapsed_ms: f64 = items
                    .iter()
                    .map(|r| r["elapsed_ms"].as_f64().unwrap_or(0.0))
                    .sum::<f64>()
                    / n;
                json!({
                    "successes": successes,
                    "tasks_correct": tasks_correct,
                    "tasks_total": tasks_total,
                    "errors": errors,
                    "timed_out": timed_out,
                    "mean_elapsed_ms": mean_elapsed_ms,
                })
            };

            let gains = paired
                .iter()
                .filter(|(b, c)| {
                    !b["success"].as_bool().unwrap_or(false)
                        && c["success"].as_bool().unwrap_or(false)
                })
                .count();
            let losses = paired
                .iter()
                .filter(|(b, c)| {
                    b["success"].as_bool().unwrap_or(false)
                        && !c["success"].as_bool().unwrap_or(false)
                })
                .count();
            let task_delta: i64 = paired
                .iter()
                .map(|(b, c)| {
                    c["tasks_correct"].as_i64().unwrap_or(0)
                        - b["tasks_correct"].as_i64().unwrap_or(0)
                })
                .sum();

            metrics.insert(
                format!("{group}/{cond}"),
                json!({
                    "pairs": paired.len(),
                    "baseline": arm_stats(0),
                    "candidate": arm_stats(1),
                    "paired_success_gains": gains,
                    "paired_success_losses": losses,
                    "paired_task_delta": task_delta,
                }),
            );
        }
    }

    let result = json!({
        "unsealed_at": Utc::now().to_rfc3339(),
        "plan_sha256": plan_sha,
        "episode_files": files,
        "adapter_source_sha256": adapter_sources.into_iter().next().unwrap_or_default(),
        "run_kind": plan.get("run_kind"),
        "deterministic_eval": det_eval,
        "matched_pairs": matched_pairs,
        "groups": metrics,
        "selection": "none: sealed final test was not used to choose model, head, or runtime",
    });
    fs::write(&report_path, serde_json::to_string_pretty(&result)? + "\n")?;
    Ok(result)
}

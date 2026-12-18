//! Native Rust Trace Ordering Checker & `trace-lab` Timing Trace Exporter replacing
//! `python/scripts/trace_ordering.py`.
//!
//! 1. Exact port of `trace_ordering.py`: verifies `decision_before_ingest`,
//!    `ingest_offsets_not_increasing`, and `replay_text_mismatch` on real JSONL trace files.
//! 2. `swarm-core` decision/tool timing trace exporter compatible with `trace-lab`'s
//!    `validate-swarm-core-timing` schema (monotonic timestamps, causal decision/tool spans,
//!    latency summaries, and canonical SHA-256 receipt).

use crate::backend::canonical_digest;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::path::{Path, PathBuf};

pub const SWARM_CORE_TIMING_SCHEMA: &str = "trace-lab.swarm-core-timing/1";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TraceOrderingReport {
    pub files: usize,
    pub count: usize,
    pub violations: Vec<String>,
}

/// Exact port of `python/scripts/trace_ordering.py::check_file`.
pub fn check_trace_file(path: &Path) -> Result<Vec<String>> {
    let raw = fs::read(path).with_context(|| format!("read trace file {}", path.display()))?;
    let content = String::from_utf8_lossy(&raw);
    Ok(check_trace_str(&content, &path.display().to_string()))
}

/// Pure in-memory checker matching `trace_ordering.py::check_file` line-for-line.
pub fn check_trace_str(content: &str, label: &str) -> Vec<String> {
    let mut problems = Vec::new();
    let mut seen_offsets: HashMap<(String, i64, u64), i64> = HashMap::new();
    let mut run_id: HashMap<String, u64> = HashMap::new();
    let mut texts: HashMap<(String, i64, i64, u64), Option<String>> = HashMap::new();

    for (idx, line) in content.lines().enumerate() {
        let lineno = idx + 1;
        if !line.contains("\"event\"") {
            continue;
        }
        let Ok(e) = serde_json::from_str::<Value>(line) else {
            continue;
        };
        let Some(obj) = e.as_object() else {
            continue;
        };
        let event = obj.get("event").and_then(Value::as_str);
        let agent = obj.get("agent").and_then(Value::as_str);

        if event == Some("agent_started")
            && let Some(ag) = agent
        {
            *run_id.entry(ag.to_string()).or_insert(0) += 1;
            continue;
        }

        if event == Some("ingest")
            && let Some(ag) = agent
        {
            let offset = obj.get("offset").and_then(Value::as_i64);
            let epoch = obj.get("epoch").and_then(Value::as_i64);
            let text = obj.get("text").and_then(Value::as_str).map(str::to_string);
            let replay = obj.get("replay").and_then(Value::as_bool).unwrap_or(false);
            if let (Some(off), Some(ep)) = (offset, epoch) {
                let rid = *run_id.get(ag).unwrap_or(&0);
                let key_id = (ag.to_string(), ep, rid);
                let previous = *seen_offsets.get(&key_id).unwrap_or(&-1);
                if off <= previous && !replay {
                    problems.push(format!(
                        "{label}:{lineno}: ingest offset {off} for {ag} after {previous}"
                    ));
                }
                seen_offsets.insert(key_id, previous.max(off));
                let tkey = (ag.to_string(), ep, off, rid);
                if let Some(prev_text) = texts.get(&tkey) {
                    if *prev_text != text {
                        problems.push(format!(
                            "{label}:{lineno}: ingest offset {off} of {ag} changed text"
                        ));
                    }
                } else {
                    texts.insert(tkey, text);
                }
            }
        } else if event == Some("decision")
            && let Some(ag) = agent
        {
            let snap = obj.get("snapshot").and_then(Value::as_object);
            let offset = snap.and_then(|s| s.get("offset")).and_then(Value::as_i64);
            let epoch = snap
                .and_then(|s| s.get("epoch"))
                .and_then(Value::as_i64)
                .unwrap_or(0);
            if let Some(off) = offset
                && off > 0
            {
                let rid = *run_id.get(ag).unwrap_or(&0);
                let written = *seen_offsets
                    .get(&(ag.to_string(), epoch, rid))
                    .unwrap_or(&-1);
                if written < off - 1 {
                    problems.push(format!(
                        "{label}:{lineno}: decision on snapshot {off} of {ag} but only {} ingests written",
                        written + 1
                    ));
                }
            }
        }
    }

    problems
}

fn collect_jsonl_files(root: &Path, out: &mut BTreeSet<PathBuf>) -> Result<()> {
    if root.is_file() {
        if root.extension().and_then(|s| s.to_str()) == Some("jsonl") {
            out.insert(root.to_path_buf());
        }
        return Ok(());
    }
    if !root.is_dir() {
        return Ok(());
    }
    for entry in fs::read_dir(root)? {
        let entry = entry?;
        let p = entry.path();
        if p.is_dir() {
            collect_jsonl_files(&p, out)?;
        } else if p.extension().and_then(|s| s.to_str()) == Some("jsonl") {
            out.insert(p);
        }
    }
    Ok(())
}

/// Check all `.jsonl` files under `roots` (optionally capped to `limit`), matching `trace_ordering.py`.
pub fn check_trace_roots(roots: &[PathBuf], limit: Option<usize>) -> Result<TraceOrderingReport> {
    let mut files_set = BTreeSet::new();
    for root in roots {
        collect_jsonl_files(root, &mut files_set)?;
    }
    let mut files: Vec<PathBuf> = files_set.into_iter().collect();
    if let Some(lim) = limit
        && lim > 0
        && files.len() > lim
    {
        files.truncate(lim);
    }
    let mut violations = Vec::new();
    for f in &files {
        violations.extend(check_trace_file(f)?);
    }
    let count = violations.len();
    Ok(TraceOrderingReport {
        files: files.len(),
        count,
        violations: violations.into_iter().take(50).collect(),
    })
}

/// Normalized `swarm-core` decision/tool timing record compatible with `trace-lab`'s
/// `validate-swarm-core-timing`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TimingSpanRecord {
    pub seq: usize,
    pub agent: String,
    pub event_kind: String,
    pub epoch: i64,
    pub offset: i64,
    pub start_ms: u64,
    pub end_ms: u64,
    pub duration_ms: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_or_action: Option<String>,
}

/// Exported `swarm-core` timing trace document validated against `validate-swarm-core-timing`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SwarmCoreTimingExport {
    pub schema_version: String,
    pub source_file: String,
    pub total_spans: usize,
    pub decision_spans: usize,
    pub tool_spans: usize,
    pub ordering_violations: Vec<String>,
    pub timing_violations: Vec<String>,
    pub monotonic_ok: bool,
    pub valid: bool,
    pub total_decision_ms: u64,
    pub total_tool_ms: u64,
    pub spans: Vec<TimingSpanRecord>,
    pub receipt_sha256: String,
}

/// Parse a `swarm-core` JSONL trace and export a validated `trace-lab` timing trace artifact.
pub fn export_swarm_core_timing(trace_path: &Path) -> Result<SwarmCoreTimingExport> {
    let raw = fs::read_to_string(trace_path)
        .with_context(|| format!("read trace file {}", trace_path.display()))?;
    export_swarm_core_timing_str(&raw, &trace_path.display().to_string())
}

pub fn export_swarm_core_timing_str(
    content: &str,
    source_label: &str,
) -> Result<SwarmCoreTimingExport> {
    let ordering_violations = check_trace_str(content, source_label);
    let mut timing_violations = Vec::new();
    let mut spans = Vec::new();
    let mut last_ts_by_agent: HashMap<String, u64> = HashMap::new();
    let mut decision_spans = 0usize;
    let mut tool_spans = 0usize;
    let mut total_decision_ms = 0u64;
    let mut total_tool_ms = 0u64;

    for (idx, line) in content.lines().enumerate() {
        let lineno = idx + 1;
        if line.trim().is_empty() {
            continue;
        }
        let Ok(val) = serde_json::from_str::<Value>(line) else {
            continue;
        };
        let Some(obj) = val.as_object() else {
            continue;
        };
        let Some(event) = obj.get("event").and_then(Value::as_str) else {
            continue;
        };
        if !matches!(
            event,
            "decision" | "tool_call" | "tool_done" | "search_local" | "fetch_evidence" | "ingest"
        ) {
            continue;
        }
        let agent = obj
            .get("agent")
            .and_then(Value::as_str)
            .unwrap_or("unknown")
            .to_string();
        let start_ms = obj
            .get("start_ms")
            .or_else(|| obj.get("t_ms"))
            .or_else(|| obj.get("timestamp_ms"))
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let duration_ms = obj
            .get("duration_ms")
            .or_else(|| obj.get("elapsed_ms"))
            .or_else(|| obj.get("latency_ms"))
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let end_ms = obj
            .get("end_ms")
            .and_then(Value::as_u64)
            .unwrap_or_else(|| start_ms.saturating_add(duration_ms));

        if end_ms < start_ms {
            timing_violations.push(format!(
                "{source_label}:{lineno}: end_ms ({end_ms}) < start_ms ({start_ms}) for {agent}/{event}"
            ));
        }
        if let Some(&prev) = last_ts_by_agent.get(&agent)
            && start_ms < prev
        {
            timing_violations.push(format!(
                "{source_label}:{lineno}: non-monotonic start_ms ({start_ms} < {prev}) for agent {agent}"
            ));
        }
        last_ts_by_agent.insert(agent.clone(), end_ms.max(start_ms));

        let epoch = obj
            .get("epoch")
            .or_else(|| obj.get("snapshot").and_then(|s| s.get("epoch")))
            .and_then(Value::as_i64)
            .unwrap_or(0);
        let offset = obj
            .get("offset")
            .or_else(|| obj.get("snapshot").and_then(|s| s.get("offset")))
            .and_then(Value::as_i64)
            .unwrap_or(0);
        let tool_or_action = obj
            .get("chosen_kind")
            .or_else(|| obj.get("action"))
            .or_else(|| obj.get("tool"))
            .and_then(Value::as_str)
            .map(str::to_string);

        let eff_dur = end_ms.saturating_sub(start_ms);
        if event == "decision" {
            decision_spans += 1;
            total_decision_ms += eff_dur;
        } else if event != "ingest" {
            tool_spans += 1;
            total_tool_ms += eff_dur;
        }

        spans.push(TimingSpanRecord {
            seq: spans.len(),
            agent,
            event_kind: event.to_string(),
            epoch,
            offset,
            start_ms,
            end_ms,
            duration_ms: eff_dur,
            tool_or_action,
        });
    }

    let monotonic_ok = timing_violations.is_empty();
    let valid = ordering_violations.is_empty() && monotonic_ok;
    let receipt_sha256 = canonical_digest(&json!({
        "schema_version": SWARM_CORE_TIMING_SCHEMA,
        "total_spans": spans.len(),
        "decision_spans": decision_spans,
        "tool_spans": tool_spans,
        "valid": valid,
        "spans": &spans,
    }));

    Ok(SwarmCoreTimingExport {
        schema_version: SWARM_CORE_TIMING_SCHEMA.to_string(),
        source_file: source_label.to_string(),
        total_spans: spans.len(),
        decision_spans,
        tool_spans,
        ordering_violations,
        timing_violations,
        monotonic_ok,
        valid,
        total_decision_ms,
        total_tool_ms,
        spans,
        receipt_sha256,
    })
}

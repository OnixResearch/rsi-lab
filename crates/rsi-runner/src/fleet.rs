//! Native Rust 3-Spark Fleet Dispatch & VAL Merger replacing
//! `python/scripts/spark_fleet_replication.py` and `python/scripts/spark_fleet_candidates.py`.
//!
//! Features:
//! - Deterministic shard partitioning across configured hosts (`gb10-node-2`, `gb10-node-1`, `gb10-node-3`).
//! - SSH command builder wrapping remote execution in `systemd-run --user --scope -p MemoryMax=48G -p MemorySwapMax=0`
//!   (and `--wait --collect` service custody mode) invoking the native `rsi-run` binary.
//! - Pre-launch GPU PID inspection (allowing incumbent `mesh-llm`), incumbent container state checking,
//!   and per-host cumulative phase-chain custody verification (`RESOURCE-*.json`).
//! - Dry-run / fixture-replay execution and aggregate-only VAL shard merger computing exact stratified
//!   paired test (`rsi_governance::stats::stratified_exact_paired_test`), CMH (`cmh_stratified_paired_test`),
//!   Holm-Bonferroni (`holm_bonferroni`), and strict `0/N` solo regression gate — with **ZERO VAL trajectory reads**!

use anyhow::{Context, Result, bail};
use rsi_compiler::sha256_file;
use rsi_governance::stats::{
    cmh_stratified_paired_test, holm_bonferroni, paired_mcnemar_exact, stratified_exact_paired_test,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

/// Authorized DGX Spark fleet hosts.
pub const ALLOWED_SPARK_HOSTS: [&str; 3] = ["gb10-node-2", "gb10-node-1", "gb10-node-3"];
/// Default incumbent GPU daemons tolerated before/after worker execution.
pub const DEFAULT_INCUMBENT_GPU_DAEMONS: [&str; 1] = ["mesh-llm"];
/// Default 8-cohort shard layout matching `spark_fleet_replication.py`.
pub const DEFAULT_VAL_SHARDS_8: [&str; 3] =
    ["gb10-node-2:0,1,2", "gb10-node-1:3,4,5", "gb10-node-3:6,7"];
/// Mandatory worker budgets (seconds).
pub const DEFAULT_DEV_BUDGET_SECONDS: f64 = 1800.0;
pub const DEFAULT_VAL_BUDGET_SECONDS: f64 = 3600.0;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct HostShard {
    pub host: String,
    pub indices: Vec<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CandidateShard {
    pub host: String,
    pub slots: Vec<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct GpuComputeApp {
    pub pid: u64,
    pub process_name: String,
    pub used_memory: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerifiedPhaseReceipt {
    pub phase: String,
    pub host: String,
    pub elapsed_seconds: f64,
    pub incumbent: String,
    pub gpu_pids_before: Vec<u64>,
    pub gpu_pids_after: Vec<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FleetCustodySummary {
    pub hosts: Vec<String>,
    pub host_count: usize,
    pub model_worker_seconds_total: f64,
    pub budget_seconds_total: f64,
    pub budget_exceeded: bool,
    pub per_host_worker_seconds: BTreeMap<String, f64>,
    pub per_host_phases: BTreeMap<String, Vec<String>>,
    pub wall_clock_max_host_seconds: f64,
    pub effective_parallel_speedup: f64,
    pub incumbents: BTreeMap<String, String>,
    pub phases: Vec<VerifiedPhaseReceipt>,
    pub receipt_sha256: BTreeMap<String, String>,
}

/// Configuration for building an SSH + `systemd-run` dispatch command to a Spark host.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SparkSshDispatchConfig {
    pub host: String,
    pub unit_name: String,
    pub working_dir: PathBuf,
    pub remote_bin: String,
    pub args: Vec<String>,
    pub memory_max: String,
    pub memory_swap_max: String,
    pub runtime_max_sec: u64,
    pub network_isolated: bool,
    pub use_scope: bool,
}

impl SparkSshDispatchConfig {
    pub fn for_rsi_run(
        host: impl Into<String>,
        unit_name: impl Into<String>,
        working_dir: impl Into<PathBuf>,
        args: Vec<String>,
        runtime_max_sec: u64,
    ) -> Self {
        Self {
            host: host.into(),
            unit_name: unit_name.into(),
            working_dir: working_dir.into(),
            remote_bin: "rsi-run".to_string(),
            args,
            memory_max: "48G".to_string(),
            memory_swap_max: "0".to_string(),
            runtime_max_sec,
            network_isolated: true,
            use_scope: true,
        }
    }
}

/// Parse a comma-separated list of unique non-negative integers.
pub fn parse_int_csv(raw: &str) -> Result<Vec<usize>> {
    let parts: Vec<&str> = raw
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    if parts.is_empty() {
        bail!("invalid integer CSV list: {raw:?}");
    }
    let mut vals = Vec::with_capacity(parts.len());
    let mut seen = BTreeSet::new();
    for p in parts {
        if !p.chars().all(|c| c.is_ascii_digit()) {
            bail!("invalid integer CSV list: {raw:?}");
        }
        let v: usize = p.parse()?;
        if !seen.insert(v) {
            bail!("duplicate index in CSV list: {raw:?}");
        }
        vals.push(v);
    }
    Ok(vals)
}

/// Default deterministic shard specs across the 3 DGX Sparks.
pub fn default_shard_specs(total_items: usize) -> Result<Vec<String>> {
    if total_items == 0 {
        bail!("total_items must be positive, got 0");
    }
    if total_items == 8 {
        return Ok(DEFAULT_VAL_SHARDS_8.iter().map(|s| s.to_string()).collect());
    }
    let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); ALLOWED_SPARK_HOSTS.len()];
    let base = total_items / ALLOWED_SPARK_HOSTS.len();
    let rem = total_items % ALLOWED_SPARK_HOSTS.len();
    let mut cursor = 0usize;
    for (host_idx, bucket) in buckets.iter_mut().enumerate() {
        let count = base + usize::from(host_idx < rem);
        *bucket = (cursor..cursor + count).collect();
        cursor += count;
    }
    Ok(ALLOWED_SPARK_HOSTS
        .iter()
        .zip(buckets)
        .filter(|(_, idxs)| !idxs.is_empty())
        .map(|(host, idxs)| {
            let csv = idxs
                .iter()
                .map(|i| i.to_string())
                .collect::<Vec<_>>()
                .join(",");
            format!("{host}:{csv}")
        })
        .collect())
}

/// Parse and validate host shard specs covering `0..total_items` exactly once.
pub fn parse_shard_specs(total_items: usize, specs: Option<&[String]>) -> Result<Vec<HostShard>> {
    let effective: Vec<String> = match specs {
        Some(s) if !s.is_empty() => s.to_vec(),
        _ => default_shard_specs(total_items)?,
    };
    if effective.is_empty() || effective.len() > ALLOWED_SPARK_HOSTS.len() {
        bail!(
            "expected 1..={} shard specs, got {}",
            ALLOWED_SPARK_HOSTS.len(),
            effective.len()
        );
    }
    let mut out = Vec::with_capacity(effective.len());
    let mut seen_hosts = BTreeSet::new();
    let mut covered = Vec::new();

    for spec in &effective {
        let Some((raw_host, raw_indices)) = spec.split_once(':') else {
            bail!("invalid shard spec (missing ':'): {spec:?}");
        };
        let host = raw_host.trim();
        if !ALLOWED_SPARK_HOSTS.contains(&host) {
            bail!("unauthorized Spark host in shard spec: {spec:?}");
        }
        if !seen_hosts.insert(host.to_string()) {
            bail!("duplicate Spark host in shard specs: {host}");
        }
        let mut indices = parse_int_csv(raw_indices)?;
        indices.sort_unstable();
        if indices.iter().any(|&idx| idx >= total_items) {
            bail!("shard index out of range 0..{total_items}: {spec:?}");
        }
        covered.extend_from_slice(&indices);
        out.push(HostShard {
            host: host.to_string(),
            indices,
        });
    }

    covered.sort_unstable();
    let expected: Vec<usize> = (0..total_items).collect();
    if covered != expected {
        bail!("shard specs do not partition 0..{total_items} exactly once: {effective:?}");
    }
    Ok(out)
}

/// Default round-robin candidate slot shards across `ALLOWED_SPARK_HOSTS`.
pub fn default_candidate_shards(compiled_slots: &[usize]) -> Result<Vec<CandidateShard>> {
    if compiled_slots.is_empty() {
        bail!("compiled_slots must not be empty");
    }
    let mut buckets: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (i, &slot) in compiled_slots.iter().enumerate() {
        let host = ALLOWED_SPARK_HOSTS[i % ALLOWED_SPARK_HOSTS.len()];
        buckets.entry(host).or_default().push(slot);
    }
    Ok(ALLOWED_SPARK_HOSTS
        .iter()
        .filter_map(|&h| {
            buckets.remove(h).map(|slots| CandidateShard {
                host: h.to_string(),
                slots,
            })
        })
        .collect())
}

/// Shell-escape a single POSIX argument safely.
pub fn shell_quote(arg: &str) -> String {
    if !arg.is_empty()
        && arg.chars().all(|c| {
            c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.' | '/' | ':' | '=' | ',')
        })
    {
        return arg.to_string();
    }
    format!("'{}'", arg.replace('\'', "'\"'\"'"))
}

fn validate_memory_max(memory_max: &str) -> Result<()> {
    let trimmed = memory_max.trim();
    let Some(num_str) = trimmed.strip_suffix('G') else {
        bail!("MemoryMax must be specified in GiB (e.g. '48G'), got {memory_max:?}");
    };
    let gib: u64 = num_str
        .parse()
        .map_err(|_| anyhow::anyhow!("invalid MemoryMax GiB value: {memory_max:?}"))?;
    if gib == 0 || gib > 48 {
        bail!("MemoryMax must be in 1G..=48G to protect DGX Spark hosts, got {memory_max:?}");
    }
    Ok(())
}

/// Build the exact SSH argv vector wrapping remote execution in
/// `systemd-run --user --scope -p MemoryMax=48G -p MemorySwapMax=0`
/// (with optional `unshare --user --map-root-user --net` isolation).
pub fn build_ssh_dispatch_argv(cfg: &SparkSshDispatchConfig) -> Result<Vec<String>> {
    if !ALLOWED_SPARK_HOSTS.contains(&cfg.host.as_str()) {
        bail!("unauthorized Spark host: {:?}", cfg.host);
    }
    validate_memory_max(&cfg.memory_max)?;
    if cfg.memory_swap_max != "0" {
        bail!("MemorySwapMax must be 0 to prevent swap thrash on DGX Sparks");
    }

    let mut remote_parts: Vec<String> = vec!["systemd-run".into(), "--user".into()];
    if cfg.use_scope {
        remote_parts.push("--scope".into());
    } else {
        remote_parts.push("--wait".into());
        remote_parts.push("--collect".into());
        remote_parts.push("--service-type=exec".into());
    }
    remote_parts.push(format!("--unit={}", cfg.unit_name));
    remote_parts.push("-p".into());
    remote_parts.push(format!("MemoryMax={}", cfg.memory_max));
    remote_parts.push("-p".into());
    remote_parts.push(format!("MemorySwapMax={}", cfg.memory_swap_max));
    remote_parts.push("-p".into());
    remote_parts.push("TasksMax=256".into());
    if !cfg.use_scope && cfg.runtime_max_sec > 0 {
        remote_parts.push("-p".into());
        remote_parts.push(format!("RuntimeMaxSec={}", cfg.runtime_max_sec));
    }
    remote_parts.push("-p".into());
    remote_parts.push(format!("WorkingDirectory={}", cfg.working_dir.display()));
    if cfg.network_isolated {
        remote_parts.push("unshare".into());
        remote_parts.push("--user".into());
        remote_parts.push("--map-root-user".into());
        remote_parts.push("--net".into());
    }
    remote_parts.push(cfg.remote_bin.clone());
    remote_parts.extend(cfg.args.iter().cloned());

    let remote_cmd = remote_parts
        .iter()
        .map(|p| shell_quote(p))
        .collect::<Vec<_>>()
        .join(" ");

    Ok(vec![
        "ssh".into(),
        "-o".into(),
        "BatchMode=yes".into(),
        "-o".into(),
        "StrictHostKeyChecking=accept-new".into(),
        cfg.host.clone(),
        remote_cmd,
    ])
}

/// Parse `nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader`.
pub fn parse_gpu_compute_apps(raw: &str) -> Result<Vec<GpuComputeApp>> {
    let mut apps = Vec::new();
    for line in raw.lines() {
        let stripped = line.trim();
        if stripped.is_empty()
            || stripped
                .to_ascii_lowercase()
                .starts_with("no running processes")
        {
            continue;
        }
        let parts: Vec<&str> = stripped.split(',').map(str::trim).collect();
        if parts.is_empty() || !parts[0].chars().all(|c| c.is_ascii_digit()) {
            bail!("malformed nvidia-smi compute-apps line: {line:?}");
        }
        let pid: u64 = parts[0].parse()?;
        let process_name = parts.get(1).copied().unwrap_or("").to_string();
        let used_memory = parts.get(2).copied().unwrap_or("").to_string();
        apps.push(GpuComputeApp {
            pid,
            process_name,
            used_memory,
        });
    }
    Ok(apps)
}

pub fn extract_gpu_pids(raw: &str) -> Result<Vec<u64>> {
    let apps = parse_gpu_compute_apps(raw)?;
    let set: BTreeSet<u64> = apps.into_iter().map(|a| a.pid).collect();
    Ok(set.into_iter().collect())
}

/// Allow only steady-state incumbent GPU daemons (e.g., `mesh-llm`) before launching a worker.
pub fn check_prelaunch_gpu_apps(raw: &str, allowed_daemons: &[&str]) -> Result<Vec<u64>> {
    let apps = parse_gpu_compute_apps(raw)?;
    for app in &apps {
        let base = Path::new(&app.process_name)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("");
        let ok = allowed_daemons
            .iter()
            .any(|tok| !tok.is_empty() && (*tok == base || app.process_name.contains(tok)));
        if !ok {
            bail!(
                "GPU busy with non-incumbent compute process PID {} ({:?}); refusing worker launch",
                app.pid,
                app.process_name
            );
        }
    }
    let set: BTreeSet<u64> = apps.into_iter().map(|a| a.pid).collect();
    Ok(set.into_iter().collect())
}

fn parse_pid_list(val: &Value, field: &str) -> Result<Vec<u64>> {
    let arr = val
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("{field} must be a list of integer PIDs"))?;
    let mut set = BTreeSet::new();
    for item in arr {
        let pid = item
            .as_u64()
            .ok_or_else(|| anyhow::anyhow!("invalid PID {item} in {field}"))?;
        if pid == 0 {
            bail!("invalid PID 0 in {field}");
        }
        if !set.insert(pid) {
            bail!("duplicate PID {pid} in {field}");
        }
    }
    Ok(set.into_iter().collect())
}

/// Verify one `RESOURCE-{phase_label}.json` receipt against `INCUMBENT-{host}.txt` and GPU PID invariants.
pub fn verify_fleet_resource_receipt(
    root: &Path,
    phase_label: &str,
    receipt: &Value,
    allowed_daemons: &[&str],
) -> Result<VerifiedPhaseReceipt> {
    let host = receipt
        .get("host")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow::anyhow!("resource receipt {phase_label} missing host"))?;
    if !ALLOWED_SPARK_HOSTS.contains(&host) {
        bail!("resource receipt {phase_label} has unauthorized host {host:?}");
    }
    if let Some(p) = receipt.get("phase").and_then(Value::as_str)
        && p != phase_label
    {
        bail!("resource receipt phase mismatch: expected {phase_label:?}, got {p:?}");
    }

    let elapsed = receipt
        .get("elapsed_seconds")
        .and_then(Value::as_f64)
        .ok_or_else(|| anyhow::anyhow!("invalid elapsed_seconds in RESOURCE-{phase_label}.json"))?;
    if !elapsed.is_finite() || elapsed < 0.0 {
        bail!("invalid elapsed_seconds in RESOURCE-{phase_label}.json: {elapsed}");
    }
    let rc = receipt.get("returncode").and_then(Value::as_i64);
    if rc != Some(0) {
        bail!("worker {phase_label} on {host} failed with returncode={rc:?}");
    }

    let inc_path = root.join(format!("INCUMBENT-{host}.txt"));
    if !inc_path.is_file() {
        bail!(
            "missing per-host incumbent baseline file: {}",
            inc_path.display()
        );
    }
    let expected_inc = fs::read_to_string(&inc_path)?.trim().to_string();
    if expected_inc.is_empty() {
        bail!(
            "empty per-host incumbent baseline file: {}",
            inc_path.display()
        );
    }
    let inc_after_rc = receipt.get("incumbent_after_rc").and_then(Value::as_i64);
    let inc_before = receipt.get("incumbent_before").and_then(Value::as_str);
    let inc_after = receipt.get("incumbent_after").and_then(Value::as_str);
    if inc_after_rc != Some(0)
        || inc_before != Some(expected_inc.as_str())
        || inc_after != Some(expected_inc.as_str())
    {
        bail!(
            "incumbent state changed on {host} during {phase_label}: expected={expected_inc:?}, before={inc_before:?}, after={inc_after:?}, rc={inc_after_rc:?}"
        );
    }

    if receipt
        .get("gpu_before_rc")
        .and_then(Value::as_i64)
        .unwrap_or(0)
        != 0
        || receipt.get("gpu_after_rc").and_then(Value::as_i64) != Some(0)
    {
        bail!("nvidia-smi check failed on {host} during {phase_label}");
    }

    let raw_before = receipt.get("gpu_before").and_then(Value::as_str);
    let raw_after = receipt.get("gpu_after").and_then(Value::as_str);
    let pids_before_val = receipt.get("gpu_pids_before").filter(|v| !v.is_null());
    let pids_after_val = receipt.get("gpu_pids_after").filter(|v| !v.is_null());

    let pids_before = match (pids_before_val, raw_before) {
        (None, None) => Vec::new(),
        (Some(pv), Some(rb)) => {
            let p = parse_pid_list(pv, &format!("RESOURCE-{phase_label}.gpu_pids_before"))?;
            let parsed = check_prelaunch_gpu_apps(rb, allowed_daemons)?;
            if parsed != p {
                bail!(
                    "RESOURCE-{phase_label} gpu_pids_before {p:?} disagrees with raw gpu_before {parsed:?}"
                );
            }
            p
        }
        (Some(pv), None) => parse_pid_list(pv, &format!("RESOURCE-{phase_label}.gpu_pids_before"))?,
        (None, Some(rb)) => check_prelaunch_gpu_apps(rb, allowed_daemons)?,
    };

    let pids_after = match (pids_after_val, raw_after) {
        (None, None) => bail!("RESOURCE-{phase_label} missing gpu_pids_after / gpu_after"),
        (Some(pv), Some(ra)) => {
            let p = parse_pid_list(pv, &format!("RESOURCE-{phase_label}.gpu_pids_after"))?;
            let parsed = extract_gpu_pids(ra)?;
            if parsed != p {
                bail!(
                    "RESOURCE-{phase_label} gpu_pids_after {p:?} disagrees with raw gpu_after {parsed:?}"
                );
            }
            p
        }
        (Some(pv), None) => parse_pid_list(pv, &format!("RESOURCE-{phase_label}.gpu_pids_after"))?,
        (None, Some(ra)) => extract_gpu_pids(ra)?,
    };

    let before_set: BTreeSet<u64> = pids_before.iter().copied().collect();
    let after_set: BTreeSet<u64> = pids_after.iter().copied().collect();
    let leaked: Vec<u64> = after_set.difference(&before_set).copied().collect();
    if !leaked.is_empty() {
        bail!("leaked residual worker GPU PID(s) on {host} after {phase_label}: {leaked:?}");
    }
    if before_set != after_set {
        bail!(
            "incumbent GPU PID set changed on {host} during {phase_label}: before={pids_before:?}, after={pids_after:?}"
        );
    }

    Ok(VerifiedPhaseReceipt {
        phase: phase_label.to_string(),
        host: host.to_string(),
        elapsed_seconds: elapsed,
        incumbent: expected_inc,
        gpu_pids_before: pids_before,
        gpu_pids_after: pids_after,
    })
}

/// Verify all required `RESOURCE-{phase}.json` receipts across 1..3 Sparks, enforcing cumulative
/// per-host chains and total worker-seconds cap (or `allow_exceeded` for `closeout-exceeded`).
pub fn verify_fleet_custody(
    root: &Path,
    phase_labels: &[String],
    max_total_seconds: f64,
    allow_exceeded: bool,
) -> Result<FleetCustodySummary> {
    if phase_labels.is_empty() {
        bail!("phase_labels must not be empty");
    }
    let unique: BTreeSet<&str> = phase_labels.iter().map(String::as_str).collect();
    if unique.len() != phase_labels.len() {
        bail!("duplicate phase labels in {phase_labels:?}");
    }

    let mut verified_rows = Vec::with_capacity(phase_labels.len());
    let mut by_host: BTreeMap<String, Vec<(String, Value, VerifiedPhaseReceipt)>> = BTreeMap::new();
    let mut receipt_sha256 = BTreeMap::new();

    for phase in phase_labels {
        let rpath = root.join(format!("RESOURCE-{phase}.json"));
        if !rpath.is_file() {
            bail!("missing required resource receipt: {}", rpath.display());
        }
        let raw = fs::read_to_string(&rpath)?;
        let receipt: Value = serde_json::from_str(&raw)?;
        let verified =
            verify_fleet_resource_receipt(root, phase, &receipt, &DEFAULT_INCUMBENT_GPU_DAEMONS)?;
        receipt_sha256.insert(phase.clone(), sha256_file(&rpath)?);
        by_host.entry(verified.host.clone()).or_default().push((
            phase.clone(),
            receipt,
            verified.clone(),
        ));
        verified_rows.push(verified);
    }

    let mut per_host_worker_seconds = BTreeMap::new();
    let mut per_host_phases = BTreeMap::new();
    let mut incumbents = BTreeMap::new();

    for (host, mut entries) in by_host {
        incumbents.insert(host.clone(), entries[0].2.incumbent.clone());
        let has_prior_field = entries
            .iter()
            .all(|(_, rec, _)| rec.get("host_prior_phases").is_some());
        if has_prior_field {
            entries.sort_by(|a, b| {
                let la =
                    a.1.get("host_prior_phases")
                        .and_then(Value::as_array)
                        .map_or(0, Vec::len);
                let lb =
                    b.1.get("host_prior_phases")
                        .and_then(Value::as_array)
                        .map_or(0, Vec::len);
                la.cmp(&lb).then_with(|| {
                    let ta =
                        a.1.get("terminal_epoch")
                            .and_then(Value::as_f64)
                            .unwrap_or(0.0);
                    let tb =
                        b.1.get("terminal_epoch")
                            .and_then(Value::as_f64)
                            .unwrap_or(0.0);
                    ta.total_cmp(&tb)
                })
            });
            let mut seen_chain: Vec<String> = Vec::new();
            let mut running = 0.0_f64;
            for (phase, rec, ver) in &entries {
                let prior: Vec<String> = rec
                    .get("host_prior_phases")
                    .and_then(Value::as_array)
                    .ok_or_else(|| {
                        anyhow::anyhow!("invalid host_prior_phases on {host} at {phase}")
                    })?
                    .iter()
                    .filter_map(|v| v.as_str().map(str::to_string))
                    .collect();
                if allow_exceeded {
                    let prior_set: BTreeSet<&str> = prior.iter().map(String::as_str).collect();
                    let seen_set: BTreeSet<&str> = seen_chain.iter().map(String::as_str).collect();
                    if prior.len() != seen_chain.len() || prior_set != seen_set {
                        bail!(
                            "broken host_prior_phases set on {host} at {phase}: expected {seen_chain:?}, got {prior:?}"
                        );
                    }
                } else if prior != seen_chain {
                    bail!(
                        "broken host_prior_phases chain on {host} at {phase}: expected {seen_chain:?}, got {prior:?}"
                    );
                }
                running += ver.elapsed_seconds;
                if let Some(rep) = rec
                    .get("host_cumulative_seconds")
                    .or_else(|| rec.get("cumulative_seconds"))
                    .and_then(Value::as_f64)
                    && (rep - running).abs() > 1e-6
                {
                    bail!(
                        "host cumulative worker accounting differs on {host} at {phase}: reported={rep}, expected={running:.6}"
                    );
                }
                seen_chain.push(phase.clone());
            }
            per_host_worker_seconds.insert(host.clone(), running);
            per_host_phases.insert(host, seen_chain);
        } else {
            let mut running = 0.0_f64;
            let mut names = Vec::new();
            for (phase, rec, ver) in &entries {
                running += ver.elapsed_seconds;
                if let Some(rep) = rec
                    .get("host_cumulative_seconds")
                    .or_else(|| rec.get("cumulative_seconds"))
                    .and_then(Value::as_f64)
                    && (rep - running).abs() > 1e-6
                {
                    bail!(
                        "cumulative worker accounting differs on {host} at {phase}: reported={rep}, expected={running:.6}"
                    );
                }
                names.push(phase.clone());
            }
            per_host_worker_seconds.insert(host.clone(), running);
            per_host_phases.insert(host, names);
        }
    }

    let total_seconds: f64 = verified_rows.iter().map(|r| r.elapsed_seconds).sum();
    let exceeded = total_seconds > max_total_seconds;
    if allow_exceeded {
        if !exceeded {
            bail!(
                "closeout-exceeded requested but total_seconds={total_seconds:.3}s <= {max_total_seconds:.3}s"
            );
        }
    } else if !total_seconds.is_finite() || exceeded {
        bail!(
            "fleet execution exceeded cumulative resource cap: {total_seconds:.3}s > {max_total_seconds:.3}s"
        );
    }

    let wall_clock_max = per_host_worker_seconds
        .values()
        .copied()
        .fold(0.0_f64, f64::max);
    let speedup = if wall_clock_max > 0.0 {
        total_seconds / wall_clock_max
    } else {
        1.0
    };

    Ok(FleetCustodySummary {
        hosts: per_host_worker_seconds.keys().cloned().collect(),
        host_count: per_host_worker_seconds.len(),
        model_worker_seconds_total: total_seconds,
        budget_seconds_total: max_total_seconds,
        budget_exceeded: exceeded,
        per_host_worker_seconds,
        per_host_phases,
        wall_clock_max_host_seconds: wall_clock_max,
        effective_parallel_speedup: speedup,
        incumbents,
        phases: verified_rows,
        receipt_sha256,
    })
}

/// Aggregate-only paired cohort summary (NEVER stores or reads VAL episode trajectories!).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CohortConditionSummary {
    pub episodes: usize,
    pub parent: usize,
    pub child: usize,
    pub both_pass: usize,
    pub gains: usize,
    pub losses: usize,
    pub both_fail: usize,
    pub net_gains: isize,
    pub delta_rate: f64,
    pub mcnemar_p_one_sided: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CohortMergeRow {
    pub index: usize,
    pub seed: u64,
    pub multi: CohortConditionSummary,
    pub solo: CohortConditionSummary,
}

/// Aggregate-only VAL outcome written to `outcome.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ValMergedOutcome {
    pub format: String,
    pub status: String,
    pub advance: bool,
    pub alpha_threshold: f64,
    pub stratified_exact_p_one_sided: f64,
    pub cmh_p_one_sided: f64,
    pub cmh_z: f64,
    pub holm_rejected: Vec<bool>,
    pub total_episodes: usize,
    pub multi_parent: usize,
    pub multi_child: usize,
    pub multi_gains: usize,
    pub multi_losses: usize,
    pub multi_net_gains: isize,
    pub solo_parent: usize,
    pub solo_child: usize,
    pub solo_gains: usize,
    pub solo_losses: usize,
    pub solo_zero_regression_ok: bool,
    pub cohorts: Vec<CohortMergeRow>,
    pub model_worker_seconds: f64,
    pub plan_sha256: String,
    pub parent_sha256: String,
    pub child_sha256: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parent_residual_sha256: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub child_residual_sha256: Option<String>,
    pub val_trajectories_read: usize,
    pub teacher_calls: u64,
    pub optimizer_updates: u64,
}

/// Compute aggregate paired counts from `(uid -> bool)` success maps only (ZERO trajectory fields!).
pub fn compare_success_maps(
    parent: &BTreeMap<String, bool>,
    child: &BTreeMap<String, bool>,
) -> Result<CohortConditionSummary> {
    if parent.len() != child.len() {
        bail!(
            "paired map length mismatch: parent={} vs child={}",
            parent.len(),
            child.len()
        );
    }
    let mut both_pass = 0usize;
    let mut gains = 0usize;
    let mut losses = 0usize;
    let mut both_fail = 0usize;
    for (uid, &p_ok) in parent {
        let Some(&c_ok) = child.get(uid) else {
            bail!("missing uid {uid:?} in child arm");
        };
        match (p_ok, c_ok) {
            (true, true) => both_pass += 1,
            (false, true) => gains += 1,
            (true, false) => losses += 1,
            (false, false) => both_fail += 1,
        }
    }
    let episodes = parent.len();
    let mc = paired_mcnemar_exact(gains, losses)?;
    Ok(CohortConditionSummary {
        episodes,
        parent: both_pass + losses,
        child: both_pass + gains,
        both_pass,
        gains,
        losses,
        both_fail,
        net_gains: gains as isize - losses as isize,
        delta_rate: if episodes > 0 {
            (gains as f64 - losses as f64) / episodes as f64
        } else {
            0.0
        },
        mcnemar_p_one_sided: mc.p_one_sided,
    })
}

/// Merge aggregate-only VAL cohort rows using `rsi-governance` exact stratified paired test,
/// CMH, Holm-Bonferroni, and strict `0/N` solo regression gate (`val_trajectories_read == 0`).
#[allow(clippy::too_many_arguments)]
pub fn merge_val_cohort_rows(
    cohorts: Vec<CohortMergeRow>,
    alpha_threshold: f64,
    extra_holm_pvalues: &[f64],
    model_worker_seconds: f64,
    plan_sha256: String,
    parent_sha256: String,
    child_sha256: String,
    parent_residual_sha256: Option<String>,
    child_residual_sha256: Option<String>,
) -> Result<ValMergedOutcome> {
    if cohorts.is_empty() {
        bail!("cannot merge empty VAL cohorts");
    }
    let mut ordered = cohorts;
    ordered.sort_by_key(|c| c.index);

    let multi_pairs: Vec<(usize, usize)> = ordered
        .iter()
        .map(|c| (c.multi.gains, c.multi.losses))
        .collect();
    let strat = stratified_exact_paired_test(&multi_pairs, None)?;
    let cmh = cmh_stratified_paired_test(&multi_pairs, false)?;

    let mut pvals = vec![strat.p_one_sided];
    pvals.extend_from_slice(extra_holm_pvalues);
    let holm = holm_bonferroni(&pvals, alpha_threshold)?;

    let total_episodes: usize = ordered.iter().map(|c| c.multi.episodes).sum();
    let multi_parent: usize = ordered.iter().map(|c| c.multi.parent).sum();
    let multi_child: usize = ordered.iter().map(|c| c.multi.child).sum();
    let multi_gains: usize = ordered.iter().map(|c| c.multi.gains).sum();
    let multi_losses: usize = ordered.iter().map(|c| c.multi.losses).sum();
    let solo_parent: usize = ordered.iter().map(|c| c.solo.parent).sum();
    let solo_child: usize = ordered.iter().map(|c| c.solo.child).sum();
    let solo_gains: usize = ordered.iter().map(|c| c.solo.gains).sum();
    let solo_losses: usize = ordered.iter().map(|c| c.solo.losses).sum();

    let solo_zero_regression_ok = solo_losses == 0;
    let primary_rejected = holm.rejected.first().copied().unwrap_or(false);
    let advance = primary_rejected && solo_zero_regression_ok && multi_gains > multi_losses;
    let status = if advance {
        "established".to_string()
    } else if !solo_zero_regression_ok {
        "rejected_solo_regression".to_string()
    } else {
        "not_established".to_string()
    };

    Ok(ValMergedOutcome {
        format: "rwkv-clm-fleet-val-outcome/1".to_string(),
        status,
        advance,
        alpha_threshold,
        stratified_exact_p_one_sided: strat.p_one_sided,
        cmh_p_one_sided: cmh.p_one_sided,
        cmh_z: cmh.z,
        holm_rejected: holm.rejected,
        total_episodes,
        multi_parent,
        multi_child,
        multi_gains,
        multi_losses,
        multi_net_gains: multi_gains as isize - multi_losses as isize,
        solo_parent,
        solo_child,
        solo_gains,
        solo_losses,
        solo_zero_regression_ok,
        cohorts: ordered,
        model_worker_seconds,
        plan_sha256,
        parent_sha256,
        child_sha256,
        parent_residual_sha256,
        child_residual_sha256,
        val_trajectories_read: 0,
        teacher_calls: 0,
        optimizer_updates: 0,
    })
}

/// Inspect completed cohort shard directories under `root` (`cohort-{i}/{parent,child}.json` +
/// `binding.json`) **strictly read-only** (never writes or mutates any file in `root`), reading
/// ONLY boolean episode pass/fail & `event_cap_hit` outcomes — **ZERO VAL trajectory reads**!
pub fn inspect_val_run_dir(
    root: &Path,
    alpha_threshold: f64,
    verify_custody_budget: Option<f64>,
) -> Result<(ValMergedOutcome, Option<FleetCustodySummary>)> {
    let plan_path = root.join("plan.json");
    let plan: Value = serde_json::from_str(
        &fs::read_to_string(&plan_path)
            .with_context(|| format!("read plan.json at {}", plan_path.display()))?,
    )?;
    let plan_sha = sha256_file(&plan_path)?;
    let proto = plan.get("protocol").unwrap_or(&plan);
    let resolved = plan.get("resolved").unwrap_or(&Value::Null);

    let cohorts_arr = plan
        .get("cohorts")
        .and_then(Value::as_array)
        .ok_or_else(|| anyhow::anyhow!("plan.json missing cohorts array"))?;

    let mut worker_seconds = 0.0_f64;
    let mut custody_summary = None;
    if let Some(max_sec) = verify_custody_budget {
        let mut phases: Vec<String> = Vec::new();
        if root.join("RESOURCE-embed.json").is_file() {
            phases.push("embed".to_string());
        } else {
            for host in ALLOWED_SPARK_HOSTS {
                let p = format!("embed-{host}");
                if root.join(format!("RESOURCE-{p}.json")).is_file() {
                    phases.push(p);
                }
            }
        }
        for c in cohorts_arr {
            let idx = c.get("index").and_then(Value::as_u64).unwrap_or(0);
            phases.push(format!("cohort-{idx}"));
        }
        let custody = verify_fleet_custody(root, &phases, max_sec, false)?;
        worker_seconds = custody.model_worker_seconds_total;
        custody_summary = Some(custody);
    }

    let expected_parent_sha = proto
        .get("parent_sha256")
        .or_else(|| resolved.get("parent_sha256"))
        .or_else(|| plan.get("parent_sha256"))
        .and_then(Value::as_str);
    let expected_child_sha = proto
        .get("child_sha256")
        .or_else(|| resolved.get("child_sha256"))
        .or_else(|| plan.get("child_sha256"))
        .and_then(Value::as_str);
    let want_parent_res = plan
        .get("parent_residual_sha256")
        .or_else(|| proto.get("parent_residual_sha256"))
        .or_else(|| {
            proto
                .get("parent_context_residual")
                .and_then(|v| v.get("sha256"))
        })
        .and_then(Value::as_str)
        .map(str::to_string);
    let want_child_res = plan
        .get("child_residual_sha256")
        .or_else(|| proto.get("child_residual_sha256"))
        .or_else(|| {
            proto
                .get("child_context_residual")
                .and_then(|v| v.get("sha256"))
        })
        .and_then(Value::as_str)
        .map(str::to_string);

    let mut merged_rows = Vec::with_capacity(cohorts_arr.len());
    for c in cohorts_arr {
        let idx = c
            .get("index")
            .and_then(Value::as_u64)
            .ok_or_else(|| anyhow::anyhow!("cohort missing index"))? as usize;
        let seed = c.get("seed").and_then(Value::as_u64).unwrap_or(0);
        let cdir = root.join(format!("cohort-{idx}"));
        let binding_path = cdir.join("binding.json");
        let binding: Value = serde_json::from_str(&fs::read_to_string(&binding_path)?)?;

        let expected_order = if idx.is_multiple_of(2) {
            vec!["parent", "child"]
        } else {
            vec!["child", "parent"]
        };
        let actual_order: Vec<&str> = binding
            .get("order")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_str).collect())
            .unwrap_or_default();
        if actual_order != expected_order {
            bail!(
                "cohort-{idx} alternating AB/BA order mismatch: expected {expected_order:?}, got {actual_order:?}"
            );
        }
        if binding.get("plan_sha256").and_then(Value::as_str) != Some(plan_sha.as_str()) {
            bail!("cohort-{idx} binding plan_sha256 mismatch");
        }
        if binding.get("teacher_calls").and_then(Value::as_u64) != Some(0)
            || binding.get("optimizer_updates").and_then(Value::as_u64) != Some(0)
        {
            bail!("cohort-{idx} binding violated zero-teacher/zero-optimizer mandate");
        }
        if let Some(cr) = binding.get("context_residual").and_then(Value::as_object) {
            let b_parent = cr.get("parent").and_then(Value::as_str).map(str::to_string);
            let b_child = cr.get("child").and_then(Value::as_str).map(str::to_string);
            if b_parent != want_parent_res {
                bail!(
                    "cohort-{idx} parent context_residual binding ({b_parent:?}) differs from frozen plan ({want_parent_res:?})"
                );
            }
            if b_child != want_child_res {
                bail!(
                    "cohort-{idx} child context_residual binding ({b_child:?}) differs from frozen plan ({want_child_res:?})"
                );
            }
        }

        let parent_rep: Value =
            serde_json::from_str(&fs::read_to_string(cdir.join("parent.json"))?)?;
        let child_rep: Value = serde_json::from_str(&fs::read_to_string(cdir.join("child.json"))?)?;
        for (arm, rep, want_sha, want_res) in [
            ("parent", &parent_rep, expected_parent_sha, &want_parent_res),
            ("child", &child_rep, expected_child_sha, &want_child_res),
        ] {
            if let Some(want_rep_sha) = binding
                .get("reports")
                .and_then(|r| r.get(arm))
                .and_then(Value::as_str)
            {
                let got = sha256_file(&cdir.join(format!("{arm}.json")))?;
                if got != want_rep_sha {
                    bail!("cohort-{idx} {arm}.json SHA-256 mismatch: {got} != {want_rep_sha}");
                }
            }
            if let Some(split) = rep.get("split").and_then(Value::as_str)
                && split != "val"
            {
                bail!("cohort-{idx} {arm}.json wrong split {split:?} (expected 'val')");
            }
            if let Some(tc) = rep.get("teacher_calls").and_then(Value::as_u64)
                && tc != 0
            {
                bail!("cohort-{idx} {arm}.json non-zero teacher_calls={tc}");
            }
            if let (Some(exp), Some(got)) = (
                want_sha,
                rep.get("projection_sha256").and_then(Value::as_str),
            ) && !exp.is_empty()
                && got != exp
            {
                bail!("cohort-{idx} {arm}.json evaluated wrong projection_sha256: {got} != {exp}");
            }
            if rep.get("context_residual_sha256").is_some() {
                let got_res = rep
                    .get("context_residual_sha256")
                    .and_then(Value::as_str)
                    .map(str::to_string);
                if got_res != *want_res {
                    bail!(
                        "cohort-{idx} {arm}.json context_residual_sha256 ({got_res:?}) differs from frozen plan ({want_res:?})"
                    );
                }
            }
        }

        // Aggregate-only extraction: extract ONLY (uid -> bool) pass/fail! ZERO trajectory fields!
        let p_multi = extract_success_map(&parent_rep, "multi")?;
        let c_multi = extract_success_map(&child_rep, "multi")?;
        let p_solo = extract_success_map(&parent_rep, "solo")?;
        let c_solo = extract_success_map(&child_rep, "solo")?;

        merged_rows.push(CohortMergeRow {
            index: idx,
            seed,
            multi: compare_success_maps(&p_multi, &c_multi)?,
            solo: compare_success_maps(&p_solo, &c_solo)?,
        });
    }

    let outcome = merge_val_cohort_rows(
        merged_rows,
        alpha_threshold,
        &[],
        worker_seconds,
        plan_sha,
        expected_parent_sha.unwrap_or("").to_string(),
        expected_child_sha.unwrap_or("").to_string(),
        want_parent_res,
        want_child_res,
    )?;
    Ok((outcome, custody_summary))
}

/// Merge completed cohort shard directories under `root` and persist `outcome.json` (and
/// `FLEET_CUSTODY.json` when custody verification is enabled), refusing to silently overwrite
/// an already-frozen `outcome.json`.
pub fn merge_val_run_dir(
    root: &Path,
    alpha_threshold: f64,
    verify_custody_budget: Option<f64>,
) -> Result<ValMergedOutcome> {
    let outcome_path = root.join("outcome.json");
    if outcome_path.exists() {
        bail!(
            "refusing to overwrite existing frozen outcome.json at {} (use inspect_val_run_dir for read-only audit)",
            outcome_path.display()
        );
    }
    let (outcome, custody_opt) = inspect_val_run_dir(root, alpha_threshold, verify_custody_budget)?;
    if let Some(custody) = custody_opt {
        let custody_path = root.join("FLEET_CUSTODY.json");
        if !custody_path.exists() {
            let custody_val = json!({
                "plan_sha256": &outcome.plan_sha256,
                "custody": custody,
            });
            fs::write(
                &custody_path,
                serde_json::to_string_pretty(&custody_val)? + "\n",
            )?;
        }
    }
    fs::write(
        &outcome_path,
        serde_json::to_string_pretty(&outcome)? + "\n",
    )?;
    Ok(outcome)
}

fn extract_success_map(report: &Value, condition: &str) -> Result<BTreeMap<String, bool>> {
    let rows = report
        .get("conditions")
        .and_then(|c| c.get(condition))
        .and_then(Value::as_array)
        .ok_or_else(|| anyhow::anyhow!("report missing conditions.{condition} array"))?;
    let mut map = BTreeMap::new();
    for r in rows {
        let uid = r
            .get("uid")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow::anyhow!("episode row missing uid"))?;
        if map.contains_key(uid) {
            bail!("duplicate episode uid {uid:?} in condition {condition:?}");
        }
        // Support BOTH nested `row["outcome"]["all_correct"]` (real saved Python/Rust VAL reports)
        // AND flat `row["success"]` / `row["all_correct"]`.
        let outcome_obj = r.get("outcome").and_then(Value::as_object);
        let event_cap_hit = outcome_obj
            .and_then(|o| o.get("event_cap_hit"))
            .or_else(|| r.get("event_cap_hit"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
        if event_cap_hit {
            bail!("event-cap hit on episode {uid:?} ({condition}) invalidates replication");
        }
        let ok = outcome_obj
            .and_then(|o| o.get("all_correct"))
            .or_else(|| r.get("success"))
            .or_else(|| r.get("all_correct"))
            .and_then(Value::as_bool)
            .ok_or_else(|| {
                anyhow::anyhow!("episode row {uid:?} missing boolean outcome.all_correct / success")
            })?;
        map.insert(uid.to_string(), ok);
    }
    Ok(map)
}

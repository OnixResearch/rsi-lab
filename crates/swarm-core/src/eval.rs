//! Evaluation harness: runs a suite of scenarios under several conditions and records one
//! JSON line per (episode, condition). Resumable only under the same immutable run
//! identity: records already present in the output file are skipped. See docs/EVALUATION.md.

use std::collections::{BTreeMap, HashMap};
use std::io::{BufRead, Read, Write};
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::str::FromStr;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, bail};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use swarm_model::{BackendKind, InferenceBackend};

use crate::deploy::{Cluster, ClusterConfig, ClusterNode};
use crate::driver::{RunConfig, RunSummary, drive, run_local};
use crate::intervene::{Intervention, Interventions};
use crate::metrics::{HistSummary, TransportLabel};
use crate::policy::{CommMode, DecisionPolicy, PayloadMode};
use crate::scenario::{Scenario, flat, has_dependencies, no_coordinator, shape, single_agent};

/// One evaluation condition.
#[derive(Clone, Debug, PartialEq)]
pub enum Condition {
    /// One agent owns all shards and tasks, with an inference budget comparable to the
    /// multi-agent run (see `EvalConfig::budget`).
    SingleAgent,
    /// Several agents, communication disabled (own shards only).
    MultiNoComm,
    /// Several agents, normal communication.
    MultiComm,
    /// `MultiComm`, but requests never carry payload items (ablation).
    MultiNoPayload,
    /// `MultiComm`, but requests carry every held item (ablation: payload byte cost).
    MultiAllPayload,
    /// `MultiComm` with transport-layer ablations (`+`-joined in the label).
    Intervened(Vec<Intervention>),
    /// The scenario's coordinator tree as generated (same run as `multi-comm`, labelled
    /// for hierarchy comparisons).
    Hierarchical,
    /// `scenario::flat`: every agent reports to its tree's root coordinator.
    Flat,
    /// `scenario::no_coordinator`: flat, and every agent a worker (the communication
    /// policy's `request_information`, no coordination actions).
    NoCoordinator,
    /// The scenario as generated, growth disabled (static topology).
    StaticHierarchy,
    /// The scenario as generated, growth enabled (`EvalConfig::growth` budgets).
    DynamicHierarchy,
    /// `base` with the opt-in packet parts: `<base>+sensorium`, `<base>+cases`,
    /// `<base>+sensorium+cases` (ablations of the self-state block and case memory).
    With {
        base: Box<Condition>,
        sensorium: bool,
        cases: bool,
    },
}

impl Condition {
    /// The topology / communication condition without the packet modifiers.
    pub fn base(&self) -> &Condition {
        match self {
            Condition::With { base, .. } => base,
            c => c,
        }
    }

    /// Same packet modifiers on another base.
    fn rebase(&self, base: Condition) -> Condition {
        match self {
            Condition::With {
                sensorium, cases, ..
            } => Condition::With {
                base: Box::new(base),
                sensorium: *sensorium,
                cases: *cases,
            },
            _ => base,
        }
    }

    pub fn sensorium(&self) -> bool {
        matches!(
            self,
            Condition::With {
                sensorium: true,
                ..
            }
        )
    }

    pub fn cases(&self) -> bool {
        matches!(self, Condition::With { cases: true, .. })
    }

    fn payload(&self) -> PayloadMode {
        match self.base() {
            Condition::MultiNoPayload => PayloadMode::None,
            Condition::MultiAllPayload => PayloadMode::All,
            _ => PayloadMode::Policy,
        }
    }

    fn growth(&self) -> bool {
        matches!(self.base(), Condition::DynamicHierarchy)
    }
}

impl FromStr for Condition {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> anyhow::Result<Self> {
        let mut rest = s;
        let (mut sensorium, mut cases) = (false, false);
        loop {
            if let Some(r) = rest.strip_suffix("+sensorium") {
                sensorium = true;
                rest = r;
            } else if let Some(r) = rest.strip_suffix("+cases") {
                cases = true;
                rest = r;
            } else {
                break;
            }
        }
        if sensorium || cases {
            return Ok(Condition::With {
                base: Box::new(rest.parse()?),
                sensorium,
                cases,
            });
        }
        Ok(match s {
            "single-agent" => Condition::SingleAgent,
            "multi-no-comm" => Condition::MultiNoComm,
            "multi-comm" => Condition::MultiComm,
            "multi-no-payload" => Condition::MultiNoPayload,
            "multi-all-payload" => Condition::MultiAllPayload,
            "hierarchical" => Condition::Hierarchical,
            "flat" => Condition::Flat,
            "no-coordinator" => Condition::NoCoordinator,
            "static-hierarchy" => Condition::StaticHierarchy,
            "dynamic-hierarchy" => Condition::DynamicHierarchy,
            other => Condition::Intervened(
                other
                    .split('+')
                    .map(Intervention::from_str)
                    .collect::<anyhow::Result<_>>()
                    .with_context(|| format!("condition {other:?}"))?,
            ),
        })
    }
}

impl std::fmt::Display for Condition {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Condition::SingleAgent => f.write_str("single-agent"),
            Condition::MultiNoComm => f.write_str("multi-no-comm"),
            Condition::MultiComm => f.write_str("multi-comm"),
            Condition::MultiNoPayload => f.write_str("multi-no-payload"),
            Condition::MultiAllPayload => f.write_str("multi-all-payload"),
            Condition::Hierarchical => f.write_str("hierarchical"),
            Condition::Flat => f.write_str("flat"),
            Condition::NoCoordinator => f.write_str("no-coordinator"),
            Condition::StaticHierarchy => f.write_str("static-hierarchy"),
            Condition::DynamicHierarchy => f.write_str("dynamic-hierarchy"),
            Condition::Intervened(v) => {
                let parts: Vec<String> = v.iter().map(|i| i.to_string()).collect();
                f.write_str(&parts.join("+"))
            }
            Condition::With {
                base,
                sensorium,
                cases,
            } => {
                write!(f, "{base}")?;
                if *sensorium {
                    f.write_str("+sensorium")?;
                }
                if *cases {
                    f.write_str("+cases")?;
                }
                Ok(())
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum EvalTransport {
    /// One node, irpc local channels.
    Local,
    /// Two in-process nodes over Iroh on 127.0.0.1 (agents split by index parity).
    Loopback,
}

pub type BackendFuture =
    Pin<Box<dyn Future<Output = anyhow::Result<Arc<dyn InferenceBackend>>> + Send>>;
/// Creates the backend for one episode (all nodes of the episode share it).
pub type BackendFactory = Arc<dyn Fn() -> BackendFuture + Send + Sync>;

#[derive(Clone)]
pub struct EvalConfig {
    pub conditions: Vec<Condition>,
    pub transport: EvalTransport,
    /// Communication policy for the communicating conditions.
    pub comm_mode: CommMode,
    /// Fixed single-agent budget; `None` = the multi-comm run's budget for that episode.
    pub budget: Option<u64>,
    pub timeout: Option<Duration>,
    pub seed: u64,
    pub backend: BackendFactory,
    /// Request no-activity timeout (default 5 s).
    pub request_timeout: Option<Duration>,
    /// Ingest batcher collection window (default zero: batch only what is already queued).
    /// Part of the eval identity, so arms with different windows cannot share a results file.
    pub ingest_window: Option<Duration>,
    /// Opt-in rule `coordinator-defer-margin-arm`: prefer an action over defer/wait when a fact is
    /// known and the best actionable candidate sits within this many score points. Part of the
    /// eval identity.
    pub actionable_margin: Option<f32>,
    /// Number of latent vectors composed for eligible decision-caused sends; 0 disables them.
    pub latent_k: u32,
    /// Decision tick (default zero: decisions start at once). Part of the eval identity.
    pub decision_tick: Option<Duration>,
    /// Export each run's runtime trace (docs/TRACE_FORMAT.md, incl. `decision` and
    /// `ingest` records) under `<dir>/<episode>-<hash>/<condition>/<node>-trace.jsonl`,
    /// next to `scenario.json` (the condition's scenario variant as run, named like the
    /// suite episode).
    pub traces_dir: Option<PathBuf>,
    /// Growth budgets of the `dynamic-hierarchy` condition (`enabled` is set by the
    /// condition).
    pub growth: crate::policy::growth::GrowthConfig,
    /// Case memory of the `+cases` conditions (a train-split store, opened once).
    pub case_memory: Option<crate::cases::CaseMemoryConfig>,
    /// Opt-in deterministic discrete-event execution (`--deterministic-eval`): uses `SimClock`
    /// with quiescence barrier and serialized canonical turns (local transport only).
    pub deterministic_eval: bool,
}

/// The sidecar is written before any JSONL record. Existing JSONL without it is legacy
/// data and cannot be resumed safely: the old keys did not include policy or model.
pub fn identity_path(out: &Path) -> PathBuf {
    let mut path = out.as_os_str().to_owned();
    path.push(".identity.json");
    PathBuf::from(path)
}

#[derive(Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CaseIdentity {
    config: crate::cases::CaseMemoryConfig,
    store_digest: String,
}

#[derive(Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct PolicyIdentity {
    comm_mode: CommMode,
    hedge_margin: f32,
    max_refs: u16,
    payload_threshold: f32,
    max_packet_evidence_bytes: usize,
    /// Opt-in defer-margin rule (`coordinator-defer-margin-arm`); part of the identity so two arms
    /// can never share a results file. Defaults to plain argmax for older JSONL.
    #[serde(default)]
    actionable_margin: Option<f32>,
    /// Latent channel width; part of the identity so differently configured arms cannot resume
    /// the same results file. Omitted when 0, so flag-off identities are unchanged.
    #[serde(default, skip_serializing_if = "is_zero")]
    latent_k: u32,
}

fn is_zero(v: &u32) -> bool {
    *v == 0
}

#[derive(Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct EvalIdentity {
    version: u32,
    /// Input order is relevant for inherited single-agent inference budgets.
    suite: Vec<(String, String)>,
    conditions: Vec<String>,
    policy: PolicyIdentity,
    transport: EvalTransport,
    budget: Option<u64>,
    timeout: Option<Duration>,
    request_timeout: Duration,
    ingest_window: Option<Duration>,
    decision_tick: Option<Duration>,
    seed: u64,
    growth: crate::policy::growth::GrowthConfig,
    case_store: Option<CaseIdentity>,
    traces_dir: Option<PathBuf>,
    binary_revision: String,
    binary_sha256: String,
    backend_model: serde_json::Value,
    /// Opt-in deterministic discrete-event execution (`--deterministic-eval`). Omitted when
    /// false so existing non-deterministic identity files stay byte-compatible.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    deterministic_eval: bool,
}

fn binary_sha256() -> anyhow::Result<String> {
    let exe = std::env::current_exe().context("locating eval executable")?;
    let mut file = std::fs::File::open(&exe)
        .with_context(|| format!("reading eval executable {}", exe.display()))?;
    let mut sha = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        sha.update(&buf[..n]);
    }
    Ok(format!("{:x}", sha.finalize()))
}

fn run_identity(
    suite: &[Scenario],
    cfg: &EvalConfig,
    backend: &dyn InferenceBackend,
) -> anyhow::Result<EvalIdentity> {
    let policy = DecisionPolicy::default();
    let case_store = if let Some(config) = &cfg.case_memory {
        Some(CaseIdentity {
            store_digest: crate::cases::CaseStore::open(&config.path)?.digest,
            config: config.clone(),
        })
    } else {
        None
    };
    Ok(EvalIdentity {
        version: 1,
        suite: suite
            .iter()
            .map(|s| (s.name.clone(), scenario_hash(s)))
            .collect(),
        conditions: cfg.conditions.iter().map(ToString::to_string).collect(),
        policy: PolicyIdentity {
            comm_mode: cfg.comm_mode,
            hedge_margin: policy.comm.hedge_margin,
            max_refs: policy.comm.max_refs,
            payload_threshold: policy.comm.payload_threshold,
            max_packet_evidence_bytes: policy.max_packet_evidence_bytes,
            actionable_margin: cfg.actionable_margin,
            latent_k: cfg.latent_k,
        },
        transport: cfg.transport,
        budget: cfg.budget,
        timeout: cfg.timeout,
        request_timeout: cfg.request_timeout.unwrap_or(Duration::from_secs(5)),
        ingest_window: cfg.ingest_window,
        decision_tick: cfg.decision_tick,
        seed: cfg.seed,
        growth: crate::policy::growth::GrowthConfig {
            enabled: false, // overridden by each condition, never by cfg.growth.enabled
            ..cfg.growth.clone()
        },
        case_store,
        traces_dir: cfg.traces_dir.clone(),
        binary_revision: env!("CARGO_PKG_VERSION").into(),
        binary_sha256: binary_sha256()?,
        backend_model: backend.model_provenance(),
        deterministic_eval: cfg.deterministic_eval,
    })
}

fn check_identity(out: &Path, requested: &EvalIdentity) -> anyhow::Result<()> {
    let path = identity_path(out);
    match std::fs::read(&path) {
        Ok(bytes) => {
            let saved: EvalIdentity = serde_json::from_slice(&bytes)
                .with_context(|| format!("invalid eval identity at {}", path.display()))?;
            if &saved != requested {
                let old = serde_json::to_value(&saved)?;
                let new = serde_json::to_value(requested)?;
                let changed: Vec<&str> = new
                    .as_object()
                    .expect("eval identity is an object")
                    .iter()
                    .filter_map(|(key, value)| {
                        (old.get(key.as_str()) != Some(value)).then_some(key.as_str())
                    })
                    .collect();
                bail!(
                    "evaluation identity mismatch at {} (changed: {}); use a fresh --out",
                    path.display(),
                    changed.join(", ")
                );
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            match std::fs::symlink_metadata(out) {
                Ok(_) => bail!(
                    "{} exists without {}; refusing legacy results (use a fresh --out)",
                    out.display(),
                    path.display()
                ),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => return Err(e).with_context(|| format!("checking {}", out.display())),
            }
            let mut file = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&path)
                .with_context(|| format!("creating eval identity {}", path.display()))?;
            serde_json::to_writer_pretty(&mut file, requested)?;
            file.write_all(b"\n")?;
            file.sync_all()?;
        }
        Err(e) => return Err(e).with_context(|| format!("reading {}", path.display())),
    }
    Ok(())
}

/// Latency percentiles (µs) of one histogram.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Lat {
    pub n: u64,
    pub p50: u64,
    pub p95: u64,
    pub p99: u64,
}

impl From<Option<&HistSummary>> for Lat {
    fn from(h: Option<&HistSummary>) -> Self {
        h.map_or_else(Lat::default, |h| Lat {
            n: h.count,
            p50: h.p50,
            p95: h.p95,
            p99: h.p99,
        })
    }
}

/// One line of the results file.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EpisodeRecord {
    pub episode: String,
    /// blake3 of the scenario JSON (resume key together with `condition`).
    pub episode_hash: String,
    pub condition: String,
    pub transport: TransportLabel,
    pub backend: BackendKind,
    pub comm_policy: String,
    /// Payload mode (`policy`, `none`, `all`).
    pub payload: String,
    /// Some fact's query needs another fact's evidence (payload items necessary).
    pub dependent: bool,
    pub interventions: Vec<String>,
    pub agents: usize,
    /// Coordinator actors, workers and coordinator layers of the run's scenario variant.
    #[serde(default)]
    pub coordinators: usize,
    #[serde(default)]
    pub workers: usize,
    #[serde(default)]
    pub depth: usize,
    pub tasks: usize,
    pub tasks_correct: usize,
    pub success: bool,
    pub timed_out: bool,
    pub elapsed_ms: u64,
    pub decision_us: Lat,
    pub transport_us: Lat,
    pub queue_wait_us: Lat,
    pub messages: u64,
    pub bytes: u64,
    pub messages_per_task: f64,
    pub bytes_per_task: f64,
    pub backend_calls: u64,
    pub backend_time_us: u64,
    /// Ingest calls and their summed wall time.  `backend_time_us` is decisions *plus* ingests, so
    /// the per-decision served time is `(backend_time_us - ingest_time_us) / backend_calls`.
    #[serde(default)]
    pub ingest_calls: u64,
    #[serde(default)]
    pub ingest_time_us: u64,
    #[serde(default)]
    pub ingest_us: Lat,
    pub events_ingested: u64,
    pub budget: Option<u64>,
    pub budget_used: u64,
    pub budget_exhausted: bool,
    /// Peak resident set of the evaluation process during this episode (all in-process
    /// nodes share it), from /proc/self/status VmHWM after resetting it.
    pub peak_rss_kb: Option<u64>,
    pub stale_decisions: u64,
    pub stale_results: u64,
    pub duplicate_work: u64,
    pub invalid_actions: u64,
    /// Requests that got no reply within the request timeout.
    #[serde(default)]
    pub request_timeouts: u64,
    /// Committed decisions of coordinator actors.
    #[serde(default)]
    pub coordinator_decisions: u64,
    /// Coordination actions rejected at commit.
    #[serde(default)]
    pub coordination_invalid: u64,
    #[serde(default)]
    pub reassignments: u64,
    /// Committed decisions per action kind.
    #[serde(default)]
    pub decisions_by_kind: BTreeMap<String, u64>,
    /// Growth: whether it was enabled, the most agents registered at once (summed over
    /// nodes), agents spawned / cloned / retired / specialized, refusals by reason.
    #[serde(default)]
    pub growth: bool,
    #[serde(default)]
    pub peak_agents: u64,
    #[serde(default)]
    pub agents_spawned: u64,
    #[serde(default)]
    pub agents_cloned: u64,
    #[serde(default)]
    pub agents_retired: u64,
    #[serde(default)]
    pub agents_specialized: u64,
    #[serde(default)]
    pub growth_refused: BTreeMap<String, u64>,
    /// Opt-in packet parts of the condition (`+sensorium`, `+cases`).
    #[serde(default)]
    pub sensorium: bool,
    #[serde(default)]
    pub cases: bool,
    /// cancels sent + tools aborted + tasks cancelled + facts dropped by question changes.
    pub cancelled_work: u64,
    pub payload_items_sent: u64,
    pub payload_bytes_sent: u64,
    /// Replies saying the request's placeholders could not be resolved.
    pub requests_unresolved: u64,
    /// Failed model ingests (retried with the same offsets).
    pub ingest_failures: u64,
    /// Model-state resynchronisations after an offset gap.
    pub model_state_resyncs: u64,
    pub intervention_dropped: u64,
    pub intervention_delayed: u64,
    pub intervention_reordered: u64,
    pub intervention_peer_down: u64,
    pub counters: BTreeMap<String, u64>,
    /// Trace files of this run (one per node), when `--traces-dir` was given.
    #[serde(default)]
    pub traces: Vec<String>,
    /// Where the traces an earlier, unrecorded run of this pair left were moved (kept).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub superseded_traces: Option<String>,
    pub error: Option<String>,
}

pub fn scenario_hash(s: &Scenario) -> String {
    crate::protocol::hex(&blake3::hash(s.to_json().as_bytes()).as_bytes()[..8])
}

/// Seed of an episode's interventions under `swarm eval --seed seed`: mixed with the
/// scenario's hash, so episodes of one suite get independent fault patterns.
pub fn intervention_seed(seed: u64, s: &Scenario) -> u64 {
    seed ^ u64::from_str_radix(&scenario_hash(s), 16).unwrap_or(0)
}

/// Loads the (episode_hash, condition) pairs already recorded.
pub fn completed(path: &Path) -> anyhow::Result<HashMap<(String, String), EpisodeRecord>> {
    let mut done = HashMap::new();
    let Ok(f) = std::fs::File::open(path) else {
        return Ok(done);
    };
    for line in std::io::BufReader::new(f).lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        // A torn last line (crash while writing) is ignored and re-run.
        if let Ok(r) = serde_json::from_str::<EpisodeRecord>(&line) {
            done.insert((r.episode_hash.clone(), r.condition.clone()), r);
        }
    }
    Ok(done)
}

fn reset_peak_rss() {
    // Linux >= 4.0: writing 5 resets VmHWM to the current RSS.
    let _ = std::fs::write("/proc/self/clear_refs", "5");
}

fn peak_rss_kb() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    status
        .lines()
        .find(|l| l.starts_with("VmHWM:"))?
        .split_whitespace()
        .nth(1)?
        .parse()
        .ok()
}

fn placement(s: &Scenario) -> Vec<ClusterNode> {
    let (mut n1, mut n2) = (Vec::new(), Vec::new());
    for (i, a) in s.agents.iter().enumerate() {
        if i % 2 == 0 { &mut n1 } else { &mut n2 }.push(a.id.clone());
    }
    [("n1", n1), ("n2", n2)]
        .into_iter()
        .filter(|(_, a)| !a.is_empty())
        .map(|(name, agents)| ClusterNode {
            name: name.into(),
            agents,
            data_dir: None,
        })
        .collect()
}

/// Directory of one (episode, condition) run's traces: condition labels are made
/// filename-safe (`peer-down:w0:0..3000` -> `peer-down_w0_0__3000`).
/// Moves an existing `path` aside as `<path>.superseded.<n>` (next free `n`) and returns
/// the new path; `None` if nothing was there. Outputs are never deleted.
pub fn supersede(path: &Path) -> anyhow::Result<Option<PathBuf>> {
    if std::fs::symlink_metadata(path).is_err() {
        return Ok(None);
    }
    let mut n = 1;
    let dst = loop {
        let mut s = path.as_os_str().to_owned();
        s.push(format!(".superseded.{n}"));
        let p = PathBuf::from(s);
        if std::fs::symlink_metadata(&p).is_err() {
            break p;
        }
        n += 1;
    };
    std::fs::rename(path, &dst)
        .with_context(|| format!("moving {} to {}", path.display(), dst.display()))?;
    Ok(Some(dst))
}

pub fn trace_run_dir(root: &Path, scenario: &Scenario, condition: &Condition) -> PathBuf {
    let safe = |s: &str| -> String {
        s.chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .collect()
    };
    root.join(format!(
        "{}-{}",
        safe(&scenario.name),
        scenario_hash(scenario)
    ))
    .join(safe(&condition.to_string()))
}

#[allow(clippy::too_many_arguments)]
async fn run_one(
    scenario: &Scenario,
    cfg: &EvalConfig,
    backend: Arc<dyn InferenceBackend>,
    mode: CommMode,
    condition: &Condition,
    interventions: Interventions,
    budget: Option<u64>,
    trace_dir: Option<&Path>,
) -> anyhow::Result<RunSummary> {
    let payload = condition.payload();
    let growth = crate::policy::growth::GrowthConfig {
        enabled: condition.growth(),
        ..cfg.growth.clone()
    };
    let mut policy = DecisionPolicy::default();
    policy.comm.mode = mode;
    policy.comm.payload = payload;
    policy.actionable_margin = cfg.actionable_margin;
    let policy = Arc::new(policy);
    let sensorium = condition.sensorium();
    let cases = if condition.cases() {
        let c = cfg
            .case_memory
            .as_ref()
            .context("condition +cases needs --case-memory")?;
        let run = format!("{}/{}/{condition}", c.run, scenario.name);
        Some(crate::cases::CaseMemory::open(
            &crate::cases::CaseMemoryConfig { run, ..c.clone() },
        )?)
    } else {
        None
    };
    match cfg.transport {
        EvalTransport::Local => {
            run_local(
                scenario,
                backend,
                RunConfig {
                    policy,
                    latent_k: cfg.latent_k,
                    timeout: cfg.timeout,
                    interventions,
                    budget,
                    request_timeout: cfg.request_timeout,
                    ingest_window: cfg.ingest_window,
                    decision_tick: cfg.decision_tick,
                    trace_jsonl: trace_dir.map(|d| d.join("local-trace.jsonl")),
                    growth,
                    sensorium,
                    cases,
                    deterministic_eval: cfg.deterministic_eval,
                    ..RunConfig::default()
                },
            )
            .await
        }
        EvalTransport::Loopback => {
            anyhow::ensure!(
                !cfg.deterministic_eval,
                "--deterministic-eval currently supports --transport local only"
            );
            let cluster = Cluster::start(
                scenario,
                placement(scenario),
                &move || backend.clone(),
                ClusterConfig {
                    policy,
                    latent_k: cfg.latent_k,
                    interventions,
                    budget,
                    request_timeout: cfg.request_timeout.unwrap_or(Duration::from_secs(5)),
                    trace_dir: trace_dir.map(Path::to_path_buf),
                    growth,
                    sensorium,
                    cases,
                    ..ClusterConfig::default()
                },
            )
            .await?;
            let summary = drive(cluster.clients()?, scenario, cfg.timeout, None).await;
            cluster.stop().await;
            summary
        }
    }
}

fn record(
    scenario: &Scenario,
    condition: &Condition,
    cfg: &EvalConfig,
    result: anyhow::Result<RunSummary>,
    budget: Option<u64>,
    peak: Option<u64>,
) -> EpisodeRecord {
    let interventions = match condition.base() {
        Condition::Intervened(v) => v.iter().map(|i| i.to_string()).collect(),
        _ => vec![],
    };
    let mode = match condition.base() {
        Condition::MultiNoComm => CommMode::Disabled,
        _ => cfg.comm_mode,
    };
    let transport = match cfg.transport {
        EvalTransport::Local => TransportLabel::LocalProcess,
        EvalTransport::Loopback => TransportLabel::LoopbackNetwork,
    };
    let (coordinators, workers, depth) = shape(scenario);
    let base = |error: Option<String>| EpisodeRecord {
        episode: scenario.name.clone(),
        episode_hash: scenario_hash(scenario),
        condition: condition.to_string(),
        transport,
        backend: BackendKind::DeterministicTest,
        comm_policy: mode.label().into(),
        payload: condition.payload().label().into(),
        dependent: has_dependencies(scenario),
        interventions: interventions.clone(),
        agents: scenario.agents.len(),
        coordinators,
        workers,
        depth,
        tasks: scenario.tasks.len(),
        tasks_correct: 0,
        success: false,
        timed_out: false,
        elapsed_ms: 0,
        decision_us: Lat::default(),
        transport_us: Lat::default(),
        queue_wait_us: Lat::default(),
        messages: 0,
        bytes: 0,
        messages_per_task: 0.0,
        bytes_per_task: 0.0,
        backend_calls: 0,
        backend_time_us: 0,
        ingest_calls: 0,
        ingest_time_us: 0,
        ingest_us: Lat::default(),
        events_ingested: 0,
        budget,
        budget_used: 0,
        budget_exhausted: false,
        peak_rss_kb: peak,
        stale_decisions: 0,
        stale_results: 0,
        duplicate_work: 0,
        invalid_actions: 0,
        request_timeouts: 0,
        coordinator_decisions: 0,
        coordination_invalid: 0,
        reassignments: 0,
        decisions_by_kind: BTreeMap::new(),
        growth: condition.growth(),
        sensorium: condition.sensorium(),
        cases: condition.cases(),
        peak_agents: 0,
        agents_spawned: 0,
        agents_cloned: 0,
        agents_retired: 0,
        agents_specialized: 0,
        growth_refused: BTreeMap::new(),
        cancelled_work: 0,
        payload_items_sent: 0,
        payload_bytes_sent: 0,
        requests_unresolved: 0,
        ingest_failures: 0,
        model_state_resyncs: 0,
        intervention_dropped: 0,
        intervention_delayed: 0,
        intervention_reordered: 0,
        intervention_peer_down: 0,
        counters: BTreeMap::new(),
        traces: Vec::new(),
        superseded_traces: None,
        error,
    };
    let s = match result {
        Ok(s) => s,
        Err(e) => return base(Some(format!("{e:#}"))),
    };
    let c = |k: &str| s.metrics.counters.get(k).copied().unwrap_or(0);
    let tasks = s.tasks.len().max(1) as f64;
    let (messages, bytes) = s
        .tasks
        .iter()
        .fold((0, 0), |(m, b), t| (m + t.messages, b + t.bytes));
    EpisodeRecord {
        transport: s.label.transport,
        backend: s.label.backend,
        tasks_correct: s.tasks.iter().filter(|t| t.correct).count(),
        success: s.all_correct(),
        timed_out: s.timed_out,
        elapsed_ms: s.elapsed_ms,
        decision_us: s.metrics.histograms.get("decision_us").into(),
        transport_us: s.metrics.histograms.get("transport_us").into(),
        queue_wait_us: s.metrics.histograms.get("queue_wait_us").into(),
        messages,
        bytes,
        messages_per_task: messages as f64 / tasks,
        bytes_per_task: bytes as f64 / tasks,
        backend_calls: c("backend_calls"),
        backend_time_us: c("backend_time_us"),
        ingest_calls: c("ingest_calls"),
        ingest_time_us: c("ingest_time_us"),
        ingest_us: s.metrics.histograms.get("ingest_us").into(),
        events_ingested: c("events_ingested"),
        budget_used: s.budget_used,
        budget_exhausted: s.budget_exhausted,
        stale_decisions: c("stale_decisions"),
        stale_results: c("stale_results"),
        duplicate_work: c("duplicate_work"),
        invalid_actions: c("invalid_actions"),
        request_timeouts: c("request_timeouts"),
        coordinator_decisions: c("coordinator_decisions"),
        coordination_invalid: c("coordination_invalid"),
        reassignments: c("reassignments"),
        decisions_by_kind: s
            .metrics
            .counters
            .iter()
            .filter_map(|(k, v)| {
                k.strip_prefix(crate::metrics::DECIDED_PREFIX)
                    .filter(|_| *v > 0)
                    .map(|kind| (kind.to_owned(), *v))
            })
            .collect(),
        peak_agents: c("peak_agents"),
        agents_spawned: c("agents_spawned"),
        agents_cloned: c("agents_cloned"),
        agents_retired: c("agents_retired"),
        agents_specialized: c("agents_specialized"),
        growth_refused: s
            .metrics
            .counters
            .iter()
            .filter_map(|(k, v)| {
                k.strip_prefix("growth_refused.")
                    .filter(|_| *v > 0)
                    .map(|r| (r.to_owned(), *v))
            })
            .collect(),
        cancelled_work: c("cancels_sent")
            + c("tools_aborted")
            + c("tasks_cancelled")
            + c("facts_dropped"),
        payload_items_sent: c("payload_items_sent"),
        payload_bytes_sent: c("payload_bytes_sent"),
        requests_unresolved: c("requests_unresolved"),
        ingest_failures: c("ingest_failures"),
        model_state_resyncs: c("model_state_resyncs"),
        intervention_dropped: c("intervention_dropped"),
        intervention_delayed: c("intervention_delayed"),
        intervention_reordered: c("intervention_reordered"),
        intervention_peer_down: c("intervention_peer_down"),
        counters: s.metrics.counters.clone(),
        ..base(None)
    }
}

/// Runs `suite` × `cfg.conditions`, appending to `out` and skipping recorded pairs.
/// `multi-comm` runs before `single-agent` so the latter can inherit its budget.
pub async fn run(
    suite: &[Scenario],
    cfg: &EvalConfig,
    out: &Path,
    mut progress: impl FnMut(&EpisodeRecord, bool),
) -> anyhow::Result<Vec<EpisodeRecord>> {
    for scenario in suite {
        scenario.validate()?;
    }
    let mut initial_backend = Some((cfg.backend)().await?);
    let identity = run_identity(suite, cfg, initial_backend.as_ref().unwrap().as_ref())?;
    check_identity(out, &identity)?;
    let mut done = completed(out)?;
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(out)
        .with_context(|| format!("opening {}", out.display()))?;
    // A crash may have left a torn last line: start the next record on a fresh line.
    let bytes = std::fs::read(out)?;
    if bytes.last().is_some_and(|b| *b != b'\n') {
        file.write_all(b"\n")?;
    }
    let mut conditions = cfg.conditions.clone();
    conditions.sort_by_key(|c| matches!(c.base(), Condition::SingleAgent));
    let mut records = Vec::new();
    for scenario in suite {
        let hash = scenario_hash(scenario);
        for condition in &conditions {
            let key = (hash.clone(), condition.to_string());
            if let Some(r) = done.get(&key) {
                progress(r, true);
                records.push(r.clone());
                continue;
            }
            let backend = match initial_backend.take() {
                Some(backend) => backend,
                None => (cfg.backend)().await?,
            };
            if backend.model_provenance() != identity.backend_model {
                bail!(
                    "evaluation backend model changed during this run; refusing to append to {}",
                    out.display()
                );
            }
            let (variant, mode, interventions, budget) = match condition.base() {
                Condition::SingleAgent => {
                    let inherited = done
                        .get(&(
                            hash.clone(),
                            condition.rebase(Condition::MultiComm).to_string(),
                        ))
                        .filter(|r| r.error.is_none())
                        .map(|r| r.budget_used);
                    (
                        single_agent(scenario),
                        cfg.comm_mode,
                        Interventions::default(),
                        cfg.budget.or(inherited),
                    )
                }
                Condition::MultiNoComm => (
                    scenario.clone(),
                    CommMode::Disabled,
                    Interventions::default(),
                    None,
                ),
                Condition::MultiComm
                | Condition::MultiNoPayload
                | Condition::MultiAllPayload
                | Condition::Hierarchical
                | Condition::StaticHierarchy
                | Condition::DynamicHierarchy => (
                    scenario.clone(),
                    cfg.comm_mode,
                    Interventions::default(),
                    None,
                ),
                Condition::Flat => (
                    flat(scenario),
                    cfg.comm_mode,
                    Interventions::default(),
                    None,
                ),
                Condition::NoCoordinator => (
                    no_coordinator(scenario),
                    cfg.comm_mode,
                    Interventions::default(),
                    None,
                ),
                Condition::Intervened(list) => (
                    scenario.clone(),
                    cfg.comm_mode,
                    Interventions {
                        list: list.clone(),
                        seed: intervention_seed(cfg.seed, scenario),
                    },
                    None,
                ),
                Condition::With { .. } => unreachable!("base() strips the modifiers"),
            };
            reset_peak_rss();
            // Traces go next to the suite scenario's hash (the resume key). What an earlier,
            // unrecorded run of the pair left there is kept as `<dir>.superseded.<n>`, never
            // deleted (data/README.md).
            let mut superseded = None;
            let trace_dir = match &cfg.traces_dir {
                Some(root) => {
                    let d = trace_run_dir(root, scenario, condition);
                    superseded = supersede(&d)?;
                    std::fs::create_dir_all(&d)
                        .with_context(|| format!("creating {}", d.display()))?;
                    // The scenario as run (single-agent / flat / no-coordinator variant),
                    // named like the suite episode, for extracting peers next to traces.
                    let mut as_run = variant.clone();
                    as_run.name = scenario.name.clone();
                    std::fs::write(d.join("scenario.json"), as_run.to_json())?;
                    Some(d)
                }
                None => None,
            };
            let result = run_one(
                &variant,
                cfg,
                backend,
                mode,
                condition,
                interventions,
                budget,
                trace_dir.as_deref(),
            )
            .await;
            let mut r = record(&variant, condition, cfg, result, budget, peak_rss_kb());
            if let Some(d) = &trace_dir {
                let mut files: Vec<String> = std::fs::read_dir(d)?
                    .filter_map(|e| e.ok().map(|e| e.path()))
                    .filter(|p| p.extension().is_some_and(|x| x == "jsonl"))
                    .map(|p| p.display().to_string())
                    .collect();
                files.sort();
                r.traces = files;
            }
            r.superseded_traces = superseded.map(|p| p.display().to_string());
            // Resume key is the *suite* scenario, not the transformed variant.
            r.episode = scenario.name.clone();
            r.episode_hash = hash.clone();
            serde_json::to_writer(&mut file, &r)?;
            file.write_all(b"\n")?;
            file.flush()?;
            progress(&r, false);
            done.insert(key, r.clone());
            records.push(r);
        }
    }
    Ok(records)
}

/// Aggregate over episodes of one condition.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConditionSummary {
    pub condition: String,
    pub episodes: usize,
    pub errors: usize,
    pub success_rate: f64,
    /// Success rate over dependency-chain episodes (`None` if there are none).
    pub success_rate_dependent: Option<f64>,
    /// Success rate over episodes without dependencies (`None` if there are none).
    pub success_rate_independent: Option<f64>,
    pub mean_elapsed_ms: f64,
    pub mean_decision_p50_us: f64,
    pub mean_decision_p95_us: f64,
    pub mean_decision_p99_us: f64,
    pub mean_transport_p50_us: f64,
    pub mean_transport_p95_us: f64,
    pub mean_transport_p99_us: f64,
    pub mean_queue_p50_us: f64,
    pub mean_queue_p95_us: f64,
    pub mean_queue_p99_us: f64,
    pub mean_messages_per_task: f64,
    pub mean_bytes_per_task: f64,
    pub mean_payload_items: f64,
    pub mean_payload_bytes: f64,
    pub mean_backend_calls: f64,
    pub mean_backend_time_ms: f64,
    pub mean_ingest_calls: f64,
    pub mean_ingest_time_ms: f64,
    /// Mean wall time the backend spent serving one *decision* (its ingest share excluded).
    /// Zero when no decision was served.
    pub mean_decision_served_ms: f64,
    pub max_peak_rss_kb: Option<u64>,
    pub stale_decisions: u64,
    pub stale_results: u64,
    pub duplicate_work: u64,
    pub invalid_actions: u64,
    pub request_timeouts: u64,
    pub mean_coordinator_decisions: f64,
    pub coordination_invalid: u64,
    pub reassignments: u64,
    pub mean_peak_agents: f64,
    pub agents_spawned: u64,
    pub agents_cloned: u64,
    pub agents_retired: u64,
    pub agents_specialized: u64,
    pub growth_refused: BTreeMap<String, u64>,
    /// Mean committed decisions per episode, per action kind.
    pub mean_decisions_by_kind: BTreeMap<String, f64>,
    /// Correct root tasks / root tasks, over all episodes.
    pub task_rate: f64,
    /// Committed `defer` decisions / committed decisions (episodes without error).
    pub defer_share: f64,
    pub cancelled_work: u64,
    pub requests_unresolved: u64,
    pub interventions_applied: u64,
}

pub fn aggregate(records: &[EpisodeRecord]) -> Vec<ConditionSummary> {
    let mut by: BTreeMap<&str, Vec<&EpisodeRecord>> = BTreeMap::new();
    for r in records {
        by.entry(r.condition.as_str()).or_default().push(r);
    }
    by.into_iter()
        .map(|(condition, rs)| {
            let n = rs.len() as f64;
            let ok: Vec<&&EpisodeRecord> = rs.iter().filter(|r| r.error.is_none()).collect();
            let m = |f: &dyn Fn(&EpisodeRecord) -> f64| {
                if ok.is_empty() {
                    0.0
                } else {
                    ok.iter().map(|r| f(r)).sum::<f64>() / ok.len() as f64
                }
            };
            let sum = |f: &dyn Fn(&EpisodeRecord) -> u64| rs.iter().map(|r| f(r)).sum::<u64>();
            let rate = |dependent: bool| {
                let sel: Vec<&&EpisodeRecord> =
                    rs.iter().filter(|r| r.dependent == dependent).collect();
                (!sel.is_empty())
                    .then(|| sel.iter().filter(|r| r.success).count() as f64 / sel.len() as f64)
            };
            ConditionSummary {
                condition: condition.into(),
                episodes: rs.len(),
                errors: rs.len() - ok.len(),
                success_rate: rs.iter().filter(|r| r.success).count() as f64 / n,
                success_rate_dependent: rate(true),
                success_rate_independent: rate(false),
                mean_elapsed_ms: m(&|r| r.elapsed_ms as f64),
                mean_decision_p50_us: m(&|r| r.decision_us.p50 as f64),
                mean_decision_p95_us: m(&|r| r.decision_us.p95 as f64),
                mean_decision_p99_us: m(&|r| r.decision_us.p99 as f64),
                mean_transport_p50_us: m(&|r| r.transport_us.p50 as f64),
                mean_transport_p95_us: m(&|r| r.transport_us.p95 as f64),
                mean_transport_p99_us: m(&|r| r.transport_us.p99 as f64),
                mean_queue_p50_us: m(&|r| r.queue_wait_us.p50 as f64),
                mean_queue_p95_us: m(&|r| r.queue_wait_us.p95 as f64),
                mean_queue_p99_us: m(&|r| r.queue_wait_us.p99 as f64),
                mean_messages_per_task: m(&|r| r.messages_per_task),
                mean_bytes_per_task: m(&|r| r.bytes_per_task),
                mean_payload_items: m(&|r| r.payload_items_sent as f64),
                mean_payload_bytes: m(&|r| r.payload_bytes_sent as f64),
                mean_backend_calls: m(&|r| r.backend_calls as f64),
                mean_backend_time_ms: m(&|r| r.backend_time_us as f64 / 1000.0),
                mean_ingest_calls: m(&|r| r.ingest_calls as f64),
                mean_ingest_time_ms: m(&|r| r.ingest_time_us as f64 / 1000.0),
                mean_decision_served_ms: m(&|r| {
                    let decision_us = r.backend_time_us.saturating_sub(r.ingest_time_us);
                    decision_us as f64 / 1000.0 / r.backend_calls.max(1) as f64
                }),
                max_peak_rss_kb: rs.iter().filter_map(|r| r.peak_rss_kb).max(),
                stale_decisions: sum(&|r| r.stale_decisions),
                stale_results: sum(&|r| r.stale_results),
                duplicate_work: sum(&|r| r.duplicate_work),
                invalid_actions: sum(&|r| r.invalid_actions),
                request_timeouts: sum(&|r| r.request_timeouts),
                mean_coordinator_decisions: m(&|r| r.coordinator_decisions as f64),
                coordination_invalid: sum(&|r| r.coordination_invalid),
                reassignments: sum(&|r| r.reassignments),
                mean_peak_agents: m(&|r| r.peak_agents as f64),
                agents_spawned: sum(&|r| r.agents_spawned),
                agents_cloned: sum(&|r| r.agents_cloned),
                agents_retired: sum(&|r| r.agents_retired),
                agents_specialized: sum(&|r| r.agents_specialized),
                growth_refused: {
                    let mut by: BTreeMap<String, u64> = BTreeMap::new();
                    for r in &rs {
                        for (k, v) in &r.growth_refused {
                            *by.entry(k.clone()).or_default() += v;
                        }
                    }
                    by
                },
                mean_decisions_by_kind: {
                    let mut by: BTreeMap<String, f64> = BTreeMap::new();
                    for r in &ok {
                        for (k, v) in &r.decisions_by_kind {
                            *by.entry(k.clone()).or_default() += *v as f64;
                        }
                    }
                    by.values_mut().for_each(|v| *v /= ok.len().max(1) as f64);
                    by
                },
                task_rate: {
                    let tasks: usize = rs.iter().map(|r| r.tasks).sum();
                    rs.iter().map(|r| r.tasks_correct).sum::<usize>() as f64 / tasks.max(1) as f64
                },
                defer_share: {
                    let all: u64 = ok.iter().flat_map(|r| r.decisions_by_kind.values()).sum();
                    let defer: u64 = ok
                        .iter()
                        .filter_map(|r| r.decisions_by_kind.get(swarm_model::catalog::DEFER))
                        .sum();
                    defer as f64 / all.max(1) as f64
                },
                cancelled_work: sum(&|r| r.cancelled_work),
                requests_unresolved: sum(&|r| r.requests_unresolved),
                interventions_applied: sum(&|r| {
                    r.intervention_dropped
                        + r.intervention_delayed
                        + r.intervention_reordered
                        + r.intervention_peer_down
                }),
            }
        })
        .collect()
}

/// Markdown summary table (one row per condition) with the run labels.
pub fn markdown(summaries: &[ConditionSummary], records: &[EpisodeRecord]) -> String {
    let labels: Vec<String> = {
        let mut v: Vec<String> = records
            .iter()
            .map(|r| {
                format!(
                    "transport={} backend={} comm={}",
                    r.transport.label(),
                    r.backend.label(),
                    r.comm_policy
                )
            })
            .collect();
        v.sort();
        v.dedup();
        v
    };
    let mut out = String::new();
    out.push_str("# Evaluation summary\n\n");
    for l in &labels {
        out.push_str(&format!("- {l}\n"));
    }
    if records
        .iter()
        .any(|r| r.backend == BackendKind::DeterministicTest)
    {
        out.push_str("- NOTE: deterministic-test backend = no ML; success reflects the rule table, not a model.\n");
    }
    out.push_str(
        "\n| condition | episodes | errors | success | success dep/indep | time ms | decision p50/p95/p99 µs | transport p50/p95/p99 µs | queue p50/p95/p99 µs | msgs/task | bytes/task | payload items/bytes | unresolved | backend calls | backend ms | decision served ms | ingest calls | ingest ms | peak RSS MB | stale dec/res | dup work | invalid | cancelled | interventions | coord decisions | timeouts | reassigned | tasks solved | defer share |\n",
    );
    out.push_str(
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n",
    );
    let pct = |r: Option<f64>| r.map_or("-".into(), |r| format!("{:.0}%", 100.0 * r));
    for s in summaries {
        out.push_str(&format!(
            "| {} | {} | {} | {:.0}% | {}/{} | {:.0} | {:.0}/{:.0}/{:.0} | {:.0}/{:.0}/{:.0} | {:.0}/{:.0}/{:.0} | {:.1} | {:.0} | {:.1}/{:.0} | {} | {:.1} | {:.1} | {:.1} | {:.1} | {:.1} | {} | {}/{} | {} | {} | {} | {} | {:.1} | {} | {} | {:.0}% | {:.0}% |\n",
            s.condition,
            s.episodes,
            s.errors,
            100.0 * s.success_rate,
            pct(s.success_rate_dependent),
            pct(s.success_rate_independent),
            s.mean_elapsed_ms,
            s.mean_decision_p50_us,
            s.mean_decision_p95_us,
            s.mean_decision_p99_us,
            s.mean_transport_p50_us,
            s.mean_transport_p95_us,
            s.mean_transport_p99_us,
            s.mean_queue_p50_us,
            s.mean_queue_p95_us,
            s.mean_queue_p99_us,
            s.mean_messages_per_task,
            s.mean_bytes_per_task,
            s.mean_payload_items,
            s.mean_payload_bytes,
            s.requests_unresolved,
            s.mean_backend_calls,
            s.mean_backend_time_ms,
            s.mean_decision_served_ms,
            s.mean_ingest_calls,
            s.mean_ingest_time_ms,
            s.max_peak_rss_kb.map_or("-".into(), |k| format!("{:.0}", k as f64 / 1024.0)),
            s.stale_decisions,
            s.stale_results,
            s.duplicate_work,
            s.invalid_actions,
            s.cancelled_work,
            s.interventions_applied,
            s.mean_coordinator_decisions,
            s.request_timeouts,
            s.reassignments,
            100.0 * s.task_rate,
            100.0 * s.defer_share,
        ));
    }
    out
}

/// Loads scenario files (JSON) from files or directories (non-recursive, `*.json`).
pub fn load_suite(paths: &[PathBuf]) -> anyhow::Result<Vec<Scenario>> {
    let mut files = Vec::new();
    for p in paths {
        if p.is_dir() {
            let mut v: Vec<PathBuf> = std::fs::read_dir(p)?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|f| f.extension().is_some_and(|x| x == "json"))
                .collect();
            v.sort();
            files.extend(v);
        } else {
            files.push(p.clone());
        }
    }
    if files.is_empty() {
        bail!("no scenario files found");
    }
    files
        .iter()
        .map(|f| {
            Scenario::from_json(&std::fs::read_to_string(f)?)
                .with_context(|| format!("scenario {}", f.display()))
        })
        .collect()
}

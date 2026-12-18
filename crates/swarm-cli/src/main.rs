//! `swarm` CLI.

use std::net::SocketAddr;
use std::os::unix::fs::DirBuilderExt;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, bail};
use clap::{Args, Parser, Subcommand, ValueEnum};
use swarm_core::deploy::{
    self, ControllerFileConfig, LaunchSpec, NodeFileConfig, PeerFile, ScenarioSource, keygen,
    load_key, read_toml, resolve, write_toml,
};
use swarm_core::driver::{Interrupt, RunConfig, RunSummary, control, drive, run_local};
use swarm_core::metrics::TransportLabel;
use swarm_core::persist::Durability;
use swarm_core::policy::{CommMode, DecisionPolicy, PayloadMode};
use swarm_core::protocol::{ControlEvent, ControlRequest};
use swarm_core::scenario::Scenario;
use swarm_core::source_memory::{SourceMemory, SourceTargetLink};
use swarm_core::transport::{bind_endpoint, node_id, peer_client};
use swarm_model::adapter::{AdapterBackend, AdapterOptions, AdapterPath};
use swarm_model::{
    AgentId, CommRequest, CommTopic, DeterministicTestBackend, InferenceBackend, ModelError,
    ShardedBackend,
};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::{Child, Command};

mod bench;

#[derive(Parser)]
#[command(name = "swarm", about = "Cooperative RWKV/CLM agent swarm runtime")]
struct Cli {
    #[command(subcommand)]
    command: Cmd,
}

#[derive(Subcommand)]
// One clap command tree, built once at startup: the variant sizes are irrelevant to anything the
// binary does after `Cli::parse`, and boxing a subcommand would only complicate the derive.
#[allow(clippy::large_enum_variant)]
enum Cmd {
    /// Run demos.
    Demo {
        #[command(subcommand)]
        demo: Demo,
    },
    /// Write a new node secret key (hex, 0600, never overwrites) plus its public endpoint
    /// id as `<out>` with extension `.id`, and print the id.
    Keygen {
        #[arg(long)]
        out: PathBuf,
    },
    /// Run a node hosting some agents (TOML config; see docs/ARCHITECTURE.md).
    Node {
        #[arg(long)]
        config: PathBuf,
        /// Overrides the config's backend settings when given.
        #[command(flatten)]
        backend: BackendOverride,
    },
    /// Benchmarks: serialization, local vs Iroh delivery, backpressure, ingestion, decisions.
    Bench(bench::BenchArgs),
    /// Evaluation harness over a scenario suite (resumable JSONL + JSON/markdown summary).
    Eval(Box<EvalArgs>),
    /// Generate or validate scenario files (docs/SCENARIO_FORMAT.md).
    Scenario {
        #[command(subcommand)]
        cmd: ScenarioCmd,
    },
    /// Case memory (docs/ARCHITECTURE.md, "Case memory"): the archivist and store tools.
    Cases {
        #[command(subcommand)]
        cmd: CasesCmd,
    },
}

#[derive(Subcommand)]
enum CasesCmd {
    /// Run distinct creator-curated synthetic TRAIN episodes with explicitly
    /// linked prior source reads, paired target controls and an observed correction.
    /// This is not a measured benefit claim or release/promotion evidence.
    SourceRun {
        /// Existing private AGPL service socket (issuer.key must share its directory).
        #[arg(long)]
        service: PathBuf,
        /// New private output directory; must not already exist.
        #[arg(long)]
        out: PathBuf,
        /// Exact reviewed Rust cooperative-generator source file to bind in
        /// the immutable, creator-authenticated synthetic TRAIN manifest.
        #[arg(long)]
        generator_source: PathBuf,
        /// Inclusive bounded seed schedule for later independently generated
        /// episodes; the four-episode example uses seeds 7–10.
        #[arg(long, default_value_t = 0)]
        seed_first: u64,
        #[arg(long, default_value_t = 1_000_000)]
        seed_last: u64,
        #[arg(long, default_value_t = 7)]
        source_seed: u64,
        #[arg(long, default_value_t = 9)]
        target_seed: u64,
        #[arg(long, default_value_t = 10)]
        later_seed: u64,
        /// Optional real same-question later episode: it must yield an
        /// observed changed answer before superseding the first source.
        #[arg(long)]
        correction_seed: Option<u64>,
    },
    /// Archivist: append the cases of finished runs (traces + outcome.json, and teacher
    /// labels of simulator points of the same split) to a store; append-only, idempotent.
    Build {
        /// Run directories (`outcome.json` and/or `traces/`); repeatable.
        #[arg(long = "run", required = true)]
        runs: Vec<PathBuf>,
        /// Store directory (created with a manifest if missing).
        #[arg(long)]
        store: PathBuf,
        /// Split of the runs and the store (only `train` stores are ever retrieved from).
        #[arg(long)]
        split: String,
        /// Policy / bundle identity (default: outcome.json's head tree sha256).
        #[arg(long)]
        policy_sha: Option<String>,
        /// Aggregated teacher label rows (teach aggregate output); repeatable.
        #[arg(long = "teacher-labels")]
        teacher_labels: Vec<PathBuf>,
    },
    /// Store statistics (JSON).
    Stats {
        #[arg(long)]
        store: PathBuf,
    },
    /// Write a new, derived store: duplicates merged, low-utility cases pruned. The source
    /// store is never modified.
    Housekeep {
        #[arg(long)]
        store: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value_t = 8)]
        min_retrievals: u64,
        #[arg(long, default_value_t = 0.2)]
        min_utility: f64,
    },
}

#[derive(Subcommand)]
enum Demo {
    /// All agents in one process, irpc local channels (no serialization).
    Local(LocalArgs),
    /// `swarm node` processes (two, or `--nodes K`) over Iroh; by default kills n2 mid-task,
    /// restarts it and recovers.
    TwoProcess(TwoProcessArgs),
    /// Drive already-running nodes (e.g. on different hosts) from a controller config.
    Controller {
        #[arg(long)]
        config: PathBuf,
        #[arg(long)]
        metrics_json: Option<String>,
        /// Leave the nodes running afterwards.
        #[arg(long)]
        keep_nodes: bool,
    },
}

#[derive(Subcommand)]
enum ScenarioCmd {
    /// Print the built-in cooperative scenario (or, with `--hierarchical`, the
    /// hierarchical workload shaped by the `--hier-*` flags; with `--small-team`, the
    /// too-small growth team) as JSON.
    Generate {
        #[arg(long, default_value_t = 3)]
        agents: usize,
        #[arg(long, default_value_t = 7)]
        seed: u64,
        /// Dependency-chain variant (orbit/fuel queries need the codename evidence), for
        /// every generator.
        #[arg(long)]
        dependent: bool,
        #[command(flatten)]
        hier: HierArgs,
        /// Generate the hierarchical workload (coordinator tree over worker clones).
        #[arg(long)]
        hierarchical: bool,
        /// Generate the too-small growth team (`scenario::small_team_with_dependency`):
        /// this many workers report to `c0`, the `--small-team-pool` workers to no one.
        #[arg(long, conflicts_with = "hierarchical", requires = "small_team_pool")]
        small_team: Option<usize>,
        /// Pool workers of `--small-team`: they hold the other topics but belong to no team.
        #[arg(long, requires = "small_team")]
        small_team_pool: Option<usize>,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Validate a scenario file.
    Validate { path: PathBuf },
}

/// Growth budgets of the `dynamic-hierarchy` condition (docs/ARCHITECTURE.md, "Dynamic
/// growth"; defaults = `GrowthConfig::default()`).
#[derive(Args, Clone, Copy)]
struct GrowthArgs {
    #[arg(long, default_value_t = 32)]
    growth_max_agents: usize,
    #[arg(long, default_value_t = 4)]
    growth_max_children: usize,
    #[arg(long, default_value_t = 2)]
    growth_max_generation: u8,
    #[arg(long, default_value_t = 500)]
    growth_cooldown_ms: u64,
    #[arg(long, default_value_t = 3)]
    growth_overload: u32,
}

impl GrowthArgs {
    fn config(self) -> swarm_core::policy::growth::GrowthConfig {
        swarm_core::policy::growth::GrowthConfig {
            enabled: false,
            max_agents_per_node: self.growth_max_agents,
            max_children_per_agent: self.growth_max_children,
            max_generation: self.growth_max_generation,
            spawn_cooldown_ms: self.growth_cooldown_ms,
            overload_open_tasks: self.growth_overload,
            ..Default::default()
        }
    }
}

/// Shape of generated hierarchical scenarios (docs/SCENARIO_FORMAT.md).
#[derive(Args, Clone, Copy)]
struct HierArgs {
    /// Worker actors (2..=64).
    #[arg(long, default_value_t = 8)]
    hier_workers: usize,
    /// Coordinator layers (1..=3).
    #[arg(long, default_value_t = 2)]
    hier_depth: usize,
    /// Sub-coordinators per coordinator.
    #[arg(long, default_value_t = 2)]
    hier_fanout: usize,
    /// Clones per holding group.
    #[arg(long, default_value_t = 2)]
    hier_replicas: usize,
}

impl HierArgs {
    fn params(self, dependent: bool) -> swarm_core::scenario::HierParams {
        swarm_core::scenario::HierParams {
            workers: self.hier_workers,
            depth: self.hier_depth,
            fanout: self.hier_fanout,
            replicas: self.hier_replicas,
            dependent,
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
enum PolicyChoice {
    /// Decision candidates scored by the backend; recipients chosen by a rule table.
    Deterministic,
}

/// Communication policy (send-or-not, type, recipients).
#[derive(Clone, Copy, Debug, ValueEnum)]
enum CommPolicyChoice {
    /// Rule table over peer descriptors.
    Deterministic,
    /// Backend `score_communication` heads; fails if the backend does not support them.
    Learned,
    /// Disable peer communication without changing the decision backend.
    Disabled,
}

impl From<CommPolicyChoice> for CommMode {
    fn from(c: CommPolicyChoice) -> Self {
        match c {
            CommPolicyChoice::Deterministic => CommMode::Deterministic,
            CommPolicyChoice::Learned => CommMode::Learned,
            CommPolicyChoice::Disabled => CommMode::Disabled,
        }
    }
}

/// Whether a message attaches payload items, for the payload-ablation arms of issue #17.
#[derive(Clone, Copy, Debug, ValueEnum, Default)]
enum PayloadChoice {
    /// Chosen by the communication mode: `deterministic` attaches the requested fact's held
    /// `needs` (oracle-style rule); `learned` uses the payload head.
    #[default]
    Policy,
    /// Never attach payload items.
    None,
    /// Attach every held item (payload byte cost without selection).
    All,
}

impl From<PayloadChoice> for PayloadMode {
    fn from(c: PayloadChoice) -> Self {
        match c {
            PayloadChoice::Policy => PayloadMode::Policy,
            PayloadChoice::None => PayloadMode::None,
            PayloadChoice::All => PayloadMode::All,
        }
    }
}

fn decision_policy_with_options(
    mode: CommMode,
    actionable_margin: Option<f32>,
    payload: PayloadMode,
    commands_for_coordinators: bool,
) -> Arc<DecisionPolicy> {
    let mut p = DecisionPolicy::default();
    p.comm.mode = mode;
    p.comm.payload = payload;
    p.actionable_margin = actionable_margin;
    p.commands_for_coordinators = commands_for_coordinators;
    Arc::new(p)
}

/// With the learned communication policy, refuse to start unless the backend really
/// implements `score_communication` (no silent fallback to the rule table).
async fn check_comm_support(
    mode: CommMode,
    backend: &Arc<dyn InferenceBackend>,
) -> anyhow::Result<()> {
    if mode != CommMode::Learned {
        return Ok(());
    }
    if backend.info().kind == swarm_model::BackendKind::Reference {
        bail!(
            "--comm-policy learned requires --backend hybrid: the trained communication heads \
             come with the hybrid (Stage D) checkpoint, the reference backend has none"
        );
    }
    // The heads were trained against the runtime's plan rules; they must match ours.
    if let Some(p) = backend.comm_head_params() {
        let ours = swarm_core::policy::CommunicationPolicy::default();
        let close = |a: f32, b: f32| (a - b).abs() <= 1e-6;
        if !close(p.hedge_margin, ours.hedge_margin)
            || !close(p.payload_threshold, ours.payload_threshold)
        {
            bail!(
                "--comm-policy learned: the communication heads were trained with hedge_margin {} / \
                 payload_threshold {}, this runtime uses {} / {}",
                p.hedge_margin,
                p.payload_threshold,
                ours.hedge_margin,
                ours.payload_threshold
            );
        }
    }
    let probe = AgentId::new("__comm_probe");
    backend.init_state(&probe, 0).await?;
    let snap = backend.snapshot(&probe).await?;
    let request = CommRequest {
        packet: swarm_model::DecisionPacket {
            question: "capability probe: may this backend score communication?".into(),
            ..Default::default()
        },
        about: CommTopic {
            fact: "probe".into(),
            topic: "probe".into(),
            query: "probe".into(),
        },
        message_types: vec![swarm_model::catalog::MSG_EVIDENCE_REQUEST.into()],
        recipients: vec![],
        payload_items: vec![],
        max_recipients: 1,
    };
    let result = backend.score_communication(&snap, &request).await;
    backend.release(snap.id).await.ok();
    backend.drop_state(&probe).await.ok();
    match result {
        Ok(_) => Ok(()),
        Err(ModelError::Unsupported(what)) => bail!(
            "--comm-policy learned: the {} backend does not support {what}",
            backend.info().kind.label()
        ),
        Err(e) => Err(anyhow::anyhow!(e)).context("probing score_communication"),
    }
}

/// Inference backends selectable from the CLI and node configs. Model-adapter backends
/// (`reference`, `hybrid`) talk to the Python model adapter over `--adapter-socket`.
/// Labels always come from the backend's reported `info().kind`, never from this flag.
#[derive(Clone, Copy, Debug, ValueEnum)]
pub enum BackendChoice {
    /// No ML; rule-based scores over a hash-chain state. For runtime tests only.
    DeterministicTest,
    /// Released CLM-v0.1-8B (+ Qwen3 encoder) on the explicit decision packet, via the adapter.
    Reference,
    /// RWKV state -> trained projection -> CLM action space, via the adapter.
    Hybrid,
}

impl std::str::FromStr for BackendChoice {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> anyhow::Result<Self> {
        <Self as ValueEnum>::from_str(s, true)
            .map_err(|e| anyhow::anyhow!("unknown backend {s:?}: {e}"))
    }
}

#[derive(Args, Clone, Debug)]
struct BackendArgs {
    #[arg(long, value_enum, default_value = "deterministic-test")]
    backend: BackendChoice,
    /// Unix socket of the Python model adapter (required for reference/hybrid). Several,
    /// comma separated, are used as shards of one backend: the swarm's agents are spread over
    /// them, which is how one node decides on more than one GPU or host.
    #[arg(long, value_delimiter = ',')]
    adapter_socket: Vec<PathBuf>,
    /// Per-call adapter timeout (default 600 s; the first call may pay kernel compilation).
    #[arg(long)]
    adapter_timeout_s: Option<u64>,
    /// With several adapter shards: move the busiest agent off a loaded shard once the imbalance
    /// is at least 2x (off by default until an arm shows it pays).
    #[arg(long)]
    shard_rebalance: bool,
}

#[derive(Args, Clone, Debug)]
struct BackendOverride {
    #[arg(long, value_enum)]
    backend: Option<BackendChoice>,
    #[arg(long, value_delimiter = ',')]
    adapter_socket: Vec<PathBuf>,
    #[arg(long)]
    adapter_timeout_s: Option<u64>,
    #[arg(long)]
    shard_rebalance: bool,
    #[arg(long, value_enum)]
    comm_policy: Option<CommPolicyChoice>,
}

pub async fn backend(
    choice: BackendChoice,
    sockets: &[PathBuf],
    timeout_s: Option<u64>,
    shard_rebalance: bool,
) -> anyhow::Result<Arc<dyn InferenceBackend>> {
    let path = match choice {
        BackendChoice::DeterministicTest => {
            return Ok(Arc::new(DeterministicTestBackend::default()));
        }
        BackendChoice::Reference => AdapterPath::Reference,
        BackendChoice::Hybrid => AdapterPath::Hybrid,
    };
    if sockets.is_empty() {
        bail!("--backend {choice:?} needs --adapter-socket");
    }
    let mut shards: Vec<Arc<dyn InferenceBackend>> = Vec::with_capacity(sockets.len());
    for socket in sockets {
        shards.push(connect_shard(choice, path, socket, timeout_s).await?);
    }
    if shards.len() == 1 {
        return Ok(shards.remove(0));
    }
    eprintln!(
        "spreading this node's agents over {} backend shards ({})",
        shards.len(),
        sockets
            .iter()
            .map(|s| s.display().to_string())
            .collect::<Vec<_>>()
            .join(", ")
    );
    let mut sharded = ShardedBackend::new(shards)?;
    if shard_rebalance {
        sharded = sharded.with_rebalance(swarm_model::RebalanceConfig {
            enabled: true,
            ..Default::default()
        });
        eprintln!("shard rebalance policy on (2x imbalance, 40 routed ops)");
    }
    Ok(Arc::new(sharded))
}

async fn connect_shard(
    choice: BackendChoice,
    path: AdapterPath,
    socket: &Path,
    timeout_s: Option<u64>,
) -> anyhow::Result<Arc<dyn InferenceBackend>> {
    let mut opts = AdapterOptions::new(socket, path);
    if let Some(s) = timeout_s {
        opts.call_timeout = Duration::from_secs(s);
    }
    match AdapterBackend::connect(&opts).await {
        Ok(b) => {
            eprintln!(
                "connected to model adapter at {}: backend reports kind {}",
                socket.display(),
                b.info().kind.label()
            );
            Ok(Arc::new(b))
        }
        Err(swarm_model::ModelError::Unsupported(what))
            if matches!(choice, BackendChoice::Hybrid) =>
        {
            bail!(
                "hybrid backend unavailable: the adapter has no trained RWKV->CLM projection loaded ({what})"
            )
        }
        Err(e) => Err(anyhow::anyhow!(e))
            .with_context(|| format!("connecting to model adapter at {}", socket.display())),
    }
}

#[derive(Args)]
struct LocalArgs {
    /// Number of agents for the built-in scenario (2..=4).
    #[arg(long, default_value_t = 3)]
    agents: usize,
    /// `builtin:cooperative`, `builtin:cooperative-dependent` or a path to a scenario JSON
    /// file.
    #[arg(long, default_value = "builtin:cooperative")]
    scenario: String,
    #[arg(long, default_value_t = 7)]
    seed: u64,
    #[arg(long, value_enum, default_value = "deterministic")]
    policy: PolicyChoice,
    #[arg(long, value_enum, default_value = "deterministic")]
    comm_policy: CommPolicyChoice,
    /// Whether messages attach payload items (`policy`: chosen by the communication mode,
    /// `none`: never, `all`: every held item).
    #[arg(long, value_enum, default_value = "policy")]
    payload: PayloadChoice,
    #[command(flatten)]
    backend: BackendArgs,
    /// Write the summary + metrics JSON here (`-` for stdout).
    #[arg(long)]
    metrics_json: Option<String>,
    /// Write runtime events incl. ingest/decision traces as JSON lines
    /// (docs/TRACE_FORMAT.md).
    #[arg(long)]
    events_jsonl: Option<PathBuf>,
    #[arg(long)]
    timeout_ms: Option<u64>,
    /// Request no-activity timeout; unset scales with the hosted agent count (five seconds up to
    /// eight agents, twenty above, docs/RESULTS.md swarm-scale-coordination).
    #[arg(long)]
    request_timeout_ms: Option<u64>,
    /// Shared node inference scheduling threshold (decision calls + ingested events).
    #[arg(long, value_parser = clap::value_parser!(u64).range(1..))]
    budget: Option<u64>,
    /// Merge all documents and tasks into one agent using the standard solo baseline.
    #[arg(long)]
    single_agent: bool,
    /// Defer-margin rule (docs/RESULTS.md, `defer-margin-kinds-arm`): prefer an action over
    /// defer/wait when a fact is known and the best actionable candidate sits within this many
    /// score points. Shipped default 7; `0` = plain argmax.
    #[arg(long, default_value_t = 7.0)]
    actionable_margin: f32,
    /// Allow shard-less coordinators to propose and run environment commands (default: false, issue #141).
    #[arg(long, default_value_t = false)]
    commands_for_coordinators: bool,
    /// Number of latent vectors sent after eligible decision-caused messages (0 disables).
    #[arg(long, default_value_t = 0)]
    latent_k: u32,
    /// Delegation depth of root tasks: the protocol's root depth (2) by default; 0 or 1 are a
    /// measurement opt-in (issue #17). Higher values are refused.
    #[arg(long, default_value_t = swarm_core::agent::ROOT_DEPTH_BUDGET,
          value_parser = clap::value_parser!(u8).range(0..=swarm_core::agent::ROOT_DEPTH_BUDGET as i64))]
    root_depth_budget: u8,
    /// Task environment: a Unix domain socket (one JSON object per line, see
    /// docs/ARCHITECTURE.md "Task environments") that proposes candidate commands each step
    /// and runs the chosen one. Enables the `run_command` action; without it the node never
    /// offers one.
    #[arg(long)]
    environment_socket: Option<PathBuf>,
    /// Deadline of one environment op (propose or run).
    #[arg(long, default_value_t = 30_000)]
    environment_timeout_ms: u64,
    /// The run's shared SQLite database: one file every agent reads and writes, reachable by
    /// `sql` proposals (docs/ARCHITECTURE.md, "Shared database"). Without it a node never
    /// offers a statement, exactly as without `--environment-socket` it never offers a command.
    #[arg(long)]
    shared_db: Option<PathBuf>,
    /// Put the database's `notes` rows into every decision packet (`note.<agent>/<task>.<key>`),
    /// so the RWKV head conditions on what any agent left there. Needs `--shared-db`.
    #[arg(long, requires = "shared_db")]
    packet_notes: bool,
    /// Claims rule over those rows: a peer's fresh `claim:<fact>` row withdraws this agent's own
    /// fetch or request for that fact (docs/RESULTS.md). Needs `--packet-notes`.
    #[arg(long, requires = "packet_notes")]
    claims: bool,
    /// How long a claim stays authoritative before its fact is fetched anyway (default 30 s).
    #[arg(long, default_value_t = 30_000)]
    claim_ttl_ms: u64,
    /// Decisions a live environment proposal may stay unselected before the runtime drops it
    /// (default 3). A live proposal withholds completion, so this is what keeps a head that
    /// never picks `run_command` from stranding the task.
    #[arg(long, default_value_t = 3)]
    max_proposal_idle: u32,
    /// Durable node state: agent event logs, inbox journals and checkpoints land under this
    /// directory. Without it the run is in-memory and no agent state can be seeded later.
    #[arg(long)]
    data_dir: Option<PathBuf>,
    /// Start an agent from a *saved* agent of an earlier durable run:
    /// `--seed-state a0=<that run's data-dir>`. The model's memory is restored (the event
    /// offset continues from the seed's), the tasks are this run's. docs/RESULTS.md,
    /// "Seeded agents".
    #[arg(long, value_name = "AGENT=DATA_DIR")]
    seed_state: Option<String>,
    /// Runtime-driven topology growth (spawn / clone / specialize / retire) under the budgets
    /// below; a clone's state is shared with its parent when the backend can (`fork_state`).
    #[arg(long)]
    growth: bool,
    #[command(flatten)]
    growth_budgets: GrowthArgs,
}

/// Parses `--seed-state <agent>=<data-dir>` into the checkpoint file of that saved agent.
fn seed_state(spec: &str) -> anyhow::Result<swarm_core::driver::SeedState> {
    let (agent, dir) = spec
        .split_once('=')
        .with_context(|| format!("--seed-state wants <agent>=<data-dir>, got {spec:?}"))?;
    anyhow::ensure!(
        !agent.is_empty() && agent != "." && agent != ".." && !agent.contains(['/', '\\', '\0']),
        "--seed-state: invalid agent id {agent:?} (must be a single safe path segment)"
    );
    let checkpoint = PathBuf::from(dir)
        .join("agents")
        .join(agent)
        .join(swarm_core::agent::CHECKPOINT_FILE);
    anyhow::ensure!(
        checkpoint.is_file(),
        "--seed-state: {} holds no checkpoint for agent {agent}",
        checkpoint.display()
    );
    Ok(swarm_core::driver::SeedState {
        agent: swarm_core::protocol::AgentId::new(agent),
        checkpoint,
    })
}

#[derive(Args)]
struct TwoProcessArgs {
    /// Scenario: `builtin:cooperative`, `builtin:cooperative-dependent` (both take
    /// `--agents` and `--seed`) or a scenario JSON file, copied into the run directory.
    /// Scenario agent i runs on node `n<i mod K + 1>` (K = `--nodes`); with two nodes that
    /// is the index-parity split of `swarm eval --transport loopback`.
    #[arg(long, default_value = "builtin:cooperative")]
    scenario: String,
    #[arg(long, default_value_t = 4)]
    agents: usize,
    #[arg(long, default_value_t = 7)]
    seed: u64,
    /// Node processes K. `--nodes` equal to the team size gives every agent its own node.
    /// `--addr1`/`--addr2` and the interruption need exactly two.
    #[arg(long, default_value_t = 2, value_parser = clap::value_parser!(u16).range(2..))]
    nodes: u16,
    /// Directory for keys, configs, data dirs, logs and traces (a fresh `run-*` subdir).
    #[arg(long, default_value = "target/two-process")]
    workdir: PathBuf,
    /// Do not interrupt a node (required unless the scenario is `builtin:cooperative` on
    /// two nodes).
    #[arg(long)]
    no_kill: bool,
    /// Address of node n1 (bind + dial). Default: free port on 127.0.0.1.
    #[arg(long)]
    addr1: Option<SocketAddr>,
    /// Address of node n2 (bind + dial). Default: free port on 127.0.0.1.
    #[arg(long)]
    addr2: Option<SocketAddr>,
    /// Only write keys and configs for running the nodes on separate hosts.
    #[arg(long)]
    prepare_only: bool,
    #[arg(long)]
    metrics_json: Option<String>,
    /// Overall scenario timeout (raise for real-model backends).
    #[arg(long, default_value_t = 60_000)]
    timeout_ms: u64,
    #[arg(long, value_enum, default_value = "deterministic")]
    comm_policy: CommPolicyChoice,
    /// Request no-activity timeout; zero (the default) scales with the hosted agent count - five
    /// seconds up to eight agents, twenty above (docs/RESULTS.md, swarm-scale-coordination).
    #[arg(long, default_value_t = 0)]
    request_timeout_ms: u64,
    /// Inference scheduling threshold of each node (decision calls + ingested events of the
    /// agents it hosts), as `demo local --budget` sets it for its one node.
    #[arg(long, value_parser = clap::value_parser!(u64).range(1..))]
    budget: Option<u64>,
    /// Number of latent vectors sent after eligible decision-caused messages (0 disables).
    #[arg(long, default_value_t = 0)]
    latent_k: u32,
    /// Evaluation-only transport fault for every node, in the `swarm eval` condition
    /// syntax (e.g. `drop:all:0.2`); repeatable.
    #[arg(long = "intervention")]
    interventions: Vec<String>,
    /// Seed of the faults' random choices, with the meaning of `swarm eval --seed`: mixed
    /// with the scenario's hash, so the same messages meet the same faults as in eval.
    #[arg(long, default_value_t = 0)]
    intervention_seed: u64,
    #[command(flatten)]
    backend: BackendArgs,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum TransportChoice {
    /// One node, irpc local channels.
    Local,
    /// Two in-process nodes over Iroh on 127.0.0.1.
    Loopback,
}

#[derive(Args)]
struct EvalArgs {
    /// Scenario files or directories of `*.json` scenarios.
    #[arg(long, num_args = 1..)]
    suite: Vec<PathBuf>,
    /// Generate N randomized episodes (team size 2..=4, placement, delays, changed questions).
    #[arg(long)]
    generate: Option<usize>,
    /// Generate N hierarchical episodes (`scenario::random_hierarchical`, shape from the
    /// `--hier-*` flags; about half with the codename dependency).
    #[arg(long)]
    hier_generate: Option<usize>,
    #[command(flatten)]
    hier: HierArgs,
    /// Generate N small-team episodes (`scenario::small_team`: coordinator `c0` with
    /// `--small-team` direct reports, `--small-team-pool` holders outside any team).
    #[arg(long)]
    small_team_generate: Option<usize>,
    #[arg(long, default_value_t = 2)]
    small_team: usize,
    #[arg(long, default_value_t = 6)]
    small_team_pool: usize,
    #[command(flatten)]
    growth: GrowthArgs,
    /// Seed for generation and intervention selectors.
    #[arg(long, default_value_t = 1)]
    seed: u64,
    /// Repeatable: single-agent | multi-no-comm | multi-comm | drop:<kinds>:<p> |
    /// delay:<kinds>:<ms> | shuffle:<kinds>[:<window_ms>] | peer-down:<agent>:<from>..<to>
    /// (join ablations with `+`) | hierarchical | flat | no-coordinator |
    /// static-hierarchy | dynamic-hierarchy (growth on, `--growth-*` budgets).
    /// Suffix `+sensorium` and/or `+cases` adds the self-state block / case retrieval.
    /// Default: multi-comm, multi-no-comm, single-agent.
    #[arg(long = "condition")]
    conditions: Vec<String>,
    /// Train-split case store for the `+cases` conditions.
    #[arg(long)]
    case_memory: Option<PathBuf>,
    /// Split of this eval run in case-usage rows (only `train` rows change utility).
    #[arg(long, default_value = "test")]
    case_run_split: String,
    /// Run label in case-usage rows (default: the results file stem).
    #[arg(long)]
    case_run: Option<String>,
    #[arg(long, value_enum, default_value = "local")]
    transport: TransportChoice,
    #[arg(long, value_enum, default_value = "deterministic")]
    comm_policy: CommPolicyChoice,
    /// Single-agent inference budget (decision calls + ingested events); default: the
    /// multi-comm run's usage for the same episode.
    #[arg(long)]
    budget: Option<u64>,
    /// Per-episode timeout (default: the scenario's `timeout_ms`).
    #[arg(long)]
    timeout_ms: Option<u64>,
    /// Request no-activity timeout; unset scales with the hosted agent count (five seconds up to
    /// eight agents, twenty above, docs/RESULTS.md swarm-scale-coordination).
    #[arg(long)]
    request_timeout_ms: Option<u64>,
    /// Ingest batcher collection window in ms (default 5, the paired lane's GO; pass 0 for the
    /// instant drain. docs/RESULTS.md, ingest-window-default).
    #[arg(long, default_value_t = swarm_core::node::DEFAULT_INGEST_WINDOW_MS)]
    ingest_window_ms: u64,
    /// Runtime decision tick in ms (default 0: decisions start at once; docs/RESULTS.md, the
    /// decision-tick preregistration).
    #[arg(long)]
    decision_tick_ms: Option<u64>,
    /// Defer-margin rule (docs/RESULTS.md, `defer-margin-kinds-arm`): prefer an action over
    /// defer/wait when a fact is known and the best actionable candidate sits within this many
    /// score points. Shipped default 7; `0` = plain argmax. Part of the eval identity.
    #[arg(long, default_value_t = 7.0)]
    actionable_margin: f32,
    /// Allow shard-less coordinators to propose and run environment commands (default: false, issue #141).
    #[arg(long, default_value_t = false)]
    commands_for_coordinators: bool,
    /// Number of latent vectors sent after eligible decision-caused messages (0 disables).
    #[arg(long, default_value_t = 0)]
    latent_k: u32,
    /// Results, one JSON line per pair; resume requires matching `<out>.identity.json`.
    /// Legacy JSONL without identity is refused; use a fresh --out.
    #[arg(long, default_value = "target/eval/results.jsonl")]
    out: PathBuf,
    /// Aggregated JSON (default: `<out>.summary.json`).
    #[arg(long)]
    summary_json: Option<PathBuf>,
    /// Markdown table (default: `<out>.summary.md`).
    #[arg(long)]
    summary_md: Option<PathBuf>,
    /// Also write the generated suite as scenario files into this directory.
    #[arg(long)]
    write_suite: Option<PathBuf>,
    /// Export every run's runtime trace (docs/TRACE_FORMAT.md: `decision`, `ingest`, …
    /// records) as `<dir>/<episode>-<hash>/<condition>/<node>-trace.jsonl`; each result
    /// record lists its files in `traces`.
    #[arg(long)]
    traces_dir: Option<PathBuf>,
    /// Opt-in deterministic discrete-event execution: drives simulated sleeps/timers on a
    /// logical `SimClock` advancing only at a quiescence barrier and serializes per-agent and
    /// cross-agent turns in canonical order while keeping real wall-clock timeouts on backend IPC.
    /// Also enabled by `SWARM_DETERMINISTIC_EVAL=1`.
    #[arg(long, default_value_t = false)]
    deterministic_eval: bool,
    #[command(flatten)]
    backend: BackendArgs,
}

fn load_scenario(spec: &str, agents: usize, seed: u64) -> anyhow::Result<Scenario> {
    ScenarioSource {
        source: spec.to_owned(),
        agents,
        seed,
        shard_latency_ms: Default::default(),
    }
    .load(Path::new("."))
}

fn print_summary(s: &RunSummary) {
    println!(
        "== swarm demo: {} (seed {}) | backend: {} | transport: {} | nodes: {} | policy: {} ==",
        s.scenario,
        s.seed,
        s.label.backend.label(),
        s.label.transport.label(),
        s.nodes.join(","),
        s.policy
    );
    if s.label.backend == swarm_model::BackendKind::DeterministicTest {
        println!("NOTE: deterministic-test backend -- no ML; scores are a fixed rule table.");
    }
    for t in &s.tasks {
        println!(
            "task {} @{}: {} | correct={} completions={} messages={} bytes={} (communication useful: {})",
            t.id,
            t.assignee,
            if t.cancelled { "CANCELLED" } else { "done" },
            t.correct,
            t.completions,
            t.messages,
            t.bytes,
            t.communication_useful
        );
        if let Some(a) = &t.answer {
            println!("  answer: {a}");
        }
    }
    let c = &s.checklist;
    let mark = |b: bool| if b { "yes" } else { "NO" };
    println!("checklist:");
    println!("  delegation                 {}", mark(c.delegation));
    println!("  useful finding             {}", mark(c.useful_finding));
    println!("  evidence retrieval (fetch) {}", mark(c.evidence_fetch));
    println!("  completion                 {}", mark(c.completion));
    println!(
        "  redundant work cancelled   {}",
        mark(c.redundant_work_cancelled)
    );
    println!(
        "  correction applied         {}",
        mark(c.correction_applied)
    );
    println!(
        "  no-value task sent nothing {}",
        mark(c.no_value_task_silent)
    );
    if let Some(n) = &s.interrupted_node {
        println!(
            "  recovered after kill of {n:<3} {}",
            mark(c.recovered_after_interruption)
        );
    }
    let k = &s.metrics.counters;
    let g = |n: &str| k.get(n).copied().unwrap_or(0);
    println!(
        "counters: sent={} bytes={} delivered={} duplicates={} coalesced={} overloaded={} retries={} transport_errors={} rejected={}",
        g("messages_sent"),
        g("bytes_sent"),
        g("delivered"),
        g("duplicates"),
        g("coalesced"),
        g("overloaded"),
        g("retries"),
        g("transport_errors"),
        g("rejected")
    );
    println!(
        "          decisions={} stale_decisions={} stale_results={} duplicate_work={} cancels_sent={} tools_aborted={} tools_cached={}",
        g("decisions"),
        g("stale_decisions"),
        g("stale_results"),
        g("duplicate_work"),
        g("cancels_sent"),
        g("tools_aborted"),
        g("tools_cached")
    );
    println!(
        "          evidence_fetched={} corrections_applied={} side_effects_applied={} side_effects_suppressed={} reports_published={} duplicate_side_effects={}",
        g("evidence_fetched"),
        g("corrections_applied"),
        g("side_effects_applied"),
        g("side_effects_suppressed"),
        s.reports_published,
        s.duplicate_side_effects
    );
    for r in &s.recovery {
        println!(
            "recovery {}: checkpoint_offset={:?} refused={:?} replayed={} resent={} reissued_tools={} reissued_fetches={} requeued_inbox={}",
            r.agent,
            r.checkpoint_offset,
            r.checkpoint_refused,
            r.replayed_events,
            r.resent_messages,
            r.reissued_tools,
            r.reissued_fetches,
            r.requeued_inbox
        );
    }
    for name in [
        "queue_wait_us",
        "ingest_us",
        "decision_us",
        "transport_us",
        "fetch_us",
    ] {
        if let Some(h) = s.metrics.histograms.get(name)
            && h.count > 0
        {
            println!(
                "  {name:<14} n={:<5} p50={:<6} p95={:<6} p99={:<6} max={}",
                h.count, h.p50, h.p95, h.p99, h.max
            );
        }
    }
    println!(
        "result: {} in {} ms{}",
        if s.all_correct() {
            "ALL CORRECT"
        } else {
            "INCORRECT"
        },
        s.elapsed_ms,
        if s.timed_out { " (TIMED OUT)" } else { "" }
    );
}

fn write_json<T: serde::Serialize>(dest: &str, v: &T) -> anyhow::Result<()> {
    let json = serde_json::to_string_pretty(v)?;
    if dest == "-" {
        println!("{json}");
    } else {
        std::fs::write(dest, json).with_context(|| format!("writing {dest}"))?;
    }
    Ok(())
}

fn finish(summary: &RunSummary, metrics_json: Option<&str>) -> anyhow::Result<()> {
    if metrics_json != Some("-") {
        print_summary(summary);
    }
    if let Some(dest) = metrics_json {
        write_json(dest, summary)?;
    }
    if !summary.all_correct() || summary.duplicate_side_effects > 0 {
        std::process::exit(2);
    }
    Ok(())
}

async fn run_node(config_path: &Path, over: BackendOverride) -> anyhow::Result<()> {
    let cfg: NodeFileConfig = read_toml(config_path)?;
    let base = config_path.parent().unwrap_or(Path::new("."));
    let secret = load_key(&resolve(base, &cfg.secret_key_file))?;
    let scenario = cfg.scenario.load(base)?;
    let interventions = cfg.parsed_interventions()?;
    let choice = match over.backend {
        Some(b) => b,
        None => cfg.backend.parse()?,
    };
    let sockets = if over.adapter_socket.is_empty() {
        cfg.adapter_socket
            .as_ref()
            .map(|s| vec![resolve(base, s)])
            .unwrap_or_default()
    } else {
        over.adapter_socket.clone()
    };
    let backend = backend(
        choice,
        &sockets,
        over.adapter_timeout_s.or(cfg.adapter_timeout_s),
        over.shard_rebalance,
    )
    .await?;
    let comm = over
        .comm_policy
        .map(CommMode::from)
        .unwrap_or(cfg.comm_policy);
    check_comm_support(comm, &backend).await?;
    let endpoint = bind_endpoint(secret, cfg.listen).await?;
    let peers = cfg
        .peers
        .iter()
        .map(|p| p.spec(base))
        .collect::<anyhow::Result<Vec<_>>>()?;
    let controllers = cfg.controller_ids(base)?;
    let net = deploy::launch(LaunchSpec {
        name: cfg.name.clone(),
        endpoint,
        agents: cfg.agents.clone(),
        peers,
        controllers,
        scenario,
        backend,
        policy: decision_policy_with_options(
            comm,
            cfg.actionable_margin.filter(|m| *m > 0.0),
            PayloadMode::default(),
            cfg.commands_for_coordinators,
        ),
        transport: cfg.transport,
        data_dir: cfg.data_dir.as_ref().map(|d| resolve(base, d)),
        trace_jsonl: cfg.trace_jsonl.as_ref().map(|d| resolve(base, d)),
        durability: cfg.durability,
        checkpoint_every: cfg.checkpoint_every,
        limits: cfg.limits.clone(),
        latent_k: cfg.latent_k,
        inbox: cfg.inbox.clone(),
        interventions,
        budget: cfg.budget,
        request_timeout: Duration::from_millis(cfg.request_timeout_ms),
        ingest_timeout: Duration::from_millis(cfg.ingest_timeout_ms),
        ingest_window: Duration::from_millis(cfg.ingest_window_ms),
        decision_tick: Duration::ZERO,
        growth: cfg.growth.clone(),
        sensorium: cfg.sensorium,
        cases: match &cfg.case_memory {
            Some(c) => Some(swarm_core::cases::CaseMemory::open(
                &swarm_core::cases::CaseMemoryConfig {
                    path: resolve(base, &c.path),
                    ..c.clone()
                },
            )?),
            None => None,
        },
        environment: match &cfg.environment_socket {
            Some(path) => Some(Arc::new(swarm_core::environment::SocketEnvironment::new(
                resolve(base, path),
                Duration::from_millis(cfg.environment_timeout_ms),
                swarm_core::environment::DEFAULT_MAX_REPLY_BYTES,
            ))
                as Arc<dyn swarm_core::environment::CommandEnvironment>),
            None => None,
        },
        // One meaning for one knob: the deadline of one environment reply, on the transport
        // and on the runtime's slice alike (ARCHITECTURE.md, "Task environments").
        environment_timeout: Duration::from_millis(cfg.environment_timeout_ms),
        shared_db: match &cfg.shared_db {
            Some(path) => Some(Arc::new(swarm_core::shared_db::SharedDb::open(resolve(
                base, path,
            ))?)),
            None => None,
        },
        packet_notes: cfg.packet_notes,
        max_packet_notes: cfg
            .max_packet_notes
            .unwrap_or(swarm_core::node::DEFAULT_MAX_PACKET_NOTES),
        claims: cfg.claims,
        max_proposal_idle: cfg.max_proposal_idle.unwrap_or(3).max(1),
    })
    .await?;
    if cfg.bench_sink {
        swarm_core::bench::drain_forever(swarm_core::bench::attach_bench_mailbox(
            &net.node, &cfg.name,
        ));
    }
    println!("READY {} {} {}", cfg.name, net.node.id, net.addr);
    tokio::select! {
        _ = tokio::signal::ctrl_c() => {}
        _ = net.node.shutdown_requested() => {}
    }
    net.stop().await;
    Ok(())
}

fn free_port() -> anyhow::Result<SocketAddr> {
    Ok(std::net::UdpSocket::bind("127.0.0.1:0")?.local_addr()?)
}

struct ChildNode {
    child: Child,
}

/// Starts `swarm node --config <cfg>` and waits for its READY line.
async fn spawn_node(config: &Path, log: &Path) -> anyhow::Result<ChildNode> {
    let exe = std::env::current_exe()?;
    let log = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(log)?;
    let mut child = Command::new(exe)
        .arg("node")
        .arg("--config")
        .arg(config)
        .stdout(Stdio::piped())
        .stderr(Stdio::from(log))
        .kill_on_drop(true)
        .spawn()?;
    let stdout = child.stdout.take().context("child stdout")?;
    let mut lines = BufReader::new(stdout).lines();
    let ready = tokio::time::timeout(Duration::from_secs(180), async {
        while let Some(l) = lines.next_line().await? {
            if l.starts_with("READY ") {
                return anyhow::Ok(());
            }
        }
        bail!("node exited before READY")
    })
    .await
    .context("node did not become ready")?;
    ready?;
    Ok(ChildNode { child })
}

#[allow(clippy::too_many_arguments)]
fn node_config(
    name: &str,
    listen: SocketAddr,
    agents: &[String],
    scenario: &ScenarioSource,
    controllers: Vec<String>,
    peers: Vec<PeerFile>,
    transport: TransportLabel,
    backend: &BackendArgs,
    comm_policy: CommMode,
    request_timeout_ms: u64,
) -> anyhow::Result<NodeFileConfig> {
    anyhow::ensure!(
        backend.adapter_socket.len() <= 1,
        "node config accepts at most one --adapter-socket (got {}); refusing to drop extra sockets",
        backend.adapter_socket.len()
    );
    Ok(NodeFileConfig {
        name: name.into(),
        ingest_window_ms: swarm_core::node::DEFAULT_INGEST_WINDOW_MS,
        secret_key_file: format!("{name}.key").into(),
        listen,
        agents: agents.to_vec(),
        data_dir: Some(format!("{name}-data").into()),
        trace_jsonl: Some(format!("{name}-trace.jsonl").into()),
        durability: Durability::OsBuffered,
        checkpoint_every: 4,
        backend: backend_name(backend.backend).into(),
        adapter_socket: backend.adapter_socket.first().cloned(),
        adapter_timeout_s: backend.adapter_timeout_s,
        environment_socket: None,
        environment_timeout_ms: 30_000,
        shared_db: None,
        packet_notes: false,
        latent_k: 0,
        max_packet_notes: None,
        claims: None,
        max_proposal_idle: None,
        comm_policy,
        actionable_margin: None,
        commands_for_coordinators: false,
        request_timeout_ms,
        ingest_timeout_ms: 60_000,
        budget: None,
        growth: Default::default(),
        sensorium: false,
        case_memory: None,
        transport,
        controllers,
        controller_id_files: vec![],
        scenario: scenario.clone(),
        peers,
        bench_sink: true,
        limits: Default::default(),
        inbox: Default::default(),
        interventions: vec![],
        intervention_seed: 0,
    })
}

fn backend_name(b: BackendChoice) -> &'static str {
    match b {
        BackendChoice::DeterministicTest => "deterministic-test",
        BackendChoice::Reference => "reference",
        BackendChoice::Hybrid => "hybrid",
    }
}

async fn two_process(args: TwoProcessArgs) -> anyhow::Result<()> {
    let k = usize::from(args.nodes);
    anyhow::ensure!(
        args.no_kill || (args.scenario == "builtin:cooperative" && k == 2),
        "interrupting n2 needs builtin:cooperative on two nodes (pass --no-kill)"
    );
    anyhow::ensure!(
        k == 2 || (args.addr1.is_none() && args.addr2.is_none()),
        "--addr1/--addr2 need exactly two nodes"
    );
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)?
        .as_millis();
    let dir = args.workdir.join(format!("run-{stamp}"));
    std::fs::create_dir_all(&dir)?;
    let dir = dir.canonicalize()?;
    let names: Vec<String> = (1..=k).map(|i| format!("n{i}")).collect();
    let keys = names
        .iter()
        .map(|n| keygen(&dir.join(format!("{n}.key"))))
        .collect::<anyhow::Result<Vec<_>>>()?;
    let kc = keygen(&dir.join("ctl.key"))?;
    let addrs = (0..k)
        .map(|i| {
            [args.addr1, args.addr2]
                .get(i)
                .copied()
                .flatten()
                .map_or_else(free_port, Ok)
        })
        .collect::<anyhow::Result<Vec<SocketAddr>>>()?;
    let transport = if addrs.iter().all(|a| a.ip().is_loopback()) {
        TransportLabel::LoopbackNetwork
    } else {
        TransportLabel::RealNetwork
    };
    let mut shard_latency_ms = std::collections::BTreeMap::new();
    if !args.no_kill {
        // Widen the window in which n2 is killed while a1 works on the delegated subtask.
        shard_latency_ms.insert("s1".to_string(), 1500);
    }
    let source = if args.scenario.starts_with("builtin:") {
        args.scenario.clone()
    } else {
        // Self-contained run directory: every host loads the same copy.
        std::fs::copy(&args.scenario, dir.join("scenario.json"))
            .with_context(|| format!("copying {}", args.scenario))?;
        "scenario.json".into()
    };
    let mut scenario = ScenarioSource {
        source,
        agents: args.agents,
        seed: args.seed,
        shard_latency_ms,
    };
    let scenario_loaded = scenario.load(&dir)?;
    // `agents` and `seed` only parameterize the builtins; record what the file holds.
    if !args.scenario.starts_with("builtin:") {
        scenario.agents = scenario_loaded.agents.len();
    }
    let mut placement = vec![Vec::new(); k];
    for (i, a) in scenario_loaded.agents.iter().enumerate() {
        placement[i % k].push(a.id.clone());
    }
    anyhow::ensure!(
        placement.iter().all(|p| !p.is_empty()),
        "{k} nodes need at least {k} agents"
    );
    // Each node also hosts a bench mailbox (`swarm bench network`).
    let peer = |i: usize| PeerFile {
        name: names[i].clone(),
        id: Some(node_id(&keys[i].public()).to_string()),
        id_file: None,
        addrs: vec![addrs[i]],
        agents: placement[i]
            .iter()
            .cloned()
            .chain([swarm_core::bench::bench_agent(&names[i])])
            .collect(),
    };
    let mut backend_args = args.backend.clone();
    for s in &mut backend_args.adapter_socket {
        *s = std::path::absolute(&*s)?;
    }
    let ctl_id = node_id(&kc.public()).to_string();
    for i in 0..k {
        let mut c = node_config(
            &names[i],
            addrs[i],
            &placement[i],
            &scenario,
            vec![ctl_id.clone()],
            (0..k).filter(|&j| j != i).map(peer).collect(),
            transport,
            &backend_args,
            args.comm_policy.into(),
            args.request_timeout_ms,
        )?;
        c.interventions = args.interventions.clone();
        c.intervention_seed =
            swarm_core::eval::intervention_seed(args.intervention_seed, &scenario_loaded);
        c.parsed_interventions()?;
        c.budget = args.budget;
        c.latent_k = args.latent_k;
        write_toml(&dir.join(format!("{}.toml", names[i])), &c)?;
    }
    let ctl = ControllerFileConfig {
        secret_key_file: "ctl.key".into(),
        listen: "0.0.0.0:0".parse()?,
        scenario: scenario.clone(),
        nodes: (0..k).map(peer).collect(),
        timeout_ms: Some(args.timeout_ms),
    };
    write_toml(&dir.join("ctl.toml"), &ctl)?;
    if args.prepare_only {
        println!("wrote keys and configs to {}", dir.display());
        for (name, addr) in names.iter().zip(&addrs) {
            println!("host of {name} ({addr}):  swarm node --config {name}.toml");
        }
        println!("controller:          swarm demo controller --config ctl.toml");
        println!(
            "network bench:       swarm bench network --config n1.toml --target n2   (with n2 running)"
        );
        println!("(copy the directory to each host; key files are secret)");
        return Ok(());
    }

    println!("workdir: {}", dir.display());
    let mut children = Vec::new();
    for name in &names {
        children.push(
            spawn_node(
                &dir.join(format!("{name}.toml")),
                &dir.join(format!("{name}.log")),
            )
            .await?,
        );
    }
    // The interruption (two nodes only) kills and restarts n2, so it owns n2's handle.
    let n2 = Arc::new(tokio::sync::Mutex::new(
        (!args.no_kill).then(|| children.remove(1)),
    ));
    let controller = bind_endpoint(kc, "0.0.0.0:0".parse()?).await?;
    let clients = (0..k)
        .map(|i| {
            Ok((
                names[i].clone(),
                peer_client(&controller, node_id(&keys[i].public()), &[addrs[i]])?,
            ))
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    let interrupt = (!args.no_kill).then(|| {
        let (n2, c2, dir) = (n2.clone(), clients[1].1.clone(), dir.clone());
        Interrupt {
            node: "n2".into(),
            // a1 has started searching for the subtask delegated by a0.
            when: Box::new(|ev: &ControlEvent| {
                matches!(ev, ControlEvent::ToolStarted { agent, task, .. } if agent.as_str() == "a1" && task.as_str().contains('/'))
            }),
            restart: Box::new(move || {
                let (n2, c2, dir) = (n2.clone(), c2.clone(), dir.clone());
                Box::pin(async move {
                    let mut guard = n2.lock().await;
                    if let Some(mut n) = guard.take() {
                        n.child.start_kill()?; // SIGKILL
                        n.child.wait().await?;
                    }
                    println!("killed n2 (SIGKILL) mid-task; restarting ...");
                    tokio::time::sleep(Duration::from_millis(300)).await;
                    *guard = Some(spawn_node(&dir.join("n2.toml"), &dir.join("n2.log")).await?);
                    println!("n2 restarted; recovering from checkpoint + event log");
                    Ok(c2)
                }) as swarm_core::driver::RestartFuture<'static>
            }),
        }
    });
    let summary = drive(
        clients.clone(),
        &scenario_loaded,
        Some(Duration::from_millis(args.timeout_ms)),
        interrupt,
    )
    .await;
    for (_, c) in &clients {
        control(c, ControlRequest::Shutdown).await.ok();
    }
    if let Some(n) = n2.lock().await.take() {
        children.push(n);
    }
    for mut c in children {
        if tokio::time::timeout(Duration::from_secs(10), c.child.wait())
            .await
            .is_err()
        {
            c.child.start_kill().ok();
        }
    }
    controller.close().await;
    let summary = summary?;
    finish(&summary, args.metrics_json.as_deref())
}

async fn run_eval(args: EvalArgs) -> anyhow::Result<()> {
    use swarm_core::eval::{self, BackendFactory, Condition, EvalConfig, EvalTransport};
    let mut suite = eval_suite(&args)?;
    suite.iter_mut().for_each(|s| {
        if let Some(t) = args.timeout_ms {
            s.timeout_ms = t;
        }
    });
    let conditions: Vec<Condition> = if args.conditions.is_empty() {
        vec![
            Condition::MultiComm,
            Condition::MultiNoComm,
            Condition::SingleAgent,
        ]
    } else {
        args.conditions
            .iter()
            .map(|c| c.parse())
            .collect::<anyhow::Result<_>>()?
    };
    let comm: CommMode = args.comm_policy.into();
    let (choice, sockets, timeout) = (
        args.backend.backend,
        args.backend.adapter_socket.clone(),
        args.backend.adapter_timeout_s,
    );
    let shard_rebalance = args.backend.shard_rebalance;
    // Fail before running anything if the backend or the learned policy is unusable.
    let initial = backend(choice, &sockets, timeout, args.backend.shard_rebalance).await?;
    check_comm_support(comm, &initial).await?;
    let first = Arc::new(std::sync::Mutex::new(Some(initial)));
    let factory: BackendFactory = Arc::new(move || {
        let initial = first.lock().expect("eval backend lock").take();
        let sockets = sockets.clone();
        let shard_rebalance = shard_rebalance;
        Box::pin(async move {
            match initial {
                Some(backend) => Ok(backend),
                None => backend(choice, &sockets, timeout, shard_rebalance).await,
            }
        })
    });
    let cfg = EvalConfig {
        conditions,
        transport: match args.transport {
            TransportChoice::Local => EvalTransport::Local,
            TransportChoice::Loopback => EvalTransport::Loopback,
        },
        comm_mode: comm,
        budget: args.budget,
        timeout: args.timeout_ms.map(Duration::from_millis),
        seed: args.seed,
        backend: factory,
        request_timeout: args.request_timeout_ms.map(Duration::from_millis),
        ingest_window: Some(Duration::from_millis(args.ingest_window_ms)),
        actionable_margin: Some(args.actionable_margin).filter(|m| *m > 0.0),
        latent_k: args.latent_k,
        decision_tick: args.decision_tick_ms.map(Duration::from_millis),
        traces_dir: args.traces_dir.clone(),
        growth: args.growth.config(),
        deterministic_eval: args.deterministic_eval
            || std::env::var("SWARM_DETERMINISTIC_EVAL").as_deref() == Ok("1"),
        case_memory: args
            .case_memory
            .as_ref()
            .map(|p| swarm_core::cases::CaseMemoryConfig {
                path: p.clone(),
                run_split: args.case_run_split.clone(),
                run: args.case_run.clone().unwrap_or_else(|| {
                    args.out.parent().map_or_else(
                        || args.out.display().to_string(),
                        |d| d.display().to_string(),
                    )
                }),
            }),
    };
    if let Some(dir) = args.out.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let total = suite.len() * cfg.conditions.len();
    let mut n = 0;
    let records = eval::run(&suite, &cfg, &args.out, |r, skipped| {
        n += 1;
        eprintln!(
            "[{n}/{total}] {} {} {}: success={} {} ms backend_calls={}{}",
            if skipped { "skip" } else { "done" },
            r.episode,
            r.condition,
            r.success,
            r.elapsed_ms,
            r.backend_calls,
            r.error
                .as_deref()
                .map(|e| format!(" ERROR {e}"))
                .unwrap_or_default()
        );
    })
    .await?;
    if let Some(dir) = &args.write_suite {
        std::fs::create_dir_all(dir)?;
        for s in &suite {
            std::fs::write(dir.join(format!("{}.json", s.name)), s.to_json())?;
        }
    }
    let summary = eval::aggregate(&records);
    let with_ext = |ext: &str| {
        let mut p = args.out.clone().into_os_string();
        p.push(ext);
        PathBuf::from(p)
    };
    let md = eval::markdown(&summary, &records);
    std::fs::write(
        args.summary_md
            .clone()
            .unwrap_or_else(|| with_ext(".summary.md")),
        &md,
    )?;
    write_json(
        &args
            .summary_json
            .clone()
            .unwrap_or_else(|| with_ext(".summary.json"))
            .to_string_lossy(),
        &summary,
    )?;
    println!("{md}");
    Ok(())
}

fn eval_suite(args: &EvalArgs) -> anyhow::Result<Vec<Scenario>> {
    let mut suite = if args.suite.is_empty() {
        Vec::new()
    } else {
        swarm_core::eval::load_suite(&args.suite)?
    };
    if let Some(n) = args.generate {
        suite.extend((0..n as u64).map(|i| {
            swarm_core::scenario::random_episode(args.seed.wrapping_mul(1_000_003).wrapping_add(i))
        }));
    }
    if let Some(n) = args.small_team_generate {
        for i in 0..n as u64 {
            suite.push(swarm_core::scenario::small_team(
                args.small_team,
                args.small_team_pool,
                args.seed.wrapping_mul(1_000_003).wrapping_add(i),
            )?);
        }
    }
    if let Some(n) = args.hier_generate {
        let p = args.hier.params(false);
        for i in 0..n as u64 {
            suite.push(swarm_core::scenario::random_hierarchical(
                &p,
                args.seed.wrapping_mul(1_000_003).wrapping_add(i),
            )?);
        }
    }
    anyhow::ensure!(
        !suite.is_empty(),
        "give --suite, --generate N, --hier-generate N and/or --small-team-generate N"
    );
    Ok(suite)
}

async fn run_controller(
    config_path: &Path,
    metrics_json: Option<&str>,
    keep_nodes: bool,
) -> anyhow::Result<()> {
    let cfg: ControllerFileConfig = read_toml(config_path)?;
    let base = config_path.parent().unwrap_or(Path::new("."));
    let secret = load_key(&resolve(base, &cfg.secret_key_file))?;
    let scenario = cfg.scenario.load(base)?;
    let endpoint = bind_endpoint(secret, cfg.listen).await?;
    let clients = cfg
        .nodes
        .iter()
        .map(|n| {
            Ok((
                n.name.clone(),
                peer_client(&endpoint, n.node_id(base)?, &n.addrs)?,
            ))
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    let summary = drive(
        clients.clone(),
        &scenario,
        cfg.timeout_ms.map(Duration::from_millis),
        None,
    )
    .await;
    if !keep_nodes {
        for (_, c) in &clients {
            control(c, ControlRequest::Shutdown).await.ok();
        }
    }
    endpoint.close().await;
    finish(&summary?, metrics_json)
}

fn generated_episode(seed: u64, prefix: &str) -> anyhow::Result<Scenario> {
    let mut scenario = swarm_core::scenario::cooperative(2, seed);
    for task in &mut scenario.tasks {
        task.id = format!("{prefix}{}", task.id);
    }
    scenario.validate()?;
    Ok(scenario)
}

async fn run_generated_episode(
    scenario: &Scenario,
    backend: Arc<dyn InferenceBackend>,
    memory: Option<Arc<SourceMemory>>,
    out: &Path,
    label: &str,
) -> anyhow::Result<(RunSummary, String)> {
    let trace_path = out.join(format!("{label}.jsonl"));
    let summary = run_local(
        scenario,
        backend,
        RunConfig {
            trace_jsonl: Some(trace_path.clone()),
            source_memory: memory,
            ..RunConfig::default()
        },
    )
    .await?;
    std::fs::write(
        out.join(format!("{label}-summary.json")),
        serde_json::to_vec(&summary)?,
    )?;
    Ok((summary, std::fs::read_to_string(trace_path)?))
}

#[allow(clippy::too_many_arguments)]
async fn run_source_bound_local(
    service: &Path,
    out: &Path,
    generator_source: &Path,
    seed_first: u64,
    seed_last: u64,
    source_seed: u64,
    target_seed: u64,
    later_seed: u64,
    correction_seed: Option<u64>,
) -> anyhow::Result<()> {
    anyhow::ensure!(
        source_seed != target_seed && source_seed != later_seed && target_seed != later_seed,
        "source and target episodes need different seeds"
    );
    anyhow::ensure!(
        service
            .file_name()
            .is_some_and(|name| name == "case-memory.sock"),
        "expected the private case-memory-service socket"
    );
    let root = service
        .parent()
        .context("service socket has no repository parent")?;
    let owner: [u8; 32] = std::fs::read(root.join("issuer.key"))?
        .try_into()
        .map_err(|_| anyhow::anyhow!("invalid creator issuer key"))?;
    std::fs::DirBuilder::new()
        .mode(0o700)
        .create(out)
        .with_context(|| format!("creating new private source-run output {}", out.display()))?;
    let backend: Arc<dyn InferenceBackend> = Arc::new(DeterministicTestBackend::default());
    SourceMemory::register_generator(
        service,
        &owner,
        &std::env::current_exe()?,
        generator_source,
        seed_first,
        seed_last,
    )?;
    let first = generated_episode(source_seed, "")?;
    let first_json = serde_json::to_string(&first)?;
    std::fs::write(out.join("source-scenario.json"), &first_json)?;
    let first_uid = SourceMemory::register_plan(service, &owner, &first_json, "")?;
    let (first_summary, first_trace) =
        run_generated_episode(&first, backend.clone(), None, out, "source").await?;
    SourceMemory::append_run(
        service,
        &owner,
        &first_uid,
        &first_trace,
        &serde_json::to_string(&first_summary)?,
    )?;

    let target = generated_episode(target_seed, "later1-")?;
    let target_json = serde_json::to_string(&target)?;
    std::fs::write(out.join("target-scenario.json"), &target_json)?;
    let target_uid = SourceMemory::register_plan(service, &owner, &target_json, "later1-")?;
    let target_memory = SourceMemory::authorize_target(
        service,
        &owner,
        &first_uid,
        &target_uid,
        &[
            SourceTargetLink {
                source_task: "t1".into(),
                target_task: "later1-t1".into(),
            },
            SourceTargetLink {
                source_task: "t2".into(),
                target_task: "later1-t2".into(),
            },
        ],
    )?;
    // Both branches run against the same independently registered target UID.
    // Neither target outcome is admitted until both branches finish.
    let (target_control, _) =
        run_generated_episode(&target, backend.clone(), None, out, "target-control").await?;
    let (target_memory_summary, target_trace) = run_generated_episode(
        &target,
        backend.clone(),
        Some(Arc::new(target_memory.clone())),
        out,
        "target-memory",
    )
    .await?;
    SourceMemory::append_run(
        service,
        &owner,
        &target_uid,
        &target_trace,
        &serde_json::to_string(&target_memory_summary)?,
    )?;

    // Correction is optional for arbitrary generated seed schedules. When
    // requested it must be an actual later completed same-question episode,
    // with a different observed answer, never a caller-provided label.
    let correction = if let Some(seed) = correction_seed {
        let corrected = generated_episode(seed, "correction-")?;
        let corrected_json = serde_json::to_string(&corrected)?;
        std::fs::write(out.join("correction-scenario.json"), &corrected_json)?;
        let corrected_uid =
            SourceMemory::register_plan(service, &owner, &corrected_json, "correction-")?;
        let (corrected_summary, corrected_trace) =
            run_generated_episode(&corrected, backend.clone(), None, out, "correction").await?;
        SourceMemory::append_run(
            service,
            &owner,
            &corrected_uid,
            &corrected_trace,
            &serde_json::to_string(&corrected_summary)?,
        )?;
        SourceMemory::supersede(
            service,
            &owner,
            &first_uid,
            "t1",
            &corrected_uid,
            "correction-t1",
        )?;
        anyhow::ensure!(
            target_memory.query("a0", "later1-t1").is_err(),
            "superseded old source was still readable from historical target grant"
        );
        anyhow::ensure!(
            target_memory.query("a1", "later1-t2").is_ok(),
            "unrelated source was lost after correction"
        );
        Some((corrected_uid, corrected_summary))
    } else {
        None
    };

    let later = generated_episode(later_seed, "later2-")?;
    let later_json = serde_json::to_string(&later)?;
    std::fs::write(out.join("later-scenario.json"), &later_json)?;
    let later_uid = SourceMemory::register_plan(service, &owner, &later_json, "later2-")?;
    let (source_for_later, source_task_for_later) = correction
        .as_ref()
        .map_or((first_uid.as_str(), "t1"), |(uid, _)| {
            (uid.as_str(), "correction-t1")
        });
    let preceding_grant = SourceMemory::authorize_target(
        service,
        &owner,
        source_for_later,
        &later_uid,
        &[SourceTargetLink {
            source_task: source_task_for_later.into(),
            target_task: "later2-t1".into(),
        }],
    )?;
    let consecutive_grant = SourceMemory::authorize_target(
        service,
        &owner,
        &target_uid,
        &later_uid,
        &[SourceTargetLink {
            source_task: "later1-t2".into(),
            target_task: "later2-t2".into(),
        }],
    )?;
    let later_memory = preceding_grant.combine(consecutive_grant)?;
    let (later_control, _) =
        run_generated_episode(&later, backend.clone(), None, out, "later-control").await?;
    let (later_summary, later_trace) = run_generated_episode(
        &later,
        backend,
        Some(Arc::new(later_memory.clone())),
        out,
        "later-memory",
    )
    .await?;
    SourceMemory::append_run(
        service,
        &owner,
        &later_uid,
        &later_trace,
        &serde_json::to_string(&later_summary)?,
    )?;
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "source_uid":first_uid, "target_uid":target_uid, "later_uid":later_uid,
            "correction_uid":correction.as_ref().map(|(uid, _)| uid),
            "target_epoch":target_memory.epoch(), "later_epoch":later_memory.epoch(),
            "source_correct":first_summary.all_correct(),
            "target_control_correct":target_control.all_correct(),
            "target_memory_correct":target_memory_summary.all_correct(),
            "correction_correct":correction.as_ref().map(|(_, summary)| summary.all_correct()),
            "later_control_correct":later_control.all_correct(),
            "later_memory_correct":later_summary.all_correct(),
            "target_memory_trace":out.join("target-memory.jsonl"),
            "later_memory_trace":out.join("later-memory.jsonl"),
        }))?
    );
    Ok(())
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "warn".into()),
        )
        .with_writer(std::io::stderr)
        .init();
    let cli = Cli::parse();
    match cli.command {
        Cmd::Demo {
            demo: Demo::Local(args),
        } => {
            let PolicyChoice::Deterministic = args.policy;
            let scenario = load_scenario(&args.scenario, args.agents, args.seed)?;
            let scenario = if args.single_agent {
                swarm_core::scenario::single_agent(&scenario)
            } else {
                scenario
            };
            let backend = backend(
                args.backend.backend,
                &args.backend.adapter_socket,
                args.backend.adapter_timeout_s,
                args.backend.shard_rebalance,
            )
            .await?;
            let comm: CommMode = args.comm_policy.into();
            check_comm_support(comm, &backend).await?;
            let environment = match &args.environment_socket {
                Some(path) => Some(Arc::new(swarm_core::environment::SocketEnvironment::new(
                    path.clone(),
                    Duration::from_millis(args.environment_timeout_ms),
                    swarm_core::environment::DEFAULT_MAX_REPLY_BYTES,
                ))
                    as Arc<dyn swarm_core::environment::CommandEnvironment>),
                None => None,
            };
            let cfg = RunConfig {
                timeout: args.timeout_ms.map(Duration::from_millis),
                latent_k: args.latent_k,
                root_depth_budget: args.root_depth_budget,
                trace_jsonl: args.events_jsonl,
                policy: decision_policy_with_options(
                    comm,
                    Some(args.actionable_margin).filter(|m| *m > 0.0),
                    args.payload.into(),
                    args.commands_for_coordinators,
                ),
                request_timeout: args.request_timeout_ms.map(Duration::from_millis),
                budget: args.budget,
                // One meaning for one knob: the deadline of one environment reply, on the socket
                // transport and on the runtime's slice alike. Without this the node kept its 30 s
                // default while the transport waited 630 s, and a teacher's slow propose reply
                // (three agents of three trials behind one proposer) was settled as a failed step
                // — the task then completed early (measured: 3/6 instead of 5/6 on the same arm).
                environment_timeout: Some(Duration::from_millis(args.environment_timeout_ms)),
                environment,
                shared_db: match &args.shared_db {
                    Some(path) => Some(Arc::new(swarm_core::shared_db::SharedDb::open(path)?)),
                    None => None,
                },
                max_proposal_idle: Some(args.max_proposal_idle.max(1)),
                data_dir: args.data_dir.clone(),
                seed_state: match &args.seed_state {
                    Some(spec) => Some(seed_state(spec)?),
                    None => None,
                },
                growth: swarm_core::policy::growth::GrowthConfig {
                    enabled: args.growth,
                    ..args.growth_budgets.config()
                },
                packet_notes: args.packet_notes,
                claims: args
                    .claims
                    .then(|| swarm_core::policy::ClaimsRule::with_ttl(args.claim_ttl_ms)),
                ..RunConfig::default()
            };
            let summary = run_local(&scenario, backend, cfg).await?;
            finish(&summary, args.metrics_json.as_deref())?;
        }
        Cmd::Demo {
            demo: Demo::TwoProcess(args),
        } => two_process(args).await?,
        Cmd::Demo {
            demo:
                Demo::Controller {
                    config,
                    metrics_json,
                    keep_nodes,
                },
        } => run_controller(&config, metrics_json.as_deref(), keep_nodes).await?,
        Cmd::Keygen { out } => {
            let key = keygen(&out)?;
            println!("{}", node_id(&key.public()));
        }
        Cmd::Node { config, backend } => run_node(&config, backend).await?,
        Cmd::Bench(args) => bench::run(args).await?,
        Cmd::Eval(args) => run_eval(*args).await?,
        Cmd::Cases { cmd } => match cmd {
            CasesCmd::SourceRun {
                service,
                out,
                generator_source,
                seed_first,
                seed_last,
                source_seed,
                target_seed,
                later_seed,
                correction_seed,
            } => {
                run_source_bound_local(
                    &service,
                    &out,
                    &generator_source,
                    seed_first,
                    seed_last,
                    source_seed,
                    target_seed,
                    later_seed,
                    correction_seed,
                )
                .await?;
            }
            CasesCmd::Build {
                runs,
                store,
                split,
                policy_sha,
                teacher_labels,
            } => {
                let rep = swarm_core::cases::build(&swarm_core::cases::BuildConfig {
                    runs,
                    store,
                    split,
                    policy_sha,
                    teacher_labels,
                })?;
                println!("{}", serde_json::to_string_pretty(&rep)?);
            }
            CasesCmd::Stats { store } => {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&swarm_core::cases::stats(&store)?)?
                );
            }
            CasesCmd::Housekeep {
                store,
                out,
                min_retrievals,
                min_utility,
            } => {
                let (kept, dup, pruned) =
                    swarm_core::cases::housekeep(&store, &out, min_retrievals, min_utility)?;
                println!(
                    "{}",
                    serde_json::json!({"kept": kept, "duplicates": dup, "pruned": pruned, "out": out})
                );
            }
        },
        Cmd::Scenario {
            cmd:
                ScenarioCmd::Generate {
                    agents,
                    seed,
                    dependent,
                    hier,
                    hierarchical,
                    small_team,
                    small_team_pool,
                    out,
                },
        } => {
            let s = if let (Some(team), Some(pool)) = (small_team, small_team_pool) {
                swarm_core::scenario::small_team_with_dependency(team, pool, dependent, seed)?
            } else if hierarchical {
                swarm_core::scenario::hierarchical(&hier.params(dependent), seed)?
            } else {
                let source = if dependent {
                    "builtin:cooperative-dependent"
                } else {
                    "builtin:cooperative"
                };
                load_scenario(source, agents, seed)?
            };
            match out {
                Some(p) => std::fs::write(&p, s.to_json())
                    .with_context(|| format!("writing {}", p.display()))?,
                None => println!("{}", s.to_json()),
            }
        }
        Cmd::Scenario {
            cmd: ScenarioCmd::Validate { path },
        } => {
            let s = Scenario::from_json(&std::fs::read_to_string(&path)?)?;
            println!(
                "ok: {} v{} ({} agents, {} tasks, {} events)",
                s.name,
                s.version,
                s.agents.len(),
                s.tasks.len(),
                s.events.len()
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod payload_choice_tests {
    use super::*;
    use clap::Parser;

    #[test]
    fn demo_local_payload_flag_selects_the_payload_mode() {
        let parse = |extra: &[&str]| {
            let mut argv = vec!["swarm", "demo", "local"];
            argv.extend_from_slice(extra);
            Cli::try_parse_from(argv).expect("parses").command
        };
        let mode = |c: Cmd| match c {
            Cmd::Demo {
                demo: Demo::Local(a),
            } => PayloadMode::from(a.payload),
            _ => panic!("expected demo local"),
        };
        assert_eq!(mode(parse(&[])), PayloadMode::Policy);
        assert_eq!(mode(parse(&["--payload", "none"])), PayloadMode::None);
        assert_eq!(mode(parse(&["--payload", "all"])), PayloadMode::All);
        assert!(Cli::try_parse_from(["swarm", "demo", "local", "--payload", "some"]).is_err());
    }
}

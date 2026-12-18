//! Launching networked nodes: TOML configuration for `swarm node` / controllers, and an
//! in-process multi-node cluster over Iroh loopback (tests, benchmarks).

use std::collections::{BTreeMap, HashSet};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, bail};
use iroh::protocol::Router;
use iroh::{Endpoint, SecretKey};
use serde::{Deserialize, Serialize};
use swarm_model::InferenceBackend;

use crate::agent::{AgentSpec, spawn_agent};
use crate::inbox::InboxConfig;
use crate::intervene::Interventions;
use crate::limits::{LatentPolicy, Limits};
use crate::metrics::{MeasurementLabel, TransportLabel};
use crate::node::{Admission, Node, NodeConfig};
use crate::persist::Durability;
use crate::policy::{CommMode, DecisionPolicy};
use crate::protocol::{AgentId, NodeId, SwarmClient};
use crate::scenario::{self, Scenario};
use crate::transport::{
    PeerSpec, bind_endpoint, bound_addr, connect_peers, node_id, parse_node_id, peer_client,
    rebind_endpoint, secret_from_hex, secret_to_hex, serve,
};

fn default_agents() -> usize {
    4
}
fn default_seed() -> u64 {
    7
}
fn default_checkpoint_every() -> u64 {
    64
}
fn default_environment_timeout_ms() -> u64 {
    30_000
}
fn default_backend() -> String {
    "deterministic-test".into()
}
fn default_ingest_window_ms() -> u64 {
    crate::node::DEFAULT_INGEST_WINDOW_MS
}

fn default_ingest_timeout_ms() -> u64 {
    60_000
}
fn default_transport() -> TransportLabel {
    TransportLabel::LoopbackNetwork
}
fn is_zero(v: &u64) -> bool {
    *v == 0
}

/// Where the workload comes from. Every node and the controller must load the same one.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScenarioSource {
    /// `builtin:cooperative`, `builtin:cooperative-dependent` (dependency chain: payload
    /// items necessary) or a path to a scenario JSON file.
    pub source: String,
    #[serde(default = "default_agents")]
    pub agents: usize,
    #[serde(default = "default_seed")]
    pub seed: u64,
    /// Overrides of shard search latency (e.g. to widen a crash window in demos).
    #[serde(default)]
    pub shard_latency_ms: BTreeMap<String, u64>,
}

impl ScenarioSource {
    pub fn load(&self, base: &Path) -> anyhow::Result<Scenario> {
        let dependent = match self.source.as_str() {
            "builtin:cooperative" => Some(false),
            "builtin:cooperative-dependent" => Some(true),
            _ => None,
        };
        let mut s = if let Some(dependent) = dependent {
            anyhow::ensure!(
                (2..=4).contains(&self.agents),
                "{} needs 2..=4 agents",
                self.source
            );
            scenario::cooperative_with(self.agents, self.seed, dependent)
        } else {
            let path = resolve(base, Path::new(&self.source));
            Scenario::from_json(
                &std::fs::read_to_string(&path)
                    .with_context(|| format!("reading {}", path.display()))?,
            )?
        };
        for (shard, ms) in &self.shard_latency_ms {
            let Some(sh) = s.shards.iter_mut().find(|x| &x.id == shard) else {
                bail!("latency override for unknown shard {shard}");
            };
            sh.latency_ms = *ms;
        }
        s.validate()?;
        Ok(s)
    }
}

/// Peer entry in node/controller configs.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PeerFile {
    pub name: String,
    /// Endpoint id (public key, hex). Exactly one of `id` / `id_file` must be set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    /// File holding the endpoint id (written by `swarm keygen` next to the key as
    /// `<name>.id`; public, safe to copy between hosts), relative to the config file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id_file: Option<PathBuf>,
    /// Direct addresses to dial.
    pub addrs: Vec<SocketAddr>,
    /// Agents bound to this node.
    #[serde(default)]
    pub agents: Vec<String>,
}

/// Reads an endpoint id file (as written by [`keygen`]).
pub fn read_id_file(path: &Path) -> anyhow::Result<NodeId> {
    let text =
        std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    parse_node_id(text.trim()).with_context(|| format!("id file {}", path.display()))
}

/// The environment deadline a launch actually uses (issue #61 sweep: this default was unpinned).
///
/// A zero `environment_timeout` means "unset" and becomes 30 s, the documented default; anything
/// else is used as given.  Exact zero only: a 1 ns deadline is a caller's choice, not a missing one.
pub fn effective_environment_timeout(declared: Duration) -> Duration {
    if declared == Duration::ZERO {
        Duration::from_secs(30)
    } else {
        declared
    }
}

impl PeerFile {
    /// Endpoint id from `id` or `id_file` (resolved against `base`, the config directory).
    pub fn node_id(&self, base: &Path) -> anyhow::Result<NodeId> {
        match (&self.id, &self.id_file) {
            (Some(id), None) => parse_node_id(id),
            (None, Some(f)) => read_id_file(&resolve(base, f)),
            _ => bail!("peer {}: set exactly one of `id` and `id_file`", self.name),
        }
    }

    pub fn spec(&self, base: &Path) -> anyhow::Result<PeerSpec> {
        Ok(PeerSpec {
            name: self.name.clone(),
            id: self.node_id(base)?,
            addrs: self.addrs.clone(),
            agents: self.agents.iter().map(AgentId::new).collect(),
        })
    }
}

/// `swarm node --config <file>`.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NodeFileConfig {
    pub name: String,
    pub secret_key_file: PathBuf,
    pub listen: SocketAddr,
    /// Scenario agents hosted on this node.
    pub agents: Vec<String>,
    #[serde(default)]
    pub data_dir: Option<PathBuf>,
    #[serde(default)]
    pub trace_jsonl: Option<PathBuf>,
    #[serde(default)]
    pub durability: Durability,
    #[serde(default = "default_checkpoint_every")]
    pub checkpoint_every: u64,
    #[serde(default = "default_backend")]
    pub backend: String,
    /// Model adapter socket for `reference` / `hybrid` backends.
    #[serde(default)]
    pub adapter_socket: Option<PathBuf>,
    #[serde(default)]
    pub adapter_timeout_s: Option<u64>,
    /// Task environment: a Unix domain socket that proposes candidate commands each step and
    /// runs the chosen one (docs/ARCHITECTURE.md, "Task environments"); enables `run_command`.
    #[serde(default)]
    pub environment_socket: Option<PathBuf>,
    /// Deadline of one environment op (propose or run).
    #[serde(default = "default_environment_timeout_ms")]
    pub environment_timeout_ms: u64,
    /// One SQLite file every agent of the run can read and write: the runtime executes `sql`
    /// proposals against it and task environments may `sqlite3` the same file. Relative paths
    /// resolve against the config file's directory. Default: none.
    #[serde(default)]
    pub shared_db: Option<PathBuf>,
    /// Put the shared database's `notes` rows into every decision packet, so the RWKV head
    /// conditions on what any agent of the node left there (default: off).
    #[serde(default)]
    pub packet_notes: bool,
    /// Upper bound of rows in that packet block (default [`crate::node::DEFAULT_MAX_PACKET_NOTES`]).
    #[serde(default)]
    pub max_packet_notes: Option<usize>,
    /// Claims rule over those rows (default: off).
    #[serde(default)]
    pub claims: Option<crate::policy::ClaimsRule>,
    /// Number of latent vectors composed for eligible decision-caused sends (default: off).
    #[serde(default)]
    pub latent_k: u32,
    /// Decisions a live environment proposal may stay unselected before it is dropped.
    #[serde(default)]
    pub max_proposal_idle: Option<u32>,
    /// `deterministic` (default), `learned` (backend score_communication) or `disabled`.
    #[serde(default)]
    pub comm_policy: CommMode,
    /// Defer-margin rule: prefer an action over defer/wait within this margin; `0` or `None` = plain argmax (issue #141).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub actionable_margin: Option<f32>,
    /// Allow shard-less coordinators to propose and run environment commands (default: false, issue #141).
    #[serde(default)]
    pub commands_for_coordinators: bool,
    /// Request no-activity timeout (raise for slow real-model peers).
    /// Request no-activity timeout; zero (the default) scales with the hosted agent count.
    #[serde(default)]
    pub request_timeout_ms: u64,
    /// Upper bound of one model ingest call (a timeout is retried with the same offsets).
    #[serde(default = "default_ingest_timeout_ms")]
    pub ingest_timeout_ms: u64,
    /// Ingest collection window; default [`crate::node::DEFAULT_INGEST_WINDOW_MS`].
    #[serde(default = "default_ingest_window_ms")]
    pub ingest_window_ms: u64,
    /// Inference scheduling threshold of this node: backend decision calls plus ingested
    /// events of the agents it hosts. Once it is used up, the node schedules no further
    /// decisions. Default: none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budget: Option<u64>,
    /// Runtime-driven topology growth and its budgets (`[growth]`, default: off).
    #[serde(default)]
    pub growth: crate::policy::growth::GrowthConfig,
    /// Sensorium `self.*` packet block (default off).
    #[serde(default)]
    pub sensorium: bool,
    /// Case memory: a train-split store (`path` relative to the file), the run's split
    /// and label (`[case_memory]`, default off).
    #[serde(default)]
    pub case_memory: Option<crate::cases::CaseMemoryConfig>,
    /// Measurement label for this deployment (`loopback-network` or `real-network`).
    #[serde(default = "default_transport")]
    pub transport: TransportLabel,
    /// Endpoint ids allowed to send Control/Subscribe.
    #[serde(default)]
    pub controllers: Vec<String>,
    /// Id files of further controllers (relative to the config file).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub controller_id_files: Vec<PathBuf>,
    pub scenario: ScenarioSource,
    #[serde(default)]
    pub peers: Vec<PeerFile>,
    /// Attach an auto-draining `bench-sink` mailbox (for `swarm bench network`).
    #[serde(default)]
    pub bench_sink: bool,
    #[serde(default)]
    pub limits: Limits,
    #[serde(default)]
    pub inbox: InboxConfig,
    /// Evaluation-only transport faults applied by this node's outbound worker to the
    /// messages it sends, in the `swarm eval` condition syntax (`drop:K:p`, `delay:K:ms`,
    /// `shuffle:K[:ms]`, `peer-down:A:from..to`; a peer-down window counts from this node's
    /// first controller event subscription). Empty (the default) applies none.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub interventions: Vec<String>,
    /// Seed of the interventions' random choices, which are a function of (seed, message
    /// id); nodes of one deployment use the same seed.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub intervention_seed: u64,
}

impl NodeFileConfig {
    /// All controller endpoint ids (`controllers` + `controller_id_files`).
    pub fn controller_ids(&self, base: &Path) -> anyhow::Result<Vec<NodeId>> {
        self.controllers
            .iter()
            .map(|c| parse_node_id(c))
            .chain(
                self.controller_id_files
                    .iter()
                    .map(|f| read_id_file(&resolve(base, f))),
            )
            .collect()
    }

    /// The configured interventions, parsed; an invalid entry is an error that names it.
    pub fn parsed_interventions(&self) -> anyhow::Result<Interventions> {
        let list = self
            .interventions
            .iter()
            .map(|s| {
                s.parse()
                    .with_context(|| format!("node {}: intervention {s:?}", self.name))
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        Ok(Interventions {
            list,
            seed: self.intervention_seed,
        })
    }
}

/// `swarm demo controller --config <file>`.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ControllerFileConfig {
    pub secret_key_file: PathBuf,
    pub listen: SocketAddr,
    pub scenario: ScenarioSource,
    pub nodes: Vec<PeerFile>,
    #[serde(default)]
    pub timeout_ms: Option<u64>,
}

pub fn resolve(base: &Path, p: &Path) -> PathBuf {
    if p.is_absolute() {
        p.to_owned()
    } else {
        base.join(p)
    }
}

pub fn read_toml<T: for<'de> Deserialize<'de>>(path: &Path) -> anyhow::Result<T> {
    let text =
        std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    toml::from_str(&text).with_context(|| format!("parsing {}", path.display()))
}

pub fn write_toml<T: Serialize>(path: &Path, value: &T) -> anyhow::Result<()> {
    std::fs::write(path, toml::to_string_pretty(value)?)
        .with_context(|| format!("writing {}", path.display()))
}

/// Writes a new secret key (hex, mode 0600) to `path` and its public endpoint id to
/// `path` with extension `id` (e.g. `keys/n1.key` -> `keys/n1.id`); returns the key.
pub fn keygen(path: &Path) -> anyhow::Result<SecretKey> {
    let key = SecretKey::generate();
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    // Created 0600 from the start, and never over an existing key (a node's identity).
    let mut open = std::fs::OpenOptions::new();
    open.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        open.mode(0o600);
    }
    let mut file = open
        .open(path)
        .with_context(|| format!("creating key file {} (it must not exist)", path.display()))?;
    std::io::Write::write_all(&mut file, (secret_to_hex(&key) + "\n").as_bytes())?;
    let id_path = path.with_extension("id");
    std::fs::write(&id_path, format!("{}\n", node_id(&key.public())))
        .with_context(|| format!("writing {}", id_path.display()))?;
    Ok(key)
}

pub fn load_key(path: &Path) -> anyhow::Result<SecretKey> {
    secret_from_hex(
        &std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?,
    )
}

/// Everything needed to start one networked node.
pub struct LaunchSpec {
    pub name: String,
    pub endpoint: Endpoint,
    pub agents: Vec<String>,
    pub peers: Vec<PeerSpec>,
    pub controllers: Vec<NodeId>,
    pub scenario: Scenario,
    pub backend: Arc<dyn InferenceBackend>,
    pub policy: Arc<DecisionPolicy>,
    pub transport: TransportLabel,
    pub data_dir: Option<PathBuf>,
    pub trace_jsonl: Option<PathBuf>,
    pub durability: Durability,
    pub checkpoint_every: u64,
    pub limits: Limits,
    pub latent_k: u32,
    pub inbox: InboxConfig,
    pub interventions: Interventions,
    pub budget: Option<u64>,
    pub request_timeout: Duration,
    pub ingest_timeout: Duration,
    /// Ingest batcher collection window (deploy: zero unless a spec asks for one).
    pub ingest_window: Duration,
    /// Decision tick (deploy: zero unless a spec asks for one).
    pub decision_tick: Duration,
    pub growth: crate::policy::growth::GrowthConfig,
    pub sensorium: bool,
    pub cases: Option<Arc<crate::cases::CaseMemory>>,
    /// Task environment (enables `run_command` on every node of the launch).
    pub environment: Option<Arc<dyn crate::environment::CommandEnvironment>>,
    /// Deadline of one environment reply (zero means the node default).
    pub environment_timeout: Duration,
    /// The run's shared SQLite database (enables `run_sql` on every node of the launch).
    pub shared_db: Option<Arc<crate::shared_db::SharedDb>>,
    /// Shared-database `notes` rows in every decision packet (docs/ARCHITECTURE.md).
    pub packet_notes: bool,
    /// Upper bound of rows in that packet block.
    pub max_packet_notes: usize,
    /// Claims rule over those rows (docs/RESULTS.md, "Claims on the shared board").
    pub claims: Option<crate::policy::ClaimsRule>,
    /// Decisions a live environment proposal may stay unselected before it is dropped.
    pub max_proposal_idle: u32,
}

/// A running networked node.
pub struct NetNode {
    pub node: Arc<Node>,
    pub endpoint: Endpoint,
    pub router: Router,
    pub addr: SocketAddr,
}

impl NetNode {
    /// Graceful stop: final checkpoints, then close the endpoint.
    pub async fn stop(self) {
        self.node.stop().await;
        self.router.shutdown().await.ok();
        self.endpoint.close().await;
    }

    /// Simulated crash: abort agents mid-flight (no final checkpoint), drop connections.
    pub async fn crash(self) {
        self.node.crash();
        self.router.shutdown().await.ok();
        self.endpoint.close().await;
    }
}

/// Starts a node: durable stores, peer routes/bindings, shards, agent recovery, then the
/// Iroh router (only after recovery, so nothing is admitted against stale state) and the
/// Hello refresh loop.
pub async fn launch(spec: LaunchSpec) -> anyhow::Result<NetNode> {
    let id = node_id(&spec.endpoint.id());
    let addr = bound_addr(&spec.endpoint)?;
    let kind = spec.backend.info().kind;
    let node = Node::spawn(
        NodeConfig {
            name: spec.name.clone(),
            id,
            limits: spec.limits,
            // derived from `latent_k` and the backend's support by `Node::spawn`
            latent: LatentPolicy::default(),
            latent_k: spec.latent_k,
            root_depth_budget: crate::agent::ROOT_DEPTH_BUDGET,
            inbox: spec.inbox,
            outbound_capacity: 256,
            label: MeasurementLabel {
                transport: spec.transport,
                backend: kind,
            },
            data_dir: spec.data_dir,
            durability: spec.durability,
            checkpoint_every: spec.checkpoint_every,
            admission: Admission {
                peers: spec.peers.iter().map(|p| p.id).collect(),
                controllers: spec.controllers.into_iter().collect(),
            },
            delivery_timeout: Duration::from_secs(3),
            trace_jsonl: spec.trace_jsonl,
            interventions: spec.interventions,
            budget: spec.budget,
            comm_policy: spec.policy.comm.mode,
            // A LaunchSpec timeout of zero means "scale with the hosted agent count".
            request_timeout: (spec.request_timeout != Duration::ZERO)
                .then_some(spec.request_timeout),
            ingest_timeout: spec.ingest_timeout,
            ingest_window: spec.ingest_window,
            decision_tick: spec.decision_tick,
            growth: spec.growth,
            sensorium: spec.sensorium,
            cases: spec.cases,
            source_memory: None,
            environment: spec.environment,
            environment_timeout: effective_environment_timeout(spec.environment_timeout),
            shared_db: spec.shared_db,
            packet_notes: spec.packet_notes,
            max_packet_notes: spec.max_packet_notes,
            claims: spec.claims,
            max_proposal_idle: spec.max_proposal_idle,
            seed_state: None,
            deterministic_eval: false,
        },
        spec.backend,
    )?;
    connect_peers(&node, &spec.endpoint, &spec.peers)?;
    let hosted: HashSet<String> = spec.agents.iter().cloned().collect();
    for a in &spec.agents {
        anyhow::ensure!(
            spec.scenario.agents.iter().any(|x| &x.id == a),
            "agent {a} is not in the scenario"
        );
    }
    node.install_shards(&spec.scenario, &hosted)?;
    for a in spec
        .scenario
        .agents
        .iter()
        .filter(|a| hosted.contains(&a.id))
    {
        spawn_agent(
            &node,
            AgentSpec {
                id: AgentId::new(&a.id),
                role: a.role.clone(),
                actor: a.actor,
                supervisor: a.supervisor.as_deref().map(AgentId::new),
                responsibilities: a.responsibilities.clone(),
                shard: a.shard.clone(),
                birth: None,
            },
            spec.policy.clone(),
        )
        .await?;
    }
    let router = serve(spec.endpoint.clone(), node.clone());
    node.spawn_hello_loop(Duration::from_millis(500));
    Ok(NetNode {
        node,
        endpoint: spec.endpoint,
        router,
        addr,
    })
}

/// Placement of one in-process cluster node.
#[derive(Clone, Debug)]
pub struct ClusterNode {
    pub name: String,
    pub agents: Vec<String>,
    pub data_dir: Option<PathBuf>,
}

/// Settings shared by all nodes of an in-process cluster.
#[derive(Clone, Debug)]
pub struct ClusterConfig {
    pub policy: Arc<DecisionPolicy>,
    pub checkpoint_every: u64,
    pub interventions: Interventions,
    pub budget: Option<u64>,
    /// Number of latent vectors composed for eligible decision-caused sends; 0 disables them.
    pub latent_k: u32,
    pub trace_dir: Option<PathBuf>,
    pub request_timeout: Duration,
    pub growth: crate::policy::growth::GrowthConfig,
    pub sensorium: bool,
    pub cases: Option<Arc<crate::cases::CaseMemory>>,
    /// Task environment shared by every node of the cluster.
    pub environment: Option<Arc<dyn crate::environment::CommandEnvironment>>,
    /// Deadline of one environment reply from a node (zero means the node default).
    pub environment_timeout: Duration,
    /// The run's shared SQLite database shared by every node of the cluster.
    pub shared_db: Option<Arc<crate::shared_db::SharedDb>>,
    /// Shared-database `notes` rows in every decision packet (docs/ARCHITECTURE.md).
    pub packet_notes: bool,
    /// Upper bound of rows in that packet block.
    pub max_packet_notes: usize,
    /// Claims rule over those rows (docs/RESULTS.md, "Claims on the shared board").
    pub claims: Option<crate::policy::ClaimsRule>,
    /// Decisions a live environment proposal may stay unselected before it is dropped.
    pub max_proposal_idle: u32,
}

impl Default for ClusterConfig {
    fn default() -> Self {
        Self {
            policy: Arc::new(DecisionPolicy::default()),
            checkpoint_every: 64,
            interventions: Interventions::default(),
            budget: None,
            latent_k: 0,
            trace_dir: None,
            request_timeout: Duration::from_secs(5),
            growth: Default::default(),
            sensorium: false,
            cases: None,
            environment: None,
            environment_timeout: Duration::ZERO,
            shared_db: None,
            packet_notes: false,
            max_packet_notes: crate::node::DEFAULT_MAX_PACKET_NOTES,
            claims: None,
            max_proposal_idle: 3,
        }
    }
}

/// Several nodes in one process, each with its own Iroh endpoint on 127.0.0.1, talking
/// over real QUIC connections (loopback). A controller endpoint drives them remotely.
pub struct Cluster {
    pub nodes: Vec<Option<NetNode>>,
    plan: Vec<ClusterNode>,
    secrets: Vec<SecretKey>,
    addrs: Vec<SocketAddr>,
    peers: Vec<PeerSpec>,
    controller_secret: SecretKey,
    pub controller: Endpoint,
    scenario: Scenario,
    config: ClusterConfig,
}

impl Cluster {
    pub async fn start(
        scenario: &Scenario,
        plan: Vec<ClusterNode>,
        backend: &dyn Fn() -> Arc<dyn InferenceBackend>,
        config: ClusterConfig,
    ) -> anyhow::Result<Self> {
        let localhost: SocketAddr = "127.0.0.1:0".parse().expect("valid");
        let mut endpoints = Vec::new();
        let mut secrets = Vec::new();
        for _ in &plan {
            let key = SecretKey::generate();
            endpoints.push(bind_endpoint(key.clone(), localhost).await?);
            secrets.push(key);
        }
        let addrs: Vec<SocketAddr> = endpoints
            .iter()
            .map(bound_addr)
            .collect::<anyhow::Result<_>>()?;
        let peers: Vec<PeerSpec> = plan
            .iter()
            .zip(&endpoints)
            .zip(&addrs)
            .map(|((p, e), a)| PeerSpec {
                name: p.name.clone(),
                id: node_id(&e.id()),
                addrs: vec![*a],
                agents: p.agents.iter().map(AgentId::new).collect(),
            })
            .collect();
        let controller_secret = SecretKey::generate();
        let controller = bind_endpoint(controller_secret.clone(), localhost).await?;
        let mut cluster = Self {
            nodes: Vec::new(),
            plan,
            secrets,
            addrs,
            peers,
            controller_secret,
            controller,
            scenario: scenario.clone(),
            config,
        };
        for (i, ep) in endpoints.into_iter().enumerate() {
            let n = cluster.launch_node(i, ep, backend()).await?;
            cluster.nodes.push(Some(n));
        }
        Ok(cluster)
    }

    async fn launch_node(
        &self,
        i: usize,
        endpoint: Endpoint,
        backend: Arc<dyn InferenceBackend>,
    ) -> anyhow::Result<NetNode> {
        let p = &self.plan[i];
        launch(LaunchSpec {
            name: p.name.clone(),
            endpoint,
            agents: p.agents.clone(),
            peers: self
                .peers
                .iter()
                .enumerate()
                .filter(|(j, _)| *j != i)
                .map(|(_, s)| s.clone())
                .collect(),
            controllers: vec![node_id(&self.controller_secret.public())],
            scenario: self.scenario.clone(),
            backend,
            policy: self.config.policy.clone(),
            transport: TransportLabel::LoopbackNetwork,
            data_dir: p.data_dir.clone(),
            trace_jsonl: self
                .config
                .trace_dir
                .as_ref()
                .map(|d| d.join(format!("{}-trace.jsonl", p.name))),
            durability: Durability::OsBuffered,
            checkpoint_every: self.config.checkpoint_every,
            limits: Limits::default(),
            inbox: InboxConfig::default(),
            interventions: self.config.interventions.clone(),
            budget: self.config.budget,
            latent_k: self.config.latent_k,
            request_timeout: self.config.request_timeout,
            ingest_timeout: Duration::from_secs(60),
            ingest_window: Duration::ZERO,
            decision_tick: Duration::ZERO,
            growth: self.config.growth.clone(),
            sensorium: self.config.sensorium,
            cases: self.config.cases.clone(),
            environment: self.config.environment.clone(),
            environment_timeout: self.config.environment_timeout,
            shared_db: self.config.shared_db.clone(),
            packet_notes: self.config.packet_notes,
            max_packet_notes: self.config.max_packet_notes,
            claims: self.config.claims,
            max_proposal_idle: self.config.max_proposal_idle,
        })
        .await
    }

    pub fn names(&self) -> Vec<String> {
        self.plan.iter().map(|p| p.name.clone()).collect()
    }

    /// Controller-side clients (remote irpc over Iroh) for every node.
    pub fn clients(&self) -> anyhow::Result<Vec<(String, SwarmClient)>> {
        self.peers
            .iter()
            .map(|p| {
                Ok((
                    p.name.clone(),
                    peer_client(&self.controller, p.id, &p.addrs)?,
                ))
            })
            .collect()
    }

    pub fn node(&self, i: usize) -> &Arc<Node> {
        &self.nodes[i].as_ref().expect("node running").node
    }

    /// Crashes node `name` and starts it again on the same key, address and data dir with
    /// a fresh backend (as a restarted process would). The address is taken over with
    /// [`rebind_endpoint`]: the crashed endpoint's socket is released asynchronously.
    pub async fn crash_and_restart(
        &mut self,
        name: &str,
        backend: Arc<dyn InferenceBackend>,
    ) -> anyhow::Result<()> {
        let i = self
            .plan
            .iter()
            .position(|p| p.name == name)
            .context("unknown node")?;
        if let Some(n) = self.nodes[i].take() {
            n.crash().await;
        }
        let ep = rebind_endpoint(self.secrets[i].clone(), self.addrs[i]).await?;
        self.nodes[i] = Some(self.launch_node(i, ep, backend).await?);
        Ok(())
    }

    pub async fn stop(self) {
        for n in self.nodes.into_iter().flatten() {
            n.stop().await;
        }
        self.controller.close().await;
    }
}

#[cfg(test)]
mod tests {
    //! Pins the guards the issue #61 sweep found unpinned: absolute-path resolution, whitespace
    //! in an id file, and the zero environment timeout's 30 s default.
    use super::*;

    fn scratch(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("deploy-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn an_absolute_path_is_used_as_given_and_a_relative_one_is_resolved_against_base() {
        let base = Path::new("/etc/swarm");
        assert_eq!(
            resolve(base, Path::new("/abs/id.txt")),
            Path::new("/abs/id.txt")
        );
        assert_eq!(
            resolve(base, Path::new("keys/n1.id")),
            Path::new("/etc/swarm/keys/n1.id")
        );
    }

    #[test]
    fn an_id_file_with_surrounding_whitespace_parses_and_a_peer_must_not_set_both_forms() {
        let dir = scratch("id-file");
        let key = keygen(&dir.join("n1.key")).unwrap();
        let expected = crate::transport::node_id(&key.public());
        let id_path = dir.join("n1.id");
        let text = std::fs::read_to_string(&id_path).unwrap();
        std::fs::write(&id_path, format!("  \n{}\n \n", text.trim())).unwrap();
        assert_eq!(read_id_file(&id_path).unwrap(), expected);

        let both = PeerFile {
            name: "n1".into(),
            id: Some(secret_to_hex(&key)),
            id_file: Some(id_path.clone()),
            addrs: Vec::new(),
            agents: Vec::new(),
        };
        let err = both.node_id(&dir).unwrap_err().to_string();
        assert!(err.contains("set exactly one"), "unexpected error: {err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_zero_environment_timeout_means_thirty_seconds_and_any_other_value_is_kept() {
        assert_eq!(
            effective_environment_timeout(Duration::ZERO),
            Duration::from_secs(30)
        );
        assert_eq!(
            effective_environment_timeout(Duration::from_millis(1)),
            Duration::from_millis(1)
        );
        assert_eq!(
            effective_environment_timeout(Duration::from_secs(90)),
            Duration::from_secs(90)
        );
    }
}

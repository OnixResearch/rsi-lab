//! A node hosts some agents and runs the swarm irpc service for them.
//!
//! Responsibilities owned here (never by policies): envelope validation, admission and
//! sender binding, routing, inbox admission, retries with backoff, artifact serving,
//! batched model ingestion, durable shard updates, workload control.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicI64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use irpc::WithChannels;
use parking_lot::{Mutex, RwLock};
use serde::{Deserialize, Serialize};
use swarm_model::types::ContextLimits;
use swarm_model::{
    InferenceBackend, IngestBatch, IngestEvent, ModelResult, StateVersion, rendered_ingest_bytes,
};
use tokio::sync::{mpsc, oneshot};
use tokio_util::sync::CancellationToken;
use tracing::{debug, error, info, warn};

use crate::artifacts::{ArtifactStore, Document, Shard, Shards};
use crate::clock::{ActiveOutboundGuard, OutboundSleepMode, RuntimeInstant, SimClock};
use crate::events::{EventBus, RuntimeEvent};
use crate::inbox::{Inbox, InboxConfig};
use crate::intervene::Interventions;
use crate::limits::{LatentPolicy, Limits};
use crate::metrics::{Counter, Hist, MeasurementLabel, Metrics};
use crate::persist::{Durability, FrameLog};
use crate::protocol::*;
use crate::scenario::Scenario;
use crate::tools::{ReportSink, ToolExecutor};

pub fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

pub(crate) fn ingest_prefix_len(events: &[IngestEvent], limits: &ContextLimits) -> usize {
    let mut text_bytes = 0usize;
    let mut count = 0;
    for event in events.iter().take(limits.max_ingest_events.max(1)) {
        let bytes = rendered_ingest_bytes(event);
        if text_bytes.checked_add(bytes).is_none_or(|sum| {
            limits
                .max_ingest_text_bytes
                .is_some_and(|limit| sum > limit)
        }) {
            break;
        }
        text_bytes += bytes;
        count += 1;
    }
    count.max(1).min(events.len())
}

/// An error with its whole source chain (the QUIC close reason of a peer that rejected
/// the connection, e.g. a wire-version mismatch, sits in a source).
pub fn describe_rpc_error(e: &(dyn std::error::Error + 'static)) -> String {
    let mut out = e.to_string();
    let mut cur = e.source();
    while let Some(c) = cur {
        let m = c.to_string();
        if !out.contains(&m) {
            out.push_str(": ");
            out.push_str(&m);
        }
        cur = c.source();
    }
    out
}

/// Where a request entered the node.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Origin {
    /// In-process irpc client of this node.
    Local,
    /// Authenticated remote Iroh endpoint (id taken from the QUIC/TLS handshake).
    Remote(NodeId),
}

/// Which authenticated remote endpoints may talk to this node, and in which role.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Admission {
    /// Peer nodes: Hello, Deliver, FetchArtifact.
    pub peers: HashSet<NodeId>,
    /// Controllers: Control, Subscribe, FetchArtifact.
    pub controllers: HashSet<NodeId>,
}

impl Admission {
    pub fn admits(&self, id: &NodeId) -> bool {
        self.peers.contains(id) || self.controllers.contains(id)
    }
}

/// Smoothed round trip and its mean deviation (the RFC 6298 estimator; live-only).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct RttEstimate {
    pub(crate) srtt: Duration,
    pub(crate) rttvar: Duration,
}

impl RttEstimate {
    pub(crate) fn sample(prev: Option<Self>, r: Duration) -> Self {
        match prev {
            None => Self {
                srtt: r,
                rttvar: r / 2,
            },
            Some(e) => Self {
                rttvar: (e.rttvar * 3 + e.srtt.abs_diff(r)) / 4,
                srtt: (e.srtt * 7 + r) / 8,
            },
        }
    }
}

#[derive(Debug, Default)]
struct DirectoryState {
    /// Authoritative agent -> hosting node bindings (from configuration).
    bindings: HashMap<AgentId, NodeId>,
    descriptors: BTreeMap<AgentId, AgentDescriptor>,
}

/// Agent bindings plus the advertised descriptors used for routing and by the
/// communication policy. Remote descriptors are only accepted for agents bound to the
/// advertising node.
#[derive(Debug, Default)]
pub struct Directory {
    state: RwLock<DirectoryState>,
    /// Woken when an agent's advertised load may have dropped to zero (agents waiting on
    /// it check for idle peers at once instead of at their next poll).
    idle: tokio::sync::Notify,
}

impl Directory {
    /// Binds `agent` to `node`; installs a placeholder descriptor (unavailable until the
    /// node answers Hello).
    pub fn bind(&self, agent: AgentId, node: NodeId) {
        let mut st = self.state.write();
        st.bindings.insert(agent.clone(), node);
        st.descriptors
            .entry(agent.clone())
            .or_insert_with(|| AgentDescriptor {
                agent,
                node,
                role: String::new(),
                actor: crate::protocol::Actor::Worker,
                supervisor: None,
                responsibilities: Vec::new(),
                holdings: Vec::new(),
                available: false,
                load: 0,
            });
    }

    /// Local registration (binding + descriptor).
    pub fn upsert_local(&self, d: AgentDescriptor) {
        let mut st = self.state.write();
        st.bindings.insert(d.agent.clone(), d.node);
        st.descriptors.insert(d.agent.clone(), d);
    }

    /// Applies descriptors advertised by `peer`; ignores agents not bound to it.
    pub fn update_from_peer(&self, peer: NodeId, descriptors: &[AgentDescriptor]) -> usize {
        let mut st = self.state.write();
        let mut applied = 0;
        for d in descriptors {
            if Self::bound(&st, &d.agent) != Some(peer) {
                continue;
            }
            let mut d = d.clone();
            d.node = peer;
            // Keep the advertised availability (an agent may be partitioned while its node
            // is reachable).
            st.descriptors.insert(d.agent.clone(), d);
            applied += 1;
        }
        drop(st);
        if applied > 0 {
            self.idle.notify_waiters();
        }
        applied
    }

    /// Resolves when an agent's advertised load may have dropped to zero (see `idle`).
    pub fn idle_notified(&self) -> tokio::sync::futures::Notified<'_> {
        self.idle.notified()
    }

    pub fn get(&self, agent: &AgentId) -> Option<AgentDescriptor> {
        self.state.read().descriptors.get(agent).cloned()
    }

    /// Read the actor kind without cloning a descriptor's role and topic vectors.
    pub fn actor_of(&self, agent: &AgentId) -> Option<crate::protocol::Actor> {
        self.state.read().descriptors.get(agent).map(|d| d.actor)
    }

    /// The agent's advertised load (open tasks), without cloning its descriptor.
    pub fn load_of(&self, agent: &AgentId) -> Option<u32> {
        self.state.read().descriptors.get(agent).map(|d| d.load)
    }

    /// Whether the agent is known and available, without cloning its descriptor.
    pub fn is_available(&self, agent: &AgentId) -> bool {
        self.state
            .read()
            .descriptors
            .get(agent)
            .is_some_and(|d| d.available)
    }

    /// Node the agent is bound to (routing + sender binding check).
    pub fn node_of(&self, agent: &AgentId) -> Option<NodeId> {
        Self::bound(&self.state.read(), agent)
    }

    /// Configured binding, else prefix binding: a dynamic agent `<root>/<n>/…` is bound to
    /// the node its root agent is configured on, so peers verify dynamic senders without new
    /// trust and nobody can claim an id under another node's prefix.
    fn bound(st: &DirectoryState, agent: &AgentId) -> Option<NodeId> {
        if let Some(n) = st.bindings.get(agent) {
            return Some(*n);
        }
        let (root, _) = agent.as_str().split_once('/')?;
        st.bindings.get(&AgentId::new(root)).copied()
    }

    pub fn all(&self) -> Vec<AgentDescriptor> {
        self.state.read().descriptors.values().cloned().collect()
    }

    pub fn set_load(&self, agent: &AgentId, load: u32) {
        if let Some(d) = self.state.write().descriptors.get_mut(agent) {
            d.load = load;
        }
        if load == 0 {
            self.idle.notify_waiters();
        }
    }

    pub fn set_node_available(&self, node: NodeId, available: bool) {
        for d in self.state.write().descriptors.values_mut() {
            if d.node == node {
                d.available = available;
            }
        }
    }

    pub fn set_agent_available(&self, agent: &AgentId, available: bool) {
        if let Some(d) = self.state.write().descriptors.get_mut(agent) {
            d.available = available;
        }
    }
}

/// Messages from the node (or driver) into an agent task.
#[derive(Debug)]
pub enum Control {
    Assign(crate::agent::TaskSpec),
    UpdateTask(crate::agent::TaskSpec),
    Delivery {
        msg: MessageId,
        to: AgentId,
        status: DeliveryStatus,
    },
    DocumentUpdated {
        shard: String,
        doc: String,
        old: Option<ContentHash>,
        /// Durable identity of the update: its position in the node's `shards.log`.
        update: u64,
    },
    CancelTask {
        task: TaskId,
        reason: String,
    },
    /// Stop for good: the agent's parent retired it (state dropped, slot removed).
    Retire,
    /// Re-decide the open tasks (a child of this agent was just registered).
    Wake,
    Shutdown,
}

pub(crate) struct AgentSlot {
    pub inbox: Arc<Inbox>,
    pub control: Option<mpsc::UnboundedSender<Control>>,
    /// Pending work reported by the agent loop (decisions, jobs, dirty tasks, backlog).
    pub busy: Arc<AtomicUsize>,
}

struct Outgoing {
    envelope: Arc<Envelope>,
    /// Already went through a shuffle window (never reshuffled).
    shuffled: bool,
    /// When it was queued (its handover time is measured from here).
    queued: RuntimeInstant,
    /// Deterministic-eval per-recipient activity guard (`pending_in_rx` -> `in_worker` -> dropped).
    guard: Option<ActiveOutboundGuard>,
}

#[derive(Default)]
struct OutgoingState {
    copies: usize,
    withdrawn: bool,
}

struct IngestRequest {
    batch: IngestBatch,
    reply: oneshot::Sender<(Vec<IngestEvent>, ModelResult<StateVersion>)>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct ShardUpdate {
    shard: String,
    doc: String,
    media_type: String,
    text: String,
}

/// File of completed document-update obligations: one `u64` update identity per record,
/// appended once the owning agent has durably recorded the update (see
/// [`Node::complete_document_update`]). Kept apart from `shards.log` so that log's record
/// format is unchanged.
pub const SHARD_ACKS_FILE: &str = "shards.acks";

/// How far [`Node::update_document_until`] carries an update before returning. Every
/// stage before `Notified` is a fault-injection point for crash tests: the caller crashes
/// the node there and restarts it from the same data dir.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UpdateStage {
    /// Appended to `shards.log` only; the in-memory shard and the owner are untouched.
    Logged,
    /// Also applied to the in-memory shard; the owner is not notified.
    Applied,
    /// Also handed to the owner (a complete update).
    Notified,
}

/// An update whose owner-invalidation obligation is not complete yet.
#[derive(Clone, Debug)]
struct PendingUpdate {
    owner: AgentId,
    shard: String,
    doc: String,
    /// Hash of the document version the update superseded (`None`: a new document).
    old: Option<ContentHash>,
}

/// Durable document-update obligations: each update's identity is its position in
/// `shards.log`; it stays pending until its owner has durably recorded it.
#[derive(Default)]
struct UpdateOutbox {
    /// Identity of the next update (the number of records in `shards.log`).
    next: u64,
    pending: BTreeMap<u64, PendingUpdate>,
    /// [`SHARD_ACKS_FILE`] when the node has a data dir.
    completions: Option<FrameLog>,
    /// Fault injection ([`Node::hold_update_completions`]): completions are not recorded.
    hold: bool,
}

/// The request no-activity timeout for a node hosting `agents` agents.  A big hierarchy's
/// decision path is slower (p50 372-428 ms, p95 1232 ms at nineteen agents against a 6000 ms
/// timeout), so above eight agents the default is twenty seconds; the scale curve's arms show
/// big shapes failing outright at 6000 ms and solving the task at 20000 (docs/RESULTS.md,
/// `swarm-scale-coordination`).
pub fn request_timeout_for(agents: usize) -> Duration {
    if agents <= 8 {
        Duration::from_secs(5)
    } else {
        Duration::from_secs(20)
    }
}

/// The ingest collection window serving entry points ship with: 5 ms, from the paired lane
/// (`ingest-window-default`).  Window zero stays reachable (`--ingest-window-ms 0`).
/// Rows of the shared database's `notes` table that a decision packet may carry
/// (docs/ARCHITECTURE.md, "Shared database": what an agent can condition on).
pub const DEFAULT_MAX_PACKET_NOTES: usize = 8;

pub const DEFAULT_INGEST_WINDOW_MS: u64 = 5;

/// Aligns decisions to a tick: every agent that asks between two grants proceeds at the same
/// instant, so the adapter packs them into one forward.  A zero tick (the default) grants at
/// once and is today's behaviour byte for byte.
#[derive(Debug)]
pub struct DecisionGate {
    tick: Duration,
    next_grant: Mutex<Instant>,
}

impl DecisionGate {
    pub fn new(tick: Duration) -> Self {
        Self {
            tick,
            next_grant: Mutex::new(Instant::now()),
        }
    }

    /// Returns when this decision may start.  A caller that arrives after the last grant opens
    /// the next instant and goes at once; everyone arriving before it wakes together.
    pub async fn wait(&self) {
        if self.tick.is_zero() {
            return;
        }
        let target = {
            let mut next = self.next_grant.lock();
            if Instant::now() >= *next {
                *next = Instant::now() + self.tick;
                return;
            }
            *next
        };
        tokio::time::sleep_until(target.into()).await;
    }
}

pub struct NodeConfig {
    pub name: String,
    pub id: NodeId,
    pub limits: Limits,
    pub latent: LatentPolicy,
    /// Number of latent vectors composed for eligible decision-caused sends; 0 disables them.
    pub latent_k: u32,
    /// Delegation depth of root tasks (default `agent::ROOT_DEPTH_BUDGET`, 2). Lower values are an
    /// opt-in for measurements (issue #17: amplification at depth 0, 1 and 2); above the default is
    /// refused at spawn, because the protocol refuses a delegate that claims the root budget. Root
    /// tasks take it when assigned, so a recovered node must run with the value it was started with.
    pub root_depth_budget: u8,
    pub inbox: InboxConfig,
    pub outbound_capacity: usize,
    pub label: MeasurementLabel,
    /// Enables durable event logs, checkpoints, inbox journals, tool ledger, report sink.
    pub data_dir: Option<PathBuf>,
    pub durability: Durability,
    /// Checkpoint an agent after this many events.
    pub checkpoint_every: u64,
    pub admission: Admission,
    /// Per-attempt deadline for a Deliver round trip before it is retried.
    pub delivery_timeout: Duration,
    /// Export all runtime events (incl. ingest/decision traces) as JSON lines.
    pub trace_jsonl: Option<PathBuf>,
    /// Transport-layer ablations applied to outgoing messages (evaluation only).
    pub interventions: Interventions,
    /// Inference budget: stop deciding once decision calls + ingested events reach it.
    pub budget: Option<u64>,
    /// Communication policy of the hosted agents (reported in status).
    pub comm_policy: crate::policy::CommMode,
    /// A request whose peer shows no activity (reply, ack, progress) for this long times
    /// out; the fact may then be asked again.  `None` scales it with the hosted agent count
    /// ([`request_timeout_for`]); an explicit value always wins.
    pub request_timeout: Option<Duration>,
    /// Upper bound of one model `ingest` call; a timed-out call counts as a failed ingest
    /// (retried with the same offsets, see `Agent::on_ingest_done`).
    pub ingest_timeout: Duration,
    /// How long the ingest batcher waits for more agents' batches before calling the backend
    /// once.  A node built by [`NodeConfig::local`] defaults to zero so in-process tests stay
    /// deterministic; serving entry points (the CLI and deploy specs) default to
    /// [`DEFAULT_INGEST_WINDOW_MS`], the paired lane's GO (docs/RESULTS.md).
    /// A window merges calls into fewer forwards without merging any agent's batches, so
    /// per-agent versions are unchanged (docs/RESULTS.md, the ingest-window preregistration).
    pub ingest_window: Duration,
    /// Decisions wait for the next tick grant instead of starting at once (default zero).
    pub decision_tick: Duration,
    /// Runtime-driven topology growth (spawn / clone / specialize / retire) and its budgets.
    pub growth: crate::policy::growth::GrowthConfig,
    /// Sensorium: a `self.*` block in every decision packet (default off: packets
    /// unchanged).
    pub sensorium: bool,
    /// Case memory (opened train-split store) for packet retrieval (default off).
    pub cases: Option<Arc<crate::cases::CaseMemory>>,
    /// Creator-issued, current task-scoped neural-stream memory (default off).
    pub source_memory: Option<Arc<crate::source_memory::SourceMemory>>,
    /// Owner of the task sandbox: proposes candidate commands and runs the chosen one
    /// (default off: no `run_command` candidate is ever offered). See
    /// `crate::environment`.
    pub environment: Option<Arc<dyn crate::environment::CommandEnvironment>>,
    /// Deadline for one environment reply (`propose`). The slice invariant is that no
    /// decision waits on anything of unbounded duration, so a silent or hung environment
    /// settles the step as a proposal failure instead of holding the task forever. The
    /// socket transport's own timeout is noticed first when it is shorter; this is the
    /// runtime's contract for every implementation.
    pub environment_timeout: Duration,
    /// The run's shared SQLite database (`run_sql`'s target, and the file agents may `sqlite3`
    /// alongside). `None`: no shared database exists and `run_sql` fails.
    pub shared_db: Option<Arc<crate::shared_db::SharedDb>>,
    /// Shared-database rows placed into every decision packet (`note.<agent>/<task>.<key>`):
    /// what any agent of this node left in the database, so the RWKV head conditions on it.
    /// Default off (packets unchanged); on only means that a run with a shared database can be
    /// measured with and without it.
    pub packet_notes: bool,
    /// Upper bound of rows kept in that digest (newest win, oldest evicted).
    pub max_packet_notes: usize,
    /// Claims rule: a peer's fresh claim row on a fact withdraws this agent's own fetch or
    /// request for that fact (default off; needs `packet_notes`, docs/RESULTS.md).
    pub claims: Option<crate::policy::ClaimsRule>,
    /// Decisions a live environment proposal may stay unselected before the runtime drops it
    /// (default 3): a live proposal withholds completion, so a head that never picks
    /// `run_command` would otherwise strand the task (measured, docs/RESULTS.md).
    pub max_proposal_idle: u32,
    /// Start one agent from another agent's saved recurrent state (default: none). Applied only
    /// when the agent has no durable state of its own — a recovered agent keeps its own.
    pub seed_state: Option<crate::driver::SeedState>,
    /// Opt-in deterministic discrete-event execution (`--deterministic-eval`): replaces simulated
    /// wall-clock sleeps/timestamps with [`SimClock`] advancing only at quiescence barriers and
    /// serializes per-agent and multi-agent turns in canonical order while keeping real wall-clock
    /// timeouts on backend IPC. Default `false` (100% unchanged production behavior).
    pub deterministic_eval: bool,
}

/// One row the run's shared database gave this node, from a committed `SqlRan` result in the
/// `notes` shape (`agent, task, key, value`).
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SqlNote {
    pub agent: String,
    pub task: String,
    pub key: String,
    pub value: String,
}

pub(crate) fn latent_policy(
    latent_k: u32,
    limits: &Limits,
    info: &swarm_model::BackendInfo,
) -> std::io::Result<LatentPolicy> {
    if latent_k == 0 {
        return Ok(LatentPolicy::default());
    }
    let support = info.latent.as_ref().ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!(
                "latent_k={latent_k} requested, but backend {:?} does not support latents",
                info.kind
            ),
        )
    })?;
    if support.dim == 0 || support.max_k == 0 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "backend latent support has an empty dimension or max_k",
        ));
    }
    if support.dtype != swarm_model::LatentDtype::BF16 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "backend latent support is not bf16",
        ));
    }
    if latent_k > support.max_k {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!(
                "latent_k={latent_k} exceeds backend max_k={}",
                support.max_k
            ),
        ));
    }
    let latent_bytes = u64::from(latent_k)
        .checked_mul(u64::from(support.dim))
        .and_then(|n| n.checked_mul(support.dtype.size() as u64))
        .ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "latent_k * dim * dtype_size overflows",
            )
        })?;
    if latent_bytes > limits.max_latent_bytes as u64 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!(
                "latent_k={latent_k} needs {latent_bytes} bytes, exceeding max_latent_bytes={}",
                limits.max_latent_bytes
            ),
        ));
    }
    Ok(LatentPolicy {
        accepted_revision: Some(support.revision.clone()),
    })
}

/// Cell text of one note row, if `result` is the seeded `notes` shape.
pub fn note_row(columns: &[String], row: &[String]) -> Option<SqlNote> {
    let index = |name: &str| columns.iter().position(|c| c.eq_ignore_ascii_case(name));
    let (agent, task, key, value) = (
        index("agent")?,
        index("task")?,
        index("key")?,
        index("value")?,
    );
    Some(SqlNote {
        agent: row.get(agent)?.clone(),
        task: row.get(task)?.clone(),
        key: row.get(key)?.clone(),
        value: row.get(value)?.clone(),
    })
}

impl NodeConfig {
    pub fn local(name: &str, label: MeasurementLabel) -> Self {
        Self {
            name: name.into(),
            id: NodeId::local_named(name),
            limits: Limits::default(),
            latent: LatentPolicy::default(),
            latent_k: 0,
            root_depth_budget: crate::agent::ROOT_DEPTH_BUDGET,
            inbox: InboxConfig::default(),
            outbound_capacity: 256,
            label,
            data_dir: None,
            durability: Durability::default(),
            checkpoint_every: 64,
            admission: Admission::default(),
            delivery_timeout: Duration::from_secs(5),
            trace_jsonl: None,
            interventions: Interventions::default(),
            budget: None,
            comm_policy: Default::default(),
            request_timeout: None,
            ingest_timeout: Duration::from_secs(60),
            ingest_window: Duration::ZERO,
            decision_tick: Duration::ZERO,
            growth: Default::default(),
            sensorium: false,
            cases: None,
            source_memory: None,
            environment: None,
            environment_timeout: Duration::from_secs(30),
            shared_db: None,
            packet_notes: false,
            max_packet_notes: DEFAULT_MAX_PACKET_NOTES,
            claims: None,
            max_proposal_idle: 3,
            seed_state: None,
            deterministic_eval: false,
        }
    }
}

pub struct Node {
    pub id: NodeId,
    pub name: String,
    pub limits: Limits,
    pub latent: LatentPolicy,
    pub latent_k: u32,
    pub root_depth_budget: u8,
    pub inbox_config: InboxConfig,
    pub backend: Arc<dyn InferenceBackend>,
    pub directory: Directory,
    pub artifacts: ArtifactStore,
    pub shards: Arc<Shards>,
    /// Task environment (proposes and runs commands); `None` on a node without one.
    pub environment: Option<Arc<dyn crate::environment::CommandEnvironment>>,
    /// Deadline for one environment reply (the slice invariant's bounded wait).
    pub environment_timeout: Duration,
    /// The run's shared SQLite database; `None` on a node without one.
    pub shared_db: Option<Arc<crate::shared_db::SharedDb>>,
    pub tools: ToolExecutor,
    pub metrics: Arc<Metrics>,
    pub events: EventBus,
    pub data_dir: Option<PathBuf>,
    pub durability: Durability,
    pub checkpoint_every: u64,
    pub admission: Admission,
    /// Cancelled when the node stops (graceful or simulated crash).
    pub lifetime: CancellationToken,
    delivery_timeout: Duration,
    pub interventions: Interventions,
    pub budget: Option<u64>,
    /// Zero of the interventions' time windows: the first controller event subscription this
    /// incarnation admitted. The episode driver subscribes once every node is ready, right
    /// before it assigns the first task. A deployed node can run, and answer status polls
    /// while its peers exchange Hello, for seconds before that.
    fault_clock: OnceLock<Instant>,
    /// Random id of this process's lifetime (control-event sequences are per incarnation).
    incarnation: u64,
    comm_policy: crate::policy::CommMode,
    /// The timeout the caller chose, if any; `None` scales with the hosted agent count.
    request_timeout_spec: Option<Duration>,
    /// How many agents this node hosts (set when shards are installed).
    hosted_count: AtomicUsize,
    pub growth: crate::policy::growth::GrowthConfig,
    pub sensorium: bool,
    pub cases: Option<Arc<crate::cases::CaseMemory>>,
    pub source_memory: Option<Arc<crate::source_memory::SourceMemory>>,
    /// Dynamic agents retired on this node (deliveries to them are rejected as `Retired`).
    retired: RwLock<HashSet<AgentId>>,
    /// Spawns committed but not registered yet (counted by the agent budget).
    pending_spawns: AtomicI64,
    local_client: SwarmClient,
    agents: RwLock<HashMap<AgentId, AgentSlot>>,
    agent_tasks: Mutex<Vec<tokio::task::JoinHandle<()>>>,
    routes: RwLock<HashMap<NodeId, SwarmClient>>,
    outbound: Mutex<HashMap<AgentId, mpsc::Sender<Outgoing>>>,
    outbound_capacity: usize,
    outbound_pending: AtomicI64,
    ingest_tx: mpsc::Sender<IngestRequest>,
    /// Decision tick grants (see [`DecisionGate`]); zero tick = grant at once.
    pub decision_gate: Arc<DecisionGate>,
    welcomed: Mutex<HashSet<NodeId>>,
    /// Live-only: acknowledgement round trip per peer node (see [`Node::round_trip`]).
    round_trips: Mutex<HashMap<NodeId, RttEstimate>>,
    /// Live-only: time from queueing a message to the transport handing it over, per
    /// destination node (see [`Node::round_trip`]).
    handovers: Mutex<HashMap<NodeId, RttEstimate>>,
    /// Live-only: when the latest Hello whose reply was applied went out, per peer node
    /// (see [`Node::hello_sent`]).
    hello_sent: Mutex<HashMap<NodeId, RuntimeInstant>>,
    /// Live queued copies and their withdrawal state. Recovery may queue another copy
    /// of an envelope still held by this node; withdrawal covers all of them.
    outgoing_state: Mutex<HashMap<MessageId, OutgoingState>>,
    /// Woken on every withdrawal: a delivery waiting out its retry backoff checks at once
    /// whether it was withdrawn.
    withdrawals: tokio::sync::Notify,
    /// Live-only: reply time per request kind, pooled over this node's agents and their
    /// peers (see [`Node::pooled_reply_time`]).
    reply_times: Mutex<HashMap<BodyKind, RttEstimate>>,
    /// Live-only: when an agent of this node last detected a lost message (see
    /// [`Node::losing_messages`]).
    last_loss: Mutex<Option<RuntimeInstant>>,
    /// Optional discrete-event logical clock (`--deterministic-eval`).
    sim_clock: Option<Arc<SimClock>>,
    /// Last Hello failure per peer (cleared on success).
    peer_errors: Mutex<BTreeMap<NodeId, String>>,
    /// Set once a backend call failed fatally (e.g. the model adapter connection is gone).
    backend_lost: Mutex<Option<String>>,
    outcomes: Mutex<BTreeMap<TaskId, RootOutcome>>,
    recovery: Mutex<Vec<RecoveryInfo>>,
    shard_log: Mutex<Option<FrameLog>>,
    /// Document-update obligations (locked before `shard_log` and the shards).
    updates: Mutex<UpdateOutbox>,
    shutdown_requested: tokio::sync::Notify,
    trace_writer: Mutex<Option<tokio::task::JoinHandle<()>>>,
    /// Live derivative of committed `SqlRan` results in the `notes` shape (see
    /// [`Node::sql_notes`]): newest last, deduplicated by (agent, task, key).
    sql_notes: std::sync::Mutex<std::collections::VecDeque<SqlNote>>,
    /// Cap of that digest, and whether packets carry it.
    max_packet_notes: usize,
    pub packet_notes: bool,
    /// Claims rule the policy applies to that digest (default: no rule).
    pub claims_rule: Option<crate::policy::ClaimsRule>,
    /// Agent started from a saved state (default: none).
    pub seed_state: Option<crate::driver::SeedState>,
    /// Decisions a live proposal may stay unselected before the runtime drops it.
    pub max_proposal_idle: u32,
}

impl Node {
    /// Creates the node (opening its durable stores if configured) and spawns its local irpc
    /// service loop and ingest batcher.
    pub fn spawn(
        mut config: NodeConfig,
        backend: Arc<dyn InferenceBackend>,
    ) -> std::io::Result<Arc<Self>> {
        if config.latent_k > 0 {
            config.latent = latent_policy(config.latent_k, &config.limits, backend.info())?;
        }
        if config.root_depth_budget > crate::agent::ROOT_DEPTH_BUDGET {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!(
                    "root_depth_budget {} exceeds the protocol's root depth {}",
                    config.root_depth_budget,
                    crate::agent::ROOT_DEPTH_BUDGET
                ),
            ));
        }
        let metrics = Arc::new(Metrics::new(config.label.clone()));
        if config.latent_k > 0 {
            metrics.enable_latent_metrics();
        }
        let shards = Arc::new(Shards::default());
        let tools = match &config.data_dir {
            Some(dir) => {
                std::fs::create_dir_all(dir)?;
                let sink = Arc::new(ReportSink::open(
                    &dir.join("reports.log"),
                    config.durability,
                )?);
                ToolExecutor::open(
                    config.id,
                    shards.clone(),
                    sink,
                    metrics.clone(),
                    &dir.join("tools.ledger"),
                    config.durability,
                )?
            }
            None => ToolExecutor::new(
                config.id,
                shards.clone(),
                Arc::new(ReportSink::default()),
                metrics.clone(),
            ),
        };
        let tools = match &config.environment {
            Some(environment) => tools.with_environment(environment.clone()),
            None => tools,
        };
        let sim_clock = config.deterministic_eval.then(|| Arc::new(SimClock::new()));
        let tools = match &config.shared_db {
            Some(db) => {
                if let Some(clk) = &sim_clock {
                    let clk = clk.clone();
                    tools
                        .with_shared_db(db.clone())
                        .with_clock(Arc::new(move || clk.elapsed_ms()))
                } else {
                    let started = std::time::Instant::now();
                    tools
                        .with_shared_db(db.clone())
                        .with_clock(Arc::new(move || started.elapsed().as_millis() as u64))
                }
            }
            None => tools,
        }
        .with_sim_clock(sim_clock.clone());
        let (svc_tx, svc_rx) = mpsc::channel::<SwarmMessage>(1024);
        let (ingest_tx, ingest_rx) = mpsc::channel(1024);
        let node = Arc::new(Self {
            id: config.id,
            name: config.name,
            limits: config.limits,
            latent: config.latent,
            latent_k: config.latent_k,
            root_depth_budget: config.root_depth_budget,
            inbox_config: config.inbox,
            backend: backend.clone(),
            directory: Directory::default(),
            artifacts: ArtifactStore::default(),
            environment: config.environment.clone(),
            environment_timeout: config.environment_timeout,
            shared_db: config.shared_db.clone(),
            tools,
            shards,
            metrics,
            events: EventBus::with_sim_clock(sim_clock.clone()),
            data_dir: config.data_dir,
            durability: config.durability,
            checkpoint_every: config.checkpoint_every.max(1),
            admission: config.admission,
            lifetime: CancellationToken::new(),
            delivery_timeout: config.delivery_timeout,
            interventions: config.interventions,
            budget: config.budget,
            fault_clock: OnceLock::new(),
            incarnation: {
                let mut h = blake3::Hasher::new();
                h.update(&config.id.0);
                h.update(&std::process::id().to_le_bytes());
                let now = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_default();
                h.update(&now.as_nanos().to_le_bytes());
                u64::from_le_bytes(h.finalize().as_bytes()[..8].try_into().expect("8 bytes"))
            },
            comm_policy: config.comm_policy,
            request_timeout_spec: config.request_timeout,
            hosted_count: AtomicUsize::new(0),
            growth: config.growth.clone(),
            sensorium: config.sensorium,
            cases: config.cases.clone(),
            source_memory: config.source_memory.clone(),
            retired: RwLock::new(HashSet::new()),
            pending_spawns: AtomicI64::new(0),
            local_client: SwarmClient::local(svc_tx),
            agents: RwLock::new(HashMap::new()),
            agent_tasks: Mutex::new(Vec::new()),
            routes: RwLock::new(HashMap::new()),
            outbound: Mutex::new(HashMap::new()),
            outbound_capacity: config.outbound_capacity,
            outbound_pending: AtomicI64::new(0),
            ingest_tx,
            decision_gate: Arc::new(DecisionGate::new(config.decision_tick)),
            welcomed: Mutex::new(HashSet::new()),
            round_trips: Mutex::new(HashMap::new()),
            handovers: Mutex::new(HashMap::new()),
            hello_sent: Mutex::new(HashMap::new()),
            outgoing_state: Mutex::new(HashMap::new()),
            withdrawals: tokio::sync::Notify::new(),
            reply_times: Mutex::new(HashMap::new()),
            last_loss: Mutex::new(None),
            sim_clock: sim_clock.clone(),
            peer_errors: Mutex::new(BTreeMap::new()),
            backend_lost: Mutex::new(None),
            outcomes: Mutex::new(BTreeMap::new()),
            recovery: Mutex::new(Vec::new()),
            shard_log: Mutex::new(None),
            updates: Mutex::new(UpdateOutbox::default()),
            shutdown_requested: tokio::sync::Notify::new(),
            sql_notes: std::sync::Mutex::new(std::collections::VecDeque::new()),
            max_packet_notes: config.max_packet_notes.max(1),
            packet_notes: config.packet_notes,
            claims_rule: config.claims,
            seed_state: config.seed_state,
            max_proposal_idle: config.max_proposal_idle.max(1),
            trace_writer: Mutex::new(None),
        });
        if let Some(path) = &config.trace_jsonl {
            *node.trace_writer.lock() = Some(node.events.spawn_jsonl_writer(path)?);
        }
        node.routes
            .write()
            .insert(node.id, node.local_client.clone());
        tokio::spawn(Self::service_loop(Arc::downgrade(&node), svc_rx));
        let lifetime = node.lifetime.clone();
        let (b, m, t) = (backend, node.metrics.clone(), config.ingest_timeout);
        // Under --deterministic-eval, never wait on a wall-clock ingest window.
        let window = if config.deterministic_eval {
            Duration::ZERO
        } else {
            config.ingest_window
        };
        tokio::spawn(async move {
            tokio::select! {
                _ = lifetime.cancelled() => {}
                _ = Self::ingest_loop(b, m, t, window, ingest_rx) => {}
            }
        });
        Ok(node)
    }

    pub fn sim_clock(&self) -> Option<&Arc<SimClock>> {
        self.sim_clock.as_ref()
    }

    pub fn is_deterministic_eval(&self) -> bool {
        self.sim_clock.is_some()
    }

    pub fn now_ms(&self) -> u64 {
        self.sim_clock
            .as_ref()
            .map_or_else(now_ms, |clk| clk.now_ms())
    }

    pub fn now_instant(&self) -> RuntimeInstant {
        self.sim_clock
            .as_ref()
            .map_or_else(RuntimeInstant::wall_now, |clk| clk.now_instant())
    }

    pub fn fault_elapsed_ms(&self) -> u64 {
        if let Some(clk) = &self.sim_clock {
            clk.fault_elapsed_ms()
        } else {
            self.fault_clock
                .get()
                .map_or(0, |t| t.elapsed().as_millis() as u64)
        }
    }

    /// In-process irpc client for this node's service (no serialization).
    pub fn client(&self) -> SwarmClient {
        self.local_client.clone()
    }

    pub fn add_route(&self, node: NodeId, client: SwarmClient) {
        self.routes.write().insert(node, client);
    }

    fn route(&self, node: &NodeId) -> Option<SwarmClient> {
        self.routes.read().get(node).cloned()
    }

    /// Client for a node this node has a route to (itself or a configured peer).
    pub fn route_to(&self, node: &NodeId) -> Option<SwarmClient> {
        self.route(node)
    }

    pub fn backend_summary(&self) -> BackendSummary {
        let info = self.backend.info();
        BackendSummary {
            kind: info.kind,
            revisions: info.revisions.clone(),
        }
    }

    pub fn agent_dir(&self, agent: &AgentId) -> Option<PathBuf> {
        self.data_dir
            .as_ref()
            .map(|d| d.join("agents").join(agent.as_str()))
    }

    pub(crate) fn register_agent(&self, descriptor: AgentDescriptor, slot: AgentSlot) {
        let agent = descriptor.agent.clone();
        let n = {
            let mut agents = self.agents.write();
            agents.insert(descriptor.agent.clone(), slot);
            agents.len()
        };
        self.metrics.raise(Counter::PeakAgents, n as u64);
        self.directory.upsert_local(descriptor);
        self.redeliver_updates(&agent);
    }

    /// Agents registered here plus spawns committed but not registered yet.
    /// Records one note row a committed `SqlRan` result carried (see [`note_row`]). Newest
    /// last, deduplicated by (agent, task, key); the digest keeps at most `max_packet_notes`.
    /// Live-only derivative of committed events, so replay rebuilds the same digest.
    pub fn record_sql_note(&self, note: SqlNote) {
        let mut notes = self.sql_notes.lock().expect("sql_notes");
        if let Some(slot) = notes
            .iter_mut()
            .find(|n| n.agent == note.agent && n.task == note.task && n.key == note.key)
        {
            *slot = note;
            return;
        }
        notes.push_back(note);
        while notes.len() > self.max_packet_notes {
            notes.pop_front();
        }
    }

    /// The digest, oldest first, as decision-packet facts: `note.<agent>/<task>.<key>`.
    pub fn sql_note_facts(&self) -> Vec<swarm_model::PacketFact> {
        if !self.packet_notes {
            return Vec::new();
        }
        self.sql_notes
            .lock()
            .expect("sql_notes")
            .iter()
            .map(|n| swarm_model::PacketFact {
                key: format!(
                    "{}{}/{}.{}",
                    swarm_model::catalog::PACKET_NOTE_PREFIX,
                    n.agent,
                    n.task,
                    n.key
                ),
                value: n.value.clone(),
            })
            .collect()
    }

    pub fn agent_count(&self) -> usize {
        self.agents.read().len() + self.pending_spawns.load(Ordering::SeqCst).max(0) as usize
    }

    pub(crate) fn spawn_reserved(&self, delta: i64) {
        self.pending_spawns.fetch_add(delta, Ordering::SeqCst);
    }

    /// Marks a dynamic agent retired: later deliveries to it are rejected (`Retired`) and
    /// its descriptor is advertised unavailable. The agent itself stops on `Control::Retire`.
    pub fn retire_agent(self: &Arc<Self>, agent: &AgentId) {
        self.retired.write().insert(agent.clone());
        self.directory.set_agent_available(agent, false);
        self.control(agent, Control::Retire);
        self.announce();
    }

    pub fn is_retired(&self, agent: &AgentId) -> bool {
        self.retired.read().contains(agent)
    }

    /// Records a dynamic agent retired in an earlier incarnation (recovery).
    pub(crate) fn note_retired(&self, agent: &AgentId) {
        self.retired.write().insert(agent.clone());
    }

    /// Removes a stopped (retired) agent's slot.
    pub(crate) fn remove_agent(&self, agent: &AgentId) {
        self.agents.write().remove(agent);
        // A retired agent's claims go with it: the syndicated-actor model's retraction, done with
        // the journal this runtime already keeps. Peers stop counting a claim the moment its
        // claimant is gone instead of waiting out `--claim-ttl-ms`, which stays as the backstop
        // for a lost retraction (docs/ARCHITECTURE.md, "Shared database").
        self.retract_claims_of(agent);
    }

    /// Retracts every claim row `agent` asserted into the packet digest (see [`Node::sql_note_facts`]).
    /// The digest is a live derivative of committed events, so a retirement retracts at the same
    /// point on replay: deterministic, no tombstone needed on one node.
    pub fn retract_claims_of(&self, agent: &AgentId) -> usize {
        let mut notes = self.sql_notes.lock().expect("sql_notes");
        let before = notes.len();
        notes.retain(|n| {
            !(n.agent == agent.0 && n.key.starts_with(crate::policy::CLAIM_KEY_PREFIX))
        });
        before - notes.len()
    }

    /// Sends Hello to every admitted peer now, so they learn new or changed descriptors
    /// (spawned, specialized, retired agents) without waiting for the refresh loop.
    pub fn announce(self: &Arc<Self>) {
        let peers: Vec<NodeId> = self.admission.peers.iter().copied().collect();
        if peers.is_empty() {
            return;
        }
        let node = Arc::downgrade(self);
        tokio::spawn(async move {
            let Some(n) = node.upgrade() else { return };
            for p in peers {
                if let Err(e) = n.hello_peer(p).await {
                    debug!(peer = %p.short(), error = %e, "announce failed");
                }
            }
        });
    }

    pub(crate) fn add_agent_task(&self, handle: tokio::task::JoinHandle<()>) {
        self.agent_tasks.lock().push(handle);
    }

    /// Registers a raw mailbox for `descriptor.agent` without an agent loop: messages are
    /// admitted into the returned inbox and consumed by the caller (external endpoints,
    /// benchmarks, tests).
    pub fn attach_mailbox(&self, descriptor: AgentDescriptor) -> Arc<Inbox> {
        let inbox = Arc::new(Inbox::new(self.inbox_config.clone()));
        self.register_agent(
            descriptor,
            AgentSlot {
                inbox: inbox.clone(),
                control: None,
                busy: Arc::new(AtomicUsize::new(0)),
            },
        );
        inbox
    }

    pub fn control(&self, agent: &AgentId, msg: Control) -> bool {
        let agents = self.agents.read();
        let sent = match agents.get(agent).and_then(|s| s.control.as_ref()) {
            Some(tx) => tx.send(msg).is_ok(),
            None => false,
        };
        if sent && let Some(clk) = &self.sim_clock {
            clk.mark_agent_ready(agent);
        }
        sent
    }

    pub fn local_agents(&self) -> Vec<AgentId> {
        let mut v: Vec<_> = self.agents.read().keys().cloned().collect();
        v.sort();
        v
    }

    pub fn reports(&self) -> Vec<crate::tools::Report> {
        self.tools.sink().reports()
    }

    pub(crate) fn set_outcome(&self, o: RootOutcome) {
        self.outcomes.lock().insert(o.task.clone(), o);
    }

    pub(crate) fn record_recovery(&self, info: RecoveryInfo) {
        self.recovery.lock().push(info);
    }

    /// True when no message is queued or in flight and no local agent has pending work.
    pub fn is_quiescent(&self) -> bool {
        if self.outbound_pending.load(Ordering::SeqCst) != 0
            || self.pending_spawns.load(Ordering::SeqCst) != 0
        {
            return false;
        }
        self.agents
            .read()
            .values()
            .all(|s| s.inbox.depth() == 0 && s.busy.load(Ordering::SeqCst) == 0)
    }

    pub fn peers_ready(&self) -> bool {
        let welcomed = self.welcomed.lock();
        self.admission.peers.iter().all(|p| welcomed.contains(p))
    }

    /// Inference budget consumed: backend decision calls + events ingested.
    pub fn budget_used(&self) -> u64 {
        self.metrics.get(Counter::BackendCalls) + self.metrics.get(Counter::EventsIngested)
    }

    pub fn budget_exhausted(&self) -> bool {
        self.budget.is_some_and(|b| self.budget_used() >= b)
    }

    /// Records a fatal backend failure (first reason wins; counted once). Agents stop
    /// deciding and ingesting; the driver fails the run with this reason.
    pub fn note_backend_error(&self, e: &swarm_model::ModelError) -> bool {
        if !e.is_fatal() {
            return false;
        }
        let mut lost = self.backend_lost.lock();
        if lost.is_none() {
            error!(node = %self.name, error = %e, "backend lost; agents stop using it");
            *lost = Some(e.to_string());
            self.metrics.incr(Counter::BackendConnectionLost);
        }
        true
    }

    /// The fatal backend failure, if any.
    pub fn backend_lost(&self) -> Option<String> {
        self.backend_lost.lock().clone()
    }

    pub fn status(&self) -> NodeStatus {
        NodeStatus {
            node: self.id,
            name: self.name.clone(),
            agents: self.local_agents(),
            shards: self.shards.ids(),
            peers_ready: self.peers_ready(),
            peer_errors: self
                .peer_errors
                .lock()
                .iter()
                .map(|(p, e)| format!("{}: {e}", p.short()))
                .collect(),
            quiescent: self.is_quiescent(),
            outcomes: self.outcomes.lock().values().cloned().collect(),
            reports: self.tools.sink().reports().len(),
            duplicate_reports: self.tools.sink().duplicate_records(),
            budget_exhausted: self.budget_exhausted(),
            comm_policy: self.comm_policy,
            incarnation: self.incarnation,
            control_events: self.events.control_seq(),
            recovery: self.recovery.lock().clone(),
            metrics: self.metrics.report(),
        }
    }

    // ---------------------------------------------------------------- shards

    /// Installs the scenario's shards owned by `hosted` agents, then re-applies document
    /// updates persisted in the data dir (so a restarted node sees the same documents).
    pub fn install_shards(
        &self,
        scenario: &Scenario,
        hosted: &HashSet<String>,
    ) -> std::io::Result<()> {
        self.hosted_count.store(hosted.len(), Ordering::Relaxed);
        for s in scenario.shards.iter().filter(|s| hosted.contains(&s.owner)) {
            let documents = s
                .documents
                .iter()
                .map(|d| {
                    let hash = self
                        .artifacts
                        .put(&d.media_type, d.text.as_bytes().to_vec());
                    let doc = Document {
                        id: d.id.clone(),
                        hash,
                        media_type: d.media_type.clone(),
                        text: d.text.as_str().into(),
                    };
                    (d.id.clone(), doc)
                })
                .collect();
            self.shards.insert(Shard {
                id: s.id.clone(),
                owner: AgentId::new(&s.owner),
                topics: s.topics.clone(),
                revision: 0,
                latency_ms: s.latency_ms,
                documents,
            });
        }
        if let Some(dir) = &self.data_dir {
            let (log, updates) =
                FrameLog::open::<ShardUpdate>(&dir.join("shards.log"), self.durability)?;
            let (completions, done) =
                FrameLog::open::<u64>(&dir.join(SHARD_ACKS_FILE), self.durability)?;
            let done: HashSet<u64> = done.into_iter().collect();
            let mut outbox = self.updates.lock();
            for (update, u) in updates.into_iter().enumerate() {
                let update = update as u64;
                outbox.next = update + 1;
                let applied = self.shards.update_document(
                    &self.artifacts,
                    &u.shard,
                    &u.doc,
                    &u.media_type,
                    &u.text,
                );
                // An update whose owner never durably recorded it (the node crashed between
                // the append and that record) is redelivered when the owner registers.
                if let (Some(old), Some(shard)) = (applied, self.shards.get(&u.shard))
                    && !done.contains(&update)
                {
                    outbox.pending.insert(
                        update,
                        PendingUpdate {
                            owner: shard.owner,
                            shard: u.shard,
                            doc: u.doc,
                            old,
                        },
                    );
                }
            }
            outbox.completions = Some(completions);
            *self.shard_log.lock() = Some(log);
        }
        Ok(())
    }

    /// Replaces a document in a local shard (durably) and notifies the owning agent.
    pub fn update_document(&self, shard: &str, doc: &str, text: &str) -> Result<(), String> {
        self.update_document_until(shard, doc, text, UpdateStage::Notified)
    }

    /// [`Node::update_document`] carried only up to `stage`. The update's identity is its
    /// position in `shards.log`; its owner-invalidation obligation stays pending (and is
    /// redelivered after a restart) until the owner durably records it. Stages before
    /// `Notified` exist for crash tests: crash the node right after and restart it.
    pub fn update_document_until(
        &self,
        shard: &str,
        doc: &str,
        text: &str,
        stage: UpdateStage,
    ) -> Result<(), String> {
        // A larger document could never be served by `FetchArtifact`.
        if text.len() as u64 > self.limits.max_artifact_bytes {
            return Err(format!(
                "document too large: {} > {}",
                text.len(),
                self.limits.max_artifact_bytes
            ));
        }
        let s = self
            .shards
            .get(shard)
            .ok_or_else(|| format!("unknown shard {shard}"))?;
        let media = s
            .documents
            .get(doc)
            .map(|d| d.media_type.clone())
            .unwrap_or_else(|| "text/plain".into());
        // One lock over append + apply: identities, log order and in-memory order agree.
        let mut outbox = self.updates.lock();
        let update = outbox.next;
        if let Some(log) = self.shard_log.lock().as_mut() {
            log.append(&ShardUpdate {
                shard: shard.into(),
                doc: doc.into(),
                media_type: media.clone(),
                text: text.into(),
            })
            .map_err(|e| e.to_string())?;
        }
        outbox.next += 1;
        if stage == UpdateStage::Logged {
            return Ok(());
        }
        let old = self
            .shards
            .update_document(&self.artifacts, shard, doc, &media, text)
            .ok_or("shard vanished")?;
        let pending = PendingUpdate {
            owner: s.owner.clone(),
            shard: shard.to_owned(),
            doc: doc.to_owned(),
            old,
        };
        outbox.pending.insert(update, pending.clone());
        drop(outbox);
        if stage == UpdateStage::Applied {
            return Ok(());
        }
        self.events.emit(RuntimeEvent::DocumentUpdated {
            agent: s.owner.clone(),
            shard: shard.to_owned(),
            doc: doc.to_owned(),
        });
        self.notify_update(update, &pending);
        Ok(())
    }

    fn notify_update(&self, update: u64, p: &PendingUpdate) -> bool {
        self.control(
            &p.owner,
            Control::DocumentUpdated {
                shard: p.shard.clone(),
                doc: p.doc.clone(),
                old: p.old,
                update,
            },
        )
    }

    /// Hands every pending update owned by `agent` to it again, in identity order (on
    /// registration, i.e. after a restart recovered the agent's own log first).
    fn redeliver_updates(&self, agent: &AgentId) {
        let due: Vec<(u64, PendingUpdate)> = self
            .updates
            .lock()
            .pending
            .iter()
            .filter(|(_, p)| &p.owner == agent)
            .map(|(u, p)| (*u, p.clone()))
            .collect();
        for (update, p) in due {
            if self.notify_update(update, &p) {
                self.metrics.incr(Counter::DocUpdatesRedelivered);
            }
        }
    }

    /// The owner has durably recorded update `update` (or found it already recorded): the
    /// obligation is complete and is no longer redelivered. Idempotent.
    pub(crate) fn complete_document_update(&self, update: u64) {
        let mut outbox = self.updates.lock();
        if outbox.hold || outbox.pending.remove(&update).is_none() {
            return;
        }
        if let Some(log) = outbox.completions.as_mut()
            && let Err(e) = log.append(&update)
        {
            // Not recorded: the update is redelivered after a restart and applied once.
            error!(update, error = %e, "document update completion write failed");
        }
    }

    /// Fault injection for crash tests: while held, completed obligations are not
    /// recorded, as if the node crashed after the owner's durable record of an update but
    /// before the completion record.
    pub fn hold_update_completions(&self, hold: bool) {
        self.updates.lock().hold = hold;
    }

    /// Identities of document updates whose owner has not durably recorded them yet.
    pub fn pending_document_updates(&self) -> Vec<u64> {
        self.updates.lock().pending.keys().copied().collect()
    }

    // ---------------------------------------------------------------- lifecycle

    /// Resolves when a controller asked this node to shut down.
    pub async fn shutdown_requested(&self) {
        self.shutdown_requested.notified().await
    }

    /// Graceful stop: agents drain their loop and write a final checkpoint.
    pub async fn stop(&self) {
        for a in self.local_agents() {
            self.control(&a, Control::Shutdown);
        }
        if let Some(clk) = &self.sim_clock {
            clk.close();
        }
        let handles: Vec<_> = std::mem::take(&mut *self.agent_tasks.lock());
        for h in handles {
            h.await.ok();
        }
        self.lifetime.cancel();
        self.events.close();
        let writer = self.trace_writer.lock().take();
        if let Some(w) = writer {
            w.await.ok();
        }
    }

    /// Simulated crash: agent tasks are aborted mid-flight with no final checkpoint.
    pub fn crash(&self) {
        if let Some(clk) = &self.sim_clock {
            clk.close();
        }
        for h in self.agent_tasks.lock().drain(..) {
            h.abort();
        }
        self.lifetime.cancel();
        self.events.close();
    }

    // ---------------------------------------------------------------- service side

    async fn service_loop(node: std::sync::Weak<Self>, mut rx: mpsc::Receiver<SwarmMessage>) {
        while let Some(msg) = rx.recv().await {
            let Some(node) = node.upgrade() else { break };
            if node.lifetime.is_cancelled() {
                break;
            }
            node.handle(msg, Origin::Local).await;
        }
    }

    fn control_allowed(&self, origin: Origin) -> bool {
        match origin {
            Origin::Local => true,
            Origin::Remote(id) => self.admission.controllers.contains(&id),
        }
    }

    /// Dispatches one request (shared by the local and the remote/Iroh paths).
    pub async fn handle(self: &Arc<Self>, msg: SwarmMessage, origin: Origin) {
        match msg {
            SwarmMessage::Deliver(WithChannels { inner, tx, .. }) => {
                let status = self.deliver(inner.envelope, origin);
                tx.send(status).await.ok();
            }
            SwarmMessage::Hello(WithChannels { inner, tx, .. }) => {
                let reply = self.hello(inner, origin);
                tx.send(reply).await.ok();
            }
            SwarmMessage::FetchArtifact(WithChannels { inner, tx, .. }) => {
                let node = self.clone();
                tokio::spawn(async move { node.serve_fetch(inner, tx).await });
            }
            SwarmMessage::Control(WithChannels { inner, tx, .. }) => {
                let reply = if self.control_allowed(origin) {
                    self.control_request(inner)
                } else {
                    self.metrics.incr(Counter::RejectedNotAdmitted);
                    ControlReply::Rejected(RejectReason::NotAdmitted)
                };
                tx.send(reply).await.ok();
            }
            SwarmMessage::Subscribe(WithChannels { inner, tx, .. }) => {
                if !self.control_allowed(origin) {
                    self.metrics.incr(Counter::RejectedNotAdmitted);
                    return;
                }
                self.fault_clock.get_or_init(Instant::now);
                if let Some(clk) = &self.sim_clock {
                    clk.init_fault_clock();
                }
                // Resume within this incarnation; a subscriber from an earlier incarnation
                // (node restarted) gets every event of the current one.
                let from = inner.resume.map(|r| {
                    if r.incarnation == self.incarnation {
                        r.next
                    } else {
                        0
                    }
                });
                let (next, backlog, mut rx) = self.events.subscribe_control(from);
                let incarnation = self.incarnation;
                let lifetime = self.lifetime.clone();
                tokio::spawn(async move {
                    if tx
                        .send(ControlEvent::Subscribed { incarnation, next })
                        .await
                        .is_err()
                    {
                        return;
                    }
                    for ce in backlog {
                        if tx.send(ce).await.is_err() {
                            return;
                        }
                    }
                    loop {
                        let ev = tokio::select! {
                            _ = lifetime.cancelled() => return,
                            ev = rx.recv() => match ev { Some(ev) => ev, None => return },
                        };
                        if let Some(ce) = ev.event.control_event()
                            && tx.send(ce).await.is_err()
                        {
                            return;
                        }
                    }
                });
            }
        }
    }

    fn control_request(&self, req: ControlRequest) -> ControlReply {
        let result = match req {
            ControlRequest::Assign { agent, task } => {
                if self.control(&agent, Control::Assign(task)) {
                    Ok(())
                } else {
                    Err(format!("agent {agent} not hosted here"))
                }
            }
            ControlRequest::UpdateTask { agent, task } => {
                if self.control(&agent, Control::UpdateTask(task)) {
                    Ok(())
                } else {
                    Err(format!("agent {agent} not hosted here"))
                }
            }
            ControlRequest::UpdateDocument { shard, doc, text } => {
                self.update_document(&shard, &doc, &text)
            }
            ControlRequest::CancelTask {
                agent,
                task,
                reason,
            } => {
                if self.control(&agent, Control::CancelTask { task, reason }) {
                    Ok(())
                } else {
                    Err(format!("agent {agent} not hosted here"))
                }
            }
            ControlRequest::Status => return ControlReply::Status(Box::new(self.status())),
            ControlRequest::Shutdown => {
                self.shutdown_requested.notify_one();
                Ok(())
            }
        };
        match result {
            Ok(()) => ControlReply::Ok,
            Err(e) => ControlReply::Error(e),
        }
    }

    fn reject(&self, reason: RejectReason) -> DeliveryStatus {
        self.metrics.incr(Counter::Rejected);
        let c = match &reason {
            RejectReason::ProtocolVersion { .. } => Some(Counter::RejectedProtocolVersion),
            RejectReason::TooLarge { .. } => Some(Counter::RejectedTooLarge),
            RejectReason::UnboundSender => Some(Counter::RejectedUnbound),
            RejectReason::NotAdmitted => Some(Counter::RejectedNotAdmitted),
            RejectReason::LatentDisabled | RejectReason::LatentRevisionMismatch { .. } => {
                Some(Counter::RejectedLatent)
            }
            RejectReason::ModelRevisionMismatch => Some(Counter::RejectedRevision),
            RejectReason::Expired => Some(Counter::Expired),
            _ => None,
        };
        if let Some(c) = c {
            self.metrics.incr(c);
        }
        DeliveryStatus::Rejected(reason)
    }

    /// Validates and admits one envelope into the recipient's inbox.
    pub fn deliver(&self, envelope: Arc<Envelope>, origin: Origin) -> DeliveryStatus {
        if let Origin::Remote(peer) = origin
            && !self.admission.peers.contains(&peer)
        {
            return self.reject(RejectReason::NotAdmitted);
        }
        let size = match self.limits.check_envelope(&envelope, &self.latent) {
            Ok(size) => size,
            Err(r) => return self.reject(r),
        };
        let claimed = &envelope.sender;
        let bound = self.directory.node_of(&claimed.agent);
        let sender_ok = match origin {
            Origin::Local => claimed.node == self.id && bound == Some(self.id),
            Origin::Remote(peer) => claimed.node == peer && bound == Some(peer),
        };
        if !sender_ok {
            return self.reject(RejectReason::UnboundSender);
        }
        if envelope.expires_at_ms.is_some_and(|t| t < self.now_ms()) {
            return self.reject(RejectReason::Expired);
        }
        if self.is_retired(&envelope.recipient) {
            return self.reject(RejectReason::Retired);
        }
        let inbox = match self.agents.read().get(&envelope.recipient) {
            Some(slot) => slot.inbox.clone(),
            // Bound here but still recovering: ask the sender to retry.
            None if self.directory.node_of(&envelope.recipient) == Some(self.id) => {
                self.metrics.incr(Counter::Overloaded);
                return DeliveryStatus::Overloaded {
                    retry_after_ms: 100,
                };
            }
            None => return self.reject(RejectReason::UnknownRecipient),
        };
        let sender = self.directory.actor_of(&claimed.agent);
        let recipient = self.directory.actor_of(&envelope.recipient);
        let protocol = match (sender, recipient) {
            (Some(sender), Some(recipient)) => {
                crate::protocol::check_actor_protocol(sender, recipient, &envelope)
            }
            _ => Err("actor descriptor missing"),
        };
        if let Err(reason) = protocol {
            self.events
                .emit(crate::events::RuntimeEvent::ProtocolCheck {
                    agent: envelope.recipient.clone(),
                    peer: claimed.agent.clone(),
                    task: envelope.task.clone(),
                    kind: envelope.body.kind(),
                    msg: envelope.id.short(),
                    direction: crate::events::ProtocolDirection::Receive,
                    valid: false,
                    reason: Some(reason.into()),
                });
            return self.reject(RejectReason::Invalid(reason.into()));
        }
        let recipient = envelope.recipient.clone();
        let (status, admission) = inbox.offer(envelope, size);
        if admission.coalesced {
            self.metrics.incr(Counter::Coalesced);
        }
        match &status {
            DeliveryStatus::Accepted => {
                self.metrics.incr(Counter::Delivered);
                if let Some(clk) = &self.sim_clock {
                    clk.mark_agent_ready(&recipient);
                }
            }
            DeliveryStatus::Duplicate => self.metrics.incr(Counter::Duplicates),
            DeliveryStatus::Overloaded { .. } => self.metrics.incr(Counter::Overloaded),
            DeliveryStatus::Rejected(_) => {}
        }
        status
    }

    fn check_hello(&self, hello: &Hello) -> Result<(), RejectReason> {
        if hello.protocol_version != PROTOCOL_VERSION {
            self.metrics.incr(Counter::RejectedProtocolVersion);
            return Err(RejectReason::ProtocolVersion {
                ours: PROTOCOL_VERSION,
                theirs: hello.protocol_version,
            });
        }
        if hello.backend != self.backend_summary() {
            self.metrics.incr(Counter::RejectedRevision);
            return Err(RejectReason::ModelRevisionMismatch);
        }
        Ok(())
    }

    fn hello(&self, hello: Hello, origin: Origin) -> HelloReply {
        if let Origin::Remote(peer) = origin {
            if !self.admission.peers.contains(&peer) {
                self.metrics.incr(Counter::RejectedNotAdmitted);
                return HelloReply::Rejected(RejectReason::NotAdmitted);
            }
            if peer != hello.node {
                self.metrics.incr(Counter::RejectedUnbound);
                return HelloReply::Rejected(RejectReason::UnboundSender);
            }
        }
        if let Err(r) = self.check_hello(&hello) {
            return HelloReply::Rejected(r);
        }
        if let Origin::Remote(peer) = origin {
            self.directory.update_from_peer(peer, &hello.agents);
        }
        HelloReply::Welcome(self.hello_message())
    }

    pub fn hello_message(&self) -> Hello {
        // Retired agents stay advertised (unavailable) so peers stop routing to them.
        let mut local: Vec<AgentId> = self.local_agents();
        local.extend(self.retired.read().iter().cloned());
        local.sort();
        local.dedup();
        Hello {
            protocol_version: PROTOCOL_VERSION,
            node: self.id,
            backend: self.backend_summary(),
            agents: local.iter().filter_map(|a| self.directory.get(a)).collect(),
        }
    }

    /// The acknowledgement round trip to `node`, measured by this node's agents from
    /// transport acceptance of a message to the peer agent's `Ack` (the network path and
    /// both runtimes are shared by the agents of a node); for a node not measured yet, that
    /// of the slowest node measured (agents' acks wait in the same outbound queues and
    /// inboxes everywhere). Node-level RPCs such as Hello do not count: they skip those
    /// queues. A first request judged too early is re-sent, and its late `Ack` still
    /// measures the true round trip (see `Agent::late_acks`).
    ///
    /// While no agent of this node has been acknowledged by anyone, twice the time the
    /// transport took to hand this node's messages to `node` over (queue, interventions,
    /// delivery) stands in for the round trip: an `Ack` makes the same trip back.
    pub(crate) fn round_trip(&self, node: &NodeId) -> Option<RttEstimate> {
        let round_trips = self.round_trips.lock();
        round_trips
            .get(node)
            .copied()
            .or_else(|| {
                round_trips
                    .values()
                    .copied()
                    .max_by_key(|e| e.srtt + e.rttvar * 4)
            })
            .or_else(|| {
                self.handovers.lock().get(node).map(|h| RttEstimate {
                    srtt: h.srtt * 2,
                    rttvar: h.rttvar * 2,
                })
            })
    }

    /// Withdraws a message the transport still holds (queued, or retried while its
    /// recipient is unreachable): it is not delivered, and its sender gets
    /// `Rejected(Expired)` (its validity ended before delivery). A message already handed
    /// over is delivered as usual.
    pub(crate) fn withdraw(&self, msg: MessageId) {
        if let Some(state) = self.outgoing_state.lock().get_mut(&msg) {
            state.withdrawn = true;
            self.withdrawals.notify_waiters();
            if let Some(clk) = &self.sim_clock {
                clk.wake_withdrawn_timers(msg);
            }
        }
    }

    fn is_withdrawn(&self, msg: &MessageId) -> bool {
        self.outgoing_state
            .lock()
            .get(msg)
            .is_some_and(|state| state.withdrawn)
    }

    fn finish_outgoing(&self, msg: &MessageId) {
        let mut outgoing = self.outgoing_state.lock();
        let state = outgoing.get_mut(msg).expect("outgoing envelope registered");
        state.copies -= 1;
        if state.copies == 0 {
            outgoing.remove(msg);
        }
    }

    /// When the latest Hello to `node` whose reply this node applied went out: the peer
    /// composed the descriptors (loads) it now has in the directory after that.
    pub(crate) fn hello_sent(&self, node: &NodeId) -> Option<RuntimeInstant> {
        self.hello_sent.lock().get(node).copied()
    }

    /// Adds an acknowledgement round-trip sample for `node` (see [`Node::round_trip`]).
    pub(crate) fn sample_round_trip(&self, node: NodeId, r: Duration) {
        let mut round_trips = self.round_trips.lock();
        let estimate = RttEstimate::sample(round_trips.get(&node).copied(), r);
        round_trips.insert(node, estimate);
    }

    /// Adds a reply-time sample (a request's `Ack` to its `EvidenceResponse`/`Result`) for
    /// requests of `kind` (see [`Node::pooled_reply_time`]).
    pub(crate) fn sample_reply_time(&self, kind: BodyKind, r: Duration) {
        let mut times = self.reply_times.lock();
        let estimate = RttEstimate::sample(times.get(&kind).copied(), r);
        times.insert(kind, estimate);
    }

    /// Reply time of requests of `kind`, pooled over every peer this node's agents heard
    /// back from: the guess for a peer that has not replied yet while messages are being
    /// lost (see [`Node::losing_messages`]).
    pub(crate) fn pooled_reply_time(&self, kind: BodyKind) -> Option<RttEstimate> {
        self.reply_times.lock().get(&kind).copied()
    }

    /// The pooled reply times of every kind of request (see
    /// [`Node::pooled_reply_time`]).
    pub(crate) fn pooled_reply_times(&self) -> impl Iterator<Item = RttEstimate> {
        self.reply_times
            .lock()
            .values()
            .copied()
            .collect::<Vec<_>>()
            .into_iter()
    }

    /// An agent of this node detected a lost message: a reply to one of its requests, or
    /// a request or correction its peer never acknowledged.
    pub(crate) fn note_loss(&self) {
        *self.last_loss.lock() = Some(self.now_instant());
    }

    /// A request whose peer shows no activity for this long times out: the caller's choice, or
    /// the agent-count default ([`request_timeout_for`]).
    pub fn request_timeout(&self) -> Duration {
        self.request_timeout_spec
            .unwrap_or_else(|| request_timeout_for(self.hosted_count.load(Ordering::Relaxed)))
    }

    /// An agent of this node detected a lost message within the last request timeout.
    pub(crate) fn losing_messages(&self) -> bool {
        let now = self.now_instant();
        self.last_loss
            .lock()
            .is_some_and(|at| now.saturating_duration_since(at) < self.request_timeout())
    }

    /// Sends Hello to `peer` and applies its reply (descriptors, availability).
    pub async fn hello_peer(&self, peer: NodeId) -> Result<(), String> {
        let result = self.try_hello(peer).await;
        let mut errors = self.peer_errors.lock();
        match &result {
            Ok(()) => {
                errors.remove(&peer);
            }
            Err(e) => {
                let first = errors.get(&peer) != Some(e);
                if first && e.contains("protocol version mismatch") {
                    self.metrics.incr(Counter::RejectedProtocolVersion);
                    warn!(peer = %peer.short(), error = %e, "peer speaks another wire protocol version");
                }
                errors.insert(peer, e.clone());
            }
        }
        result
    }

    async fn try_hello(&self, peer: NodeId) -> Result<(), String> {
        let client = self.route(&peer).ok_or("no route to peer")?;
        let sent = self.now_instant();
        let reply = tokio::time::timeout(self.delivery_timeout, client.rpc(self.hello_message()))
            .await
            .map_err(|_| "hello timed out".to_string())
            .and_then(|r| r.map_err(|e| describe_rpc_error(&e)));
        match reply {
            Ok(HelloReply::Welcome(h)) => {
                if h.node != peer {
                    return Err("peer answered with a different node id".into());
                }
                self.check_hello(&h).map_err(|r| r.to_string())?;
                self.directory.update_from_peer(peer, &h.agents);
                let mut hello_sent = self.hello_sent.lock();
                let latest = hello_sent.entry(peer).or_insert(sent);
                *latest = (*latest).max(sent);
                self.welcomed.lock().insert(peer);
                Ok(())
            }
            Ok(HelloReply::Rejected(r)) => Err(format!("rejected: {r}")),
            Err(e) => {
                self.directory.set_node_available(peer, false);
                Err(e)
            }
        }
    }

    /// Periodically refreshes peer descriptors (load, availability) via Hello.
    pub fn spawn_hello_loop(self: &Arc<Self>, interval: Duration) {
        let node = Arc::downgrade(self);
        let lifetime = self.lifetime.clone();
        let peers: Vec<NodeId> = self.admission.peers.iter().copied().collect();
        tokio::spawn(async move {
            loop {
                {
                    let Some(n) = node.upgrade() else { return };
                    for p in &peers {
                        if let Err(e) = n.hello_peer(*p).await {
                            debug!(peer = %p.short(), error = %e, "hello failed");
                        }
                    }
                }
                tokio::select! {
                    _ = lifetime.cancelled() => return,
                    _ = tokio::time::sleep(interval) => {}
                }
            }
        });
    }

    async fn serve_fetch(
        &self,
        req: FetchArtifact,
        tx: irpc::channel::mpsc::Sender<ArtifactChunk>,
    ) {
        let Some(art) = self.artifacts.get(&req.hash) else {
            tx.send(ArtifactChunk::Error(FetchError::NotFound))
                .await
                .ok();
            return;
        };
        let size = art.bytes.len() as u64;
        let limit = self.limits.max_artifact_bytes.min(req.max_bytes);
        if size > limit {
            tx.send(ArtifactChunk::Error(FetchError::TooLarge { size, limit }))
                .await
                .ok();
            return;
        }
        if tx
            .send(ArtifactChunk::Start {
                size,
                media_type: art.media_type.clone(),
            })
            .await
            .is_err()
        {
            return;
        }
        for chunk in art.bytes.chunks(self.limits.max_chunk_bytes.max(1)) {
            if tx.send(ArtifactChunk::Data(chunk.to_vec())).await.is_err() {
                return;
            }
        }
        tx.send(ArtifactChunk::End).await.ok();
    }

    // ---------------------------------------------------------------- client side

    /// Fetches artifact bytes for `reference` from its holder node, bounded and verified.
    pub async fn fetch_artifact(
        &self,
        requester: &AgentId,
        reference: &EvidenceRef,
    ) -> Result<Vec<u8>, String> {
        let started = Instant::now();
        let client = self
            .route(&reference.source.holder)
            .ok_or_else(|| format!("no route to holder {:?}", reference.source.holder))?;
        let limit = self.limits.max_artifact_bytes;
        if reference.size > limit {
            return Err(format!("artifact too large: {} > {limit}", reference.size));
        }
        let fetch = async {
            let mut rx = crate::wire::server_streaming(
                &client,
                FetchArtifact {
                    requester: requester.clone(),
                    hash: reference.hash,
                    max_bytes: limit,
                },
                16,
                self.limits.max_chunk_frame(),
            )
            .await
            .map_err(|e| e.to_string())?;
            let mut buf: Vec<u8> = Vec::new();
            let mut expected = None;
            loop {
                match rx.recv().await.map_err(|e| e.to_string())? {
                    Some(ArtifactChunk::Start { size, .. }) => {
                        if size != reference.size || size > limit {
                            return Err(format!("unexpected artifact size {size}"));
                        }
                        buf.reserve_exact(size as usize);
                        expected = Some(size);
                    }
                    Some(ArtifactChunk::Data(d)) => {
                        let Some(size) = expected else {
                            return Err("data before start".into());
                        };
                        if d.len() > self.limits.max_chunk_bytes
                            || (buf.len() + d.len()) as u64 > size
                        {
                            return Err("artifact chunk exceeds bounds".into());
                        }
                        buf.extend_from_slice(&d);
                    }
                    Some(ArtifactChunk::End) => break,
                    Some(ArtifactChunk::Error(e)) => return Err(e.to_string()),
                    None => return Err("artifact stream closed early".into()),
                }
            }
            if Some(buf.len() as u64) != expected {
                return Err("artifact truncated".into());
            }
            Ok(buf)
        };
        let buf = tokio::time::timeout(self.delivery_timeout * 2, fetch)
            .await
            .map_err(|_| "artifact fetch timed out".to_string())??;
        self.metrics.record(Hist::FetchUs, started.elapsed());
        self.metrics.add(Counter::ArtifactBytes, buf.len() as u64);
        Ok(buf)
    }

    /// Queues an envelope for delivery. Returns it back if the per-recipient outbound queue is
    /// full (the caller keeps it and retries; nothing is dropped).
    pub fn enqueue(self: &Arc<Self>, envelope: Arc<Envelope>) -> Result<(), Arc<Envelope>> {
        let recipient = envelope.recipient.clone();
        let mut outbound = self.outbound.lock();
        let tx = outbound
            .entry(recipient.clone())
            .or_insert_with(|| {
                let (tx, rx) = mpsc::channel(self.outbound_capacity.max(1));
                tokio::spawn(Self::outbound_worker(
                    Arc::downgrade(self),
                    recipient.clone(),
                    rx,
                ));
                tx
            })
            .clone();
        drop(outbound);
        self.outgoing_state
            .lock()
            .entry(envelope.id)
            .or_default()
            .copies += 1;
        self.outbound_pending.fetch_add(1, Ordering::SeqCst);
        let guard = self.sim_clock.as_ref().map(|c| c.start_outbound(recipient));
        match tx.try_send(Outgoing {
            envelope,
            shuffled: false,
            queued: self.now_instant(),
            guard,
        }) {
            Ok(()) => Ok(()),
            Err(e) => {
                self.outbound_pending.fetch_sub(1, Ordering::SeqCst);
                let out = match e {
                    mpsc::error::TrySendError::Full(o) | mpsc::error::TrySendError::Closed(o) => o,
                };
                self.finish_outgoing(&out.envelope.id);
                Err(out.envelope)
            }
        }
    }

    async fn outbound_worker(
        node: std::sync::Weak<Self>,
        recipient: AgentId,
        mut rx: mpsc::Receiver<Outgoing>,
    ) {
        let mut pending: std::collections::VecDeque<Outgoing> = Default::default();
        loop {
            let out = match pending.pop_front() {
                Some(o) => o,
                None => match rx.recv().await {
                    Some(mut o) => {
                        if let Some(g) = o.guard.as_mut() {
                            g.mark_in_worker();
                        }
                        o
                    }
                    None => return,
                },
            };
            let Some(node) = node.upgrade() else { return };
            let lifetime = node.lifetime.clone();
            // Ablation: collect a window and reorder matching messages.
            if !out.shuffled
                && let Some((window, kinds)) = node.interventions.shuffle_window(&out.envelope)
            {
                let kinds = kinds.to_vec();
                let mut batch = vec![out];
                if let Some(clk) = &node.sim_clock {
                    let sleep =
                        clk.sleep_outbound(&recipient, window, None, OutboundSleepMode::Shuffle);
                    tokio::pin!(sleep);
                    loop {
                        tokio::select! {
                            biased;
                            next = rx.recv() => match next {
                                Some(mut o) => {
                                    if let Some(g) = o.guard.as_mut() {
                                        g.mark_in_worker();
                                    }
                                    batch.push(o);
                                }
                                None => break,
                            },
                            _ = &mut sleep => break,
                        }
                    }
                } else {
                    let deadline = tokio::time::Instant::now() + window;
                    while let Ok(Some(o)) = tokio::time::timeout_at(deadline, rx.recv()).await {
                        batch.push(o);
                    }
                }
                let matching: Vec<bool> = batch
                    .iter()
                    .map(|o| kinds.contains(&o.envelope.body.kind()))
                    .collect();
                let first = batch[0].envelope.id;
                let (batch, moved) = node.interventions.shuffle(batch, &matching, &first);
                if moved > 0 {
                    node.metrics
                        .add(Counter::InterventionReordered, moved as u64);
                    node.emit_intervention("shuffle", &batch[0].envelope);
                }
                pending.extend(batch.into_iter().map(|mut o| {
                    o.shuffled = true;
                    o
                }));
                continue;
            }
            let status = if node.is_withdrawn(&out.envelope.id) {
                DeliveryStatus::Rejected(RejectReason::Expired)
            } else if node.interventions.should_drop(&out.envelope) {
                // Ablation: lost in the network; the sender believes it was delivered.
                node.metrics.incr(Counter::InterventionDropped);
                node.emit_intervention("drop", &out.envelope);
                DeliveryStatus::Accepted
            } else {
                if let Some(d) = node.interventions.delay(&out.envelope) {
                    node.metrics.incr(Counter::InterventionDelayed);
                    node.emit_intervention("delay", &out.envelope);
                    tokio::select! {
                        _ = lifetime.cancelled() => return,
                        _ = node.outgoing_wait(&out.envelope, d) => {}
                    }
                }
                tokio::select! {
                    _ = lifetime.cancelled() => return,
                    s = node.deliver_with_retry(&recipient, &out) => s,
                }
            };
            node.finish_outgoing(&out.envelope.id);
            node.outbound_pending.fetch_sub(1, Ordering::SeqCst);
            if status == DeliveryStatus::Accepted
                && let Some(dest) = node.directory.node_of(&recipient)
            {
                let mut handovers = node.handovers.lock();
                let elapsed = node.now_instant().saturating_duration_since(out.queued);
                let estimate = RttEstimate::sample(handovers.get(&dest).copied(), elapsed);
                handovers.insert(dest, estimate);
            }
            node.report_delivery(&out.envelope, status);
        }
    }

    fn emit_intervention(&self, action: &str, env: &Envelope) {
        self.events.emit(RuntimeEvent::Intervention {
            action: action.into(),
            from: env.sender.agent.clone(),
            to: env.recipient.clone(),
            kind: env.body.kind(),
            msg: env.id.short(),
        });
    }

    async fn deliver_with_retry(&self, recipient: &AgentId, out: &Outgoing) -> DeliveryStatus {
        let started = Instant::now();
        let mut backoff = Duration::from_millis(10);
        let max_backoff = Duration::from_secs(1);
        // What these attempts marked unavailable. A message leaving undelivered (expired,
        // or withdrawn by its sender) stops probing the peer, so its marks are lifted: a
        // stale one would keep every agent from asking that peer again, and nothing else
        // would ever clear it.
        let mut marked_agent: Option<AgentId> = None;
        let mut marked_node: Option<NodeId> = None;
        loop {
            let expired = out
                .envelope
                .expires_at_ms
                .is_some_and(|t| t < self.now_ms());
            if expired || self.is_withdrawn(&out.envelope.id) {
                if expired {
                    self.metrics.incr(Counter::Expired);
                }
                if let Some(agent) = &marked_agent {
                    self.directory.set_agent_available(agent, true);
                }
                if let Some(node) = marked_node {
                    self.directory.set_node_available(node, true);
                }
                return DeliveryStatus::Rejected(RejectReason::Expired);
            }
            // Ablation: a partitioned agent's link behaves like a failing transport.
            let elapsed = self.fault_elapsed_ms();
            if let Some(down) = self.interventions.peer_down(&out.envelope, elapsed) {
                self.metrics.incr(Counter::InterventionPeerDown);
                self.metrics.incr(Counter::Retries);
                self.directory.set_agent_available(down, false);
                marked_agent = Some(down.clone());
                self.emit_intervention("peer-down", &out.envelope);
                self.outgoing_wait(&out.envelope, backoff).await;
                backoff = (backoff * 2).min(max_backoff);
                continue;
            }
            let Some(node_id) = self.directory.node_of(recipient) else {
                return DeliveryStatus::Rejected(RejectReason::UnknownRecipient);
            };
            let Some(client) = self.route(&node_id) else {
                return DeliveryStatus::Rejected(RejectReason::UnknownRecipient);
            };
            let attempt = Instant::now();
            let result = if self.sim_clock.is_some() {
                tokio::time::timeout(
                    self.delivery_timeout,
                    client.rpc(Deliver {
                        envelope: out.envelope.clone(),
                    }),
                )
                .await
            } else {
                tokio::select! {
                    result = tokio::time::timeout(
                        self.delivery_timeout,
                        client.rpc(Deliver {
                            envelope: out.envelope.clone(),
                        }),
                    ) => result,
                    _ = self.wait_for_retirement(&out.envelope) => continue,
                }
            };
            match result {
                Ok(Ok(DeliveryStatus::Overloaded { retry_after_ms })) => {
                    self.metrics.incr(Counter::Retries);
                    let wait = backoff.max(Duration::from_millis(retry_after_ms as u64));
                    self.outgoing_wait(&out.envelope, wait).await;
                    backoff = (backoff * 2).min(max_backoff);
                }
                Ok(Ok(status)) => {
                    self.metrics.record(Hist::TransportUs, attempt.elapsed());
                    if !self.interventions.is_empty() {
                        // A partition window may have ended.
                        self.directory.set_agent_available(recipient, true);
                        self.directory
                            .set_agent_available(&out.envelope.sender.agent, true);
                    }
                    if node_id != self.id {
                        self.directory.set_node_available(node_id, true);
                    }
                    debug!(to = %recipient, ?status, total_ms = started.elapsed().as_millis() as u64, "delivered");
                    return status;
                }
                failure => {
                    // Transport error or timeout: keep the message, mark the peer
                    // unavailable, retry with backoff (receiver dedups if it did arrive).
                    self.metrics.incr(Counter::TransportErrors);
                    self.metrics.incr(Counter::Retries);
                    if node_id != self.id {
                        self.directory.set_node_available(node_id, false);
                        marked_node = Some(node_id);
                    }
                    let error = match failure {
                        Ok(Err(e)) => e.to_string(),
                        _ => "timeout".into(),
                    };
                    info!(to = %recipient, %error, "delivery failed; retrying");
                    self.outgoing_wait(&out.envelope, backoff).await;
                    backoff = (backoff * 2).min(max_backoff);
                }
            }
        }
    }

    /// Waits for this message's withdrawal or expiry, ignoring other withdrawals.
    async fn wait_for_retirement(&self, envelope: &Envelope) {
        loop {
            // Registered before the check, so a withdrawal right after it still wakes us.
            let withdrawal = self.withdrawals.notified();
            tokio::pin!(withdrawal);
            withdrawal.as_mut().enable();
            if self.is_withdrawn(&envelope.id) {
                return;
            }
            if let Some(expires) = envelope.expires_at_ms {
                let now = self.now_ms();
                if expires < now {
                    return;
                }
                // Admission considers an envelope valid throughout its expiry millisecond.
                let remaining = expires.saturating_sub(now).saturating_add(1);
                if let Some(clk) = &self.sim_clock {
                    tokio::select! {
                        biased;
                        _ = withdrawal => {}
                        _ = clk.sleep_outbound(
                            &envelope.recipient,
                            Duration::from_millis(remaining),
                            Some(envelope.id),
                            OutboundSleepMode::Fixed,
                        ) => {}
                    }
                } else {
                    tokio::select! {
                        _ = withdrawal => {}
                        _ = tokio::time::sleep(Duration::from_millis(remaining)) => {}
                    }
                }
            } else {
                withdrawal.await;
            }
        }
    }

    /// A retired message must not hold its recipient's queue through a delay or backoff.
    async fn outgoing_wait(&self, envelope: &Envelope, d: Duration) {
        if let Some(clk) = &self.sim_clock {
            let mut target_ms = self.now_ms().saturating_add(d.as_millis() as u64);
            if let Some(expires) = envelope.expires_at_ms {
                target_ms = target_ms.min(expires.saturating_add(1));
            }
            loop {
                let withdrawal = self.withdrawals.notified();
                tokio::pin!(withdrawal);
                withdrawal.as_mut().enable();
                if self.is_withdrawn(&envelope.id) {
                    return;
                }
                let now = self.now_ms();
                if now >= target_ms {
                    return;
                }
                let remaining = Duration::from_millis(target_ms.saturating_sub(now));
                tokio::select! {
                    biased;
                    _ = withdrawal => {}
                    _ = clk.sleep_outbound(
                        &envelope.recipient,
                        remaining,
                        Some(envelope.id),
                        OutboundSleepMode::Fixed,
                    ) => {}
                }
            }
        } else {
            tokio::select! {
                _ = tokio::time::sleep(d) => {}
                _ = self.wait_for_retirement(envelope) => {}
            }
        }
    }

    fn report_delivery(&self, envelope: &Envelope, status: DeliveryStatus) {
        if let DeliveryStatus::Rejected(reason) = &status {
            self.events.emit(RuntimeEvent::DeliveryFailed {
                from: envelope.sender.agent.clone(),
                to: envelope.recipient.clone(),
                kind: envelope.body.kind(),
                msg: envelope.id.short(),
                reason: reason.to_string(),
            });
        }
        self.control(
            &envelope.sender.agent,
            Control::Delivery {
                msg: envelope.id,
                to: envelope.recipient.clone(),
                status,
            },
        );
    }

    // ---------------------------------------------------------------- ingestion

    /// Ingests one agent's events through the cross-agent batcher. The events are handed
    /// back with the result, so a failed batch can be retried without copying it.
    pub async fn ingest(
        &self,
        batch: IngestBatch,
    ) -> (Vec<IngestEvent>, ModelResult<StateVersion>) {
        let (reply, rx) = oneshot::channel();
        if let Err(e) = self.ingest_tx.send(IngestRequest { batch, reply }).await {
            return (
                e.0.batch.events,
                Err(swarm_model::ModelError::Backend(
                    "ingest batcher stopped".into(),
                )),
            );
        }
        rx.await.unwrap_or_else(|_| {
            (
                Vec::new(),
                Err(swarm_model::ModelError::Backend(
                    "ingest batcher dropped request".into(),
                )),
            )
        })
    }

    async fn ingest_loop(
        backend: Arc<dyn InferenceBackend>,
        metrics: Arc<Metrics>,
        timeout: Duration,
        window: Duration,
        mut rx: mpsc::Receiver<IngestRequest>,
    ) {
        let limits = &backend.info().limits;
        let max_events = limits.max_ingest_events.max(1);
        let max_text = limits.max_ingest_text_bytes;
        while let Some(first) = rx.recv().await {
            let mut total = first.batch.events.len();
            let mut text = first
                .batch
                .events
                .iter()
                .map(rendered_ingest_bytes)
                .sum::<usize>();
            let mut reqs = vec![first];
            // Batch whatever other agents have queued right now; with an ingest window, keep
            // collecting until it closes so agents whose batches would land a few milliseconds
            // later share this one forward. Every batch keeps its own result either way.
            let deadline = (!window.is_zero()).then(|| Instant::now() + window);
            while total < max_events {
                let r = match deadline {
                    Some(deadline) => {
                        match tokio::time::timeout_at(deadline.into(), rx.recv()).await {
                            Ok(Some(r)) => r,
                            _ => break,
                        }
                    }
                    None => match rx.try_recv() {
                        Ok(r) => r,
                        Err(_) => break,
                    },
                };
                let added = r
                    .batch
                    .events
                    .iter()
                    .map(rendered_ingest_bytes)
                    .sum::<usize>();
                if total.saturating_add(r.batch.events.len()) > max_events
                    || max_text.is_some_and(|limit| text.saturating_add(added) > limit)
                {
                    // Does not fit: run it in its own call right after this one.
                    Self::run_ingest(&backend, &metrics, timeout, std::mem::take(&mut reqs)).await;
                    total = r.batch.events.len();
                    text = added;
                } else {
                    total += r.batch.events.len();
                    text += added;
                }
                reqs.push(r);
            }
            Self::run_ingest(&backend, &metrics, timeout, reqs).await;
        }
    }

    async fn run_ingest(
        backend: &Arc<dyn InferenceBackend>,
        metrics: &Metrics,
        timeout: Duration,
        mut reqs: Vec<IngestRequest>,
    ) {
        if reqs.is_empty() {
            return;
        }
        // Canonical agent ordering so cross-agent GPU batch packing is never arrival-order dependent.
        reqs.sort_by(|a, b| a.batch.agent.cmp(&b.batch.agent));
        let (batches, replies): (Vec<_>, Vec<_>) =
            reqs.into_iter().map(|r| (r.batch, r.reply)).unzip();
        let started = Instant::now();
        let result = tokio::time::timeout(timeout, backend.ingest(&batches))
            .await
            .unwrap_or_else(|_| {
                Err(swarm_model::ModelError::Backend(format!(
                    "ingest timed out after {timeout:?}"
                )))
            });
        metrics.record(Hist::IngestUs, started.elapsed());
        metrics.incr(Counter::IngestCalls);
        metrics.add(Counter::IngestTimeUs, started.elapsed().as_micros() as u64);
        metrics.add(Counter::BackendTimeUs, started.elapsed().as_micros() as u64);
        let result = result.and_then(|r| {
            if r.len() == batches.len() {
                Ok(r)
            } else {
                Err(swarm_model::ModelError::Backend(format!(
                    "backend returned {} ingest results for {} batches",
                    r.len(),
                    batches.len()
                )))
            }
        });
        match result {
            Ok(results) => {
                let applied: u64 = batches
                    .iter()
                    .zip(&results)
                    .filter(|(_, r)| r.is_ok())
                    .map(|(b, _)| b.events.len() as u64)
                    .sum();
                metrics.add(Counter::EventsIngested, applied);
                for ((reply, b), r) in replies.into_iter().zip(batches).zip(results) {
                    reply.send((b.events, r)).ok();
                }
            }
            Err(e) => {
                let offender = match &e {
                    swarm_model::ModelError::OffsetGap { agent, .. }
                    | swarm_model::ModelError::UnknownAgent(agent) => Some(agent),
                    _ => None,
                };
                for (reply, b) in replies.into_iter().zip(batches) {
                    let error = if offender.is_some_and(|agent| agent != &b.agent) {
                        swarm_model::ModelError::Backend(format!(
                            "atomic ingest aborted by another agent; no state committed ({}): {e}",
                            b.agent
                        ))
                    } else {
                        e.clone()
                    };
                    reply.send((b.events, Err(error))).ok();
                }
            }
        }
    }
}

impl Drop for Node {
    fn drop(&mut self) {
        self.lifetime.cancel();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Withdrawing an RPC still awaiting admission must release its recipient's queue;
    /// an unresponsive admission service must not hold later work until the RPC timeout.
    #[tokio::test]
    async fn withdrawal_releases_a_queue_waiting_for_delivery_admission() {
        admission_queue_releases(AdmissionRelease::Withdrawal).await;
    }

    #[tokio::test]
    async fn expiry_releases_a_queue_waiting_for_delivery_admission() {
        admission_queue_releases(AdmissionRelease::Expiry).await;
    }

    #[tokio::test]
    async fn expiry_releases_a_queue_waiting_in_overload_backoff() {
        admission_queue_releases(AdmissionRelease::ExpiryInBackoff).await;
    }

    #[derive(Clone, Copy)]
    enum AdmissionRelease {
        Withdrawal,
        Expiry,
        ExpiryInBackoff,
    }

    async fn admission_queue_releases(release: AdmissionRelease) {
        let mut config = NodeConfig::local(
            "retired-admission",
            MeasurementLabel {
                transport: crate::metrics::TransportLabel::LocalProcess,
                backend: swarm_model::BackendKind::DeterministicTest,
            },
        );
        config.delivery_timeout = Duration::from_secs(60);
        let node = Node::spawn(
            config,
            Arc::new(swarm_model::DeterministicTestBackend::default()),
        )
        .unwrap();
        let receiver = AgentId::new("receiver");
        let peer = NodeId::local_named("held-admission");
        node.directory.bind(receiver.clone(), peer);
        let (tx, mut rx) = mpsc::channel::<SwarmMessage>(8);
        node.add_route(peer, SwarmClient::local(tx));
        let sender = AgentId::new("sender");
        let envelope = |seq, expires_at_ms| {
            Arc::new(Envelope {
                protocol_version: PROTOCOL_VERSION,
                id: MessageId::derive(&sender, 0, seq),
                correlation: None,
                task: TaskId::new("request"),
                sender: AgentAddr {
                    agent: sender.clone(),
                    node: node.id,
                },
                recipient: receiver.clone(),
                origin_state: StateStamp::default(),
                order: crate::protocol::Ordering { seq, lamport: seq },
                sent_at_ms: 0,
                expires_at_ms,
                deadline_ms: None,
                body: Body::Cancel(Cancel {
                    reason: "owner ended work".into(),
                }),
                latent: None,
            })
        };
        let expiry = (!matches!(release, AdmissionRelease::Withdrawal)).then(|| now_ms() + 500);
        let first = envelope(100, expiry);
        let first_id = first.id;
        node.enqueue(first).unwrap();
        // Keep the real irpc reply channel open without replying to the first delivery.
        let held = tokio::time::timeout(Duration::from_secs(5), rx.recv())
            .await
            .unwrap()
            .unwrap();
        let held = match release {
            AdmissionRelease::Withdrawal => {
                node.withdraw(first_id);
                Some(held)
            }
            AdmissionRelease::Expiry => Some(held),
            AdmissionRelease::ExpiryInBackoff => {
                let SwarmMessage::Deliver(irpc::WithChannels { tx, .. }) = held else {
                    panic!("expected the first delivery");
                };
                tx.send(DeliveryStatus::Overloaded {
                    retry_after_ms: 10_000,
                })
                .await
                .unwrap();
                None
            }
        };
        let second = envelope(101, None);
        let second_id = second.id;
        node.enqueue(second).unwrap();
        let next = tokio::time::timeout(Duration::from_secs(5), rx.recv())
            .await
            .expect("retired work blocked the next delivery until its RPC/backoff timeout")
            .unwrap();
        let SwarmMessage::Deliver(irpc::WithChannels { inner, tx, .. }) = next else {
            panic!("expected the successor delivery");
        };
        assert_eq!(inner.envelope.id, second_id);
        tx.send(DeliveryStatus::Accepted).await.unwrap();
        tokio::time::timeout(Duration::from_secs(5), async {
            while node.outbound_pending.load(Ordering::SeqCst) != 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        assert_eq!(
            node.metrics.get(Counter::Expired),
            u64::from(!matches!(release, AdmissionRelease::Withdrawal))
        );
        drop(held);
        node.stop().await;
    }

    #[tokio::test]
    async fn withdrawal_cancels_queued_copies_without_poisoning_later_reissues() {
        let node = Node::spawn(
            NodeConfig::local(
                "withdrawn-copies",
                MeasurementLabel {
                    transport: crate::metrics::TransportLabel::LocalProcess,
                    backend: swarm_model::BackendKind::DeterministicTest,
                },
            ),
            Arc::new(swarm_model::DeterministicTestBackend::default()),
        )
        .unwrap();
        let descriptor = |id: &str| AgentDescriptor {
            agent: AgentId::new(id),
            node: node.id,
            role: "mailbox".into(),
            actor: Actor::Worker,
            supervisor: None,
            responsibilities: vec![],
            holdings: vec![],
            available: true,
            load: 0,
        };
        let _sender = node.attach_mailbox(descriptor("sender"));
        let receiver = node.attach_mailbox(descriptor("receiver"));
        let sender = AgentId::new("sender");
        let env = Arc::new(Envelope {
            protocol_version: PROTOCOL_VERSION,
            id: MessageId::derive(&sender, 0, 100),
            correlation: Some(MessageId::derive(&AgentId::new("receiver"), 0, 100)),
            task: TaskId::new("request"),
            sender: AgentAddr {
                agent: sender,
                node: node.id,
            },
            recipient: AgentId::new("receiver"),
            origin_state: StateStamp::default(),
            order: crate::protocol::Ordering {
                seq: 100,
                lamport: 100,
            },
            sent_at_ms: 0,
            expires_at_ms: None,
            deadline_ms: None,
            body: Body::Cancel(Cancel {
                reason: "owner ended work".into(),
            }),
            latent: None,
        });
        let drain = || async {
            tokio::time::timeout(Duration::from_secs(2), async {
                while node.outbound_pending.load(Ordering::SeqCst) != 0 {
                    tokio::task::yield_now().await;
                }
            })
            .await
            .unwrap();
        };
        // Recovery can reissue the same envelope before its original queued copy ends.
        node.enqueue(env.clone()).unwrap();
        node.enqueue(env.clone()).unwrap();
        node.withdraw(env.id);
        drain().await;
        assert!(
            receiver.try_pop().is_none(),
            "a queued copy escaped withdrawal"
        );
        node.enqueue(env.clone()).unwrap();
        let received = tokio::time::timeout(Duration::from_secs(2), receiver.recv())
            .await
            .unwrap();
        assert_eq!(received.envelope.id, env.id);
        assert_eq!(received.envelope.body, env.body);
        drain().await;
        // A withdrawal after handover cannot poison a later recovery reissue either.
        node.withdraw(env.id);
        let duplicates = node.metrics.get(Counter::Duplicates);
        node.enqueue(env).unwrap();
        drain().await;
        assert_eq!(node.metrics.get(Counter::Duplicates), duplicates + 1);
        node.stop().await;
    }

    /// An agent's load dropping to zero wakes whoever waits for idle peers (they check
    /// at once instead of at their next poll); a load above zero wakes nobody.
    #[tokio::test]
    async fn a_load_dropping_to_zero_wakes_idle_waiters() {
        let directory = Directory::default();
        let agent = AgentId::new("a1");
        directory.bind(agent.clone(), NodeId::local_named("n"));
        let busy = directory.idle_notified();
        directory.set_load(&agent, 1);
        assert!(
            tokio::time::timeout(Duration::from_millis(50), busy)
                .await
                .is_err()
        );
        let idle = directory.idle_notified();
        directory.set_load(&agent, 0);
        tokio::time::timeout(Duration::from_secs(1), idle)
            .await
            .expect("woken");
    }

    #[test]
    fn a_note_row_needs_the_seeded_notes_shape_and_reads_cells_by_name() {
        let columns: Vec<String> = ["at_ms", "VALUE", "key", "task", "agent", "step"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let row: Vec<String> = ["0", "a0 reporting", "hello", "t1", "a0", "1"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let note = note_row(&columns, &row).expect("the notes shape");
        assert_eq!(
            note,
            SqlNote {
                agent: "a0".into(),
                task: "t1".into(),
                key: "hello".into(),
                value: "a0 reporting".into(),
            }
        );
        // A SELECT of other columns, or a row missing a cell, carries no note.
        let other: Vec<String> = ["a", "b"].iter().map(|s| s.to_string()).collect();
        assert!(note_row(&other, &row).is_none());
        assert!(note_row(&columns, &row[..3]).is_none());
    }

    #[test]
    fn long_replay_respects_aggregate_rendered_text_budget_without_dropping_events() {
        let limits = ContextLimits {
            max_event_bytes: 16 * 1024,
            max_packet_bytes: 32 * 1024,
            max_candidates: 64,
            max_ingest_events: 4096,
            max_ingest_text_bytes: Some(256 * 1024),
        };
        let events: Vec<_> = (0..40)
            .map(|offset| IngestEvent {
                offset,
                kind: "finding".into(),
                // multi-line text renders ~3x larger once escaped, which the budget must count
                text: "x\n".repeat(limits.max_event_bytes / 2),
                latent: None,
            })
            .collect();
        let mut next = 0;
        let mut batches = 0;
        while next < events.len() {
            let count = ingest_prefix_len(&events[next..], &limits);
            let bytes: usize = events[next..next + count]
                .iter()
                .map(|event| swarm_model::render_ingest_event(event).len())
                .sum();
            assert!(bytes <= limits.max_ingest_text_bytes.unwrap());
            if next + count < events.len() {
                assert!(
                    bytes + rendered_ingest_bytes(&events[next + count])
                        > limits.max_ingest_text_bytes.unwrap()
                );
            }
            next += count;
            batches += 1;
        }
        assert_eq!(next, events.len());
        assert!(
            batches >= 3,
            "a large but individually legal backlog must be chunked"
        );
    }
}

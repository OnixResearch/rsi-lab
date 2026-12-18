//! Pure-Rust discrete-event coordination simulator mirroring `sim/world.py` (`rwkv-clm-sim/15`).
//!
//! Supports `PolicyMode::{Rules, DeterministicTest, External}`, `CommMode::{Rules, Learned, Disabled}`,
//! `PayloadMode::{Policy, None, All}`, `rust_parity_defer`, transport interventions, inference budgets,
//! stepping (`run_until_pending` / `resolve_decision` / `resolve_comm`), `light_snapshot` / `branch_point`,
//! and `run_scenario`.

use crate::intervene::{Interventions, MAX_RETRY_BACKOFF_MS, RETRY_BACKOFF_MS};
use crate::policy::{
    CommMode, CommRequest, CommSentTrace, CommTrace, CommTraceScores, MSG_DELEGATE, PayloadMode,
    Peer, RawCommScores, RequestPlan, View, allow_remote, candidates, check_comm_scores,
    comm_request, delegate_body, det_choice, det_comm_scores, det_tokens, evidence_request_body,
    evidence_response_body, finding_body, learned_plan, packet, plan_request, progress_body,
    request_kind_trace_name, result_body, rule_payload, rules_choice, score_recipient,
    trace_scores, validate_payload,
};
use crate::rules::{CandidateAction, DecisionPacket};
use crate::runtime::{
    ABORTED, ACK_TIMER_GRANULARITY_MS, ACKED, ANSWERED, Body, CANCEL_REDUNDANT, CANCELLED,
    COMPLETE, CORRECTION, DEFER, DEFER_MS, DELEGATED, DONE, Envelope, Evidence, EvidenceRef,
    FAILED, FETCH_EVIDENCE, FOUND, FS_KNOWN_UNFETCHED, FactSpec, FactState, LOOKUP,
    MAX_EVENT_BYTES, MAX_HITS, MAX_TEXT_BYTES, MAX_TOTAL_ATTEMPTS_PER_PEER, MIN_ACK_TIMEOUT_MS,
    MIN_PROBE_DELAY_MS, NOT_FOUND, NOT_TRIED, OPEN, Origin, PROGRESS_DONE_PERMILLE,
    PROGRESS_STATUS, PROGRESS_STATUS_REQUEST, PROGRESS_TTL_MS, PUBLISHING, PayloadItem,
    REQUEST_INFORMATION, REQUEST_TIMEOUT_MS, ROOT, ROOT_DEPTH_BUDGET, RUNNING, SEARCH_LOCAL, SENT,
    SHARE_FINDING, SRC_CANCELLED, SRC_LOST, SRC_NOT_FOUND, SRC_STALLED, SRC_UNACKED,
    SRC_UNRESOLVED, ShardDoc, Source, Task, TaskSpec, ToolOutput, UNAVAILABLE_RETRY_MS,
    UNIX_BASE_MS, UNRESOLVED, WAIT, content_hash, envelope_problem, envelope_size, extract_span,
    extract_value, find_value, message_id, msg_short, render_assigned, render_cancel,
    render_committed, render_delivery, render_doc_updated, render_fetched, render_received,
    render_request_timeout, render_task_updated, render_tool_aborted, render_tool_done,
    resolve_query, search_documents, task_root, truncate,
};
use crate::scenarios::{EpisodeKnobs, validate_scenario};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap, HashSet, VecDeque};
use swarm_core::scenario::{Action, Scenario, ScenarioEvent, ScenarioTask, Trigger};

pub const GENERATOR_VERSION: &str = "rwkv-clm-sim/15";
const MAX_FEATURES: usize = 4096;
const MAX_IDLE_BACKOFF_MS: u64 = 2_000;

pub const COUNTER_NAMES: &[&str] = &[
    "backend_calls",
    "events_ingested",
    "decisions",
    "stale_decisions",
    "invalid_actions",
    "liveness_redecisions",
    "messages_sent",
    "bytes_sent",
    "delivered",
    "expired",
    "retries",
    "payload_items_sent",
    "payload_bytes_sent",
    "requests_unresolved",
    "request_timeouts",
    "stale_results",
    "duplicate_work",
    "cancels_sent",
    "tasks_cancelled",
    "facts_dropped",
    "task_updates",
    "tools_aborted",
    "evidence_fetched",
    "corrections_applied",
    "tasks_completed",
    "intervention_dropped",
    "intervention_delayed",
    "intervention_reordered",
    "intervention_peer_down",
    "requests_lost",
    "replies_lost",
    "corrections_lost",
    "status_requests",
    "status_replies",
    "requests_stalled",
    "requests_withdrawn",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PolicyMode {
    Rules,
    DeterministicTest,
    External,
}

impl PolicyMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "rules" => Ok(Self::Rules),
            "deterministic-test" => Ok(Self::DeterministicTest),
            "external" => Ok(Self::External),
            _ => Err(format!("unknown policy '{s}'")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MemoryMode {
    Adapter,
    Deterministic,
}

impl MemoryMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "adapter" => Ok(Self::Adapter),
            "deterministic" => Ok(Self::Deterministic),
            _ => Err(format!("unknown memory mode '{s}'")),
        }
    }
}

#[derive(Debug, Clone)]
pub struct WorldConfig {
    pub policy: PolicyMode,
    pub comm: CommMode,
    pub payload: PayloadMode,
    pub interventions: Vec<String>,
    pub seed: u64,
    pub memory: MemoryMode,
    pub link_ms: u64,
    pub fetch_ms: u64,
    pub driver_ms: u64,
    pub request_timeout_ms: u64,
    pub budget: Option<u64>,
    pub record: bool,
    pub max_events: usize,
    pub rust_parity_defer: bool,
}

impl Default for WorldConfig {
    fn default() -> Self {
        Self {
            policy: PolicyMode::Rules,
            comm: CommMode::Rules,
            payload: PayloadMode::Policy,
            interventions: Vec::new(),
            seed: 0,
            memory: MemoryMode::Adapter,
            link_ms: 0,
            fetch_ms: 0,
            driver_ms: 0,
            request_timeout_ms: REQUEST_TIMEOUT_MS,
            budget: None,
            record: true,
            max_events: 50_000,
            rust_parity_defer: false,
        }
    }
}

impl WorldConfig {
    pub fn with_knobs(mut self, knobs: &EpisodeKnobs) -> Self {
        self.link_ms = knobs.link_ms;
        self.fetch_ms = knobs.fetch_ms;
        self.driver_ms = knobs.driver_ms;
        if let Some(rt) = knobs.request_timeout_ms {
            self.request_timeout_ms = rt;
        }
        if let Some(b) = knobs.budget {
            self.budget = Some(b);
        }
        if let Some(mem) = &knobs.memory
            && let Ok(m) = MemoryMode::parse(mem)
        {
            self.memory = m;
        }
        self
    }
}

/// Small insertion-ordered map matching Python `dict` iteration order.
#[derive(Debug, Clone)]
struct OrderMap<K, V> {
    entries: Vec<(K, V)>,
}

impl<K: PartialEq, V> Default for OrderMap<K, V> {
    fn default() -> Self {
        Self {
            entries: Vec::new(),
        }
    }
}

impl<K: PartialEq, V> OrderMap<K, V> {
    fn get(&self, key: &K) -> Option<&V> {
        self.entries.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    fn get_mut(&mut self, key: &K) -> Option<&mut V> {
        self.entries
            .iter_mut()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v)
    }

    fn contains_key(&self, key: &K) -> bool {
        self.entries.iter().any(|(k, _)| k == key)
    }

    fn insert(&mut self, key: K, val: V) -> Option<V> {
        if let Some((_, existing)) = self.entries.iter_mut().find(|(k, _)| k == &key) {
            return Some(std::mem::replace(existing, val));
        }
        self.entries.push((key, val));
        None
    }

    fn setdefault(&mut self, key: K, val: V) -> &mut V {
        if let Some(pos) = self.entries.iter().position(|(k, _)| k == &key) {
            return &mut self.entries[pos].1;
        }
        self.entries.push((key, val));
        &mut self.entries.last_mut().unwrap().1
    }

    fn remove(&mut self, key: &K) -> Option<V> {
        let pos = self.entries.iter().position(|(k, _)| k == key)?;
        Some(self.entries.remove(pos).1)
    }

    fn retain<F: FnMut(&K, &V) -> bool>(&mut self, mut f: F) {
        self.entries.retain(|(k, v)| f(k, v));
    }

    fn iter(&self) -> impl Iterator<Item = (&K, &V)> {
        self.entries.iter().map(|(k, v)| (k, v))
    }

    fn keys(&self) -> impl Iterator<Item = &K> {
        self.entries.iter().map(|(k, _)| k)
    }

    fn values(&self) -> impl Iterator<Item = &V> {
        self.entries.iter().map(|(_, v)| v)
    }
}

fn rtt_sample(previous: Option<(f64, f64)>, elapsed: f64) -> (f64, f64) {
    match previous {
        None => (elapsed, elapsed / 2.0),
        Some((srtt, variance)) => (
            (7.0 * srtt + elapsed) / 8.0,
            (3.0 * variance + (srtt - elapsed).abs()) / 4.0,
        ),
    }
}

fn rto(estimate: (f64, f64), floor: u64, cap: f64) -> f64 {
    let floor_f = (floor as f64).min(cap);
    let raw = estimate.0 + (4.0 * estimate.1).max(ACK_TIMER_GRANULARITY_MS as f64);
    cap.min(floor_f.max(raw))
}

#[derive(Debug, Clone)]
struct Shared {
    fact: FactSpec,
    hash: [u8; 32],
    shard: String,
    doc: String,
    to: String,
    request: [u8; 16],
    their_task: String,
    context: Vec<PayloadItem>,
}

#[derive(Debug, Clone)]
struct SentCorrection {
    envelope: Envelope,
    attempts: usize,
    previous: Vec<[u8; 16]>,
}

#[derive(Debug, Clone)]
struct Probe {
    at_last: u64,
    at: u64,
    silent: u32,
    working: bool,
}

#[derive(Debug, Clone)]
pub struct Agent {
    pub id: String,
    pub role: String,
    pub responsibilities: Vec<String>,
    pub shard: Option<String>,
    pub holdings: Vec<String>,
    pub epoch: u64,
    pub offset: u64,
    pub seq: u64,
    pub lamport: u64,
    pub tasks: BTreeMap<String, Task>,
    outstanding: HashMap<[u8; 16], (String, String)>,
    shared: Vec<Shared>,
    dirty: BTreeSet<String>,
    inflight: BTreeSet<String>,
    deferred: BTreeMap<String, u64>,
    idle_streak: HashMap<String, u32>,
    last_choice: HashMap<String, (String, bool)>,
    jobs: HashMap<(String, Option<String>), (u64, u64)>,
    fetches: HashMap<(String, String), u64>,
    watched: OrderMap<[u8; 16], u64>,
    watch_start: HashMap<[u8; 16], u64>,
    unconfirmed: OrderMap<[u8; 16], Envelope>,
    unacked: OrderMap<[u8; 16], (u64, String)>,
    ack_backoff: HashMap<String, (f64, u64)>,
    late_acks: OrderMap<[u8; 16], (u64, String)>,
    acked_at: HashMap<[u8; 16], u64>,
    probed: HashMap<[u8; 16], Probe>,
    idle_seen: HashMap<[u8; 16], u64>,
    quick: HashSet<[u8; 16]>,
    reply_rtt: HashMap<(String, String), (f64, f64)>,
    corrections: OrderMap<[u8; 16], SentCorrection>,
    correction_acks: OrderMap<[u8; 16], Envelope>,
    timer_at: Option<u64>,
    pub load: usize,
    pub doc_updates: u64,
    pub chain: [u8; 32],
    features: HashMap<String, u64>,
}

impl Agent {
    fn new(
        id: String,
        role: String,
        responsibilities: Vec<String>,
        shard: Option<String>,
        holdings: Vec<String>,
    ) -> Self {
        Self {
            id,
            role,
            responsibilities,
            shard,
            holdings,
            epoch: 0,
            offset: 0,
            seq: 0,
            lamport: 0,
            tasks: BTreeMap::new(),
            outstanding: HashMap::new(),
            shared: Vec::new(),
            dirty: BTreeSet::new(),
            inflight: BTreeSet::new(),
            deferred: BTreeMap::new(),
            idle_streak: HashMap::new(),
            last_choice: HashMap::new(),
            jobs: HashMap::new(),
            fetches: HashMap::new(),
            watched: OrderMap::default(),
            watch_start: HashMap::new(),
            unconfirmed: OrderMap::default(),
            unacked: OrderMap::default(),
            ack_backoff: HashMap::new(),
            late_acks: OrderMap::default(),
            acked_at: HashMap::new(),
            probed: HashMap::new(),
            idle_seen: HashMap::new(),
            quick: HashSet::new(),
            reply_rtt: HashMap::new(),
            corrections: OrderMap::default(),
            correction_acks: OrderMap::default(),
            timer_at: None,
            load: 0,
            doc_updates: 0,
            chain: [0u8; 32],
            features: HashMap::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct LearnedCommPlan {
    pub request: CommRequest,
    pub raw: RawCommScores,
    pub plan: Option<Vec<(String, String)>>,
    pub payload: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct DecisionDone {
    pub agent: String,
    pub task: String,
    pub material: u64,
    pub snapshot: u64,
    pub packet: DecisionPacket,
    pub cands: Vec<CandidateAction>,
    pub chosen: Option<usize>,
    pub t_ms: u64,
    pub comm_requests: Option<BTreeMap<String, CommRequest>>,
    pub learned: Option<LearnedCommPlan>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PendingKind {
    Decision,
    Comm,
}

#[derive(Debug, Clone)]
pub struct Pending {
    pub id: u64,
    pub kind: PendingKind,
    pub agent: String,
    pub task: String,
    pub epoch: u64,
    pub offset: u64,
    pub packet: DecisionPacket,
    pub candidates: Vec<CandidateAction>,
    pub chosen: Option<usize>,
    pub request: Option<CommRequest>,
    pub t_ms: u64,
}

#[derive(Debug, Clone)]
struct Shard {
    id: String,
    owner: String,
    #[allow(dead_code)]
    topics: Vec<String>,
    latency_ms: u64,
    docs: BTreeMap<String, ShardDoc>,
    revision: u64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Counters {
    pub steps: u64,
    pub messages: u64,
    pub bytes: u64,
    pub compute: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum ToolKey {
    Search {
        task: String,
        shard_id: String,
        revision: u64,
        fact_key: String,
        fact_topic: String,
        fact_query: String,
        fact_needs: Vec<(String, String, String)>,
        context: Vec<(String, String)>,
        max_hits: usize,
    },
    Publish {
        task: String,
        task_id: String,
        answer: String,
    },
}

#[derive(Debug, Clone)]
enum ToolCall {
    Search {
        shard_id: String,
        revision: u64,
        spec: FactSpec,
        context: Vec<(String, String)>,
        max_hits: usize,
    },
    Publish {
        task_id: String,
        answer: String,
    },
}

#[derive(Debug, Clone)]
enum Resolution {
    None,
    Search {
        shard: String,
        revision: u64,
    },
    NoSend,
    Unavailable,
    Send {
        recipients: Vec<(String, String)>,
        payload: Vec<String>,
    },
}

#[derive(Debug, Clone)]
enum AgentInput {
    Assigned(TaskSpec),
    TaskUpdated(TaskSpec),
    Received(Box<Envelope>),
    Committed {
        task: String,
        action: CandidateAction,
        resolution: Resolution,
    },
    Delivery {
        msg: [u8; 16],
        to: String,
        status: String,
    },
    ToolDone {
        task: String,
        fact: Option<String>,
        output: ToolOutput,
    },
    ToolAborted {
        task: String,
        fact: Option<String>,
    },
    Fetched {
        task: String,
        fact: String,
        hash: [u8; 32],
        ok: bool,
        text: String,
    },
    DocUpdated {
        shard: String,
        doc: String,
        old: Option<[u8; 32]>,
    },
    Cancel {
        task: String,
        reason: String,
    },
    TimedOut {
        task: String,
        fact: String,
        request: [u8; 16],
    },
    RequestLost {
        task: String,
        fact: String,
        request: [u8; 16],
    },
    RequestStalled {
        task: String,
        fact: String,
        request: [u8; 16],
    },
    StatusProbe {
        task: String,
        request: [u8; 16],
    },
    CorrectionLost {
        msg: [u8; 16],
    },
}

#[derive(Debug, Clone)]
enum RuntimeEvent {
    TaskCompleted {
        agent: String,
        task: String,
        is_root: bool,
    },
    FactKnown {
        agent: String,
        fact: String,
    },
    EvidenceFetched {
        agent: String,
        fact: String,
    },
    ToolStarted {
        agent: String,
        tool: String,
    },
    Superseded {
        agent: String,
        task: String,
        fact: String,
    },
}

#[derive(Debug, Clone)]
enum Effect {
    Send(Box<Envelope>),
    Withdraw(Box<Envelope>),
    Input(Box<AgentInput>),
    Tool {
        task: String,
        fact: Option<String>,
        call: ToolCall,
    },
    Fetch {
        task: String,
        fact: String,
        reference: EvidenceRef,
    },
    CancelTask(String),
    AbortLocal {
        task: String,
        fact: String,
    },
    AbortFetch {
        task: String,
        fact: String,
    },
    Watch([u8; 16]),
    Emit(RuntimeEvent),
}

#[derive(Debug, Clone)]
enum EventPayload {
    Input {
        agent: String,
        ev: Box<AgentInput>,
    },
    Deliver(Box<Envelope>),
    ToolDone {
        agent: String,
        job: u64,
        task: String,
        fact: Option<String>,
        output: ToolOutput,
        key: ToolKey,
        cached: bool,
    },
    FetchDone {
        agent: String,
        job: u64,
        task: String,
        fact: String,
        hash: [u8; 32],
        ok: bool,
        text: String,
    },
    Decision {
        agent: String,
        dd: Box<DecisionDone>,
    },
    Wake(String),
    Check(String),
    Action(usize),
    Out(String),
    OutWindow(String),
    OutAttempt {
        recipient: String,
        env: Box<Envelope>,
        backoff: u64,
    },
    OutReady {
        recipient: String,
        env: Box<Envelope>,
    },
}

#[derive(Debug, Clone)]
struct QueueEvent {
    t_ms: u64,
    seq: u64,
    payload: EventPayload,
}

impl PartialEq for QueueEvent {
    fn eq(&self, other: &Self) -> bool {
        self.t_ms == other.t_ms && self.seq == other.seq
    }
}

impl Eq for QueueEvent {}

impl PartialOrd for QueueEvent {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for QueueEvent {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .t_ms
            .cmp(&self.t_ms)
            .then_with(|| other.seq.cmp(&self.seq))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StreamRecord {
    pub offset: u64,
    pub kind: String,
    pub text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub latent_from: Option<(String, u64)>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IngestRecord {
    pub agent: String,
    pub epoch: u64,
    pub offset: u64,
    pub kind: String,
    pub text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub t_ms: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SnapshotRef {
    pub epoch: u64,
    pub offset: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecisionRecord {
    pub agent: String,
    pub task: String,
    pub snapshot: SnapshotRef,
    pub packet: DecisionPacket,
    pub candidates: Vec<CandidateAction>,
    pub chosen: Option<usize>,
    pub communication: Option<CommTrace>,
    pub outcome: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub t_ms: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SentRecord {
    pub from: String,
    pub to: String,
    pub task: String,
    pub kind: String,
    pub msg: String,
    pub bytes: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub t_ms: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MessageKindCount {
    pub messages: u64,
    pub bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EpisodeOutcome {
    pub roots: BTreeMap<String, bool>,
    pub success: f64,
    pub all_correct: bool,
    pub messages: u64,
    pub bytes: u64,
    pub steps: u64,
    pub compute: u64,
    pub time_ms: u64,
    pub timed_out: bool,
    pub event_cap_hit: bool,
    pub backend_calls: u64,
    pub events_ingested: u64,
    pub budget: Option<u64>,
    pub budget_used: u64,
    pub budget_exhausted: bool,
    pub intervention_dropped: u64,
    pub intervention_delayed: u64,
    pub intervention_reordered: u64,
    pub intervention_peer_down: u64,
    pub comm_useful: bool,
    pub messages_by_kind: BTreeMap<String, MessageKindCount>,
    pub counters: BTreeMap<String, u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskSummaryRow {
    pub id: String,
    pub assignee: String,
    pub answer: Option<String>,
    pub correct: bool,
    pub completions: u64,
    pub cancelled: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EpisodeSummary {
    pub simulator_version: String,
    pub t_ms: u64,
    pub timed_out: bool,
    pub event_cap_hit: bool,
    pub tasks: Vec<TaskSummaryRow>,
    pub steps: u64,
    pub messages: u64,
    pub bytes: u64,
    pub compute: u64,
    pub counters: BTreeMap<String, u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunScenarioRecords {
    pub ingest: Vec<IngestRecord>,
    pub decisions: Vec<DecisionRecord>,
    pub sent: Vec<SentRecord>,
    pub events: Vec<Value>,
    pub summary: EpisodeSummary,
    pub outcome: EpisodeOutcome,
}

/// Snapshot of a `World` right before a decision commits (replaces Python `pickle.dumps`).
#[derive(Debug, Clone)]
pub struct WorldSnapshot {
    world: World,
}

impl WorldSnapshot {
    pub fn restore(&self) -> World {
        self.world.clone()
    }
}

#[derive(Debug, Clone)]
pub struct World {
    pub policy: PolicyMode,
    pub comm: CommMode,
    pub payload: PayloadMode,
    pub memory: MemoryMode,
    pub rust_parity_defer: bool,
    ivs: Interventions,
    link_ms: u64,
    fetch_ms: u64,
    driver_ms: u64,
    request_timeout_ms: u64,
    pub budget: Option<u64>,
    pub max_events: usize,
    pub timeout_ms: u64,
    pub now: u64,
    pub last_active: u64,
    seq: u64,
    pub n_events: usize,
    next_job: u64,
    next_pending_id: u64,
    queue: BinaryHeap<QueueEvent>,
    cancelled_jobs: HashSet<u64>,
    pub counters: Counters,
    pub stats: BTreeMap<String, u64>,
    by_kind: BTreeMap<String, (u64, u64)>,
    artifacts: HashMap<[u8; 32], Vec<u8>>,
    ledger: HashMap<ToolKey, ToolOutput>,
    shards: HashMap<String, Shard>,
    agent_order: Vec<String>,
    pub agents: BTreeMap<String, Agent>,
    available: BTreeMap<String, bool>,
    pub comm_useful: bool,
    task_order: Vec<String>,
    pub tasks_eff: HashMap<String, ScenarioTask>,
    scn_events: Vec<ScenarioEvent>,
    fired: Vec<bool>,
    pub root_done_at: HashMap<String, u64>,
    pub task_done_at: HashMap<(String, String), u64>,
    pub superseded: HashMap<(String, String), Vec<String>>,
    effects: Vec<Effect>,
    outq: HashMap<String, VecDeque<(Envelope, bool)>>,
    outbatch: HashMap<String, VecDeque<(Envelope, bool)>>,
    out_busy: HashSet<String>,
    collecting: HashMap<String, ((Envelope, bool), Vec<String>)>,
    out_active: HashMap<String, [u8; 16]>,
    withdrawn: HashSet<[u8; 16]>,
    unavailable_by: OrderMap<String, HashSet<[u8; 16]>>,
    round_trip: Option<(f64, f64)>,
    handover: Option<(f64, f64)>,
    reply_times: HashMap<String, (f64, f64)>,
    last_loss: Option<u64>,
    pending_dd: Option<DecisionDone>,
    pending_obj: Option<Pending>,
    pub event_cap_hit: bool,
    pub streams: Option<BTreeMap<String, Vec<StreamRecord>>>,
    pub trace_ingest: Option<Vec<IngestRecord>>,
    pub trace_decisions: Option<Vec<DecisionRecord>>,
    pub trace_sent: Option<Vec<SentRecord>>,
    pub trace_events: Option<Vec<Value>>,
}

impl World {
    pub fn new(scenario: &Scenario, cfg: WorldConfig) -> Result<Self, String> {
        let ivs = Interventions::of(&cfg.interventions, cfg.seed).map_err(|e| e.to_string())?;
        let mut stats = BTreeMap::new();
        for &k in COUNTER_NAMES {
            stats.insert(k.to_string(), 0);
        }
        let mut artifacts: HashMap<[u8; 32], Vec<u8>> = HashMap::new();
        let mut shards: HashMap<String, Shard> = HashMap::new();
        for s in &scenario.shards {
            let mut docs: BTreeMap<String, ShardDoc> = BTreeMap::new();
            for d in &s.documents {
                let data = d.text.as_bytes().to_vec();
                let h = content_hash(&data);
                artifacts.entry(h).or_insert(data);
                docs.insert(d.id.clone(), (h, d.media_type.clone(), d.text.clone()));
            }
            shards.insert(
                s.id.clone(),
                Shard {
                    id: s.id.clone(),
                    owner: s.owner.clone(),
                    topics: s.topics.clone(),
                    latency_ms: s.latency_ms,
                    docs,
                    revision: 0,
                },
            );
        }
        let mut agent_order = Vec::with_capacity(scenario.agents.len());
        let mut agents = BTreeMap::new();
        let mut available = BTreeMap::new();
        for a in &scenario.agents {
            let holdings = a
                .shard
                .as_ref()
                .and_then(|sh| shards.get(sh))
                .map(|sh| sh.topics.clone())
                .unwrap_or_default();
            agent_order.push(a.id.clone());
            available.insert(a.id.clone(), true);
            agents.insert(
                a.id.clone(),
                Agent::new(
                    a.id.clone(),
                    a.role.clone(),
                    a.responsibilities.clone(),
                    a.shard.clone(),
                    holdings,
                ),
            );
        }
        let comm_useful = scenario.tasks.iter().any(|t| t.communication_useful);
        let mut task_order = Vec::with_capacity(scenario.tasks.len());
        let mut tasks_eff = HashMap::with_capacity(scenario.tasks.len());
        for t in &scenario.tasks {
            task_order.push(t.id.clone());
            tasks_eff.insert(t.id.clone(), t.clone());
        }
        let streams = if cfg.record {
            Some(
                agent_order
                    .iter()
                    .map(|a| (a.clone(), Vec::new()))
                    .collect(),
            )
        } else {
            None
        };
        Ok(Self {
            policy: cfg.policy,
            comm: cfg.comm,
            payload: cfg.payload,
            memory: cfg.memory,
            rust_parity_defer: cfg.rust_parity_defer,
            ivs,
            link_ms: cfg.link_ms,
            fetch_ms: cfg.fetch_ms,
            driver_ms: cfg.driver_ms,
            request_timeout_ms: cfg.request_timeout_ms,
            budget: cfg.budget,
            max_events: cfg.max_events,
            timeout_ms: scenario.timeout_ms,
            now: 0,
            last_active: 0,
            seq: 0,
            n_events: 0,
            next_job: 0,
            next_pending_id: 0,
            queue: BinaryHeap::new(),
            cancelled_jobs: HashSet::new(),
            counters: Counters::default(),
            stats,
            by_kind: BTreeMap::new(),
            artifacts,
            ledger: HashMap::new(),
            shards,
            agent_order,
            agents,
            available,
            comm_useful,
            task_order,
            tasks_eff,
            scn_events: scenario.events.clone(),
            fired: vec![false; scenario.events.len()],
            root_done_at: HashMap::new(),
            task_done_at: HashMap::new(),
            superseded: HashMap::new(),
            effects: Vec::new(),
            outq: HashMap::new(),
            outbatch: HashMap::new(),
            out_busy: HashSet::new(),
            collecting: HashMap::new(),
            out_active: HashMap::new(),
            withdrawn: HashSet::new(),
            unavailable_by: OrderMap::default(),
            round_trip: None,
            handover: None,
            reply_times: HashMap::new(),
            last_loss: None,
            pending_dd: None,
            pending_obj: None,
            event_cap_hit: false,
            streams,
            trace_ingest: if cfg.record { Some(Vec::new()) } else { None },
            trace_decisions: if cfg.record { Some(Vec::new()) } else { None },
            trace_sent: if cfg.record { Some(Vec::new()) } else { None },
            trace_events: if cfg.record { Some(Vec::new()) } else { None },
        })
    }

    /// Snapshot without streams/traces (matches `World.light_snapshot`).
    pub fn light_snapshot(&self) -> WorldSnapshot {
        let mut copy = self.clone();
        copy.streams = None;
        copy.trace_ingest = None;
        copy.trace_decisions = None;
        copy.trace_sent = None;
        copy.trace_events = None;
        WorldSnapshot { world: copy }
    }

    /// Full snapshot keeping streams and traces.
    pub fn full_snapshot(&self) -> WorldSnapshot {
        WorldSnapshot {
            world: self.clone(),
        }
    }

    fn inc_stat(&mut self, key: &str, delta: u64) {
        *self.stats.entry(key.to_string()).or_insert(0) += delta;
    }

    fn push_event(&mut self, t_ms: u64, payload: EventPayload) {
        self.seq += 1;
        self.queue.push(QueueEvent {
            t_ms,
            seq: self.seq,
            payload,
        });
    }

    pub fn start(&mut self) {
        let specs: Vec<(String, TaskSpec)> = self
            .task_order
            .iter()
            .filter_map(|tid| self.tasks_eff.get(tid))
            .filter(|t| t.assign_at_start)
            .map(|t| (t.assignee.clone(), task_spec_from_scenario(t)))
            .collect();
        for (assignee, spec) in specs {
            self.push_event(
                0,
                EventPayload::Input {
                    agent: assignee,
                    ev: Box::new(AgentInput::Assigned(spec)),
                },
            );
        }
        self.fire(|tr| matches!(tr, Trigger::Start));
    }

    pub fn run(&mut self) -> Result<(), String> {
        self.run_until(self.timeout_ms)
    }

    pub fn run_until(&mut self, until_ms: u64) -> Result<(), String> {
        if self.event_loop(until_ms, false)?.is_some() {
            return Err("policy='external' needs run_until_pending() / resolve()".to_string());
        }
        Ok(())
    }

    pub fn run_until_pending(&mut self) -> Result<Option<Pending>, String> {
        if let Some(p) = &self.pending_obj {
            return Ok(Some(p.clone()));
        }
        self.event_loop(self.timeout_ms, true)
    }

    fn event_loop(&mut self, limit: u64, stop: bool) -> Result<Option<Pending>, String> {
        while let Some(top) = self.queue.peek() {
            if !self.is_live_event(top) {
                let dead = self.queue.pop().unwrap();
                self.cleanup_dead_event(&dead);
                continue;
            }
            if top.t_ms > limit {
                return Ok(None);
            }
            if self.n_events >= self.max_events {
                self.event_cap_hit = true;
                return Ok(None);
            }
            let ev = self.queue.pop().unwrap();
            self.now = ev.t_ms;
            self.n_events += 1;
            match ev.payload {
                EventPayload::Decision { agent, dd } => {
                    if dd.chosen.is_none() && !self.is_stale(&dd) {
                        if !stop {
                            return Err("policy='external' needs run_until_pending() / resolve()"
                                .to_string());
                        }
                        self.next_pending_id += 1;
                        let p = Pending {
                            id: self.next_pending_id,
                            kind: PendingKind::Decision,
                            agent: dd.agent.clone(),
                            task: dd.task.clone(),
                            epoch: 0,
                            offset: dd.snapshot,
                            packet: dd.packet.clone(),
                            candidates: dd.cands.clone(),
                            chosen: dd.chosen,
                            request: None,
                            t_ms: dd.t_ms,
                        };
                        self.pending_dd = Some(*dd);
                        self.pending_obj = Some(p.clone());
                        return Ok(Some(p));
                    }
                    self.ev_decision(&agent, *dd);
                }
                EventPayload::Input { agent, ev } => self.ev_input(&agent, *ev),
                EventPayload::Deliver(env) => self.ev_deliver(*env),
                EventPayload::ToolDone {
                    agent,
                    job,
                    task,
                    fact,
                    output,
                    key,
                    cached,
                } => self.ev_tool_done(&agent, job, &task, fact.as_deref(), output, key, cached),
                EventPayload::FetchDone {
                    agent,
                    job,
                    task,
                    fact,
                    hash,
                    ok,
                    text,
                } => self.ev_fetch_done(&agent, job, &task, &fact, hash, ok, text),
                EventPayload::Wake(agent) => self.after(&agent),
                EventPayload::Check(agent) => self.ev_check(&agent),
                EventPayload::Action(i) => self.ev_action(i),
                EventPayload::Out(r) => self.ev_out(&r),
                EventPayload::OutWindow(r) => self.ev_out_window(&r),
                EventPayload::OutAttempt {
                    recipient,
                    env,
                    backoff,
                } => self.ev_out_attempt(&recipient, *env, backoff),
                EventPayload::OutReady { recipient, env } => self.ev_out_ready(&recipient, *env),
            }
        }
        Ok(None)
    }

    fn is_live_event(&self, ev: &QueueEvent) -> bool {
        match &ev.payload {
            EventPayload::Check(agent) => self.agents[agent].timer_at == Some(ev.t_ms),
            EventPayload::FetchDone {
                agent,
                job,
                task,
                fact,
                ..
            } => {
                self.agents[agent]
                    .fetches
                    .get(&(task.clone(), fact.clone()))
                    == Some(job)
            }
            EventPayload::OutAttempt { recipient, env, .. }
            | EventPayload::OutReady { recipient, env } => {
                self.out_active.get(recipient) == Some(&env.id)
            }
            EventPayload::Deliver(env) => !self.withdrawn.contains(&env.id),
            _ => true,
        }
    }

    fn cleanup_dead_event(&mut self, ev: &QueueEvent) {
        match &ev.payload {
            EventPayload::OutAttempt { env, .. }
            | EventPayload::OutReady { env, .. }
            | EventPayload::Deliver(env) => {
                self.withdrawn.remove(&env.id);
            }
            _ => {}
        }
    }

    pub fn over(&self) -> bool {
        if self.pending_obj.is_some() {
            return false;
        }
        match self.queue.peek() {
            None => true,
            Some(top) => top.t_ms > self.timeout_ms || self.n_events >= self.max_events,
        }
    }

    pub fn resolve_decision(&mut self, p: &Pending, choice: usize) -> Result<(), String> {
        let Some(open) = &self.pending_obj else {
            return Err(
                "resolve_decision() needs the pending returned by the last run_until_pending()"
                    .to_string(),
            );
        };
        if open.id != p.id || open.kind != PendingKind::Decision {
            return Err("pending mismatch in resolve_decision()".to_string());
        }
        let mut dd = self.pending_dd.take().unwrap();
        if choice >= dd.cands.len() {
            self.pending_dd = Some(dd);
            return Err(format!(
                "choice must be a candidate index in [0, {}), got {choice}",
                self.pending_dd.as_ref().unwrap().cands.len()
            ));
        }
        dd.chosen = Some(choice);
        let c = &dd.cands[choice];
        if self.comm == CommMode::Learned && c.kind == REQUEST_INFORMATION {
            let fact = c
                .args
                .get("fact")
                .ok_or_else(|| "request_information candidate lacks fact arg".to_string())?;
            let req = dd
                .comm_requests
                .as_ref()
                .and_then(|m| m.get(fact))
                .cloned()
                .ok_or_else(|| format!("missing comm request for fact '{fact}'"))?;
            self.next_pending_id += 1;
            let comm_p = Pending {
                id: self.next_pending_id,
                kind: PendingKind::Comm,
                agent: dd.agent.clone(),
                task: dd.task.clone(),
                epoch: 0,
                offset: dd.snapshot,
                packet: dd.packet.clone(),
                candidates: dd.cands.clone(),
                chosen: dd.chosen,
                request: Some(req),
                t_ms: dd.t_ms,
            };
            self.pending_dd = Some(dd);
            self.pending_obj = Some(comm_p);
            return Ok(());
        }
        self.pending_obj = None;
        let agent = dd.agent.clone();
        self.ev_decision(&agent, dd);
        Ok(())
    }

    pub fn resolve_comm(&mut self, p: &Pending, raw: RawCommScores) -> Result<(), String> {
        let Some(open) = &self.pending_obj else {
            return Err(
                "resolve_comm() needs the pending returned by the last run_until_pending()"
                    .to_string(),
            );
        };
        if open.id != p.id || open.kind != PendingKind::Comm {
            return Err("pending mismatch in resolve_comm()".to_string());
        }
        let req = open
            .request
            .clone()
            .ok_or_else(|| "comm pending missing request".to_string())?;
        check_comm_scores(&req, &raw)?;
        let (plan, payload) = learned_plan(&req, &raw, self.payload);
        let mut dd = self.pending_dd.take().unwrap();
        dd.learned = Some(LearnedCommPlan {
            request: req,
            raw,
            plan,
            payload,
        });
        self.pending_obj = None;
        let agent = dd.agent.clone();
        self.ev_decision(&agent, dd);
        Ok(())
    }

    /// Exact `World.rules_comm(p)`: raw comm scores reproducing `comm="rules"` on this snapshot.
    pub fn rules_comm(&self, p: &Pending) -> Result<RawCommScores, String> {
        if p.kind != PendingKind::Comm {
            return Err("rules_comm needs a comm pending".to_string());
        }
        let req = p
            .request
            .as_ref()
            .ok_or_else(|| "comm pending missing request".to_string())?;
        let peers: Vec<Peer> = req
            .recipients
            .iter()
            .map(|r| Peer {
                agent: r.agent.clone(),
                role: r.role.clone(),
                responsibilities: r.responsibilities.clone(),
                holdings: r.holdings.clone(),
                available: r.available,
                load: r.load,
            })
            .collect();
        let allow_delegate = req.message_types.iter().any(|t| t == MSG_DELEGATE);
        let plan = plan_request(
            &req.about.topic,
            req.max_recipients,
            &peers,
            &[],
            allow_delegate,
            CommMode::Rules,
        );
        let mut out = RawCommScores {
            send_gate: vec![0.0, 1.0],
            message_types: vec![0.0; req.message_types.len()],
            recipients: vec![-10.0; req.recipients.len()],
            payload_items: vec![-1.0; req.payload_items.len()],
        };
        let agents: Vec<&str> = req.recipients.iter().map(|r| r.agent.as_str()).collect();
        match plan {
            RequestPlan::NoSend => {}
            RequestPlan::Unavailable => {
                out.send_gate = vec![1.0, 0.0];
                for (i, x) in peers.iter().enumerate() {
                    if score_recipient(&req.about.topic, x, allow_delegate).is_some()
                        && !x.available
                    {
                        out.recipients[i] = 1.0;
                    }
                }
            }
            RequestPlan::Send(selected) => {
                out.send_gate = vec![1.0, 0.0];
                let kind = &selected[0].1;
                out.message_types = req
                    .message_types
                    .iter()
                    .map(|t| if t == kind { 1.0 } else { 0.0 })
                    .collect();
                for (k, (agent, _)) in selected.iter().enumerate() {
                    if let Some(idx) = agents.iter().position(|&a| a == agent.as_str()) {
                        out.recipients[idx] = 1.0 - 0.01 * (k as f32);
                    }
                }
                let t = &self.agents[&p.agent].tasks[&p.task];
                let fi = t.fact_index(&req.about.fact).unwrap();
                let f = &t.facts[fi];
                let dummy_ref = EvidenceRef {
                    hash: [0u8; 32],
                    size: 0,
                    media_type: String::new(),
                    agent: String::new(),
                    shard: String::new(),
                    doc: String::new(),
                    span: None,
                };
                let held: Vec<PayloadItem> = req
                    .payload_items
                    .iter()
                    .map(|x| PayloadItem {
                        fact: x.fact.clone(),
                        reference: dummy_ref.clone(),
                        text: x.text.clone().unwrap_or_default(),
                    })
                    .collect();
                let keys = rule_payload(&f.spec, &held, PayloadMode::Policy);
                for (k, key) in keys.iter().enumerate() {
                    if let Some(idx) = req.payload_items.iter().position(|x| x.fact == *key) {
                        out.payload_items[idx] = 1.0 - 0.01 * (k as f32);
                    }
                }
            }
        }
        Ok(out)
    }

    /// Exact `World.branch_point(continuation, full)`.
    pub fn branch_point(
        &self,
        continuation: PolicyMode,
        full: bool,
    ) -> Result<(WorldSnapshot, DecisionDone), String> {
        if !matches!(continuation, PolicyMode::Rules | PolicyMode::External) {
            return Err("branch_point continuation must be Rules or External".to_string());
        }
        let Some(p) = &self.pending_obj else {
            return Err("branch_point needs an open decision pending".to_string());
        };
        if p.kind != PendingKind::Decision {
            return Err("branch_point needs an open decision pending".to_string());
        }
        let mut w = if full {
            self.clone()
        } else {
            self.light_snapshot().restore()
        };
        let dd = w.pending_dd.take().unwrap();
        w.pending_obj = None;
        w.agents
            .get_mut(&dd.agent)
            .unwrap()
            .inflight
            .remove(&dd.task);
        w.inc_stat("backend_calls", 1);
        if continuation == PolicyMode::Rules {
            w.policy = PolicyMode::Rules;
            let mut events: Vec<QueueEvent> = w.queue.drain().collect();
            for ev in &mut events {
                if let EventPayload::Decision { dd: q, .. } = &mut ev.payload
                    && q.chosen.is_none()
                {
                    let ch = rules_choice(&q.packet, &q.cands);
                    q.chosen = Some(ch);
                    let c = &q.cands[ch];
                    if w.comm == CommMode::Learned
                        && c.kind == REQUEST_INFORMATION
                        && let Some(fact) = c.args.get("fact")
                        && let Some(req) = q.comm_requests.as_ref().and_then(|m| m.get(fact))
                    {
                        q.learned = Some(w.auto_learned(req.clone()));
                    }
                }
            }
            w.queue = BinaryHeap::from(events);
        }
        let snap = if full {
            w.full_snapshot()
        } else {
            w.light_snapshot()
        };
        Ok((snap, dd))
    }

    // ------------------------------------------------------------------ event handlers
    fn ev_input(&mut self, agent: &str, ev: AgentInput) {
        if self.agents.contains_key(agent) {
            self.input(agent, ev);
        }
    }

    fn ev_deliver(&mut self, env: Envelope) {
        let status = if let Some(exp) = env.expires_at_ms
            && exp < UNIX_BASE_MS + self.now
        {
            self.inc_stat("expired", 1);
            "Rejected(Expired)"
        } else if !self.agents.contains_key(&env.recipient) {
            "Rejected(UnknownRecipient)"
        } else {
            self.inc_stat("delivered", 1);
            self.clear_failures(&env, true);
            let recipient = env.recipient.clone();
            self.input(&recipient, AgentInput::Received(Box::new(env.clone())));
            "Accepted"
        };
        self.report_delivery(&env, status);
    }

    fn report_delivery(&mut self, env: &Envelope, status: &str) {
        if status == "Accepted" {
            let elapsed = (self.now as f64) - ((env.sent_at_ms - UNIX_BASE_MS) as f64);
            self.handover = Some(rtt_sample(self.handover, elapsed));
        } else {
            self.clear_failures(env, false);
        }
        self.input(
            &env.sender,
            AgentInput::Delivery {
                msg: env.id,
                to: env.recipient.clone(),
                status: status.to_string(),
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn ev_tool_done(
        &mut self,
        agent: &str,
        job: u64,
        task: &str,
        fact: Option<&str>,
        output: ToolOutput,
        key: ToolKey,
        cached: bool,
    ) {
        if self.cancelled_jobs.remove(&job) {
            return;
        }
        let jk = (task.to_string(), fact.map(ToString::to_string));
        if let Some(a) = self.agents.get_mut(agent)
            && a.jobs.get(&jk).is_some_and(|(jid, _)| *jid == job)
        {
            a.jobs.remove(&jk);
        }
        if !cached && matches!(output, ToolOutput::Hits(_) | ToolOutput::Published(_)) {
            self.ledger.insert(key, output.clone());
        }
        self.input(
            agent,
            AgentInput::ToolDone {
                task: task.to_string(),
                fact: fact.map(ToString::to_string),
                output,
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn ev_fetch_done(
        &mut self,
        agent: &str,
        job: u64,
        task: &str,
        fact: &str,
        hash: [u8; 32],
        ok: bool,
        text: String,
    ) {
        let fk = (task.to_string(), fact.to_string());
        if self.agents[agent].fetches.get(&fk) != Some(&job) {
            return;
        }
        self.agents.get_mut(agent).unwrap().fetches.remove(&fk);
        self.input(
            agent,
            AgentInput::Fetched {
                task: task.to_string(),
                fact: fact.to_string(),
                hash,
                ok,
                text,
            },
        );
    }

    fn is_stale(&self, dd: &DecisionDone) -> bool {
        match self.agents[&dd.agent].tasks.get(&dd.task) {
            None => true,
            Some(live) => !live.is_open() || live.material != dd.material,
        }
    }

    fn ev_decision(&mut self, agent: &str, dd: DecisionDone) {
        self.agents
            .get_mut(agent)
            .unwrap()
            .inflight
            .remove(&dd.task);
        self.inc_stat("backend_calls", 1);
        let live_info = self.agents[agent]
            .tasks
            .get(&dd.task)
            .map(|t| (t.is_open(), t.material));
        let Some((is_open, material)) = live_info else {
            self.after(agent);
            return;
        };
        if !is_open || material != dd.material {
            self.inc_stat("stale_decisions", 1);
            self.trace_decision(&dd, "stale", dd.chosen, None);
            if is_open {
                self.agents
                    .get_mut(agent)
                    .unwrap()
                    .dirty
                    .insert(dd.task.clone());
            }
            self.after(agent);
            return;
        }
        let chosen_idx = dd.chosen.expect("non-external decision must have chosen");
        let action = dd.cands[chosen_idx].clone();
        self.commit_decision(agent, &dd, &action);
    }

    fn watch(&mut self, agent: &str, request: [u8; 16]) {
        let a = self.agents.get_mut(agent).unwrap();
        a.watched.insert(request, self.now);
        a.watch_start.entry(request).or_insert(self.now);
    }

    fn unwatch(&mut self, agent: &str, request: &[u8; 16]) {
        let a = self.agents.get_mut(agent).unwrap();
        a.watched.remove(request);
        a.watch_start.remove(request);
        a.probed.remove(request);
        a.acked_at.remove(request);
        a.idle_seen.remove(request);
        a.quick.remove(request);
    }

    fn waiting(&self, agent: &str, request: &[u8; 16]) -> Option<(String, String, Source)> {
        let a = &self.agents[agent];
        let (task, key) = a.outstanding.get(request)?;
        let t = a.tasks.get(task)?;
        if !t.is_open() {
            return None;
        }
        let src = self.source_cloned(agent, task, key, request)?;
        if src.pending() {
            Some((task.clone(), key.clone(), src))
        } else {
            None
        }
    }

    fn round_trip_timeout(&self) -> f64 {
        let cap = (self.request_timeout_ms as f64) / 5.0;
        let estimate = self
            .round_trip
            .or_else(|| self.handover.map(|(s, v)| (2.0 * s, 2.0 * v)));
        match estimate {
            None => cap,
            Some(est) => rto(est, MIN_ACK_TIMEOUT_MS, cap),
        }
    }

    fn ack_timeout(&self, agent: &str, peer: &str) -> f64 {
        let cap = (self.request_timeout_ms as f64) / 5.0;
        let backed = self.agents[agent]
            .ack_backoff
            .get(peer)
            .map(|(b, _)| *b)
            .unwrap_or(0.0);
        cap.min(self.round_trip_timeout().max(backed))
    }

    fn probe_interval(&self, agent: &str, peer: &str, kind: &str) -> f64 {
        let classic = (self.request_timeout_ms as f64) / 2.0;
        let a = &self.agents[agent];
        let mut estimate = a
            .reply_rtt
            .get(&(peer.to_string(), kind.to_string()))
            .copied();
        if estimate.is_none()
            && self
                .last_loss
                .is_some_and(|ll| self.now.saturating_sub(ll) < self.request_timeout_ms)
        {
            let others: Vec<(f64, f64)> = a
                .reply_rtt
                .iter()
                .filter_map(|((p, _), &e)| if p == peer { Some(e) } else { None })
                .collect();
            if !others.is_empty() {
                return others
                    .into_iter()
                    .map(|e| rto(e, MIN_PROBE_DELAY_MS, classic))
                    .fold(f64::NEG_INFINITY, f64::max);
            }
            estimate = self.reply_times.get(kind).copied();
            if estimate.is_none() && !self.reply_times.is_empty() {
                return self
                    .reply_times
                    .values()
                    .map(|&e| rto(e, MIN_PROBE_DELAY_MS, classic))
                    .fold(f64::NEG_INFINITY, f64::max);
            }
        }
        match estimate {
            None => classic,
            Some(est) => rto(est, MIN_PROBE_DELAY_MS, classic),
        }
    }

    fn probe_due(&self, agent: &str, request: &[u8; 16], last: u64, src: &Source) -> Option<f64> {
        if src.state != ACKED {
            return None;
        }
        let a = &self.agents[agent];
        let p = a.probed.get(request);
        let seen = a.idle_seen.get(request).copied();
        let idle = seen.and_then(|s| {
            if p.is_none_or(|pr| pr.at < s) {
                Some((s as f64) + self.round_trip_timeout())
            } else {
                None
            }
        });
        let quick = a.quick.contains(request) && p.is_none_or(|pr| !pr.working);
        let interval = if quick || (p.is_some() && seen.is_some()) {
            self.round_trip_timeout()
        } else {
            self.probe_interval(agent, &src.to, &src.kind)
        };
        let due = match p {
            None => Some((last as f64) + interval),
            Some(pr) if pr.at_last == last => {
                let d = (pr.at as f64) + (interval / 2.0) * ((1u64 << pr.silent.min(16)) as f64);
                if d >= (last + self.request_timeout_ms) as f64 {
                    None
                } else {
                    Some(d)
                }
            }
            Some(_) => {
                let d = (last as f64) + interval;
                let cap = (a.watch_start[request] as f64) + (self.request_timeout_ms as f64) / 2.0;
                if d > cap { None } else { Some(d) }
            }
        };
        match (idle, due) {
            (None, d) => d,
            (Some(i), None) => Some(i),
            (Some(i), Some(d)) => Some(i.min(d)),
        }
    }

    fn request_deadline(&self, agent: &str, request: &[u8; 16], last: u64) -> f64 {
        let silent = (last + self.request_timeout_ms) as f64;
        let a = &self.agents[agent];
        let p = a.probed.get(request);
        let first = a
            .acked_at
            .get(request)
            .copied()
            .or_else(|| a.watch_start.get(request).copied());
        match (p, first) {
            (Some(pr), Some(f)) if pr.working => {
                silent.max((f as f64) + (self.request_timeout_ms as f64) * 1.5)
            }
            _ => silent,
        }
    }

    fn arm_timers(&mut self, agent: &str) {
        let unacked_vals: Vec<(u64, String)> =
            self.agents[agent].unacked.values().cloned().collect();
        let mut due: Vec<f64> = unacked_vals
            .into_iter()
            .map(|(at, peer)| (at as f64) + self.ack_timeout(agent, &peer))
            .collect();
        let watched_items: Vec<([u8; 16], u64)> = self.agents[agent]
            .watched
            .iter()
            .map(|(&r, &l)| (r, l))
            .collect();
        for (request, last) in watched_items {
            let Some((_, _, src)) = self.waiting(agent, &request) else {
                self.unwatch(agent, &request);
                continue;
            };
            due.push(self.request_deadline(agent, &request, last));
            if src.state == SENT
                && self.agents[agent].unconfirmed.contains_key(&request)
                && !self.available[&src.to]
            {
                let ws = self.agents[agent].watch_start[&request];
                due.push((ws as f64) + self.ack_timeout(agent, &src.to));
            }
            if src.state == ACKED && self.agents[&src.to].load == 0 {
                self.agents
                    .get_mut(agent)
                    .unwrap()
                    .idle_seen
                    .entry(request)
                    .or_insert(self.now);
            } else {
                self.agents
                    .get_mut(agent)
                    .unwrap()
                    .idle_seen
                    .remove(&request);
            }
            if let Some(probe) = self.probe_due(agent, &request, last, &src) {
                due.push(probe);
            }
        }
        let at = if due.is_empty() {
            None
        } else {
            let min_due = due.into_iter().fold(f64::INFINITY, f64::min);
            Some(self.now.max(min_due.ceil() as u64))
        };
        if self.agents[agent].timer_at != at {
            self.agents.get_mut(agent).unwrap().timer_at = at;
            if let Some(t) = at {
                self.push_event(t, EventPayload::Check(agent.to_string()));
            }
        }
    }

    fn ev_check(&mut self, agent: &str) {
        self.agents.get_mut(agent).unwrap().timer_at = None;
        self.check_timeouts(agent);
        let peers = self.agent_order.clone();
        for peer in peers {
            self.arm_timers(&peer);
        }
    }

    fn check_timeouts(&mut self, agent: &str) {
        let now = self.now;
        let req_to = self.request_timeout_ms;
        self.agents
            .get_mut(agent)
            .unwrap()
            .late_acks
            .retain(|_, (sent_at, _)| now.saturating_sub(*sent_at) < req_to);

        let unacked_items: Vec<([u8; 16], u64, String)> = self.agents[agent]
            .unacked
            .iter()
            .map(|(&r, (at, peer))| (r, *at, peer.clone()))
            .collect();
        let mut expired = Vec::new();
        for (request, at, peer) in unacked_items {
            let interval = self.ack_timeout(agent, &peer);
            if (at as f64) + interval <= (now as f64) {
                expired.push((request, at, peer, interval));
            }
        }
        for (request, at, peer, interval) in expired {
            {
                let a = self.agents.get_mut(agent).unwrap();
                a.unacked.remove(&request);
                let update_backoff = match a.ack_backoff.get(&peer) {
                    None => true,
                    Some(&(_, loss_at)) => (loss_at as f64) + interval <= (now as f64),
                };
                if update_backoff {
                    a.ack_backoff.insert(
                        peer.clone(),
                        ((interval * 2.0).min((req_to as f64) / 5.0), now),
                    );
                }
                a.late_acks.insert(request, (at, peer));
            }
            self.last_loss = Some(now);
            if self.agents[agent].corrections.contains_key(&request) {
                self.input(agent, AgentInput::CorrectionLost { msg: request });
            } else if let Some((task, key, src)) = self.waiting(agent, &request)
                && matches!(src.state.as_str(), SENT | SRC_STALLED)
            {
                self.unwatch(agent, &request);
                self.input(
                    agent,
                    AgentInput::RequestLost {
                        task,
                        fact: key,
                        request,
                    },
                );
            }
        }

        let watched_keys: Vec<[u8; 16]> = self.agents[agent].watched.keys().copied().collect();
        for request in watched_keys {
            let Some((task, key, src)) = self.waiting(agent, &request) else {
                self.unwatch(agent, &request);
                continue;
            };
            if src.state == SENT
                && self.agents[agent].unconfirmed.contains_key(&request)
                && !self.available[&src.to]
            {
                let ws = self.agents[agent].watch_start[&request];
                if (ws as f64) + self.ack_timeout(agent, &src.to) <= (now as f64) {
                    self.input(
                        agent,
                        AgentInput::RequestStalled {
                            task,
                            fact: key,
                            request,
                        },
                    );
                }
            }
        }

        let watched_pairs: Vec<([u8; 16], u64)> = self.agents[agent]
            .watched
            .iter()
            .map(|(&r, &l)| (r, l))
            .collect();
        for (request, last) in watched_pairs {
            let Some((task, _, src)) = self.waiting(agent, &request) else {
                continue;
            };
            if let Some(due) = self.probe_due(agent, &request, last, &src)
                && due <= (now as f64)
            {
                let a = self.agents.get_mut(agent).unwrap();
                match a.probed.get_mut(&request) {
                    None => {
                        a.probed.insert(
                            request,
                            Probe {
                                at_last: last,
                                at: now,
                                silent: 0,
                                working: false,
                            },
                        );
                    }
                    Some(prev) => {
                        prev.silent = if prev.at_last == last {
                            prev.silent + 1
                        } else {
                            0
                        };
                        prev.at_last = last;
                        prev.at = now;
                    }
                }
                self.input(agent, AgentInput::StatusProbe { task, request });
            }
        }

        let watched_pairs2: Vec<([u8; 16], u64)> = self.agents[agent]
            .watched
            .iter()
            .map(|(&r, &l)| (r, l))
            .collect();
        for (request, last) in watched_pairs2 {
            if self.request_deadline(agent, &request, last) <= (now as f64) {
                let waiting = self.waiting(agent, &request);
                self.unwatch(agent, &request);
                if let Some((task, key, _)) = waiting {
                    self.input(
                        agent,
                        AgentInput::TimedOut {
                            task,
                            fact: key,
                            request,
                        },
                    );
                }
            }
        }
    }

    fn ev_action(&mut self, i: usize) {
        let act = self.scn_events[i].action.clone();
        match act {
            Action::UpdateDocument { shard, doc, text } => {
                let Some(s) = self.shards.get_mut(&shard) else {
                    return;
                };
                let media = s
                    .docs
                    .get(&doc)
                    .map(|d| d.1.clone())
                    .unwrap_or_else(|| "text/plain".to_string());
                let data = text.as_bytes().to_vec();
                let h = content_hash(&data);
                self.artifacts.entry(h).or_insert(data);
                s.revision += 1;
                let old = s.docs.get(&doc).map(|d| d.0);
                s.docs.insert(doc.clone(), (h, media, text));
                let owner = s.owner.clone();
                self.input(&owner, AgentInput::DocUpdated { shard, doc, old });
            }
            Action::CancelTask { agent, task } => {
                if self.agents.contains_key(&agent) {
                    self.input(
                        &agent,
                        AgentInput::Cancel {
                            task,
                            reason: "cancelled by scenario".to_string(),
                        },
                    );
                }
            }
            Action::AssignTask { task } => {
                if let Some(t) = self.tasks_eff.get(&task).cloned() {
                    let spec = task_spec_from_scenario(&t);
                    self.input(&t.assignee, AgentInput::Assigned(spec));
                }
            }
            Action::UpdateTask {
                task,
                question,
                facts,
                answer_template,
                expected,
            } => {
                let Some(mut t) = self.tasks_eff.get(&task).cloned() else {
                    return;
                };
                t.question = question;
                if let Some(f) = facts {
                    t.facts = f;
                }
                if let Some(at) = answer_template {
                    t.answer_template = at;
                }
                if let Some(exp) = expected {
                    t.expected = exp;
                }
                let assignee = t.assignee.clone();
                let spec = task_spec_from_scenario(&t);
                self.tasks_eff.insert(task, t);
                self.input(&assignee, AgentInput::TaskUpdated(spec));
            }
        }
    }

    // ------------------------------------------------------------------ outbound worker
    fn outgoing_due(&self, env: &Envelope, delay: u64) -> u64 {
        let mut due = self.now + delay;
        if let Some(exp) = env.expires_at_ms {
            let exp_rel = exp.saturating_sub(UNIX_BASE_MS) + 1;
            due = due.min(self.now.max(exp_rel));
        }
        due
    }

    fn enqueue(&mut self, env: Envelope) {
        if self.ivs.is_empty() {
            let due = self.outgoing_due(&env, self.link_ms);
            self.push_event(due, EventPayload::Deliver(Box::new(env)));
            return;
        }
        let r = env.recipient.clone();
        self.outq
            .entry(r.clone())
            .or_default()
            .push_back((env, false));
        if !self.out_busy.contains(&r) && !self.collecting.contains_key(&r) {
            self.out_busy.insert(r.clone());
            self.push_event(self.now, EventPayload::Out(r));
        }
    }

    fn trace_intervention(&mut self, action: &str, env: &Envelope) {
        if let Some(te) = &mut self.trace_events {
            te.push(json!({
                "event": "intervention",
                "action": action,
                "from": env.sender,
                "to": env.recipient,
                "kind": env.body.kind(),
                "msg": msg_short(&env.id),
                "t_ms": self.now,
            }));
        }
    }

    fn clear_failures(&mut self, env: &Envelope, delivered: bool) {
        let peers: Vec<String> = self.unavailable_by.keys().cloned().collect();
        for peer in peers {
            let should_clear = if let Some(reqs) = self.unavailable_by.get_mut(&peer) {
                reqs.remove(&env.id);
                reqs.is_empty() || (delivered && (peer == env.sender || peer == env.recipient))
            } else {
                false
            };
            if should_clear {
                self.unavailable_by.remove(&peer);
                self.available.insert(peer, true);
            }
        }
    }

    fn withdraw(&mut self, env: Envelope) {
        self.withdrawn.insert(env.id);
        if self.out_active.get(&env.recipient) == Some(&env.id) {
            self.out_active.remove(&env.recipient);
            self.push_event(self.now, EventPayload::Out(env.recipient.clone()));
        }
        self.report_delivery(&env, "Rejected(Expired)");
    }

    fn ev_out(&mut self, r: &str) {
        if self.out_active.contains_key(r) {
            return;
        }
        loop {
            let item = if let Some(b) = self.outbatch.get_mut(r)
                && let Some(it) = b.pop_front()
            {
                it
            } else if let Some(c) = self.outq.get_mut(r)
                && let Some(it) = c.pop_front()
            {
                it
            } else {
                self.out_busy.remove(r);
                return;
            };
            let (env, shuffled) = item;
            if self.withdrawn.remove(&env.id) {
                continue;
            }
            if !shuffled && let Some((win_ms, kinds)) = self.ivs.shuffle_window(env.body.kind()) {
                self.collecting.insert(r.to_string(), ((env, false), kinds));
                self.out_busy.remove(r);
                self.push_event(self.now + win_ms, EventPayload::OutWindow(r.to_string()));
                return;
            }
            if self.ivs.should_drop(env.body.kind(), &env.id) {
                self.inc_stat("intervention_dropped", 1);
                self.trace_intervention("drop", &env);
                self.report_delivery(&env, "Accepted");
                continue;
            }
            let d = self.ivs.delay(env.body.kind());
            if d > 0 {
                self.inc_stat("intervention_delayed", 1);
                self.trace_intervention("delay", &env);
                self.out_active.insert(r.to_string(), env.id);
                let due = self.outgoing_due(&env, d);
                self.push_event(
                    due,
                    EventPayload::OutAttempt {
                        recipient: r.to_string(),
                        env: Box::new(env),
                        backoff: RETRY_BACKOFF_MS,
                    },
                );
                return;
            }
            if !self.attempt(r, env, RETRY_BACKOFF_MS) {
                return;
            }
        }
    }

    fn ev_out_window(&mut self, r: &str) {
        let Some((first, kinds)) = self.collecting.remove(r) else {
            return;
        };
        let mut batch = vec![first];
        if let Some(chan) = self.outq.get_mut(r) {
            batch.extend(chan.drain(..));
        }
        let first_id = batch[0].0.id;
        let matching: Vec<bool> = batch
            .iter()
            .map(|(e, _)| kinds.iter().any(|k| k == e.body.kind()))
            .collect();
        let (mut permuted, moved) = self.ivs.shuffle(&batch, &matching, &first_id);
        if moved > 0 {
            self.inc_stat("intervention_reordered", moved as u64);
            let sample_env = permuted[0].0.clone();
            self.trace_intervention("shuffle", &sample_env);
        }
        for (_, shuf) in &mut permuted {
            *shuf = true;
        }
        self.outbatch
            .entry(r.to_string())
            .or_default()
            .extend(permuted);
        self.out_busy.insert(r.to_string());
        self.ev_out(r);
    }

    fn ev_out_attempt(&mut self, r: &str, env: Envelope, backoff: u64) {
        self.out_active.remove(r);
        if self.attempt(r, env, backoff) {
            self.ev_out(r);
        }
    }

    fn ev_out_ready(&mut self, r: &str, _env: Envelope) {
        self.out_active.remove(r);
        self.ev_out(r);
    }

    fn attempt(&mut self, r: &str, env: Envelope, backoff: u64) -> bool {
        if let Some(exp) = env.expires_at_ms
            && exp < UNIX_BASE_MS + self.now
        {
            self.inc_stat("expired", 1);
            self.report_delivery(&env, "Rejected(Expired)");
            return true;
        }
        if let Some(down) = self.ivs.peer_down(&env.sender, &env.recipient, self.now) {
            self.inc_stat("intervention_peer_down", 1);
            self.inc_stat("retries", 1);
            self.unavailable_by
                .setdefault(down.clone(), HashSet::new())
                .insert(env.id);
            self.available.insert(down, false);
            self.trace_intervention("peer-down", &env);
            self.out_active.insert(r.to_string(), env.id);
            let due = self.outgoing_due(&env, backoff);
            self.push_event(
                due,
                EventPayload::OutAttempt {
                    recipient: r.to_string(),
                    env: Box::new(env),
                    backoff: (backoff * 2).min(MAX_RETRY_BACKOFF_MS),
                },
            );
            return false;
        }
        self.out_active.insert(r.to_string(), env.id);
        let due = self.outgoing_due(&env, self.link_ms);
        self.push_event(due, EventPayload::Deliver(Box::new(env.clone())));
        self.push_event(
            due,
            EventPayload::OutReady {
                recipient: r.to_string(),
                env: Box::new(env),
            },
        );
        false
    }

    // ------------------------------------------------------------------ agent loop
    fn input(&mut self, agent: &str, ev: AgentInput) {
        if let AgentInput::Received(ref env) = ev {
            self.on_receipt(agent, env);
        }
        self.commit(agent, ev);
        self.after(agent);
    }

    fn after(&mut self, agent: &str) {
        self.schedule(agent);
        self.ensure_liveness(agent);
        let open_count = self.agents[agent]
            .tasks
            .values()
            .filter(|t| t.status == OPEN)
            .count();
        self.agents.get_mut(agent).unwrap().load = open_count;
        let peers = self.agent_order.clone();
        for peer in peers {
            self.arm_timers(&peer);
        }
    }

    pub fn budget_used(&self) -> u64 {
        self.stats["backend_calls"] + self.stats["events_ingested"]
    }

    pub fn budget_exhausted(&self) -> bool {
        self.budget.is_some_and(|b| self.budget_used() >= b)
    }

    fn peers(&self) -> Vec<Peer> {
        self.agents
            .values()
            .map(|x| Peer {
                agent: x.id.clone(),
                role: x.role.clone(),
                responsibilities: x.responsibilities.clone(),
                holdings: x.holdings.clone(),
                available: self.available[&x.id],
                load: x.load,
            })
            .collect()
    }

    fn view(&self, agent: &str) -> View {
        let a = &self.agents[agent];
        View {
            me: a.id.clone(),
            holdings: a.holdings.clone(),
            has_shard: a.shard.is_some(),
            peers: self.peers(),
            idle_streak: 0,
        }
    }

    fn memory_summary(&self, agent: &str, question: &str) -> String {
        if self.memory != MemoryMode::Deterministic {
            return String::new();
        }
        let a = &self.agents[agent];
        let mut parts = Vec::new();
        for tok in det_tokens(question) {
            let n = a.features.get(&tok).copied().unwrap_or(0);
            if n > 0 {
                parts.push(format!("{tok}x{n}"));
            }
        }
        parts.join(" ")
    }

    fn schedule(&mut self, agent: &str) {
        if self.budget_exhausted() {
            let a = self.agents.get_mut(agent).unwrap();
            a.dirty.clear();
            a.deferred.clear();
            return;
        }
        {
            let now = self.now;
            let a = self.agents.get_mut(agent).unwrap();
            let due_deferred: Vec<String> = a
                .deferred
                .iter()
                .filter_map(|(tid, &at)| if at <= now { Some(tid.clone()) } else { None })
                .collect();
            for tid in due_deferred {
                a.deferred.remove(&tid);
                a.dirty.insert(tid);
            }
        }
        let ready: Vec<String> = {
            let a = &self.agents[agent];
            a.dirty
                .iter()
                .filter(|tid| !a.inflight.contains(*tid))
                .cloned()
                .collect()
        };
        if ready.is_empty() {
            return;
        }
        let mut view_opt: Option<View> = None;
        for tid in ready {
            self.agents.get_mut(agent).unwrap().dirty.remove(&tid);
            let is_open = self.agents[agent]
                .tasks
                .get(&tid)
                .is_some_and(Task::is_open);
            if !is_open {
                continue;
            }
            let view = view_opt.get_or_insert_with(|| self.view(agent));
            view.idle_streak = self.agents[agent]
                .idle_streak
                .get(&tid)
                .copied()
                .unwrap_or(0);
            let t = &self.agents[agent].tasks[&tid];
            let cands = candidates(t, view, self.comm, self.rust_parity_defer);
            let mem = self.memory_summary(agent, &t.question);
            let pkt = packet(t, view, &mem);
            let chosen = match self.policy {
                PolicyMode::DeterministicTest => {
                    Some(det_choice(&pkt, &cands, &self.agents[agent].chain))
                }
                PolicyMode::Rules => Some(rules_choice(&pkt, &cands)),
                PolicyMode::External => None,
            };
            let mut dd = DecisionDone {
                agent: agent.to_string(),
                task: tid.clone(),
                material: t.material,
                snapshot: self.agents[agent].offset,
                packet: pkt.clone(),
                cands: cands.clone(),
                chosen,
                t_ms: self.now,
                comm_requests: None,
                learned: None,
            };
            if self.comm == CommMode::Learned {
                let mut reqs = BTreeMap::new();
                for c in &cands {
                    if c.kind == REQUEST_INFORMATION
                        && let Some(fk) = c.args.get("fact")
                        && let Some(fi) = t.fact_index(fk)
                    {
                        reqs.insert(fk.clone(), comm_request(t, &t.facts[fi], view, &pkt));
                    }
                }
                if let Some(ch) = chosen
                    && cands[ch].kind == REQUEST_INFORMATION
                    && let Some(fk) = cands[ch].args.get("fact")
                    && let Some(req) = reqs.get(fk)
                {
                    dd.learned = Some(self.auto_learned(req.clone()));
                }
                dd.comm_requests = Some(reqs);
            }
            self.agents
                .get_mut(agent)
                .unwrap()
                .inflight
                .insert(tid.clone());
            self.push_event(
                self.now,
                EventPayload::Decision {
                    agent: agent.to_string(),
                    dd: Box::new(dd),
                },
            );
        }
    }

    fn auto_learned(&self, request: CommRequest) -> LearnedCommPlan {
        let raw = det_comm_scores(&request);
        let (plan, payload) = learned_plan(&request, &raw, self.payload);
        LearnedCommPlan {
            request,
            raw,
            plan,
            payload,
        }
    }

    fn backoff(&mut self, agent: &str, task: &str) -> u64 {
        let a = self.agents.get_mut(agent).unwrap();
        let streak = a.idle_streak.get(task).copied().unwrap_or(0);
        a.idle_streak.insert(task.to_string(), streak + 1);
        (DEFER_MS.saturating_mul(1u64 << streak.min(16))).min(MAX_IDLE_BACKOFF_MS)
    }

    fn ensure_liveness(&mut self, agent: &str) {
        if self.budget_exhausted() {
            return;
        }
        let tids: Vec<String> = {
            let a = &self.agents[agent];
            a.tasks
                .iter()
                .filter_map(|(tid, t)| {
                    if !t.is_open()
                        || t.has_pending_work()
                        || a.inflight.contains(tid)
                        || a.dirty.contains(tid)
                        || a.deferred.contains_key(tid)
                    {
                        None
                    } else {
                        Some(tid.clone())
                    }
                })
                .collect()
        };
        for tid in tids {
            let streak = self.agents[agent]
                .idle_streak
                .get(&tid)
                .copied()
                .unwrap_or(0);
            let delay = self.backoff(agent, &tid);
            self.agents
                .get_mut(agent)
                .unwrap()
                .deferred
                .insert(tid.clone(), self.now + delay);
            self.push_event(self.now + delay, EventPayload::Wake(agent.to_string()));
            self.inc_stat("liveness_redecisions", 1);
            if let Some(te) = &mut self.trace_events {
                let last = self.agents[agent].last_choice.get(&tid).cloned();
                te.push(json!({
                    "event": "liveness_redecision",
                    "agent": agent,
                    "task": tid,
                    "last_choice": last.as_ref().map(|(k, _)| k.as_str()),
                    "last_valid": last.as_ref().map(|(_, v)| *v),
                    "delay_ms": delay,
                    "streak": streak,
                    "t_ms": self.now,
                }));
            }
        }
    }

    pub fn commit_decision(&mut self, agent: &str, dd: &DecisionDone, action: &CandidateAction) {
        let learned = self.learned_for(dd, action);
        let resolution = if let Some(ref l) = learned {
            self.resolve_learned(agent, &dd.task, action, l)
        } else {
            self.resolve_rules(agent, &dd.task, action)
        };
        self.counters.steps += 1;
        self.inc_stat("decisions", 1);
        let idx = dd.cands.iter().position(|c| c == action);
        let comm = self.comm_trace(action, learned.as_ref(), &resolution);
        self.trace_decision(dd, "committed", idx, comm);
        self.commit(
            agent,
            AgentInput::Committed {
                task: dd.task.clone(),
                action: action.clone(),
                resolution,
            },
        );
        self.after(agent);
    }

    fn learned_for(&self, dd: &DecisionDone, action: &CandidateAction) -> Option<LearnedCommPlan> {
        if self.comm != CommMode::Learned || action.kind != REQUEST_INFORMATION {
            return None;
        }
        if let Some(ref l) = dd.learned
            && let Some(ch) = dd.chosen
            && &dd.cands[ch] == action
        {
            return Some(l.clone());
        }
        let fact = action.args.get("fact")?;
        let req = dd.comm_requests.as_ref()?.get(fact)?;
        Some(self.auto_learned(req.clone()))
    }

    fn comm_trace(
        &self,
        action: &CandidateAction,
        learned: Option<&LearnedCommPlan>,
        resolution: &Resolution,
    ) -> Option<CommTrace> {
        let sent = match resolution {
            Resolution::Send {
                recipients,
                payload,
            } => Some(CommSentTrace {
                recipients: recipients
                    .iter()
                    .map(|(x, k)| (x.clone(), request_kind_trace_name(k).to_string()))
                    .collect(),
                payload: payload.clone(),
            }),
            _ => None,
        };
        if let Some(l) = learned {
            let scores = CommTraceScores {
                send_gate: trace_scores(&l.raw.send_gate),
                message_types: trace_scores(&l.raw.message_types),
                recipients: trace_scores(&l.raw.recipients),
                payload_items: trace_scores(&l.raw.payload_items),
            };
            return Some(CommTrace {
                policy: "learned".to_string(),
                request: Some(l.request.clone()),
                scores: Some(scores),
                plan: l.plan.as_ref().map(|p| {
                    p.iter()
                        .map(|(x, k)| (x.clone(), request_kind_trace_name(k).to_string()))
                        .collect()
                }),
                payload: l.payload.clone(),
                sent,
            });
        }
        if action.kind != REQUEST_INFORMATION {
            return None;
        }
        Some(CommTrace {
            policy: self.comm.trace_name().to_string(),
            request: None,
            scores: None,
            plan: sent.as_ref().map(|s| s.recipients.clone()),
            payload: sent.as_ref().map(|s| s.payload.clone()).unwrap_or_default(),
            sent,
        })
    }

    fn trace_decision(
        &mut self,
        dd: &DecisionDone,
        outcome: &str,
        chosen: Option<usize>,
        comm: Option<CommTrace>,
    ) {
        if let Some(td) = &mut self.trace_decisions {
            td.push(DecisionRecord {
                agent: dd.agent.clone(),
                task: dd.task.clone(),
                snapshot: SnapshotRef {
                    epoch: 0,
                    offset: dd.snapshot,
                },
                packet: dd.packet.clone(),
                candidates: dd.cands.clone(),
                chosen,
                communication: comm,
                outcome: outcome.to_string(),
                t_ms: Some(dd.t_ms),
            });
        }
    }

    // ------------------------------------------------------------------ commit
    fn render_input(&self, ev: &AgentInput) -> (String, String) {
        match ev {
            AgentInput::Assigned(s) => {
                let keys: Vec<String> = s.facts.iter().map(|f| f.key.clone()).collect();
                render_assigned(&s.id, &s.question, &keys)
            }
            AgentInput::TaskUpdated(s) => {
                let keys: Vec<String> = s.facts.iter().map(|f| f.key.clone()).collect();
                render_task_updated(&s.id, &s.question, &keys)
            }
            AgentInput::Received(env) => render_received(env),
            AgentInput::Committed { task, action, .. } => {
                render_committed(task, &action.kind, &action.args)
            }
            AgentInput::Delivery { msg, to, status } => render_delivery(msg, to, status),
            AgentInput::ToolDone { task, fact, output } => {
                render_tool_done(task, fact.as_deref(), output)
            }
            AgentInput::ToolAborted { task, fact } => render_tool_aborted(task, fact.as_deref()),
            AgentInput::Fetched {
                task,
                fact,
                ok,
                text,
                ..
            } => render_fetched(task, fact, *ok, text),
            AgentInput::DocUpdated { shard, doc, .. } => render_doc_updated(shard, doc),
            AgentInput::Cancel { task, reason } => render_cancel(task, reason),
            AgentInput::TimedOut {
                task,
                fact,
                request,
            } => render_request_timeout(task, fact, request),
            AgentInput::RequestLost {
                task,
                fact,
                request,
            } => (
                "request.lost".to_string(),
                format!(
                    "task {task} fact {fact}: {} was not acknowledged",
                    msg_short(request)
                ),
            ),
            AgentInput::RequestStalled {
                task,
                fact,
                request,
            } => (
                "request.stalled".to_string(),
                format!(
                    "task {task} fact {fact}: {} not delivered yet, peer unreachable",
                    msg_short(request)
                ),
            ),
            AgentInput::StatusProbe { task, request } => (
                "request.status".to_string(),
                format!(
                    "task {task}: asked for the status of {}",
                    msg_short(request)
                ),
            ),
            AgentInput::CorrectionLost { msg } => (
                "correction.lost".to_string(),
                format!("correction {} was not acknowledged", msg_short(msg)),
            ),
        }
    }

    fn commit(&mut self, agent: &str, ev: AgentInput) {
        let (offset, epoch) = {
            let a = self.agents.get_mut(agent).unwrap();
            let o = a.offset;
            a.offset += 1;
            (o, a.epoch)
        };
        self.last_active = self.now;
        self.inc_stat("events_ingested", 1);
        let need_text = self.streams.is_some()
            || self.policy == PolicyMode::DeterministicTest
            || self.memory == MemoryMode::Deterministic;
        if need_text {
            let (kind, raw_text) = self.render_input(&ev);
            let text = truncate(&raw_text, MAX_EVENT_BYTES);
            if self.policy == PolicyMode::DeterministicTest
                || self.memory == MemoryMode::Deterministic
            {
                self.det_ingest(agent, offset, &kind, &text);
            }
            if let Some(streams) = &mut self.streams {
                let latent_from = match &ev {
                    AgentInput::Received(env)
                        if matches!(
                            env.body.kind(),
                            "finding"
                                | "delegate"
                                | "evidence_request"
                                | "evidence_response"
                                | "result"
                        ) =>
                    {
                        Some((env.sender.clone(), env.origin_offset))
                    }
                    _ => None,
                };
                if let Some(s) = streams.get_mut(agent) {
                    s.push(StreamRecord {
                        offset,
                        kind: kind.clone(),
                        text: text.clone(),
                        latent_from,
                    });
                }
            }
            if let Some(ti) = &mut self.trace_ingest {
                ti.push(IngestRecord {
                    agent: agent.to_string(),
                    epoch,
                    offset,
                    kind,
                    text,
                    t_ms: Some(self.now),
                });
            }
        }
        self.apply(agent, ev);
        self.run_effects(agent);
    }

    fn det_ingest(&mut self, agent: &str, offset: u64, kind: &str, text: &str) {
        let a = self.agents.get_mut(agent).unwrap();
        let mut hasher = blake3::Hasher::new();
        hasher.update(&a.chain);
        hasher.update(&offset.to_le_bytes());
        hasher.update(kind.as_bytes());
        hasher.update(b"\0");
        hasher.update(text.as_bytes());
        a.chain = *hasher.finalize().as_bytes();
        for tok in det_tokens(kind).into_iter().chain(det_tokens(text)) {
            if let Some(cnt) = a.features.get_mut(&tok) {
                *cnt += 1;
            } else if a.features.len() < MAX_FEATURES {
                a.features.insert(tok, 1);
            }
        }
    }

    fn run_effects(&mut self, agent: &str) {
        let effects = std::mem::take(&mut self.effects);
        for e in effects {
            match e {
                Effect::Send(env) => self.enqueue(*env),
                Effect::Withdraw(env) => self.withdraw(*env),
                Effect::Input(ev) => self.push_event(
                    self.now,
                    EventPayload::Input {
                        agent: agent.to_string(),
                        ev,
                    },
                ),
                Effect::Tool { task, fact, call } => {
                    self.start_tool(agent, &task, fact.as_deref(), call)
                }
                Effect::Fetch {
                    task,
                    fact,
                    reference,
                } => self.start_fetch(agent, &task, &fact, reference),
                Effect::CancelTask(task) => {
                    self.cancel_jobs(agent, &task, None, true);
                    self.agents
                        .get_mut(agent)
                        .unwrap()
                        .fetches
                        .retain(|(t, _), _| t != &task);
                }
                Effect::AbortLocal { task, fact } => {
                    self.cancel_jobs(agent, &task, Some(&fact), false);
                }
                Effect::AbortFetch { task, fact } => {
                    self.agents
                        .get_mut(agent)
                        .unwrap()
                        .fetches
                        .remove(&(task, fact));
                }
                Effect::Watch(req) => self.watch(agent, req),
                Effect::Emit(ev) => self.on_runtime_event(ev),
            }
        }
    }

    // ------------------------------------------------------------------ node services
    fn start_tool(&mut self, agent: &str, task: &str, fact: Option<&str>, call: ToolCall) {
        let tool_name = match &call {
            ToolCall::Search { .. } => "search_shard",
            ToolCall::Publish { .. } => "publish_report",
        };
        self.on_runtime_event(RuntimeEvent::ToolStarted {
            agent: agent.to_string(),
            tool: tool_name.to_string(),
        });
        self.counters.compute += 1;
        let key = match &call {
            ToolCall::Search {
                shard_id,
                revision,
                spec,
                context,
                max_hits,
            } => ToolKey::Search {
                task: task.to_string(),
                shard_id: shard_id.clone(),
                revision: *revision,
                fact_key: spec.key.clone(),
                fact_topic: spec.topic.clone(),
                fact_query: spec.query.clone(),
                fact_needs: spec.needs.clone(),
                context: context.clone(),
                max_hits: *max_hits,
            },
            ToolCall::Publish { task_id, answer } => ToolKey::Publish {
                task: task.to_string(),
                task_id: task_id.clone(),
                answer: answer.clone(),
            },
        };
        let (output, due, cached) = if let Some(cached_out) = self.ledger.get(&key).cloned() {
            (cached_out, self.now, true)
        } else {
            match call {
                ToolCall::Search {
                    shard_id,
                    revision,
                    spec,
                    context,
                    max_hits,
                } => match self.shards.get(&shard_id) {
                    None => (
                        ToolOutput::Failed(format!("unknown shard {shard_id}")),
                        self.now,
                        false,
                    ),
                    Some(s) if s.revision != revision => {
                        (ToolOutput::StaleRevision, self.now, false)
                    }
                    Some(s) => {
                        let (query, missing) = resolve_query(&spec, |need| {
                            for (k, text) in &context {
                                if k == &need.0
                                    && let Some(v) = extract_value(&need.1, &need.2, text)
                                {
                                    return Some(v);
                                }
                            }
                            find_value(&s.docs, &need.1, &need.2)
                        });
                        match query {
                            None => (ToolOutput::Unresolved(missing), self.now, false),
                            Some(q) => {
                                let hits = search_documents(&s.owner, &s.id, &s.docs, &q, max_hits);
                                (ToolOutput::Hits(hits), self.now + s.latency_ms, false)
                            }
                        }
                    }
                },
                ToolCall::Publish { .. } => (ToolOutput::Published(true), self.now, false),
            }
        };
        self.next_job += 1;
        let job_id = self.next_job;
        self.agents.get_mut(agent).unwrap().jobs.insert(
            (task.to_string(), fact.map(ToString::to_string)),
            (job_id, due),
        );
        self.push_event(
            due,
            EventPayload::ToolDone {
                agent: agent.to_string(),
                job: job_id,
                task: task.to_string(),
                fact: fact.map(ToString::to_string),
                output,
                key,
                cached,
            },
        );
    }

    fn cancel_jobs(&mut self, agent: &str, task: &str, fact: Option<&str>, all_facts: bool) {
        let mut matches: Vec<((String, Option<String>), u64, u64)> = self.agents[agent]
            .jobs
            .iter()
            .filter_map(|((t, f), &(job, due))| {
                if t == task && (all_facts || f.as_deref() == fact) {
                    Some(((t.clone(), f.clone()), job, due))
                } else {
                    None
                }
            })
            .collect();
        matches.sort_by_key(|(_, job, _)| *job);
        for (jk, job, due) in matches {
            if due <= self.now {
                continue;
            }
            self.agents.get_mut(agent).unwrap().jobs.remove(&jk);
            self.cancelled_jobs.insert(job);
            self.inc_stat("tools_aborted", 1);
            self.push_event(
                self.now,
                EventPayload::Input {
                    agent: agent.to_string(),
                    ev: Box::new(AgentInput::ToolAborted {
                        task: jk.0,
                        fact: jk.1,
                    }),
                },
            );
        }
    }

    fn start_fetch(&mut self, agent: &str, task: &str, fact: &str, reference: EvidenceRef) {
        self.counters.compute += 1;
        let (ok, text) = match self.artifacts.get(&reference.hash) {
            Some(data) => extract_span(&reference, data),
            None => (false, "artifact not found".to_string()),
        };
        self.next_job += 1;
        let job_id = self.next_job;
        self.agents
            .get_mut(agent)
            .unwrap()
            .fetches
            .insert((task.to_string(), fact.to_string()), job_id);
        self.push_event(
            self.now + self.fetch_ms,
            EventPayload::FetchDone {
                agent: agent.to_string(),
                job: job_id,
                task: task.to_string(),
                fact: fact.to_string(),
                hash: reference.hash,
                ok,
                text,
            },
        );
    }

    fn on_runtime_event(&mut self, ev: RuntimeEvent) {
        match ev {
            RuntimeEvent::TaskCompleted {
                agent,
                task,
                is_root,
            } => {
                self.task_done_at
                    .insert((agent.clone(), task.clone()), self.now);
                self.inc_stat("tasks_completed", 1);
                if is_root {
                    self.root_done_at.insert(task.clone(), self.now);
                    self.fire(|tr| {
                        matches!(
                            tr,
                            Trigger::TaskCompleted {
                                agent: a,
                                task: t
                            } if a == &agent && t == &task
                        )
                    });
                }
            }
            RuntimeEvent::FactKnown { agent, fact } => {
                self.fire(|tr| {
                    matches!(
                        tr,
                        Trigger::FactKnown {
                            agent: a,
                            fact: f
                        } if a == &agent && f == &fact
                    )
                });
            }
            RuntimeEvent::EvidenceFetched { agent, fact } => {
                self.inc_stat("evidence_fetched", 1);
                self.fire(|tr| {
                    matches!(
                        tr,
                        Trigger::EvidenceFetched {
                            agent: a,
                            fact: f
                        } if a == &agent && f == &fact
                    )
                });
            }
            RuntimeEvent::ToolStarted { agent, tool } => {
                self.fire(|tr| {
                    matches!(
                        tr,
                        Trigger::ToolStarted {
                            agent: a,
                            tool: tl
                        } if a == &agent && tl == &tool
                    )
                });
            }
            RuntimeEvent::Superseded { agent, task, fact } => {
                let keys = self.superseded.entry((agent, task)).or_default();
                if !keys.contains(&fact) {
                    keys.push(fact);
                }
            }
        }
    }

    fn fire<F: Fn(&Trigger) -> bool>(&mut self, pred: F) {
        let mut to_fire = Vec::new();
        for (i, e) in self.scn_events.iter().enumerate() {
            if !self.fired[i] && pred(&e.trigger) {
                self.fired[i] = true;
                to_fire.push(i);
            }
        }
        for i in to_fire {
            self.push_event(self.now + self.driver_ms, EventPayload::Action(i));
        }
    }

    // ------------------------------------------------------------------ state machine helpers
    fn mark(&mut self, agent: &str, task: &str) {
        let a = self.agents.get_mut(agent).unwrap();
        a.idle_streak.remove(task);
        if let Some(t) = a.tasks.get_mut(task) {
            t.material += 1;
            if t.is_open() {
                a.dirty.insert(task.to_string());
            }
        }
    }

    fn add_task(&mut self, agent: &str, task: Task) {
        let a = self.agents.get_mut(agent).unwrap();
        a.dirty.insert(task.id.clone());
        a.tasks.insert(task.id.clone(), task);
    }

    fn source_cloned(
        &self,
        agent: &str,
        task: &str,
        key: &str,
        request: &[u8; 16],
    ) -> Option<Source> {
        let t = self.agents[agent].tasks.get(task)?;
        let i = t.fact_index(key)?;
        t.facts[i]
            .sources
            .iter()
            .find(|s| &s.request == request)
            .cloned()
    }

    fn next_order(&mut self, agent: &str) -> ([u8; 16], u64, u64) {
        let a = self.agents.get_mut(agent).unwrap();
        a.seq += 1;
        a.lamport += 1;
        let mid = message_id(&a.id, a.epoch, a.seq);
        (mid, a.seq, a.lamport)
    }

    fn send(
        &mut self,
        agent: &str,
        to: &str,
        task: &str,
        correlation: Option<[u8; 16]>,
        body: Body,
        ttl_ms: Option<u64>,
    ) -> Option<[u8; 16]> {
        let (mid, seq, lamport) = self.next_order(agent);
        self.send_with(
            agent,
            mid,
            seq,
            lamport,
            to,
            task,
            correlation,
            body,
            ttl_ms,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn send_with(
        &mut self,
        agent: &str,
        mid: [u8; 16],
        seq: u64,
        lamport: u64,
        to: &str,
        task: &str,
        correlation: Option<[u8; 16]>,
        body: Body,
        ttl_ms: Option<u64>,
    ) -> Option<[u8; 16]> {
        let now = UNIX_BASE_MS + self.now;
        let (epoch, offset) = {
            let a = &self.agents[agent];
            (a.epoch, a.offset)
        };
        let env = Envelope {
            id: mid,
            correlation,
            task: task.to_string(),
            sender: agent.to_string(),
            recipient: to.to_string(),
            origin_epoch: epoch,
            origin_offset: offset,
            seq,
            lamport,
            sent_at_ms: now,
            expires_at_ms: ttl_ms.map(|t| now + t),
            body,
        };
        if envelope_problem(&env).is_some() {
            return None;
        }
        let size = envelope_size(&env);
        if matches!(env.body.kind(), "finding" | "evidence_response" | "result")
            && let Some(corr) = correlation
        {
            let ack_to_withdraw = self.agents[agent]
                .unconfirmed
                .iter()
                .find(|(_, pending)| {
                    pending.recipient == to
                        && pending.task == task
                        && matches!(pending.body, Body::Ack { of } if of == corr)
                })
                .map(|(&ack, _)| ack);
            if let Some(ack_id) = ack_to_withdraw
                && let Some(pending) = self
                    .agents
                    .get_mut(agent)
                    .unwrap()
                    .unconfirmed
                    .remove(&ack_id)
            {
                self.effects.push(Effect::Withdraw(Box::new(pending)));
            }
        }
        self.counters.messages += 1;
        self.counters.bytes += size as u64;
        self.inc_stat("messages_sent", 1);
        self.inc_stat("bytes_sent", size as u64);
        let entry = self
            .by_kind
            .entry(env.body.kind().to_string())
            .or_insert((0, 0));
        entry.0 += 1;
        entry.1 += size as u64;
        if let Some(ts) = &mut self.trace_sent {
            ts.push(SentRecord {
                from: agent.to_string(),
                to: to.to_string(),
                task: task.to_string(),
                kind: env.body.kind().to_string(),
                msg: msg_short(&mid),
                bytes: size,
                t_ms: Some(self.now),
            });
        }
        self.agents
            .get_mut(agent)
            .unwrap()
            .unconfirmed
            .insert(mid, env.clone());
        self.effects.push(Effect::Send(Box::new(env)));
        Some(mid)
    }

    fn set_evidence(
        &mut self,
        agent: &str,
        task: &str,
        key: &str,
        reference: EvidenceRef,
        text: Option<String>,
        frm: &str,
    ) {
        let already = {
            let Some(t) = self.agents[agent].tasks.get(task) else {
                return;
            };
            let Some(i) = t.fact_index(key) else {
                return;
            };
            t.facts[i].evidence.is_some()
        };
        if already {
            self.inc_stat("duplicate_work", 1);
            return;
        }
        let mut to_cancel = Vec::new();
        {
            let t = self
                .agents
                .get_mut(agent)
                .unwrap()
                .tasks
                .get_mut(task)
                .unwrap();
            let i = t.fact_index(key).unwrap();
            let f = &mut t.facts[i];
            f.evidence = Some(Evidence {
                reference,
                text,
                sender: frm.to_string(),
            });
            for source in &mut f.sources {
                if source.to == frm && source.pending() {
                    source.state = SRC_CANCELLED.to_string();
                    to_cancel.push((source.to.clone(), source.subtask.clone(), source.request));
                }
            }
        }
        for (to, subtask, request) in to_cancel {
            self.cancel_request(
                agent,
                &to,
                &subtask,
                request,
                "another attempt supplied the fact",
            );
        }
        self.effects.push(Effect::Emit(RuntimeEvent::FactKnown {
            agent: agent.to_string(),
            fact: key.to_string(),
        }));
    }

    fn correlated(
        &mut self,
        agent: &str,
        env: &Envelope,
    ) -> Option<([u8; 16], String, bool, bool, String, String)> {
        let mut found = None;
        if let Some(req) = env.correlation
            && let Some((task_id, key)) = self.agents[agent].outstanding.get(&req).cloned()
            && let Some(t) = self.agents[agent].tasks.get(&task_id)
            && let Some(i) = t.fact_index(&key)
            && let Some(src) = t.facts[i].sources.iter().find(|s| s.request == req)
            && src.to == env.sender
        {
            found = Some((
                req,
                src.state.clone(),
                t.is_open(),
                t.status != CANCELLED,
                task_id,
                key,
            ));
        }
        if found.is_none() {
            self.inc_stat("stale_results", 1);
        }
        found
    }

    fn correlated_live(
        &mut self,
        agent: &str,
        env: &Envelope,
    ) -> Option<([u8; 16], String, bool, bool, String, String)> {
        let r = self.correlated(agent, env)?;
        let late = matches!(r.1.as_str(), FAILED | SRC_LOST | SRC_UNACKED);
        let ev_missing_or_set = self.agents[agent]
            .tasks
            .get(&r.4)
            .and_then(|t| t.fact_index(&r.5).map(|i| t.facts[i].evidence.is_some()));
        if !r.2 || r.1 == SRC_CANCELLED || (late && ev_missing_or_set != Some(false)) {
            self.inc_stat("stale_results", 1);
            return None;
        }
        Some(r)
    }

    fn correction_for_ack(&self, agent: &str, of: &[u8; 16]) -> Option<([u8; 16], SentCorrection)> {
        let a = &self.agents[agent];
        if let Some(sent) = a.corrections.get(of) {
            return Some((*of, sent.clone()));
        }
        a.corrections
            .iter()
            .find(|(_, sent)| sent.previous.contains(of))
            .map(|(&mid, sent)| (mid, sent.clone()))
    }

    fn receipt_state(&self, agent: &str, env: &Envelope) -> &'static str {
        let a = &self.agents[agent];
        if env.recipient != a.id || !self.agents.contains_key(&env.sender) {
            return "invalid";
        }
        let k = env.body.kind();
        if matches!(k, "delegate" | "evidence_request" | "observation") {
            return "other";
        }
        if k == "cancel"
            || matches!(&env.body, Body::Progress { key, .. } if key == PROGRESS_STATUS_REQUEST)
        {
            let ok = a.tasks.get(&env.task).is_some_and(|t| {
                matches!(t.origin.kind.as_str(), DELEGATED | LOOKUP)
                    && t.origin.peer.as_deref() == Some(env.sender.as_str())
                    && t.origin.request == env.correlation
            });
            return if ok { "other" } else { "invalid" };
        }
        if let Body::Ack { of } = &env.body
            && let Some((_, sent)) = self.correction_for_ack(agent, of)
        {
            let ok = env.correlation == Some(*of)
                && env.sender == sent.envelope.recipient
                && env.task == sent.envelope.task;
            return if ok { "other" } else { "invalid" };
        }
        let Some(corr) = env.correlation else {
            return "invalid";
        };
        let Some((task_id, fact_key)) = a.outstanding.get(&corr) else {
            return "invalid";
        };
        let Some(src) = self.source_cloned(agent, task_id, fact_key, &corr) else {
            return "invalid";
        };
        if src.to != env.sender || env.task != src.subtask {
            return "invalid";
        }
        let allowed = if src.kind == "delegate" {
            matches!(k, "ack" | "finding" | "result" | "correction" | "progress")
        } else {
            matches!(k, "ack" | "evidence_response" | "correction" | "progress")
        };
        if !allowed {
            return "invalid";
        }
        if let Body::Ack { of } = &env.body
            && *of != corr
        {
            return "invalid";
        }
        match &env.body {
            Body::Finding { fact, .. }
            | Body::EvidenceResponse { fact, .. }
            | Body::Correction { fact, .. }
                if fact != fact_key =>
            {
                return "invalid";
            }
            _ => {}
        }
        if matches!(k, "finding" | "evidence_response")
            && matches!(src.state.as_str(), ANSWERED | SRC_CANCELLED)
        {
            return "stale";
        }
        if !src.pending() && matches!(k, "ack" | "progress") {
            return "stale";
        }
        if src.pending() { "pending" } else { "other" }
    }

    fn on_receipt(&mut self, agent: &str, env: &Envelope) {
        let check = self.receipt_state(agent, env);
        if check == "invalid" {
            return;
        }
        let resets_backoff = matches!(
            env.body.kind(),
            "ack" | "finding" | "evidence_response" | "result" | "correction"
        ) || matches!(&env.body, Body::Progress { key, .. } if key != PROGRESS_STATUS_REQUEST);
        if resets_backoff {
            self.agents
                .get_mut(agent)
                .unwrap()
                .ack_backoff
                .remove(&env.sender);
        }
        if let Body::Ack { of } = &env.body {
            let sent = {
                let a = &self.agents[agent];
                a.unacked.get(of).or_else(|| a.late_acks.get(of)).cloned()
            };
            if let Some((sent_at, peer)) = sent
                && peer == env.sender
            {
                self.round_trip = Some(rtt_sample(
                    self.round_trip,
                    (self.now.saturating_sub(sent_at)) as f64,
                ));
                self.agents.get_mut(agent).unwrap().late_acks.remove(of);
            }
        }
        if check != "pending" {
            return;
        }
        let request = env.correlation.unwrap();
        {
            let a = self.agents.get_mut(agent).unwrap();
            a.unacked.remove(&request);
            if a.watched.contains_key(&request) {
                a.watched.insert(request, self.now);
            }
        }
        let (task, key) = self.agents[agent].outstanding[&request].clone();
        let src = self.source_cloned(agent, &task, &key, &request).unwrap();
        let kind = env.body.kind();
        if matches!(kind, "evidence_response" | "result") {
            let acked = self
                .agents
                .get_mut(agent)
                .unwrap()
                .acked_at
                .remove(&request);
            let is_quick = self.agents[agent].quick.contains(&request);
            if let Some(acked_at) = acked
                && !is_quick
            {
                let sample = self.now.saturating_sub(acked_at) as f64;
                let rtt_key = (env.sender.clone(), src.kind.clone());
                let prev_a = self.agents[agent].reply_rtt.get(&rtt_key).copied();
                self.agents
                    .get_mut(agent)
                    .unwrap()
                    .reply_rtt
                    .insert(rtt_key, rtt_sample(prev_a, sample));
                let prev_g = self.reply_times.get(&src.kind).copied();
                self.reply_times
                    .insert(src.kind.clone(), rtt_sample(prev_g, sample));
            }
        } else {
            let now = self.now;
            let a = self.agents.get_mut(agent).unwrap();
            a.acked_at.entry(request).or_insert(now);
            if let Body::Progress { permille, .. } = &env.body
                && *permille < PROGRESS_DONE_PERMILLE
            {
                if let Some(probe) = a.probed.get_mut(&request) {
                    probe.working = true;
                }
                let waited = now.saturating_sub(a.acked_at[&request]) as f64;
                let rtt_key = (env.sender.clone(), src.kind.clone());
                let (srtt, variance) = a.reply_rtt.get(&rtt_key).copied().unwrap_or((0.0, 0.0));
                a.reply_rtt
                    .insert(rtt_key, (srtt.max(waited), variance.max(waited / 2.0)));
            }
        }
    }

    fn reply_lost(&mut self) {
        self.inc_stat("replies_lost", 1);
        self.last_loss = Some(self.now);
    }

    #[allow(clippy::too_many_arguments)]
    fn send_correction(
        &mut self,
        agent: &str,
        to: &str,
        task: &str,
        request: [u8; 16],
        body: Body,
        attempts: usize,
        previous: Vec<[u8; 16]>,
    ) {
        if let Some(mid) = self.send(agent, to, task, Some(request), body, None) {
            let env = self.agents[agent].unconfirmed.get(&mid).unwrap().clone();
            self.agents.get_mut(agent).unwrap().corrections.insert(
                mid,
                SentCorrection {
                    envelope: env,
                    attempts,
                    previous,
                },
            );
        }
    }

    fn cancel_request(
        &mut self,
        agent: &str,
        to: &str,
        subtask: &str,
        request: [u8; 16],
        reason: &str,
    ) {
        if let Some(env) = self
            .agents
            .get_mut(agent)
            .unwrap()
            .unconfirmed
            .remove(&request)
        {
            self.inc_stat("requests_withdrawn", 1);
            self.effects.push(Effect::Withdraw(Box::new(env)));
        } else {
            self.inc_stat("cancels_sent", 1);
            self.send(
                agent,
                to,
                subtask,
                Some(request),
                Body::Cancel {
                    reason: truncate(reason, MAX_TEXT_BYTES),
                },
                None,
            );
        }
    }

    fn reuse_evidence(&self, agent: &str, frm: &str, task: &mut Task) {
        let a = &self.agents[agent];
        let earlier: Vec<&Task> = a
            .tasks
            .values()
            .filter(|t| {
                matches!(t.origin.kind.as_str(), DELEGATED | LOOKUP)
                    && t.origin.peer.as_deref() == Some(frm)
            })
            .collect();
        for f in &mut task.facts {
            let needed: Vec<&str> = f.spec.needs.iter().map(|(n, _, _)| n.as_str()).collect();
            let wanted: HashMap<&str, &str> = task
                .context
                .iter()
                .filter(|p| needed.contains(&p.fact.as_str()))
                .map(|p| (p.fact.as_str(), p.text.as_str()))
                .collect();
            if needed.iter().any(|n| !wanted.contains_key(n)) {
                continue;
            }
            for old in &earlier {
                let ctx: HashMap<&str, &str> = old
                    .context
                    .iter()
                    .filter(|p| needed.contains(&p.fact.as_str()))
                    .map(|p| (p.fact.as_str(), p.text.as_str()))
                    .collect();
                if ctx != wanted {
                    continue;
                }
                let held = old.facts.iter().find(|o| o.spec.ident() == f.spec.ident());
                if let Some(h) = held
                    && let Some(e) = &h.evidence
                    && e.text.is_some()
                    && (e.sender != a.id || h.search_updates == a.doc_updates)
                {
                    f.evidence = Some(e.clone());
                    break;
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn shared_record(
        agent: &str,
        fact: &FactSpec,
        reference: &EvidenceRef,
        to: &str,
        request: [u8; 16],
        their_task: &str,
        context: &[PayloadItem],
    ) -> Option<Shared> {
        if reference.agent != agent {
            return None;
        }
        Some(Shared {
            fact: fact.request(),
            hash: reference.hash,
            shard: reference.shard.clone(),
            doc: reference.doc.clone(),
            to: to.to_string(),
            request,
            their_task: their_task.to_string(),
            context: context.to_vec(),
        })
    }

    // ------------------------------------------------------------------ apply
    fn apply(&mut self, agent: &str, ev: AgentInput) {
        match ev {
            AgentInput::Assigned(s) => {
                if self.agents[agent].tasks.contains_key(&s.id) {
                    return;
                }
                let task = Task::new(
                    s.id,
                    Origin::root(),
                    s.question,
                    s.answer_template,
                    s.facts,
                    ROOT_DEPTH_BUDGET,
                );
                self.add_task(agent, task);
            }
            AgentInput::TaskUpdated(s) => self.apply_task_update(agent, s),
            AgentInput::Received(env) => self.apply_received(agent, *env),
            AgentInput::Committed {
                task,
                action,
                resolution,
            } => {
                let ok = self.execute(agent, &task, &action, resolution);
                if !ok {
                    self.inc_stat("invalid_actions", 1);
                }
                self.agents
                    .get_mut(agent)
                    .unwrap()
                    .last_choice
                    .insert(task, (action.kind, ok));
            }
            AgentInput::Delivery { msg, to, status } => {
                {
                    let a = self.agents.get_mut(agent).unwrap();
                    a.unconfirmed.remove(&msg);
                    a.correction_acks.remove(&msg);
                }
                if let Some((task, key)) = self.agents[agent].outstanding.get(&msg).cloned() {
                    let src = self.source_cloned(agent, &task, &key, &msg);
                    if status.starts_with("Rejected") && src.as_ref().is_some_and(Source::pending) {
                        if let Some(t) = self.agents.get_mut(agent).unwrap().tasks.get_mut(&task)
                            && let Some(i) = t.fact_index(&key)
                            && let Some(s) =
                                t.facts[i].sources.iter_mut().find(|s| s.request == msg)
                        {
                            s.state = FAILED.to_string();
                        }
                        self.mark(agent, &task);
                    } else if status == "Accepted"
                        && let Some(s) = src
                    {
                        if s.state == SRC_CANCELLED {
                            self.cancel_request(agent, &s.to, &s.subtask, msg, "request withdrawn");
                        } else if matches!(s.state.as_str(), SENT | SRC_STALLED) {
                            self.agents
                                .get_mut(agent)
                                .unwrap()
                                .unacked
                                .insert(msg, (self.now, s.to));
                        }
                    }
                } else if self.agents[agent].corrections.contains_key(&msg) {
                    if status == "Accepted" {
                        self.agents
                            .get_mut(agent)
                            .unwrap()
                            .unacked
                            .insert(msg, (self.now, to));
                    } else if status.starts_with("Rejected") {
                        self.effects
                            .push(Effect::Input(Box::new(AgentInput::CorrectionLost { msg })));
                    }
                }
            }
            AgentInput::ToolDone { task, fact, output } => {
                self.apply_tool_done(agent, &task, fact.as_deref(), output);
            }
            AgentInput::ToolAborted { task, fact } => {
                if let Some(fk) = fact {
                    let changed = if let Some(t) =
                        self.agents.get_mut(agent).unwrap().tasks.get_mut(&task)
                        && let Some(i) = t.fact_index(&fk)
                        && t.facts[i].local == RUNNING
                    {
                        t.facts[i].local = ABORTED.to_string();
                        true
                    } else {
                        false
                    };
                    if changed {
                        self.mark(agent, &task);
                    }
                }
            }
            AgentInput::Fetched {
                task,
                fact,
                hash,
                ok,
                text,
            } => self.apply_fetched(agent, &task, &fact, hash, ok, text),
            AgentInput::DocUpdated { shard, doc, old } => {
                self.apply_doc_update(agent, &shard, &doc, old);
            }
            AgentInput::Cancel { task, reason } => self.cancel_task(agent, &task, &reason),
            AgentInput::TimedOut {
                task,
                fact,
                request,
            } => {
                let Some(src) = self.source_cloned(agent, &task, &fact, &request) else {
                    return;
                };
                if !src.pending() {
                    return;
                }
                if let Some(t) = self.agents.get_mut(agent).unwrap().tasks.get_mut(&task)
                    && let Some(i) = t.fact_index(&fact)
                    && let Some(s) = t.facts[i].sources.iter_mut().find(|s| s.request == request)
                {
                    s.state = FAILED.to_string();
                }
                self.inc_stat("request_timeouts", 1);
                self.unwatch(agent, &request);
                self.cancel_request(agent, &src.to, &src.subtask, request, "request timed out");
                self.mark(agent, &task);
            }
            AgentInput::RequestLost {
                task,
                fact,
                request,
            } => {
                let Some(src) = self.source_cloned(agent, &task, &fact, &request) else {
                    return;
                };
                if !src.pending() {
                    return;
                }
                if let Some(t) = self.agents.get_mut(agent).unwrap().tasks.get_mut(&task)
                    && let Some(i) = t.fact_index(&fact)
                    && let Some(s) = t.facts[i].sources.iter_mut().find(|s| s.request == request)
                {
                    s.state = SRC_UNACKED.to_string();
                }
                self.inc_stat("requests_lost", 1);
                self.unwatch(agent, &request);
                self.mark(agent, &task);
            }
            AgentInput::RequestStalled {
                task,
                fact,
                request,
            } => {
                let changed = if let Some(t) =
                    self.agents.get_mut(agent).unwrap().tasks.get_mut(&task)
                    && let Some(i) = t.fact_index(&fact)
                    && let Some(s) = t.facts[i].sources.iter_mut().find(|s| s.request == request)
                    && s.state == SENT
                {
                    s.state = SRC_STALLED.to_string();
                    true
                } else {
                    false
                };
                if changed {
                    self.inc_stat("requests_stalled", 1);
                    self.mark(agent, &task);
                }
            }
            AgentInput::StatusProbe { task, request } => {
                if let Some((_, fact_key)) = self.agents[agent].outstanding.get(&request).cloned()
                    && let Some(src) = self.source_cloned(agent, &task, &fact_key, &request)
                    && src.pending()
                {
                    let body = Body::Progress {
                        key: PROGRESS_STATUS_REQUEST.to_string(),
                        permille: 0,
                        note: format!("status of {fact_key}?"),
                    };
                    self.inc_stat("status_requests", 1);
                    self.send(
                        agent,
                        &src.to,
                        &src.subtask,
                        Some(request),
                        body,
                        Some(PROGRESS_TTL_MS),
                    );
                }
            }
            AgentInput::CorrectionLost { msg } => {
                let sent = {
                    let a = self.agents.get_mut(agent).unwrap();
                    a.unacked.remove(&msg);
                    a.corrections.remove(&msg)
                };
                if let Some(sent) = sent {
                    self.inc_stat("corrections_lost", 1);
                    if sent.attempts < MAX_TOTAL_ATTEMPTS_PER_PEER {
                        let mut prev = sent.previous;
                        prev.push(msg);
                        self.send_correction(
                            agent,
                            &sent.envelope.recipient,
                            &sent.envelope.task,
                            sent.envelope.correlation.unwrap(),
                            sent.envelope.body,
                            sent.attempts + 1,
                            prev,
                        );
                    }
                }
            }
        }
    }

    fn apply_received(&mut self, agent: &str, env: Envelope) {
        {
            let a = self.agents.get_mut(agent).unwrap();
            a.lamport = a.lamport.max(env.lamport) + 1;
        }
        let check = self.receipt_state(agent, &env);
        if matches!(check, "invalid" | "stale") {
            self.inc_stat("stale_results", 1);
            return;
        }
        if check == "pending" {
            let corr = env.correlation.unwrap();
            let (task, key) = self.agents[agent].outstanding[&corr].clone();
            if let Some(t) = self.agents.get_mut(agent).unwrap().tasks.get_mut(&task)
                && let Some(i) = t.fact_index(&key)
                && let Some(src) = t.facts[i].sources.iter_mut().find(|s| s.request == corr)
                && matches!(src.state.as_str(), SENT | SRC_STALLED)
            {
                src.state = ACKED.to_string();
            }
        }
        let frm = env.sender.clone();
        match env.body.clone() {
            Body::Delegate {
                question,
                facts,
                depth_budget,
                payload,
            } => {
                if self.agents[agent].tasks.contains_key(&env.task) {
                    return;
                }
                let template = facts
                    .iter()
                    .map(|x| format!("{{{}}}", x.key))
                    .collect::<Vec<_>>()
                    .join(" ");
                let fspecs: Vec<FactSpec> = facts
                    .into_iter()
                    .map(|x| FactSpec {
                        key: x.key,
                        topic: x.topic,
                        query: x.query,
                        max_sources: 1,
                        needs: x.needs,
                    })
                    .collect();
                let mut task = Task::new(
                    env.task.clone(),
                    Origin {
                        kind: DELEGATED.to_string(),
                        peer: Some(frm.clone()),
                        request: Some(env.id),
                        their_task: None,
                        supersedes: None,
                    },
                    question,
                    template,
                    fspecs,
                    depth_budget,
                );
                task.context = payload;
                self.reuse_evidence(agent, &frm, &mut task);
                self.add_task(agent, task);
                self.send(
                    agent,
                    &frm,
                    &env.task,
                    Some(env.id),
                    Body::Ack { of: env.id },
                    None,
                );
            }
            Body::EvidenceRequest { fact, payload, .. } => {
                if self.agents[agent].tasks.contains_key(&env.task) {
                    return;
                }
                let q = format!("Look up {} ({})", fact.key, fact.query);
                let tpl = format!("{{{}}}", fact.key);
                let mut task = Task::new(
                    env.task.clone(),
                    Origin {
                        kind: LOOKUP.to_string(),
                        peer: Some(frm.clone()),
                        request: Some(env.id),
                        their_task: None,
                        supersedes: None,
                    },
                    q,
                    tpl,
                    vec![FactSpec {
                        key: fact.key,
                        topic: fact.topic,
                        query: fact.query,
                        max_sources: 1,
                        needs: fact.needs,
                    }],
                    0,
                );
                task.context = payload;
                self.reuse_evidence(agent, &frm, &mut task);
                self.add_task(agent, task);
                self.send(
                    agent,
                    &frm,
                    &env.task,
                    Some(env.id),
                    Body::Ack { of: env.id },
                    None,
                );
            }
            Body::Finding { fact, refs, .. } => {
                let Some(r) = self.correlated_live(agent, &env) else {
                    return;
                };
                if fact != r.5 {
                    return;
                }
                if let Some(t) = self.agents.get_mut(agent).unwrap().tasks.get_mut(&r.4)
                    && let Some(i) = t.fact_index(&r.5)
                    && let Some(src) = t.facts[i].sources.iter_mut().find(|s| s.request == r.0)
                {
                    src.state = ANSWERED.to_string();
                }
                if let Some(first) = refs.into_iter().next() {
                    self.set_evidence(agent, &r.4, &r.5, first, None, &frm);
                }
                self.mark(agent, &r.4);
            }
            Body::EvidenceResponse {
                refs, unresolved, ..
            } => {
                let Some(r) = self.correlated_live(agent, &env) else {
                    return;
                };
                let found = refs.into_iter().next();
                let is_unresolved = found.is_none() && !unresolved.is_empty();
                let new_state = if found.is_some() {
                    ANSWERED
                } else if is_unresolved {
                    SRC_UNRESOLVED
                } else {
                    SRC_NOT_FOUND
                };
                if let Some(t) = self.agents.get_mut(agent).unwrap().tasks.get_mut(&r.4)
                    && let Some(i) = t.fact_index(&r.5)
                    && let Some(src) = t.facts[i].sources.iter_mut().find(|s| s.request == r.0)
                {
                    src.state = new_state.to_string();
                }
                if is_unresolved {
                    self.inc_stat("requests_unresolved", 1);
                }
                if let Some(first) = found {
                    self.set_evidence(agent, &r.4, &r.5, first, None, &frm);
                }
                self.mark(agent, &r.4);
            }
            Body::Result {
                resolved,
                unresolved,
                ..
            } => {
                let Some(r) = self.correlated(agent, &env) else {
                    return;
                };
                if r.1 == ANSWERED {
                    return;
                }
                let is_pending = self
                    .source_cloned(agent, &r.4, &r.5, &r.0)
                    .is_some_and(|s| s.pending());
                if !r.2 || !is_pending {
                    self.inc_stat("stale_results", 1);
                    return;
                }
                let is_resolved = resolved.contains(&r.5);
                let is_unresolved = !is_resolved && !unresolved.is_empty();
                let ev_none = self.agents[agent].tasks[&r.4]
                    .fact_index(&r.5)
                    .is_some_and(|i| self.agents[agent].tasks[&r.4].facts[i].evidence.is_none());
                let missing = is_resolved && ev_none;
                let new_state = if missing {
                    SRC_LOST
                } else if is_resolved {
                    ANSWERED
                } else if is_unresolved {
                    SRC_UNRESOLVED
                } else {
                    SRC_NOT_FOUND
                };
                if let Some(t) = self.agents.get_mut(agent).unwrap().tasks.get_mut(&r.4)
                    && let Some(i) = t.fact_index(&r.5)
                    && let Some(src) = t.facts[i].sources.iter_mut().find(|s| s.request == r.0)
                {
                    src.state = new_state.to_string();
                }
                if is_unresolved {
                    self.inc_stat("requests_unresolved", 1);
                }
                if missing {
                    self.reply_lost();
                }
                self.mark(agent, &r.4);
            }
            Body::Correction {
                supersedes,
                replacement,
                reason,
                ..
            } => {
                let Some(r) = self.correlated(agent, &env) else {
                    return;
                };
                let queued = self.agents[agent].correction_acks.values().any(|prev| {
                    prev.sender == frm
                        && prev.task == env.task
                        && prev.correlation == env.correlation
                        && prev.body == env.body
                });
                if !queued
                    && let Some(ack) = self.send(
                        agent,
                        &frm,
                        &env.task,
                        Some(env.id),
                        Body::Ack { of: env.id },
                        None,
                    )
                {
                    self.agents
                        .get_mut(agent)
                        .unwrap()
                        .correction_acks
                        .insert(ack, env.clone());
                }
                if !r.3 {
                    self.inc_stat("stale_results", 1);
                    return;
                }
                let (task, key) = (r.4, r.5);
                let current = self.agents[agent]
                    .tasks
                    .get(&task)
                    .and_then(|t| {
                        t.fact_index(&key)
                            .and_then(|i| t.facts[i].evidence.as_ref())
                    })
                    .map(|e| e.reference.hash);
                if current != Some(supersedes) {
                    self.inc_stat("stale_results", 1);
                    return;
                }
                let relay = self.agents[agent].tasks.get(&task).and_then(|t| {
                    let i = t.fact_index(&key)?;
                    if t.origin.kind == DELEGATED && t.facts[i].shared {
                        Some((t.origin.peer.clone()?, t.origin.request?))
                    } else {
                        None
                    }
                });
                let mut abort_fetch = false;
                if let Some(t) = self.agents.get_mut(agent).unwrap().tasks.get_mut(&task)
                    && let Some(i) = t.fact_index(&key)
                {
                    let fs = &mut t.facts[i];
                    if fs.fetching {
                        abort_fetch = true;
                    }
                    fs.fetching = false;
                    fs.evidence = replacement.first().cloned().map(|rf| Evidence {
                        reference: rf,
                        text: None,
                        sender: frm.clone(),
                    });
                    if fs.evidence.is_none() {
                        fs.local = NOT_TRIED.to_string();
                    }
                }
                if abort_fetch {
                    self.effects.push(Effect::AbortFetch {
                        task: task.clone(),
                        fact: key.clone(),
                    });
                }
                self.inc_stat("corrections_applied", 1);
                if let Some((relay_peer, relay_req)) = relay {
                    let body = Body::Correction {
                        fact: key.clone(),
                        supersedes,
                        replacement,
                        reason: truncate(&format!("relayed from {frm}: {reason}"), MAX_TEXT_BYTES),
                    };
                    self.send_correction(agent, &relay_peer, &task, relay_req, body, 1, Vec::new());
                } else if let Some(t) = self.agents.get_mut(agent).unwrap().tasks.get_mut(&task)
                    && matches!(t.status.as_str(), DONE | PUBLISHING)
                {
                    t.status = OPEN.to_string();
                }
                self.effects.push(Effect::Emit(RuntimeEvent::Superseded {
                    agent: agent.to_string(),
                    task: task.clone(),
                    fact: key,
                }));
                self.mark(agent, &task);
            }
            Body::Cancel { reason } => {
                let ok = self.agents[agent].tasks.get(&env.task).is_some_and(|t| {
                    matches!(t.origin.kind.as_str(), DELEGATED | LOOKUP)
                        && t.origin.peer.as_deref() == Some(frm.as_str())
                });
                if ok {
                    self.cancel_task(agent, &env.task, &format!("cancelled by {frm}: {reason}"));
                }
            }
            Body::Ack { of } => {
                if let Some((mid, sent)) = self.correction_for_ack(agent, &of) {
                    let queued = {
                        let a = self.agents.get_mut(agent).unwrap();
                        a.corrections.remove(&mid);
                        a.unacked.remove(&mid);
                        a.late_acks.remove(&mid);
                        for prev in &sent.previous {
                            a.late_acks.remove(prev);
                        }
                        a.unconfirmed.remove(&mid)
                    };
                    if let Some(q) = queued {
                        self.effects.push(Effect::Withdraw(Box::new(q)));
                    }
                }
            }
            Body::Progress { key, permille, .. } if key == PROGRESS_STATUS_REQUEST => {
                let t = self.agents[agent].tasks[&env.task].clone();
                let doc_updates = self.agents[agent].doc_updates;
                let state = t.status.to_lowercase();
                let fact_notes: Vec<String> = t
                    .facts
                    .iter()
                    .map(|x| format!("{} {}", x.spec.key, x.status()))
                    .collect();
                let note = format!("task {} {state}: {}", t.id, fact_notes.join(", "));
                let mut body = progress_body(&note);
                if t.status == DONE
                    && let Body::Progress { permille: p, .. } = &mut body
                {
                    *p = PROGRESS_DONE_PERMILLE;
                }
                self.inc_stat("status_replies", 1);
                let replay_ok = t.status == DONE
                    && t.origin.kind == LOOKUP
                    && t.facts.iter().all(|x| {
                        x.evidence.as_ref().is_some_and(|e| {
                            e.text.is_some()
                                && (e.sender != agent || x.search_updates == doc_updates)
                        })
                    });
                let peer = t.origin.peer.clone().unwrap();
                let req = t.origin.request;
                if replay_ok {
                    self.send(agent, &peer, &t.id, req, evidence_response_body(&t), None);
                }
                self.send(agent, &peer, &t.id, req, body, Some(PROGRESS_TTL_MS));
                let _ = permille;
            }
            Body::Progress { key, permille, .. } => {
                if let Some(corr) = env.correlation
                    && let Some((task, fact_key)) =
                        self.agents[agent].outstanding.get(&corr).cloned()
                {
                    let is_pending = self
                        .source_cloned(agent, &task, &fact_key, &corr)
                        .is_some_and(|s| s.pending());
                    if is_pending && key == PROGRESS_STATUS && permille >= PROGRESS_DONE_PERMILLE {
                        if let Some(t) = self.agents.get_mut(agent).unwrap().tasks.get_mut(&task)
                            && let Some(i) = t.fact_index(&fact_key)
                            && let Some(src) =
                                t.facts[i].sources.iter_mut().find(|s| s.request == corr)
                        {
                            src.state = SRC_LOST.to_string();
                        }
                        self.reply_lost();
                        self.mark(agent, &task);
                    }
                }
            }
            Body::Observation { .. } => {}
        }
    }

    fn apply_tool_done(&mut self, agent: &str, task: &str, fact: Option<&str>, output: ToolOutput) {
        if let Some(fk) = fact {
            let doc_updates = self.agents[agent].doc_updates;
            let state_check = self.agents[agent].tasks.get(task).and_then(|t| {
                if !t.is_open() {
                    return None;
                }
                let i = t.fact_index(fk)?;
                let f = &t.facts[i];
                if f.local != RUNNING {
                    return None;
                }
                Some((i, f.search_updates))
            });
            let Some((fi, search_updates)) = state_check else {
                self.inc_stat("stale_results", 1);
                return;
            };
            if search_updates != doc_updates || matches!(output, ToolOutput::StaleRevision) {
                self.agents
                    .get_mut(agent)
                    .unwrap()
                    .tasks
                    .get_mut(task)
                    .unwrap()
                    .facts[fi]
                    .local = NOT_TRIED.to_string();
                self.mark(agent, task);
                return;
            }
            let hit = match &output {
                ToolOutput::Hits(hits) => hits.first().cloned(),
                _ => None,
            };
            let unresolved = match output {
                ToolOutput::Unresolved(u) => u,
                _ => Vec::new(),
            };
            let held: HashSet<String> = self.agents[agent].tasks[task]
                .held_items()
                .into_iter()
                .map(|h| h.fact)
                .collect();
            let retry_can_help = unresolved.iter().any(|k| !held.contains(k));
            let new_local = if hit.is_some() {
                FOUND
            } else if retry_can_help {
                UNRESOLVED
            } else {
                NOT_FOUND
            };
            {
                let f = &mut self
                    .agents
                    .get_mut(agent)
                    .unwrap()
                    .tasks
                    .get_mut(task)
                    .unwrap()
                    .facts[fi];
                f.local = new_local.to_string();
                f.unresolved = unresolved;
            }
            if let Some((rf, text)) = hit {
                self.set_evidence(agent, task, fk, rf, Some(text), agent);
            }
            self.mark(agent, task);
            return;
        }
        if matches!(output, ToolOutput::Published(_)) {
            let Some(t) = self.agents.get_mut(agent).unwrap().tasks.get_mut(task) else {
                return;
            };
            if t.status != PUBLISHING {
                self.inc_stat("stale_results", 1);
                return;
            }
            let res = t.result_status().to_string();
            t.result = Some(res);
            t.status = DONE.to_string();
            t.completions += 1;
            self.effects.push(Effect::Emit(RuntimeEvent::TaskCompleted {
                agent: agent.to_string(),
                task: task.to_string(),
                is_root: true,
            }));
        } else {
            if let Some(t) = self.agents.get_mut(agent).unwrap().tasks.get_mut(task)
                && t.status == PUBLISHING
            {
                t.status = OPEN.to_string();
            }
            self.mark(agent, task);
        }
    }

    fn apply_fetched(
        &mut self,
        agent: &str,
        task: &str,
        key: &str,
        hsh: [u8; 32],
        ok: bool,
        text: String,
    ) {
        let valid_state = self.agents[agent].tasks.get(task).and_then(|t| {
            let i = t.fact_index(key)?;
            let f = &t.facts[i];
            let current = f.evidence.as_ref().is_some_and(|e| e.reference.hash == hsh);
            Some((t.is_open() && current && f.fetching, i))
        });
        let Some((is_valid, fi)) = valid_state else {
            return;
        };
        if !is_valid {
            self.inc_stat("stale_results", 1);
            return;
        }
        {
            let f = &mut self
                .agents
                .get_mut(agent)
                .unwrap()
                .tasks
                .get_mut(task)
                .unwrap()
                .facts[fi];
            f.fetching = false;
            if ok {
                if let Some(ev) = &mut f.evidence {
                    ev.text = Some(text);
                }
            } else if let Some(ev) = f.evidence.take() {
                let supplier = ev.sender;
                for s in &mut f.sources {
                    if s.to == supplier && s.state == ANSWERED {
                        s.state = FAILED.to_string();
                    }
                }
                if supplier == agent {
                    f.local = NOT_TRIED.to_string();
                }
            }
        }
        if ok {
            self.effects
                .push(Effect::Emit(RuntimeEvent::EvidenceFetched {
                    agent: agent.to_string(),
                    fact: key.to_string(),
                }));
        }
        self.mark(agent, task);
    }

    fn apply_doc_update(&mut self, agent: &str, shard: &str, doc: &str, old: Option<[u8; 32]>) {
        let Some(old_hash) = old else {
            return;
        };
        self.agents.get_mut(agent).unwrap().doc_updates += 1;
        let mut touched = Vec::new();
        let mut superseded_emits = Vec::new();
        {
            let a = self.agents.get_mut(agent).unwrap();
            for (tid, t) in a.tasks.iter_mut() {
                if t.status == CANCELLED || (t.origin.kind != ROOT && !t.is_open()) {
                    continue;
                }
                for f in &mut t.facts {
                    if let Some(ev) = &f.evidence
                        && ev.reference.hash == old_hash
                        && ev.sender == agent
                    {
                        f.evidence = None;
                        f.local = NOT_TRIED.to_string();
                        if matches!(t.status.as_str(), DONE | PUBLISHING) {
                            t.status = OPEN.to_string();
                        }
                        touched.push(tid.clone());
                        superseded_emits.push((tid.clone(), f.spec.key.clone()));
                    }
                }
            }
        }
        for (tid, fk) in superseded_emits {
            self.effects.push(Effect::Emit(RuntimeEvent::Superseded {
                agent: agent.to_string(),
                task: tid,
                fact: fk,
            }));
        }
        for tid in touched {
            self.mark(agent, &tid);
        }
        let matching_shared: Vec<Shared> = self.agents[agent]
            .shared
            .iter()
            .filter(|s| s.hash == old_hash && s.shard == shard && s.doc == doc)
            .cloned()
            .collect();
        let offset = self.agents[agent].offset;
        for s in matching_shared {
            let tid = format!("{}/fix{offset}", s.their_task);
            let key = s.fact.key.clone();
            let mut task = Task::new(
                tid,
                Origin {
                    kind: CORRECTION.to_string(),
                    peer: Some(s.to),
                    request: Some(s.request),
                    their_task: Some(s.their_task),
                    supersedes: Some(old_hash),
                },
                format!("Re-check '{key}' after {shard}/{doc} changed"),
                format!("{{{key}}}"),
                vec![FactSpec {
                    key: s.fact.key,
                    topic: s.fact.topic,
                    query: s.fact.query,
                    max_sources: 1,
                    needs: s.fact.needs,
                }],
                0,
            );
            task.context = s.context;
            self.add_task(agent, task);
        }
    }

    fn apply_task_update(&mut self, agent: &str, spec: TaskSpec) {
        let can_update = self.agents[agent]
            .tasks
            .get(&spec.id)
            .is_some_and(|t| t.origin.kind == ROOT && t.status != CANCELLED);
        if !can_update {
            return;
        }
        let keep: HashSet<String> = spec.facts.iter().map(|f| f.key.clone()).collect();
        let mut cancel = Vec::new();
        let mut aborted = Vec::new();
        let mut abort_fetches = Vec::new();
        let mut dropped_keys = Vec::new();
        let mut old_facts: HashMap<String, FactState> = HashMap::new();
        {
            let t = self
                .agents
                .get_mut(agent)
                .unwrap()
                .tasks
                .get_mut(&spec.id)
                .unwrap();
            let prev = std::mem::take(&mut t.facts);
            for mut f in prev {
                if keep.contains(&f.spec.key) {
                    old_facts.insert(f.spec.key.clone(), f);
                    continue;
                }
                for s in &mut f.sources {
                    if s.pending() || s.state == SRC_UNACKED {
                        s.state = SRC_CANCELLED.to_string();
                        cancel.push((s.to.clone(), s.subtask.clone(), s.request));
                    }
                }
                if f.local == RUNNING {
                    aborted.push(f.spec.key.clone());
                }
                if f.fetching {
                    abort_fetches.push(f.spec.key.clone());
                }
                dropped_keys.push(f.spec.key.clone());
            }
            let mut new_facts = Vec::with_capacity(spec.facts.len());
            for s in spec.facts {
                if let Some(mut f) = old_facts.remove(&s.key) {
                    f.spec = s;
                    new_facts.push(f);
                } else {
                    new_facts.push(FactState::new(s));
                }
            }
            t.facts = new_facts;
            t.question = spec.question;
            t.answer_template = spec.answer_template;
            if matches!(t.status.as_str(), DONE | PUBLISHING) {
                t.status = OPEN.to_string();
            }
        }
        for fk in abort_fetches {
            self.effects.push(Effect::AbortFetch {
                task: spec.id.clone(),
                fact: fk,
            });
        }
        let dropped_count = dropped_keys.len() as u64;
        for fk in dropped_keys {
            self.effects.push(Effect::Emit(RuntimeEvent::Superseded {
                agent: agent.to_string(),
                task: spec.id.clone(),
                fact: fk,
            }));
        }
        self.inc_stat("facts_dropped", dropped_count);
        self.inc_stat("task_updates", 1);
        for key in aborted {
            self.effects.push(Effect::AbortLocal {
                task: spec.id.clone(),
                fact: key,
            });
        }
        for (to, subtask, request) in cancel {
            self.cancel_request(
                agent,
                &to,
                &subtask,
                request,
                "question changed; fact no longer needed",
            );
        }
        self.mark(agent, &spec.id);
    }

    fn retire_correction_subscription(&mut self, agent: &str, task: &str, reason: &str) {
        let owner_req = self.agents[agent].tasks.get(task).and_then(|t| {
            if matches!(t.origin.kind.as_str(), DELEGATED | LOOKUP) {
                Some((t.origin.peer.clone()?, t.origin.request?))
            } else {
                None
            }
        });
        let Some((owner, request)) = owner_req else {
            return;
        };
        let mut to_withdraw = Vec::new();
        let mut checking_tids = Vec::new();
        {
            let a = self.agents.get_mut(agent).unwrap();
            a.shared
                .retain(|s| !(s.to == owner && s.request == request && s.their_task == task));
            let corr_mids: Vec<[u8; 16]> = a
                .corrections
                .iter()
                .filter_map(|(&mid, sent)| {
                    if sent.envelope.recipient == owner
                        && sent.envelope.correlation == Some(request)
                        && sent.envelope.task == task
                    {
                        Some(mid)
                    } else {
                        None
                    }
                })
                .collect();
            for mid in corr_mids {
                a.corrections.remove(&mid);
                a.unacked.remove(&mid);
                if let Some(q) = a.unconfirmed.remove(&mid) {
                    to_withdraw.push(q);
                }
            }
            for (tid, checking) in &a.tasks {
                if checking.is_open()
                    && checking.origin.kind == CORRECTION
                    && checking.origin.peer.as_deref() == Some(owner.as_str())
                    && checking.origin.request == Some(request)
                    && checking.origin.their_task.as_deref() == Some(task)
                {
                    checking_tids.push(tid.clone());
                }
            }
        }
        for q in to_withdraw {
            self.effects.push(Effect::Withdraw(Box::new(q)));
        }
        for tid in checking_tids {
            self.cancel_task(agent, &tid, reason);
        }
    }

    fn cancel_task(&mut self, agent: &str, task: &str, reason: &str) {
        self.retire_correction_subscription(agent, task, reason);
        let mut propagate = Vec::new();
        {
            let Some(t) = self.agents.get_mut(agent).unwrap().tasks.get_mut(task) else {
                return;
            };
            if !matches!(t.status.as_str(), OPEN | PUBLISHING) {
                return;
            }
            t.status = CANCELLED.to_string();
            t.material += 1;
            for f in &mut t.facts {
                for s in &mut f.sources {
                    if s.pending() || s.state == SRC_UNACKED {
                        s.state = SRC_CANCELLED.to_string();
                        propagate.push((s.to.clone(), s.subtask.clone(), s.request));
                    }
                }
            }
        }
        self.inc_stat("tasks_cancelled", 1);
        self.effects.push(Effect::CancelTask(task.to_string()));
        for (to, subtask, request) in propagate {
            self.cancel_request(agent, &to, &subtask, request, reason);
        }
    }

    fn retire_unacked_alternatives(
        &mut self,
        agent: &str,
        task_id: &str,
        fact_idx: usize,
        recipients: &[(String, String)],
    ) {
        let mut to_cancel = Vec::new();
        {
            let f = &mut self
                .agents
                .get_mut(agent)
                .unwrap()
                .tasks
                .get_mut(task_id)
                .unwrap()
                .facts[fact_idx];
            for source in &mut f.sources {
                if source.state == SRC_UNACKED
                    && !recipients.iter().any(|(peer, _)| peer == &source.to)
                {
                    source.state = SRC_CANCELLED.to_string();
                    to_cancel.push((source.to.clone(), source.subtask.clone(), source.request));
                }
            }
        }
        for (to, subtask, request) in to_cancel {
            self.cancel_request(
                agent,
                &to,
                &subtask,
                request,
                "another peer was chosen for the fact",
            );
        }
    }

    // ------------------------------------------------------------------ execute
    fn resolve_rules(&self, agent: &str, task_id: &str, action: &CandidateAction) -> Resolution {
        let a = &self.agents[agent];
        match action.kind.as_str() {
            SEARCH_LOCAL => {
                let Some(sh) = &a.shard else {
                    return Resolution::None;
                };
                let Some(shard) = self.shards.get(sh) else {
                    return Resolution::None;
                };
                Resolution::Search {
                    shard: sh.clone(),
                    revision: shard.revision,
                }
            }
            REQUEST_INFORMATION => {
                let Some(t) = a.tasks.get(task_id) else {
                    return Resolution::None;
                };
                let Some(key) = action.args.get("fact") else {
                    return Resolution::None;
                };
                let Some(i) = t.fact_index(key) else {
                    return Resolution::None;
                };
                let f = &t.facts[i];
                let mut exclude = f.asked_peers();
                exclude.push(a.id.clone());
                match plan_request(
                    &f.spec.topic,
                    f.spec.max_sources,
                    &self.peers(),
                    &exclude,
                    t.depth_budget > 0,
                    self.comm,
                ) {
                    RequestPlan::NoSend => Resolution::NoSend,
                    RequestPlan::Unavailable => Resolution::Unavailable,
                    RequestPlan::Send(recipients) => Resolution::Send {
                        recipients,
                        payload: rule_payload(&f.spec, &t.held_items(), self.payload),
                    },
                }
            }
            _ => Resolution::None,
        }
    }

    fn resolve_learned(
        &self,
        agent: &str,
        task_id: &str,
        action: &CandidateAction,
        learned: &LearnedCommPlan,
    ) -> Resolution {
        let Some(ref plan) = learned.plan else {
            return Resolution::NoSend;
        };
        let a = &self.agents[agent];
        let Some(t) = a.tasks.get(task_id) else {
            return Resolution::None;
        };
        let Some(key) = action.args.get("fact") else {
            return Resolution::None;
        };
        let Some(i) = t.fact_index(key) else {
            return Resolution::None;
        };
        let asked = t.facts[i].asked_peers();
        let valid: Vec<(String, String)> = plan
            .iter()
            .filter(|(x, _)| {
                x != &a.id && !asked.contains(x) && self.available.get(x).copied().unwrap_or(false)
            })
            .cloned()
            .collect();
        let unreachable = plan
            .iter()
            .any(|(x, _)| !asked.contains(x) && self.available.get(x) == Some(&false));
        if !valid.is_empty() {
            Resolution::Send {
                recipients: valid,
                payload: validate_payload(&learned.payload, &t.held_items()),
            }
        } else if unreachable {
            Resolution::Unavailable
        } else {
            Resolution::NoSend
        }
    }

    fn execute(
        &mut self,
        agent: &str,
        task_id: &str,
        action: &CandidateAction,
        resolution: Resolution,
    ) -> bool {
        let is_open = self.agents[agent]
            .tasks
            .get(task_id)
            .is_some_and(Task::is_open);
        if !is_open {
            return false;
        }
        let kind = action.kind.as_str();
        if kind == WAIT {
            return true;
        }
        if kind == DEFER {
            let delay = self.backoff(agent, task_id);
            self.agents
                .get_mut(agent)
                .unwrap()
                .deferred
                .insert(task_id.to_string(), self.now + delay);
            self.push_event(self.now + delay, EventPayload::Wake(agent.to_string()));
            return true;
        }
        if kind == COMPLETE {
            if self.agents[agent].tasks[task_id].has_pending_work() {
                return false;
            }
            self.complete(agent, task_id);
            return true;
        }
        let Some(key) = action.args.get("fact") else {
            return false;
        };
        let Some(fi) = self.agents[agent].tasks[task_id].fact_index(key) else {
            return false;
        };
        match kind {
            SEARCH_LOCAL => {
                let Resolution::Search { shard, revision } = resolution else {
                    return false;
                };
                if !self.agents[agent].tasks[task_id].local_search_allowed(fi) {
                    return false;
                }
                let doc_updates = self.agents[agent].doc_updates;
                let (spec, context, delegated_info) = {
                    let t = self
                        .agents
                        .get_mut(agent)
                        .unwrap()
                        .tasks
                        .get_mut(task_id)
                        .unwrap();
                    let needed: Vec<String> = t.facts[fi]
                        .spec
                        .needs
                        .iter()
                        .map(|(n, _, _)| n.clone())
                        .collect();
                    let context: Vec<(String, String)> = t
                        .held_items()
                        .into_iter()
                        .filter(|h| needed.contains(&h.fact))
                        .map(|h| (h.fact, h.text))
                        .collect();
                    let f = &mut t.facts[fi];
                    f.local = RUNNING.to_string();
                    f.search_updates = doc_updates;
                    let delegated_info = if t.origin.kind == DELEGATED {
                        Some((t.origin.peer.clone().unwrap(), t.origin.request))
                    } else {
                        None
                    };
                    (f.spec.clone(), context, delegated_info)
                };
                self.effects.push(Effect::Tool {
                    task: task_id.to_string(),
                    fact: Some(spec.key.clone()),
                    call: ToolCall::Search {
                        shard_id: shard.clone(),
                        revision,
                        spec: spec.clone(),
                        context,
                        max_hits: MAX_HITS,
                    },
                });
                if let Some((peer, req)) = delegated_info {
                    self.send(
                        agent,
                        &peer,
                        task_id,
                        req,
                        progress_body(&format!("searching {shard} for {}", spec.key)),
                        Some(PROGRESS_TTL_MS),
                    );
                }
                self.mark(agent, task_id);
                true
            }
            REQUEST_INFORMATION => {
                let (can_req, depth, spec, held, retrying, delegated_info) = {
                    let t = &self.agents[agent].tasks[task_id];
                    let f = &t.facts[fi];
                    let ok = f.evidence.is_none() && !f.pending_sources() && allow_remote(t);
                    let retrying = f.sources.iter().any(|s| {
                        matches!(
                            s.state.as_str(),
                            FAILED | SRC_UNRESOLVED | SRC_LOST | SRC_UNACKED
                        )
                    });
                    let delegated_info = if t.origin.kind == DELEGATED {
                        Some((t.origin.peer.clone().unwrap(), t.origin.request))
                    } else {
                        None
                    };
                    (
                        ok,
                        t.depth_budget.saturating_sub(1),
                        f.spec.clone(),
                        t.held_items(),
                        retrying,
                        delegated_info,
                    )
                };
                if !can_req {
                    return false;
                }
                match resolution {
                    Resolution::NoSend => {
                        let already = self.agents[agent].tasks[task_id].facts[fi].remote_exhausted;
                        if !already {
                            self.agents
                                .get_mut(agent)
                                .unwrap()
                                .tasks
                                .get_mut(task_id)
                                .unwrap()
                                .facts[fi]
                                .remote_exhausted = true;
                            self.mark(agent, task_id);
                        }
                        true
                    }
                    Resolution::Unavailable => {
                        self.agents
                            .get_mut(agent)
                            .unwrap()
                            .deferred
                            .insert(task_id.to_string(), self.now + UNAVAILABLE_RETRY_MS);
                        self.push_event(
                            self.now + UNAVAILABLE_RETRY_MS,
                            EventPayload::Wake(agent.to_string()),
                        );
                        true
                    }
                    Resolution::Send {
                        recipients,
                        payload: pay_keys,
                    } => {
                        let payload: Vec<PayloadItem> = pay_keys
                            .iter()
                            .filter_map(|k| held.iter().find(|h| &h.fact == k).cloned())
                            .collect();
                        let mut reassigned = false;
                        for (recipient, rkind) in &recipients {
                            let (mid, seq, lamport) = self.next_order(agent);
                            let subtask = format!("{task_id}/{}", msg_short(&mid));
                            let body = if rkind == "delegate" {
                                delegate_body(task_id, &spec, depth, &payload)
                            } else {
                                evidence_request_body(&spec, &payload)
                            };
                            if self
                                .send_with(
                                    agent, mid, seq, lamport, recipient, &subtask, None, body, None,
                                )
                                .is_none()
                            {
                                continue;
                            }
                            if !reassigned {
                                self.retire_unacked_alternatives(agent, task_id, fi, &recipients);
                                reassigned = true;
                            }
                            if !payload.is_empty() {
                                self.inc_stat("payload_items_sent", payload.len() as u64);
                                let pbytes: u64 = payload.iter().map(|p| p.text.len() as u64).sum();
                                self.inc_stat("payload_bytes_sent", pbytes);
                            }
                            {
                                let a = self.agents.get_mut(agent).unwrap();
                                a.outstanding
                                    .insert(mid, (task_id.to_string(), spec.key.clone()));
                                let f = &mut a.tasks.get_mut(task_id).unwrap().facts[fi];
                                if f.sources
                                    .iter()
                                    .any(|s| &s.to == recipient && s.state == SRC_LOST)
                                {
                                    a.quick.insert(mid);
                                }
                                f.sources.push(Source {
                                    request: mid,
                                    to: recipient.clone(),
                                    kind: rkind.clone(),
                                    subtask,
                                    state: SENT.to_string(),
                                });
                            }
                            self.effects.push(Effect::Watch(mid));
                        }
                        if retrying && let Some((peer, req)) = delegated_info {
                            self.send(
                                agent,
                                &peer,
                                task_id,
                                req,
                                progress_body(&format!("asking again for {}", spec.key)),
                                Some(PROGRESS_TTL_MS),
                            );
                        }
                        self.mark(agent, task_id);
                        true
                    }
                    _ => false,
                }
            }
            FETCH_EVIDENCE => {
                let ev_ref = {
                    let f = &self.agents[agent].tasks[task_id].facts[fi];
                    if f.status() != FS_KNOWN_UNFETCHED {
                        return false;
                    }
                    f.evidence.as_ref().unwrap().reference.clone()
                };
                let fk = {
                    let f = &mut self
                        .agents
                        .get_mut(agent)
                        .unwrap()
                        .tasks
                        .get_mut(task_id)
                        .unwrap()
                        .facts[fi];
                    f.fetching = true;
                    f.spec.key.clone()
                };
                self.effects.push(Effect::Fetch {
                    task: task_id.to_string(),
                    fact: fk,
                    reference: ev_ref,
                });
                self.mark(agent, task_id);
                true
            }
            SHARE_FINDING => {
                let can_share = {
                    let t = &self.agents[agent].tasks[task_id];
                    let f = &t.facts[fi];
                    t.origin.kind == DELEGATED
                        && f.evidence.is_some()
                        && !f.shared
                        && f.evidence.as_ref().is_some_and(|e| e.text.is_some())
                };
                if !can_share {
                    return false;
                }
                if !self.send_finding(agent, task_id, fi) {
                    return false;
                }
                self.mark(agent, task_id);
                true
            }
            CANCEL_REDUNDANT => {
                let (has_ev, local_running, pending, fk) = {
                    let f = &self.agents[agent].tasks[task_id].facts[fi];
                    let pending: Vec<(String, String, [u8; 16])> = f
                        .sources
                        .iter()
                        .filter(|s| s.pending() || s.state == SRC_UNACKED)
                        .map(|s| (s.to.clone(), s.subtask.clone(), s.request))
                        .collect();
                    (
                        f.evidence.is_some(),
                        f.local == RUNNING,
                        pending,
                        f.spec.key.clone(),
                    )
                };
                if !has_ev || (pending.is_empty() && !local_running) {
                    return false;
                }
                {
                    let f = &mut self
                        .agents
                        .get_mut(agent)
                        .unwrap()
                        .tasks
                        .get_mut(task_id)
                        .unwrap()
                        .facts[fi];
                    for s in &mut f.sources {
                        if s.pending() || s.state == SRC_UNACKED {
                            s.state = SRC_CANCELLED.to_string();
                        }
                    }
                    if local_running {
                        f.local = ABORTED.to_string();
                    }
                }
                let reason = format!("'{fk}' already resolved");
                for (to, subtask, request) in pending {
                    self.cancel_request(agent, &to, &subtask, request, &reason);
                }
                if local_running {
                    self.effects.push(Effect::AbortLocal {
                        task: task_id.to_string(),
                        fact: fk,
                    });
                }
                self.mark(agent, task_id);
                true
            }
            _ => false,
        }
    }

    fn send_finding(&mut self, agent: &str, task_id: &str, fi: usize) -> bool {
        let (peer, req, spec, ev, context) = {
            let t = &self.agents[agent].tasks[task_id];
            let f = &t.facts[fi];
            (
                t.origin.peer.clone().unwrap(),
                t.origin.request,
                f.spec.clone(),
                f.evidence.clone().unwrap(),
                t.context.clone(),
            )
        };
        if self
            .send(
                agent,
                &peer,
                task_id,
                req,
                finding_body(&spec.key, &ev),
                None,
            )
            .is_none()
        {
            return false;
        }
        {
            let a = self.agents.get_mut(agent).unwrap();
            a.tasks.get_mut(task_id).unwrap().facts[fi].shared = true;
            if let Some(record) = Self::shared_record(
                agent,
                &spec,
                &ev.reference,
                &peer,
                req.unwrap(),
                task_id,
                &context,
            ) {
                a.shared.push(record);
            }
        }
        true
    }

    fn complete(&mut self, agent: &str, task_id: &str) {
        let mut unacked_cancels = Vec::new();
        {
            let t = self
                .agents
                .get_mut(agent)
                .unwrap()
                .tasks
                .get_mut(task_id)
                .unwrap();
            for f in &mut t.facts {
                for s in &mut f.sources {
                    if s.state == SRC_UNACKED {
                        s.state = SRC_CANCELLED.to_string();
                        unacked_cancels.push((s.to.clone(), s.subtask.clone(), s.request));
                    }
                }
            }
        }
        for (to, subtask, req) in unacked_cancels {
            self.cancel_request(agent, &to, &subtask, req, "task completed");
        }
        let origin_kind = self.agents[agent].tasks[task_id].origin.kind.clone();
        if origin_kind == ROOT {
            let answer = {
                let t = self
                    .agents
                    .get_mut(agent)
                    .unwrap()
                    .tasks
                    .get_mut(task_id)
                    .unwrap();
                t.status = PUBLISHING.to_string();
                t.render_answer()
            };
            self.effects.push(Effect::Tool {
                task: task_id.to_string(),
                fact: None,
                call: ToolCall::Publish {
                    task_id: task_id.to_string(),
                    answer,
                },
            });
            return;
        }
        if origin_kind == DELEGATED {
            let n_facts = self.agents[agent].tasks[task_id].facts.len();
            for fi in 0..n_facts {
                let should_share = {
                    let f = &self.agents[agent].tasks[task_id].facts[fi];
                    f.evidence.is_some() && !f.shared
                };
                if should_share {
                    self.send_finding(agent, task_id, fi);
                }
            }
            let t = self.agents[agent].tasks[task_id].clone();
            let peer = t.origin.peer.clone().unwrap();
            let req = t.origin.request;
            self.send(agent, &peer, &t.id, req, result_body(&t), None);
        } else if origin_kind == LOOKUP {
            let t = self.agents[agent].tasks[task_id].clone();
            let body = evidence_response_body(&t);
            let peer = t.origin.peer.clone().unwrap();
            let req = t.origin.request.unwrap();
            if let Some(f) = t.facts.first()
                && let Some(ev) = &f.evidence
                && let Some(rec) = Self::shared_record(
                    agent,
                    &f.spec,
                    &ev.reference,
                    &peer,
                    req,
                    &t.id,
                    &t.context,
                )
            {
                self.agents.get_mut(agent).unwrap().shared.push(rec);
            }
            self.send(agent, &peer, &t.id, Some(req), body, None);
        } else if origin_kind == CORRECTION {
            let t = self.agents[agent].tasks[task_id].clone();
            let peer = t.origin.peer.clone().unwrap();
            let their_task = t.origin.their_task.clone().unwrap();
            let req = t.origin.request.unwrap();
            let supersedes = t.origin.supersedes.unwrap();
            let replacement: Vec<EvidenceRef> = t
                .facts
                .first()
                .and_then(|f| f.evidence.as_ref())
                .map(|e| vec![e.reference.clone()])
                .unwrap_or_default();
            if let Some(first_repl) = replacement.first() {
                for s in &mut self.agents.get_mut(agent).unwrap().shared {
                    if s.request == req && s.hash == supersedes {
                        s.hash = first_repl.hash;
                    }
                }
            }
            let body = Body::Correction {
                fact: t
                    .facts
                    .first()
                    .map(|f| f.spec.key.clone())
                    .unwrap_or_default(),
                supersedes,
                replacement,
                reason: format!("source document changed ({})", t.id),
            };
            self.send_correction(agent, &peer, &their_task, req, body, 1, Vec::new());
        }
        {
            let t = self
                .agents
                .get_mut(agent)
                .unwrap()
                .tasks
                .get_mut(task_id)
                .unwrap();
            t.result = Some(t.result_status().to_string());
            t.status = DONE.to_string();
            t.completions += 1;
        }
        self.effects.push(Effect::Emit(RuntimeEvent::TaskCompleted {
            agent: agent.to_string(),
            task: task_id.to_string(),
            is_root: false,
        }));
    }

    // ------------------------------------------------------------------ outcomes
    pub fn root_task(&self, root_id: &str) -> Option<&Task> {
        let spec = self.tasks_eff.get(root_id)?;
        let a = self.agents.get(&spec.assignee)?;
        a.tasks.get(root_id)
    }

    pub fn root_correct(&self, root_id: &str) -> bool {
        let Some(t) = self.root_task(root_id) else {
            return false;
        };
        if t.status != DONE {
            return false;
        }
        let answer = t.render_answer();
        self.tasks_eff[root_id]
            .expected
            .values()
            .all(|v| answer.contains(v.as_str()))
    }

    pub fn all_roots_correct(&self) -> bool {
        self.task_order.iter().all(|tid| self.root_correct(tid))
    }

    pub fn evidence_text(&self, e: Option<&Evidence>) -> Option<String> {
        let e = e?;
        if let Some(ref t) = e.text {
            return Some(t.clone());
        }
        let data = self.artifacts.get(&e.reference.hash)?;
        let (ok, text) = extract_span(&e.reference, data);
        if ok { Some(text) } else { None }
    }

    pub fn subtask_ok(&self, agent: &str, task_id: &str) -> Option<bool> {
        let t = self.agents.get(agent)?.tasks.get(task_id)?;
        let spec = self.tasks_eff.get(task_root(task_id));
        let expected = spec.map(|s| &s.expected)?;
        let judged: Vec<&FactState> = t
            .facts
            .iter()
            .filter(|f| expected.contains_key(&f.spec.key))
            .collect();
        if judged.is_empty() {
            return None;
        }
        if t.status != DONE {
            return Some(false);
        }
        for f in judged {
            let text = self.evidence_text(f.evidence.as_ref());
            match text {
                None => return Some(false),
                Some(ref txt) if !txt.contains(expected[&f.spec.key].as_str()) => {
                    return Some(false);
                }
                _ => {}
            }
            if t.origin.kind == DELEGATED && !f.shared {
                return Some(false);
            }
        }
        Some(true)
    }

    pub fn summary(&self) -> EpisodeSummary {
        let tasks = self
            .task_order
            .iter()
            .map(|rid| {
                let spec = &self.tasks_eff[rid];
                let t = self.root_task(rid);
                TaskSummaryRow {
                    id: rid.clone(),
                    assignee: spec.assignee.clone(),
                    answer: t.filter(|x| x.status == DONE).map(Task::render_answer),
                    correct: self.root_correct(rid),
                    completions: t.map(|x| x.completions).unwrap_or(0),
                    cancelled: t.is_some_and(|x| x.status == CANCELLED),
                }
            })
            .collect();
        EpisodeSummary {
            simulator_version: GENERATOR_VERSION.to_string(),
            t_ms: self.now,
            timed_out: !self.queue.is_empty(),
            event_cap_hit: self.event_cap_hit,
            tasks,
            steps: self.counters.steps,
            messages: self.counters.messages,
            bytes: self.counters.bytes,
            compute: self.counters.compute,
            counters: self.stats.clone(),
        }
    }

    pub fn outcome(&self) -> EpisodeOutcome {
        let cap = self.event_cap_hit;
        let mut roots = BTreeMap::new();
        for rid in &self.task_order {
            roots.insert(rid.clone(), (!cap) && self.root_correct(rid));
        }
        let n_ok = roots.values().filter(|&&v| v).count();
        let success = (n_ok as f64) / (roots.len().max(1) as f64);
        let all_correct = roots.values().all(|&v| v);
        let messages_by_kind = self
            .by_kind
            .iter()
            .map(|(k, &(m, b))| {
                (
                    k.clone(),
                    MessageKindCount {
                        messages: m,
                        bytes: b,
                    },
                )
            })
            .collect();
        EpisodeOutcome {
            roots,
            success,
            all_correct,
            messages: self.counters.messages,
            bytes: self.counters.bytes,
            steps: self.counters.steps,
            compute: self.counters.compute,
            time_ms: self.last_active,
            timed_out: !self.queue.is_empty() && !cap,
            event_cap_hit: cap,
            backend_calls: self.stats["backend_calls"],
            events_ingested: self.stats["events_ingested"],
            budget: self.budget,
            budget_used: self.budget_used(),
            budget_exhausted: self.budget_exhausted(),
            intervention_dropped: self.stats["intervention_dropped"],
            intervention_delayed: self.stats["intervention_delayed"],
            intervention_reordered: self.stats["intervention_reordered"],
            intervention_peer_down: self.stats["intervention_peer_down"],
            comm_useful: self.comm_useful,
            messages_by_kind,
            counters: self.stats.clone(),
        }
    }

    // ------------------------------------------------------------------ privileged (critic only)
    fn fact_request(&self, key: &str) -> Option<(FactSpec, Option<String>)> {
        for rid in &self.task_order {
            let t = &self.tasks_eff[rid];
            let spec = task_spec_from_scenario(t);
            for f in spec.facts {
                if f.key == key {
                    return Some((f, t.expected.get(key).cloned()));
                }
            }
        }
        None
    }

    pub fn true_holders(&self, key: &str) -> Vec<String> {
        let Some((spec, value)) = self.fact_request(key) else {
            return Vec::new();
        };
        let mut truth: HashMap<String, String> = HashMap::new();
        for rid in &self.task_order {
            for (k, v) in &self.tasks_eff[rid].expected {
                truth.insert(k.clone(), v.clone());
            }
        }
        let (query, _) = resolve_query(&spec, |need| truth.get(&need.0).cloned());
        let Some(q) = query else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for s in self.shards.values() {
            let hits = search_documents(&s.owner, &s.id, &s.docs, &q, MAX_HITS);
            if !hits.is_empty()
                && hits
                    .iter()
                    .any(|(_, text)| value.as_ref().is_none_or(|v| text.contains(v.as_str())))
                && !out.contains(&s.owner)
            {
                out.push(s.owner.clone());
            }
        }
        out.sort();
        out
    }
}

fn task_spec_from_scenario(t: &ScenarioTask) -> TaskSpec {
    let mut rules: BTreeMap<String, (String, String)> = BTreeMap::new();
    for f in &t.facts {
        if let Some(v) = &f.value {
            rules.insert(f.key.clone(), (v.after.clone(), v.before.clone()));
        }
    }
    let facts = t
        .facts
        .iter()
        .map(|f| {
            let needs = f
                .needs
                .iter()
                .filter_map(|n| rules.get(n).map(|(a, b)| (n.clone(), a.clone(), b.clone())))
                .collect();
            FactSpec {
                key: f.key.clone(),
                topic: f.topic.clone(),
                query: f.query.clone(),
                max_sources: f.max_sources,
                needs,
            }
        })
        .collect();
    TaskSpec {
        id: t.id.clone(),
        question: t.question.clone(),
        facts,
        answer_template: t.answer_template.clone(),
    }
}

/// Exact mirror of `sim/world.py::run_scenario`.
pub fn run_scenario(
    scenario: &Scenario,
    mut cfg: WorldConfig,
) -> Result<RunScenarioRecords, String> {
    validate_scenario(scenario).map_err(|e| e.to_string())?;
    cfg.record = true;
    let mut w = World::new(scenario, cfg)?;
    w.start();
    w.run()?;
    let ingest = w
        .trace_ingest
        .as_deref()
        .unwrap_or(&[])
        .iter()
        .map(|r| IngestRecord {
            agent: r.agent.clone(),
            epoch: r.epoch,
            offset: r.offset,
            kind: r.kind.clone(),
            text: r.text.clone(),
            t_ms: None,
        })
        .collect();
    let decisions = w
        .trace_decisions
        .as_deref()
        .unwrap_or(&[])
        .iter()
        .map(|d| DecisionRecord {
            agent: d.agent.clone(),
            task: d.task.clone(),
            snapshot: d.snapshot.clone(),
            packet: d.packet.clone(),
            candidates: d.candidates.clone(),
            chosen: d.chosen,
            communication: d.communication.clone(),
            outcome: d.outcome.clone(),
            t_ms: None,
        })
        .collect();
    let sent = w
        .trace_sent
        .as_deref()
        .unwrap_or(&[])
        .iter()
        .map(|m| SentRecord {
            from: m.from.clone(),
            to: m.to.clone(),
            task: m.task.clone(),
            kind: m.kind.clone(),
            msg: m.msg.clone(),
            bytes: m.bytes,
            t_ms: None,
        })
        .collect();
    Ok(RunScenarioRecords {
        ingest,
        decisions,
        sent,
        events: w.trace_events.clone().unwrap_or_default(),
        summary: w.summary(),
        outcome: w.outcome(),
    })
}

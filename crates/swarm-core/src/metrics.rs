//! Runtime metrics: counters, latency histograms (p50/p95/p99), per-task and per-kind traffic.
//! Exported as JSON for inspection; never part of the wire protocol.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

use hdrhistogram::Histogram;
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use swarm_model::BackendKind;

use crate::protocol::BodyKind;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum TransportLabel {
    /// All agents in one process; irpc local channels, no serialization.
    LocalProcess,
    /// Separate endpoints/processes over Iroh on the loopback interface.
    LoopbackNetwork,
    /// Iroh between hosts.
    RealNetwork,
}

impl TransportLabel {
    pub fn label(self) -> &'static str {
        match self {
            TransportLabel::LocalProcess => "local-process",
            TransportLabel::LoopbackNetwork => "loopback-network",
            TransportLabel::RealNetwork => "real-network",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MeasurementLabel {
    pub transport: TransportLabel,
    pub backend: BackendKind,
}

macro_rules! counters {
    ($($variant:ident => $name:literal),* $(,)?) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum Counter { $($variant),* }
        impl Counter {
            pub const ALL: &'static [Counter] = &[$(Counter::$variant),*];
            pub fn name(self) -> &'static str {
                match self { $(Counter::$variant => $name),* }
            }
        }
    };
}

counters! {
    MessagesSent => "messages_sent",
    BytesSent => "bytes_sent",
    MessagesReceived => "messages_received",
    Delivered => "delivered",
    Duplicates => "duplicates",
    Coalesced => "coalesced",
    Overloaded => "overloaded",
    Retries => "retries",
    Rejected => "rejected",
    RejectedProtocolVersion => "rejected_protocol_version",
    RejectedTooLarge => "rejected_too_large",
    RejectedOversizeFrame => "rejected_oversize_frame",
    RejectedUnbound => "rejected_unbound_sender",
    RejectedNotAdmitted => "rejected_not_admitted",
    RejectedLatent => "rejected_latent",
    RejectedRevision => "rejected_model_revision",
    Expired => "expired",
    TransportErrors => "transport_errors",
    Decisions => "decisions",
    InvalidActions => "invalid_actions",
    RequestTimeouts => "request_timeouts",
    RequestsLost => "requests_lost",
    RequestsStalled => "requests_stalled",
    RequestsWithdrawn => "requests_withdrawn",
    RepliesLost => "replies_lost",
    CorrectionsLost => "corrections_lost",
    LivenessRedecisions => "liveness_redecisions",
    IngestFailures => "ingest_failures",
    ModelStateResyncs => "model_state_resyncs",
    ModelStateUnhealthy => "model_state_unhealthy",
    BackendConnectionLost => "backend_connection_lost",
    PayloadItemsSent => "payload_items_sent",
    PayloadBytesSent => "payload_bytes_sent",
    RequestsUnresolved => "requests_unresolved",
    PlaceholdersUnresolved => "placeholders_unresolved",
    TaskUpdates => "task_updates",
    FactsDropped => "facts_dropped",
    BackendCalls => "backend_calls",
    BackendTimeUs => "backend_time_us",
    InterventionDropped => "intervention_dropped",
    InterventionDelayed => "intervention_delayed",
    InterventionReordered => "intervention_reordered",
    InterventionPeerDown => "intervention_peer_down",
    StaleDecisions => "stale_decisions",
    StaleResults => "stale_results",
    DuplicateWork => "duplicate_work",
    ContradictionsDetected => "contradictions_detected",
    ContradictionsDropped => "contradictions_dropped",
    CancelsSent => "cancels_sent",
    TasksCancelled => "tasks_cancelled",
    TasksArchived => "tasks_archived",
    CorrectionsArchived => "corrections_archived",
    ToolsExecuted => "tools_executed",
    ToolsCached => "tools_cached",
    ToolsAborted => "tools_aborted",
    SideEffectsApplied => "side_effects_applied",
    SideEffectsSuppressed => "side_effects_suppressed",
    PublicationsStale => "publications_stale",
    ReportsRetracted => "reports_retracted",
    DependentsInvalidated => "dependents_invalidated",
    EvidenceFetched => "evidence_fetched",
    ArtifactBytes => "artifact_bytes",
    CorrectionsApplied => "corrections_applied",
    DocUpdatesRedelivered => "doc_updates_redelivered",
    DocUpdatesDuplicate => "doc_updates_duplicate",
    TasksCompleted => "tasks_completed",
    EventsIngested => "events_ingested",
    IngestCalls => "ingest_calls",
    IngestTimeUs => "ingest_time_us",
    CoordinatorDecisions => "coordinator_decisions",
    CoordinationInvalid => "coordination_invalid",
    Reassignments => "reassignments",
    StatusRequests => "status_requests",
    StatusReplies => "status_replies",
    DecidedWait => "decided.wait",
    DecidedDefer => "decided.defer",
    DecidedSearchLocal => "decided.search_local",
    DecidedRequestInformation => "decided.request_information",
    DecidedFetchEvidence => "decided.fetch_evidence",
    DecidedShareFinding => "decided.share_finding",
    DecidedCancelRedundant => "decided.cancel_redundant",
    DecidedComplete => "decided.complete",
    DecidedRunCommand => "decided.run_command",
    DecidedAssignFact => "decided.assign_fact",
    DecidedReassignFact => "decided.reassign_fact",
    DecidedAssignSubtask => "decided.assign_subtask",
    DecidedAskStatus => "decided.ask_status",
    DecidedAggregate => "decided.aggregate",
    DecidedSpawnChild => "decided.spawn_child",
    DecidedCloneSelf => "decided.clone_self",
    DecidedSpecialize => "decided.specialize",
    DecidedRetireChild => "decided.retire_child",
    AgentsSpawned => "agents_spawned",
    AgentsCloned => "agents_cloned",
    AgentsRetired => "agents_retired",
    ForksShared => "forks_shared",
    AgentsSpecialized => "agents_specialized",
    PeakAgents => "peak_agents",
    GrowthRefusedAgents => "growth_refused.agent_budget",
    GrowthRefusedMemory => "growth_refused.memory_budget",
    GrowthRefusedChildren => "growth_refused.children",
    GrowthRefusedGeneration => "growth_refused.generation",
    GrowthRefusedCooldown => "growth_refused.cooldown",
    GrowthRefusedOther => "growth_refused.other",
    CommandsProposed => "commands_proposed",
    CommandsProposalFailures => "commands_proposal_failures",
    CommandsRan => "commands_ran",
    CommandsFailed => "commands_failed",
    CommandsReplayed => "commands_replayed",
    CommandsProposalExpired => "commands_proposal_expired",
    SqlStatements => "sql_statements",
    SqlOk => "sql_ok",
    SqlRejected => "sql_rejected",
    SqlFailed => "sql_failed",
    SqlTruncated => "sql_truncated",
    SqlRows => "sql_rows",
    PacketNotes => "packet_notes",
    LatentComposed => "latent_composed",
    LatentComposeUnsupported => "latent_compose_unsupported",
    LatentComposeFailed => "latent_compose_failed",
    LatentSent => "latent_sent",
    LatentBytesSent => "latent_bytes_sent",
    LatentIngested => "latent_ingested",
    LatentBytesIngested => "latent_bytes_ingested",
}

/// Prefix of the per-kind committed-decision counters (`decided.<kind>`).
pub const DECIDED_PREFIX: &str = "decided.";

impl Counter {
    /// Committed-decision counter of an action kind (`None` for kinds outside the catalog).
    pub fn decided(kind: &str) -> Option<Counter> {
        use swarm_model::catalog::*;
        Some(match kind {
            WAIT => Counter::DecidedWait,
            DEFER => Counter::DecidedDefer,
            SEARCH_LOCAL => Counter::DecidedSearchLocal,
            REQUEST_INFORMATION => Counter::DecidedRequestInformation,
            FETCH_EVIDENCE => Counter::DecidedFetchEvidence,
            SHARE_FINDING => Counter::DecidedShareFinding,
            CANCEL_REDUNDANT => Counter::DecidedCancelRedundant,
            COMPLETE => Counter::DecidedComplete,
            RUN_COMMAND => Counter::DecidedRunCommand,
            ASSIGN_FACT => Counter::DecidedAssignFact,
            REASSIGN_FACT => Counter::DecidedReassignFact,
            ASSIGN_SUBTASK => Counter::DecidedAssignSubtask,
            ASK_STATUS => Counter::DecidedAskStatus,
            AGGREGATE => Counter::DecidedAggregate,
            SPAWN_CHILD => Counter::DecidedSpawnChild,
            CLONE_SELF => Counter::DecidedCloneSelf,
            SPECIALIZE => Counter::DecidedSpecialize,
            RETIRE_CHILD => Counter::DecidedRetireChild,
            _ => return None,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hist {
    /// Envelope encode (postcard) time; only on paths that actually serialize.
    SerializeUs,
    /// Send -> delivery status round trip, including transport.
    TransportUs,
    /// Admission to recipient inbox -> agent picks it up.
    QueueWaitUs,
    /// Backend `ingest` call time (one batch across agents).
    IngestUs,
    /// Snapshot + read + score for one decision.
    DecisionUs,
    /// Artifact fetch time.
    FetchUs,
}

impl Hist {
    pub const ALL: [Hist; 6] = [
        Hist::SerializeUs,
        Hist::TransportUs,
        Hist::QueueWaitUs,
        Hist::IngestUs,
        Hist::DecisionUs,
        Hist::FetchUs,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Hist::SerializeUs => "serialize_us",
            Hist::TransportUs => "transport_us",
            Hist::QueueWaitUs => "queue_wait_us",
            Hist::IngestUs => "ingest_us",
            Hist::DecisionUs => "decision_us",
            Hist::FetchUs => "fetch_us",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Traffic {
    pub messages: u64,
    pub bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HistSummary {
    pub count: u64,
    pub p50: u64,
    pub p95: u64,
    pub p99: u64,
    pub max: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MetricsReport {
    pub label: MeasurementLabel,
    pub counters: BTreeMap<String, u64>,
    pub histograms: BTreeMap<String, HistSummary>,
    pub per_task: BTreeMap<String, Traffic>,
    pub per_kind: BTreeMap<String, Traffic>,
}

pub struct Metrics {
    label: MeasurementLabel,
    counters: Vec<AtomicU64>,
    hists: Vec<Mutex<Histogram<u64>>>,
    per_task: Mutex<BTreeMap<String, Traffic>>,
    per_kind: Mutex<BTreeMap<BodyKind, Traffic>>,
    latent_enabled: AtomicBool,
}

impl Metrics {
    pub fn new(label: MeasurementLabel) -> Self {
        Self {
            label,
            counters: Counter::ALL.iter().map(|_| AtomicU64::new(0)).collect(),
            hists: Hist::ALL
                .iter()
                .map(|_| {
                    Mutex::new(Histogram::new_with_bounds(1, 60_000_000, 3).expect("valid bounds"))
                })
                .collect(),
            per_task: Mutex::new(BTreeMap::new()),
            per_kind: Mutex::new(BTreeMap::new()),
            latent_enabled: AtomicBool::new(false),
        }
    }

    pub fn label(&self) -> &MeasurementLabel {
        &self.label
    }

    /// Include latent-specific counters in reports for runs with the opt-in channel enabled.
    pub fn enable_latent_metrics(&self) {
        self.latent_enabled.store(true, Ordering::Relaxed);
    }

    pub fn incr(&self, c: Counter) {
        self.add(c, 1);
    }

    pub fn add(&self, c: Counter, n: u64) {
        self.counters[c as usize].fetch_add(n, Ordering::Relaxed);
    }

    /// Raises a gauge counter to at least `n`.
    pub fn raise(&self, c: Counter, n: u64) {
        self.counters[c as usize].fetch_max(n, Ordering::Relaxed);
    }

    pub fn get(&self, c: Counter) -> u64 {
        self.counters[c as usize].load(Ordering::Relaxed)
    }

    pub fn record(&self, h: Hist, d: Duration) {
        let us = (d.as_micros() as u64).clamp(1, 60_000_000);
        self.hists[h as usize].lock().record(us).ok();
    }

    /// Accounts one sent message to its root task and body kind.
    pub fn sent(&self, root_task: &str, kind: BodyKind, bytes: u64) {
        self.incr(Counter::MessagesSent);
        self.add(Counter::BytesSent, bytes);
        {
            let mut t = self.per_task.lock();
            let e = t.entry(root_task.to_owned()).or_default();
            e.messages += 1;
            e.bytes += bytes;
        }
        let mut k = self.per_kind.lock();
        let e = k.entry(kind).or_default();
        e.messages += 1;
        e.bytes += bytes;
    }

    pub fn report(&self) -> MetricsReport {
        MetricsReport {
            label: self.label.clone(),
            counters: Counter::ALL
                .iter()
                .filter(|c| {
                    self.latent_enabled.load(Ordering::Relaxed)
                        || !matches!(
                            **c,
                            Counter::LatentComposed
                                | Counter::LatentComposeUnsupported
                                | Counter::LatentComposeFailed
                                | Counter::LatentSent
                                | Counter::LatentBytesSent
                                | Counter::LatentIngested
                                | Counter::LatentBytesIngested
                        )
                })
                .map(|c| (c.name().to_owned(), self.get(*c)))
                .collect(),
            histograms: Hist::ALL
                .iter()
                .map(|h| {
                    let hist = self.hists[*h as usize].lock();
                    (
                        h.name().to_owned(),
                        HistSummary {
                            count: hist.len(),
                            p50: hist.value_at_quantile(0.50),
                            p95: hist.value_at_quantile(0.95),
                            p99: hist.value_at_quantile(0.99),
                            max: hist.max(),
                        },
                    )
                })
                .collect(),
            per_task: self.per_task.lock().clone(),
            per_kind: self
                .per_kind
                .lock()
                .iter()
                .map(|(k, v)| (k.name().to_owned(), *v))
                .collect(),
        }
    }
}

//! Structured runtime events for inspection (JSONL export, see docs/TRACE_FORMAT.md) and
//! scenario triggers. Separate from the binary per-agent event log and the wire protocol.

use std::io::Write;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use swarm_model::{CandidateAction, CandidateScore, DecisionPacket, StateVersion};
use tokio::sync::mpsc;

use crate::protocol::{AgentId, BackendKind, BodyKind, ControlEvent, TaskId};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DecisionOutcome {
    /// Validated against the live task version and executed.
    Committed,
    /// The task changed materially while deciding; discarded and redone.
    Stale,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProtocolDirection {
    Send,
    Receive,
}

/// Non-reversible latent metadata retained in an `ingest` trace (never vector bytes).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LatentTrace {
    pub revision: String,
    pub rows: u32,
    pub sha256: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum RuntimeEvent {
    /// An agent started from another agent's saved recurrent state (docs/RESULTS.md, "Seeded
    /// agents"): the model's memory is the seed's, the tasks are this run's.
    AgentSeeded {
        agent: AgentId,
        source_agent: AgentId,
        source_checkpoint: String,
        epoch: u64,
        offset: u64,
        digest: Option<String>,
    },
    AgentStarted {
        agent: AgentId,
        node: String,
        backend: BackendKind,
    },
    TaskAssigned {
        agent: AgentId,
        task: TaskId,
        origin: String,
    },
    /// One event exactly as passed to the backend's `ingest`.
    Ingest {
        agent: AgentId,
        epoch: u64,
        offset: u64,
        kind: String,
        text: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        latent: Option<LatentTrace>,
        /// Re-ingested while recovering from the event log.
        replay: bool,
    },
    /// Full decision record: packet, candidates, raw scores, choice and outcome.
    Decision {
        agent: AgentId,
        task: TaskId,
        backend: BackendKind,
        /// Actor kind of the deciding agent (`worker` / `coordinator`).
        #[serde(default)]
        actor: crate::protocol::Actor,
        snapshot: StateVersion,
        packet: DecisionPacket,
        candidates: Vec<CandidateAction>,
        scores: Vec<CandidateScore>,
        chosen: usize,
        /// Communication step of a `request_information` decision: policy, (learned)
        /// request + scores, plan, chosen payload keys and what was sent.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        communication: Option<Box<crate::policy::CommTrace>>,
        outcome: DecisionOutcome,
        /// Why the runtime rejected the chosen coordination action at commit (validation
        /// against live state); `None` when it was executed or is not a coordination kind.
        #[serde(default)]
        rejected: Option<String>,
        /// Per-component raw scores (e.g. `hybrid`, `djev`) in candidate order, when the
        /// backend reports them.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        component_scores: Option<std::collections::BTreeMap<String, Vec<Option<f32>>>>,
        /// The backend's fusion report, when it combines components.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        fusion: Option<Box<swarm_model::Fusion>>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        djev_ms: Option<f64>,
        /// Candidate kinds the serving head was not trained on (e.g. growth kinds).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        untrained_kinds: Option<Vec<String>>,
        /// Live-only sensorium inputs (the packet's `self.*` block re-renders from these
        /// and the log prefix); only with the sensorium on.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        sensorium: Option<Box<crate::sensorium::Sensed>>,
        /// Retrieved cases (store digest, ids and fused scores); only with case memory on.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cases: Option<Box<crate::cases::Retrieved>>,
        latency_us: u64,
        snapshot_material: u64,
        live_material: u64,
    },
    MessageSent {
        from: AgentId,
        to: AgentId,
        task: TaskId,
        kind: BodyKind,
        msg: String,
        bytes: u64,
    },
    MessageReceived {
        agent: AgentId,
        from: AgentId,
        task: TaskId,
        kind: BodyKind,
        msg: String,
        queue_wait_us: u64,
    },
    /// Actor-kind and request/receipt conformance at the send or receive boundary.
    ProtocolCheck {
        agent: AgentId,
        peer: AgentId,
        task: TaskId,
        kind: BodyKind,
        msg: String,
        direction: ProtocolDirection,
        valid: bool,
        reason: Option<String>,
    },
    DeliveryFailed {
        from: AgentId,
        to: AgentId,
        kind: BodyKind,
        msg: String,
        reason: String,
    },
    ToolStarted {
        agent: AgentId,
        task: TaskId,
        tool: String,
    },
    ToolFinished {
        agent: AgentId,
        task: TaskId,
        tool: String,
        cached: bool,
    },
    ToolAborted {
        agent: AgentId,
        task: TaskId,
        tool: String,
    },
    /// The task environment answered a proposal request (or refused). Proposals are offered
    /// as `run_command` candidates by the next decision of the task.
    CommandProposed {
        agent: AgentId,
        task: TaskId,
        proposals: Vec<crate::environment::Proposal>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        error: Option<String>,
    },
    /// One command ran in the task environment: bounded output, never its full text (the
    /// text is in the task's observations).
    CommandRan {
        agent: AgentId,
        task: TaskId,
        step: u32,
        command: String,
        exit_code: Option<i32>,
        timed_out: bool,
        truncated: bool,
        stdout_bytes: u64,
        stderr_bytes: u64,
    },
    /// The runtime executed one statement against the run's shared database. The statement and
    /// its bounded result are here (the DB's contents are external state; this is the record).
    SqlRan {
        agent: AgentId,
        task: TaskId,
        step: u32,
        statement: String,
        rows_returned: u32,
        rows_changed: u64,
        truncated: bool,
        elapsed_us: u64,
    },
    FactKnown {
        agent: AgentId,
        task: TaskId,
        fact: String,
        from: AgentId,
        reference: String,
    },
    EvidenceFetched {
        agent: AgentId,
        task: TaskId,
        fact: String,
        bytes: u64,
        text: String,
    },
    StaleResult {
        agent: AgentId,
        task: TaskId,
        kind: BodyKind,
        from: AgentId,
    },
    /// A text arrived for a fact whose evidence was already held, and the two disagree on
    /// every number they name (issue #53, step 1). Observational: the reply is still applied
    /// or dropped exactly as before, and no decision reads this record.
    Contradiction {
        agent: AgentId,
        task: TaskId,
        fact: String,
        /// `EvidenceRef::label()` of the evidence already held, and the agent that supplied it.
        held: String,
        held_from: AgentId,
        /// `EvidenceRef::label()` of the arriving text, and the agent that sent it.
        incoming: String,
        incoming_from: AgentId,
        /// The numbers each side names, so a record can be re-judged without the traces.
        held_values: Vec<String>,
        incoming_values: Vec<String>,
    },
    CorrectionApplied {
        agent: AgentId,
        task: TaskId,
        fact: String,
    },
    /// Evidence of `fact` became invalid (a document it read, or the value of a fact its
    /// query needed, changed; or the sink refused a publication that read it): the fact is
    /// obtained again.
    EvidenceDropped {
        agent: AgentId,
        task: TaskId,
        fact: String,
    },
    TaskCompleted {
        agent: AgentId,
        task: TaskId,
        status: String,
        answer: String,
        root: bool,
    },
    TaskCancelled {
        agent: AgentId,
        task: TaskId,
        reason: String,
    },
    TaskUpdated {
        agent: AgentId,
        task: TaskId,
        dropped: Vec<String>,
        added: Vec<String>,
    },
    /// `agent` created `child` (committed `spawn_child` / `clone_self`).
    AgentSpawned {
        agent: AgentId,
        child: AgentId,
        /// `spawn` (fresh state) or `clone` (state forked at `fork_offset`).
        kind: String,
        actor: crate::protocol::Actor,
        supervisor: Option<AgentId>,
        responsibilities: Vec<String>,
        holdings_shard: Option<String>,
        generation: u8,
        fork_offset: Option<u64>,
    },
    /// A clone's state was forked from `agent`'s at `offset`: the backend's state digests of
    /// both right after the restore (`None` = the backend has no digest op).
    AgentForked {
        agent: AgentId,
        child: AgentId,
        offset: u64,
        parent_digest: Option<String>,
        child_digest: Option<String>,
        equal: Option<bool>,
    },
    /// `agent` retired its child `child`.
    AgentRetired { agent: AgentId, child: AgentId },
    /// `agent` changed its advertised responsibilities.
    AgentSpecialized {
        agent: AgentId,
        responsibilities: Vec<String>,
    },
    /// An open task had neither pending work nor a scheduled decision (its last committed
    /// choice was a no-op or invalid): a re-decision was scheduled after `delay_ms`.
    LivenessRedecision {
        agent: AgentId,
        task: TaskId,
        /// Kind of the last committed choice for the task (`None` if none this lifetime).
        last_choice: Option<String>,
        /// Whether that choice passed validation on the live state.
        last_valid: Option<bool>,
        delay_ms: u64,
        /// Consecutive re-schedules without progress (backoff exponent).
        streak: u32,
    },
    /// A model `ingest` of `events` events starting at `first_offset` failed; they stay
    /// queued and are sent again (same offsets) after `retry_in_ms`.
    IngestFailed {
        agent: AgentId,
        first_offset: u64,
        events: usize,
        error: String,
        retry_in_ms: u64,
    },
    /// The backend's state of `agent` was at `expected` while the runtime sent `sent`:
    /// `action` = `dropped_applied` (the backend already had those events) or
    /// `reingested_from_log` (events re-rendered from the durable event log).
    ModelStateResync {
        agent: AgentId,
        expected: u64,
        sent: u64,
        action: String,
    },
    /// The agent's model state could not be kept in step with its event log; the agent
    /// stops deciding (and ingesting).
    ModelStateUnhealthy { agent: AgentId, reason: String },
    /// An evaluation ablation acted on a message (`drop`, `delay`, `shuffle`, `peer-down`).
    Intervention {
        action: String,
        from: AgentId,
        to: AgentId,
        kind: BodyKind,
        msg: String,
    },
    DocumentUpdated {
        agent: AgentId,
        shard: String,
        doc: String,
    },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Stamped {
    pub t_ms: u64,
    #[serde(flatten)]
    pub event: RuntimeEvent,
}

impl RuntimeEvent {
    /// Trigger-relevant subset streamed to controllers.
    pub fn control_event(&self) -> Option<ControlEvent> {
        Some(match self {
            RuntimeEvent::FactKnown { agent, fact, .. } => ControlEvent::FactKnown {
                agent: agent.clone(),
                fact: fact.clone(),
            },
            RuntimeEvent::EvidenceFetched { agent, fact, .. } => ControlEvent::EvidenceFetched {
                agent: agent.clone(),
                fact: fact.clone(),
            },
            RuntimeEvent::ToolStarted { agent, task, tool } => ControlEvent::ToolStarted {
                agent: agent.clone(),
                task: task.clone(),
                tool: tool.clone(),
            },
            RuntimeEvent::ToolAborted { agent, .. } => ControlEvent::ToolAborted {
                agent: agent.clone(),
            },
            RuntimeEvent::TaskCompleted {
                agent, task, root, ..
            } => ControlEvent::TaskCompleted {
                agent: agent.clone(),
                task: task.clone(),
                root: *root,
            },
            RuntimeEvent::TaskCancelled { agent, task, .. } => ControlEvent::TaskCancelled {
                agent: agent.clone(),
                task: task.clone(),
            },
            RuntimeEvent::CorrectionApplied { agent, .. } => ControlEvent::CorrectionApplied {
                agent: agent.clone(),
            },
            _ => return None,
        })
    }
}

/// Fan-out of runtime events to subscribers (scenario driver, JSONL writer, tests).
/// Control events (the trigger-relevant subset) are also numbered and kept in a bounded
/// log so controller subscriptions can resume without gaps.
pub struct EventBus {
    start: Instant,
    sim_clock: Option<Arc<crate::clock::SimClock>>,
    inner: Mutex<BusInner>,
}

/// Max control events kept for resuming subscriptions (oldest dropped first).
const CONTROL_LOG_CAP: usize = 1 << 16;

#[derive(Default)]
struct BusInner {
    subscribers: Vec<mpsc::UnboundedSender<Arc<Stamped>>>,
    /// Sequence number of `control[0]`.
    control_first: u64,
    control: std::collections::VecDeque<ControlEvent>,
}

impl Default for EventBus {
    fn default() -> Self {
        Self {
            start: Instant::now(),
            sim_clock: None,
            inner: Mutex::new(BusInner::default()),
        }
    }
}

impl EventBus {
    pub fn with_sim_clock(sim_clock: Option<Arc<crate::clock::SimClock>>) -> Self {
        Self {
            start: Instant::now(),
            sim_clock,
            inner: Mutex::new(BusInner::default()),
        }
    }
    pub fn subscribe(&self) -> mpsc::UnboundedReceiver<Arc<Stamped>> {
        let (tx, rx) = mpsc::unbounded_channel();
        self.inner.lock().subscribers.push(tx);
        rx
    }

    /// Subscribes to all events and returns, atomically with it, the control-event
    /// backlog from sequence number `from` (clamped to what the log still holds; `None` =
    /// no backlog) and the sequence number of the first backlog item. Control events in
    /// the returned receiver continue exactly after the backlog.
    pub fn subscribe_control(
        &self,
        from: Option<u64>,
    ) -> (
        u64,
        Vec<ControlEvent>,
        mpsc::UnboundedReceiver<Arc<Stamped>>,
    ) {
        let (tx, rx) = mpsc::unbounded_channel();
        let mut inner = self.inner.lock();
        let end = inner.control_first + inner.control.len() as u64;
        let start = from.map_or(end, |f| f.clamp(inner.control_first, end));
        let backlog = inner
            .control
            .iter()
            .skip((start - inner.control_first) as usize)
            .cloned()
            .collect();
        inner.subscribers.push(tx);
        (start, backlog, rx)
    }

    /// Number of control events emitted so far (= next control sequence number).
    pub fn control_seq(&self) -> u64 {
        let inner = self.inner.lock();
        inner.control_first + inner.control.len() as u64
    }

    pub fn emit(&self, event: RuntimeEvent) {
        let mut inner = self.inner.lock();
        if let Some(ce) = event.control_event() {
            if inner.control.len() == CONTROL_LOG_CAP {
                inner.control.pop_front();
                inner.control_first += 1;
            }
            inner.control.push_back(ce);
            if let Some(clk) = &self.sim_clock {
                clk.on_control_event_emitted();
            }
        }
        if inner.subscribers.is_empty() {
            return;
        }
        let t_ms = self.sim_clock.as_ref().map_or_else(
            || self.start.elapsed().as_millis() as u64,
            |c| c.elapsed_ms(),
        );
        let stamped = Arc::new(Stamped { t_ms, event });
        inner
            .subscribers
            .retain(|s| s.send(stamped.clone()).is_ok());
    }

    pub fn has_subscribers(&self) -> bool {
        !self.inner.lock().subscribers.is_empty()
    }

    /// Drops all subscriptions (writers finish after draining what they received).
    pub fn close(&self) {
        self.inner.lock().subscribers.clear();
    }

    /// Appends every event as one JSON line to `path` (flushed whenever the queue is idle).
    pub fn spawn_jsonl_writer(&self, path: &Path) -> std::io::Result<tokio::task::JoinHandle<()>> {
        let file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)?;
        let mut out = std::io::BufWriter::new(file);
        let mut rx = self.subscribe();
        Ok(tokio::task::spawn_blocking(move || {
            while let Some(ev) = rx.blocking_recv() {
                let mut write = |ev: &Stamped| -> std::io::Result<()> {
                    serde_json::to_writer(&mut out, ev)?;
                    out.write_all(b"\n")
                };
                if write(&ev).is_err() {
                    return;
                }
                while let Ok(ev) = rx.try_recv() {
                    if write(&ev).is_err() {
                        return;
                    }
                }
                if out.flush().is_err() {
                    return;
                }
            }
        }))
    }
}

#[cfg(test)]
mod trace_schema_decision {
    use super::*;
    use swarm_model::{CandidateScore, DecisionPacket, EvidenceSnippet, PacketFact};

    /// The `decision` record is the second most frequent (355 k in the corpus) and is documented
    /// field-by-field in `docs/TRACE_FORMAT.md` ("`decision` - one scoring call and its fate"). Its
    /// required keys are asserted here; the optional ones (`communication`, `component_scores`,
    /// `fusion`, `djev_ms`, `untrained_kinds`, `sensorium`, `cases`) are absent when `None`.
    #[test]
    fn the_decision_record_serializes_the_documented_fields() {
        let event = RuntimeEvent::Decision {
            agent: AgentId::new("a0"),
            task: TaskId::new("t1"),
            backend: swarm_model::BackendKind::DeterministicTest,
            actor: crate::protocol::Actor::Worker,
            snapshot: swarm_model::StateVersion {
                epoch: 0,
                offset: 5,
            },
            packet: DecisionPacket {
                question: "find the orbit".into(),
                facts: vec![PacketFact {
                    key: "task.origin".into(),
                    value: "root".into(),
                }],
                evidence: vec![EvidenceSnippet {
                    reference: "3fa2@l/s1/orbit[18..57]".into(),
                    text: "The orbit altitude is 408 km".into(),
                }],
            },
            candidates: vec![crate::policy::CandidateAction::new(
                "wait",
                "wait".to_string(),
            )],
            scores: vec![CandidateScore {
                index: 0,
                score: 0.5,
                softmax_over_candidates: 1.0,
            }],
            chosen: 0,
            communication: None,
            outcome: DecisionOutcome::Committed,
            rejected: None,
            component_scores: None,
            fusion: None,
            djev_ms: None,
            untrained_kinds: None,
            sensorium: None,
            cases: None,
            latency_us: 97,
            snapshot_material: 4,
            live_material: 4,
        };
        let value = serde_json::to_value(&event).expect("serializable");
        let mut keys: Vec<String> = value.as_object().expect("object").keys().cloned().collect();
        keys.sort();
        assert_eq!(
            keys,
            vec![
                "actor",
                "agent",
                "backend",
                "candidates",
                "chosen",
                "event",
                "latency_us",
                "live_material",
                "outcome",
                "packet",
                "rejected",
                "scores",
                "snapshot",
                "snapshot_material",
                "task",
            ],
            "decision record keys"
        );
        // The documented optional parts stay absent, not null.
        for optional in [
            "communication",
            "component_scores",
            "fusion",
            "djev_ms",
            "untrained_kinds",
            "sensorium",
            "cases",
        ] {
            assert!(
                !value.as_object().expect("object").contains_key(optional),
                "{optional} should be omitted when None"
            );
        }
    }
}

#[cfg(test)]
mod trace_schema_high_frequency {
    use super::*;
    use crate::protocol::BodyKind;

    fn keys(event: &RuntimeEvent) -> Vec<String> {
        let value = serde_json::to_value(event).expect("serializable");
        let mut keys: Vec<String> = value.as_object().expect("object").keys().cloned().collect();
        keys.sort();
        keys
    }

    /// `ingest` and `message_sent` are the two highest-frequency records (721k and 60k+ in the
    /// corpus); `docs/TRACE_FORMAT.md` lists their fields, and every analysis script joins on them.
    #[test]
    fn ingest_and_message_sent_serialize_the_documented_fields() {
        let agent = AgentId::new("a0");
        let base = RuntimeEvent::Ingest {
            agent: agent.clone(),
            epoch: 0,
            offset: 7,
            kind: "msg.delegate".into(),
            text: "the text".into(),
            latent: None,
            replay: false,
        };
        assert_eq!(
            keys(&base),
            vec![
                "agent", "epoch", "event", "kind", "offset", "replay", "text"
            ],
            "ingest without a latent"
        );
        let with_latent = RuntimeEvent::Ingest {
            agent: agent.clone(),
            epoch: 0,
            offset: 7,
            kind: "msg.delegate".into(),
            text: "the text".into(),
            latent: Some(LatentTrace {
                revision: "latent-v0".into(),
                rows: 4,
                sha256: "00".repeat(32),
            }),
            replay: true,
        };
        assert_eq!(
            keys(&with_latent),
            vec![
                "agent", "epoch", "event", "kind", "latent", "offset", "replay", "text"
            ],
            "ingest with a latent carries the documented optional key"
        );
        let sent = RuntimeEvent::MessageSent {
            from: agent.clone(),
            to: AgentId::new("a1"),
            task: TaskId::new("t1"),
            kind: BodyKind::Delegate,
            msg: "0".repeat(32),
            bytes: 128,
        };
        assert_eq!(
            keys(&sent),
            vec!["bytes", "event", "from", "kind", "msg", "task", "to"],
            "message_sent"
        );
    }
}

#[cfg(test)]
mod trace_schema_tests {
    use super::*;

    /// `docs/TRACE_FORMAT.md` lists the fields each event carries; the writer is serde on
    /// `RuntimeEvent`. These are the three task-lifecycle records a trace reader joins on, so their key
    /// sets are asserted against the doc's table rather than inferred from the structs.
    #[test]
    fn the_task_events_serialize_the_fields_the_trace_doc_promises() {
        let agent = AgentId::new("a0");
        let task = TaskId::new("t1");
        let cases = vec![
            (
                RuntimeEvent::TaskCompleted {
                    agent: agent.clone(),
                    task: task.clone(),
                    status: "Completed".into(),
                    answer: "the answer".into(),
                    root: false,
                },
                vec!["agent", "answer", "event", "root", "status", "task"],
            ),
            (
                RuntimeEvent::TaskCancelled {
                    agent: agent.clone(),
                    task: task.clone(),
                    reason: "cancelled by a0".into(),
                },
                vec!["agent", "event", "reason", "task"],
            ),
            (
                RuntimeEvent::TaskUpdated {
                    agent: agent.clone(),
                    task: task.clone(),
                    dropped: vec!["orbit".into()],
                    added: Vec::new(),
                },
                vec!["added", "agent", "dropped", "event", "task"],
            ),
        ];
        for (event, expected) in cases {
            let value = serde_json::to_value(&event).expect("serializable");
            let mut keys: Vec<String> = value
                .as_object()
                .expect("an object")
                .keys()
                .cloned()
                .collect();
            keys.sort();
            assert_eq!(keys, expected, "{event:?}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn known(fact: &str) -> RuntimeEvent {
        RuntimeEvent::FactKnown {
            agent: AgentId::new("a0"),
            task: TaskId::new("t1"),
            fact: fact.into(),
            from: AgentId::new("a1"),
            reference: String::new(),
        }
    }

    fn fact_of(ev: &ControlEvent) -> &str {
        match ev {
            ControlEvent::FactKnown { fact, .. } => fact,
            other => panic!("unexpected {other:?}"),
        }
    }

    #[tokio::test]
    async fn control_subscriptions_resume_without_gaps() {
        let bus = EventBus::default();
        // Recorded even while nobody listens; non-control events are not numbered.
        bus.emit(known("f0"));
        bus.emit(RuntimeEvent::DocumentUpdated {
            agent: AgentId::new("a1"),
            shard: "s".into(),
            doc: "d".into(),
        });
        bus.emit(known("f1"));
        assert_eq!(bus.control_seq(), 2);

        // Fresh subscription: starts at the current sequence number, no backlog.
        let (next, backlog, _rx) = bus.subscribe_control(None);
        assert_eq!((next, backlog.len()), (2, 0));

        // Resuming from 1 replays f1, then live events continue right after it.
        let (next, backlog, mut rx) = bus.subscribe_control(Some(1));
        assert_eq!(next, 1);
        assert_eq!(backlog.iter().map(fact_of).collect::<Vec<_>>(), ["f1"]);
        bus.emit(known("f2"));
        let live = rx.recv().await.unwrap().event.control_event().unwrap();
        assert_eq!(fact_of(&live), "f2");

        // Out-of-range resume points are clamped to what the log holds.
        let (next, backlog, _rx) = bus.subscribe_control(Some(99));
        assert_eq!((next, backlog.len()), (3, 0));
        let (next, backlog, _rx) = bus.subscribe_control(Some(0));
        assert_eq!((next, backlog.len()), (0, 3));
    }
}

//! Runtime-owned tool execution with idempotency keys.
//!
//! Only idempotent tools exist. Each call has key = blake3(task, call) and its output is
//! recorded in the (durable, when the node has a data dir) ledger; a repeated call with the
//! same key returns the recorded output without re-executing. Side-effecting tools
//! additionally deduplicate at the sink by key, which covers the window "side effect
//! applied, crash before ledger record" (see docs/ARCHITECTURE.md). This is at-least-once
//! execution with idempotent effects, not exactly-once.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::io;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use tokio::sync::oneshot;
use tokio_util::sync::CancellationToken;
use tracing::error;

use crate::artifacts::{Shard, Shards};
use crate::environment::{CommandEnvironment, CommandOutput};
use crate::metrics::{Counter, Metrics};
use crate::persist::{Durability, FrameLog, read_log};
use crate::protocol::{
    AgentId, ContentHash, EvidenceRef, FactRequest, NodeId, SourceRef, TaskId, hex,
};

#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct IdempotencyKey(pub [u8; 32]);

impl fmt::Debug for IdempotencyKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Idem({})", hex(&self.0[..6]))
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ToolCall {
    /// Read-only lexical search of one shard at a given revision for `fact.query`. Its
    /// `{fact}` placeholders are resolved first, each from the exact evidence text in
    /// `context` (`(fact key, text)` pairs the searching task holds) or else from this
    /// shard's own text, using the need's value rule; any placeholder left unresolved
    /// yields [`ToolOutput::Unresolved`] without searching.
    SearchShard {
        shard: String,
        shard_revision: u64,
        fact: FactRequest,
        context: Vec<(String, String)>,
        max_hits: u16,
    },
    /// Publishes a final answer to the report sink (external side effect, keyed). It is
    /// applied only if, at the sink's linearization point, every read of the publishing
    /// agent's own shard still has the read version and no newer generation of the task
    /// was published or invalidated. Reads of other agents' documents are recorded, not
    /// validated: their holders correct them (docs/ARCHITECTURE.md, "Report publication").
    PublishReport {
        task: TaskId,
        /// The publishing agent (owner of the shard whose reads are validated).
        agent: AgentId,
        answer: String,
        /// The task's material version when the answer was decided (monotonic per task).
        generation: u64,
        /// Every content version the answer depends on.
        reads: Vec<EvidenceRead>,
    },
    /// Run one shell command in the task environment. The only non-idempotent tool: its
    /// key carries the task's step, so the same command line at a later step is a new call,
    /// and a recorded output is never executed twice. `proposal` names the environment
    /// candidate the action was chosen from (checked against the task's live proposals).
    RunCommand {
        /// The task whose environment step this is.
        task: TaskId,
        command: String,
        proposal: String,
        /// The task's next step number (1-based): the observation this call produces.
        step: u32,
    },
    /// Run one statement against the run's shared database, for the agent that holds `task`.
    /// The environment proposed the statement (like a command), and the runtime executes it
    /// against the one file every agent shares, so the swarm has a place to leave findings for
    /// each other. Not idempotent either: the step is part of the key, and a recorded result is
    /// never executed twice (docs/ARCHITECTURE.md, "Shared database").
    RunSql {
        task: TaskId,
        /// The agent whose note the statement is attributed to.
        agent: AgentId,
        statement: String,
        proposal: String,
        /// The task's next step number (1-based): the observation this call produces.
        step: u32,
    },
}

impl ToolCall {
    pub fn name(&self) -> &'static str {
        match self {
            ToolCall::SearchShard { .. } => "search_shard",
            ToolCall::PublishReport { .. } => "publish_report",
            ToolCall::RunCommand { .. } => "run_command",
            ToolCall::RunSql { .. } => "run_sql",
        }
    }

    pub fn idempotency_key(&self, task: &TaskId) -> IdempotencyKey {
        let bytes = postcard::to_stdvec(&(task, self)).expect("tool call encodes");
        IdempotencyKey(*blake3::hash(&bytes).as_bytes())
    }
}

/// One content version a publication depends on.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvidenceRead {
    /// Fact of the published task this content serves.
    pub fact: String,
    /// `None`: the fact's own evidence. `Some(need)`: the document whose content resolved
    /// the query placeholder `need` when the fact's evidence was found.
    pub placeholder: Option<String>,
    pub source: SourceRef,
    pub hash: ContentHash,
}

/// A document version whose content resolved a query placeholder in a shard search.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlaceholderSource {
    /// The needed fact (placeholder key).
    pub fact: String,
    pub source: SourceRef,
    pub hash: ContentHash,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SearchHit {
    pub reference: EvidenceRef,
    pub text: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ToolOutput {
    SearchHits(Vec<SearchHit>),
    /// Keys of the query placeholders no held evidence could resolve.
    Unresolved(Vec<String>),
    /// The shard changed between deciding and running the search (a document update);
    /// nothing was searched, the caller should search again at the new revision.
    StaleRevision,
    Published {
        first_time: bool,
    },
    Failed(String),
    /// [`ToolOutput::SearchHits`] whose query placeholders were (partly) resolved from the
    /// searched shard's own documents: `placeholders` names each such document version.
    SearchHitsResolved {
        hits: Vec<SearchHit>,
        placeholders: Vec<PlaceholderSource>,
    },
    /// The publication was not applied. `changed`: reads whose local document no longer
    /// has the read version (empty when a newer generation of the task was already
    /// published or invalidated). `generation` is the rejected call's; `accepts_from` the
    /// lowest generation the sink accepts for the task now.
    StalePublication {
        generation: u64,
        changed: Vec<EvidenceRead>,
        accepts_from: u64,
    },
    /// One executed command's bounded output (the environment ran it once).
    CommandRan {
        command: String,
        /// The task step this call produced (`ToolCall::RunCommand::step`).
        step: u32,
        output: CommandOutput,
    },
    /// One statement's bounded result (the runtime executed it once, against the shared DB).
    SqlRan {
        statement: String,
        /// The task step this call produced (`ToolCall::RunSql::step`).
        step: u32,
        result: crate::shared_db::SqlResult,
    },
    /// The statement never reached the database (the whitelist refused it, or it was over the
    /// statement bound). The step is consumed and the agent sees why, like a command that
    /// refused to start.
    SqlRejected {
        statement: String,
        step: u32,
        reason: String,
    },
}

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum ToolError {
    #[error("cancelled")]
    Cancelled,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Report {
    pub task: TaskId,
    pub answer: String,
}

/// One applied publication.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReportRecord {
    pub key: IdempotencyKey,
    pub report: Report,
    /// The task's material version when the answer was decided (0 for reports from a
    /// `reports.log` written before generations existed).
    pub generation: u64,
    pub reads: Vec<EvidenceRead>,
    /// The task's current report this one replaced at its linearization point.
    pub supersedes: Option<IdempotencyKey>,
}

/// Where a published report stands in its task's lifecycle.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReportState {
    Current,
    /// A newer publication of the same task replaced it.
    Superseded {
        by: IdempotencyKey,
    },
    /// Withdrawn by the task's agent (the answer was invalidated). A later publication of
    /// the task names it in `ReportRecord::supersedes`.
    Retracted {
        reason: String,
    },
}

/// Records of the sink's lifecycle file.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
enum SinkRecord {
    Published(ReportRecord),
    /// The task's agent invalidated every answer below `generation` (evidence superseded,
    /// task reopened or cancelled); `retracted` is the current report this withdrew.
    Invalidated {
        task: TaskId,
        generation: u64,
        retracted: Option<IdempotencyKey>,
        reason: String,
    },
}

/// Outcome of [`ReportSink::publish`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Publication {
    Applied,
    /// The key was applied before (idempotent replay).
    Duplicate,
    /// Not applied: see [`ToolOutput::StalePublication`].
    Stale {
        changed: Vec<EvidenceRead>,
        accepts_from: u64,
    },
}

#[derive(Default)]
struct SinkState {
    keys: HashSet<IdempotencyKey>,
    /// Every applied publication, in application order.
    records: Vec<ReportRecord>,
    states: HashMap<IdempotencyKey, ReportState>,
    current: HashMap<TaskId, IdempotencyKey>,
    /// Latest applied publication per task, current or retracted.
    last: HashMap<TaskId, IdempotencyKey>,
    /// Highest published generation per task.
    newest: HashMap<TaskId, u64>,
    /// Generations below this are invalid per task (raised by invalidations).
    floor: HashMap<TaskId, u64>,
    retractions: usize,
    log: Option<FrameLog>,
}

impl SinkState {
    fn apply(&mut self, record: &SinkRecord) {
        match record {
            SinkRecord::Published(r) => {
                let task = r.report.task.clone();
                if let Some(old) = self.current.insert(task.clone(), r.key) {
                    self.states
                        .insert(old, ReportState::Superseded { by: r.key });
                }
                self.last.insert(task.clone(), r.key);
                self.states.insert(r.key, ReportState::Current);
                let newest = self.newest.entry(task).or_default();
                *newest = (*newest).max(r.generation);
                self.keys.insert(r.key);
                self.records.push(r.clone());
            }
            SinkRecord::Invalidated {
                task,
                generation,
                retracted,
                reason,
            } => {
                let floor = self.floor.entry(task.clone()).or_default();
                *floor = (*floor).max(*generation);
                if let Some(key) = retracted {
                    self.current.remove(task);
                    self.states.insert(
                        *key,
                        ReportState::Retracted {
                            reason: reason.clone(),
                        },
                    );
                    self.retractions += 1;
                }
            }
        }
    }
}

/// Stand-in for an external system receiving side effects (file-backed when opened with a
/// path, so it outlives node crashes). Deduplicates by idempotency key and keeps each
/// task's report lifecycle: at most one current report per task, explicit supersession and
/// retraction records, history never rewritten.
#[derive(Default)]
pub struct ReportSink {
    state: Mutex<SinkState>,
}

impl ReportSink {
    /// Opens the sink of a node: `path` is `reports.log`, the record file of nodes from
    /// before report lifecycles (read, never written); the lifecycle records go to
    /// `reports.lifecycle` beside it.
    pub fn open(path: &Path, durability: Durability) -> io::Result<Self> {
        let mut st = SinkState::default();
        let legacy = match read_log::<(IdempotencyKey, Report)>(path) {
            Ok(records) => records,
            Err(e) if e.kind() == io::ErrorKind::NotFound => Vec::new(),
            Err(e) => return Err(e),
        };
        for (key, report) in legacy {
            let supersedes = st.last.get(&report.task).copied();
            st.apply(&SinkRecord::Published(ReportRecord {
                key,
                report,
                generation: 0,
                reads: Vec::new(),
                supersedes,
            }));
        }
        let (log, records) =
            FrameLog::open::<SinkRecord>(&path.with_extension("lifecycle"), durability)?;
        for r in &records {
            st.apply(r);
        }
        st.log = Some(log);
        Ok(Self {
            state: Mutex::new(st),
        })
    }

    /// Applies a publication once per key, unless it is stale: a generation below the
    /// task's invalidation floor or not newer than its newest publication, or a read
    /// `stale_reads` reports changed. Validation and application happen under one lock;
    /// call it inside the shards' read lock so it is also atomic with document updates.
    pub fn publish(
        &self,
        key: IdempotencyKey,
        report: Report,
        generation: u64,
        reads: &[EvidenceRead],
        stale_reads: impl FnOnce(&[EvidenceRead]) -> Vec<EvidenceRead>,
    ) -> io::Result<Publication> {
        let mut st = self.state.lock();
        if st.keys.contains(&key) {
            return Ok(Publication::Duplicate);
        }
        let task = &report.task;
        let floor = st.floor.get(task).copied().unwrap_or(0);
        let newest = st.newest.get(task).copied();
        let accepts_from = floor.max(newest.map_or(0, |g| g + 1));
        if generation < accepts_from {
            return Ok(Publication::Stale {
                changed: Vec::new(),
                accepts_from,
            });
        }
        let changed = stale_reads(reads);
        if !changed.is_empty() {
            return Ok(Publication::Stale {
                changed,
                accepts_from,
            });
        }
        let record = SinkRecord::Published(ReportRecord {
            key,
            supersedes: st.last.get(task).copied(),
            report,
            generation,
            reads: reads.to_vec(),
        });
        if let Some(log) = st.log.as_mut() {
            log.append(&record)?;
        }
        st.apply(&record);
        Ok(Publication::Applied)
    }

    /// The task's agent invalidated every answer below `generation` (it reopened or
    /// cancelled a task that had published or was publishing): later-arriving publications
    /// of older generations are refused, and the current report, if older, is retracted.
    /// Idempotent; returns the retracted key.
    pub fn invalidate(
        &self,
        task: &TaskId,
        generation: u64,
        reason: &str,
    ) -> io::Result<Option<IdempotencyKey>> {
        let mut st = self.state.lock();
        if st.floor.get(task).is_some_and(|f| *f >= generation) {
            return Ok(None);
        }
        let retracted = st.current.get(task).copied().filter(|k| {
            st.records
                .iter()
                .rev()
                .find(|r| r.key == *k)
                .is_some_and(|r| r.generation < generation)
        });
        let record = SinkRecord::Invalidated {
            task: task.clone(),
            generation,
            retracted,
            reason: reason.to_owned(),
        };
        if let Some(log) = st.log.as_mut() {
            log.append(&record)?;
        }
        st.apply(&record);
        Ok(retracted)
    }

    /// Applied reports in application order (every publication, current or not).
    pub fn reports(&self) -> Vec<Report> {
        self.state
            .lock()
            .records
            .iter()
            .map(|r| r.report.clone())
            .collect()
    }

    /// The task's current report, if any.
    pub fn current(&self, task: &TaskId) -> Option<ReportRecord> {
        let st = self.state.lock();
        let key = st.current.get(task)?;
        st.records.iter().rev().find(|r| r.key == *key).cloned()
    }

    /// Every current report, in application order.
    pub fn current_reports(&self) -> Vec<ReportRecord> {
        let st = self.state.lock();
        st.records
            .iter()
            .filter(|r| st.states.get(&r.key) == Some(&ReportState::Current))
            .cloned()
            .collect()
    }

    /// Every publication of `task` with its lifecycle state, in application order.
    pub fn history(&self, task: &TaskId) -> Vec<(ReportRecord, ReportState)> {
        let st = self.state.lock();
        st.records
            .iter()
            .filter(|r| &r.report.task == task)
            .map(|r| (r.clone(), st.states[&r.key].clone()))
            .collect()
    }

    /// Reports withdrawn without a replacement at the time.
    pub fn retractions(&self) -> usize {
        self.state.lock().retractions
    }

    /// Records whose key was applied more than once (0 unless deduplication is broken).
    pub fn duplicate_records(&self) -> usize {
        let st = self.state.lock();
        st.records.len()
            - st.records
                .iter()
                .map(|r| r.key)
                .collect::<HashSet<_>>()
                .len()
    }

    /// Tasks with more than one current report (0 unless the lifecycle is broken).
    pub fn duplicate_current(&self) -> usize {
        let st = self.state.lock();
        let mut per_task: HashMap<&TaskId, usize> = HashMap::new();
        for r in &st.records {
            if st.states.get(&r.key) == Some(&ReportState::Current) {
                *per_task.entry(&r.report.task).or_default() += 1;
            }
        }
        per_task.values().filter(|n| **n > 1).count()
    }
}

/// Reads of `agent`'s own shard on node `node` whose live version differs from the read
/// version, or whose shard or document is gone. Reads of other agents' documents are not
/// checked here, on this node or not: their freshness is the holder's corrections (see
/// the architecture doc), the same on every transport.
fn stale_reads(
    node: NodeId,
    agent: &AgentId,
    shards: &HashMap<String, Shard>,
    reads: &[EvidenceRead],
) -> Vec<EvidenceRead> {
    reads
        .iter()
        .filter(|r| r.source.holder == node && r.source.agent == *agent)
        .filter(|r| {
            shards
                .get(&r.source.shard)
                .and_then(|s| s.documents.get(&r.source.doc))
                .is_none_or(|d| d.hash != r.hash)
        })
        .cloned()
        .collect()
}

#[derive(Default)]
struct Ledger {
    outputs: HashMap<IdempotencyKey, ToolOutput>,
    log: Option<FrameLog>,
}

pub struct ToolExecutor {
    node: NodeId,
    shards: Arc<Shards>,
    sink: Arc<ReportSink>,
    ledger: Mutex<Ledger>,
    metrics: Arc<Metrics>,
    /// Owner of the task sandbox. `None`: `run_command` is offered nowhere and every call
    /// to it fails, so a node without an environment behaves exactly as before.
    environment: Option<Arc<dyn CommandEnvironment>>,
    /// The run's shared SQLite database. `None`: `run_sql` fails, so a node without one
    /// behaves exactly as before.
    shared_db: Option<Arc<crate::shared_db::SharedDb>>,
    /// The node's clock for `swarm_log` rows (milliseconds since the node started).
    clock_ms: Arc<dyn Fn() -> u64 + Send + Sync>,
    /// Optional logical clock (`--deterministic-eval`) used for simulated shard latencies.
    sim_clock: Option<Arc<crate::clock::SimClock>>,
    /// Bound on one command line the runtime will hand to the environment.
    max_command_bytes: usize,
    /// Test hook ([`ToolExecutor::hold_next_publication`]).
    held: Mutex<Option<Held>>,
}

/// A [`ToolExecutor::hold_next_publication`] in place: where, and its handle's channels.
type Held = (HoldStage, oneshot::Sender<()>, oneshot::Receiver<()>);

/// Where [`ToolExecutor::hold_next_publication`] stops a publication.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HoldStage {
    /// Decided and committed, before the sink's linearization point.
    BeforeSink,
    /// Applied (or refused) at the sink, before the ledger records it and the agent
    /// learns the outcome.
    AfterSink,
}

/// A publication stopped at a [`HoldStage`] (see [`ToolExecutor::hold_next_publication`]).
pub struct HeldPublication {
    arrived: oneshot::Receiver<()>,
    release: oneshot::Sender<()>,
}

impl HeldPublication {
    /// Resolves once the next publication was decided, committed and reached the sink.
    pub async fn arrived(&mut self) {
        (&mut self.arrived).await.ok();
    }

    /// Lets the held publication proceed to the sink.
    pub fn release(self) {
        self.release.send(()).ok();
    }
}

impl ToolExecutor {
    pub fn new(
        node: NodeId,
        shards: Arc<Shards>,
        sink: Arc<ReportSink>,
        metrics: Arc<Metrics>,
    ) -> Self {
        Self {
            node,
            shards,
            sink,
            ledger: Mutex::new(Ledger::default()),
            metrics,
            environment: None,
            shared_db: None,
            clock_ms: Arc::new(|| 0),
            sim_clock: None,
            max_command_bytes: crate::limits::Limits::default().max_command_bytes,
            held: Mutex::new(None),
        }
    }

    /// Executor whose ledger is persisted at `ledger_path`.
    pub fn open(
        node: NodeId,
        shards: Arc<Shards>,
        sink: Arc<ReportSink>,
        metrics: Arc<Metrics>,
        ledger_path: &Path,
        durability: Durability,
    ) -> io::Result<Self> {
        let (log, records) =
            FrameLog::open::<(IdempotencyKey, ToolOutput)>(ledger_path, durability)?;
        Ok(Self {
            node,
            shards,
            sink,
            ledger: Mutex::new(Ledger {
                outputs: records.into_iter().collect(),
                log: Some(log),
            }),
            metrics,
            environment: None,
            shared_db: None,
            clock_ms: Arc::new(|| 0),
            sim_clock: None,
            max_command_bytes: crate::limits::Limits::default().max_command_bytes,
            held: Mutex::new(None),
        })
    }

    /// The same executor with a task environment: `run_command` becomes runnable.
    pub fn with_environment(mut self, environment: Arc<dyn CommandEnvironment>) -> Self {
        self.environment = Some(environment);
        self
    }

    pub fn environment(&self) -> Option<&Arc<dyn CommandEnvironment>> {
        self.environment.as_ref()
    }

    /// The same executor with the run's shared database: `run_sql` becomes runnable.
    pub fn with_shared_db(mut self, db: Arc<crate::shared_db::SharedDb>) -> Self {
        self.shared_db = Some(db);
        self
    }

    pub fn shared_db(&self) -> Option<&Arc<crate::shared_db::SharedDb>> {
        self.shared_db.as_ref()
    }

    /// Sets the clock `swarm_log` rows are stamped with. Tests pin it; a node passes its own.
    pub fn with_clock(mut self, clock: Arc<dyn Fn() -> u64 + Send + Sync>) -> Self {
        self.clock_ms = clock;
        self
    }

    /// Attaches a [`crate::clock::SimClock`] so simulated tool sleeps advance on logical time.
    pub fn with_sim_clock(mut self, sim_clock: Option<Arc<crate::clock::SimClock>>) -> Self {
        self.sim_clock = sim_clock;
        self
    }

    pub fn sink(&self) -> &Arc<ReportSink> {
        &self.sink
    }

    /// Test hook for deterministic publication races: the next `PublishReport` this
    /// executor runs waits at `stage` until the returned handle releases it (later
    /// publications are not held).
    pub fn hold_next_publication(&self, stage: HoldStage) -> HeldPublication {
        let (arrived_tx, arrived) = oneshot::channel();
        let (release, release_rx) = oneshot::channel();
        *self.held.lock() = Some((stage, arrived_tx, release_rx));
        HeldPublication { arrived, release }
    }

    async fn pause(&self, stage: HoldStage) {
        let held = {
            let mut held = self.held.lock();
            match held.as_ref() {
                Some((s, ..)) if *s == stage => held.take(),
                _ => None,
            }
        };
        if let Some((_, arrived, release)) = held {
            arrived.send(()).ok();
            release.await.ok();
        }
    }

    fn clock_ms(&self) -> u64 {
        (self.clock_ms)()
    }

    /// Executes `call` unless its key is already recorded. Returns `(output, was_cached)`.
    pub async fn execute(
        &self,
        key: IdempotencyKey,
        call: &ToolCall,
        cancel: &CancellationToken,
    ) -> Result<(ToolOutput, bool), ToolError> {
        if let Some(out) = self.ledger.lock().outputs.get(&key).cloned() {
            self.metrics.incr(Counter::ToolsCached);
            return Ok((out, true));
        }
        let output = match call {
            ToolCall::SearchShard {
                shard,
                shard_revision,
                fact,
                context,
                max_hits,
            } => {
                let Some(s) = self.shards.get(shard) else {
                    return Ok((ToolOutput::Failed(format!("unknown shard {shard}")), false));
                };
                if s.revision != *shard_revision {
                    return Ok((ToolOutput::StaleRevision, false));
                }
                // Placeholder values taken from this shard's own text: the found evidence
                // depends on those document versions too.
                let from_shard = RefCell::new(Vec::new());
                let query = fact.resolve_query(|need| {
                    context
                        .iter()
                        .filter(|(k, _)| *k == need.fact)
                        .find_map(|(_, text)| need.value.extract(text))
                        .map(str::to_owned)
                        .or_else(|| {
                            let (value, doc) = s.find_value_source(&need.value)?;
                            from_shard.borrow_mut().push(PlaceholderSource {
                                fact: need.fact.clone(),
                                source: SourceRef {
                                    holder: self.node,
                                    agent: s.owner.clone(),
                                    shard: s.id.clone(),
                                    doc: doc.id.clone(),
                                },
                                hash: doc.hash,
                            });
                            Some(value)
                        })
                });
                let query = match query {
                    Ok(q) => q,
                    Err(missing) => {
                        self.metrics.incr(Counter::PlaceholdersUnresolved);
                        return Ok((ToolOutput::Unresolved(missing), false));
                    }
                };
                if let Some(clk) = &self.sim_clock {
                    if cancel.is_cancelled() {
                        self.metrics.incr(Counter::ToolsAborted);
                        return Err(ToolError::Cancelled);
                    }
                    if s.latency_ms > 0 {
                        let sleep = clk
                            .sleep_job(Duration::from_millis(s.latency_ms), Some(cancel.clone()));
                        tokio::select! {
                            biased;
                            _ = cancel.cancelled() => {
                                self.metrics.incr(Counter::ToolsAborted);
                                return Err(ToolError::Cancelled);
                            }
                            _ = sleep => {
                                if cancel.is_cancelled() {
                                    self.metrics.incr(Counter::ToolsAborted);
                                    return Err(ToolError::Cancelled);
                                }
                            }
                        }
                    }
                } else {
                    tokio::select! {
                        _ = cancel.cancelled() => {
                            self.metrics.incr(Counter::ToolsAborted);
                            return Err(ToolError::Cancelled);
                        }
                        _ = tokio::time::sleep(Duration::from_millis(s.latency_ms)) => {}
                    }
                }
                let hits: Vec<SearchHit> = s
                    .search(self.node, &query, *max_hits as usize)
                    .into_iter()
                    .map(|h| SearchHit {
                        reference: h.reference,
                        text: h.text,
                    })
                    .collect();
                let placeholders = from_shard.into_inner();
                if placeholders.is_empty() {
                    ToolOutput::SearchHits(hits)
                } else {
                    ToolOutput::SearchHitsResolved { hits, placeholders }
                }
            }
            ToolCall::PublishReport {
                task,
                agent,
                answer,
                generation,
                reads,
            } => {
                if cancel.is_cancelled() {
                    self.metrics.incr(Counter::ToolsAborted);
                    return Err(ToolError::Cancelled);
                }
                self.pause(HoldStage::BeforeSink).await;
                let report = Report {
                    task: task.clone(),
                    answer: answer.clone(),
                };
                let node = self.node;
                // The linearization point: validation and the sink write under the shards'
                // read lock, so no document update interleaves with them.
                let published = self.shards.read(|shards| {
                    self.sink.publish(key, report, *generation, reads, |reads| {
                        stale_reads(node, agent, shards, reads)
                    })
                });
                self.pause(HoldStage::AfterSink).await;
                let first_time = match published {
                    Ok(Publication::Applied) => true,
                    Ok(Publication::Duplicate) => false,
                    Ok(Publication::Stale {
                        changed,
                        accepts_from,
                    }) => {
                        // Transient, like `StaleRevision`: not recorded in the ledger, so a
                        // re-issued identical call is validated again.
                        self.metrics.incr(Counter::PublicationsStale);
                        return Ok((
                            ToolOutput::StalePublication {
                                generation: *generation,
                                changed,
                                accepts_from,
                            },
                            false,
                        ));
                    }
                    Err(e) => {
                        error!(error = %e, "report sink write failed");
                        return Ok((ToolOutput::Failed(format!("sink write failed: {e}")), false));
                    }
                };
                self.metrics.incr(if first_time {
                    Counter::SideEffectsApplied
                } else {
                    Counter::SideEffectsSuppressed
                });
                ToolOutput::Published { first_time }
            }
            ToolCall::RunCommand {
                task,
                command,
                step,
                ..
            } => {
                let Some(environment) = self.environment.clone() else {
                    return Ok((
                        ToolOutput::Failed("no task environment configured".into()),
                        false,
                    ));
                };
                if command.len() > self.max_command_bytes {
                    return Ok((
                        ToolOutput::Failed(format!(
                            "command is {} bytes, limit {}",
                            command.len(),
                            self.max_command_bytes
                        )),
                        false,
                    ));
                }
                // Not cancellable: the environment bounds its own timeout, and a command the
                // runtime stopped waiting for would still have run.
                let request = crate::environment::RunRequest {
                    task: task.to_string(),
                    step: *step,
                    command: command.clone(),
                };
                match environment.run(&request).await {
                    Ok(output) => ToolOutput::CommandRan {
                        command: command.clone(),
                        step: *step,
                        output,
                    },
                    Err(e) => {
                        self.metrics.incr(Counter::CommandsFailed);
                        ToolOutput::Failed(format!("step {step} did not run: {e}"))
                    }
                }
            }
            ToolCall::RunSql {
                task,
                agent,
                statement,
                step,
                ..
            } => {
                let Some(db) = self.shared_db.clone() else {
                    return Ok((
                        ToolOutput::Failed("no shared database configured".into()),
                        false,
                    ));
                };
                self.metrics.incr(Counter::SqlStatements);
                let at_ms = self.clock_ms();
                match db.execute(&agent.0, &task.0, *step, statement, at_ms).await {
                    Ok(result) => {
                        self.metrics.incr(Counter::SqlOk);
                        self.metrics
                            .add(Counter::SqlRows, result.rows_returned as u64);
                        if result.truncated {
                            self.metrics.incr(Counter::SqlTruncated);
                        }
                        ToolOutput::SqlRan {
                            statement: statement.clone(),
                            step: *step,
                            result,
                        }
                    }
                    Err(e @ crate::shared_db::DbError::Rejected(_))
                    | Err(e @ crate::shared_db::DbError::TooLong(..))
                    | Err(e @ crate::shared_db::DbError::Empty) => {
                        self.metrics.incr(Counter::SqlRejected);
                        ToolOutput::SqlRejected {
                            statement: statement.clone(),
                            step: *step,
                            reason: e.to_string(),
                        }
                    }
                    Err(e) => {
                        self.metrics.incr(Counter::SqlFailed);
                        ToolOutput::Failed(format!("step {step} statement failed: {e}"))
                    }
                }
            }
        };
        self.metrics.incr(Counter::ToolsExecuted);
        let mut ledger = self.ledger.lock();
        if let Some(log) = ledger.log.as_mut()
            && let Err(e) = log.append(&(key, &output))
        {
            // Not recorded: a retry re-executes, which is safe for idempotent tools.
            error!(error = %e, "tool ledger write failed");
        }
        ledger.outputs.insert(key, output.clone());
        Ok((output, false))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    use crate::artifacts::{ArtifactStore, Document};
    use crate::metrics::{MeasurementLabel, TransportLabel};
    use crate::protocol::{Need, ValueRule};

    fn metrics() -> Arc<Metrics> {
        Arc::new(Metrics::new(MeasurementLabel {
            transport: TransportLabel::LocalProcess,
            backend: swarm_model::BackendKind::DeterministicTest,
        }))
    }

    fn key_of(task: &TaskId, answer: &str, generation: u64) -> IdempotencyKey {
        ToolCall::PublishReport {
            task: task.clone(),
            agent: AgentId::new("a0"),
            answer: answer.into(),
            generation,
            reads: Vec::new(),
        }
        .idempotency_key(task)
    }

    /// A node without a task environment fails every `run_command` call and runs nothing.
    #[tokio::test]
    async fn run_command_without_an_environment_fails_and_runs_nothing() {
        let node = NodeId::local_named("n");
        let exec = ToolExecutor::new(node, Arc::new(Shards::default()), Arc::default(), metrics());
        let task = TaskId::new("t1");
        let call = ToolCall::RunCommand {
            task: task.clone(),
            command: "ls".into(),
            proposal: "p1".into(),
            step: 1,
        };
        let (out, cached) = exec
            .execute(
                call.idempotency_key(&task),
                &call,
                &CancellationToken::new(),
            )
            .await
            .unwrap();
        assert!(!cached);
        assert_eq!(
            out,
            ToolOutput::Failed("no task environment configured".into())
        );
    }

    /// One command runs once: the recorded output answers a repeated call (never a second
    /// execution), and the output is what the environment replied.
    #[tokio::test]
    async fn run_command_executes_once_and_replays_its_recorded_output() {
        let node = NodeId::local_named("n");
        let scripted = Arc::new(crate::environment::ScriptedEnvironment::new(
            Vec::new(),
            vec![(
                "id".to_owned(),
                crate::environment::CommandOutput {
                    stdout: "uid=0(root)\n".into(),
                    stderr: String::new(),
                    exit_code: Some(0),
                    timed_out: false,
                    truncated: false,
                },
            )],
        ));
        let exec = ToolExecutor::new(node, Arc::new(Shards::default()), Arc::default(), metrics())
            .with_environment(scripted);
        let task = TaskId::new("t1");
        let call = ToolCall::RunCommand {
            task: task.clone(),
            command: "id".into(),
            proposal: "p1".into(),
            step: 1,
        };
        let key = call.idempotency_key(&task);
        let (first, cached) = exec
            .execute(key, &call, &CancellationToken::new())
            .await
            .unwrap();
        assert!(!cached);
        let ToolOutput::CommandRan {
            command,
            step,
            output,
        } = first
        else {
            panic!("expected the command's output, got {first:?}");
        };
        assert_eq!((command.as_str(), step), ("id", 1));
        assert_eq!(output.stdout, "uid=0(root)\n");
        let (again, cached) = exec
            .execute(key, &call, &CancellationToken::new())
            .await
            .unwrap();
        assert!(cached, "a recorded command must never run twice");
        assert!(matches!(again, ToolOutput::CommandRan { .. }));
    }

    /// The same command line at a later step is a new call: the key carries the step.
    #[test]
    fn run_command_keys_by_step_not_by_text() {
        let task = TaskId::new("t1");
        let at = |step: u32| {
            ToolCall::RunCommand {
                task: task.clone(),
                command: "ls".into(),
                proposal: "p1".into(),
                step,
            }
            .idempotency_key(&task)
        };
        assert_ne!(at(1), at(2));
    }

    /// The lifecycle a consumer reads (current, superseded, retracted, refused late
    /// publications) is the same after the sink is reopened from its files.
    #[test]
    fn report_lifecycle_survives_reopening_the_sink() {
        let guard = crate::persist::TestDir::new("sink-lifecycle");
        let path = guard.0.join("reports.log");
        let t = TaskId::new("t1");
        let report = |answer: &str| Report {
            task: t.clone(),
            answer: answer.into(),
        };
        let fresh = |_: &[EvidenceRead]| Vec::new();
        let publish = |sink: &ReportSink, answer: &str, generation: u64| {
            sink.publish(
                key_of(&t, answer, generation),
                report(answer),
                generation,
                &[],
                fresh,
            )
            .unwrap()
        };
        {
            let sink = ReportSink::open(&path, Durability::OsBuffered).unwrap();
            assert_eq!(publish(&sink, "42", 1), Publication::Applied);
            assert_eq!(
                sink.invalidate(&t, 2, "corrected").unwrap(),
                Some(key_of(&t, "42", 1))
            );
            assert_eq!(sink.current(&t), None);
            // Decided before the invalidation, arriving after it.
            assert_eq!(
                publish(&sink, "41", 1),
                Publication::Stale {
                    changed: Vec::new(),
                    accepts_from: 2
                }
            );
            assert_eq!(publish(&sink, "43", 3), Publication::Applied);
            assert_eq!(publish(&sink, "43", 3), Publication::Duplicate);
        }
        let sink = ReportSink::open(&path, Durability::OsBuffered).unwrap();
        let history = sink.history(&t);
        assert_eq!(history.len(), 2);
        assert_eq!(
            history[0].1,
            ReportState::Retracted {
                reason: "corrected".into()
            }
        );
        assert_eq!(history[1].0.report.answer, "43");
        assert_eq!(history[1].1, ReportState::Current);
        assert_eq!(history[1].0.supersedes, Some(key_of(&t, "42", 1)));
        assert_eq!(
            publish(&sink, "44", 3),
            Publication::Stale {
                changed: Vec::new(),
                accepts_from: 4
            },
            "a generation already published is not accepted again"
        );
        assert_eq!(publish(&sink, "45", 4), Publication::Applied);
        let history = sink.history(&t);
        assert_eq!(
            history[1].1,
            ReportState::Superseded {
                by: key_of(&t, "45", 4)
            }
        );
        assert_eq!(sink.current(&t).map(|r| r.report.answer), Some("45".into()));
        assert_eq!((sink.retractions(), sink.duplicate_current()), (1, 0));
    }

    /// A placeholder resolved from the searched shard is a dependency of the found
    /// evidence: a publication reading it is refused once that document changes, while an
    /// update of an unrelated document of the same shard does not refuse it.
    #[tokio::test]
    async fn shard_resolved_placeholders_are_dependencies_of_a_publication() {
        let node = NodeId::local_named("n");
        let doc = |id: &str, text: &str| {
            (
                id.to_owned(),
                Document {
                    id: id.into(),
                    hash: ContentHash::of(text.as_bytes()),
                    media_type: "text/plain".into(),
                    text: text.into(),
                },
            )
        };
        let names = "The mission codename is Falcon.";
        let shards = Arc::new(Shards::default());
        shards.insert(Shard {
            id: "s0".into(),
            owner: AgentId::new("a0"),
            topics: vec!["launch".into()],
            revision: 0,
            latency_ms: 0,
            documents: BTreeMap::from([
                doc("misc", "Crew notes are filed weekly."),
                doc("names", names),
                doc("windows", "The launch window for Falcon opens at dawn."),
            ]),
        });
        let source = |doc: &str| SourceRef {
            holder: node,
            agent: AgentId::new("a0"),
            shard: "s0".into(),
            doc: doc.into(),
        };
        let exec = ToolExecutor::new(node, shards.clone(), Arc::default(), metrics());
        let token = CancellationToken::new();
        let t = TaskId::new("t1");
        let search = |context: Vec<(String, String)>| ToolCall::SearchShard {
            shard: "s0".into(),
            shard_revision: 0,
            fact: FactRequest {
                key: "window".into(),
                topic: "launch".into(),
                query: "launch window {codename}".into(),
                needs: vec![Need {
                    fact: "codename".into(),
                    value: ValueRule {
                        after: "codename is".into(),
                        before: ".".into(),
                    },
                }],
            },
            context,
            max_hits: 4,
        };
        let run = async |call: ToolCall| {
            exec.execute(call.idempotency_key(&t), &call, &token)
                .await
                .unwrap()
                .0
        };
        let ToolOutput::SearchHitsResolved { hits, placeholders } = run(search(Vec::new())).await
        else {
            panic!("the placeholder came from the shard");
        };
        let placeholder = PlaceholderSource {
            fact: "codename".into(),
            source: source("names"),
            hash: ContentHash::of(names.as_bytes()),
        };
        assert_eq!(placeholders, std::slice::from_ref(&placeholder));
        let window = &hits[0].reference;
        assert!(matches!(
            run(search(vec![("codename".into(), names.into())])).await,
            ToolOutput::SearchHits(_)
        ));

        let reads = vec![
            EvidenceRead {
                fact: "window".into(),
                placeholder: None,
                source: window.source.clone(),
                hash: window.hash,
            },
            EvidenceRead {
                fact: "window".into(),
                placeholder: Some("codename".into()),
                source: placeholder.source.clone(),
                hash: placeholder.hash,
            },
        ];
        let publish = |generation: u64| ToolCall::PublishReport {
            task: t.clone(),
            agent: AgentId::new("a0"),
            answer: "dawn".into(),
            generation,
            reads: reads.clone(),
        };
        let store = ArtifactStore::default();
        shards.update_document(
            &store,
            "s0",
            "misc",
            "text/plain",
            "Crew notes are filed daily.",
        );
        assert_eq!(
            run(publish(1)).await,
            ToolOutput::Published { first_time: true }
        );
        shards.update_document(
            &store,
            "s0",
            "names",
            "text/plain",
            "The mission codename is Eagle.",
        );
        assert_eq!(
            run(publish(2)).await,
            ToolOutput::StalePublication {
                generation: 2,
                changed: vec![reads[1].clone()],
                accepts_from: 2,
            }
        );
    }

    /// Crash window: the side effect reached the sink but the ledger record was lost.
    /// Re-execution after restart must not apply the effect again.
    #[tokio::test]
    async fn side_effect_is_not_repeated_when_ledger_record_was_lost() {
        let guard = crate::persist::TestDir::new("tools-test");
        let dir = &guard.0;
        let call = ToolCall::PublishReport {
            task: TaskId::new("t1"),
            agent: AgentId::new("a0"),
            answer: "42".into(),
            generation: 1,
            reads: Vec::new(),
        };
        let key = call.idempotency_key(&TaskId::new("t1"));
        let node = NodeId::local_named("n");
        let token = CancellationToken::new();
        {
            let sink = Arc::new(
                ReportSink::open(&dir.join("reports.log"), Durability::OsBuffered).unwrap(),
            );
            let exec = ToolExecutor::open(
                node,
                Arc::default(),
                sink,
                metrics(),
                &dir.join("tools.ledger"),
                Durability::OsBuffered,
            )
            .unwrap();
            let (out, cached) = exec.execute(key, &call, &token).await.unwrap();
            assert_eq!(
                (out, cached),
                (ToolOutput::Published { first_time: true }, false)
            );
        }
        // Simulate losing the ledger record (crash between sink write and ledger write).
        std::fs::remove_file(dir.join("tools.ledger")).unwrap();
        let m = metrics();
        let sink =
            Arc::new(ReportSink::open(&dir.join("reports.log"), Durability::OsBuffered).unwrap());
        let exec = ToolExecutor::open(
            node,
            Arc::default(),
            sink.clone(),
            m.clone(),
            &dir.join("tools.ledger"),
            Durability::OsBuffered,
        )
        .unwrap();
        let (out, _) = exec.execute(key, &call, &token).await.unwrap();
        assert_eq!(out, ToolOutput::Published { first_time: false });
        assert_eq!(m.get(Counter::SideEffectsSuppressed), 1);
        assert_eq!(sink.reports().len(), 1);
        assert_eq!(sink.duplicate_records(), 0);
        // With the ledger intact the call is not executed at all.
        let (_, cached) = exec.execute(key, &call, &token).await.unwrap();
        assert!(cached);
    }
}

//! Drives a scenario through the swarm control RPCs (`Control`, `Subscribe`): assigns tasks,
//! fires event triggers, optionally interrupts (crashes + restarts) a node, waits for
//! completion + quiescence, and summarizes. The same code path runs against in-process nodes
//! (irpc local clients) and remote nodes (irpc over Iroh).

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, bail};
use parking_lot::RwLock;
use serde::{Deserialize, Serialize};
use swarm_model::InferenceBackend;
use tokio::sync::{mpsc, oneshot};
use tokio_util::sync::CancellationToken;
use tracing::warn;

use crate::agent::{AgentSpec, spawn_agent};
use crate::inbox::InboxConfig;
use crate::intervene::Interventions;
use crate::limits::Limits;
use crate::metrics::{MeasurementLabel, MetricsReport, TransportLabel};
use crate::node::{Node, NodeConfig};
use crate::policy::DecisionPolicy;
use crate::protocol::*;
use crate::scenario::{Action, Scenario, Trigger};

#[derive(Clone, Debug)]
pub struct RunConfig {
    pub policy: Arc<DecisionPolicy>,
    pub inbox: InboxConfig,
    pub limits: Limits,
    /// Number of latent vectors composed for eligible decision-caused sends; 0 disables them.
    pub latent_k: u32,
    /// Delegation depth of root tasks (`NodeConfig::root_depth_budget`; default 2).
    pub root_depth_budget: u8,
    /// Overrides the scenario's timeout.
    pub timeout: Option<Duration>,
    /// Export runtime events (incl. ingest/decision traces) as JSON lines.
    pub trace_jsonl: Option<PathBuf>,
    /// Transport-layer ablations (evaluation).
    pub interventions: Interventions,
    /// Inference budget per node (decision calls + ingested events).
    pub budget: Option<u64>,
    /// Request no-activity timeout (default 5 s; raise for real-model peers).
    pub request_timeout: Option<Duration>,
    /// Ingest batcher collection window (default zero: batch only what is already queued).
    pub ingest_window: Option<Duration>,
    /// Decision tick (default zero: decisions start at once).
    pub decision_tick: Option<Duration>,
    /// Runtime-driven topology growth (default: off).
    pub growth: crate::policy::growth::GrowthConfig,
    /// Sensorium `self.*` packet block (default off).
    pub sensorium: bool,
    /// Case memory retrieval (default off).
    pub cases: Option<Arc<crate::cases::CaseMemory>>,
    /// Creator-issued, receipt-bound task episodes over the source-memory socket protocol.
    pub source_memory: Option<Arc<crate::source_memory::SourceMemory>>,
    /// Task environment: proposes candidate commands and runs the chosen one (default off).
    pub environment: Option<Arc<dyn crate::environment::CommandEnvironment>>,
    /// Deadline for one environment reply (default 30 s; the slice invariant is that no
    /// decision waits on anything of unbounded duration).
    pub environment_timeout: Option<Duration>,
    /// Durable node state (agent event logs, inbox journals, checkpoints). `None` = in-memory:
    /// nothing is written, so no agent state survives the run (and nothing can be seeded from
    /// it later). See `SeedState`.
    pub data_dir: Option<std::path::PathBuf>,
    /// Start one agent from a *saved* agent's recurrent state: the model's memory is restored
    /// under the new agent's id and the runtime's event offset continues from the seed's, while
    /// the task bookkeeping starts fresh from this run's scenario. What this carries is context
    /// (what the seed ingested), not skill: docs/RESULTS.md, "Seeded agents".
    pub seed_state: Option<SeedState>,
    /// The run's shared SQLite database: one file every agent in the run can read and write
    /// (default off: no `sql` candidate is ever offered). See `crate::shared_db`.
    pub shared_db: Option<Arc<crate::shared_db::SharedDb>>,
    /// Put the database's `notes` rows into every decision packet, so the RWKV head conditions
    /// on what any agent of the node left there (default off: packets unchanged).
    pub packet_notes: bool,
    /// Claims rule over those rows (default off; needs `packet_notes`).
    pub claims: Option<crate::policy::ClaimsRule>,
    /// Decisions a live environment proposal may stay unselected before it is dropped
    /// (default `None`: the node's own bound, 3).
    pub max_proposal_idle: Option<u32>,
    /// Opt-in deterministic discrete-event execution (`--deterministic-eval`).
    pub deterministic_eval: bool,
}

/// One agent started from another agent's saved recurrent state (a checkpoint file of a
/// durable run). The runtime's tasks come from this run's scenario; only the model's memory and
/// the event offset are carried over, so the seeded agent continues the old stream at the right
/// offset instead of failing an offset check on its first ingest.
#[derive(Clone, Debug)]
pub struct SeedState {
    /// The agent of *this* run that starts warm.
    pub agent: crate::protocol::AgentId,
    /// The checkpoint file to restore (`<data-dir>/agents/<id>/checkpoint.bin` of the source
    /// run). Its backend state and version are what get restored.
    pub checkpoint: std::path::PathBuf,
}

impl Default for RunConfig {
    fn default() -> Self {
        Self {
            policy: Arc::new(DecisionPolicy::default()),
            inbox: InboxConfig::default(),
            limits: Limits::default(),
            latent_k: 0,
            root_depth_budget: crate::agent::ROOT_DEPTH_BUDGET,
            timeout: None,
            trace_jsonl: None,
            interventions: Interventions::default(),
            budget: None,
            request_timeout: None,
            ingest_window: None,
            decision_tick: None,
            growth: Default::default(),
            sensorium: false,
            cases: None,
            source_memory: None,
            environment: None,
            environment_timeout: None,
            data_dir: None,
            seed_state: None,
            shared_db: None,
            packet_notes: false,
            claims: None,
            max_proposal_idle: None,
            deterministic_eval: false,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TaskOutcome {
    pub id: String,
    pub assignee: String,
    pub answer: Option<String>,
    pub correct: bool,
    pub completions: u32,
    pub cancelled: bool,
    pub messages: u64,
    pub bytes: u64,
    pub communication_useful: bool,
}

/// Which demo behaviours were observed in this run.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Checklist {
    pub delegation: bool,
    pub useful_finding: bool,
    pub evidence_fetch: bool,
    pub completion: bool,
    pub redundant_work_cancelled: bool,
    pub correction_applied: bool,
    pub no_value_task_silent: bool,
    /// Only meaningful when an interruption was requested.
    pub recovered_after_interruption: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RunSummary {
    pub scenario: String,
    pub seed: u64,
    pub label: MeasurementLabel,
    pub policy: String,
    pub nodes: Vec<String>,
    pub elapsed_ms: u64,
    pub timed_out: bool,
    pub tasks: Vec<TaskOutcome>,
    pub checklist: Checklist,
    pub reports_published: usize,
    /// Report-sink records applied more than once for the same idempotency key.
    pub duplicate_side_effects: usize,
    pub interrupted_node: Option<String>,
    pub recovery: Vec<RecoveryInfo>,
    /// Inference budget consumed (backend decision calls + ingested events, all nodes).
    pub budget_used: u64,
    pub budget_exhausted: bool,
    /// Summed over nodes; a restarted node's counters start again at zero.
    pub metrics: MetricsReport,
}

impl RunSummary {
    pub fn all_correct(&self) -> bool {
        !self.timed_out && self.tasks.iter().all(|t| t.correct)
    }
}

pub type RestartFuture<'a> = Pin<Box<dyn Future<Output = anyhow::Result<SwarmClient>> + Send + 'a>>;

/// Crash + restart of one node, triggered by the first event matching `when`.
pub struct Interrupt<'a> {
    pub node: String,
    pub when: Box<dyn Fn(&ControlEvent) -> bool + Send + 'a>,
    /// Kills the node, starts it again, and returns the client to use afterwards.
    pub restart: Box<dyn FnMut() -> RestartFuture<'a> + Send + 'a>,
}

/// Runs the whole scenario in one process over irpc local channels.
pub async fn run_local(
    scenario: &Scenario,
    backend: Arc<dyn InferenceBackend>,
    cfg: RunConfig,
) -> anyhow::Result<RunSummary> {
    scenario.validate()?;
    let kind = backend.info().kind;
    let mut node_cfg = NodeConfig::local(
        "local",
        MeasurementLabel {
            transport: TransportLabel::LocalProcess,
            backend: kind,
        },
    );
    node_cfg.limits = cfg.limits.clone();
    node_cfg.latent_k = cfg.latent_k;
    node_cfg.root_depth_budget = cfg.root_depth_budget;
    node_cfg.inbox = cfg.inbox.clone();
    node_cfg.trace_jsonl = cfg.trace_jsonl.clone();
    node_cfg.interventions = cfg.interventions.clone();
    node_cfg.budget = cfg.budget;
    node_cfg.comm_policy = cfg.policy.comm.mode;
    node_cfg.growth = cfg.growth.clone();
    node_cfg.sensorium = cfg.sensorium;
    node_cfg.cases = cfg.cases.clone();
    node_cfg.source_memory = cfg.source_memory.clone();
    node_cfg.environment = cfg.environment.clone();
    node_cfg.shared_db = cfg.shared_db.clone();
    node_cfg.data_dir = cfg.data_dir.clone();
    node_cfg.seed_state = cfg.seed_state.clone();
    node_cfg.packet_notes = cfg.packet_notes;
    node_cfg.claims = cfg.claims;
    if let Some(idle) = cfg.max_proposal_idle {
        node_cfg.max_proposal_idle = idle.max(1);
    }
    if let Some(t) = cfg.environment_timeout {
        node_cfg.environment_timeout = t;
    }
    node_cfg.request_timeout = cfg.request_timeout;
    if let Some(w) = cfg.ingest_window {
        node_cfg.ingest_window = w;
    }
    if let Some(t) = cfg.decision_tick {
        node_cfg.decision_tick = t;
    }
    node_cfg.deterministic_eval = cfg.deterministic_eval;
    let node = Node::spawn(node_cfg, backend)?;
    let sim_clock = node.sim_clock().cloned();
    let hosted = scenario.agents.iter().map(|a| a.id.clone()).collect();
    node.install_shards(scenario, &hosted)?;
    for a in &scenario.agents {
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
            cfg.policy.clone(),
        )
        .await?;
    }
    let summary = drive_inner(
        vec![("local".into(), node.client())],
        scenario,
        cfg.timeout,
        None,
        sim_clock,
    )
    .await;
    node.stop().await;
    summary
}

const RPC_TIMEOUT: Duration = Duration::from_secs(3);

pub async fn control(client: &SwarmClient, req: ControlRequest) -> anyhow::Result<ControlReply> {
    tokio::time::timeout(RPC_TIMEOUT, client.rpc(req))
        .await
        .context("control request timed out")?
        .context("control request failed")
}

pub async fn status(client: &SwarmClient) -> anyhow::Result<NodeStatus> {
    match control(client, ControlRequest::Status).await? {
        ControlReply::Status(s) => Ok(*s),
        other => bail!("unexpected status reply {other:?}"),
    }
}

async fn expect_ok(client: &SwarmClient, req: ControlRequest) -> anyhow::Result<()> {
    match control(client, req).await? {
        ControlReply::Ok => Ok(()),
        other => bail!("control request refused: {other:?}"),
    }
}

/// Keeps one event subscription per node alive, re-subscribing after failures and
/// resuming after the last event received (the node replays what the controller missed;
/// after a node restart, every event of its new incarnation). Every item, including each
/// `Subscribed` header, is forwarded in order.
fn spawn_subscriptions(
    clients: Arc<RwLock<Vec<SwarmClient>>>,
    tx: mpsc::UnboundedSender<(usize, ControlEvent)>,
    stop: CancellationToken,
) -> Vec<oneshot::Receiver<()>> {
    let n = clients.read().len();
    // Control events are small; a node never needs more than an envelope's worth.
    let event_limit = Limits::default().max_event_frame();
    (0..n)
        .map(|i| {
            let (ready_tx, ready_rx) = oneshot::channel();
            let (clients, tx, stop) = (clients.clone(), tx.clone(), stop.clone());
            tokio::spawn(async move {
                let mut ready = Some(ready_tx);
                let mut resume: Option<SubscribeResume> = None;
                while !stop.is_cancelled() {
                    let client = clients.read()[i].clone();
                    let run = async {
                        let mut rx = crate::wire::server_streaming(
                            &client,
                            Subscribe { resume },
                            256,
                            event_limit,
                        )
                        .await
                        .ok()?;
                        while let Ok(Some(ev)) = rx.recv().await {
                            match &ev {
                                ControlEvent::Subscribed { incarnation, next } => {
                                    resume = Some(SubscribeResume {
                                        incarnation: *incarnation,
                                        next: *next,
                                    });
                                    if let Some(r) = ready.take() {
                                        r.send(()).ok();
                                    }
                                }
                                _ => {
                                    if let Some(r) = resume.as_mut() {
                                        r.next += 1;
                                    }
                                }
                            }
                            if tx.send((i, ev)).is_err() {
                                return None;
                            }
                        }
                        Some(())
                    };
                    tokio::select! {
                        _ = stop.cancelled() => return,
                        _ = run => {}
                    }
                    tokio::time::sleep(Duration::from_millis(100)).await;
                }
            });
            ready_rx
        })
        .collect()
}

/// Feeds tasks and triggers to the nodes (`(name, client)`, together hosting every
/// scenario agent), waits until every root task is terminal and all nodes are quiescent
/// (or timeout), then summarizes.
pub async fn drive(
    nodes: Vec<(String, SwarmClient)>,
    scenario: &Scenario,
    timeout: Option<Duration>,
    interrupt: Option<Interrupt<'_>>,
) -> anyhow::Result<RunSummary> {
    drive_inner(nodes, scenario, timeout, interrupt, None).await
}

async fn drive_inner(
    nodes: Vec<(String, SwarmClient)>,
    scenario: &Scenario,
    timeout: Option<Duration>,
    mut interrupt: Option<Interrupt<'_>>,
    sim_clock: Option<Arc<crate::clock::SimClock>>,
) -> anyhow::Result<RunSummary> {
    let started = Instant::now();
    let timeout = timeout.unwrap_or(Duration::from_millis(scenario.timeout_ms));
    if let Some(clk) = &sim_clock {
        clk.set_max_sim_duration(timeout);
    }
    let names: Vec<String> = nodes.iter().map(|(n, _)| n.clone()).collect();
    let clients = Arc::new(RwLock::new(
        nodes.into_iter().map(|(_, c)| c).collect::<Vec<_>>(),
    ));
    let client = |i: usize| clients.read()[i].clone();

    // Wait until every node answers and has exchanged Hello with its peers.
    let ready_deadline = Instant::now() + Duration::from_secs(20);
    let mut statuses: Vec<NodeStatus> = Vec::new();
    for (i, name) in names.iter().enumerate() {
        let mut last: String;
        loop {
            match status(&client(i)).await {
                Ok(s) if s.peers_ready => {
                    statuses.push(s);
                    break;
                }
                Ok(s) => {
                    last = if s.peer_errors.is_empty() {
                        "waiting for peer Hello".into()
                    } else {
                        format!("peer errors: {}", s.peer_errors.join("; "))
                    }
                }
                Err(e) => last = format!("{e:#}"),
            }
            if Instant::now() > ready_deadline {
                bail!("node {name} not ready: {last}");
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }
    let mut agent_node: HashMap<String, usize> = HashMap::new();
    let mut shard_node: HashMap<String, usize> = HashMap::new();
    for (i, s) in statuses.iter().enumerate() {
        for a in &s.agents {
            agent_node.insert(a.to_string(), i);
        }
        for sh in &s.shards {
            shard_node.insert(sh.clone(), i);
        }
    }
    for a in &scenario.agents {
        anyhow::ensure!(
            agent_node.contains_key(&a.id),
            "no node hosts agent {}",
            a.id
        );
    }

    let stop = CancellationToken::new();
    let (ev_tx, mut ev_rx) = mpsc::unbounded_channel();
    for r in spawn_subscriptions(clients.clone(), ev_tx, stop.clone()) {
        tokio::time::timeout(Duration::from_secs(10), r)
            .await
            .context("event subscription not established")?
            .ok();
    }
    let _driver_guard = sim_clock.as_ref().map(|c| c.attach_driver());
    let mut setup_guard = sim_clock.as_ref().map(|c| c.begin_driver_setup());

    let assign = |task_id: &str| {
        let t = scenario.tasks.iter().find(|t| t.id == task_id).cloned();
        let i = t
            .as_ref()
            .and_then(|t| agent_node.get(&t.assignee).copied());
        let c = i.map(client);
        async move {
            if let (Some(t), Some(c)) = (t, c) {
                expect_ok(
                    &c,
                    ControlRequest::Assign {
                        agent: t.assignee(),
                        task: t.spec(),
                    },
                )
                .await
            } else {
                Ok(())
            }
        }
    };
    for t in scenario.tasks.iter().filter(|t| t.assign_at_start) {
        assign(&t.id).await?;
    }
    // Tasks as currently posed (after `update_task` actions); correctness uses these.
    let mut tasks_eff = scenario.tasks.clone();
    let mut fired = vec![false; scenario.events.len()];
    let mut run_actions = Vec::new();
    let fire = |fired: &mut Vec<bool>, pred: &dyn Fn(&Trigger) -> bool, out: &mut Vec<Action>| {
        for (i, e) in scenario.events.iter().enumerate() {
            if !fired[i] && pred(&e.trigger) {
                fired[i] = true;
                out.push(e.action.clone());
            }
        }
    };
    fire(
        &mut fired,
        &|t| matches!(t, Trigger::Start),
        &mut run_actions,
    );

    let mut work_cancelled = false;
    let mut corrections = 0u64;
    let mut evidence_fetches = 0u64;
    let mut interrupted: Option<String> = None;
    let mut quiet_ticks = 0;
    let mut timed_out = false;
    // Per node: (incarnation, next control-event sequence number) processed so far.
    let mut seen: Vec<Option<(u64, u64)>> = vec![None; names.len()];
    let mut processed_events = 0usize;
    let mut tick = tokio::time::interval(Duration::from_millis(50));
    tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    loop {
        for action in run_actions.drain(..) {
            let (i, req) = match action {
                Action::UpdateDocument { shard, doc, text } => (
                    shard_node.get(&shard).copied(),
                    ControlRequest::UpdateDocument { shard, doc, text },
                ),
                Action::CancelTask { agent, task } => (
                    agent_node.get(&agent).copied(),
                    ControlRequest::CancelTask {
                        agent: AgentId::new(agent),
                        task: TaskId::new(task),
                        reason: "cancelled by scenario".into(),
                    },
                ),
                Action::AssignTask { task } => {
                    assign(&task).await?;
                    continue;
                }
                Action::UpdateTask {
                    task,
                    question,
                    facts,
                    answer_template,
                    expected,
                } => {
                    let Some(t) = tasks_eff.iter_mut().find(|t| t.id == task) else {
                        continue;
                    };
                    *t = t.updated(
                        &question,
                        facts.as_ref(),
                        answer_template.as_ref(),
                        expected.as_ref(),
                    );
                    (
                        agent_node.get(&t.assignee).copied(),
                        ControlRequest::UpdateTask {
                            agent: t.assignee(),
                            task: t.spec(),
                        },
                    )
                }
            };
            if let Some(i) = i {
                expect_ok(&client(i), req).await?;
            }
        }
        // Release initial setup guard once all assign_at_start tasks and Trigger::Start actions
        // have been delivered to the nodes.
        setup_guard.take();
        if processed_events > 0 {
            if let Some(clk) = &sim_clock {
                clk.on_control_events_processed(processed_events);
            }
            processed_events = 0;
        }
        tokio::select! {
            // Queued events always go first: triggers must be acted on before any
            // quiescence decision.
            biased;
            ev = ev_rx.recv() => {
                let Some((node, ev)) = ev else { break };
                if let ControlEvent::Subscribed { incarnation, next } = ev {
                    if let Some((inc, n)) = seen[node]
                        && inc == incarnation
                        && next > n
                    {
                        warn!(node = %names[node], lost = next - n, "control events no longer held by the node were skipped");
                    }
                    seen[node] = Some((incarnation, next));
                    continue;
                }
                processed_events += 1;
                if let Some((_, n)) = seen[node].as_mut() {
                    *n += 1;
                }
                let is = |a: &AgentId, s: &str| a.as_str() == s;
                match &ev {
                    ControlEvent::FactKnown { agent, fact } => fire(&mut fired, &|t| {
                        matches!(t, Trigger::FactKnown { agent: a, fact: f } if is(agent, a) && f == fact)
                    }, &mut run_actions),
                    ControlEvent::EvidenceFetched { agent, fact } => {
                        evidence_fetches += 1;
                        fire(&mut fired, &|t| {
                            matches!(t, Trigger::EvidenceFetched { agent: a, fact: f } if is(agent, a) && f == fact)
                        }, &mut run_actions)
                    }
                    ControlEvent::ToolStarted { agent, tool, .. } => fire(&mut fired, &|t| {
                        matches!(t, Trigger::ToolStarted { agent: a, tool: x } if is(agent, a) && x == tool)
                    }, &mut run_actions),
                    ControlEvent::TaskCompleted { agent, task, root: true } => fire(&mut fired, &|t| {
                        matches!(t, Trigger::TaskCompleted { agent: a, task: x } if is(agent, a) && x == task.as_str())
                    }, &mut run_actions),
                    ControlEvent::TaskCancelled { task, .. } => {
                        if !scenario.tasks.iter().any(|t| t.id == task.as_str()) {
                            work_cancelled = true;
                        }
                    }
                    ControlEvent::ToolAborted { .. } => work_cancelled = true,
                    ControlEvent::CorrectionApplied { .. } => corrections += 1,
                    _ => {}
                }
                if interrupted.is_none()
                    && let Some(int) = interrupt.as_mut()
                    && (int.when)(&ev)
                {
                    let i = names.iter().position(|n| *n == int.node).context("unknown interrupt node")?;
                    let new_client = (int.restart)().await?;
                    clients.write()[i] = new_client;
                    // Not drained until the subscription reaches the new incarnation.
                    seen[i] = None;
                    interrupted = Some(int.node.clone());
                }
            }
            _ = tick.tick() => {
                let mut all_quiet = true;
                let mut exhausted = false;
                let mut terminal = BTreeMap::new();
                // Poll all nodes concurrently (one round trip per tick, not one per node).
                let polls: Vec<_> = (0..statuses.len())
                    .map(|i| {
                        let c = client(i);
                        tokio::spawn(async move { status(&c).await })
                    })
                    .collect();
                let mut drained = true;
                for ((i, slot), poll) in statuses.iter_mut().enumerate().zip(polls) {
                    match poll.await {
                        Ok(Ok(s)) => {
                            all_quiet &= s.quiescent;
                            exhausted |= s.budget_exhausted;
                            for o in &s.outcomes {
                                terminal.insert(o.task.to_string(), o.done || o.cancelled);
                            }
                            // Every control event the node emitted before this status must
                            // have been processed (its trigger may still add work).
                            drained &= seen[i]
                                .is_some_and(|(inc, n)| inc == s.incarnation && n >= s.control_events);
                            // A lost backend or an agent whose model state could not be
                            // kept in step ends the run at once, with the reason.
                            let counter = |k: &str| s.metrics.counters.get(k).copied().unwrap_or(0);
                            if counter("backend_connection_lost") > 0 {
                                stop.cancel();
                                bail!("backend connection lost on node {} (see its log for the adapter error)", names[i]);
                            }
                            let unhealthy = counter("model_state_unhealthy");
                            if unhealthy > 0 {
                                stop.cancel();
                                bail!(
                                    "model state of {unhealthy} agent(s) on node {} could not be kept in step with the event log",
                                    names[i]
                                );
                            }
                            *slot = s;
                        }
                        _ => all_quiet = false,
                    }
                }
                let done = exhausted
                    || tasks_eff.iter().all(|t| terminal.get(&t.id).copied().unwrap_or(false));
                if done && all_quiet && drained && run_actions.is_empty() && ev_rx.is_empty() {
                    quiet_ticks += 1;
                    if quiet_ticks >= 3 {
                        break;
                    }
                } else {
                    quiet_ticks = 0;
                }
                if started.elapsed() > timeout
                    || sim_clock.as_ref().is_some_and(|c| c.is_timed_out())
                {
                    timed_out = true;
                    break;
                }
            }
        }
    }
    stop.cancel();

    let outcomes: BTreeMap<String, RootOutcome> = statuses
        .iter()
        .flat_map(|s| s.outcomes.iter().map(|o| (o.task.to_string(), o.clone())))
        .collect();
    let metrics = merge_reports(statuses.iter().map(|s| s.metrics.clone()).collect());
    let kind_sent = |k: BodyKind| metrics.per_kind.get(k.name()).map_or(0, |t| t.messages);
    let tasks: Vec<TaskOutcome> = tasks_eff
        .iter()
        .map(|t| {
            let o = outcomes.get(&t.id);
            let answer = o.and_then(|o| o.answer.clone());
            let traffic = metrics.per_task.get(&t.id).copied().unwrap_or_default();
            TaskOutcome {
                id: t.id.clone(),
                assignee: t.assignee.clone(),
                correct: answer.as_deref().is_some_and(|a| t.is_correct(a)),
                answer,
                completions: o.map_or(0, |o| o.completions),
                cancelled: o.is_some_and(|o| o.cancelled),
                messages: traffic.messages,
                bytes: traffic.bytes,
                communication_useful: t.communication_useful,
            }
        })
        .collect();
    let recovery: Vec<RecoveryInfo> = statuses.iter().flat_map(|s| s.recovery.clone()).collect();
    let checklist = Checklist {
        delegation: kind_sent(BodyKind::Delegate) > 0,
        useful_finding: kind_sent(BodyKind::Finding) > 0,
        // Events and counters polled from every node's status (counters restart with a
        // restarted node, events can predate a subscription): either is evidence.
        evidence_fetch: evidence_fetches > 0
            || metrics
                .counters
                .get("evidence_fetched")
                .copied()
                .unwrap_or(0)
                > 0,
        completion: tasks.iter().all(|t| t.answer.is_some() || t.cancelled),
        // Events can be missed while a node restarts; counters are polled from status. A
        // redundant request the transport still held when it was cancelled is withdrawn
        // instead (never delivered, so no Cancel and no work at the peer).
        redundant_work_cancelled: work_cancelled
            || metrics.counters.get("tools_aborted").copied().unwrap_or(0) > 0
            || metrics.counters.get("cancels_sent").copied().unwrap_or(0) > 0
            || metrics
                .counters
                .get("requests_withdrawn")
                .copied()
                .unwrap_or(0)
                > 0,
        correction_applied: corrections > 0
            || metrics
                .counters
                .get("corrections_applied")
                .copied()
                .unwrap_or(0)
                > 0,
        no_value_task_silent: tasks
            .iter()
            .filter(|t| !t.communication_useful)
            .all(|t| t.messages == 0),
        recovered_after_interruption: interrupted.is_some()
            && !recovery.is_empty()
            && tasks.iter().all(|t| t.answer.is_some() || t.cancelled),
    };
    Ok(RunSummary {
        scenario: scenario.name.clone(),
        seed: scenario.seed,
        label: metrics.label.clone(),
        policy: format!(
            "decisions scored by backend; communication: {}",
            statuses[0].comm_policy.label()
        ),
        nodes: names,
        elapsed_ms: started.elapsed().as_millis() as u64,
        timed_out,
        tasks,
        checklist,
        reports_published: statuses.iter().map(|s| s.reports).sum(),
        duplicate_side_effects: statuses.iter().map(|s| s.duplicate_reports).sum(),
        interrupted_node: interrupted,
        recovery,
        budget_used: metrics.counters.get("backend_calls").copied().unwrap_or(0)
            + metrics
                .counters
                .get("events_ingested")
                .copied()
                .unwrap_or(0),
        budget_exhausted: statuses.iter().any(|s| s.budget_exhausted),
        metrics,
    })
}

/// Sums counters/traffic across nodes; for histograms keeps summed counts and the max of
/// each percentile (a conservative bound, not an exact merged quantile).
pub fn merge_reports(mut reports: Vec<MetricsReport>) -> MetricsReport {
    let mut first = reports.remove(0);
    for r in reports {
        for (k, v) in r.counters {
            *first.counters.entry(k).or_default() += v;
        }
        for (k, v) in r.per_task {
            let e = first.per_task.entry(k).or_default();
            e.messages += v.messages;
            e.bytes += v.bytes;
        }
        for (k, v) in r.per_kind {
            let e = first.per_kind.entry(k).or_default();
            e.messages += v.messages;
            e.bytes += v.bytes;
        }
        for (k, v) in r.histograms {
            match first.histograms.get_mut(&k) {
                Some(e) => {
                    e.count += v.count;
                    e.p50 = e.p50.max(v.p50);
                    e.p95 = e.p95.max(v.p95);
                    e.p99 = e.p99.max(v.p99);
                    e.max = e.max.max(v.max);
                }
                None => {
                    first.histograms.insert(k, v);
                }
            }
        }
    }
    first
}

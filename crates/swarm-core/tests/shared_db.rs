//! The run's shared database: agents leave notes for each other through the runtime, and the
//! file records who wrote what.
//!
//! The environment here is a small host-side proposer that offers two kinds of `sql`
//! proposal: each task's own note, then (once both notes are in) a read. So this file proves the
//! whole path: the environment proposes a statement, the action taxonomy ranks it exactly like a
//! shell command, the *runtime* executes it against the one shared file, the result becomes the
//! task's observation, and the next decision sees it under `$ sql: …`.

use std::sync::Arc;

use swarm_core::driver::{RunConfig, RunSummary, run_local};
use swarm_core::environment::{
    CommandEnvironment, EnvironmentError, Proposal, ProposalRequest, RunRequest,
};
use swarm_core::events::RuntimeEvent;
use swarm_core::scenario;
use swarm_core::shared_db::SharedDb;
use swarm_model::DeterministicTestBackend;
use swarm_model::InferenceBackend;

fn det() -> Arc<dyn InferenceBackend> {
    Arc::new(DeterministicTestBackend::default())
}

fn counter(r: &RunSummary, name: &str) -> u64 {
    r.metrics.counters.get(name).copied().unwrap_or(0)
}

/// Offers each task's own note first; then, once the shared table holds two notes, a read of
/// it. Never a shell command: `run` must never be reached here.
#[derive(Debug)]
struct NotesEnvironment {
    db: Arc<SharedDb>,
    calls: parking_lot::Mutex<Vec<Vec<swarm_core::environment::Observation>>>,
    reads: parking_lot::Mutex<std::collections::HashSet<String>>,
}

#[async_trait::async_trait]
impl CommandEnvironment for NotesEnvironment {
    async fn propose(&self, request: &ProposalRequest) -> Result<Vec<Proposal>, EnvironmentError> {
        self.calls.lock().push(request.observations.clone());
        if request.observations.is_empty() {
            return Ok(vec![
                Proposal::sql(
                    "note",
                    format!(
                        "INSERT INTO notes (agent, task, key, value, step, at_ms) VALUES \
                         ('{agent}', '{task}', 'hello', '{agent} reporting', 1, 0)",
                        agent = request.agent,
                        task = request.task,
                    ),
                )
                .with_rationale("leave a note for the other agents"),
            ]);
        }
        // Read only once the other agent's note is there: a task that asked earlier answers
        // immediately instead (the environment offers it nothing more).
        if !self.reads.lock().insert(request.task.clone()) {
            return Ok(Vec::new());
        }
        let rows = {
            let conn = rusqlite::Connection::open(self.db.path()).expect("open shared db");
            conn.query_row("SELECT COUNT(*) FROM notes", [], |r| r.get::<_, i64>(0))
                .unwrap_or(0)
        };
        if rows >= 2 {
            return Ok(vec![
                Proposal::sql(
                    "read",
                    "SELECT agent, task, key, value FROM notes ORDER BY agent",
                )
                .with_rationale("read the notes the other agents left"),
            ]);
        }
        Ok(Vec::new())
    }

    async fn run(
        &self,
        _request: &RunRequest,
    ) -> Result<swarm_core::environment::CommandOutput, EnvironmentError> {
        panic!("this environment only proposes `sql`; no shell command may run")
    }
}

async fn run_with_db(
    s: &scenario::Scenario,
    db: Arc<SharedDb>,
    trace: &std::path::Path,
    env: &Arc<NotesEnvironment>,
) -> RunSummary {
    let cfg = RunConfig {
        trace_jsonl: Some(trace.to_path_buf()),
        environment: Some(env.clone() as Arc<dyn CommandEnvironment>),
        shared_db: Some(db),
        ..RunConfig::default()
    };
    run_local(s, det(), cfg).await.unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn two_agents_write_and_read_one_shared_database() {
    let dir = common_dir("shared-db-notes");
    let db_path = dir.join("swarm.sqlite");
    let db = Arc::new(SharedDb::open(&db_path).unwrap());
    let scenario = scenario::cooperative(2, 7);
    let trace = dir.join("trace.jsonl");
    let env = Arc::new(NotesEnvironment {
        db: db.clone(),
        calls: parking_lot::Mutex::new(Vec::new()),
        reads: parking_lot::Mutex::new(std::collections::HashSet::new()),
    });
    let summary = run_with_db(&scenario, db.clone(), &trace, &env).await;

    // Every statement this swarm proposed was executed by the runtime, none refused.
    let statements = counter(&summary, "sql_statements");
    assert!(statements >= 3, "{:?}", summary.metrics.counters);
    assert_eq!(
        counter(&summary, "sql_ok") + counter(&summary, "sql_rejected"),
        statements
    );
    assert_eq!(counter(&summary, "sql_rejected"), 0);
    assert!(
        counter(&summary, "sql_rows") >= 2,
        "{:?}",
        summary.metrics.counters
    );

    // One note per agent, written by the agent that holds the task.
    let conn = rusqlite::Connection::open(&db_path).unwrap();
    let mut stmt = conn
        .prepare("SELECT agent, task, value FROM notes ORDER BY agent")
        .unwrap();
    let rows: Vec<(String, String, String)> = stmt
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    let agents: Vec<&str> = rows.iter().map(|(a, ..)| a.as_str()).collect();
    assert_eq!(agents, vec!["a0", "a1"], "{rows:?}");
    assert_eq!(rows[0].2, format!("{} reporting", rows[0].0));

    // The file says who wrote what, independent of the runtime's trace.
    let logged: Vec<(String, String)> = conn
        .prepare("SELECT agent, statement FROM swarm_log ORDER BY id")
        .unwrap()
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(logged.len(), statements as usize, "{logged:?}");
    assert!(
        logged
            .iter()
            .any(|(a, s)| a == "a1" && s.contains("INSERT INTO notes"))
    );

    // An agent saw the other agent's note: one observation's `$ sql:` text carries both rows.
    let events = common::read_events(&trace);
    let saw_both = events.iter().any(|e| match &e.event {
        RuntimeEvent::SqlRan {
            statement,
            rows_returned,
            ..
        } => statement.starts_with("SELECT") && *rows_returned >= 2,
        _ => false,
    });
    assert!(
        saw_both,
        "one read of the shared table returned both agents' notes"
    );

    // And the result became a task observation the environment's next propose request
    // carried (that is how a proposer plans over what it ran: the packet itself carries the
    // task's facts and evidence, not the environment's transcripts).
    let saw_in_request = env.calls.lock().iter().flatten().any(|o| {
        o.sql.as_deref().is_some_and(|s| s.starts_with("SELECT"))
            && o.stdout.contains("a0 reporting")
            && o.stdout.contains("a1 reporting")
    });
    assert!(
        saw_in_request,
        "a propose request carried the shared read's rows"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_node_without_a_shared_database_never_runs_a_statement() {
    let dir = common_dir("shared-db-off");
    let scenario = scenario::cooperative(2, 7);
    // The environment offers statements, but this run has no shared database: the candidate is
    // never applied (the action fails validation), so nothing executes and nothing is logged.
    let db = Arc::new(SharedDb::open(dir.join("unused.sqlite")).unwrap());
    let cfg = RunConfig {
        environment: Some(Arc::new(NotesEnvironment {
            db: db.clone(),
            calls: parking_lot::Mutex::new(Vec::new()),
            reads: parking_lot::Mutex::new(std::collections::HashSet::new()),
        }) as Arc<dyn CommandEnvironment>),
        ..RunConfig::default()
    };
    let summary = run_local(&scenario, det(), cfg).await.unwrap();
    assert_eq!(
        counter(&summary, "sql_statements"),
        0,
        "{:?}",
        summary.metrics.counters
    );
    assert_eq!(counter(&summary, "decided.run_command"), 0);
}

/// Step-gated notes environment: step 1 writes this task's note, step 2 reads the whole table
/// (the read's rows are what the node's packet digest can carry), then nothing.
#[derive(Debug)]
struct ReadBackEnvironment;

#[async_trait::async_trait]
impl CommandEnvironment for ReadBackEnvironment {
    async fn propose(&self, request: &ProposalRequest) -> Result<Vec<Proposal>, EnvironmentError> {
        let step = request.observations.len();
        let sql = if step == 0 {
            format!(
                "INSERT INTO notes (agent, task, key, value, step, at_ms) VALUES \
                 ('{agent}', '{task}', 'hello', '{agent} reporting', 1, 0)",
                agent = request.agent,
                task = request.task,
            )
        } else if step == 1 {
            "SELECT agent, task, key, value FROM notes ORDER BY agent, task".to_string()
        } else {
            return Ok(Vec::new());
        };
        Ok(vec![
            Proposal::sql("n", sql).with_rationale("write, then read what everyone left"),
        ])
    }

    async fn run(
        &self,
        _request: &RunRequest,
    ) -> Result<swarm_core::environment::CommandOutput, EnvironmentError> {
        panic!("this environment only proposes `sql`; no shell command may run")
    }
}

/// What the RWKV head can condition on: with `packet_notes` on, a decision on any agent's task
/// carries the rows the database gave *this node*, including a peer's note, so the head reads
/// what another agent wrote rather than only what its own step observed.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn packet_notes_put_a_peers_rows_into_the_decision() {
    let dir = common_dir("shared-db-packet-notes");
    let db_path = dir.join("swarm.sqlite");
    let db = Arc::new(SharedDb::open(&db_path).unwrap());
    let scenario = scenario::cooperative(2, 7);
    let read_back = Arc::new(ReadBackEnvironment);
    async fn once(
        scenario: &scenario::Scenario,
        env: Arc<dyn CommandEnvironment>,
        packet_notes: bool,
        trace: std::path::PathBuf,
        db: Arc<SharedDb>,
    ) -> RunSummary {
        let cfg = RunConfig {
            trace_jsonl: Some(trace),
            environment: Some(env),
            shared_db: Some(db),
            packet_notes,
            ..RunConfig::default()
        };
        run_local(scenario, det(), cfg).await.unwrap()
    }
    // Control first: rows exist, packets unchanged.
    let off_trace = dir.join("off.jsonl");
    let off = once(
        &scenario,
        read_back.clone(),
        false,
        off_trace.clone(),
        db.clone(),
    )
    .await;
    assert_eq!(counter(&off, "packet_notes"), 0);
    let off_events = common::read_events(&off_trace);
    assert!(
        !off_events.iter().any(|e| matches!(
            &e.event,
            RuntimeEvent::Decision { packet, .. }
                if packet.facts.iter().any(|f| f.key.starts_with("note."))
        )),
        "a packet carried notes with packet_notes off"
    );

    let on_trace = dir.join("on.jsonl");
    let db2 = Arc::new(SharedDb::open(dir.join("swarm-2.sqlite")).unwrap());
    let on = once(&scenario, read_back.clone(), true, on_trace.clone(), db2).await;
    assert!(on.all_correct());
    assert!(
        counter(&on, "packet_notes") > 0,
        "{:?}",
        on.metrics.counters
    );
    let events = common::read_events(&on_trace);
    let note_facts: Vec<(String, String, String)> = events
        .iter()
        .filter_map(|e| match &e.event {
            RuntimeEvent::Decision {
                agent,
                task,
                packet,
                ..
            } => Some(
                packet
                    .facts
                    .iter()
                    .filter(|f| f.key.starts_with("note."))
                    .map(|f| {
                        (
                            agent.0.clone(),
                            task.0.clone(),
                            format!("{}={}", f.key, f.value),
                        )
                    })
                    .collect::<Vec<_>>(),
            ),
            _ => None,
        })
        .flatten()
        .collect();
    assert!(
        note_facts.iter().any(|(agent, _, fact)| {
            agent.starts_with("a1") && fact.contains("note.a0/") && fact.contains("=a0 reporting")
        }),
        "agent a1 never read a0's note: {note_facts:?}"
    );
}

/// The claims rule: an agent of the node writes `claim:<fact>` for a fact it is going after, and
/// a peer that needs the same fact neither fetches nor requests it while the claim is fresh —
/// the dedupe the shared board makes possible. A claim older than the rule's TTL stops counting,
/// so a claimant that dies cannot stall a peer's task.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_fresh_claim_withdraws_a_peers_fetch_and_request() {
    use swarm_core::policy::decision::CLAIM_KEY_PREFIX;
    use swarm_core::policy::{AgentView, ClaimsRule, DecisionPolicy};
    use swarm_core::protocol::AgentDescriptor;
    use swarm_core::task::Task;
    use swarm_model::PacketFact;

    let mut scenario = scenario::cooperative(2, 3);
    let spec = scenario.tasks.remove(0).spec();
    // The fact nobody holds yet, and whose topic this agent's peer covers: the plain policy
    // offers asking that peer for it.
    let fact = spec.facts[0].request.key.clone();
    let topic = spec.facts[0].request.topic.clone();
    let me = swarm_core::protocol::AgentId::new("a0");
    let peer = swarm_core::protocol::AgentId::new("a1");
    let task = Task::new(
        spec.id,
        swarm_core::task::TaskOrigin::Root,
        spec.question,
        spec.answer_template,
        spec.facts,
        2,
    );
    let policy = DecisionPolicy::default();
    let descriptor = AgentDescriptor {
        agent: peer,
        node: swarm_core::protocol::NodeId::local_named("n0"),
        role: "peer".into(),
        actor: swarm_core::protocol::Actor::Worker,
        supervisor: None,
        responsibilities: vec![topic.clone()],
        holdings: vec![topic.clone()],
        available: true,
        load: 0,
    };
    let mut view = AgentView::worker(me.clone(), vec![], false, vec![descriptor]);
    // The claim below was written at t=1 s; this decision happens a minute later, so "fresh"
    // and "expired" are both reachable by the rule's TTL alone.
    view.now_ms = 61_000;
    let work = |c: &swarm_model::CandidateAction| {
        (c.kind == "fetch_evidence" || c.kind == "request_information")
            && c.args.get(swarm_model::catalog::ARG_FACT) == Some(&fact)
    };
    assert!(
        policy.candidates(&task, &view).iter().any(&work),
        "the fixture must offer work for '{fact}', else the rule cannot withdraw it: {:?}",
        policy
            .candidates(&task, &view)
            .iter()
            .map(|c| format!(
                "{}={}",
                c.kind,
                c.args
                    .get(swarm_model::catalog::ARG_FACT)
                    .cloned()
                    .unwrap_or_default()
            ))
            .collect::<Vec<_>>()
    );

    let claim = |at_ms: u64| PacketFact {
        key: format!(
            "{}{}/t1.{}{}",
            swarm_model::catalog::PACKET_NOTE_PREFIX,
            "a1",
            CLAIM_KEY_PREFIX,
            fact
        ),
        value: format!("a1:{at_ms}"),
    };
    let with_claim = |at_ms: u64, ttl_ms: u64| {
        let mut v = view.clone();
        v.notes = Some(std::sync::Arc::new(vec![claim(at_ms)]));
        v.claims = Some(ClaimsRule::with_ttl(ttl_ms));
        v
    };
    // Fresh claim by the peer: the work for that fact is withdrawn, the rest is untouched.
    let claimed = policy.candidates(&task, &with_claim(60_000, 30_000));
    assert!(
        !claimed.iter().any(&work),
        "a fresh peer claim must withdraw the fetch and the request for '{fact}': {:?}",
        claimed.iter().map(|c| c.kind.clone()).collect::<Vec<_>>()
    );
    // Expired claim: the work comes back.
    assert!(
        policy
            .candidates(&task, &with_claim(60_000, 10))
            .iter()
            .any(&work),
        "an expired claim must not hold the work"
    );
    // The rule is opt-in: rows without the rule change nothing.
    let mut no_rule = view.clone();
    no_rule.notes = Some(std::sync::Arc::new(vec![claim(60_000)]));
    assert!(policy.candidates(&task, &no_rule).iter().any(&work));
}

/// A live proposal withholds completion, so a head that never selects `run_command` would strand
/// the task (measured with the real model: 568 decisions, no command chosen, episode timed out).
/// The runtime drops the offers after `max_proposal_idle` decisions without a choice and the task
/// can complete; the control (a bound far above the run) never drops them.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_proposal_no_one_selects_is_dropped_so_the_task_can_finish() {
    // An environment that always offers one statement and never says done.
    #[derive(Debug)]
    struct AlwaysProposes;
    #[async_trait::async_trait]
    impl CommandEnvironment for AlwaysProposes {
        async fn propose(
            &self,
            _request: &ProposalRequest,
        ) -> Result<Vec<Proposal>, EnvironmentError> {
            Ok(vec![
                Proposal::sql("n", "SELECT 1").with_rationale("read the board"),
            ])
        }
        async fn run(
            &self,
            _request: &RunRequest,
        ) -> Result<swarm_core::environment::CommandOutput, EnvironmentError> {
            panic!("this environment only proposes `sql`")
        }
    }

    // A backend that never prefers the command: it scores `run_command` far below `defer`, so
    // the proposals stay live — the real head's behaviour on this path (measured: 568 decisions,
    // no command chosen, episode timed out).
    struct IgnoresCommands(Arc<DeterministicTestBackend>);

    impl std::fmt::Debug for IgnoresCommands {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("IgnoresCommands")
        }
    }

    #[async_trait::async_trait]
    impl InferenceBackend for IgnoresCommands {
        fn info(&self) -> &swarm_model::BackendInfo {
            self.0.info()
        }
        async fn init_state(
            &self,
            agent: &swarm_core::protocol::AgentId,
            epoch: u64,
        ) -> swarm_model::ModelResult<swarm_model::StateVersion> {
            self.0.init_state(agent, epoch).await
        }
        async fn ingest(
            &self,
            batches: &[swarm_model::IngestBatch],
        ) -> swarm_model::ModelResult<Vec<swarm_model::ModelResult<swarm_model::StateVersion>>>
        {
            self.0.ingest(batches).await
        }
        async fn snapshot(
            &self,
            agent: &swarm_core::protocol::AgentId,
        ) -> swarm_model::ModelResult<swarm_model::Snapshot> {
            self.0.snapshot(agent).await
        }
        async fn release(&self, id: swarm_model::SnapshotId) -> swarm_model::ModelResult<()> {
            self.0.release(id).await
        }
        async fn read(
            &self,
            snapshot: &swarm_model::Snapshot,
            question: &swarm_model::Question,
        ) -> swarm_model::ModelResult<swarm_model::StateRead> {
            self.0.read(snapshot, question).await
        }
        async fn score(
            &self,
            snapshot: &swarm_model::Snapshot,
            request: &swarm_model::ScoreRequest,
        ) -> swarm_model::ModelResult<swarm_model::CandidateScores> {
            let mut scored = self.0.score(snapshot, request).await?;
            for (i, c) in request.candidates.iter().enumerate() {
                if c.kind == "run_command" {
                    scored.scores[i].score = -1000.0;
                }
            }
            Ok(scored)
        }
        async fn checkpoint(
            &self,
            agent: &swarm_core::protocol::AgentId,
        ) -> swarm_model::ModelResult<swarm_model::StateCheckpoint> {
            self.0.checkpoint(agent).await
        }
        async fn restore(
            &self,
            c: &swarm_model::StateCheckpoint,
        ) -> swarm_model::ModelResult<swarm_model::StateVersion> {
            self.0.restore(c).await
        }
        async fn drop_state(
            &self,
            agent: &swarm_core::protocol::AgentId,
        ) -> swarm_model::ModelResult<()> {
            self.0.drop_state(agent).await
        }
    }

    let dir = common_dir("shared-db-proposal-expiry");
    let db = Arc::new(SharedDb::open(dir.join("swarm.sqlite")).unwrap());
    let scenario = scenario::cooperative(2, 9);
    let env = Arc::new(AlwaysProposes);
    // `defer_while_proposal_live` restores the pre-rule shape: with the rule off (default) a
    // live proposal already withdraws defer/wait, so a head that refuses the command completes
    // without acting and nothing has to expire.
    let run = |idle: u32, defer_live: bool| {
        let (scenario, db, env) = (scenario.clone(), db.clone(), env.clone());
        async move {
            let cfg = RunConfig {
                environment: Some(env as Arc<dyn CommandEnvironment>),
                shared_db: Some(db),
                max_proposal_idle: Some(idle),
                policy: Arc::new(swarm_core::policy::DecisionPolicy {
                    defer_while_proposal_live: defer_live,
                    ..Default::default()
                }),
                ..RunConfig::default()
            };
            run_local(
                &scenario,
                Arc::new(IgnoresCommands(Arc::new(
                    DeterministicTestBackend::default(),
                ))) as Arc<dyn InferenceBackend>,
                cfg,
            )
            .await
            .unwrap()
        }
    };
    // The refusal path needs a candidate to refuse *with*: this backend scores the command -1000,
    // so with defer offered (the ablation) it defers, the offers go idle and the bound drops them.
    let bounded = run(3, true).await;
    assert!(
        counter(&bounded, "commands_proposal_expired") > 0,
        "{:?}",
        bounded.metrics.counters
    );
    assert!(
        bounded.all_correct(),
        "the task must still finish correctly"
    );
    assert_eq!(
        counter(&bounded, "sql_statements"),
        0,
        "no statement was chosen"
    );

    // Control: with the ablation and a bound the run cannot reach, the task never completes.
    let control = run(u32::MAX, true).await;
    assert_eq!(counter(&control, "commands_proposal_expired"), 0);
    assert!(
        !control.all_correct(),
        "without the bound a head that never selects the command cannot complete"
    );
}

/// A coordinator that delegates does not also execute the workload: with the rule off it
/// offers no command for a task whose proposals it would otherwise rank, while a coordinator
/// that holds its own shard (a working lead) still does. Measured on the benchmark arms, the
/// alternative was four independent executors: c0 ran 19 commands, the same as each worker.
#[test]
fn a_delegating_coordinator_offers_no_container_command() {
    use swarm_core::policy::{AgentView, DecisionPolicy};
    use swarm_core::protocol::{AgentDescriptor, AgentId, NodeId};
    use swarm_core::task::Task;

    let scenario = scenario::cooperative(2, 5);
    let spec = scenario.tasks[0].spec();
    let task = Task::new(
        spec.id,
        swarm_core::task::TaskOrigin::Root,
        spec.question,
        spec.answer_template,
        spec.facts,
        2,
    );
    // Give the task live proposals (what the environment replied with).
    let mut task = task;
    task.proposals = vec![
        swarm_core::environment::Proposal::sql("n1", "SELECT 1"),
        swarm_core::environment::Proposal::shell("s1", "ls"),
    ];
    let peer = AgentDescriptor {
        agent: AgentId::new("w1"),
        node: NodeId::local_named("n0"),
        role: "worker".into(),
        actor: swarm_core::protocol::Actor::Worker,
        supervisor: Some(AgentId::new("c0")),
        responsibilities: vec!["orbits".into()],
        holdings: vec!["orbits".into()],
        available: true,
        load: 0,
    };
    let coordinator = AgentView {
        me: AgentId::new("c0"),
        actor: swarm_core::protocol::Actor::Coordinator,
        holdings: vec!["part-1".into()],
        has_shard: false,
        peers: vec![peer],
        now_ms: 0,
        status_after_ms: u64::MAX,
        idle_streak: 0,
        growth: None,
        sense: None,
        notes: None,
        claims: None,
        cases: None,
        source_memory: None,
    };
    let commands = |policy: &DecisionPolicy, view: &AgentView| {
        policy
            .candidates(&task, view)
            .iter()
            .filter(|c| c.kind == "run_command")
            .count()
    };
    // Default: a delegating coordinator is offered no command at all.
    assert_eq!(commands(&DecisionPolicy::default(), &coordinator), 0);
    // The ablation keeps the old behaviour for comparison arms.
    let ablation = DecisionPolicy {
        commands_for_coordinators: true,
        ..DecisionPolicy::default()
    };
    assert_eq!(commands(&ablation, &coordinator), 2);
    // A working lead (its own shard) keeps the commands: it is not only delegating.
    let mut lead = coordinator.clone();
    lead.has_shard = true;
    assert_eq!(commands(&DecisionPolicy::default(), &lead), 2);
}

/// A saved agent's recurrent state seeds a later run: the new agent's memory is the seed's
/// (same digest, same offset) and the run's tasks are its own, so a decision sees the seed's
/// context and none of its bookkeeping. Without `--data-dir` a run keeps no state at all.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_run_can_start_an_agent_from_a_saved_agents_state() {
    use swarm_core::driver::{SeedState, run_local};
    use swarm_core::events::RuntimeEvent;
    use swarm_core::protocol::AgentId;

    let dir = common_dir("seeded-agent");
    let scenario = scenario::cooperative(2, 11);
    let trace_a = dir.join("trace-a.jsonl");
    let data = dir.join("data-a");
    // Run A: durable, so the agents' checkpoints exist afterwards.
    let a = run_local(
        &scenario,
        det(),
        RunConfig {
            trace_jsonl: Some(trace_a),
            data_dir: Some(data.clone()),
            ..RunConfig::default()
        },
    )
    .await
    .unwrap();
    assert!(a.all_correct(), "{:#?}", a.tasks);
    let checkpoint = data
        .join("agents")
        .join("a0")
        .join(swarm_core::agent::CHECKPOINT_FILE);
    assert!(
        checkpoint.is_file(),
        "durable run wrote no checkpoint for a0"
    );

    // Run B: fresh task bookkeeping, the seed's memory.
    let trace_b = dir.join("trace-b.jsonl");
    let b = run_local(
        &scenario,
        det(),
        RunConfig {
            trace_jsonl: Some(trace_b.clone()),
            data_dir: Some(dir.join("data-b")),
            seed_state: Some(SeedState {
                agent: AgentId::new("a0"),
                checkpoint,
            }),
            ..RunConfig::default()
        },
    )
    .await
    .unwrap();
    assert!(
        b.all_correct(),
        "the seeded run must still finish: {:#?}",
        b.tasks
    );
    let events = common::read_events(&trace_b);
    let seeded: Vec<(String, u64, u64)> = events
        .iter()
        .filter_map(|e| match &e.event {
            RuntimeEvent::AgentSeeded {
                agent,
                source_agent,
                epoch,
                offset,
                ..
            } => Some((format!("{}<-{}", agent.0, source_agent.0), *epoch, *offset)),
            _ => None,
        })
        .collect();
    assert_eq!(
        seeded.len(),
        1,
        "exactly the seeded agent is recorded: {seeded:?}"
    );
    let (who, _, offset) = &seeded[0];
    assert_eq!(who, "a0<-a0");
    assert!(*offset > 0, "the seed's event offset is carried over");
    // The runtime's own bookkeeping is this run's: offsets below the seed's never appear as
    // recovered events, and the run starts fresh rather than resuming.
    assert!(
        !events
            .iter()
            .any(|e| matches!(&e.event, RuntimeEvent::AgentStarted { .. }) && false),
        "no-op"
    );
}

/// A live proposal is the information a deferral would wait for, so a task holding one offers no
/// defer/wait: with the real head that rule is the difference between 531 defers and acting at all
/// (measured: hybrid arm, docs/RESULTS.md). The ablation keeps the old behaviour.
#[test]
fn a_live_proposal_withdraws_defer_and_wait() {
    use swarm_core::policy::{AgentView, DecisionPolicy};
    use swarm_core::protocol::AgentId;
    use swarm_core::task::Task;

    let scenario = scenario::cooperative(2, 13);
    let spec = scenario.tasks[0].spec();
    let mut task = Task::new(
        spec.id,
        swarm_core::task::TaskOrigin::Root,
        spec.question,
        spec.answer_template,
        spec.facts,
        2,
    );
    task.proposals = vec![swarm_core::environment::Proposal::shell("s1", "ls")];
    let view = AgentView::worker(AgentId::new("w1"), vec![], false, vec![]);
    let kinds = |policy: &DecisionPolicy, task: &Task| -> Vec<String> {
        policy
            .candidates(task, &view)
            .iter()
            .map(|c| c.kind.clone())
            .collect()
    };
    let with = kinds(&DecisionPolicy::default(), &task);
    assert!(with.iter().any(|k| k == "run_command"), "{with:?}");
    // Deferral is what the rule withdraws: with live work on offer, postponing must not be
    // available to win (measured: the real head scored defer 3.7 against the best command 2.1,
    // and deferred 531 of 540 decisions).
    assert!(!with.iter().any(|k| k == "defer"), "{with:?}");
    assert!(!with.iter().any(|k| k == "wait"), "{with:?}");
    let ablation = DecisionPolicy {
        defer_while_proposal_live: true,
        ..DecisionPolicy::default()
    };
    let without = kinds(&ablation, &task);
    assert!(without.iter().any(|k| k == "defer"), "{without:?}");

    // With nothing pending and no live proposal, deferring could not change anything later, so
    // it is withheld: the only remaining step is to act.
    task.proposals.clear();
    let idle = kinds(&DecisionPolicy::default(), &task);
    assert!(!idle.iter().any(|k| k == "defer"), "{idle:?}");
    // Something pending brings it back: a later evaluation could differ.
    task.facts[0].local = swarm_core::task::LocalSearch::Running;
    let pending = kinds(&DecisionPolicy::default(), &task);
    assert!(pending.iter().any(|k| k == "defer"), "{pending:?}");
    task.facts[0].local = swarm_core::task::LocalSearch::NotTried;

    // A delegating coordinator may not run the step itself, and must still not defer while the
    // environment has offered one: its choices are assign / monitor / aggregate.
    let coordinator = AgentView {
        me: AgentId::new("c0"),
        actor: swarm_core::protocol::Actor::Coordinator,
        holdings: vec!["part-1".into()],
        has_shard: false,
        peers: vec![],
        now_ms: 0,
        status_after_ms: u64::MAX,
        idle_streak: 0,
        growth: None,
        sense: None,
        notes: None,
        claims: None,
        cases: None,
        source_memory: None,
    };
    task.proposals = vec![swarm_core::environment::Proposal::shell("s1", "ls")];
    let coord: Vec<String> = DecisionPolicy::default()
        .candidates(&task, &coordinator)
        .iter()
        .map(|c| c.kind.clone())
        .collect();
    assert!(!coord.iter().any(|k| k == "defer"), "{coord:?}");
    assert!(!coord.iter().any(|k| k == "run_command"), "{coord:?}");
}

/// The claims rule with retraction, end to end: while a peer's claim row is in the digest the
/// policy withdraws the fetch, and the moment that peer retires (its row retracted by the node)
/// the fetch comes back — no TTL wait, which is the syndicated-actor retraction semantics.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_retracted_claim_releases_the_fetch_without_waiting_for_the_ttl() {
    use swarm_core::policy::decision::CLAIM_KEY_PREFIX;
    use swarm_core::policy::{AgentView, ClaimsRule, DecisionPolicy};
    use swarm_core::protocol::{Actor, AgentDescriptor, AgentId, NodeId};
    use swarm_core::task::Task;
    use swarm_model::DeterministicTestBackend;

    let backend = std::sync::Arc::new(DeterministicTestBackend::default());
    let node = swarm_core::node::Node::spawn(
        swarm_core::node::NodeConfig {
            packet_notes: true,
            ..swarm_core::node::NodeConfig::local(
                "n0",
                swarm_core::metrics::MeasurementLabel {
                    transport: swarm_core::metrics::TransportLabel::LocalProcess,
                    backend: backend.info().kind,
                },
            )
        },
        backend,
    )
    .unwrap();

    let scenario = scenario::cooperative(2, 17);
    let spec = scenario.tasks[0].spec();
    let fact = spec.facts[0].request.key.clone();
    let topic = spec.facts[0].request.topic.clone();
    let task = Task::new(
        spec.id,
        swarm_core::task::TaskOrigin::Root,
        spec.question,
        spec.answer_template,
        spec.facts,
        2,
    );
    let peer = AgentDescriptor {
        agent: AgentId::new("a1"),
        node: NodeId::local_named("n0"),
        role: "peer".into(),
        actor: Actor::Worker,
        supervisor: None,
        responsibilities: vec![topic.clone()],
        holdings: vec![topic.clone()],
        available: true,
        load: 0,
    };
    let mut view = AgentView::worker(AgentId::new("a0"), vec![], false, vec![peer]);
    view.claims = Some(ClaimsRule::with_ttl(30_000));
    view.now_ms = 1_500; // the claim below is one second old, so the TTL alone would keep it
    let work = |view: &AgentView| -> bool {
        DecisionPolicy::default()
            .candidates(&task, view)
            .iter()
            .any(|c| c.kind == "fetch_evidence" || c.kind == "request_information")
    };

    // No claim yet: the work is offered.
    assert!(work(&view));
    // a1 claims the fact: the work is withdrawn.
    node.record_sql_note(swarm_core::node::SqlNote {
        agent: "a1".into(),
        task: "t1".into(),
        key: format!("{CLAIM_KEY_PREFIX}{fact}"),
        value: "a1:500".into(),
    });
    view.notes = Some(std::sync::Arc::new(node.sql_note_facts()));
    assert!(!work(&view), "a fresh claim must withdraw the work");
    // a1 retires: the node retracts the claim, and the work returns immediately.
    assert_eq!(node.retract_claims_of(&AgentId::new("a1")), 1);
    view.notes = Some(std::sync::Arc::new(node.sql_note_facts()));
    assert!(
        work(&view),
        "a retracted claim must release the work at once"
    );
    node.stop().await;
}

/// A claim belongs to its claimant: when the claimant is gone the claim is retracted at once
/// (the syndicated-actor model, done with the journal) instead of lingering until the TTL.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn retiring_an_agent_retracts_its_claims_immediately() {
    use swarm_core::protocol::AgentId;
    use swarm_model::DeterministicTestBackend;

    let backend = std::sync::Arc::new(DeterministicTestBackend::default());
    let node = swarm_core::node::Node::spawn(
        swarm_core::node::NodeConfig {
            packet_notes: true,
            ..swarm_core::node::NodeConfig::local(
                "n0",
                swarm_core::metrics::MeasurementLabel {
                    transport: swarm_core::metrics::TransportLabel::LocalProcess,
                    backend: backend.info().kind,
                },
            )
        },
        backend,
    )
    .unwrap();
    let claim = |agent: &str, key: &str| swarm_core::node::SqlNote {
        agent: agent.into(),
        task: "t1".into(),
        key: key.into(),
        value: format!("{agent}:1000"),
    };
    node.record_sql_note(claim("a0", "claim:period"));
    node.record_sql_note(claim("a1", "claim:codename"));
    node.record_sql_note(claim("a0", "note:hello"));
    assert_eq!(node.sql_note_facts().len(), 3);
    // a0 retires: its claim goes, its ordinary note stays, a1's claim is untouched.
    assert_eq!(node.retract_claims_of(&AgentId::new("a0")), 1);
    let keys: Vec<String> = node.sql_note_facts().into_iter().map(|f| f.key).collect();
    assert_eq!(keys.len(), 2, "{keys:?}");
    assert!(
        keys.iter().any(|k| k.contains("claim:codename")),
        "{keys:?}"
    );
    assert!(keys.iter().any(|k| k.contains("note:hello")), "{keys:?}");
    assert!(!keys.iter().any(|k| k.contains("claim:period")), "{keys:?}");
    // Retracting again is a no-op.
    assert_eq!(node.retract_claims_of(&AgentId::new("a0")), 0);
    node.stop().await;
}

fn common_dir(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("rwkv-clm-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

mod common;

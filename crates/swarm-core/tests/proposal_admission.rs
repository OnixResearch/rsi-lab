//! Proposal admission (issue #13). The runtime offers a task environment's proposal as a
//! `run_command` candidate only when it can execute it exactly as proposed, so no scorer can pick
//! an inadmissible one, and a command's output reaches the task bounded.

mod common;

use std::collections::BTreeSet;
use std::sync::Arc;

use common::read_events;
use swarm_core::driver::{RunConfig, RunSummary, run_local};
use swarm_core::environment::{CommandEnvironment, CommandOutput, Proposal, ScriptedEnvironment};
use swarm_core::events::{DecisionOutcome, RuntimeEvent};
use swarm_core::limits::Limits;
use swarm_core::scenario;
use swarm_core::shared_db::SharedDb;
use swarm_model::{DeterministicTestBackend, InferenceBackend};

fn ok(stdout: String) -> CommandOutput {
    CommandOutput {
        stdout,
        stderr: String::new(),
        exit_code: Some(0),
        timed_out: false,
        truncated: false,
    }
}

/// One round of `proposals` for the first proposal request, nothing after; every proposed
/// command answers with `stdout`, so whichever the scorer runs, the task goes on.
fn environment(proposals: Vec<Proposal>, stdout: String) -> Arc<ScriptedEnvironment> {
    let outputs = proposals
        .iter()
        .filter(|p| !p.is_sql())
        .map(|p| (p.command.clone(), ok(stdout.clone())))
        .collect();
    Arc::new(ScriptedEnvironment::new(
        vec![proposals, Vec::new()],
        outputs,
    ))
}

async fn run(
    env: Arc<ScriptedEnvironment>,
    limits: Limits,
    shared_db: Option<Arc<SharedDb>>,
    name: &str,
) -> (RunSummary, common::TmpPath) {
    let trace = common::tmp(name);
    let cfg = RunConfig {
        trace_jsonl: Some(trace.clone()),
        environment: Some(env as Arc<dyn CommandEnvironment>),
        shared_db,
        limits,
        ..RunConfig::default()
    };
    let backend: Arc<dyn InferenceBackend> = Arc::new(DeterministicTestBackend::default());
    let summary = run_local(&scenario::cooperative(2, 7), backend, cfg)
        .await
        .unwrap();
    (summary, trace)
}

/// The proposals the runtime kept, per `CommandProposed` event that kept any.
fn kept(trace: &common::TmpPath) -> Vec<Vec<(String, String)>> {
    read_events(trace)
        .into_iter()
        .filter_map(|e| match e.event {
            RuntimeEvent::CommandProposed { proposals, .. } if !proposals.is_empty() => Some(
                proposals
                    .into_iter()
                    .map(|p| (p.id.clone(), p.text().to_owned()))
                    .collect(),
            ),
            _ => None,
        })
        .collect()
}

/// Every proposal id any decision offered as a `run_command` candidate.
fn offered(trace: &common::TmpPath) -> BTreeSet<String> {
    read_events(trace)
        .into_iter()
        .flat_map(|e| match e.event {
            RuntimeEvent::Decision { candidates, .. } => candidates
                .into_iter()
                .filter(|c| c.kind == "run_command")
                .filter_map(|c| c.args.get("proposal").cloned())
                .collect::<Vec<_>>(),
            _ => Vec::new(),
        })
        .collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn only_admissible_proposals_become_candidates() {
    let both = Proposal {
        sql: Some("SELECT 1".into()),
        ..Proposal::shell("both", "echo both")
    };
    let proposals = vec![
        Proposal::shell("ok-1", "ls /workspace"),
        Proposal::sql("sql-1", "SELECT 1"),
        Proposal::shell("ok-1", "cat /workspace/hello.txt"), // duplicate id
        Proposal::shell("bad id", "echo spaced"),            // id outside the documented format
        Proposal::shell("x".repeat(65), "echo long-id"),     // id longer than 64
        Proposal::shell("", "echo no-id"),                   // empty id
        Proposal::shell("big", "x".repeat(2 * 1024 + 1)),    // longer than max_command_bytes
        Proposal::shell("blank", "   "),                     // nothing to run
        both,                                                // a command and a statement at once
    ];
    let db_path = common::tmp("admission-filters.sqlite");
    let db = Arc::new(SharedDb::open(&*db_path).unwrap());
    let (summary, trace) = run(
        environment(proposals, "hello.txt\n".into()),
        Limits::default(),
        Some(db),
        "admission-filters",
    )
    .await;
    assert_eq!(
        kept(&trace),
        vec![vec![
            ("ok-1".to_owned(), "ls /workspace".to_owned()),
            ("sql-1".to_owned(), "SELECT 1".to_owned()),
        ]]
    );
    let offers = offered(&trace);
    assert!(
        offers.iter().all(|id| id == "ok-1" || id == "sql-1"),
        "only admissible proposals are ever offered: {offers:?}"
    );
    assert_eq!(
        summary.metrics.counters.get("commands_proposed").copied(),
        Some(1)
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn at_most_max_proposals_are_kept_in_the_order_given() {
    let proposals = vec![
        Proposal::shell("first", "ls /workspace"),
        Proposal::shell("second", "ls /tmp"),
        Proposal::shell("third", "ls /etc"),
    ];
    let limits = Limits {
        max_proposals: 2,
        ..Limits::default()
    };
    let (_, trace) = run(
        environment(proposals, String::new()),
        limits,
        None,
        "admission-max",
    )
    .await;
    assert_eq!(
        kept(&trace),
        vec![vec![
            ("first".to_owned(), "ls /workspace".to_owned()),
            ("second".to_owned(), "ls /tmp".to_owned()),
        ]]
    );
    assert!(!offered(&trace).contains("third"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_long_command_output_reaches_the_task_cut_to_the_limit_and_marked_truncated() {
    let limit = Limits::default().max_command_output_bytes;
    let env = environment(
        vec![Proposal::shell("p1", "ls /workspace")],
        "x".repeat(limit + 904),
    );
    let (summary, trace) = run(env.clone(), Limits::default(), None, "admission-output").await;
    let ran: Vec<(bool, u64)> = read_events(&trace)
        .into_iter()
        .filter_map(|e| match e.event {
            RuntimeEvent::CommandRan {
                truncated,
                stdout_bytes,
                ..
            } => Some((truncated, stdout_bytes)),
            _ => None,
        })
        .collect();
    assert_eq!(
        ran,
        vec![(true, limit as u64)],
        "{:?}",
        summary.metrics.counters
    );
    // The environment's next request carries the bounded output, marked truncated.
    let requests = env.requests.lock().clone();
    let observed: Vec<_> = requests
        .iter()
        .flat_map(|r| r.observations.iter())
        .collect();
    assert_eq!(observed.len(), 1);
    assert_eq!(observed[0].stdout.len(), limit);
    assert!(observed[0].truncated);
    let committed = read_events(&trace).into_iter().any(|e| {
        matches!(
            e.event,
            RuntimeEvent::Decision {
                outcome: DecisionOutcome::Committed,
                ..
            }
        )
    });
    assert!(committed);
}

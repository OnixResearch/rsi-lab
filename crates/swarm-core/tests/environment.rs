//! The task environment: the runtime asks an external process for candidate shell commands,
//! ranks them like any other action, runs the chosen one, and reasons over its output.
//!
//! The control (same scenario, no environment configured) is in the same file: it must never
//! see a `run_command` candidate, never run anything, and still answer correctly. So a change
//! that lets a command candidate appear or execute without an environment fails here.

mod common;

use std::sync::Arc;

use common::read_events;
use swarm_core::driver::{RunConfig, RunSummary, run_local};
use swarm_core::environment::{
    CommandOutput, Observation, Proposal, ProposalRequest, ScriptedEnvironment,
};
use swarm_core::events::RuntimeEvent;
use swarm_core::scenario::{self, Scenario};
use swarm_model::DeterministicTestBackend;
use swarm_model::InferenceBackend;

fn det() -> Arc<dyn InferenceBackend> {
    Arc::new(DeterministicTestBackend::default())
}

fn counter(r: &RunSummary, name: &str) -> u64 {
    r.metrics.counters.get(name).copied().unwrap_or(0)
}

/// One command, then the environment offers nothing more: the task goes on to its answer.
fn one_step_environment() -> Arc<ScriptedEnvironment> {
    Arc::new(ScriptedEnvironment::new(
        vec![
            vec![
                Proposal::shell("p1", "ls /workspace")
                    .with_rationale("see what the task workspace holds"),
            ],
            Vec::new(),
        ],
        vec![(
            "ls /workspace".into(),
            CommandOutput {
                stdout: "hello.txt\n".into(),
                stderr: String::new(),
                exit_code: Some(0),
                timed_out: false,
                truncated: false,
            },
        )],
    ))
}

async fn run(s: &Scenario, cfg: RunConfig) -> RunSummary {
    run_local(s, det(), cfg).await.unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_environment_proposes_a_command_the_swarm_runs_it_and_reads_its_output() {
    let scenario = scenario::cooperative(2, 7);
    let env = one_step_environment();
    let trace = common::tmp("environment-trace");
    let cfg = RunConfig {
        trace_jsonl: Some(trace.clone()),
        environment: Some(env.clone() as Arc<dyn swarm_core::environment::CommandEnvironment>),
        ..RunConfig::default()
    };
    let summary = run(&scenario, cfg).await;

    // The command ran exactly once, through a committed decision.
    assert_eq!(
        counter(&summary, "decided.run_command"),
        1,
        "{:?}",
        summary.metrics.counters
    );
    assert_eq!(counter(&summary, "commands_ran"), 1);
    assert_eq!(counter(&summary, "commands_failed"), 0);
    assert_eq!(counter(&summary, "commands_proposed"), 1);

    // Every root task asked once (two roots in this scenario); the one that ran the command
    // asked again with the observation. The swarm's own peer-serving subtasks never ask.
    let requests: Vec<ProposalRequest> = env.requests.lock().clone();
    let with_observations: Vec<&ProposalRequest> = requests
        .iter()
        .filter(|r| !r.observations.is_empty())
        .collect();
    assert_eq!(requests.len(), 3, "{requests:?}");
    assert_eq!(with_observations.len(), 1, "{requests:?}");
    let observed: &Observation = &with_observations[0].observations[0];
    assert_eq!(observed.command, "ls /workspace");
    assert_eq!(observed.step, 1);
    assert_eq!(observed.stdout, "hello.txt\n");
    assert_eq!(observed.exit_code, Some(0));

    // The trace carries the candidate (with the exact command), the choice and the run.
    let events = read_events(&trace);
    let decided = events
        .iter()
        .find_map(|e| match &e.event {
            RuntimeEvent::Decision {
                candidates,
                chosen,
                outcome: swarm_core::events::DecisionOutcome::Committed,
                ..
            } if candidates
                .get(*chosen)
                .is_some_and(|c| c.kind == "run_command") =>
            {
                Some((candidates.clone(), *chosen))
            }
            _ => None,
        })
        .expect("one committed run_command decision");
    let (candidates, chosen) = decided;
    assert_eq!(
        candidates[chosen].args.get("command"),
        Some(&"ls /workspace".to_owned())
    );
    assert_eq!(
        candidates[chosen].args.get("proposal"),
        Some(&"p1".to_owned())
    );
    let ran = events
        .iter()
        .find_map(|e| match &e.event {
            RuntimeEvent::CommandRan {
                step,
                command,
                exit_code,
                stdout_bytes,
                ..
            } => Some((*step, command.clone(), *exit_code, *stdout_bytes)),
            _ => None,
        })
        .expect("one CommandRan trace event");
    assert_eq!(ran, (1, "ls /workspace".to_owned(), Some(0), 10));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn without_an_environment_no_command_candidate_exists_and_the_answer_is_unchanged() {
    let scenario = scenario::cooperative(2, 7);
    let with = one_step_environment();
    let summary = run(
        &scenario,
        RunConfig {
            environment: Some(with.clone() as Arc<dyn swarm_core::environment::CommandEnvironment>),
            ..RunConfig::default()
        },
    )
    .await;
    let with_summary = summary;
    assert_eq!(with.request_count(), 3);
    assert!(with_summary.all_correct(), "{with_summary:?}");

    let trace = common::tmp("no-environment-trace");
    let control = run(
        &scenario,
        RunConfig {
            trace_jsonl: Some(trace.clone()),
            ..RunConfig::default()
        },
    )
    .await;
    assert_eq!(counter(&control, "decided.run_command"), 0);
    assert_eq!(counter(&control, "commands_ran"), 0);
    // Awaiting the environment is pending work: the liveness backstop must not spin on
    // `defer` while the reply (or its timeout) is outstanding, or a step would cost dozens
    // of decisions. One command step may add a few decisions, never a stall loop.
    let with_decisions = counter(&with_summary, "decisions");
    let control_decisions = counter(&control, "decisions");
    assert!(
        with_decisions <= control_decisions + 6,
        "with {with_decisions} vs control {control_decisions}"
    );
    assert!(control.all_correct());
    let events = read_events(&trace);
    assert!(
        !events.iter().any(|e| matches!(
            &e.event,
            RuntimeEvent::Decision { candidates, .. }
                if candidates.iter().any(|c| c.kind == "run_command")
        )),
        "a command candidate was offered without a task environment"
    );
    assert!(
        !events
            .iter()
            .any(|e| matches!(&e.event, RuntimeEvent::CommandProposed { .. }))
    );
    assert!(
        !events
            .iter()
            .any(|e| matches!(&e.event, RuntimeEvent::CommandRan { .. }))
    );
}

/// Always proposes the same command and never says done: the observation *window* fills, but
/// every rerun must still be a fresh step. With a step number taken from the window, the
/// same command after eight observations looked like a replay of the last step, was served
/// from the ledger, and never reached the container again.
#[derive(Debug)]
struct MonotoneEnvironment {
    ran: std::sync::Mutex<Vec<(String, u32)>>,
}

#[async_trait::async_trait]
impl swarm_core::environment::CommandEnvironment for MonotoneEnvironment {
    async fn propose(
        &self,
        _request: &ProposalRequest,
    ) -> Result<Vec<Proposal>, swarm_core::environment::EnvironmentError> {
        Ok(vec![
            Proposal::shell("p1", "make test").with_rationale("run the repository's tests"),
        ])
    }

    async fn run(
        &self,
        request: &swarm_core::environment::RunRequest,
    ) -> Result<CommandOutput, swarm_core::environment::EnvironmentError> {
        self.ran
            .lock()
            .unwrap()
            .push((request.task.clone(), request.step));
        Ok(CommandOutput {
            stdout: "1 passed\n".into(),
            stderr: String::new(),
            exit_code: Some(0),
            timed_out: false,
            truncated: false,
        })
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_rerun_past_the_observation_window_is_a_new_step_not_a_ledger_replay() {
    let scenario = scenario::cooperative(2, 11);
    let env = Arc::new(MonotoneEnvironment {
        ran: std::sync::Mutex::new(Vec::new()),
    });
    let cfg = RunConfig {
        budget: Some(400),
        timeout: Some(std::time::Duration::from_millis(400)),
        environment: Some(env.clone() as Arc<dyn swarm_core::environment::CommandEnvironment>),
        ..RunConfig::default()
    };
    let window = cfg.limits.max_observations;
    let summary = run(&scenario, cfg).await;
    let steps = env.ran.lock().unwrap().clone();
    assert!(
        steps.len() > window + 1,
        "ran {} commands, window {window}: {steps:?}",
        steps.len()
    );
    // Each task's own steps never repeat: a rerun of the same command is a new step.
    let mut per_task: std::collections::BTreeMap<String, Vec<u32>> = Default::default();
    for (task, step) in steps.iter() {
        per_task.entry(task.clone()).or_default().push(*step);
    }
    for (task, mut s) in per_task {
        s.sort_unstable();
        s.dedup();
        let total = steps.iter().filter(|(t, _)| *t == task).count();
        assert_eq!(s.len(), total, "task {task} repeated a step: {steps:?}");
    }
    assert_eq!(counter(&summary, "commands_replayed"), 0);
}

/// A run where the environment never replies must still finish: its slice invariant is that
/// no decision waits on anything of unbounded duration. A silent proposer settles each step
/// as a proposal failure (counted, committed, replay-exact) and the task goes on to its own
/// answer instead of holding decisions for the whole episode.
#[derive(Debug)]
struct SilentEnvironment;

#[async_trait::async_trait]
impl swarm_core::environment::CommandEnvironment for SilentEnvironment {
    async fn propose(
        &self,
        _request: &ProposalRequest,
    ) -> Result<Vec<Proposal>, swarm_core::environment::EnvironmentError> {
        std::future::pending::<()>().await;
        Ok(Vec::new())
    }

    async fn run(
        &self,
        _request: &swarm_core::environment::RunRequest,
    ) -> Result<CommandOutput, swarm_core::environment::EnvironmentError> {
        unreachable!("a silent proposer never proposes a command")
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_silent_environment_settles_the_step_instead_of_holding_the_task() {
    let scenario = scenario::cooperative(2, 13);
    let cfg = RunConfig {
        timeout: Some(std::time::Duration::from_secs(20)),
        environment: Some(
            Arc::new(SilentEnvironment) as Arc<dyn swarm_core::environment::CommandEnvironment>
        ),
        environment_timeout: Some(std::time::Duration::from_millis(50)),
        ..RunConfig::default()
    };
    let summary = run(&scenario, cfg).await;
    assert!(
        summary.all_correct(),
        "the task must still answer: {summary:?}"
    );
    assert!(
        counter(&summary, "commands_proposal_failures") >= 2,
        "{:?}",
        summary.metrics.counters
    );
    // Bounded decisions: a hang would show up as a decision storm or as never finishing.
    assert!(
        counter(&summary, "decisions") < 200,
        "{:?}",
        summary.metrics.counters
    );
}

/// One proposal is in flight per task: the next request carries the previous observation and
/// never overlaps the previous request (a slice dispatches at most one request and waits for
/// at most one reply).
#[derive(Debug)]
struct PacedEnvironment {
    // Per task: tasks differ freely (parallel across tasks), one task never overlaps itself.
    in_flight: std::sync::Mutex<std::collections::BTreeSet<String>>,
    overlapped: std::sync::atomic::AtomicUsize,
    requests: std::sync::Mutex<Vec<(String, usize)>>,
}

#[async_trait::async_trait]
impl swarm_core::environment::CommandEnvironment for PacedEnvironment {
    async fn propose(
        &self,
        request: &ProposalRequest,
    ) -> Result<Vec<Proposal>, swarm_core::environment::EnvironmentError> {
        use std::sync::atomic::Ordering;
        if !self.in_flight.lock().unwrap().insert(request.task.clone()) {
            self.overlapped.fetch_add(1, Ordering::SeqCst);
        }
        self.requests
            .lock()
            .unwrap()
            .push((request.task.clone(), request.observations.len()));
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        self.in_flight.lock().unwrap().remove(&request.task);
        Ok(Vec::new())
    }

    async fn run(
        &self,
        _request: &swarm_core::environment::RunRequest,
    ) -> Result<CommandOutput, swarm_core::environment::EnvironmentError> {
        unreachable!()
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn at_most_one_proposal_is_in_flight_per_task() {
    use std::sync::atomic::Ordering;
    let scenario = scenario::cooperative(3, 17);
    let env = Arc::new(PacedEnvironment {
        in_flight: std::sync::Mutex::new(std::collections::BTreeSet::new()),
        overlapped: std::sync::atomic::AtomicUsize::new(0),
        requests: std::sync::Mutex::new(Vec::new()),
    });
    let cfg = RunConfig {
        environment: Some(env.clone() as Arc<dyn swarm_core::environment::CommandEnvironment>),
        ..RunConfig::default()
    };
    let summary = run(&scenario, cfg).await;
    assert_eq!(
        env.overlapped.load(Ordering::SeqCst),
        0,
        "two requests overlapped for one task"
    );
    let requests = env.requests.lock().unwrap().clone();
    let tasks: std::collections::BTreeSet<&String> = requests.iter().map(|(t, _)| t).collect();
    assert_eq!(
        requests.len(),
        tasks.len(),
        "a task asked twice: {requests:?}"
    );
    assert!(requests.iter().all(|(_, seen)| *seen == 0), "{requests:?}");
    assert!(
        summary.all_correct(),
        "an empty proposal list is the environment's end of the task"
    );
}

//! Issue #112: a command step whose tool *fails* (the environment cannot run it) must not
//! wedge its root task. `run_command` leaves the task awaiting the environment; the failed
//! output used to fall into the "unexpected tool output" arm, so nobody asked the
//! environment again, the liveness backstop skipped the awaiting task, the root could not
//! complete, and every decision could only defer until the run's timeout.

mod common;

use std::sync::Arc;
use std::time::{Duration, Instant};

use swarm_core::driver::{RunConfig, RunSummary, run_local};
use swarm_core::environment::{
    CommandEnvironment, Observation, Proposal, ProposalRequest, ScriptedEnvironment,
};
use swarm_core::events::RuntimeEvent;
use swarm_core::scenario;
use swarm_model::DeterministicTestBackend;

fn counter(r: &RunSummary, name: &str) -> u64 {
    r.metrics.counters.get(name).copied().unwrap_or(0)
}

/// Offers one command the environment cannot run (it is not scripted, so `run` refuses and
/// the tool returns `ToolOutput::Failed`), then nothing more.
fn failing_step_environment() -> Arc<ScriptedEnvironment> {
    Arc::new(ScriptedEnvironment::new(
        vec![
            vec![Proposal::shell("p1", "cat /missing").with_rationale("read the task input")],
            Vec::new(),
        ],
        Vec::new(),
    ))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_failed_command_with_no_output_settles_the_step_instead_of_wedging_the_task() {
    let scenario = scenario::cooperative(2, 7);
    let env = failing_step_environment();
    let trace = common::tmp("tool-failure-trace");
    let timeout = Duration::from_secs(20);
    let cfg = RunConfig {
        trace_jsonl: Some(trace.clone()),
        timeout: Some(timeout),
        environment: Some(env.clone() as Arc<dyn CommandEnvironment>),
        ..RunConfig::default()
    };
    let started = Instant::now();
    let summary = run_local(
        &scenario,
        Arc::new(DeterministicTestBackend::default()),
        cfg,
    )
    .await
    .unwrap();
    let elapsed = started.elapsed();

    // The command was chosen and failed in the environment; it never ran.
    assert_eq!(
        counter(&summary, "decided.run_command"),
        1,
        "{:?}",
        summary.metrics.counters
    );
    assert_eq!(counter(&summary, "commands_failed"), 1);
    assert_eq!(counter(&summary, "commands_ran"), 0);

    // The failure settled the step: the environment was asked again, and that request
    // carried the failed step as an observation (step 1, the error on stderr, no exit code).
    let requests: Vec<ProposalRequest> = env.requests.lock().clone();
    let with_observations: Vec<&ProposalRequest> = requests
        .iter()
        .filter(|r| !r.observations.is_empty())
        .collect();
    assert_eq!(with_observations.len(), 1, "{requests:?}");
    let observed: &Observation = &with_observations[0].observations[0];
    assert_eq!(observed.command, "cat /missing");
    assert_eq!(observed.step, 1);
    assert_eq!(observed.exit_code, None);
    assert!(observed.stdout.is_empty());
    assert!(
        observed.stderr.contains("did not run") && observed.stderr.contains("not scripted"),
        "{observed:?}"
    );

    // And the task went on to its answer instead of deferring until the timeout.
    assert!(
        summary.all_correct(),
        "a failed step must not wedge the task: {summary:?}"
    );
    assert!(
        elapsed < timeout,
        "the run only ended at its timeout ({elapsed:?})"
    );
    assert!(
        counter(&summary, "decisions") < 200,
        "{:?}",
        summary.metrics.counters
    );

    // The trace names the failed tool by its call, not as a search.
    let events = common::read_events(&trace);
    let finished: Vec<&str> = events
        .iter()
        .filter_map(|e| match &e.event {
            RuntimeEvent::ToolFinished { tool, .. } => Some(tool.as_str()),
            _ => None,
        })
        .collect();
    assert!(finished.contains(&"run_command"), "{finished:?}");
    assert!(
        !events
            .iter()
            .any(|e| matches!(&e.event, RuntimeEvent::CommandRan { .. })),
        "a command that did not run must not be traced as run"
    );
}

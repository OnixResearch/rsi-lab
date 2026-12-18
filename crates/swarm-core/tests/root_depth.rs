//! The opt-in root delegation depth (`RunConfig::root_depth_budget`, issue #17): the default keeps
//! delegation, depth 0 removes it, and a depth above the protocol's root depth is refused
//! (deterministic-test backend, local process).

mod common;

use std::time::Duration;

use common::{read_events, tmp};
use swarm_core::driver::{RunConfig, run_local};
use swarm_core::events::RuntimeEvent;
use swarm_core::scenario;
use swarm_model::DeterministicTestBackend;

async fn delegated_tasks(root_depth_budget: u8, name: &str) -> usize {
    let s = scenario::cooperative_with(3, 7, false);
    let trace = tmp(name);
    run_local(
        &s,
        std::sync::Arc::new(DeterministicTestBackend::default()),
        RunConfig {
            timeout: Some(Duration::from_secs(8)),
            trace_jsonl: Some(trace.to_path_buf()),
            root_depth_budget,
            ..RunConfig::default()
        },
    )
    .await
    .unwrap();
    read_events(&trace)
        .iter()
        .filter(|e| {
            matches!(&e.event, RuntimeEvent::TaskAssigned { origin, .. } if origin == "delegated")
        })
        .count()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn root_depth_zero_removes_delegation_and_the_default_keeps_it() {
    let default = delegated_tasks(
        swarm_core::agent::ROOT_DEPTH_BUDGET,
        "root-depth-default.jsonl",
    )
    .await;
    assert!(
        default > 0,
        "the cooperative scenario delegates at the default depth"
    );
    assert_eq!(delegated_tasks(0, "root-depth-zero.jsonl").await, 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_root_depth_above_the_protocols_is_refused() {
    let s = scenario::cooperative_with(3, 7, false);
    let r = run_local(
        &s,
        std::sync::Arc::new(DeterministicTestBackend::default()),
        RunConfig {
            timeout: Some(Duration::from_secs(8)),
            root_depth_budget: swarm_core::agent::ROOT_DEPTH_BUDGET + 1,
            ..RunConfig::default()
        },
    )
    .await;
    assert!(
        r.is_err(),
        "a root depth the protocol would refuse must not start"
    );
}

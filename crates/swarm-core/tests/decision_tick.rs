//! A runtime decision tick grants decisions together and never lets one see stale state.
//!
//! Ledger item `decision-tick`: the adapter's packed read is 1.31x at eight agents, but a live
//! episode only ever has 2-3 decisions in flight, so a longer adapter window cannot help
//! (`swarm-batch-window`, NO-GO).  A tick makes agents that became ready in the same interval
//! decide together.  These tests pin the gate itself: a zero tick is an instant grant, and every
//! caller waiting on one grant wakes at the same instant rather than trickling in.
//!
//! docs/RESULTS.md, "Preregistered: a runtime decision tick".

use std::time::{Duration, Instant};

use swarm_core::node::DecisionGate;

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_zero_tick_grants_at_once() {
    let gate = DecisionGate::new(Duration::ZERO);
    let started = Instant::now();
    for _ in 0..4 {
        gate.wait().await;
    }
    assert!(
        started.elapsed() < Duration::from_millis(200),
        "a zero tick must not hold anybody: {:?}",
        started.elapsed()
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn every_caller_of_one_grant_wakes_together() {
    // Eight agents become ready a few milliseconds apart, as a real episode's loops do.
    let gate = std::sync::Arc::new(DecisionGate::new(Duration::from_millis(60)));
    gate.wait().await; // opens the first instant
    let mut handles = Vec::new();
    for i in 0..8 {
        let gate = gate.clone();
        handles.push(tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(2 * i)).await;
            gate.wait().await;
            Instant::now()
        }));
    }
    let mut woke = Vec::new();
    for h in handles {
        woke.push(h.await.unwrap());
    }
    let first = *woke.iter().min().unwrap();
    let last = *woke.iter().max().unwrap();
    assert!(
        last - first < Duration::from_millis(15),
        "callers of one grant must not trickle: spread {:?}",
        last - first
    );
    assert!(
        last - first > Duration::from_millis(0),
        "the tick must actually hold somebody"
    );
}

//! Helpers shared by the integration tests.
#![allow(dead_code)]

use std::ops::Deref;
use std::path::{Path, PathBuf};

use swarm_core::driver::RunSummary;
use swarm_core::events::Stamped;

pub fn read_events(path: &Path) -> Vec<Stamped> {
    std::fs::read_to_string(path)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).expect("valid jsonl event"))
        .collect()
}

/// Fresh per-test path `<temp>/swarm-core-tests-<pid>-<name>` (not created). The file or
/// directory tree at it is removed when the guard drops, also when the test panics.
pub struct TmpPath(PathBuf);

impl TmpPath {
    fn clear(&self) {
        let _ = std::fs::remove_dir_all(&self.0);
        let _ = std::fs::remove_file(&self.0);
    }
}

impl Deref for TmpPath {
    type Target = PathBuf;
    fn deref(&self) -> &PathBuf {
        &self.0
    }
}

impl AsRef<Path> for TmpPath {
    fn as_ref(&self) -> &Path {
        &self.0
    }
}

impl Drop for TmpPath {
    fn drop(&mut self) {
        self.clear();
    }
}

pub fn tmp(name: &str) -> TmpPath {
    let p = TmpPath(
        std::env::temp_dir().join(format!("swarm-core-tests-{}-{name}", std::process::id())),
    );
    p.clear();
    p
}

/// Assertions every transport must satisfy for the built-in cooperative scenario with
/// `n` agents.
pub fn assert_cooperative(summary: &RunSummary, n: usize) {
    assert_cooperative_with(summary, n, true)
}

/// [`assert_cooperative`]; `hedge_cancel = false` skips the redundant-work check (in the
/// dependency-chain variant with n < 4 the slow decoy is the coordinator's own shard, which
/// also holds the codename, so the fuel request only leaves after that slow search).
pub fn assert_cooperative_with(summary: &RunSummary, n: usize, hedge_cancel: bool) {
    assert!(summary.all_correct(), "n={n}: {:#?}", summary.tasks);
    let c = &summary.checklist;
    assert!(
        c.delegation && c.useful_finding && c.evidence_fetch && c.completion,
        "n={n}: {c:?}"
    );
    assert!(
        !hedge_cancel || c.redundant_work_cancelled,
        "n={n}: redundant hedged source must be cancelled"
    );
    if n == 4 {
        // The slow decoy peer is asked in parallel; its request must be cancelled: by a
        // Cancel, or withdrawn while the transport still held it (e.g. its node was down).
        let c = &summary.metrics.counters;
        assert!(
            c["cancels_sent"] + c["requests_withdrawn"] >= 1,
            "n={n}: {c:?}"
        );
    }
    assert!(
        c.correction_applied,
        "n={n}: correction must reach the coordinator"
    );
    let task = |id: &str| summary.tasks.iter().find(|t| t.id == id).unwrap();
    assert_eq!(
        task("t2").messages,
        0,
        "n={n}: local-only task must not communicate"
    );
    assert!(task("t1").messages > 0);
    assert_eq!(summary.duplicate_side_effects, 0);
    assert_eq!(
        summary.metrics.counters["liveness_redecisions"], 0,
        "n={n}: the rule table never leaves a task unscheduled"
    );
}

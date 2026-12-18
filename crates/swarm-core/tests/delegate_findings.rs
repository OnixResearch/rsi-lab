//! Workers that finish before delivering or fetching the evidence they hold
//! (deterministic-test backend, local process).

mod common;

use std::sync::Arc;
use std::time::Duration;

use common::{read_events, tmp};
use swarm_core::driver::{RunConfig, run_local};
use swarm_core::events::{DecisionOutcome, RuntimeEvent};
use swarm_core::protocol::TaskId;
use swarm_core::scenario;
use swarm_model::async_trait;
use swarm_model::*;

/// Adversarial scorer: in the decisions `when` selects by their packet, the `prefer`
/// kinds get fixed top scores when offered; the deterministic-test rule table scores
/// everything else.
struct Adversary {
    inner: DeterministicTestBackend,
    when: fn(&DecisionPacket) -> bool,
    prefer: &'static [(&'static str, f32)],
}

impl Adversary {
    fn new(when: fn(&DecisionPacket) -> bool, prefer: &'static [(&'static str, f32)]) -> Arc<Self> {
        Arc::new(Self {
            inner: DeterministicTestBackend::default(),
            when,
            prefer,
        })
    }
}

fn packet_value<'a>(p: &'a DecisionPacket, key: &str) -> Option<&'a str> {
    p.facts
        .iter()
        .find(|f| f.key == key)
        .map(|f| f.value.as_str())
}

/// A worker serving a delegated subtask (ranks `complete` over `share_finding`, the
/// learned bundle's choice on TRAIN 503/504/506).
fn delegated(p: &DecisionPacket) -> bool {
    packet_value(p, catalog::PACKET_TASK_ORIGIN) == Some("delegated")
}

/// A root worker holding a `known_unfetched` fact (waits out pending work instead of
/// fetching, then ranks `complete` first: the learned bundle's choices on TRAIN 505, M2).
fn root_with_unfetched_evidence(p: &DecisionPacket) -> bool {
    packet_value(p, catalog::PACKET_TASK_ORIGIN) == Some("root")
        && p.facts
            .iter()
            .any(|f| f.key.starts_with(catalog::PACKET_FACT_PREFIX) && f.value == "known_unfetched")
}

#[async_trait]
impl InferenceBackend for Adversary {
    fn info(&self) -> &BackendInfo {
        self.inner.info()
    }
    async fn init_state(&self, a: &AgentId, e: u64) -> ModelResult<StateVersion> {
        self.inner.init_state(a, e).await
    }
    async fn ingest(&self, b: &[IngestBatch]) -> ModelResult<Vec<ModelResult<StateVersion>>> {
        self.inner.ingest(b).await
    }
    async fn snapshot(&self, a: &AgentId) -> ModelResult<Snapshot> {
        self.inner.snapshot(a).await
    }
    async fn release(&self, s: SnapshotId) -> ModelResult<()> {
        self.inner.release(s).await
    }
    async fn read(&self, s: &Snapshot, q: &Question) -> ModelResult<StateRead> {
        self.inner.read(s, q).await
    }
    async fn score(&self, s: &Snapshot, r: &ScoreRequest) -> ModelResult<CandidateScores> {
        let mut scores = self.inner.score(s, r).await?;
        if (self.when)(&r.packet) {
            for score in &mut scores.scores {
                let kind = r.candidates[score.index].kind.as_str();
                if let Some((_, top)) = self.prefer.iter().find(|(k, _)| *k == kind) {
                    score.score = *top;
                }
            }
            let probabilities = softmax(&scores.scores.iter().map(|s| s.score).collect::<Vec<_>>());
            for (score, probability) in scores.scores.iter_mut().zip(probabilities) {
                score.softmax_over_candidates = probability;
            }
        }
        Ok(scores)
    }
    async fn checkpoint(&self, a: &AgentId) -> ModelResult<StateCheckpoint> {
        self.inner.checkpoint(a).await
    }
    async fn restore(&self, c: &StateCheckpoint) -> ModelResult<StateVersion> {
        self.inner.restore(c).await
    }
    async fn drop_state(&self, a: &AgentId) -> ModelResult<()> {
        self.inner.drop_state(a).await
    }
}

/// A delegated subtask closed by `complete` (not `share_finding`/`aggregate`) still
/// delivers its verified evidence: the delegator's root task gets the remote fact and
/// answers correctly instead of rendering `[missing: orbit_altitude]`.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn delegated_complete_delivers_unshared_findings() {
    let mut wrong = Vec::new();
    for dependent in [false, true] {
        let s = scenario::cooperative_with(3, 7, dependent);
        let trace = tmp(&format!("complete-before-share-{dependent}.jsonl"));
        let r = run_local(
            &s,
            Adversary::new(delegated, &[(catalog::COMPLETE, 100.0)]),
            RunConfig {
                timeout: Some(Duration::from_secs(8)),
                trace_jsonl: Some(trace.to_path_buf()),
                ..RunConfig::default()
            },
        )
        .await
        .unwrap();
        let evs = read_events(&trace);
        // The adversarial path ran: a delegated subtask committed `complete` and never
        // committed `share_finding`.
        let delegated: Vec<&TaskId> = evs
            .iter()
            .filter_map(|e| match &e.event {
                RuntimeEvent::TaskAssigned { task, origin, .. } if origin == "delegated" => {
                    Some(task)
                }
                _ => None,
            })
            .collect();
        assert!(
            !delegated.is_empty(),
            "dependent={dependent}: no delegation"
        );
        let delegated_kinds: Vec<&str> = evs
            .iter()
            .filter_map(|e| match &e.event {
                RuntimeEvent::Decision {
                    task,
                    candidates,
                    chosen,
                    outcome: DecisionOutcome::Committed,
                    ..
                } if delegated.contains(&task) => Some(candidates[*chosen].kind.as_str()),
                _ => None,
            })
            .collect();
        assert!(
            delegated_kinds.contains(&catalog::COMPLETE)
                && !delegated_kinds.contains(&catalog::SHARE_FINDING),
            "dependent={dependent}: {delegated_kinds:?}"
        );
        if !r.all_correct() {
            wrong.push((dependent, r.tasks));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// A root worker never finishes while it holds a located but unfetched fact: `complete`
/// is not offered then, so even a scorer that ranks it first fetches the evidence and
/// answers correctly instead of rendering `[missing: …]` (M2).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn root_fetches_located_evidence_before_completing() {
    for dependent in [false, true] {
        let s = scenario::cooperative_with(3, 7, dependent);
        let trace = tmp(&format!("complete-before-fetch-{dependent}.jsonl"));
        let r = run_local(
            &s,
            Adversary::new(
                root_with_unfetched_evidence,
                &[(catalog::COMPLETE, 100.0), (catalog::WAIT, 50.0)],
            ),
            RunConfig {
                timeout: Some(Duration::from_secs(8)),
                trace_jsonl: Some(trace.to_path_buf()),
                ..RunConfig::default()
            },
        )
        .await
        .unwrap();
        assert!(r.all_correct(), "dependent={dependent}: {:#?}", r.tasks);
        // Root decisions that saw a `known_unfetched` fact: offered kinds.
        let evs = read_events(&trace);
        let unfetched: Vec<Vec<&str>> = evs
            .iter()
            .filter_map(|e| match &e.event {
                RuntimeEvent::Decision {
                    packet, candidates, ..
                } if root_with_unfetched_evidence(packet) => {
                    Some(candidates.iter().map(|c| c.kind.as_str()).collect())
                }
                _ => None,
            })
            .collect();
        // The guarded state occurred: nothing pending (no `wait`), so only the guard kept
        // `complete` out of the candidates.
        assert!(
            unfetched
                .iter()
                .any(|kinds| !kinds.contains(&catalog::WAIT)),
            "dependent={dependent}: no idle root decision with unfetched evidence: {unfetched:?}"
        );
        assert!(
            unfetched
                .iter()
                .all(|kinds| !kinds.contains(&catalog::COMPLETE)),
            "dependent={dependent}: {unfetched:?}"
        );
    }
}

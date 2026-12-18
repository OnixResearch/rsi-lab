//! Cross-language tests: this client against the real Python adapter server running its
//! `deterministic-test` backends (no weights). Opt-in: set `RWKV_CLM_ADAPTER_PYTHON` to the
//! adapter venv's python (e.g. `python/.venv/bin/python`); skipped otherwise.

use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use super::*;
use crate::deterministic::DeterministicTestBackend;

struct Server {
    child: Child,
    dir: PathBuf,
    socket: PathBuf,
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn start(tag: &str, extra: &[&str]) -> Option<Server> {
    let python = std::env::var_os("RWKV_CLM_ADAPTER_PYTHON")?;
    let dir = std::env::temp_dir().join(format!("rwkvclm-{}-{tag}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let socket = dir.join("a.sock");
    let child = Command::new(python)
        .args(["-m", "rwkv_clm_adapter.server", "--socket"])
        .arg(&socket)
        .args([
            "--memory",
            "deterministic-test",
            "--reference",
            "deterministic-test",
            "--log-level",
            "WARNING",
        ])
        .args(extra)
        .stdout(Stdio::null())
        .spawn()
        .unwrap_or_else(|e| {
            let _ = std::fs::remove_dir_all(&dir);
            panic!("spawn adapter: {e}")
        });
    // Guard first: a start timeout still kills the child and removes the dir.
    let server = Server { child, dir, socket };
    let t0 = Instant::now();
    while !server.socket.exists() {
        assert!(
            t0.elapsed() < Duration::from_secs(60),
            "adapter did not start"
        );
        std::thread::sleep(Duration::from_millis(50));
    }
    Some(server)
}

fn ev(offset: u64, text: &str) -> IngestEvent {
    IngestEvent {
        offset,
        kind: "msg.finding".into(),
        text: text.into(),
        latent: None,
    }
}

fn packet() -> DecisionPacket {
    DecisionPacket {
        question: "Where is the red key?".into(),
        facts: vec![
            PacketFact {
                key: "task.ready".into(),
                value: "false".into(),
            },
            PacketFact {
                key: "fact.key".into(),
                value: "known_unfetched".into(),
            },
        ],
        evidence: vec![EvidenceSnippet {
            reference: "blake3:ab#0..20".into(),
            text: "the red key is under the mat".into(),
        }],
    }
}

fn candidates() -> Vec<CandidateAction> {
    vec![
        CandidateAction::new("fetch_evidence", "Fetch the red key evidence").arg("fact", "key"),
        CandidateAction::new("wait", "Wait for a new event about this task."),
        CandidateAction::new("request_information", "Ask peers where the key is")
            .arg("fact", "key"),
    ]
}

#[tokio::test]
async fn reference_path_full_contract_against_python_adapter() {
    let Some(srv) = start("ref", &[]) else {
        eprintln!("RWKV_CLM_ADAPTER_PYTHON not set; skipping");
        return;
    };
    let b = AdapterBackend::connect(&AdapterOptions::new(&srv.socket, AdapterPath::Reference))
        .await
        .unwrap();
    // the adapter runs stand-ins, so the label must say so
    assert_eq!(b.info().kind, BackendKind::DeterministicTest);
    assert_eq!(b.memory_kind(), "deterministic-test");
    assert_eq!(b.info().revisions.projection, None);
    assert_eq!(b.info().limits.max_candidates, 64);

    let (a, c) = (AgentId::new("a"), AgentId::new("c"));
    assert_eq!(
        b.init_state(&a, 5).await.unwrap(),
        StateVersion {
            epoch: 5,
            offset: 0
        }
    );
    b.init_state(&c, 5).await.unwrap();
    let res = b
        .ingest(&[
            IngestBatch {
                agent: a.clone(),
                events: vec![ev(0, "alice: key under mat"), ev(1, "bob: moved it")],
            },
            IngestBatch {
                agent: c.clone(),
                events: vec![ev(3, "gap")],
            },
            IngestBatch {
                agent: AgentId::new("ghost"),
                events: vec![ev(0, "x")],
            },
        ])
        .await
        .unwrap();
    assert_eq!(
        res[0],
        Ok(StateVersion {
            epoch: 5,
            offset: 2
        })
    );
    assert_eq!(
        res[1],
        Err(ModelError::OffsetGap {
            agent: c.clone(),
            expected: 0,
            got: 3
        })
    );
    assert_eq!(res[2], Err(ModelError::UnknownAgent(AgentId::new("ghost"))));

    let snap = b.snapshot(&a).await.unwrap();
    assert_eq!(
        snap.version,
        StateVersion {
            epoch: 5,
            offset: 2
        }
    );
    let r1 = b
        .read(
            &snap,
            &Question {
                text: "where?".into(),
            },
        )
        .await
        .unwrap();
    assert_eq!(r1.version, snap.version);
    assert_eq!(r1.features.len(), 64);
    b.ingest(&[IngestBatch {
        agent: a.clone(),
        events: vec![ev(2, "carol: now on the shelf")],
    }])
    .await
    .unwrap();
    let r2 = b
        .read(
            &snap,
            &Question {
                text: "where?".into(),
            },
        )
        .await
        .unwrap();
    assert_eq!(
        r1.features, r2.features,
        "snapshot unaffected by later ingest"
    );

    let req = ScoreRequest {
        packet: packet(),
        candidates: candidates(),
        view: None,
    };
    let s = b.score(&snap, &req).await.unwrap();
    assert_eq!(s.kind, BackendKind::DeterministicTest);
    assert_eq!(s.version, snap.version);
    assert_eq!(s.scores.len(), 3);
    let total: f32 = s.scores.iter().map(|x| x.softmax_over_candidates).sum();
    assert!((total - 1.0).abs() < 1e-5);
    assert!(s.best().is_some());

    let many = ScoreRequest {
        packet: packet(),
        candidates: vec![candidates()[0].clone(); 65],
        view: None,
    };
    assert!(matches!(
        b.score(&snap, &many).await,
        Err(ModelError::LimitExceeded {
            what: "candidates",
            limit: 64,
            actual: 65
        })
    ));

    let ck = b.checkpoint(&a).await.unwrap();
    assert_eq!(
        ck.version,
        StateVersion {
            epoch: 5,
            offset: 3
        }
    );
    assert_eq!(ck.kind, BackendKind::DeterministicTest);
    let mut moved = ck.clone();
    moved.agent = AgentId::new("a2");
    assert_eq!(b.restore(&moved).await.unwrap(), ck.version);
    let s2 = b.snapshot(&AgentId::new("a2")).await.unwrap();
    let s1 = b.snapshot(&a).await.unwrap();
    let q = Question {
        text: "where?".into(),
    };
    assert_eq!(
        b.read(&s1, &q).await.unwrap().features,
        b.read(&s2, &q).await.unwrap().features
    );

    let mut other_rev = ck.clone();
    other_rev.revisions.model.push('x');
    assert!(matches!(
        b.restore(&other_rev).await,
        Err(ModelError::RevisionMismatch { .. })
    ));
    let mut other_kind = ck.clone();
    other_kind.kind = BackendKind::Reference;
    assert!(matches!(
        b.restore(&other_kind).await,
        Err(ModelError::KindMismatch { .. })
    ));
    let mut corrupt = ck.clone();
    *corrupt.state.last_mut().unwrap() ^= 0xff;
    assert!(matches!(
        b.restore(&corrupt).await,
        Err(ModelError::CorruptCheckpoint(_))
    ));
    let mut wrong_version = ck.clone();
    wrong_version.version.offset += 1;
    assert!(matches!(
        b.restore(&wrong_version).await,
        Err(ModelError::CorruptCheckpoint(_))
    ));

    assert!(matches!(
        b.generate(
            &snap,
            &GenerateRequest {
                packet: packet(),
                max_bytes: 64
            }
        )
        .await,
        Err(ModelError::Unsupported("generate"))
    ));
    b.release(snap.id).await.unwrap();
    assert_eq!(
        b.release(snap.id).await,
        Err(ModelError::UnknownSnapshot(snap.id))
    );
    b.drop_state(&a).await.unwrap();
    assert!(matches!(
        b.snapshot(&a).await,
        Err(ModelError::UnknownAgent(_))
    ));
}

#[tokio::test]
async fn concurrent_calls_are_multiplexed_on_one_connection() {
    let Some(srv) = start("mux", &[]) else {
        eprintln!("RWKV_CLM_ADAPTER_PYTHON not set; skipping");
        return;
    };
    let b = std::sync::Arc::new(
        AdapterBackend::connect(&AdapterOptions::new(&srv.socket, AdapterPath::Reference))
            .await
            .unwrap(),
    );
    let mut tasks = vec![];
    for i in 0..32u64 {
        let b = b.clone();
        tasks.push(tokio::spawn(async move {
            let a = AgentId::new(format!("m{i}"));
            b.init_state(&a, i).await.unwrap();
            let v = b
                .ingest(&[IngestBatch {
                    agent: a.clone(),
                    events: vec![ev(0, "hello")],
                }])
                .await
                .unwrap();
            assert_eq!(
                v[0],
                Ok(StateVersion {
                    epoch: i,
                    offset: 1
                })
            );
        }));
    }
    for t in tasks {
        t.await.unwrap();
    }
}

#[tokio::test]
async fn hybrid_is_refused_without_a_trained_projection() {
    let Some(srv) = start("hyb", &[]) else {
        eprintln!("RWKV_CLM_ADAPTER_PYTHON not set; skipping");
        return;
    };
    let r = AdapterBackend::connect(&AdapterOptions::new(&srv.socket, AdapterPath::Hybrid)).await;
    assert!(matches!(r, Err(ModelError::Unsupported(m)) if m.contains("no trained projection")));
}

#[tokio::test]
async fn score_communication_rule_version_against_python_adapter() {
    let Some(srv) = start("comm", &[]) else {
        eprintln!("RWKV_CLM_ADAPTER_PYTHON not set; skipping");
        return;
    };
    let b = AdapterBackend::connect(&AdapterOptions::new(&srv.socket, AdapterPath::Reference))
        .await
        .unwrap();
    let a = AgentId::new("a0");
    b.init_state(&a, 0).await.unwrap();
    let snap = b.snapshot(&a).await.unwrap();
    let peer =
        |id: &str, resp: &[&str], hold: &[&str], available: bool, load: u32| RecipientCandidate {
            agent: AgentId::new(id),
            role: "r".into(),
            responsibilities: resp.iter().map(|s| s.to_string()).collect(),
            holdings: hold.iter().map(|s| s.to_string()).collect(),
            available,
            load,
        };
    let req = CommRequest {
        packet: packet(),
        about: CommTopic {
            fact: "orbit_altitude".into(),
            topic: "orbit".into(),
            query: "orbit altitude".into(),
        },
        message_types: vec!["delegate".into(), "evidence_request".into()],
        recipients: vec![
            peer("a1", &["orbit"], &["orbit"], true, 1),
            peer("a2", &[], &["orbit"], true, 0),
            peer("a3", &["orbit"], &[], false, 0),
        ],
        payload_items: vec![PayloadItem {
            fact: "orbit_altitude".into(),
            reference: "ab@s/d[0..3]".into(),
            text: None,
        }],
        max_recipients: 1,
    };
    let s = b.score_communication(&snap, &req).await.unwrap();
    assert_eq!(s.kind, BackendKind::DeterministicTest);
    assert!(s.send());
    assert_eq!(s.recipients.len(), 3);
    let best = s
        .recipients
        .iter()
        .max_by(|x, y| x.score.total_cmp(&y.score))
        .unwrap()
        .index;
    assert_eq!(best, 0, "responsible + available peer ranks first");
    assert!(
        s.message_types[0].score > s.message_types[1].score,
        "delegate preferred"
    );
    let none = CommRequest {
        recipients: vec![peer("a9", &[], &["fuel"], true, 0)],
        ..req.clone()
    };
    assert!(!b.score_communication(&snap, &none).await.unwrap().send());
}

fn item(index: usize, score: f64) -> ScoreItem {
    ScoreItem {
        index,
        score,
        softmax_over_candidates: 0.5,
    }
}

#[test]
fn scores_must_be_complete_ordered_and_finite() {
    assert!(checked_head("op", "h", vec![item(0, 1.0), item(1, -2.0)], 2).is_ok());
    for bad in [
        vec![item(0, 1.0)],                    // too few
        vec![item(1, 1.0), item(0, 1.0)],      // out of order
        vec![item(0, f64::NAN), item(1, 1.0)], // NaN
        vec![item(0, 1.0), item(1, f64::INFINITY)],
        vec![
            item(0, 1.0),
            ScoreItem {
                softmax_over_candidates: f64::NAN, // a finite score beside a NaN softmax
                ..item(1, 1.0)
            },
        ],
    ] {
        assert!(matches!(
            checked_head("op", "h", bad, 2),
            Err(ModelError::Backend(_))
        ));
    }
}

/// Component scores (djev fusion) are kept per candidate with nulls for unscored ones; a
/// list that does not cover every candidate or holds a non-finite value is an error.
#[test]
fn component_scores_must_cover_every_candidate_with_finite_values() {
    use std::collections::BTreeMap;
    let map = |v: Vec<(&str, Vec<Option<f64>>)>| {
        Some(
            v.into_iter()
                .map(|(k, x)| (k.to_string(), x))
                .collect::<BTreeMap<_, _>>(),
        )
    };
    let ok = checked_components(
        "op",
        map(vec![
            ("hybrid", vec![Some(1.0), Some(-0.5)]),
            ("djev", vec![None, Some(0.25)]),
        ]),
        2,
    )
    .unwrap()
    .unwrap();
    assert_eq!(ok["djev"], vec![None, Some(0.25)]);
    assert_eq!(ok["hybrid"], vec![Some(1.0), Some(-0.5)]);
    assert_eq!(checked_components("op", None, 2).unwrap(), None);
    for bad in [
        map(vec![("djev", vec![Some(1.0)])]),
        map(vec![("djev", vec![Some(f64::NAN), None])]),
        map(vec![("hybrid", vec![Some(1.0), Some(f64::INFINITY)])]),
    ] {
        assert!(matches!(
            checked_components("op", bad, 2),
            Err(ModelError::Backend(_))
        ));
    }
}

#[test]
fn responses_scored_with_other_revisions_are_rejected() {
    let mut info = DeterministicTestBackend::default().info().clone();
    info.kind = BackendKind::Hybrid;
    let same = info.revisions.clone();
    assert!(check_revisions("score_hybrid", &info, Some(&same)).is_ok());
    let mut reloaded = same.clone();
    reloaded.projection = Some("hybrid:other-projection".into());
    assert!(check_revisions("score_hybrid", &info, Some(&reloaded)).is_err());
    assert!(check_revisions("score_hybrid", &info, None).is_err());
    info.kind = BackendKind::DeterministicTest;
    assert!(check_revisions("score_communication", &info, None).is_ok());
}

#[test]
fn a_closed_connection_is_fatal_other_failures_are_not() {
    assert!(conn_err(ConnError::Closed("eof".into())).is_fatal());
    let t = ConnError::Timeout {
        op: "score".into(),
        after: Duration::from_secs(1),
    };
    assert!(!conn_err(t).is_fatal());
    // A poisoned timeout is non-fatal so `AdapterBackend` reconnects and reconciles on retry
    // instead of tearing down the node.
    let p = ConnError::Poisoned("ingest timed out".into());
    assert!(!conn_err(p).is_fatal());
}

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use serde_json::{Value, json};
use swarm_cuda::BackendMode;
use swarm_model::adapter::conn::Connection;
use swarm_model::adapter::frame::Limits;
use swarm_model::adapter::{AdapterBackend, AdapterOptions, AdapterPath};
use swarm_model::backend::{InferenceBackend, ModelError};
use swarm_model::types::*;
use swarm_server::{
    MemoryKind, SwarmServerConfig, SwarmServerEngine, bind_uds_listener, serve_listener,
};

struct TestServer {
    socket_path: PathBuf,
    _temp_dir: tempfile_or_dir::TempDir,
}

mod tempfile_or_dir {
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    pub struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        pub fn new(prefix: &str) -> Self {
            let pid = std::process::id();
            let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
            let ts = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let p = std::env::temp_dir().join(format!("{prefix}-{pid}-{seq}-{ts}"));
            std::fs::create_dir_all(&p).unwrap();
            Self { path: p }
        }
        pub fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }
}

async fn start_test_server(memory: MemoryKind) -> TestServer {
    let temp_dir = tempfile_or_dir::TempDir::new("swarm-server-test");
    let socket_path = temp_dir.path().join("server.sock");

    let config = SwarmServerConfig {
        socket: socket_path.clone(),
        backend: BackendMode::Cpu,
        memory,
        projection_dir: None,
        max_agents: 64,
        limits: Limits::default(),
    };

    let engine = SwarmServerEngine::new(config.clone()).unwrap();
    let listener = bind_uds_listener(&socket_path).unwrap();

    tokio::spawn(async move {
        let _ = serve_listener(listener, engine, config.limits).await;
    });

    // Wait until socket is ready
    let t0 = std::time::Instant::now();
    while !socket_path.exists() {
        if t0.elapsed() > Duration::from_secs(5) {
            panic!("server failed to bind socket within 5s");
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }

    TestServer {
        socket_path,
        _temp_dir: temp_dir,
    }
}

fn sample_packet() -> DecisionPacket {
    DecisionPacket {
        question: "Find the root cause of the memory leak".to_string(),
        facts: vec![PacketFact {
            key: "service.status".to_string(),
            value: "degraded".to_string(),
        }],
        evidence: vec![EvidenceSnippet {
            reference: "log:1".to_string(),
            text: "Out of memory in worker task".to_string(),
        }],
    }
}

fn sample_candidates() -> Vec<CandidateAction> {
    vec![
        CandidateAction::new("inspect_heap", "Inspect heap profile").arg("pid", "1234"),
        CandidateAction::new("restart_worker", "Restart the crashed worker"),
        CandidateAction::new("wait", "Wait for metrics to stabilize"),
    ]
}

#[tokio::test]
async fn test_health_and_role_echo_and_clone_state() {
    let server = start_test_server(MemoryKind::Rwkv7).await;

    let conn = Connection::connect(
        &server.socket_path,
        Limits::default(),
        Duration::from_secs(5),
    )
    .await
    .expect("connect to UDS");

    // 1. Verify health RPC
    let health_frame = conn
        .call("health", &json!({}), &[])
        .await
        .expect("health call");
    assert_eq!(health_frame.header.kind, 2); // KIND_RESPONSE
    #[derive(serde::Deserialize)]
    struct HealthResp {
        result: Value,
    }
    let h: HealthResp = health_frame.meta_as().unwrap();
    assert_eq!(h.result["status"], "ok");
    assert_eq!(h.result["healthy"], true);
    assert_eq!(h.result["version"], 1);

    // 2. Verify init_state with role echo
    let init_frame = conn
        .call(
            "init_state",
            &json!({
                "agent": "worker-1",
                "epoch": 7,
                "role": "verifier"
            }),
            &[],
        )
        .await
        .expect("init_state call");
    #[derive(serde::Deserialize)]
    struct InitResp {
        result: Value,
    }
    let ir: InitResp = init_frame.meta_as().unwrap();
    assert_eq!(ir.result["version"]["epoch"], 7);
    assert_eq!(ir.result["version"]["offset"], 0);
    assert_eq!(ir.result["role"], "verifier"); // Role echoed back!

    // 3. Verify clone_state
    let clone_frame = conn
        .call(
            "clone_state",
            &json!({
                "agent": "worker-1-clone",
                "source": "worker-1"
            }),
            &[],
        )
        .await
        .expect("clone_state call");
    let cr: InitResp = clone_frame.meta_as().unwrap();
    assert_eq!(cr.result["version"]["epoch"], 7);
    assert_eq!(cr.result["version"]["offset"], 0);
    assert_eq!(cr.result["agent"], "worker-1-clone");
    assert_eq!(cr.result["role"], "verifier");
}

#[tokio::test]
async fn test_full_contract_with_real_adapter_client() {
    let server = start_test_server(MemoryKind::Rwkv7).await;

    let opts = AdapterOptions::new(&server.socket_path, AdapterPath::Reference);
    let backend = AdapterBackend::connect(&opts)
        .await
        .expect("adapter connect");

    assert_eq!(backend.memory_kind(), "rwkv7");
    assert_eq!(backend.adapter_version(), "0.1.0-swarm-server");

    let agent = AgentId::new("agent-alpha");

    // 1. init_state with role
    let v0 = backend
        .init_state_with_role(&agent, 10, Some("researcher"))
        .await
        .expect("init_state");
    assert_eq!(
        v0,
        StateVersion {
            epoch: 10,
            offset: 0
        }
    );

    // 2. Ingest events
    let batch1 = IngestBatch {
        agent: agent.clone(),
        events: vec![
            IngestEvent {
                offset: 0,
                kind: "obs".to_string(),
                text: "first observation".to_string(),
                latent: None,
            },
            IngestEvent {
                offset: 1,
                kind: "msg".to_string(),
                text: "second message".to_string(),
                latent: None,
            },
        ],
    };

    let ing_res = backend.ingest(&[batch1]).await.expect("ingest batch");
    assert_eq!(
        ing_res[0],
        Ok(StateVersion {
            epoch: 10,
            offset: 2
        })
    );

    // 3. OffsetGap rejection
    let gap_batch = IngestBatch {
        agent: agent.clone(),
        events: vec![IngestEvent {
            offset: 5, // Gap! Expected 2, got 5
            kind: "msg".to_string(),
            text: "out of order".to_string(),
            latent: None,
        }],
    };
    let gap_res = backend
        .ingest(&[gap_batch])
        .await
        .expect("ingest offset gap");
    assert_eq!(
        gap_res[0],
        Err(ModelError::OffsetGap {
            agent: agent.clone(),
            expected: 2,
            got: 5,
        })
    );

    // 4. clone_state snapshot isolation
    let snap = backend.snapshot(&agent).await.expect("snapshot");
    assert_eq!(
        snap.version,
        StateVersion {
            epoch: 10,
            offset: 2
        }
    );

    let read_before = backend
        .read(
            &snap,
            &Question {
                text: "status query".to_string(),
            },
        )
        .await
        .expect("read before");
    assert_eq!(read_before.version, snap.version);
    assert_eq!(read_before.features.len(), 64);

    // Ingest more events into live agent state
    let batch2 = IngestBatch {
        agent: agent.clone(),
        events: vec![IngestEvent {
            offset: 2,
            kind: "obs".to_string(),
            text: "third observation changing state".to_string(),
            latent: None,
        }],
    };
    let ing_res2 = backend.ingest(&[batch2]).await.expect("ingest batch2");
    assert_eq!(
        ing_res2[0],
        Ok(StateVersion {
            epoch: 10,
            offset: 3
        })
    );

    // Snapshot reading must remain completely unaffected (isolated!)
    let read_after = backend
        .read(
            &snap,
            &Question {
                text: "status query".to_string(),
            },
        )
        .await
        .expect("read after");
    assert_eq!(read_before.features, read_after.features);
    assert_eq!(read_after.version, snap.version);

    // 5. Score with finite ordered scores and provenance
    let score_req = ScoreRequest {
        packet: sample_packet(),
        candidates: sample_candidates(),
        view: None,
    };
    let scores = backend.score(&snap, &score_req).await.expect("score");
    assert_eq!(scores.kind, BackendKind::Reference);
    assert_eq!(scores.scores.len(), 3);
    for (i, sc) in scores.scores.iter().enumerate() {
        assert_eq!(sc.index, i);
        assert!(sc.score.is_finite());
        assert!(sc.softmax_over_candidates.is_finite());
        assert!(sc.softmax_over_candidates > 0.0);
    }
    let total_softmax: f32 = scores
        .scores
        .iter()
        .map(|s| s.softmax_over_candidates)
        .sum();
    assert!((total_softmax - 1.0).abs() < 1e-4);

    // Release snapshot
    backend.release(snap.id).await.expect("release snapshot");

    // 6. Drop state
    backend.drop_state(&agent).await.expect("drop_state");
    // Verifying dropped agent cannot be snapshotted
    let snap_after_drop = backend.snapshot(&agent).await;
    assert!(matches!(snap_after_drop, Err(ModelError::UnknownAgent(_))));
}

#[tokio::test]
async fn test_concurrent_multiplexed_requests_on_single_connection() {
    let server = start_test_server(MemoryKind::Gdn).await;

    let opts = AdapterOptions::new(&server.socket_path, AdapterPath::Reference);
    let backend = Arc::new(AdapterBackend::connect(&opts).await.expect("connect"));

    // Initialize 8 agents
    for i in 0..8 {
        let agent = AgentId::new(format!("mux-agent-{i}"));
        backend
            .init_state_with_role(&agent, 1, Some("worker"))
            .await
            .expect("init");
        backend
            .ingest(&[IngestBatch {
                agent: agent.clone(),
                events: vec![IngestEvent {
                    offset: 0,
                    kind: "setup".to_string(),
                    text: format!("init worker {i}"),
                    latent: None,
                }],
            }])
            .await
            .expect("ingest");
    }

    // Launch 32 concurrent requests over the single multiplexed connection
    let mut handles = Vec::new();
    for i in 0..32 {
        let b = Arc::clone(&backend);
        let agent = AgentId::new(format!("mux-agent-{}", i % 8));
        handles.push(tokio::spawn(async move {
            let snap = b.snapshot(&agent).await.expect("concurrent snapshot");
            let req = ScoreRequest {
                packet: sample_packet(),
                candidates: sample_candidates(),
                view: None,
            };
            let scores = b.score(&snap, &req).await.expect("concurrent score");
            assert_eq!(scores.scores.len(), 3);
            b.release(snap.id).await.expect("release");
        }));
    }

    for h in handles {
        h.await.expect("task join");
    }
}

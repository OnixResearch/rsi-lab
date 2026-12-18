//! Remote path (irpc over Iroh on loopback), admission, reconnect, persistence and recovery.

mod common;

use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::{Duration, Instant};

use common::{assert_cooperative, tmp};
use iroh::SecretKey;
use swarm_core::agent::{AgentSpec, CheckpointFile, read_agent_files, replay, spawn_agent};
use swarm_core::deploy::{Cluster, ClusterConfig, ClusterNode};
use swarm_core::driver::{Interrupt, RestartFuture, RunConfig, drive, run_local, status};
use swarm_core::inbox::Inbox;
use swarm_core::intervene::Interventions;
use swarm_core::metrics::{Counter, MeasurementLabel, TransportLabel};
use swarm_core::node::{Admission, Node, NodeConfig, Origin};
use swarm_core::policy::{DecisionPolicy, PayloadMode};
use swarm_core::protocol::*;
use swarm_core::scenario::{self, Scenario};
use swarm_core::transport::{
    PeerSpec, bind_endpoint, bound_addr, connect_peers, node_id, peer_client, peer_client_alpn,
    rebind_endpoint, serve,
};
use swarm_model::{BackendKind, DeterministicTestBackend, InferenceBackend};

fn det() -> Arc<dyn InferenceBackend> {
    Arc::new(DeterministicTestBackend::default())
}

fn placement(data: Option<&std::path::Path>) -> Vec<ClusterNode> {
    let dir = |n: &str| data.map(|d| d.join(n));
    vec![
        ClusterNode {
            name: "n1".into(),
            agents: vec!["a0".into(), "a2".into()],
            data_dir: dir("n1"),
        },
        ClusterNode {
            name: "n2".into(),
            agents: vec!["a1".into(), "a3".into()],
            data_dir: dir("n2"),
        },
    ]
}

/// The exact assertions of the local-transport test, over two nodes talking Iroh.
/// Includes the dependency-chain variant (payload items travel over postcard) and its
/// no-payload ablation, which must fail the same way on both paths.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn same_scenario_semantics_over_local_and_iroh_loopback() {
    let answers = |r: &swarm_core::driver::RunSummary| -> Vec<Option<String>> {
        r.tasks.iter().map(|t| t.answer.clone()).collect()
    };
    let both = async |s: &Scenario, payload: PayloadMode| {
        let mut policy = DecisionPolicy::default();
        policy.comm.payload = payload;
        let policy = Arc::new(policy);
        let local = run_local(
            s,
            det(),
            RunConfig {
                policy: policy.clone(),
                ..RunConfig::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(local.label.transport, TransportLabel::LocalProcess);
        let cluster = Cluster::start(
            s,
            placement(None),
            &det,
            ClusterConfig {
                policy,
                ..ClusterConfig::default()
            },
        )
        .await
        .unwrap();
        let remote = drive(cluster.clients().unwrap(), s, None, None)
            .await
            .unwrap();
        cluster.stop().await;
        assert_eq!(remote.label.transport, TransportLabel::LoopbackNetwork);
        // Cross-node messages really went over the network path.
        assert!(remote.metrics.histograms["transport_us"].count > 0);
        (local, remote)
    };
    for s in [
        scenario::cooperative(4, 11),
        scenario::cooperative_with(4, 11, true),
    ] {
        let (local, remote) = both(&s, PayloadMode::Policy).await;
        assert_cooperative(&local, 4);
        assert_cooperative(&remote, 4);
        // Same final answers on both paths.
        assert_eq!(answers(&local), answers(&remote));
        let items = |r: &swarm_core::driver::RunSummary| r.metrics.counters["payload_items_sent"];
        assert_eq!(items(&local), items(&remote), "{}", s.name);
    }
    let s = scenario::cooperative_with(4, 11, true);
    let (local, remote) = both(&s, PayloadMode::None).await;
    for r in [&local, &remote] {
        let t1 = r.tasks.iter().find(|t| t.id == "t1").unwrap();
        assert!(!t1.correct, "{:?}", r.label.transport);
        assert!(r.metrics.counters["requests_unresolved"] > 0);
    }
    assert_eq!(answers(&local), answers(&remote));
}

/// A deployed node can run for seconds before its controller connects, and answer the
/// controller's status polls while its peers exchange Hello. A `peer-down` window counts
/// from the node's first event subscription, which the driver makes right before it assigns
/// tasks, so the partition still hits the episode instead of expiring before it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn fault_windows_count_from_the_episode_start() {
    let s = scenario::cooperative(4, 11);
    let cluster = Cluster::start(
        &s,
        placement(None),
        &det,
        ClusterConfig {
            interventions: Interventions {
                list: vec!["peer-down:a1:0..600".parse().unwrap()],
                seed: 1,
            },
            ..ClusterConfig::default()
        },
    )
    .await
    .unwrap();
    // A controller polls readiness, then the episode starts past the whole window.
    for (_, c) in cluster.clients().unwrap() {
        status(&c).await.unwrap();
    }
    tokio::time::sleep(Duration::from_millis(900)).await;
    let r = drive(cluster.clients().unwrap(), &s, None, None)
        .await
        .unwrap();
    cluster.stop().await;
    assert!(r.all_correct(), "{:#?}", r.tasks);
    assert!(r.metrics.counters.get("intervention_peer_down") >= Some(&1));
}

fn raw_node(name: &str, id: NodeId, admission: Admission) -> Arc<Node> {
    let mut cfg = NodeConfig::local(
        name,
        MeasurementLabel {
            transport: TransportLabel::LoopbackNetwork,
            backend: BackendKind::DeterministicTest,
        },
    );
    cfg.id = id;
    cfg.admission = admission;
    cfg.delivery_timeout = Duration::from_millis(500);
    Node::spawn(cfg, det()).unwrap()
}

/// Controller-side view of a node over a slow link: every `Status` reply takes
/// `status_delay` (one remote round trip per poll) and subscription events arrive
/// `event_delay` late (order kept).
fn laggy(upstream: SwarmClient, status_delay: Duration, event_delay: Duration) -> SwarmClient {
    use irpc::WithChannels;
    let (tx, mut rx) = tokio::sync::mpsc::channel::<SwarmMessage>(64);
    tokio::spawn(async move {
        while let Some(msg) = rx.recv().await {
            let up = upstream.clone();
            tokio::spawn(async move {
                match msg {
                    SwarmMessage::Control(WithChannels { inner, tx, .. }) => {
                        if inner == ControlRequest::Status {
                            tokio::time::sleep(status_delay).await;
                        }
                        if let Ok(reply) = up.rpc(inner).await {
                            tx.send(reply).await.ok();
                        }
                    }
                    SwarmMessage::Subscribe(WithChannels { inner, tx, .. }) => {
                        let Ok(mut events) = up.server_streaming(inner, 256).await else {
                            return;
                        };
                        let (dtx, mut drx) = tokio::sync::mpsc::unbounded_channel();
                        tokio::spawn(async move {
                            while let Some((at, ev)) = drx.recv().await {
                                tokio::time::sleep_until(at).await;
                                if tx.send(ev).await.is_err() {
                                    return;
                                }
                            }
                        });
                        while let Ok(Some(ev)) = events.recv().await {
                            let mut at = tokio::time::Instant::now();
                            if !matches!(ev, ControlEvent::Subscribed { .. }) {
                                at += event_delay;
                            }
                            if dtx.send((at, ev)).is_err() {
                                return;
                            }
                        }
                    }
                    _ => {}
                }
            });
        }
    });
    SwarmClient::local(tx)
}

/// Regression (real-network controller runs): with status polls costing a round trip and
/// events lagging behind them, the controller must still act on every trigger (a0's
/// `evidence_fetched` fires the orbit revision -> correction) and count the correction
/// applied on the other node, instead of declaring quiescence with events still queued.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn slow_controller_link_never_drops_triggers() {
    let s = scenario::cooperative(4, 11);
    let cluster = Cluster::start(&s, placement(None), &det, ClusterConfig::default())
        .await
        .unwrap();
    let clients = cluster
        .clients()
        .unwrap()
        .into_iter()
        .map(|(n, c)| {
            let c = laggy(c, Duration::from_millis(50), Duration::from_millis(700));
            (n, c)
        })
        .collect();
    let r = drive(clients, &s, None, None).await.unwrap();
    cluster.stop().await;
    assert!(!r.timed_out);
    assert!(r.checklist.correction_applied, "{:?}", r.checklist);
    assert_cooperative(&r, 4);
}

fn mailbox(node: &Node, agent: &str) -> Arc<Inbox> {
    node.attach_mailbox(AgentDescriptor {
        agent: AgentId::new(agent),
        node: node.id,
        role: "mailbox".into(),
        actor: swarm_core::protocol::Actor::Worker,
        supervisor: None,
        responsibilities: vec![],
        holdings: vec![],
        available: true,
        load: 0,
    })
}

fn env(from: &str, from_node: NodeId, to: &str, seq: u64) -> Envelope {
    swarm_core::bench::sample_envelope(
        from_node,
        from,
        to,
        seq,
        Body::Cancel(Cancel { reason: "x".into() }),
    )
}

fn localhost() -> SocketAddr {
    "127.0.0.1:0".parse().unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn only_admitted_endpoints_and_bound_senders_get_through() {
    let (kx, kp, ks) = (
        SecretKey::generate(),
        SecretKey::generate(),
        SecretKey::generate(),
    );
    let (ex, ep, es) = (
        bind_endpoint(kx, localhost()).await.unwrap(),
        bind_endpoint(kp, localhost()).await.unwrap(),
        bind_endpoint(ks, localhost()).await.unwrap(),
    );
    let (idx, idp) = (node_id(&ex.id()), node_id(&ep.id()));
    let x = raw_node(
        "x",
        idx,
        Admission {
            peers: [idp].into_iter().collect(),
            controllers: Default::default(),
        },
    );
    // Peer p is admitted and owns agent "p-agent"; "x-agent" lives on x itself.
    x.directory.bind(AgentId::new("p-agent"), idp);
    let inbox = mailbox(&x, "x-agent");
    let router = serve(ex.clone(), x.clone());
    let addr = bound_addr(&ex).unwrap();

    // A stranger's connection is closed before any request is read.
    let stranger = peer_client(&es, idx, &[addr]).unwrap();
    let r = stranger
        .rpc(Deliver {
            envelope: Arc::new(env("p-agent", node_id(&es.id()), "x-agent", 1)),
        })
        .await;
    assert!(
        r.is_err(),
        "unadmitted endpoint must not get a delivery status: {r:?}"
    );
    assert!(x.metrics.get(Counter::RejectedNotAdmitted) >= 1);

    let peer = peer_client(&ep, idx, &[addr]).unwrap();
    let deliver = |e: Envelope| {
        let peer = peer.clone();
        async move {
            peer.rpc(Deliver {
                envelope: Arc::new(e),
            })
            .await
            .unwrap()
        }
    };
    // Correctly bound sender: accepted.
    assert_eq!(
        deliver(env("p-agent", idp, "x-agent", 1)).await,
        DeliveryStatus::Accepted
    );
    // Claiming an agent bound to another node, or claiming to be another node: rejected.
    assert_eq!(
        deliver(env("x-agent", idp, "x-agent", 2)).await,
        DeliveryStatus::Rejected(RejectReason::UnboundSender)
    );
    assert_eq!(
        deliver(env("p-agent", idx, "x-agent", 3)).await,
        DeliveryStatus::Rejected(RejectReason::UnboundSender)
    );
    // Peers are not controllers.
    let reply = peer.rpc(ControlRequest::Status).await.unwrap();
    assert_eq!(reply, ControlReply::Rejected(RejectReason::NotAdmitted));
    // Protocol version is checked on the remote path too.
    let mut bad = env("p-agent", idp, "x-agent", 4);
    bad.protocol_version += 1;
    assert!(matches!(
        deliver(bad).await,
        DeliveryStatus::Rejected(RejectReason::ProtocolVersion { .. })
    ));
    assert_eq!(inbox.depth(), 1);
    router.shutdown().await.ok();
}

fn admitting(peers: &[NodeId]) -> Admission {
    Admission {
        peers: peers.iter().copied().collect(),
        controllers: Default::default(),
    }
}

/// The node's own checks, called directly: the transport turns strangers away before a request
/// is read, and these hold behind it. A remote origin must be admitted; any sender speaks only for
/// an agent bound to the node it is.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn deliver_admits_only_bound_senders_from_admitted_origins() {
    let (idx, idp) = (NodeId::local_named("x"), NodeId::local_named("p"));
    let x = raw_node("x", idx, admitting(&[idp]));
    x.directory.bind(AgentId::new("p-agent"), idp);
    let (_x_inbox, _y_inbox) = (mailbox(&x, "x-agent"), mailbox(&x, "y-agent"));
    let deliver = |e: Envelope, origin: Origin| x.deliver(Arc::new(e), origin);
    let stranger = NodeId::local_named("stranger");
    assert_eq!(
        deliver(env("p-agent", idp, "x-agent", 1), Origin::Remote(stranger)),
        DeliveryStatus::Rejected(RejectReason::NotAdmitted)
    );
    assert_eq!(
        deliver(env("p-agent", idp, "x-agent", 2), Origin::Remote(idp)),
        DeliveryStatus::Accepted
    );
    assert_eq!(
        deliver(env("y-agent", idx, "x-agent", 3), Origin::Local),
        DeliveryStatus::Accepted
    );
    for (from, node, seq) in [("y-agent", idp, 4), ("p-agent", idx, 5)] {
        assert_eq!(
            deliver(env(from, node, "x-agent", seq), Origin::Local),
            DeliveryStatus::Rejected(RejectReason::UnboundSender),
            "{from} claimed as {node:?} from this node's own client"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn deliver_refuses_expired_messages_and_asks_a_recovering_recipient_to_retry() {
    let idx = NodeId::local_named("x");
    let x = raw_node("x", idx, admitting(&[]));
    let (_a, _b) = (mailbox(&x, "a"), mailbox(&x, "b"));
    let deliver = |e: Envelope| x.deliver(Arc::new(e), Origin::Local);
    let mut late = env("a", idx, "b", 1);
    late.expires_at_ms = Some(1);
    assert_eq!(
        deliver(late),
        DeliveryStatus::Rejected(RejectReason::Expired)
    );
    let mut fresh = env("a", idx, "b", 2);
    fresh.expires_at_ms = Some(u64::MAX);
    assert_eq!(deliver(fresh), DeliveryStatus::Accepted);
    // bound here but not attached yet: recovering, so the sender retries instead of giving up
    x.directory.bind(AgentId::new("later"), idx);
    assert_eq!(
        deliver(env("a", idx, "later", 3)),
        DeliveryStatus::Overloaded {
            retry_after_ms: 100
        }
    );
    assert_eq!(
        deliver(env("a", idx, "nowhere", 4)),
        DeliveryStatus::Rejected(RejectReason::UnknownRecipient)
    );
}

/// A dynamic agent (`<root>/<n>`) is bound to its root's node by prefix; until its descriptor is
/// advertised, nothing says which protocol it may speak, so its messages are refused.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_sender_without_an_actor_descriptor_is_refused() {
    let (idx, idp) = (NodeId::local_named("x"), NodeId::local_named("p"));
    let x = raw_node("x", idx, admitting(&[idp]));
    x.directory.bind(AgentId::new("p-agent"), idp);
    let _inbox = mailbox(&x, "x-agent");
    assert_eq!(
        x.deliver(
            Arc::new(env("p-agent/1", idp, "x-agent", 1)),
            Origin::Remote(idp)
        ),
        DeliveryStatus::Rejected(RejectReason::Invalid("actor descriptor missing".into()))
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_hello_must_speak_our_protocol_and_serve_our_model() {
    let x = raw_node("x", NodeId::local_named("x"), admitting(&[]));
    let client = x.client();
    let ours = x.hello_message();
    assert!(matches!(
        client.rpc(ours.clone()).await.unwrap(),
        HelloReply::Welcome(_)
    ));
    let mut newer = ours.clone();
    newer.protocol_version += 1;
    assert_eq!(
        client.rpc(newer).await.unwrap(),
        HelloReply::Rejected(RejectReason::ProtocolVersion {
            ours: PROTOCOL_VERSION,
            theirs: PROTOCOL_VERSION + 1
        })
    );
    let mut other = ours;
    other.backend.kind = BackendKind::Hybrid;
    assert_eq!(
        client.rpc(other).await.unwrap(),
        HelloReply::Rejected(RejectReason::ModelRevisionMismatch)
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_admitted_peer_says_hello_only_as_itself() {
    let (kx, kp) = (SecretKey::generate(), SecretKey::generate());
    let (ex, ep) = (
        bind_endpoint(kx, localhost()).await.unwrap(),
        bind_endpoint(kp, localhost()).await.unwrap(),
    );
    let (idx, idp) = (node_id(&ex.id()), node_id(&ep.id()));
    let x = raw_node("x", idx, admitting(&[idp]));
    let router = serve(ex.clone(), x.clone());
    let peer = peer_client(&ep, idx, &[bound_addr(&ex).unwrap()]).unwrap();
    let mut hello = x.hello_message();
    hello.node = idp;
    assert!(matches!(
        peer.rpc(hello.clone()).await.unwrap(),
        HelloReply::Welcome(_)
    ));
    hello.node = NodeId::local_named("someone-else");
    assert_eq!(
        peer.rpc(hello).await.unwrap(),
        HelloReply::Rejected(RejectReason::UnboundSender)
    );
    router.shutdown().await.ok();
}

/// Peers built from another wire version (emulated by dialing another version's ALPN)
/// are turned away at connect time with a reason naming both versions — never a postcard
/// decode error — and the dialing node reports it in its status.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn mismatched_wire_version_is_rejected_cleanly() {
    let (kx, kp) = (SecretKey::generate(), SecretKey::generate());
    let ex = bind_endpoint(kx, localhost()).await.unwrap();
    let ep = bind_endpoint(kp, localhost()).await.unwrap();
    let (idx, idp) = (node_id(&ex.id()), node_id(&ep.id()));
    let admit = |p: NodeId| Admission {
        peers: [p].into_iter().collect(),
        controllers: Default::default(),
    };
    let x = raw_node("x", idx, admit(idp));
    let router = serve(ex.clone(), x.clone());
    let addr = bound_addr(&ex).unwrap();
    let p = raw_node("p", idp, admit(idx));

    for theirs in [PROTOCOL_VERSION - 1, PROTOCOL_VERSION + 1] {
        let other = peer_client_alpn(&ep, idx, &[addr], alpn_for(theirs)).unwrap();
        let err = other.rpc(p.hello_message()).await.unwrap_err();
        let msg = swarm_core::node::describe_rpc_error(&err);
        assert!(
            msg.contains(&format!(
                "protocol version mismatch: this node speaks {PROTOCOL_VERSION}, the peer {theirs}"
            )),
            "{msg}"
        );
    }
    assert_eq!(x.metrics.get(Counter::RejectedProtocolVersion), 2);

    // A node whose peer speaks another version is not ready and says why.
    p.add_route(
        idx,
        peer_client_alpn(&ep, idx, &[addr], alpn_for(PROTOCOL_VERSION + 1)).unwrap(),
    );
    let e = p.hello_peer(idx).await.unwrap_err();
    assert!(e.contains("protocol version mismatch"), "{e}");
    let st = p.status();
    assert!(!st.peers_ready);
    assert_eq!(st.peer_errors.len(), 1);
    assert!(st.peer_errors[0].contains("protocol version mismatch"));
    assert_eq!(p.metrics.get(Counter::RejectedProtocolVersion), 1);

    // Same version: welcomed, error cleared.
    p.add_route(idx, peer_client(&ep, idx, &[addr]).unwrap());
    p.hello_peer(idx).await.unwrap();
    let st = p.status();
    assert!(st.peers_ready && st.peer_errors.is_empty());
    router.shutdown().await.ok();
}

/// LEB128 length prefix as irpc/postcard frames use it.
fn varint(mut v: u64) -> Vec<u8> {
    let mut out = Vec::new();
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(b);
            return out;
        }
        out.push(b | 0x80);
    }
}

/// A request frame claiming 8 MiB (under irpc's own 16 MiB cap, far over ours) from an
/// admitted peer is refused on its length prefix alone: the node closes the connection
/// without waiting for (or allocating) the payload, counts it, and keeps serving others.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn oversize_request_frame_closes_the_connection_before_the_payload() {
    let (kx, kp) = (SecretKey::generate(), SecretKey::generate());
    let ex = bind_endpoint(kx, localhost()).await.unwrap();
    let ep = bind_endpoint(kp, localhost()).await.unwrap();
    let (idx, idp) = (node_id(&ex.id()), node_id(&ep.id()));
    let admit = |p: NodeId| Admission {
        peers: [p].into_iter().collect(),
        controllers: Default::default(),
    };
    let x = raw_node("x", idx, admit(idp));
    let router = serve(ex.clone(), x.clone());
    let addr = bound_addr(&ex).unwrap();
    let target = iroh::EndpointAddr::from_parts(
        swarm_core::transport::public_key(idx).unwrap(),
        [iroh::TransportAddr::Ip(addr)],
    );

    let conn = ep.connect(target, ALPN).await.unwrap();
    let (mut send, _recv) = conn.open_bi().await.unwrap();
    send.write_all(&varint(8 << 20)).await.unwrap();
    send.write_all(b"only a few payload bytes").await.unwrap();
    let closed = tokio::time::timeout(Duration::from_secs(3), conn.closed())
        .await
        .expect("closed on the length prefix, not after 8 MiB");
    match closed {
        iroh::endpoint::ConnectionError::ApplicationClosed(c) => {
            assert_eq!(c.error_code, swarm_core::wire::FRAME_TOO_LARGE_CLOSE.into())
        }
        other => panic!("unexpected close {other:?}"),
    }
    assert_eq!(x.metrics.get(Counter::RejectedOversizeFrame), 1);

    // The node is unaffected: a well-formed request on a new connection is served.
    let p = raw_node("p", idp, admit(idx));
    p.add_route(idx, peer_client(&ep, idx, &[addr]).unwrap());
    p.hello_peer(idx).await.unwrap();
    router.shutdown().await.ok();
}

/// Answers any request stream with an item whose length prefix claims 8 MiB.
#[derive(Debug, Clone)]
struct OversizeItems;

impl iroh::protocol::ProtocolHandler for OversizeItems {
    async fn accept(
        &self,
        conn: iroh::endpoint::Connection,
    ) -> Result<(), iroh::protocol::AcceptError> {
        while let Ok((mut send, _recv)) = conn.accept_bi().await {
            send.write_all(&varint(8 << 20)).await.ok();
            send.write_all(b"xx").await.ok();
        }
        Ok(())
    }
}

/// Streamed replies are bounded on the requesting side too: an artifact chunk frame larger
/// than `max_chunk_bytes` + framing fails the fetch at once instead of being buffered.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn oversize_streamed_item_fails_the_fetch_immediately() {
    let (kh, kp) = (SecretKey::generate(), SecretKey::generate());
    let eh = bind_endpoint(kh, localhost()).await.unwrap();
    let ep = bind_endpoint(kp, localhost()).await.unwrap();
    let (idh, idp) = (node_id(&eh.id()), node_id(&ep.id()));
    let router = iroh::protocol::Router::builder(eh.clone())
        .accept(ALPN, OversizeItems)
        .spawn();
    let p = raw_node(
        "p",
        idp,
        Admission {
            peers: [idh].into_iter().collect(),
            controllers: Default::default(),
        },
    );
    p.add_route(
        idh,
        peer_client(&ep, idh, &[bound_addr(&eh).unwrap()]).unwrap(),
    );
    let reference = EvidenceRef {
        hash: ContentHash::of(b"doc"),
        size: 3,
        media_type: "text/plain".into(),
        source: SourceRef {
            holder: idh,
            agent: AgentId::new("h"),
            shard: "s".into(),
            doc: "d".into(),
        },
        span: None,
    };
    let started = Instant::now();
    let err = p
        .fetch_artifact(&AgentId::new("me"), &reference)
        .await
        .unwrap_err();
    assert!(err.contains("exceeds the limit"), "{err}");
    assert!(
        started.elapsed() < Duration::from_millis(900),
        "not a timeout"
    );
    router.shutdown().await.ok();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn outbound_queue_survives_peer_restart_and_marks_availability() {
    let (ka, kb) = (SecretKey::generate(), SecretKey::generate());
    let ea = bind_endpoint(ka, localhost()).await.unwrap();
    let eb = bind_endpoint(kb.clone(), localhost()).await.unwrap();
    let (ida, idb) = (node_id(&ea.id()), node_id(&eb.id()));
    let (addr_a, addr_b) = (bound_addr(&ea).unwrap(), bound_addr(&eb).unwrap());
    let admit = |p: NodeId| Admission {
        peers: [p].into_iter().collect(),
        controllers: Default::default(),
    };
    let spec = |name: &str, id, addr, agent: &str| PeerSpec {
        name: name.into(),
        id,
        addrs: vec![addr],
        agents: vec![AgentId::new(agent)],
    };
    let a = raw_node("a", ida, admit(idb));
    connect_peers(&a, &ea, &[spec("b", idb, addr_b, "dst")]).unwrap();
    mailbox(&a, "src");
    let _ra = serve(ea.clone(), a.clone());

    let start_b = |eb: iroh::Endpoint| {
        let b = raw_node("b", idb, admit(ida));
        connect_peers(&b, &eb, &[spec("a", ida, addr_a, "src")]).unwrap();
        let inbox = mailbox(&b, "dst");
        let router = serve(eb, b.clone());
        (b, inbox, router)
    };
    let (b, inbox, router) = start_b(eb.clone());
    a.hello_peer(idb).await.unwrap();
    assert!(a.directory.get(&AgentId::new("dst")).unwrap().available);

    // Peer goes away.
    router.shutdown().await.ok();
    b.crash();
    eb.close().await;
    drop((b, inbox, router, eb));
    for seq in 1..=20 {
        a.enqueue(Arc::new(env("src", ida, "dst", seq))).unwrap();
    }
    let deadline = Instant::now() + Duration::from_secs(10);
    while a.directory.get(&AgentId::new("dst")).unwrap().available {
        assert!(Instant::now() < deadline, "peer never marked unavailable");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(a.metrics.get(Counter::TransportErrors) > 0);
    assert!(!a.is_quiescent(), "messages are retained, not dropped");

    // Peer comes back on the same key and address: queued messages are delivered in order.
    let eb2 = rebind_endpoint(kb.clone(), addr_b).await.unwrap();
    let (_b2, inbox2, _router2) = start_b(eb2);
    let mut got = Vec::new();
    while got.len() < 20 {
        let q = tokio::time::timeout(Duration::from_secs(15), inbox2.recv())
            .await
            .unwrap();
        got.push(q.envelope.order.seq);
    }
    assert_eq!(got, (1..=20).collect::<Vec<_>>());
    let deadline = Instant::now() + Duration::from_secs(10);
    while !a.directory.get(&AgentId::new("dst")).unwrap().available {
        assert!(
            Instant::now() < deadline,
            "peer never marked available again"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

/// A restarted node takes its address back while the crashed endpoint's socket may still be
/// open: the rebind waits for the release instead of failing with AddrInUse.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn rebind_waits_for_the_old_socket_to_close() {
    let old = std::net::UdpSocket::bind(localhost()).unwrap();
    let addr = old.local_addr().unwrap();
    let release = tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(300)).await;
        drop(old);
    });
    let endpoint = rebind_endpoint(SecretKey::generate(), addr).await.unwrap();
    assert_eq!(bound_addr(&endpoint).unwrap(), addr);
    release.await.unwrap();
    endpoint.close().await;
}

/// An address that stays taken (another process listens there) fails the rebind after the
/// bounded wait, with the AddrInUse cause kept.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn rebind_gives_up_on_an_address_that_stays_in_use() {
    let taken = std::net::UdpSocket::bind(localhost()).unwrap();
    let addr = taken.local_addr().unwrap();
    let err = tokio::time::timeout(
        Duration::from_secs(10),
        rebind_endpoint(SecretKey::generate(), addr),
    )
    .await
    .expect("rebind is bounded")
    .unwrap_err();
    assert!(
        err.chain()
            .filter_map(|c| c.downcast_ref::<std::io::Error>())
            .any(|e| e.kind() == std::io::ErrorKind::AddrInUse),
        "{err:#}"
    );
    drop(taken);
}

/// Crash n2 while a1 works on the delegated subtask; the restarted node recovers from its
/// checkpoint + event log and the run ends with the same answers as an uninterrupted run,
/// without duplicate side effects.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn crash_and_recovery_matches_uninterrupted_run() {
    let mut s = scenario::cooperative(4, 5);
    s.shards
        .iter_mut()
        .find(|x| x.id == "s1")
        .unwrap()
        .latency_ms = 600;
    let reference = run_local(&s, det(), RunConfig::default()).await.unwrap();
    assert_cooperative(&reference, 4);

    let data = tmp("crash-recovery");
    let cluster = Cluster::start(
        &s,
        placement(Some(&data)),
        &det,
        ClusterConfig {
            checkpoint_every: 8,
            ..ClusterConfig::default()
        },
    )
    .await
    .unwrap();
    let clients = cluster.clients().unwrap();
    let n2_client = clients[1].1.clone();
    let cluster = Arc::new(tokio::sync::Mutex::new(cluster));
    let restart_cluster = cluster.clone();
    let interrupt = Interrupt {
        node: "n2".into(),
        when: Box::new(
            |ev: &ControlEvent| matches!(ev, ControlEvent::ToolStarted { agent, task, .. } if agent.as_str() == "a1" && task.as_str().contains('/')),
        ),
        restart: Box::new(move || {
            let (c, cl) = (n2_client.clone(), restart_cluster.clone());
            Box::pin(async move {
                cl.lock().await.crash_and_restart("n2", det()).await?;
                Ok(c)
            }) as RestartFuture<'_>
        }),
    };
    let summary = drive(
        clients.clone(),
        &s,
        Some(Duration::from_secs(30)),
        Some(interrupt),
    )
    .await
    .unwrap();
    assert_eq!(summary.interrupted_node.as_deref(), Some("n2"));
    assert_cooperative(&summary, 4);
    assert!(summary.checklist.recovered_after_interruption);
    let answers = |r: &swarm_core::driver::RunSummary| -> BTreeMap<String, Option<String>> {
        r.tasks
            .iter()
            .map(|t| (t.id.clone(), t.answer.clone()))
            .collect()
    };
    assert_eq!(answers(&summary), answers(&reference));
    // Recovery actually replayed work of both n2 agents.
    let rec: Vec<_> = summary
        .recovery
        .iter()
        .filter(|r| r.agent.as_str() == "a1")
        .collect();
    assert_eq!(rec.len(), 1);
    assert!(rec[0].replayed_events > 0 || rec[0].checkpoint_offset.is_some());
    // No side effect applied twice (report sink keyed by idempotency key).
    for c in &clients {
        let st = status(&c.1).await.unwrap();
        assert_eq!(st.duplicate_reports, 0);
    }
    assert_eq!(summary.duplicate_side_effects, 0);
    let cluster = Arc::try_unwrap(cluster)
        .ok()
        .expect("sole owner")
        .into_inner();
    cluster.stop().await;
}

/// Replaying the whole log, or restoring a mid-run checkpoint and replaying the rest,
/// reproduces the uninterrupted final state (runtime + backend); a checkpoint from other
/// model revisions is refused and the log is replayed from offset 0 instead.
/// Uses the dependency-chain scenario, so payload choices and payload context are in
/// the logged state.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn checkpoint_plus_replay_reproduces_final_state() {
    let s = scenario::cooperative_with(3, 21, true);
    let data = tmp("replay");
    let policy = Arc::new(DecisionPolicy::default());
    let label = MeasurementLabel {
        transport: TransportLabel::LocalProcess,
        backend: BackendKind::DeterministicTest,
    };
    let mut cfg = NodeConfig::local("durable", label.clone());
    cfg.data_dir = Some(data.clone());
    cfg.checkpoint_every = 1_000_000; // only the final checkpoint
    let node = Node::spawn(cfg, det()).unwrap();
    node.install_shards(&s, &s.agents.iter().map(|a| a.id.clone()).collect())
        .unwrap();
    let spec_of = |id: &str| {
        let a = s.agents.iter().find(|a| a.id == id).unwrap();
        AgentSpec {
            id: AgentId::new(id),
            role: a.role.clone(),
            actor: a.actor,
            supervisor: a.supervisor.as_deref().map(AgentId::new),
            responsibilities: a.responsibilities.clone(),
            shard: a.shard.clone(),
            birth: None,
        }
    };
    for a in &s.agents {
        spawn_agent(&node, spec_of(&a.id), policy.clone())
            .await
            .unwrap();
    }
    let summary = drive(vec![("durable".into(), node.client())], &s, None, None)
        .await
        .unwrap();
    assert!(summary.all_correct());
    assert!(summary.metrics.counters["payload_items_sent"] > 0);
    node.stop().await;

    let dir = node.agent_dir(&AgentId::new("a0")).unwrap();
    let (records, final_ckpt) = read_agent_files(&dir).unwrap();
    let final_ckpt = final_ckpt.expect("final checkpoint written on stop");
    assert_eq!(final_ckpt.state.offset as usize, records.len());

    let fresh = |backend: Arc<DeterministicTestBackend>| {
        Node::spawn(
            NodeConfig::local("replay", label.clone()),
            backend as Arc<dyn InferenceBackend>,
        )
        .unwrap()
    };
    let a0 = AgentId::new("a0");

    // (a) whole log from offset 0.
    let full_backend = Arc::new(DeterministicTestBackend::default());
    let (full, info) = replay(
        &fresh(full_backend.clone()),
        spec_of("a0"),
        policy.clone(),
        None,
        &records,
    )
    .await
    .unwrap();
    assert_eq!(info.replayed_events as usize, records.len());
    assert_eq!(full, final_ckpt.state, "replay from 0 == state at shutdown");

    // The delegatee's state (payload context, correction re-check) replays exactly too.
    let (a1_records, a1_ckpt) =
        read_agent_files(&node.agent_dir(&AgentId::new("a1")).unwrap()).unwrap();
    let (a1_state, _) = replay(
        &fresh(Arc::new(DeterministicTestBackend::default())),
        spec_of("a1"),
        policy.clone(),
        None,
        &a1_records,
    )
    .await
    .unwrap();
    assert!(
        a1_state.tasks.values().any(|t| !t.context.is_empty()),
        "a1 was sent the codename payload"
    );
    assert_eq!(a1_state, a1_ckpt.unwrap().state);

    // (b) checkpoint after half the log, then replay the rest on a fresh backend.
    let k = records.len() / 2;
    let half_backend = Arc::new(DeterministicTestBackend::default());
    let (half, _) = replay(
        &fresh(half_backend.clone()),
        spec_of("a0"),
        policy.clone(),
        None,
        &records[..k],
    )
    .await
    .unwrap();
    let mid = CheckpointFile {
        format: swarm_core::agent::CHECKPOINT_FORMAT,
        agent: a0.clone(),
        state: half,
        backend: half_backend.checkpoint(&a0).await.unwrap(),
    };
    let resumed_backend = Arc::new(DeterministicTestBackend::default());
    let (resumed, info) = replay(
        &fresh(resumed_backend.clone()),
        spec_of("a0"),
        policy.clone(),
        Some(&mid),
        &records,
    )
    .await
    .unwrap();
    assert_eq!(info.checkpoint_offset, Some(k as u64));
    assert_eq!(info.replayed_events as usize, records.len() - k);
    assert_eq!(resumed, full);
    assert_eq!(
        resumed_backend.live_state(&a0),
        full_backend.live_state(&a0)
    );
    assert!(full_backend.live_state(&a0).is_some());

    // (c) different head revision: checkpoint refused, full replay instead.
    let mut revs = DeterministicTestBackend::default_revisions();
    revs.head = "deterministic-test/rules-v2".into();
    let other = Arc::new(DeterministicTestBackend::new(revs));
    let (redone, info) = replay(&fresh(other), spec_of("a0"), policy, Some(&mid), &records)
        .await
        .unwrap();
    assert!(info.checkpoint_refused.is_some());
    assert_eq!(info.checkpoint_offset, None);
    assert_eq!(info.replayed_events as usize, records.len());
    assert_eq!(redone, full);
}

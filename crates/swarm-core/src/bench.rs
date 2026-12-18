//! Micro/meso benchmarks with separated measurements: serialization, delivery round trip
//! (local irpc vs Iroh loopback vs a remote node), throughput under backpressure (with
//! queueing delay), model ingestion and decision latency. Every result is labelled with its
//! transport and backend.

use std::sync::Arc;
use std::time::{Duration, Instant};

use hdrhistogram::Histogram;
use serde::{Deserialize, Serialize};
use swarm_model::{
    AgentId as ModelAgent, DeterministicTestBackend, InferenceBackend, IngestBatch, IngestEvent,
};

use crate::inbox::{Inbox, InboxConfig};
use crate::metrics::{Counter, MeasurementLabel, TransportLabel};
use crate::node::{Admission, Node, NodeConfig};
use crate::policy::{AgentView, DecisionPolicy};
use crate::protocol::*;
use crate::task::{FactSpec, Task, TaskOrigin};
use crate::transport::{PeerSpec, bind_endpoint, bound_addr, connect_peers, node_id, serve};

/// Message sequence numbers for benchmark envelopes (unique per process, so repeated runs
/// never collide with duplicate detection).
static NEXT_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// Latency distribution in microseconds (nanoseconds for serialization).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Dist {
    pub unit: String,
    pub n: u64,
    pub mean: f64,
    pub p50: u64,
    pub p95: u64,
    pub p99: u64,
    pub max: u64,
}

struct Recorder {
    hist: Histogram<u64>,
    unit: &'static str,
}

impl Recorder {
    fn us() -> Self {
        Self {
            hist: Histogram::new_with_bounds(1, 120_000_000, 3).expect("bounds"),
            unit: "us",
        }
    }
    fn ns() -> Self {
        Self {
            hist: Histogram::new_with_bounds(1, 1_000_000_000, 3).expect("bounds"),
            unit: "ns",
        }
    }
    fn add(&mut self, d: Duration) {
        let v = if self.unit == "ns" {
            d.as_nanos() as u64
        } else {
            d.as_micros() as u64
        };
        self.hist.saturating_record(v.max(1));
    }
    fn dist(&self) -> Dist {
        Dist {
            unit: self.unit.into(),
            n: self.hist.len(),
            mean: self.hist.mean(),
            p50: self.hist.value_at_quantile(0.5),
            p95: self.hist.value_at_quantile(0.95),
            p99: self.hist.value_at_quantile(0.99),
            max: self.hist.max(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SerializationResult {
    pub message: String,
    pub bytes: usize,
    pub encode: Dist,
    pub decode: Dist,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DeliveryResult {
    pub transport: TransportLabel,
    /// Send -> `DeliveryStatus` round trip (includes postcard encode/decode on network paths).
    pub round_trip: Dist,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ThroughputResult {
    pub transport: TransportLabel,
    pub messages: u64,
    pub received: u64,
    pub lost: u64,
    pub seconds: f64,
    pub messages_per_second: f64,
    pub overloaded: u64,
    pub retries: u64,
    pub inbox_required_capacity: usize,
    /// Simulated consumer cost per message (tokio timer: effective minimum ~1 ms).
    pub consumer_delay_us: u64,
    /// Admission to recipient pickup.
    pub queue_wait: Dist,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct IngestResult {
    pub agents: usize,
    pub events_per_agent: usize,
    /// One multi-agent `ingest` call.
    pub per_call: Dist,
    pub events_per_second: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DecisionResult {
    pub candidates: usize,
    /// snapshot read + score on a snapshot (no network).
    pub decide: Dist,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FetchResult {
    pub transport: TransportLabel,
    pub bytes: u64,
    /// `ArtifactChunk::Data` items the artifact is streamed in (`max_chunk_bytes` each).
    pub chunks: u64,
    /// `Node::fetch_artifact`: request, streamed chunks, hash + size verification.
    pub fetch: Dist,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BenchReport {
    pub backend: BackendKind,
    pub note: String,
    pub serialization: Vec<SerializationResult>,
    pub delivery: Vec<DeliveryResult>,
    pub throughput: Vec<ThroughputResult>,
    pub ingest: Vec<IngestResult>,
    pub decision: Option<DecisionResult>,
    pub fetch: Vec<FetchResult>,
}

#[derive(Clone, Debug)]
pub struct BenchOptions {
    pub iterations: usize,
    pub throughput_messages: usize,
    /// Required-message inbox capacities for the backpressure sweep.
    pub inbox_capacities: Vec<usize>,
    /// Simulated per-message consumer cost in the throughput run.
    pub consumer_delay: Duration,
    /// (agents, events per agent) per multi-agent `ingest` call.
    pub ingest_grid: Vec<(usize, usize)>,
    /// Artifact sizes for the fetch benchmark.
    pub fetch_sizes: Vec<u64>,
}

impl Default for BenchOptions {
    fn default() -> Self {
        Self {
            iterations: 2000,
            throughput_messages: 2000,
            inbox_capacities: vec![8, 32, 128],
            consumer_delay: Duration::from_micros(50),
            ingest_grid: [1, 4, 16]
                .into_iter()
                .flat_map(|a| [1, 16, 64].map(|e| (a, e)))
                .collect(),
            fetch_sizes: vec![4 * 1024, 64 * 1024, 1024 * 1024],
        }
    }
}

fn sample_ref(node: NodeId) -> EvidenceRef {
    EvidenceRef {
        hash: ContentHash::of(b"doc"),
        size: 4096,
        media_type: "text/plain".into(),
        source: SourceRef {
            holder: node,
            agent: AgentId::new("a1"),
            shard: "s1".into(),
            doc: "orbit".into(),
        },
        span: Some(Span { start: 18, end: 57 }),
    }
}

/// Representative envelope of each size class.
pub fn sample_envelope(node: NodeId, from: &str, to: &str, seq: u64, body: Body) -> Envelope {
    let sender = AgentId::new(from);
    Envelope {
        protocol_version: PROTOCOL_VERSION,
        id: MessageId::derive(&sender, 0, seq),
        correlation: (!matches!(
            &body,
            Body::Delegate(_) | Body::EvidenceRequest(_) | Body::Observation(_)
        ))
        .then(|| MessageId::derive(&AgentId::new(to), 0, seq)),
        task: TaskId::new("t1/9910a9a8"),
        sender: AgentAddr {
            agent: sender,
            node,
        },
        recipient: AgentId::new(to),
        origin_state: StateStamp {
            epoch: 0,
            offset: seq,
        },
        order: Ordering { seq, lamport: seq },
        sent_at_ms: 0,
        expires_at_ms: None,
        deadline_ms: None,
        body,
        latent: None,
    }
}

fn bodies(node: NodeId) -> Vec<(&'static str, Body)> {
    let fact = FactRequest {
        key: "orbit_altitude".into(),
        topic: "orbit".into(),
        query: "orbit altitude {mission_codename}".into(),
        needs: vec![Need {
            fact: "mission_codename".into(),
            value: ValueRule {
                after: "Mission ".into(),
                before: " is".into(),
            },
        }],
    };
    let brief = "Mission Kestrel is the codename for the relay satellite.";
    let payload = PayloadItem {
        fact: "mission_codename".into(),
        reference: EvidenceRef {
            span: Some(Span {
                start: 0,
                end: brief.len() as u64,
            }),
            ..sample_ref(node)
        },
        text: brief.into(),
    };
    vec![
        (
            "ack",
            Body::Ack(Ack {
                of: MessageId::derive(&AgentId::new("x"), 0, 1),
            }),
        ),
        (
            "finding",
            Body::Finding(Finding {
                fact: "orbit_altitude".into(),
                summary: "orbit_altitude: \"The orbit altitude of Kestrel is 412 km.\" [3fa2@s1/orbit[18..57]]".into(),
                refs: vec![sample_ref(node)],
            }),
        ),
        (
            "delegate",
            Body::Delegate(Delegate {
                question: "For task t1, find the orbit fact 'orbit_altitude' (query: orbit altitude {mission_codename}).".into(),
                facts: vec![fact.clone(); 4],
                depth_budget: 1,
                payload: vec![payload.clone()],
            }),
        ),
        (
            "evidence_request",
            Body::EvidenceRequest(EvidenceRequest {
                fact,
                max_refs: 4,
                payload: vec![payload],
            }),
        ),
        (
            "evidence_response",
            Body::EvidenceResponse(EvidenceResponse {
                fact: "orbit_altitude".into(),
                refs: vec![sample_ref(node)],
                unresolved: vec![],
            }),
        ),
        (
            "result",
            Body::Result(TaskResult {
                status: ResultStatus::Completed,
                summary: "1 of 1 facts resolved".into(),
                resolved: vec!["orbit_altitude".into()],
                unresolved: vec![],
            }),
        ),
        (
            "correction",
            Body::Correction(Correction {
                fact: "orbit_altitude".into(),
                supersedes: ContentHash::of(b"old"),
                replacement: vec![sample_ref(node)],
                reason: "source document changed (t1/fix12)".into(),
            }),
        ),
        (
            "progress",
            Body::Progress(Progress {
                key: "status".into(),
                permille: 0,
                note: "searching s1 for orbit_altitude".into(),
            }),
        ),
    ]
}

fn measure<T: Serialize + serde::de::DeserializeOwned>(
    name: &str,
    value: &T,
    iterations: usize,
) -> SerializationResult {
    let mut enc = Recorder::ns();
    let mut dec = Recorder::ns();
    let mut bytes = 0;
    for _ in 0..iterations {
        let t = Instant::now();
        let buf = postcard::to_stdvec(value).expect("encode");
        enc.add(t.elapsed());
        bytes = buf.len();
        let t = Instant::now();
        let back: T = postcard::from_bytes(&buf).expect("decode");
        dec.add(t.elapsed());
        std::hint::black_box(back);
    }
    SerializationResult {
        message: name.into(),
        bytes,
        encode: enc.dist(),
        decode: dec.dist(),
    }
}

/// postcard encode/decode of one envelope per body kind, plus artifact chunks of the
/// maximum (16 KiB) and a small size.
pub fn serialization(iterations: usize) -> Vec<SerializationResult> {
    let node = NodeId::local_named("bench");
    let mut out: Vec<SerializationResult> = bodies(node)
        .into_iter()
        .map(|(name, body)| {
            measure(
                name,
                &sample_envelope(node, "a0", "a1", 1, body),
                iterations,
            )
        })
        .collect();
    for (name, len) in [
        ("artifact_chunk_1k", 1024),
        ("artifact_chunk_16k", 16 * 1024),
    ] {
        out.push(measure(
            name,
            &ArtifactChunk::Data(vec![7u8; len]),
            iterations,
        ));
    }
    out
}

fn mailbox(node: &Node, agent: &str) -> Arc<Inbox> {
    node.attach_mailbox(AgentDescriptor {
        agent: AgentId::new(agent),
        node: node.id,
        role: "bench".into(),
        actor: crate::protocol::Actor::Worker,
        supervisor: None,
        responsibilities: vec![],
        holdings: vec![],
        available: true,
        load: 0,
    })
}

fn bench_node(
    name: &str,
    id: NodeId,
    transport: TransportLabel,
    inbox: InboxConfig,
    admission: Admission,
) -> anyhow::Result<Arc<Node>> {
    let mut cfg = NodeConfig::local(
        name,
        MeasurementLabel {
            transport,
            backend: BackendKind::DeterministicTest,
        },
    );
    cfg.id = id;
    cfg.inbox = inbox;
    cfg.admission = admission;
    Ok(Node::spawn(
        cfg,
        Arc::new(DeterministicTestBackend::default()),
    )?)
}

/// Round-trip latency of `Deliver` from `from` (on `sender`) to `to`, draining the target
/// inbox concurrently when it is local to this process.
pub async fn delivery_round_trip(
    sender: &Arc<Node>,
    from: &str,
    to: &str,
    target: NodeId,
    iterations: usize,
) -> anyhow::Result<Dist> {
    let client = if target == sender.id {
        sender.client()
    } else {
        sender
            .route_to(&target)
            .ok_or_else(|| anyhow::anyhow!("no route"))?
    };
    let mut rec = Recorder::us();
    for _ in 0..iterations {
        let seq = NEXT_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let env = Arc::new(sample_envelope(
            sender.id,
            from,
            to,
            seq,
            bodies(sender.id).swap_remove(1).1,
        ));
        let t = Instant::now();
        let status = client.rpc(Deliver { envelope: env }).await?;
        rec.add(t.elapsed());
        anyhow::ensure!(
            status == DeliveryStatus::Accepted,
            "unexpected status {status:?}"
        );
    }
    Ok(rec.dist())
}

fn spawn_drain(inbox: Arc<Inbox>) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        loop {
            inbox.recv().await;
        }
    })
}

#[allow(clippy::too_many_arguments)]
async fn throughput(
    sender: &Arc<Node>,
    receiver: &Node,
    from: &str,
    to: &str,
    rx: Arc<Inbox>,
    transport: TransportLabel,
    capacity: usize,
    opts: &BenchOptions,
) -> anyhow::Result<ThroughputResult> {
    let n = opts.throughput_messages;
    let (overloaded0, retries0) = (
        receiver.metrics.get(Counter::Overloaded),
        sender.metrics.get(Counter::Retries),
    );
    let start = Instant::now();
    let consumer = {
        let delay = opts.consumer_delay;
        tokio::spawn(async move {
            let mut wait = Recorder::us();
            let mut got = 0u64;
            let deadline = Instant::now() + Duration::from_secs(120);
            while got < n as u64 && Instant::now() < deadline {
                let Ok(q) = tokio::time::timeout(Duration::from_secs(5), rx.recv()).await else {
                    break;
                };
                wait.add(q.enqueued.elapsed());
                got += 1;
                if !delay.is_zero() {
                    tokio::time::sleep(delay).await;
                }
            }
            (got, wait.dist())
        })
    };
    let base = 1_000_000u64;
    let mut pending: std::collections::VecDeque<Arc<Envelope>> = (0..n as u64)
        .map(|i| {
            Arc::new(sample_envelope(
                sender.id,
                from,
                to,
                base + i,
                Body::Cancel(Cancel {
                    reason: "bench".into(),
                }),
            ))
        })
        .collect();
    while let Some(env) = pending.pop_front() {
        if let Err(env) = sender.enqueue(env) {
            pending.push_front(env);
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    }
    let (got, queue_wait) = consumer.await?;
    let seconds = start.elapsed().as_secs_f64();
    Ok(ThroughputResult {
        transport,
        messages: n as u64,
        received: got,
        lost: n as u64 - got,
        seconds,
        messages_per_second: got as f64 / seconds,
        overloaded: receiver.metrics.get(Counter::Overloaded) - overloaded0,
        retries: sender.metrics.get(Counter::Retries) - retries0,
        inbox_required_capacity: capacity,
        consumer_delay_us: opts.consumer_delay.as_micros() as u64,
        queue_wait,
    })
}

fn small_inbox(capacity: usize) -> InboxConfig {
    InboxConfig {
        required_capacity: capacity,
        retry_after_ms: 1,
        ..InboxConfig::default()
    }
}

/// Two nodes with their own Iroh endpoints on 127.0.0.1: `a` hosts `src`, `b` hosts
/// `dst` and `sink`.
struct LoopbackPair {
    a: Arc<Node>,
    b: Arc<Node>,
    endpoints: [iroh::Endpoint; 2],
    routers: [iroh::protocol::Router; 2],
}

impl LoopbackPair {
    async fn start(inbox: InboxConfig) -> anyhow::Result<Self> {
        let localhost = "127.0.0.1:0".parse()?;
        let (ka, kb) = (iroh::SecretKey::generate(), iroh::SecretKey::generate());
        let (ea, eb) = (
            bind_endpoint(ka, localhost).await?,
            bind_endpoint(kb, localhost).await?,
        );
        let (ida, idb) = (node_id(&ea.id()), node_id(&eb.id()));
        let admit = |p: NodeId| Admission {
            peers: [p].into_iter().collect(),
            controllers: Default::default(),
        };
        let a = bench_node(
            "a",
            ida,
            TransportLabel::LoopbackNetwork,
            inbox.clone(),
            admit(idb),
        )?;
        let b = bench_node("b", idb, TransportLabel::LoopbackNetwork, inbox, admit(ida))?;
        connect_peers(
            &a,
            &ea,
            &[PeerSpec {
                name: "b".into(),
                id: idb,
                addrs: vec![bound_addr(&eb)?],
                agents: vec![AgentId::new("dst"), AgentId::new("sink")],
            }],
        )?;
        connect_peers(
            &b,
            &eb,
            &[PeerSpec {
                name: "a".into(),
                id: ida,
                addrs: vec![bound_addr(&ea)?],
                agents: vec![AgentId::new("src")],
            }],
        )?;
        mailbox(&a, "src");
        let routers = [serve(ea.clone(), a.clone()), serve(eb.clone(), b.clone())];
        Ok(Self {
            a,
            b,
            endpoints: [ea, eb],
            routers,
        })
    }

    async fn stop(self) {
        for r in self.routers {
            r.shutdown().await.ok();
        }
        self.a.stop().await;
        self.b.stop().await;
        for e in self.endpoints {
            e.close().await;
        }
    }
}

/// Fetch latency of artifacts of each size held by `holder`, fetched by `fetcher`.
async fn fetches(
    fetcher: &Node,
    holder: &Node,
    transport: TransportLabel,
    opts: &BenchOptions,
) -> anyhow::Result<Vec<FetchResult>> {
    let mut out = Vec::new();
    for &size in &opts.fetch_sizes {
        let bytes: Vec<u8> = (0..size).map(|i| (i % 251) as u8).collect();
        let reference = EvidenceRef {
            hash: holder.artifacts.put("application/octet-stream", bytes),
            size,
            media_type: "application/octet-stream".into(),
            source: SourceRef {
                holder: holder.id,
                agent: AgentId::new("dst"),
                shard: "bench".into(),
                doc: format!("blob-{size}"),
            },
            span: None,
        };
        let me = AgentId::new("src");
        fetcher
            .fetch_artifact(&me, &reference)
            .await
            .map_err(anyhow::Error::msg)?;
        let mut rec = Recorder::us();
        let rounds = (opts.iterations / 10).clamp(20, 200);
        for _ in 0..rounds {
            let t = Instant::now();
            let got = fetcher
                .fetch_artifact(&me, &reference)
                .await
                .map_err(anyhow::Error::msg)?;
            rec.add(t.elapsed());
            anyhow::ensure!(got.len() as u64 == size, "short fetch");
        }
        out.push(FetchResult {
            transport,
            bytes: size,
            chunks: size.div_ceil(fetcher.limits.max_chunk_bytes as u64),
            fetch: rec.dist(),
        });
    }
    Ok(out)
}

/// Local (irpc channel) and Iroh-loopback: delivery round trip, backpressure sweep over
/// inbox capacities, artifact fetches.
pub async fn transports(
    opts: &BenchOptions,
) -> anyhow::Result<(Vec<DeliveryResult>, Vec<ThroughputResult>, Vec<FetchResult>)> {
    let mut delivery = Vec::new();
    let mut tput = Vec::new();
    let mut fetch = Vec::new();

    // Local: one node, mailboxes on it.
    {
        let node = bench_node(
            "local",
            NodeId::local_named("bench-local"),
            TransportLabel::LocalProcess,
            InboxConfig::default(),
            Admission::default(),
        )?;
        mailbox(&node, "src");
        let dst = mailbox(&node, "dst");
        let drain = spawn_drain(dst);
        delivery.push(DeliveryResult {
            transport: TransportLabel::LocalProcess,
            round_trip: delivery_round_trip(&node, "src", "dst", node.id, opts.iterations).await?,
        });
        drain.abort();
        fetch.extend(fetches(&node, &node, TransportLabel::LocalProcess, opts).await?);
        node.stop().await;
    }
    for &cap in &opts.inbox_capacities {
        let node = bench_node(
            "local",
            NodeId::local_named("bench-local"),
            TransportLabel::LocalProcess,
            small_inbox(cap),
            Admission::default(),
        )?;
        mailbox(&node, "src");
        let sink = mailbox(&node, "sink");
        tput.push(
            throughput(
                &node,
                &node,
                "src",
                "sink",
                sink,
                TransportLabel::LocalProcess,
                cap,
                opts,
            )
            .await?,
        );
        node.stop().await;
    }

    // Iroh loopback.
    {
        let pair = LoopbackPair::start(InboxConfig::default()).await?;
        let dst = mailbox(&pair.b, "dst");
        let drain = spawn_drain(dst);
        // Warm up the connection so the first sample does not include the handshake.
        delivery_round_trip(&pair.a, "src", "dst", pair.b.id, 10).await?;
        delivery.push(DeliveryResult {
            transport: TransportLabel::LoopbackNetwork,
            round_trip: delivery_round_trip(&pair.a, "src", "dst", pair.b.id, opts.iterations)
                .await?,
        });
        drain.abort();
        fetch.extend(fetches(&pair.a, &pair.b, TransportLabel::LoopbackNetwork, opts).await?);
        pair.stop().await;
    }
    for &cap in &opts.inbox_capacities {
        let pair = LoopbackPair::start(small_inbox(cap)).await?;
        let sink = mailbox(&pair.b, "sink");
        tput.push(
            throughput(
                &pair.a,
                &pair.b,
                "src",
                "sink",
                sink,
                TransportLabel::LoopbackNetwork,
                cap,
                opts,
            )
            .await?,
        );
        pair.stop().await;
    }
    Ok((delivery, tput, fetch))
}

pub async fn ingest(
    agents: usize,
    events_per_agent: usize,
    iterations: usize,
) -> anyhow::Result<IngestResult> {
    let backend = DeterministicTestBackend::default();
    let ids: Vec<ModelAgent> = (0..agents)
        .map(|i| ModelAgent::new(format!("a{i}")))
        .collect();
    for a in &ids {
        backend.init_state(a, 0).await?;
    }
    let mut rec = Recorder::us();
    let text =
        "from a1 task t1/9910a9a8: orbit_altitude: \"The orbit altitude of Kestrel is 412 km.\"";
    let start = Instant::now();
    for it in 0..iterations {
        let batches: Vec<IngestBatch> = ids
            .iter()
            .map(|a| IngestBatch {
                agent: a.clone(),
                events: (0..events_per_agent)
                    .map(|j| IngestEvent {
                        offset: (it * events_per_agent + j) as u64,
                        kind: "msg.finding".into(),
                        text: text.into(),
                        latent: None,
                    })
                    .collect(),
            })
            .collect();
        let t = Instant::now();
        for r in backend.ingest(&batches).await? {
            r?;
        }
        rec.add(t.elapsed());
    }
    let total = (agents * events_per_agent * iterations) as f64;
    Ok(IngestResult {
        agents,
        events_per_agent,
        per_call: rec.dist(),
        events_per_second: total / start.elapsed().as_secs_f64(),
    })
}

pub async fn decision(iterations: usize) -> anyhow::Result<DecisionResult> {
    let backend = DeterministicTestBackend::default();
    let me = AgentId::new("a0");
    backend.init_state(&me, 0).await?;
    let policy = DecisionPolicy::default();
    let facts = crate::scenario::cooperative(4, 7).tasks[0].spec().facts;
    let task = Task::new(
        TaskId::new("t1"),
        TaskOrigin::Root,
        "Prepare the launch brief".into(),
        "{mission_codename}".into(),
        facts.into_iter().collect::<Vec<FactSpec>>(),
        2,
    );
    let view = AgentView::worker(
        me.clone(),
        vec!["mission".into()],
        true,
        vec![AgentDescriptor {
            agent: AgentId::new("a1"),
            node: NodeId::local_named("n"),
            role: "orbital".into(),
            actor: crate::protocol::Actor::Worker,
            supervisor: None,
            responsibilities: vec!["orbit".into()],
            holdings: vec!["orbit".into()],
            available: true,
            load: 0,
        }],
    );
    let mut rec = Recorder::us();
    let mut candidates = 0;
    for _ in 0..iterations {
        let snap = backend.snapshot(&me).await?;
        let t = Instant::now();
        let d = policy.decide(&backend, &snap, &task, &view).await?;
        rec.add(t.elapsed());
        candidates = d.candidates.len();
        backend.release(snap.id).await?;
    }
    Ok(DecisionResult {
        candidates,
        decide: rec.dist(),
    })
}

pub async fn run(opts: &BenchOptions) -> anyhow::Result<BenchReport> {
    let (delivery, throughput, fetch) = transports(opts).await?;
    let mut ingests = Vec::new();
    for &(agents, events) in &opts.ingest_grid {
        ingests.push(ingest(agents, events, opts.iterations.min(500)).await?);
    }
    Ok(BenchReport {
        backend: BackendKind::DeterministicTest,
        note: "deterministic-test backend (no ML): ingest/decision numbers measure runtime overhead only".into(),
        serialization: serialization(opts.iterations),
        delivery,
        throughput,
        ingest: ingests,
        decision: Some(decision(opts.iterations).await?),
        fetch,
    })
}

/// Delivery benchmark from a node started from config (`from` = its bench mailbox) to a
/// remote node's bench mailbox (`to`), e.g. between two hosts.
pub async fn remote(
    node: &Arc<Node>,
    from: &str,
    to: &str,
    target: NodeId,
    transport: TransportLabel,
    opts: &BenchOptions,
) -> anyhow::Result<BenchReport> {
    delivery_round_trip(node, from, to, target, 5).await?;
    let rt = delivery_round_trip(node, from, to, target, opts.iterations).await?;
    Ok(BenchReport {
        backend: node.backend.info().kind,
        note: format!("remote delivery {} -> {} ({})", from, to, transport.label()),
        serialization: serialization(opts.iterations),
        delivery: vec![DeliveryResult {
            transport,
            round_trip: rt,
        }],
        throughput: vec![],
        ingest: vec![],
        decision: None,
        fetch: vec![],
    })
}

/// Mailbox id used for benchmarks on node `name`.
pub fn bench_agent(name: &str) -> String {
    format!("bench@{name}")
}

/// Keeps `inbox` drained (bench sink on a running node).
pub fn drain_forever(inbox: Arc<Inbox>) -> tokio::task::JoinHandle<()> {
    spawn_drain(inbox)
}

pub fn attach_bench_mailbox(node: &Node, name: &str) -> Arc<Inbox> {
    mailbox(node, &bench_agent(name))
}

#[cfg(test)]
mod tests {
    //! Pins the recorder's zero-duration floor (issue #61 sweep: `v.max(1)` had no test).
    use super::*;

    #[test]
    fn a_zero_duration_is_recorded_in_the_lowest_bucket_not_zero() {
        let mut rec = Recorder::us();
        rec.add(Duration::ZERO);
        rec.add(Duration::from_micros(5));
        let d = rec.dist();
        assert_eq!(d.n, 2);
        assert_eq!(
            d.p50, 1,
            "a zero duration must land on the histogram's lowest bucket"
        );
        assert!(d.max >= 5);
    }
}

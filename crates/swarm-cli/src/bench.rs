//! `swarm bench`: local suite, or delivery to a remote node from a node config.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::Context;
use clap::{Args, Subcommand};
use swarm_core::bench::{self, BenchOptions, BenchReport};
use swarm_core::deploy::{self, LaunchSpec, NodeFileConfig, load_key, read_toml, resolve};
use swarm_core::policy::DecisionPolicy;
use swarm_core::transport::bind_endpoint;
use swarm_model::DeterministicTestBackend;

#[derive(Args)]
pub struct BenchArgs {
    #[command(subcommand)]
    mode: Option<BenchMode>,
    #[arg(long, global = true, default_value_t = 2000)]
    iterations: usize,
    /// Messages in the backpressure/throughput run.
    #[arg(long, global = true, default_value_t = 2000)]
    messages: usize,
    /// Required-message inbox capacities for the backpressure sweep (comma list; small =
    /// more backpressure).
    #[arg(long, global = true, value_delimiter = ',', default_value = "8,32,128")]
    inbox_capacity: Vec<usize>,
    /// Simulated consumer cost per message in the throughput run.
    #[arg(long, global = true, default_value_t = 50)]
    consumer_delay_us: u64,
    /// Write the JSON report here (`-` for stdout).
    #[arg(long, global = true)]
    json: Option<String>,
}

#[derive(Subcommand)]
enum BenchMode {
    /// Deliver from this host's node config (`bench@<name>`) to a running peer's
    /// `bench@<target>` mailbox (e.g. across hosts). Scenario agents are not started.
    Network {
        #[arg(long)]
        config: PathBuf,
        /// Peer name from the config.
        #[arg(long)]
        target: String,
    },
}

fn print(report: &BenchReport) {
    println!(
        "== swarm bench | backend: {} | {} ==",
        report.backend.label(),
        report.note
    );
    println!("-- serialization (postcard, no transport)");
    for s in &report.serialization {
        println!(
            "serialize {:<18} {:>6} B  encode p50={}ns p95={}ns p99={}ns  decode p50={}ns p95={}ns p99={}ns",
            s.message,
            s.bytes,
            s.encode.p50,
            s.encode.p95,
            s.encode.p99,
            s.decode.p50,
            s.decode.p95,
            s.decode.p99
        );
    }
    println!("-- transport (Deliver round trip, receiver drained)");
    for d in &report.delivery {
        let r = &d.round_trip;
        println!(
            "deliver   {:<17} rtt n={} p50={}us p95={}us p99={}us max={}us",
            d.transport.label(),
            r.n,
            r.p50,
            r.p95,
            r.p99,
            r.max
        );
    }
    println!("-- queueing under backpressure (inbox capacity sweep)");
    for t in &report.throughput {
        println!(
            "backpressure {:<17} inbox_cap={:<4} {}/{} delivered (lost {}) {:.0} msg/s overloaded={} retries={} queue_wait p50={}us p95={}us p99={}us",
            t.transport.label(),
            t.inbox_required_capacity,
            t.received,
            t.messages,
            t.lost,
            t.messages_per_second,
            t.overloaded,
            t.retries,
            t.queue_wait.p50,
            t.queue_wait.p95,
            t.queue_wait.p99
        );
    }
    println!("-- artifact fetch (FetchArtifact stream + verification)");
    for f in &report.fetch {
        println!(
            "fetch     {:<17} {:>8} B {:>3} chunks  p50={}us p95={}us p99={}us",
            f.transport.label(),
            f.bytes,
            f.chunks,
            f.fetch.p50,
            f.fetch.p95,
            f.fetch.p99
        );
    }
    println!("-- ingestion (one multi-agent ingest call)");
    for i in &report.ingest {
        println!(
            "ingest    {:>2} agents x {:>2} events/call: p50={}us p95={}us p99={}us ({:.0} events/s)",
            i.agents,
            i.events_per_agent,
            i.per_call.p50,
            i.per_call.p95,
            i.per_call.p99,
            i.events_per_second
        );
    }
    if let Some(d) = &report.decision {
        println!("-- decision (snapshot read + score)");
        println!(
            "decision  {} candidates: p50={}us p95={}us p99={}us",
            d.candidates, d.decide.p50, d.decide.p95, d.decide.p99
        );
    }
}

async fn network(config: &Path, target: &str, opts: &BenchOptions) -> anyhow::Result<BenchReport> {
    let cfg: NodeFileConfig = read_toml(config)?;
    let base = config.parent().unwrap_or(Path::new("."));
    let secret = load_key(&resolve(base, &cfg.secret_key_file))?;
    let peers = cfg
        .peers
        .iter()
        .map(|p| p.spec(base))
        .collect::<anyhow::Result<Vec<_>>>()?;
    let target_peer = peers
        .iter()
        .find(|p| p.name == target)
        .with_context(|| format!("peer {target} not in config"))?
        .clone();
    let net = deploy::launch(LaunchSpec {
        name: cfg.name.clone(),
        endpoint: bind_endpoint(secret, cfg.listen).await?,
        agents: vec![],
        peers,
        controllers: cfg.controller_ids(base)?,
        scenario: cfg.scenario.load(base)?,
        backend: Arc::new(DeterministicTestBackend::default()),
        policy: Arc::new(DecisionPolicy::default()),
        transport: cfg.transport,
        data_dir: None,
        trace_jsonl: None,
        environment_timeout: Duration::ZERO,
        durability: cfg.durability,
        checkpoint_every: cfg.checkpoint_every,
        limits: cfg.limits.clone(),
        latent_k: cfg.latent_k,
        inbox: cfg.inbox.clone(),
        interventions: Default::default(),
        budget: None,
        request_timeout: Duration::from_millis(cfg.request_timeout_ms),
        ingest_window: Duration::ZERO,
        decision_tick: Duration::ZERO,
        ingest_timeout: Duration::from_millis(cfg.ingest_timeout_ms),
        growth: cfg.growth.clone(),
        sensorium: false,
        cases: None,
        environment: None,
        shared_db: None,
        packet_notes: false,
        max_packet_notes: swarm_core::node::DEFAULT_MAX_PACKET_NOTES,
        claims: None,
        max_proposal_idle: 3,
    })
    .await?;
    bench::drain_forever(bench::attach_bench_mailbox(&net.node, &cfg.name));
    let deadline = Instant::now() + Duration::from_secs(30);
    while !net.node.peers_ready() {
        anyhow::ensure!(
            Instant::now() < deadline,
            "peer {target} did not answer Hello"
        );
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    let report = bench::remote(
        &net.node,
        &bench::bench_agent(&cfg.name),
        &bench::bench_agent(target),
        target_peer.id,
        cfg.transport,
        opts,
    )
    .await;
    net.stop().await;
    report
}

pub async fn run(args: BenchArgs) -> anyhow::Result<()> {
    let opts = BenchOptions {
        iterations: args.iterations,
        throughput_messages: args.messages,
        inbox_capacities: args.inbox_capacity.clone(),
        consumer_delay: Duration::from_micros(args.consumer_delay_us),
        ..BenchOptions::default()
    };
    let report = match &args.mode {
        None => bench::run(&opts).await?,
        Some(BenchMode::Network { config, target }) => network(config, target, &opts).await?,
    };
    if args.json.as_deref() != Some("-") {
        print(&report);
    }
    if let Some(dest) = &args.json {
        crate::write_json(dest, &report)?;
    }
    Ok(())
}

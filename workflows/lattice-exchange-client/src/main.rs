//! rsi-lab first-user consumer for Lattice's durable workflow exchange.
//!
//! Why this exists: `lattice run <workflow>` executes every effectful node
//! (shell / http / file) under `UnavailableRunContextSource`, so all effects
//! fail closed (`AuthorityUnavailable`). The only documented way to execute a
//! saved effectful workflow is `lattice workflow-exchange serve` with an
//! operator-written handler profile whose route uses
//! `effect_authority = "route_exact"`, plus a consumer that speaks the bounded
//! Unix transport. Lattice ships no consumer CLI, so this is a ~300-line one
//! built only on the MIT-licensed `lattice-workflow-contract` /
//! `lattice-workflow-transport` crates.
//!
//! Subcommands:
//!
//! ```text
//! rsi-lattice-exchange-client profile \
//!     --workflow-json <exported.json> --revision b3:<hex> \
//!     --socket /abs/path.sock --uid <uid> --out <profile.ncl>
//! rsi-lattice-exchange-client run \
//!     --workflow-json <exported.json> --socket /abs/path.sock --uid <uid> \
//!     --seed <unique-run-seed> [--timeout-secs 900] [--poll-ms 200]
//! ```
//!
//! `--workflow-json` must be the JSON form of `lattice export <name>` (i.e. the
//! *stored* workflow with Lattice's renumbered node/port IDs), so the route's
//! node map and edge set match `workflow_facts` exactly.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Duration;
use std::time::Instant;

use lattice_workflow_contract::BLAKE3_PREFIX;
use lattice_workflow_contract::CapabilityProfile;
use lattice_workflow_contract::ContractLimits;
use lattice_workflow_contract::ControlCapabilities;
use lattice_workflow_contract::EffectClass;
use lattice_workflow_contract::ExecutionObservation;
use lattice_workflow_contract::GRAPH_SCHEMA;
use lattice_workflow_contract::Identity;
use lattice_workflow_contract::Label;
use lattice_workflow_contract::ObservationPolicy;
use lattice_workflow_contract::PROFILE_SCHEMA;
use lattice_workflow_contract::REQUEST_SCHEMA;
use lattice_workflow_contract::RequestedControls;
use lattice_workflow_contract::SourceValue;
use lattice_workflow_contract::WorkflowAccepted;
use lattice_workflow_contract::WorkflowEdge;
use lattice_workflow_contract::WorkflowGraph;
use lattice_workflow_contract::WorkflowNode;
use lattice_workflow_contract::WorkflowRequest;
use lattice_workflow_transport::ExchangeCommand;
use lattice_workflow_transport::ExchangeResponse;
use lattice_workflow_transport::ExchangeResult;
use lattice_workflow_transport::ExchangeSuccess;
use lattice_workflow_transport::PeerPolicy;
use lattice_workflow_transport::TRANSPORT_PROFILE_SCHEMA;
use lattice_workflow_transport::TransportLimits;
use lattice_workflow_transport::TransportProfile;
use lattice_workflow_transport::UnixClient;
use lattice_workflow_transport::UnixEndpoint;
use lattice_workflow_transport::new_request;
use serde_json::Value;
use serde_json::json;

const DOMAIN: &str = "rsi-lab.lattice-first-user.v1";
const PLATFORM: &str = "linux-x86_64";
const ADAPTER: &str = "lattice-local";
const MAX_NODES: u32 = 256;
const MAX_EDGES: u32 = 1_024;
const MAX_LOG_REFS: u32 = 256;
const MAX_LOG_READ: u64 = 65_536;
const MAX_LOG_TOTAL: u64 = 1_048_576;
const FRAME_BYTES: u32 = 4_194_304;
const LOG_BYTES: u32 = 65_536;
const CONNECTIONS: u32 = 8_192;
const DEADLINE_MS: u64 = 60_000;
const ACTIVE_EXECUTIONS: u32 = 1;

/// Lattice-side handler profile non-claims (`lattice.workflow-exchange-handler-profile.v1`).
/// These are protocol constants from the AGPL root crate; we restate them as data.
const HANDLER_NON_CLAIMS: [&str; 5] = [
    "handler admission does not prove workflow correctness",
    "route authority does not prove host confinement",
    "execution observation does not prove an external effect succeeded",
    "peer identity does not prove peer intent",
    "handler checks do not establish release readiness",
];

fn b3(parts: &[&str]) -> Identity {
    let mut hasher = blake3::Hasher::new();
    hasher.update(DOMAIN.as_bytes());
    for part in parts {
        hasher.update(&(part.len() as u64).to_le_bytes());
        hasher.update(part.as_bytes());
    }
    Identity::new(format!("{BLAKE3_PREFIX}{}", hasher.finalize().to_hex())).expect("blake3 hex is a valid identity")
}

fn label(value: &str) -> Result<Label, String> {
    Label::new(value.to_string()).map_err(|_| format!("invalid contract label {value:?}"))
}

fn slug(value: &str) -> String {
    let mut out = String::new();
    for ch in value.chars() {
        let c = ch.to_ascii_lowercase();
        if c.is_ascii_lowercase() || c.is_ascii_digit() {
            out.push(c);
        } else if !out.ends_with('-') {
            out.push('-');
        }
    }
    out.trim_matches('-').chars().take(96).collect()
}

struct RouteNodeSpec {
    request_node_id: Label,
    operation_identity: Identity,
    workflow_node_id: u64,
}

struct Built {
    workflow_name: String,
    contract: CapabilityProfile,
    graph: WorkflowGraph,
    route_nodes: Vec<RouteNodeSpec>,
}

fn build(workflow: &Value) -> Result<Built, String> {
    let workflow_name = workflow["meta"]["name"].as_str().ok_or("workflow.meta.name missing")?.to_string();
    let nodes = workflow["nodes"].as_array().ok_or("workflow.nodes missing")?;
    let configs = workflow["configs"].as_array().ok_or("workflow.configs missing")?;
    let edges = workflow["edges"].as_array().ok_or("workflow.edges missing")?;

    let mut config_by_node: BTreeMap<u64, &Value> = BTreeMap::new();
    for config in configs {
        let id = config["node_id"].as_u64().ok_or("config.node_id missing")?;
        config_by_node.insert(id, config);
    }

    let mut port_owner: BTreeMap<u64, u64> = BTreeMap::new();
    let mut request_ids: BTreeMap<u64, Label> = BTreeMap::new();
    let mut graph_nodes = Vec::new();
    let mut route_nodes = Vec::new();
    let mut kinds = std::collections::BTreeSet::new();
    for node in nodes {
        let id = node["id"].as_u64().ok_or("node.id missing")?;
        let node_label = node["label"].as_str().unwrap_or("node");
        for key in ["input_ports", "output_ports"] {
            for port in node[key].as_array().into_iter().flatten() {
                let port_id = port["id"].as_u64().ok_or("port.id missing")?;
                port_owner.insert(port_id, id);
            }
        }
        let config = config_by_node.get(&id).ok_or_else(|| format!("node {id} has no config"))?;
        let kind = config["kind"].as_str().unwrap_or("shell").to_string();
        kinds.insert(kind.clone());
        // Zero-padded index keeps lexicographic contract order == Lattice node order.
        let request_id = label(&format!("{id:03}-{}", slug(node_label)))?;
        let config_canonical = serde_json::to_string(config).map_err(|e| e.to_string())?;
        let operation_identity = b3(&["operation", &workflow_name, request_id.as_str(), &config_canonical]);
        graph_nodes.push(WorkflowNode {
            id: request_id.clone(),
            kind: label(&kind)?,
            effect_class: EffectClass::Custom,
            adapter_kind: label(ADAPTER)?,
            operation_identity: operation_identity.clone(),
        });
        route_nodes.push(RouteNodeSpec { request_node_id: request_id.clone(), operation_identity, workflow_node_id: id });
        request_ids.insert(id, request_id);
    }
    graph_nodes.sort_by(|a, b| a.id.cmp(&b.id));
    route_nodes.sort_by(|a, b| a.request_node_id.cmp(&b.request_node_id));

    let mut graph_edges = std::collections::BTreeSet::new();
    for edge in edges {
        let source_port = edge["source"].as_u64().ok_or("edge.source missing")?;
        let target_port = edge["target"].as_u64().ok_or("edge.target missing")?;
        let source = port_owner.get(&source_port).ok_or_else(|| format!("edge source port {source_port} unknown"))?;
        let target = port_owner.get(&target_port).ok_or_else(|| format!("edge target port {target_port} unknown"))?;
        graph_edges.insert(WorkflowEdge { source: request_ids[source].clone(), target: request_ids[target].clone() });
    }

    let contract = CapabilityProfile {
        schema: PROFILE_SCHEMA.to_string(),
        graph_schema: GRAPH_SCHEMA.to_string(),
        platforms: vec![label(PLATFORM)?],
        node_kinds: kinds.iter().map(|k| label(k)).collect::<Result<Vec<_>, _>>()?,
        effect_classes: vec![EffectClass::Custom],
        adapter_kinds: vec![label(ADAPTER)?],
        controls: ControlCapabilities { cancel: true, pause: false, resume: false },
        limits: ContractLimits {
            maximum_nodes: MAX_NODES,
            maximum_edges: MAX_EDGES,
            maximum_log_references: MAX_LOG_REFS,
            maximum_log_read_bytes: MAX_LOG_READ,
            maximum_total_log_bytes: MAX_LOG_TOTAL,
        },
        non_claims: lattice_workflow_contract::REQUIRED_NON_CLAIMS.map(str::to_string).to_vec(),
    };
    let mut graph = WorkflowGraph {
        schema: GRAPH_SCHEMA.to_string(),
        identity: b3(&["placeholder"]),
        nodes: graph_nodes,
        edges: graph_edges.into_iter().collect(),
    };
    graph.identity = lattice_workflow_contract::graph_identity(&graph);
    Ok(Built { workflow_name, contract, graph, route_nodes })
}

fn transport(uid: u32) -> TransportProfile {
    TransportProfile {
        schema: TRANSPORT_PROFILE_SCHEMA.to_string(),
        limits: TransportLimits {
            maximum_frame_bytes: FRAME_BYTES,
            maximum_log_bytes: LOG_BYTES,
            maximum_connections: CONNECTIONS,
            read_deadline_milliseconds: DEADLINE_MS,
            write_deadline_milliseconds: DEADLINE_MS,
        },
        peers: PeerPolicy { allowed_user_ids: vec![uid] },
        non_claims: lattice_workflow_transport::REQUIRED_NON_CLAIMS.map(str::to_string).to_vec(),
    }
}

fn request(built: &Built, seed: &str) -> WorkflowRequest {
    let mut request = WorkflowRequest {
        schema: REQUEST_SCHEMA.to_string(),
        identity: b3(&["placeholder"]),
        idempotency_key: b3(&["idempotency", &built.workflow_name, seed]),
        profile_identity: lattice_workflow_contract::profile_identity(&built.contract),
        platform: Label::new(PLATFORM.to_string()).expect("static label"),
        // Lattice #50b: non-Kiln consumers bind `kiln: None` and a plain
        // `consumer_ref` instead of forging Kiln linkage hashes.
        kiln: None,
        consumer_ref: Some(
            SourceValue::new(format!("rsi-lab:{}:{seed}", built.workflow_name))
                .expect("rsi-lab consumer_ref is a valid SourceValue"),
        ),
        source: None,
        graph: built.graph.clone(),
        controls: RequestedControls { cancel: true, pause: false, resume: false },
        observation: ObservationPolicy {
            maximum_log_references: MAX_LOG_REFS,
            maximum_log_read_bytes: MAX_LOG_READ,
            maximum_total_log_bytes: MAX_LOG_TOTAL,
        },
    };
    request.identity = lattice_workflow_contract::request_identity(&request);
    request
}

fn parse_args(args: &[String]) -> Result<BTreeMap<String, String>, String> {
    let mut map = BTreeMap::new();
    let mut iter = args.iter();
    while let Some(key) = iter.next() {
        let name = key.strip_prefix("--").ok_or_else(|| format!("unexpected argument {key:?}"))?;
        let value = iter.next().ok_or_else(|| format!("--{name} needs a value"))?;
        map.insert(name.to_string(), value.clone());
    }
    Ok(map)
}

fn required<'a>(args: &'a BTreeMap<String, String>, key: &str) -> Result<&'a str, String> {
    args.get(key).map(String::as_str).ok_or_else(|| format!("missing --{key}"))
}

fn load_workflow(args: &BTreeMap<String, String>) -> Result<Value, String> {
    let path = PathBuf::from(required(args, "workflow-json")?);
    let text = std::fs::read_to_string(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("parse {}: {e}", path.display()))
}

fn cmd_profile(args: &BTreeMap<String, String>) -> Result<(), String> {
    let built = build(&load_workflow(args)?)?;
    let revision = required(args, "revision")?;
    let revision = if revision.starts_with(BLAKE3_PREFIX) { revision.to_string() } else { format!("{BLAKE3_PREFIX}{revision}") };
    Identity::new(revision.clone()).map_err(|_| format!("invalid --revision {revision}"))?;
    let uid: u32 = required(args, "uid")?.parse().map_err(|_| "invalid --uid")?;
    let socket = required(args, "socket")?;
    let profile = json!({
        "schema": "lattice.workflow-exchange-handler-profile.v1",
        "socket_path": socket,
        "transport": serde_json::to_value(transport(uid)).map_err(|e| e.to_string())?,
        "maximum_active_executions": ACTIVE_EXECUTIONS,
        "routes": [{
            "profile_identity": lattice_workflow_contract::profile_identity(&built.contract).as_str(),
            "graph_identity": built.graph.identity.as_str(),
            "workflow_name": built.workflow_name,
            "workflow_revision": revision,
            "effect_authority": "route_exact",
            "source_binding": "unavailable",
            "nodes": built.route_nodes.iter().map(|n| json!({
                "request_node_id": n.request_node_id.as_str(),
                "operation_identity": n.operation_identity.as_str(),
                "workflow_node_id": n.workflow_node_id,
            })).collect::<Vec<_>>(),
        }],
        "non_claims": HANDLER_NON_CLAIMS,
    });
    // NOTE: JSON is *not* Nickel (`"k": v` parses as a contract annotation), and
    // `workflow-exchange serve` only accepts Nickel, so render Nickel syntax.
    let out = PathBuf::from(required(args, "out")?);
    let mut text = String::from("# Generated by rsi-lattice-exchange-client (rsi-lab first-user Lattice workflows)\n");
    to_nickel(&profile, 0, &mut text)?;
    text.push('\n');
    std::fs::write(&out, text).map_err(|e| format!("write {}: {e}", out.display()))?;
    println!(
        "{}",
        json!({"profile": out.display().to_string(), "workflow": built.workflow_name,
               "nodes": built.route_nodes.len(), "edges": built.graph.edges.len(),
               "graph_identity": built.graph.identity.as_str()})
    );
    Ok(())
}

/// Render a JSON value as an equivalent Nickel expression.
fn to_nickel(value: &Value, indent: usize, out: &mut String) -> Result<(), String> {
    let pad = "  ".repeat(indent + 1);
    let close = "  ".repeat(indent);
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => out.push_str(&n.to_string()),
        Value::String(s) => {
            if s.contains("%{") {
                return Err(format!("refusing to emit Nickel string with interpolation marker: {s:?}"));
            }
            out.push_str(&serde_json::to_string(s).map_err(|e| e.to_string())?);
        }
        Value::Array(items) => {
            out.push_str("[\n");
            for item in items {
                out.push_str(&pad);
                to_nickel(item, indent + 1, out)?;
                out.push_str(",\n");
            }
            out.push_str(&close);
            out.push(']');
        }
        Value::Object(map) => {
            out.push_str("{\n");
            for (key, item) in map {
                out.push_str(&pad);
                out.push_str(key);
                out.push_str(" = ");
                to_nickel(item, indent + 1, out)?;
                out.push_str(",\n");
            }
            out.push_str(&close);
            out.push('}');
        }
    }
    Ok(())
}

fn success(response: ExchangeResponse) -> Result<ExchangeSuccess, String> {
    match response.result {
        ExchangeResult::Success(success) => Ok(*success),
        ExchangeResult::Rejected(rejection) => Err(format!("exchange rejected: {rejection:?}")),
    }
}

fn observation_json(observation: &ExecutionObservation, elapsed: Duration) -> Value {
    json!({
        "state": observation.state,
        "terminal": observation.terminal,
        "successful": observation.successful,
        "sequence": observation.sequence,
        "workflow_identity": observation.workflow_identity.as_str(),
        "execution_identity": observation.execution_identity.as_str(),
        "receipt_identity": observation.receipt_identity.as_ref().map(Identity::as_str),
        "elapsed_ms": elapsed.as_millis() as u64,
        "nodes": observation.nodes.iter().map(|n| json!({
            "node_id": n.node_id.as_str(), "state": n.state, "successful": n.successful,
        })).collect::<Vec<_>>(),
    })
}

fn cmd_run(args: &BTreeMap<String, String>) -> Result<bool, String> {
    let built = build(&load_workflow(args)?)?;
    let uid: u32 = required(args, "uid")?.parse().map_err(|_| "invalid --uid")?;
    let socket = PathBuf::from(required(args, "socket")?);
    let seed = required(args, "seed")?;
    let timeout = Duration::from_secs(args.get("timeout-secs").map_or(Ok(900), |v| v.parse()).map_err(|_| "bad --timeout-secs")?);
    let poll = Duration::from_millis(args.get("poll-ms").map_or(Ok(200), |v| v.parse()).map_err(|_| "bad --poll-ms")?);
    let transport = transport(uid);
    let client = UnixClient::new(UnixEndpoint { socket_path: &socket, profile: &transport });
    let request = request(&built, seed);
    let started = Instant::now();

    let dispatch = new_request(ExchangeCommand::Dispatch { profile: built.contract.clone(), request: request.clone() })
        .map_err(|e| format!("dispatch envelope: {e:?}"))?;
    let accepted: WorkflowAccepted = match success(client.exchange(&dispatch).map_err(|e| format!("dispatch transport: {e:?}"))?)? {
        ExchangeSuccess::Accepted(accepted) => accepted,
        other => return Err(format!("unexpected dispatch response: {other:?}")),
    };
    let observe = new_request(ExchangeCommand::Observe {
        profile: built.contract.clone(),
        request: request.clone(),
        accepted: accepted.clone(),
    })
    .map_err(|e| format!("observe envelope: {e:?}"))?;
    loop {
        let observation = match success(client.exchange(&observe).map_err(|e| format!("observe transport: {e:?}"))?)? {
            ExchangeSuccess::Observation(observation) => observation,
            other => return Err(format!("unexpected observe response: {other:?}")),
        };
        if observation.terminal || started.elapsed() > timeout {
            let mut out = observation_json(&observation, started.elapsed());
            out["workflow"] = json!(built.workflow_name);
            out["request_identity"] = json!(request.identity.as_str());
            out["timed_out"] = json!(!observation.terminal);
            println!("{out}");
            return Ok(observation.terminal && observation.successful);
        }
        std::thread::sleep(poll);
    }
}

fn main() -> ExitCode {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let Some((command, rest)) = argv.split_first() else {
        eprintln!("usage: rsi-lattice-exchange-client <profile|run> --key value ...");
        return ExitCode::from(2);
    };
    let args = match parse_args(rest) {
        Ok(args) => args,
        Err(error) => {
            eprintln!("error: {error}");
            return ExitCode::from(2);
        }
    };
    let result = match command.as_str() {
        "profile" => cmd_profile(&args).map(|()| true),
        "run" => cmd_run(&args),
        other => Err(format!("unknown subcommand {other:?}")),
    };
    match result {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(1),
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::from(2)
        }
    }
}

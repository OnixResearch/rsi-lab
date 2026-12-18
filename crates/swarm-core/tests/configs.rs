//! The checked-in example deployment (`configs/two-node`) and evaluation suite
//! (`configs/eval/suite-v2`) stay loadable by the current code.

mod common;

use std::path::{Path, PathBuf};

use common::tmp;
use swarm_core::deploy::{
    ControllerFileConfig, NodeFileConfig, PeerFile, ScenarioSource, keygen, read_toml,
};
use swarm_core::eval::load_suite;
use swarm_core::intervene::Intervention;
use swarm_core::protocol::BodyKind;
use swarm_core::scenario::has_dependencies;
use swarm_core::transport::node_id;

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

#[test]
fn a_scenario_source_refuses_a_builtin_team_size_or_an_override_of_an_unknown_shard() {
    let base = Path::new(".");
    let builtin = |agents| ScenarioSource {
        source: "builtin:cooperative".into(),
        agents,
        seed: 1,
        shard_latency_ms: Default::default(),
    };
    for agents in [1, 5] {
        let err = builtin(agents).load(base).unwrap_err().to_string();
        assert!(
            err.contains("builtin:cooperative needs 2..=4 agents"),
            "{err}"
        );
    }
    let mut known = builtin(3);
    known.shard_latency_ms.insert("s1".into(), 777);
    let s = known.load(base).unwrap();
    assert_eq!(
        s.shards.iter().find(|x| x.id == "s1").unwrap().latency_ms,
        777
    );
    let mut unknown = builtin(3);
    unknown.shard_latency_ms.insert("nowhere".into(), 5);
    let err = unknown.load(base).unwrap_err().to_string();
    assert!(
        err.contains("latency override for unknown shard nowhere"),
        "{err}"
    );
}

#[test]
fn a_peer_names_its_endpoint_by_exactly_one_of_id_and_id_file() {
    let dir = tmp("peer-endpoint-id");
    keygen(&dir.join("p.key")).unwrap();
    let id = std::fs::read_to_string(dir.join("p.id"))
        .unwrap()
        .trim()
        .to_owned();
    let peer = |id: Option<&str>, id_file: Option<&str>| PeerFile {
        name: "p".into(),
        id: id.map(str::to_owned),
        id_file: id_file.map(PathBuf::from),
        addrs: vec![],
        agents: vec![],
    };
    let by_id = peer(Some(&id), None).node_id(&dir).unwrap();
    assert_eq!(peer(None, Some("p.id")).node_id(&dir).unwrap(), by_id);
    for both_or_neither in [peer(Some(&id), Some("p.id")), peer(None, None)] {
        let err = both_or_neither.node_id(&dir).unwrap_err().to_string();
        assert!(
            err.contains("peer p: set exactly one of `id` and `id_file`"),
            "{err}"
        );
    }
}

#[test]
fn eval_suite_v2_loads_and_mixes_dependent_and_independent_episodes() {
    let suite = load_suite(&[repo().join("configs/eval/suite-v2")]).unwrap();
    assert_eq!(suite.len(), 12);
    let dependent = suite.iter().filter(|s| has_dependencies(s)).count();
    assert!(
        dependent > 0 && dependent < suite.len(),
        "{dependent} of 12"
    );
    for s in &suite {
        assert_eq!(
            s.name.ends_with("-dependent"),
            has_dependencies(s),
            "{}",
            s.name
        );
    }
}

#[test]
fn two_node_templates_resolve_generated_keys() {
    let dir = tmp("two-node");
    std::fs::create_dir_all(&dir).unwrap();
    for f in ["n1.toml", "n2.toml", "ctl.toml"] {
        std::fs::copy(repo().join("configs/two-node").join(f), dir.join(f)).unwrap();
    }
    let key = |n: &str| keygen(&dir.join("keys").join(format!("{n}.key"))).unwrap();
    let (k1, k2, kc) = (key("n1"), key("n2"), key("ctl"));
    // A node identity is never overwritten.
    assert!(keygen(&dir.join("keys/n1.key")).is_err());

    let n1: NodeFileConfig = read_toml(&dir.join("n1.toml")).unwrap();
    let n2: NodeFileConfig = read_toml(&dir.join("n2.toml")).unwrap();
    let ctl: ControllerFileConfig = read_toml(&dir.join("ctl.toml")).unwrap();
    assert_eq!(n1.peers[0].spec(&dir).unwrap().id, node_id(&k2.public()));
    assert_eq!(n2.peers[0].spec(&dir).unwrap().id, node_id(&k1.public()));
    for n in [&n1, &n2] {
        assert_eq!(n.controller_ids(&dir).unwrap(), [node_id(&kc.public())]);
    }
    let ids: Vec<_> = ctl.nodes.iter().map(|n| n.node_id(&dir).unwrap()).collect();
    assert_eq!(ids, [node_id(&k1.public()), node_id(&k2.public())]);

    // Every scenario agent is hosted exactly once, and everyone loads the same scenario.
    let scenario = n1.scenario.load(&dir).unwrap();
    assert_eq!(scenario, n2.scenario.load(&dir).unwrap());
    assert_eq!(scenario, ctl.scenario.load(&dir).unwrap());
    let mut hosted: Vec<&str> = n1
        .agents
        .iter()
        .chain(&n2.agents)
        .map(String::as_str)
        .collect();
    hosted.sort();
    let mut agents: Vec<&str> = scenario.agents.iter().map(|a| a.id.as_str()).collect();
    agents.sort();
    assert_eq!(hosted, agents);
    // The templates inject no faults.
    assert!(n1.parsed_interventions().unwrap().is_empty());
}

#[test]
fn node_task_environment_is_opt_in_with_a_default_deadline() {
    let dir = tmp("node-environment");
    std::fs::create_dir_all(&dir).unwrap();
    let base = std::fs::read_to_string(repo().join("configs/two-node/n1.toml")).unwrap();
    let config = |extra: &str| -> NodeFileConfig {
        // Top-level keys must precede the first table.
        let path = dir.join("n1.toml");
        std::fs::write(&path, format!("{extra}\n{base}")).unwrap();
        read_toml(&path).unwrap()
    };
    let off = config("");
    assert_eq!(off.environment_socket, None);
    assert_eq!(off.environment_timeout_ms, 30_000);
    let on = config("environment_socket = \"env.sock\"\nenvironment_timeout_ms = 4000");
    assert_eq!(
        on.environment_socket.as_deref(),
        Some(std::path::Path::new("env.sock"))
    );
    assert_eq!(on.environment_timeout_ms, 4000);
}

#[test]
fn node_interventions_parse_with_their_seed_and_name_a_bad_entry() {
    let dir = tmp("node-interventions");
    std::fs::create_dir_all(&dir).unwrap();
    let base = std::fs::read_to_string(repo().join("configs/two-node/n1.toml")).unwrap();
    let config = |extra: &str| -> NodeFileConfig {
        // Top-level keys must precede the first table.
        let path = dir.join("n1.toml");
        std::fs::write(&path, format!("{extra}\n{base}")).unwrap();
        read_toml(&path).unwrap()
    };
    let cfg = config(
        "interventions = [\"drop:finding,evidence_response:0.5\", \"delay:all:50\"]\nintervention_seed = 42",
    );
    let parsed = cfg.parsed_interventions().unwrap();
    assert_eq!(parsed.seed, 42);
    assert_eq!(
        parsed.list,
        vec![
            Intervention::Drop {
                kinds: vec![BodyKind::Finding, BodyKind::EvidenceResponse],
                p: 0.5
            },
            Intervention::Delay {
                kinds: BodyKind::ALL.to_vec(),
                ms: 50
            },
        ]
    );
    let bad = config("interventions = [\"delay:all:50\", \"drop:finding:1.5\"]");
    let err = format!("{:#}", bad.parsed_interventions().unwrap_err());
    assert!(err.contains("\"drop:finding:1.5\""), "{err}");
}

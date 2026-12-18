//! Sensorium (`self.*` packet block) and case memory (archivist, retrieval, stores).

mod common;

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use common::{read_events, tmp};
use swarm_core::agent::{AgentEvent, AgentSpec, read_agent_files, replay, spawn_agent};
use swarm_core::cases::{self, *};
use swarm_core::driver::{RunConfig, drive, run_local};
use swarm_core::events::{DecisionOutcome, RuntimeEvent};
use swarm_core::metrics::{MeasurementLabel, TransportLabel};
use swarm_core::node::{Node, NodeConfig};
use swarm_core::policy::{AgentView, DecisionPolicy, decision::augment};
use swarm_core::protocol::*;
use swarm_core::scenario::*;
use swarm_core::sensorium;
use swarm_model::*;

fn det() -> Arc<dyn InferenceBackend> {
    Arc::new(DeterministicTestBackend::default())
}

fn hier(seed: u64) -> Scenario {
    hierarchical(
        &HierParams {
            workers: 6,
            depth: 2,
            fanout: 2,
            replicas: 2,
            dependent: true,
        },
        seed,
    )
    .unwrap()
}

fn spec_of(s: &Scenario, id: &str) -> AgentSpec {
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
}

fn label() -> MeasurementLabel {
    MeasurementLabel {
        transport: TransportLabel::LocalProcess,
        backend: BackendKind::DeterministicTest,
    }
}

fn case(id: &str, question: &str, facts: &[(&str, &str)], kind: &str, split: &str) -> Case {
    Case {
        format: CASE_FORMAT.into(),
        id: id.into(),
        problem: Problem {
            actor: "coordinator".into(),
            question: question.into(),
            facts: facts
                .iter()
                .map(|(k, v)| (format!("fact.{k}"), (*v).to_owned()))
                .collect(),
            team: String::new(),
            offered: vec!["assign_fact".into(), "defer".into()],
            topics: vec!["orbits".into()],
        },
        solution: Solution {
            kind: kind.into(),
            args: [("fact".to_owned(), "period".to_owned())].into(),
        },
        outcome: Outcome {
            task_success: Some(true),
            episode_success: Some(true),
            decisions: 3,
            noops: 1,
            timeouts: 0,
            episode_elapsed_ms: None,
        },
        provenance: Provenance {
            run: "r".into(),
            agent: "c0".into(),
            task: "t".into(),
            split: split.into(),
            label_class: "runtime".into(),
            ..Default::default()
        },
        reflection: "deferred 1x, chose assign_fact, task completed".into(),
    }
}

fn write_store(dir: &Path, split: &str, cases: &[Case], usage: &[Usage]) {
    std::fs::create_dir_all(dir).unwrap();
    let m = Manifest {
        format: STORE_FORMAT.into(),
        split: split.into(),
        privacy: "synthetic".into(),
        derived_from: None,
        note: String::new(),
    };
    std::fs::write(dir.join(MANIFEST_FILE), serde_json::to_vec(&m).unwrap()).unwrap();
    let lines = |rows: Vec<String>| rows.into_iter().map(|l| l + "\n").collect::<String>();
    std::fs::write(
        dir.join(CASES_FILE),
        lines(
            cases
                .iter()
                .map(|c| serde_json::to_string(c).unwrap())
                .collect(),
        ),
    )
    .unwrap();
    std::fs::write(
        dir.join(USAGE_FILE),
        lines(
            usage
                .iter()
                .map(|u| serde_json::to_string(u).unwrap())
                .collect(),
        ),
    )
    .unwrap();
}

fn query(question: &str, facts: &[(&str, &str)], offered: &[&str]) -> Query {
    Query {
        actor: "coordinator".into(),
        question: question.into(),
        facts: facts
            .iter()
            .map(|(k, v)| (format!("fact.{k}"), (*v).to_owned()))
            .collect(),
        offered: offered.iter().map(|s| (*s).to_owned()).collect(),
        topics: vec!["orbits".into()],
    }
}

fn outcome_row(case: &str, success: bool, split: &str) -> Usage {
    Usage::Outcome {
        case: case.into(),
        run: "r".into(),
        split: split.into(),
        agent: "c0".into(),
        task: "t".into(),
        success,
    }
}

fn retrieval_row(case: &str, split: &str) -> Usage {
    Usage::Retrieval {
        case: case.into(),
        run: "r".into(),
        split: split.into(),
        agent: "c0".into(),
        task: "t".into(),
        offset: 0,
        digest: String::new(),
    }
}

#[test]
fn utility_is_laplace_smoothed_success_rate() {
    assert_eq!(cases::utility(0, 0), 0.5);
    assert_eq!(cases::utility(1, 2), 0.5);
    assert_eq!(cases::utility(3, 3), 0.8);
    assert_eq!(cases::utility(0, 8), 0.1);
}

#[test]
fn retrieval_ranks_by_relevance_then_utility_and_caps_k() {
    let dir = tmp("cases-rank");
    let q = "What is the orbital period of the relay satellite?";
    let facts = [("period", "missing"), ("operator", "waiting_remote")];
    let mut cs = vec![
        case(
            "c-far",
            "Who painted the harbour mural downtown?",
            &[("painter", "known")],
            "assign_fact",
            TRAIN,
        ),
        case("c-lo", q, &facts, "assign_fact", TRAIN),
        case("c-hi", q, &facts, "assign_fact", TRAIN),
        // Same problem, but its solution kind is not offered: never retrieved.
        case("c-off", q, &facts, "spawn_child", TRAIN),
    ];
    for i in 0..5 {
        cs.push(case(
            &format!("c-extra{i}"),
            "orbital relay period survey",
            &[("period", "missing")],
            "defer",
            TRAIN,
        ));
    }
    // c-hi: 3 of 3 retrievals succeeded (u = 0.8); c-lo: 0 of 3 (u = 0.2). Rows of other
    // splits never count.
    let mut usage = Vec::new();
    for _ in 0..3 {
        usage.push(retrieval_row("c-hi", TRAIN));
        usage.push(outcome_row("c-hi", true, TRAIN));
        usage.push(retrieval_row("c-lo", TRAIN));
        usage.push(outcome_row("c-lo", false, TRAIN));
        usage.push(retrieval_row("c-lo", "test"));
        usage.push(outcome_row("c-lo", true, "test"));
    }
    write_store(&dir, TRAIN, &cs, &usage);
    let store = CaseStore::open(&dir).unwrap();
    assert_eq!(store.utility_of("c-hi"), Some((3, 3, 0.8)));
    assert_eq!(store.utility_of("c-lo"), Some((0, 3, 0.2)));
    let hits = store.retrieve(&query(q, &facts, &["assign_fact", "defer"]), 10);
    let ids: Vec<&str> = hits.iter().map(|h| h.id.as_str()).collect();
    assert_eq!(hits.len(), MAX_K, "{ids:?}");
    assert_eq!(&ids[..2], ["c-hi", "c-lo"], "{ids:?}");
    assert!(
        !ids.contains(&"c-off") && !ids.contains(&"c-far"),
        "{ids:?}"
    );
    assert!(hits.windows(2).all(|w| w[0].score >= w[1].score));
    // Offering only `defer` leaves only the defer cases.
    let hits = store.retrieve(&query(q, &facts, &["defer"]), 4);
    assert!(hits.iter().all(|h| h.id.starts_with("c-extra")), "{hits:?}");
    // Rendered with provenance and bounded.
    let e = store.render("c-hi").unwrap();
    assert_eq!(e.reference, "case:c-hi");
    assert!(
        e.text.contains("assign_fact(fact=period)") && e.text.contains("utility 0.80 over 3"),
        "{}",
        e.text
    );
    assert!(e.text.len() <= MAX_CASE_TEXT);
}

#[test]
fn split_isolation_never_retrieves_a_non_train_case() {
    let q = "What is the orbital period of the relay satellite?";
    let facts = [("period", "missing")];
    // A test-split store is refused outright.
    let dir = tmp("cases-split-test");
    write_store(
        &dir,
        "test",
        &[case("c-test", q, &facts, "assign_fact", "test")],
        &[],
    );
    assert!(CaseStore::open(&dir).is_err());
    // A test-split case smuggled into a train store is skipped, even as the exact match.
    let dir = tmp("cases-split-mixed");
    write_store(
        &dir,
        TRAIN,
        &[
            case("c-test", q, &facts, "assign_fact", "test"),
            case("c-val", q, &facts, "assign_fact", "val"),
            case(
                "c-train",
                "orbital relay",
                &[("period", "known")],
                "assign_fact",
                TRAIN,
            ),
        ],
        &[],
    );
    let store = CaseStore::open(&dir).unwrap();
    assert_eq!((store.len(), store.excluded), (1, 2));
    let hits = store.retrieve(&query(q, &facts, &["assign_fact"]), 4);
    assert_eq!(
        hits.iter().map(|h| h.id.as_str()).collect::<Vec<_>>(),
        ["c-train"]
    );
    // The archivist refuses to put runs of another split into a store.
    let err = cases::build(&BuildConfig {
        runs: vec![],
        store: dir.to_path_buf(),
        split: "test".into(),
        ..Default::default()
    });
    assert!(err.is_err());
}

#[test]
fn a_case_id_counts_once_and_its_first_record_wins() {
    let q = "What is the orbital period of the relay satellite?";
    let facts = [("period", "missing")];
    let dir = tmp("cases-duplicate-id");
    write_store(
        &dir,
        TRAIN,
        &[
            case("c-1", q, &facts, "assign_fact", TRAIN),
            case("c-1", q, &facts, "complete", TRAIN),
        ],
        &[],
    );
    let store = CaseStore::open(&dir).unwrap();
    assert_eq!((store.len(), store.excluded), (1, 1));
    let hits = store.retrieve(&query(q, &facts, &["assign_fact", "complete"]), 4);
    assert_eq!(
        hits.iter().map(|h| h.id.as_str()).collect::<Vec<_>>(),
        ["c-1"]
    );
}

fn decision_line(
    agent: &str,
    task: &str,
    kind_chosen: usize,
    kinds: &[&str],
    facts: &[(&str, &str)],
    hits: &[&str],
) -> String {
    let candidates: Vec<serde_json::Value> = kinds
        .iter()
        .map(|k| serde_json::json!({"kind": k, "description": k, "args": {"fact": "period", "topic": "orbits"}}))
        .collect();
    let facts: Vec<serde_json::Value> = facts
        .iter()
        .map(|(k, v)| serde_json::json!({"key": format!("fact.{k}"), "value": v}))
        .collect();
    let mut r = serde_json::json!({
        "event": "decision", "agent": agent, "task": task, "actor": "coordinator",
        "backend": "deterministic-test", "snapshot": {"epoch": 0, "offset": 1},
        "packet": {"question": "What is the orbital period of the relay?", "facts": facts, "evidence": []},
        "candidates": candidates, "scores": [], "chosen": kind_chosen, "outcome": "committed",
        "rejected": null, "latency_us": 1, "snapshot_material": 0, "live_material": 0
    });
    if !hits.is_empty() {
        r["cases"] = serde_json::json!({"digest": "d", "hits": hits.iter().map(|h| serde_json::json!({"id": h, "score": 0.5})).collect::<Vec<_>>()});
    }
    r.to_string()
}

#[test]
fn archivist_builds_cases_append_only_and_idempotently() {
    let root = tmp("cases-archivist");
    let run = root.join("run1");
    let tdir = run.join("traces/ep-0123/hierarchical");
    std::fs::create_dir_all(&tdir).unwrap();
    let trace = tdir.join("local-trace.jsonl");
    let missing = [("period", "missing")];
    let known = [("period", "known")];
    let lines = [
        decision_line("c0", "t1", 1, &["assign_fact", "defer"], &missing, &["c-old"]),
        decision_line("c0", "t1", 1, &["assign_fact", "defer"], &missing, &[]),
        decision_line("c0", "t1", 1, &["assign_fact", "defer"], &missing, &[]),
        serde_json::json!({"event": "ingest", "agent": "c0", "epoch": 0, "offset": 3, "kind": "request.timeout", "text": "task t1 fact period: no reply to ab", "replay": false}).to_string(),
        decision_line("c0", "t1", 0, &["assign_fact", "defer"], &missing, &[]),
        decision_line("c0", "t1", 0, &["complete", "defer"], &known, &[]),
        serde_json::json!({"event": "task_completed", "agent": "c0", "task": "t1", "status": "Completed"}).to_string(),
    ];
    std::fs::write(&trace, lines.join("\n") + "\n").unwrap();
    std::fs::write(
        run.join("outcome.json"),
        serde_json::json!({"format": "rwkv-clm-run-outcome/1", "episodes": [{
            "episode": "ep", "episode_hash": "0123", "condition": "hierarchical", "success": true,
            "tasks": 1, "tasks_correct": 1, "timed_out": false, "elapsed_ms": 900, "error": null,
            "traces": [trace.display().to_string()]}],
            "head": {"tree_sha256": "feedbeef"}})
        .to_string(),
    )
    .unwrap();
    let store = root.join("store");
    let cfg = BuildConfig {
        runs: vec![run.clone()],
        store: store.clone(),
        split: TRAIN.into(),
        ..Default::default()
    };
    let rep = cases::build(&cfg).unwrap();
    assert_eq!(
        (rep.decisions, rep.cases_new, rep.outcome_rows_new),
        (5, 2, 1),
        "{rep:?}"
    );
    let (cs, _) = read(&store);
    // Group 1: three defers then assign_fact in the same situation -> assign_fact.
    assert_eq!(cs[0].solution.kind, "assign_fact");
    assert_eq!(cs[0].problem.facts["fact.period"], "missing");
    assert_eq!(cs[0].problem.offered, ["assign_fact", "defer"]);
    assert_eq!(cs[0].outcome.task_success, Some(true));
    assert_eq!(cs[0].outcome.episode_success, Some(true));
    assert_eq!(
        (
            cs[0].outcome.decisions,
            cs[0].outcome.noops,
            cs[0].outcome.timeouts
        ),
        (5, 3, 1)
    );
    assert_eq!(cs[0].provenance.policy_sha, "feedbeef");
    assert_eq!(cs[0].provenance.split, TRAIN);
    assert_eq!(cs[0].provenance.episode, "ep");
    assert_eq!(
        cs[0].reflection,
        "deferred 3x, chose assign_fact, request timed out 1x, task completed"
    );
    assert_eq!(cs[1].solution.kind, "complete");
    // Append-only + idempotent: a second build adds nothing and rewrites nothing.
    let before = (
        std::fs::read(store.join(CASES_FILE)).unwrap(),
        std::fs::read(store.join(USAGE_FILE)).unwrap(),
    );
    let rep = cases::build(&cfg).unwrap();
    assert_eq!(
        (rep.cases_new, rep.cases_existing, rep.outcome_rows_new),
        (0, 2, 0)
    );
    assert_eq!(std::fs::read(store.join(CASES_FILE)).unwrap(), before.0);
    assert_eq!(std::fs::read(store.join(USAGE_FILE)).unwrap(), before.1);
    // A new run appends after the existing bytes (they stay a prefix).
    let run2 = root.join("run2");
    let t2 = run2.join("traces/ep-4567/hierarchical");
    std::fs::create_dir_all(&t2).unwrap();
    std::fs::write(
        t2.join("local-trace.jsonl"),
        decision_line(
            "c1",
            "t9",
            1,
            &["assign_fact", "defer"],
            &missing,
            &["c-old"],
        ) + "\n",
    )
    .unwrap();
    let rep = cases::build(&BuildConfig {
        runs: vec![run2],
        ..cfg.clone()
    })
    .unwrap();
    assert_eq!((rep.cases_new, rep.outcome_rows_new), (1, 1));
    let after = std::fs::read(store.join(CASES_FILE)).unwrap();
    assert!(after.starts_with(&before.0) && after.len() > before.0.len());
    assert!(
        std::fs::read(store.join(USAGE_FILE))
            .unwrap()
            .starts_with(&before.1)
    );
    // Housekeeping writes a new store and leaves the source untouched.
    let derived = root.join("store-hk");
    cases::housekeep(&store, &derived, 1, 0.9).unwrap();
    assert_eq!(std::fs::read(store.join(CASES_FILE)).unwrap(), after);
    assert!(
        cases::housekeep(&store, &derived, 1, 0.9).is_err(),
        "never overwrites"
    );
    let m = read_manifest(&derived).unwrap().unwrap();
    assert!(m.derived_from.is_some());
}

fn read(store: &Path) -> (Vec<Case>, Vec<Usage>) {
    let parse = |f: &str| -> Vec<String> {
        std::fs::read_to_string(store.join(f))
            .unwrap_or_default()
            .lines()
            .map(str::to_owned)
            .collect()
    };
    (
        parse(CASES_FILE)
            .iter()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect(),
        parse(USAGE_FILE)
            .iter()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect(),
    )
}

#[test]
fn packet_budget_is_respected() {
    let dir = tmp("cases-budget");
    let q = "What is the orbital period of the relay satellite?";
    let facts = [("period", "missing")];
    let cs: Vec<Case> = (0..4)
        .map(|i| case(&format!("c{i}"), q, &facts, "assign_fact", TRAIN))
        .collect();
    write_store(&dir, TRAIN, &cs, &[]);
    let cm = CaseMemory::open(&CaseMemoryConfig {
        path: dir.to_path_buf(),
        run_split: "test".into(),
        run: "t".into(),
    })
    .unwrap();
    let base = DecisionPacket {
        question: q.into(),
        facts: vec![PacketFact {
            key: "fact.period".into(),
            value: "missing".into(),
        }],
        evidence: vec![],
    };
    let cands = vec![
        CandidateAction::new(catalog::ASSIGN_FACT, "assign").arg("fact", "period"),
        CandidateAction::new(catalog::DEFER, "defer"),
    ];
    let sense: Vec<PacketFact> = (0..10)
        .map(|i| PacketFact {
            key: format!("self.k{i}"),
            value: "x".repeat(40),
        })
        .collect();
    let mut view = AgentView::worker(AgentId::new("c0"), vec![], false, vec![]);
    view.actor = Actor::Coordinator;
    // Off: the packet is untouched, byte for byte.
    let mut p = base.clone();
    assert_eq!(augment(&mut p, &cands, &view, 32 * 1024), None);
    assert_eq!(
        serde_json::to_vec(&p).unwrap(),
        serde_json::to_vec(&base).unwrap()
    );
    view.sense = Some(Arc::new(sense));
    view.cases = Some(cm);
    // Unbounded: all 10 self facts and K = 4 cases.
    let mut p = base.clone();
    let r = augment(&mut p, &cands, &view, 32 * 1024).unwrap();
    assert_eq!((p.facts.len(), r.hits.len(), p.evidence.len()), (11, 4, 4));
    // Tight budgets: never above the limit; self facts first, then cases.
    for limit in [
        base.rendered_len(),
        base.rendered_len() + 200,
        base.rendered_len() + 700,
    ] {
        let mut p = base.clone();
        let r = augment(&mut p, &cands, &view, limit).unwrap();
        assert!(p.rendered_len() <= limit, "{} > {limit}", p.rendered_len());
        assert_eq!(r.hits.len(), p.evidence.len());
    }
    // The real sensorium block is bounded on its own.
    let t = swarm_core::task::Task::new(
        TaskId::new("t"),
        swarm_core::task::TaskOrigin::Root,
        "q ".repeat(500),
        String::new(),
        vec![],
        1,
    );
    let block = sensorium::facts(&Default::default(), &t, &sensorium::Sensed::default());
    let len: usize = block.iter().map(|f| f.key.len() + f.value.len() + 4).sum();
    assert!(
        len <= sensorium::MAX_BLOCK_BYTES && block.iter().all(|f| sensorium::is_self_key(&f.key))
    );
}

/// The deterministic-test rule table ignores `self.*` facts: with the sensorium on, the
/// same scenario is solved with the same committed choices (default off: no block, no
/// trace fields).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn sensorium_does_not_change_rule_decisions_and_is_off_by_default() {
    let s = hier(5);
    let mut runs = Vec::new();
    for sensorium in [false, true] {
        let trace = tmp(&format!("sensorium-rules-{sensorium}.jsonl"));
        let summary = run_local(
            &s,
            det(),
            RunConfig {
                trace_jsonl: Some(trace.to_path_buf()),
                sensorium,
                ..RunConfig::default()
            },
        )
        .await
        .unwrap();
        assert!(summary.all_correct(), "{:#?}", summary.tasks);
        let evs = read_events(&trace);
        let raw = std::fs::read_to_string(&*trace).unwrap();
        let mut n = 0;
        for e in &evs {
            if let RuntimeEvent::Decision {
                packet,
                sensorium: sensed,
                ..
            } = &e.event
            {
                n += 1;
                let selfs = packet
                    .facts
                    .iter()
                    .filter(|f| sensorium::is_self_key(&f.key))
                    .count();
                if sensorium {
                    assert!(selfs >= 9 && sensed.is_some(), "{packet:?}");
                } else {
                    assert_eq!(selfs, 0);
                    assert!(sensed.is_none());
                    assert!(
                        !packet
                            .evidence
                            .iter()
                            .any(|e| e.reference.starts_with("case:"))
                    );
                }
            }
        }
        assert!(n > 0);
        if !sensorium {
            assert!(!raw.contains("\"sensorium\"") && !raw.contains("\"cases\""));
        }
        runs.push(evs);
    }
    // Decision order under the rules depends on event interleaving (tie-break affinity on the
    // snapshot), so compare choices directly: rescoring every sensorium-run packet with its
    // `self.*` facts stripped gives identical scores on the same state.
    let b = DeterministicTestBackend::default();
    let a = AgentId::new("probe");
    b.init_state(&a, 0).await.unwrap();
    let snap = b.snapshot(&a).await.unwrap();
    let snap = &snap;
    let mut rescored = 0;
    for e in &runs[1] {
        let RuntimeEvent::Decision {
            packet, candidates, ..
        } = &e.event
        else {
            continue;
        };
        let mut stripped = packet.clone();
        stripped.facts.retain(|f| !sensorium::is_self_key(&f.key));
        assert_ne!(&stripped, packet);
        let score = |packet: DecisionPacket| {
            let req = ScoreRequest {
                packet,
                candidates: candidates.clone(),
                view: None,
            };
            let b = &b;
            async move { b.score(snap, &req).await.unwrap().scores }
        };
        assert_eq!(score(packet.clone()).await, score(stripped).await);
        rescored += 1;
    }
    assert!(rescored > 0);
}

/// With the sensorium and case memory on, every committed decision's `self.*` block
/// re-renders exactly from the event log prefix plus the logged live inputs, and its case
/// evidence from the store by the logged digest and ids; retrievals are appended to
/// `usage.jsonl`.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn sensorium_and_cases_replay_from_the_log() {
    let s = hier(7);
    // Round 1: a train run -> archivist -> store.
    let root = tmp("memory-replay");
    let run1 = root.join("run1");
    let t1 = run1.join("traces/ep/hierarchical");
    std::fs::create_dir_all(&t1).unwrap();
    let summary = run_local(
        &hier(3),
        det(),
        RunConfig {
            trace_jsonl: Some(t1.join("local-trace.jsonl")),
            ..RunConfig::default()
        },
    )
    .await
    .unwrap();
    assert!(summary.all_correct());
    let store = root.join("store");
    let rep = cases::build(&BuildConfig {
        runs: vec![run1],
        store: store.clone(),
        split: TRAIN.into(),
        ..Default::default()
    })
    .unwrap();
    assert!(rep.cases_new > 0, "{rep:?}");
    let cm = CaseMemory::open(&CaseMemoryConfig {
        path: store.clone(),
        run_split: "test".into(),
        run: "round2".into(),
    })
    .unwrap();
    let digest = cm.store.digest.clone();
    // Round 2: durable node, sensorium + cases.
    let data = root.join("data");
    let trace = root.join("trace.jsonl");
    let mut cfg = NodeConfig::local("durable", label());
    cfg.data_dir = Some(data.clone());
    cfg.checkpoint_every = 1_000_000;
    cfg.trace_jsonl = Some(trace.clone());
    cfg.sensorium = true;
    cfg.cases = Some(cm.clone());
    let node = Node::spawn(cfg, det()).unwrap();
    node.install_shards(&s, &s.agents.iter().map(|a| a.id.clone()).collect())
        .unwrap();
    let policy = Arc::new(DecisionPolicy::default());
    for a in &s.agents {
        spawn_agent(&node, spec_of(&s, &a.id), policy.clone())
            .await
            .unwrap();
    }
    let summary = drive(vec![("durable".into(), node.client())], &s, None, None)
        .await
        .unwrap();
    assert!(summary.all_correct(), "{:#?}", summary.tasks);
    node.stop().await;
    let evs = read_events(&trace);
    let mut packets = BTreeMap::new();
    for e in &evs {
        if let RuntimeEvent::Decision {
            agent,
            task,
            snapshot,
            packet,
            outcome: DecisionOutcome::Committed,
            ..
        } = &e.event
        {
            packets.insert(
                (agent.to_string(), task.to_string(), snapshot.offset),
                packet.clone(),
            );
        }
    }
    let (mut checked, mut with_cases) = (0, 0);
    for a in &s.agents {
        let (records, _) =
            read_agent_files(&node.agent_dir(&AgentId::new(&a.id)).unwrap()).unwrap();
        let mut n = 0;
        for r in &records {
            let AgentEvent::Committed {
                task,
                snapshot,
                context,
                ..
            } = &r.event
            else {
                continue;
            };
            let ctx = context.as_ref().expect("context logged");
            let sensed = ctx.sensed.as_ref().expect("sensorium inputs logged");
            let packet = &packets[&(a.id.clone(), task.to_string(), snapshot.offset)];
            // Every 3rd decision (replays are O(prefix)).
            n += 1;
            if n % 3 == 1 {
                let fresh = Node::spawn(NodeConfig::local("replay", label()), det()).unwrap();
                let prefix = &records[..sensed.offset as usize];
                let (state, _) = replay(&fresh, spec_of(&s, &a.id), policy.clone(), None, prefix)
                    .await
                    .unwrap();
                let block = sensorium::facts(&state.vitals, &state.tasks[task], sensed);
                let traced: Vec<_> = packet
                    .facts
                    .iter()
                    .filter(|f| sensorium::is_self_key(&f.key))
                    .cloned()
                    .collect();
                assert_eq!(block, traced, "{} {task} @{}", a.id, sensed.offset);
                fresh.stop().await;
                checked += 1;
            }
            let r = ctx.cases.as_ref().expect("retrieval logged");
            assert_eq!(r.digest, digest);
            let rendered: Vec<EvidenceSnippet> = r
                .hits
                .iter()
                .map(|h| cm.store.render(&h.id).unwrap())
                .collect();
            let traced: Vec<EvidenceSnippet> = packet
                .evidence
                .iter()
                .filter(|e| e.reference.starts_with(REFERENCE_PREFIX))
                .cloned()
                .collect();
            assert_eq!(rendered, traced);
            with_cases += usize::from(!r.hits.is_empty());
        }
    }
    assert!(checked >= 5 && with_cases > 0, "{checked} {with_cases}");
    let (_, usage) = read(&store);
    let retrievals = usage
        .iter()
        .filter(|u| matches!(u, Usage::Retrieval { run, split, .. } if run == "round2" && split == "test"))
        .count();
    assert!(retrievals >= with_cases);
    // Test-split usage rows leave the retrieval snapshot (digest, utility) unchanged.
    assert_eq!(CaseStore::open(&store).unwrap().digest, digest);
}

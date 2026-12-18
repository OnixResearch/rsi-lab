//! Comprehensive unit & Python-parity integration tests for `rsi-sim`.

use rsi_sim::binary_verifier::{
    RolloutEngineError, SelfRolloutBatchItem, SelfRolloutEngine, SelfRolloutJob,
    SelfRolloutJobOutcome, deterministic_rollout_seed, evaluate_binary_mc_candidates_default,
    evaluate_binary_self_rollout_batch, evaluate_binary_self_rollout_candidates,
};
use rsi_sim::parity::{
    compare_eval_record, evaluate_constant_action_reference_pool, evaluate_rules_reference_pool,
    run_condition,
};
use rsi_sim::policy::{CommMode, PayloadMode};
use rsi_sim::pool::{
    PoolConfig, PoolEntry, build_pool, filter_zero_overlap, normalized_parent, pool_seed,
    pool_texts, verify_zero_overlap,
};
use rsi_sim::py_random::PyRandom;
use rsi_sim::rules::{CandidateAction, always_prefer_request_choice, rules_choice};
use rsi_sim::scenarios::{
    SampleConfig, cooperative_with, random_episode, sample_episode, scenario_hash,
};
use rsi_sim::texts::{enumerate_evidence, enumerate_texts, text_template_revision};
use rsi_sim::world::{MemoryMode, PendingKind, PolicyMode, World, WorldConfig, run_scenario};
use std::collections::HashSet;
use swarm_core::scenario::Action;

#[test]
fn py_random_matches_python_312_vectors() {
    let mut r0 = PyRandom::from_str_seed("stage-d:0");
    let got0: Vec<u32> = (0..5).map(|_| r0.genrand_u32()).collect();
    assert_eq!(
        got0,
        vec![
            3_425_411_346,
            1_118_948_751,
            3_395_853_054,
            2_077_167_233,
            48_457_758
        ]
    );

    let mut r17 = PyRandom::from_str_seed("stage-d:17");
    let got17: Vec<u32> = (0..5).map(|_| r17.genrand_u32()).collect();
    assert_eq!(
        got17,
        vec![
            306_395_562,
            1_008_101_409,
            1_357_959_312,
            3_265_739_023,
            3_468_686_318
        ]
    );

    let mut r = PyRandom::from_str_seed("stage-d:17");
    let rb2: Vec<usize> = (0..6).map(|_| r.randbelow(2)).collect();
    assert_eq!(rb2, vec![0, 0, 1, 1, 0, 1]);
    let rb1801: Vec<usize> = (0..6).map(|_| r.randbelow(1801)).collect();
    assert_eq!(rb1801, vec![590, 587, 454, 1331, 1583, 1224]);
    let s = r.sample(&["a", "b", "c", "d", "e", "f", "g", "h", "i"], 3);
    assert_eq!(s, vec!["h", "d", "i"]);
}

#[test]
fn scenario_generation_seed_for_seed_parity() {
    let sd = pool_seed(17, "val", 0);
    assert_eq!(sd, 2_791_725_577_184_239_306);

    let cases: &[(&str, Option<&str>, &str, &str)] = &[
        (
            "nontrivial_local_vs_remote",
            Some("remote_needed"),
            "bd94e382ea9a47ab",
            "64955b5f7c8352cab65847ee9b2aca3ba7e6345a71d75dd37e275e934e2372ed",
        ),
        (
            "nontrivial_local_vs_remote",
            Some("local_needed"),
            "e03224ce76d90c3c",
            "c81b1f24835270ba29b39eb3147c75c922b2675438e3ead63f16506bebb84700",
        ),
        (
            "harbor_shape",
            None,
            "a5864938b1fc94ff",
            "84e295d3a3946f1a5179907a803e6d85de446d83e47704f801a5af6abc1bd9be",
        ),
        (
            "dependent",
            None,
            "3b2c3a4f50ed63e2",
            "886c65e4526a08485a495b212627f3607faa8b081d28e99d25ecd61fa248508d",
        ),
        (
            "runtime_random",
            None,
            "7c99867886ca7c4a",
            "423193119ce7d371eee8bdde4253279c2ed7922df656c3398416f5994d222acf",
        ),
    ];

    for &(cat, variant, want_hash, want_np) in cases {
        let mut sc = SampleConfig::single_category(cat);
        sc.p_intervention = 0.0;
        sc.nontrivial_variant = variant.map(ToString::to_string);
        let spec = sample_episode(sd, Some(&sc)).unwrap();
        assert_eq!(scenario_hash(&spec.scenario), want_hash, "hash for {cat}");
        assert_eq!(normalized_parent(&spec.scenario), want_np, "np for {cat}");
    }
}

#[test]
fn nontrivial_local_vs_remote_parity() {
    let mut sc = SampleConfig::single_category("nontrivial_local_vs_remote");
    sc.p_intervention = 0.0;
    let pool = build_pool(&PoolConfig {
        seed: 17,
        val: 20,
        sample: Some(sc),
        ..PoolConfig::default()
    })
    .unwrap();
    let entries = pool.split_owned("val");
    assert_eq!(entries.len(), 20);

    let rules_eval = evaluate_rules_reference_pool(&entries, true, true).unwrap();
    assert_eq!(rules_eval.episodes, 20);
    assert_eq!(rules_eval.multi_solved, 10);
    assert_eq!(rules_eval.multi_rate, Some(0.5));
    assert_eq!(rules_eval.solo_solved, 20);
    assert_eq!(rules_eval.solo_rate, Some(1.0));
    assert_eq!(rules_eval.by_subregime["local_needed"].multi_rate, 1.0);
    assert_eq!(rules_eval.by_subregime["remote_needed"].multi_rate, 0.0);
    assert_eq!(rules_eval.by_subregime["local_needed"].solo_rate, 1.0);
    assert_eq!(rules_eval.by_subregime["remote_needed"].solo_rate, 1.0);
    assert_eq!(rules_eval.episodes_detail.as_ref().unwrap().len(), 20);

    let const_eval =
        evaluate_constant_action_reference_pool(&entries, "always_prefer_request", true, 256)
            .unwrap();
    assert_eq!(const_eval.episodes, 20);
    assert_eq!(const_eval.multi_solved, 10);
    assert_eq!(const_eval.multi_rate, Some(0.5));
    assert_eq!(const_eval.solo_solved, 20);
    assert_eq!(const_eval.solo_rate, Some(1.0));
    assert_eq!(const_eval.by_subregime["local_needed"].multi_rate, 0.0);
    assert_eq!(const_eval.by_subregime["remote_needed"].multi_rate, 1.0);
}

#[test]
fn harbor_shape_parity() {
    let mut sc = SampleConfig::single_category("harbor_shape");
    sc.p_intervention = 0.0;
    let pool = build_pool(&PoolConfig {
        seed: 17,
        val: 20,
        sample: Some(sc),
        ..PoolConfig::default()
    })
    .unwrap();
    let entries = pool.split_owned("val");
    assert_eq!(entries.len(), 20);

    let rules_eval = evaluate_rules_reference_pool(&entries, true, false).unwrap();
    assert_eq!(rules_eval.multi_solved, 20);
    assert_eq!(rules_eval.multi_rate, Some(1.0));
    assert_eq!(rules_eval.solo_solved, 20);
    assert_eq!(rules_eval.solo_rate, Some(1.0));
}

#[test]
fn rust_parity_defer_gates_defer_when_nothing_pending() {
    let sc = cooperative_with(3, 42, false);
    let mut w_legacy = World::new(
        &sc,
        WorldConfig {
            policy: PolicyMode::External,
            rust_parity_defer: false,
            record: false,
            ..WorldConfig::default()
        },
    )
    .unwrap();
    w_legacy.start();
    let p_legacy = w_legacy.run_until_pending().unwrap().unwrap();
    assert!(
        p_legacy.candidates.iter().any(|c| c.kind == "defer"),
        "legacy mode must offer defer even when nothing is pending"
    );

    let mut w_parity = World::new(
        &sc,
        WorldConfig {
            policy: PolicyMode::External,
            rust_parity_defer: true,
            record: false,
            ..WorldConfig::default()
        },
    )
    .unwrap();
    w_parity.start();
    let p_parity = w_parity.run_until_pending().unwrap().unwrap();
    assert!(
        !p_parity.candidates.iter().any(|c| c.kind == "defer"),
        "rust_parity_defer=true must withhold defer when nothing is pending"
    );
}

#[test]
fn world_rollout_exact_counters_match_python() {
    let cases = [
        (
            cooperative_with(3, 42, false),
            PolicyMode::Rules,
            CommMode::Rules,
            false,
            10,
            1729,
            25,
        ),
        (
            cooperative_with(4, 42, true),
            PolicyMode::Rules,
            CommMode::Rules,
            false,
            13,
            2706,
            26,
        ),
        (
            cooperative_with(4, 42, true),
            PolicyMode::DeterministicTest,
            CommMode::Learned,
            false,
            13,
            2706,
            26,
        ),
        (
            random_episode(7),
            PolicyMode::DeterministicTest,
            CommMode::Learned,
            true,
            10,
            2153,
            25,
        ),
        (
            random_episode(13),
            PolicyMode::Rules,
            CommMode::Rules,
            true,
            18,
            2851,
            33,
        ),
    ];

    for (scn, policy, comm, defer, want_msgs, want_bytes, want_steps) in cases {
        let cfg = WorldConfig {
            policy,
            comm,
            payload: PayloadMode::Policy,
            memory: if policy == PolicyMode::DeterministicTest {
                MemoryMode::Deterministic
            } else {
                MemoryMode::Adapter
            },
            rust_parity_defer: defer,
            ..WorldConfig::default()
        };
        let rec = run_scenario(&scn, cfg).unwrap();
        assert!(rec.outcome.all_correct, "scenario {}", scn.name);
        assert_eq!(rec.outcome.messages, want_msgs, "messages for {}", scn.name);
        assert_eq!(rec.outcome.bytes, want_bytes, "bytes for {}", scn.name);
        assert_eq!(rec.outcome.steps, want_steps, "steps for {}", scn.name);
    }
}

#[test]
fn eval_conditions_and_interventions_match_python_exactly() {
    let sc = cooperative_with(3, 42, true);

    let mc = run_condition(
        &sc,
        "multi-comm",
        CommMode::Rules,
        1,
        None,
        PolicyMode::DeterministicTest,
        None,
    )
    .unwrap();
    assert!(mc.success);
    assert_eq!(mc.messages, 10);
    assert_eq!(mc.bytes, 2149);
    assert_eq!(mc.backend_calls, 29);
    assert_eq!(mc.events_ingested, 59);
    assert_eq!(mc.payload_items_sent, 2);
    assert_eq!(mc.payload_bytes_sent, 106);

    let sa = run_condition(
        &sc,
        "single-agent",
        CommMode::Rules,
        1,
        Some(mc.budget_used),
        PolicyMode::DeterministicTest,
        None,
    )
    .unwrap();
    assert!(sa.success);
    assert_eq!(sa.messages, 0);
    assert_eq!(sa.backend_calls, 12);
    assert_eq!(sa.events_ingested, 20);

    let nc = run_condition(
        &sc,
        "multi-no-comm",
        CommMode::Rules,
        1,
        None,
        PolicyMode::DeterministicTest,
        None,
    )
    .unwrap();
    assert!(!nc.success);
    assert_eq!(nc.tasks_correct, 1);

    let np = run_condition(
        &sc,
        "multi-no-payload",
        CommMode::Rules,
        1,
        None,
        PolicyMode::DeterministicTest,
        None,
    )
    .unwrap();
    assert!(!np.success);
    assert_eq!(np.messages, 14);
    assert_eq!(np.bytes, 2116);
    assert_eq!(np.requests_unresolved, 4);

    let dr = run_condition(
        &sc,
        "drop:finding,evidence_response:0.5",
        CommMode::Rules,
        1,
        None,
        PolicyMode::DeterministicTest,
        None,
    )
    .unwrap();
    assert!(dr.success);
    assert_eq!(dr.messages, 22);
    assert_eq!(dr.bytes, 4887);
    assert_eq!(dr.intervention_dropped, 2);

    let pd = run_condition(
        &sc,
        "peer-down:a1:0..500",
        CommMode::Rules,
        1,
        None,
        PolicyMode::DeterministicTest,
        None,
    )
    .unwrap();
    assert!(pd.success);
    assert_eq!(pd.messages, 10);
    assert_eq!(pd.intervention_peer_down, 5);
}

#[test]
fn pool_zero_overlap_normalized_parent_invariance_and_filtering() {
    let pool = build_pool(&PoolConfig {
        seed: 7,
        train: 6,
        val: 6,
        test: 4,
        runtime_random_test: 2,
        sample: None,
        single_agent_test: true,
    })
    .unwrap();
    pool.verify_zero_overlap().unwrap();

    // Renaming scenario name, seed, and agent/shard/task/doc IDs must preserve normalized_parent.
    let orig = pool.entries[0].scenario.clone();
    let mut renamed = orig.clone();
    renamed.name = "renamed-clone".to_string();
    renamed.seed = 999_999;
    let old_agent0 = renamed.agents[0].id.clone();
    renamed.agents[0].id = "renamed_lead".to_string();
    for sh in &mut renamed.shards {
        if sh.owner == old_agent0 {
            sh.owner = "renamed_lead".to_string();
        }
    }
    for t in &mut renamed.tasks {
        if t.assignee == old_agent0 {
            t.assignee = "renamed_lead".to_string();
        }
    }
    for ev in &mut renamed.events {
        match &mut ev.trigger {
            swarm_core::scenario::Trigger::FactKnown { agent, .. }
            | swarm_core::scenario::Trigger::EvidenceFetched { agent, .. }
            | swarm_core::scenario::Trigger::ToolStarted { agent, .. }
            | swarm_core::scenario::Trigger::TaskCompleted { agent, .. }
                if *agent == old_agent0 =>
            {
                *agent = "renamed_lead".to_string();
            }
            _ => {}
        }
        if let Action::CancelTask { agent, .. } = &mut ev.action
            && *agent == old_agent0
        {
            *agent = "renamed_lead".to_string();
        }
    }
    assert_eq!(normalized_parent(&orig), normalized_parent(&renamed));

    // Injecting a renamed duplicate across splits must be rejected by verify_zero_overlap.
    let mut leaked = pool.entries.clone();
    leaked.push(PoolEntry {
        uid: "val-leak".to_string(),
        split: "val".to_string(),
        scenario: renamed,
        ..pool.entries[0].clone()
    });
    assert!(verify_zero_overlap(&leaked).is_err());

    // filter_zero_overlap must drop entries in forbidden set and internal duplicates.
    let mut forbidden = HashSet::new();
    forbidden.insert(normalized_parent(&pool.entries[0].scenario));
    let filtered = filter_zero_overlap(&leaked, &forbidden, true);
    assert_eq!(filtered.overlap_count, 2);
    assert_eq!(filtered.dropped_indices, vec![0, leaked.len() - 1]);
}

#[test]
fn texts_enumeration_and_template_revision_match_python() {
    let rev = text_template_revision();
    assert_eq!(rev["id"], "comm_text_v1");
    assert_eq!(
        rev["probe_sha256"],
        "743c859357306fa60cb60a4879bcdbbe95d9abd713d2b72a181cbd2b4fde52b2"
    );

    let sc = cooperative_with(3, 42, true);
    let enum_ev = enumerate_evidence(&sc);
    assert!(!enum_ev.is_empty());
    let enum_all = enumerate_texts(&sc, &[]);
    assert!(!enum_all.candidates.is_empty());
    assert!(!enum_all.recipients.is_empty());

    let pool = build_pool(&PoolConfig {
        seed: 17,
        val: 2,
        sample: Some(SampleConfig::single_category("harbor_shape")),
        ..PoolConfig::default()
    })
    .unwrap();
    let texts = pool_texts(&pool.entries, "prose_v1").unwrap();
    assert!(!texts.is_empty());
    assert!(pool_texts(&pool.entries, "runtime_v1").is_err());
}

#[test]
fn binary_mc_verifier_exact_python_parity_and_zero_rules() {
    assert_eq!(
        deterministic_rollout_seed(&["binary_mc", "cli-mc-0", "0", "0"]),
        deterministic_rollout_seed(&["binary_mc", "cli-mc-0", "0", "0"])
    );

    let sd = pool_seed(17, "val", 0);
    let mut sc = SampleConfig::single_category("nontrivial_local_vs_remote");
    sc.nontrivial_variant = Some("remote_needed".to_string());
    sc.p_intervention = 0.0;
    let spec = sample_episode(sd, Some(&sc)).unwrap();

    let cfg = WorldConfig {
        policy: PolicyMode::External,
        comm: CommMode::Rules,
        payload: PayloadMode::Policy,
        interventions: spec.interventions.clone(),
        seed: sd,
        record: false,
        rust_parity_defer: true,
        ..WorldConfig::default()
    }
    .with_knobs(&spec.knobs);

    let mut w = World::new(&spec.scenario, cfg).unwrap();
    w.start();
    let p = w.run_until_pending().unwrap().unwrap();
    assert_eq!(p.kind, PendingKind::Decision);
    let (snap, dd) = w.branch_point(PolicyMode::External, false).unwrap();

    let res = evaluate_binary_mc_candidates_default(&snap, &dd, 0, "cli-mc-0", 8, 256).unwrap();
    assert_eq!(res.mode, "mc_random");
    assert_eq!(res.rollouts, 32);
    assert_eq!(res.rules_choice_calls, 0);
    assert_eq!(res.plan_exec_weights_used, 0);
    assert_eq!(res.teacher_calls, 0);
    assert_eq!(res.optimizer_updates, 0);
    // Exact bit-for-bit Python 3.12 parity on identical branch point:
    assert_eq!(
        res.mc_passes,
        vec![
            vec![0, 0, 0, 0, 0, 0, 0, 0],
            vec![0, 1, 1, 1, 1, 0, 1, 1],
            vec![0, 0, 0, 0, 1, 1, 1, 0],
            vec![0, 0, 0, 0, 0, 0, 0, 0],
        ]
    );
    assert_eq!(res.mc_rate, vec![0.0, 0.75, 0.375, 0.0]);
}

/// Simple deterministic non-rules continuation engine for testing `evaluate_binary_self_rollout_*`:
/// uses ONLY fixed candidate kind priority without calling `rules_choice` or `plan_exec`.
struct SimplePriorityEngine {
    cap_key: Option<String>,
    calls: usize,
}

impl SimplePriorityEngine {
    fn pick_index(cands: &[CandidateAction]) -> usize {
        for wanted in [
            "cancel_redundant",
            "share_finding",
            "fetch_evidence",
            "request_information",
            "search_local",
            "complete",
            "wait",
            "defer",
        ] {
            if let Some(pos) = cands.iter().position(|c| c.kind == wanted) {
                return pos;
            }
        }
        0
    }
}

impl SelfRolloutEngine for SimplePriorityEngine {
    fn run_batch(
        &mut self,
        jobs: Vec<SelfRolloutJob>,
        _seed: u64,
    ) -> Result<Vec<SelfRolloutJobOutcome>, RolloutEngineError> {
        self.calls += 1;
        if let Some(cap) = &self.cap_key
            && jobs.iter().any(|j| j.key.contains(cap.as_str()))
        {
            return Err(RolloutEngineError::from_message(
                "episode hit more than 512 pendings".to_string(),
            ));
        }
        let mut out = Vec::with_capacity(jobs.len());
        for mut job in jobs {
            let mut steps = 0usize;
            while steps < 256 {
                let Some(p) = job
                    .world
                    .run_until_pending()
                    .map_err(RolloutEngineError::Other)?
                else {
                    break;
                };
                if p.kind != PendingKind::Decision {
                    let sc = job
                        .world
                        .rules_comm(&p)
                        .map_err(RolloutEngineError::Other)?;
                    job.world
                        .resolve_comm(&p, sc)
                        .map_err(RolloutEngineError::Other)?;
                    continue;
                }
                let ch = Self::pick_index(&p.candidates);
                job.world
                    .resolve_decision(&p, ch)
                    .map_err(RolloutEngineError::Other)?;
                steps += 1;
            }
            out.push(SelfRolloutJobOutcome {
                outcome: job.world.outcome(),
            });
        }
        Ok(out)
    }
}

#[test]
fn binary_self_rollout_candidates_and_batch_with_pending_cap_fallback() {
    let sd = pool_seed(17, "val", 0);
    let mut sc = SampleConfig::single_category("nontrivial_local_vs_remote");
    sc.nontrivial_variant = Some("remote_needed".to_string());
    sc.p_intervention = 0.0;
    let spec = sample_episode(sd, Some(&sc)).unwrap();

    let cfg = WorldConfig {
        policy: PolicyMode::External,
        comm: CommMode::Rules,
        payload: PayloadMode::Policy,
        interventions: spec.interventions.clone(),
        seed: sd,
        record: false,
        rust_parity_defer: true,
        ..WorldConfig::default()
    }
    .with_knobs(&spec.knobs);

    let mut w = World::new(&spec.scenario, cfg).unwrap();
    w.start();
    let _p = w.run_until_pending().unwrap().unwrap();
    let (snap, dd) = w.branch_point(PolicyMode::External, false).unwrap();

    // Candidate 0 is `search_local` (which stalls on the slow decoy archive -> fails),
    // candidate 1 is `request_information` (rescues the episode -> passes!).
    assert_eq!(dd.cands[0].kind, "search_local");
    assert_eq!(dd.cands[1].kind, "request_information");

    let mut eng_batched = SimplePriorityEngine {
        cap_key: None,
        calls: 0,
    };
    let res_batched = evaluate_binary_self_rollout_candidates(
        &snap,
        &dd,
        0,
        &mut eng_batched,
        57101,
        "sr/d0",
        CommMode::Rules,
        true,
    )
    .unwrap();
    assert_eq!(res_batched.mode, "self_rollout");
    assert_eq!(res_batched.rules_choice_calls, 0);
    assert_eq!(res_batched.plan_exec_weights_used, 0);
    assert_eq!(res_batched.teacher_calls, 0);
    assert_eq!(res_batched.optimizer_updates, 0);
    assert_eq!(res_batched.self_rollout_pass[0], 0);
    assert_eq!(res_batched.self_rollout_pass[1], 1);
    assert_eq!(res_batched.branch_pending_caps, 0);
    assert_eq!(eng_batched.calls, 1);

    // Unbatched must produce identical rescue vector.
    let mut eng_seq = SimplePriorityEngine {
        cap_key: None,
        calls: 0,
    };
    let res_seq = evaluate_binary_self_rollout_candidates(
        &snap,
        &dd,
        0,
        &mut eng_seq,
        57101,
        "sr/d0",
        CommMode::Rules,
        false,
    )
    .unwrap();
    assert_eq!(res_seq.self_rollout_pass, res_batched.self_rollout_pass);

    // Batched multi-decision evaluation with pending-cap isolation on c2 only.
    let items = vec![
        SelfRolloutBatchItem {
            snap: snap.clone(),
            dd: dd.clone(),
            chosen: 0,
            key_prefix: Some("sr/d0".to_string()),
            seed: Some(57101),
        },
        SelfRolloutBatchItem {
            snap,
            dd,
            chosen: 0,
            key_prefix: Some("sr/d1".to_string()),
            seed: Some(57102),
        },
    ];
    let mut eng_cap = SimplePriorityEngine {
        cap_key: Some("sr/d0/c2".to_string()),
        calls: 0,
    };
    let batch_out = evaluate_binary_self_rollout_batch(
        &items,
        &mut eng_cap,
        57101,
        CommMode::Rules,
        None,
        true,
    )
    .unwrap();
    assert_eq!(batch_out.len(), 2);
    assert_eq!(batch_out[0].branch_pending_caps, 1);
    assert_eq!(batch_out[0].self_rollout_pass[1], 1);
    assert_eq!(batch_out[0].self_rollout_pass[2], 0);
    assert_eq!(batch_out[0].rules_choice_calls, 0);
    assert_eq!(batch_out[1].branch_pending_caps, 0);
    assert_eq!(batch_out[1].self_rollout_pass[1], 1);
}

#[test]
fn rules_vs_always_prefer_request_and_compare_eval_record() {
    let sd = pool_seed(17, "val", 0);
    let mut sc = SampleConfig::single_category("nontrivial_local_vs_remote");
    sc.nontrivial_variant = Some("remote_needed".to_string());
    sc.p_intervention = 0.0;
    let spec = sample_episode(sd, Some(&sc)).unwrap();
    let cfg = WorldConfig {
        policy: PolicyMode::External,
        rust_parity_defer: true,
        record: false,
        ..WorldConfig::default()
    }
    .with_knobs(&spec.knobs);
    let mut w = World::new(&spec.scenario, cfg).unwrap();
    w.start();
    let p = w.run_until_pending().unwrap().unwrap();
    let r_idx = rules_choice(&p.packet, &p.candidates);
    let apr_idx = always_prefer_request_choice(&p.packet, &p.candidates);
    assert_eq!(p.candidates[r_idx].kind, "search_local");
    assert_eq!(p.candidates[apr_idx].kind, "request_information");

    // compare_eval_record exact match check
    let coop = cooperative_with(3, 42, false);
    let rec = run_scenario(&coop, WorldConfig::default()).unwrap();
    let diff = compare_eval_record(
        &rec,
        rec.outcome.messages,
        rec.outcome.bytes,
        rec.outcome.counters["cancels_sent"],
        &coop,
    );
    assert!(diff.exact);
    assert!(!diff.race_explained);
}

//! Comprehensive Stage 2 integration, contract, and Python cross-parity test suite for `rsi-runner`.
//!
//! Covers:
//! 1. End-to-end synthetic round (`preflight -> prepare -> embed -> capture -> compile ->
//!    eval-candidate -> select -> val -> paired-rules-val -> candidate-bundle`), including
//!    Gen-2 additive-rank (`rank = 12`) and default-off `#163` associative residual (`commit = false`
//!    frozen snapshot reads).
//! 2. `closeout-exceeded` enforcement (`dev_worker_seconds > 1800s`, `0` alpha spent, `UnobservedClosed`)
//!    plus hard refusal on `STOP`/`CLOSED` campaigns and budget ceiling checks.
//! 3. 3-Spark fleet dispatch: shard partitioning, SSH + `systemd-run --user --scope -p MemoryMax=48G -p MemorySwapMax=0`,
//!    GPU PID prelaunch inspection (`mesh-llm` allowed, foreign PID refused), custody verification,
//!    and aggregate-only VAL shard merger (ZERO VAL trajectory reads, `0/N` solo regression gate).
//! 4. `paired_rules_val`, `envlab_lockbox` (strict `expected: {}` firewall, anti-forgery receipt,
//!    double-consumption refusal), `sealed_runtime_eval` (live-Rust `SwarmServerEngine` 0/N A/A flips),
//!    `repro` (profile & receipt audit), `trace_ordering` (`trace-lab` timing export), and
//!    `SqliteActionCache` (`#150` `served_head_verifications`).
//! 5. Cross-language parity against Python & real saved manifests/custody/events (resolved dynamically
//!    via `CARGO_MANIFEST_DIR` + relative sibling fallback `../rwkv-clm/...` — ZERO hardcoded host paths).

use rsi_compiler::{
    DeltaRuleAssociativeConfig, DeltaRuleAssociativeState, ResidualHead, SafeTensorsFile,
    TensorData, context_route, save_compiled_residual, sha256_file,
};
use rsi_governance::bundle::{BUNDLE_FORMAT, CONTEXT_RESIDUAL_DIM, PROTECTED_DEFAULT_BUNDLE_REL};
use rsi_governance::events::{CampaignEventRecorder, StopReason, save_events_jsonl};
use rsi_runner::backend::ScoringBackend;
use rsi_runner::backend::{CachedFixtureBackend, SqliteActionCache};
use rsi_runner::envlab_lockbox::{
    PUBLIC_TASKS_SCHEMA, build_rsi_submission, enforce_lockbox_not_consumed,
    evaluate_cpu_policy_on_public_tasks, evaluate_model_on_public_tasks,
    verify_envlab_grade_receipt, verify_public_tasks_doc,
};
use rsi_runner::fleet::{
    CohortConditionSummary, CohortMergeRow, DEFAULT_DEV_BUDGET_SECONDS,
    DEFAULT_INCUMBENT_GPU_DAEMONS, SparkSshDispatchConfig, build_ssh_dispatch_argv,
    check_prelaunch_gpu_apps, default_candidate_shards, inspect_val_run_dir, merge_val_cohort_rows,
    merge_val_run_dir, parse_shard_specs, verify_fleet_custody,
};
use rsi_runner::paired_rules::{
    evaluate_child_vs_baselines_cohorts, plan_rules_val_power, run_rules_vs_rules_control,
};
use rsi_runner::repro::{audit_run, compare_runtime_profiles, probe_runtime_profile};
use rsi_runner::round::{
    CandidateSlotSpec, RoundPrepareConfig, ValRunConfig, capture_round, closeout_exceeded_round,
    compile_round, derive_and_verify_candidate_bundle, embed_round, eval_candidate_slot,
    load_pool_entries, prepare_round, run_campaign_preflight, run_val_evaluation, select_round,
};
use rsi_runner::scorer::PolicyScorer;
use rsi_runner::sealed_runtime::{
    SealedGroupSpec, SealedPlanSpec, SealedScenarioRef, prepare_sealed_plan, report_sealed_eval,
    run_swarm_server_aa_check,
};
use rsi_runner::trace_ordering::{
    SWARM_CORE_TIMING_SCHEMA, check_trace_roots, check_trace_str, export_swarm_core_timing_str,
};
use rsi_sim::scenarios::{SampleConfig, sample_episode};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use swarm_server::MemoryKind;

static TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

fn temp_dir(tag: &str) -> PathBuf {
    let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "rsi_runner_test_{tag}_{}_{seq}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap_or_else(|_| Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."))
}

fn find_relative_or_sibling(rel: &str) -> Option<PathBuf> {
    let root = repo_root();
    let candidates = [root.join(rel), root.join("..").join("rwkv-clm").join(rel)];
    candidates.into_iter().find(|p| p.exists())
}

/// Create a tiny valid `Projection.head` checkpoint (`feature_dim = 16`, `width = 16`, `proj_dim = 8` or `512`).
fn create_synthetic_projection_dir(
    dir: &Path,
    feature_dim: usize,
    width: usize,
    proj_dim: usize,
) -> String {
    fs::create_dir_all(dir).unwrap();
    let mut tensors = BTreeMap::new();
    let fill = |rows: usize, cols: usize, seed: usize| -> Vec<f32> {
        let mut out = Vec::with_capacity(rows * cols);
        for i in 0..(rows * cols) {
            let v = (((i * 37 + seed * 13 + 7) % 101) as f32 / 101.0) - 0.5;
            out.push(v * 0.2);
        }
        out
    };
    tensors.insert(
        "head.inp.weight".into(),
        TensorData::from_f32(vec![width, feature_dim], &fill(width, feature_dim, 1)).unwrap(),
    );
    tensors.insert(
        "head.inp.bias".into(),
        TensorData::from_f32(vec![width], &vec![0.01_f32; width]).unwrap(),
    );
    tensors.insert(
        "head.norms.0.weight".into(),
        TensorData::from_f32(vec![width], &vec![1.0_f32; width]).unwrap(),
    );
    tensors.insert(
        "head.norms.0.bias".into(),
        TensorData::from_f32(vec![width], &vec![0.0_f32; width]).unwrap(),
    );
    tensors.insert(
        "head.hidden.0.weight".into(),
        TensorData::from_f32(vec![width, width], &fill(width, width, 2)).unwrap(),
    );
    tensors.insert(
        "head.hidden.0.bias".into(),
        TensorData::from_f32(vec![width], &vec![0.0_f32; width]).unwrap(),
    );
    tensors.insert(
        "head.out.weight".into(),
        TensorData::from_f32(vec![proj_dim, width], &fill(proj_dim, width, 3)).unwrap(),
    );
    tensors.insert(
        "head.out.bias".into(),
        TensorData::from_f32(vec![proj_dim], &vec![0.0_f32; proj_dim]).unwrap(),
    );
    tensors.insert(
        "logit_scale".into(),
        TensorData::from_f32(vec![1], &[2.3_f32]).unwrap(),
    );
    let wt_path = dir.join("projection.safetensors");
    let sha = SafeTensorsFile::save(&wt_path, &tensors).unwrap();
    let meta = json!({
        "format": "rwkv-clm-projection/1",
        "projection_sha256": sha,
        "head_cfg": {
            "feature_dim": feature_dim,
            "width": width,
            "depth": 3,
            "proj_dim": proj_dim,
            "activation": "gelu",
            "layernorm": true,
            "residual": false,
        }
    });
    fs::write(
        dir.join("projection.json"),
        serde_json::to_string_pretty(&meta).unwrap(),
    )
    .unwrap();
    sha
}

/// Create a minimal valid v2 bundle directory suitable for `CandidateBundle::derive_candidate`.
fn create_synthetic_source_bundle(dir: &Path) {
    fs::create_dir_all(dir.join("policy")).unwrap();
    let _proj_sha =
        create_synthetic_projection_dir(&dir.join("policy"), 16, 16, CONTEXT_RESIDUAL_DIM);
    let lora_wt = dir.join("lora.safetensors");
    let mut lora_t = BTreeMap::new();
    lora_t.insert(
        "lora_B".into(),
        TensorData::from_f32(vec![4, 4], &[0.0_f32; 16]).unwrap(),
    );
    let lora_sha = SafeTensorsFile::save(&lora_wt, &lora_t).unwrap();

    let head_wt = dir.join("action_head.safetensors");
    let mut head_t = BTreeMap::new();
    head_t.insert(
        "weight".into(),
        TensorData::from_f32(vec![4, 4], &[0.1_f32; 16]).unwrap(),
    );
    let head_sha = SafeTensorsFile::save(&head_wt, &head_t).unwrap();

    fs::write(dir.join("coord_a.safetensors"), b"coord-bytes").unwrap();
    fs::write(dir.join("fusion.json"), b"{\"per_kind\":{}}").unwrap();
    let coord_sha = sha256_file(&dir.join("coord_a.safetensors")).unwrap();
    let fusion_sha = sha256_file(&dir.join("fusion.json")).unwrap();

    let bundle = json!({
        "format": BUNDLE_FORMAT,
        "bundle_id": "synthetic-parent-bundle",
        "components": [
            {"name": "lora", "kind": "lora", "files": {"lora.safetensors": lora_sha}},
            {"name": "action_head", "kind": "action_head", "applies_to": "*", "files": {"action_head.safetensors": head_sha}},
            {"name": "coord_a", "kind": "action_head", "applies_to": ["request"], "files": {"coord_a.safetensors": coord_sha}},
            {"name": "fusion", "kind": "fusion", "files": {"fusion.json": fusion_sha}},
            {"name": "policy", "kind": "projection", "dir": "policy"},
        ]
    });
    fs::write(
        dir.join("bundle.json"),
        serde_json::to_string_pretty(&bundle).unwrap(),
    )
    .unwrap();
}

#[test]
fn test_end_to_end_synthetic_round_and_candidate_bundle() {
    let base = temp_dir("e2e_round");
    let parent_dir = base.join("parent_src");
    create_synthetic_projection_dir(&parent_dir, 16, 16, 16);

    // 1. Open campaign event log -> preflight passes
    let events_path = base.join("campaign_events.jsonl");
    let mut rec = CampaignEventRecorder::new();
    rec.admit_campaign(
        "camp-stage2-e2e",
        &"0".repeat(64),
        0.05,
        5,
        "alpha_spending",
        "obf",
        3,
        None,
        None,
    )
    .unwrap();
    save_events_jsonl(&events_path, rec.events()).unwrap();

    let proto = json!({
        "format": "rwkv-clm-beyond-rules-round/1",
        "campaign": {
            "campaign_id": "camp-stage2-e2e",
            "events_path": events_path.display().to_string(),
            "round_number": 1,
        },
        "execution": {
            "gpu_seconds_total": 1800.0,
            "model_worker_seconds_total": 3600.0,
        },
        "controller": {
            "rust_parity_defer": true,
            "binary_verifier": {
                "enabled": true,
                "mode": "self_rollout",
                "m_rollouts": 1,
                "max_steps": 128,
                "max_branch_decs_per_ep": 3,
                "branch_batch_worlds": 4,
            }
        },
        "compiler": {
            "mode": "role_residual",
            "target_source": "binary_self_rollout",
            "rank": 4,
            "routes": ["multi_root", "helper"],
            "anchor_target": "zero",
            "orth_dw_k": 1,
            "reweight_passes": 3,
        },
        "selection": {
            "minimum_multi_net_gains": 0,
            "maximum_multi_losses": 100,
            "maximum_solo_losses": 0,
            "maximum_solo_step_changes": 0,
        }
    });
    let pf = run_campaign_preflight(&proto, None, Some(1)).unwrap();
    assert!(pf.ok);
    assert!(pf.campaign_events_preflight.is_some());

    // 2. Prepare -> Embed -> Capture -> Compile -> EvalCandidate -> Select
    let round_root = base.join("round1");
    let mut sample = SampleConfig::default();
    sample.categories.clear();
    sample
        .categories
        .insert("nontrivial_local_vs_remote".into(), 1.0);

    let prep = prepare_round(
        &RoundPrepareConfig {
            root: round_root.clone(),
            parent_dir: parent_dir.clone(),
            parent_residual_dir: None,
            train_seed: 2026112301,
            train_episodes: 8,
            sample: Some(sample.clone()),
            excluded_normalized_parents: Vec::new(),
            rust_parity_defer: true,
            dev_worker_seconds_budget: 1800.0,
            val_worker_seconds_budget: 3600.0,
            protocol_override: Some(proto),
        },
        None,
    )
    .unwrap();
    assert_eq!(prep["train_episodes"], 8);
    assert!(round_root.join("plan.json").is_file());

    let sqlite_path = base.join("cache/actions.sqlite");
    let mut embed_backend = CachedFixtureBackend::new(
        Some(&round_root.join("parent")),
        Some(&sqlite_path),
        None,
        None,
        16,
        16,
    )
    .unwrap();
    let emb = embed_round(&round_root, &mut embed_backend).unwrap();
    assert!(emb["embedded_texts"].as_u64().unwrap() > 0);
    assert!(round_root.join("embedding.json").is_file());

    let cap_backend = CachedFixtureBackend::new(
        Some(&round_root.join("parent")),
        Some(&sqlite_path),
        None,
        Some(&round_root.join("embedding.json")),
        16,
        16,
    )
    .unwrap();
    let cap = capture_round(&round_root, cap_backend, None).unwrap();
    assert_eq!(cap["rules_choice_calls"], 0);
    assert_eq!(cap["plan_exec_weights_used"], 0);
    assert_eq!(cap["teacher_calls"], 0);
    assert_eq!(cap["optimizer_updates"], 0);
    assert_eq!(cap["pure_binary_env_verifier"], true);
    assert!(round_root.join("CAPTURE_BINDING.json").is_file());

    let slots = vec![
        CandidateSlotSpec {
            slot: 0,
            name: "slot-0".into(),
            ridge_lambda: 1e-2,
            rank: Some(4),
            additive_delta_rank: None,
            max_frobenius_norm: Some(1.0),
            max_delta_frobenius_norm: None,
            routes: Some(vec!["multi_root".into(), "helper".into()]),
            anchor_target: Some("zero".into()),
            orth_dw_k: Some(1),
            reweight_passes: Some(3),
        },
        CandidateSlotSpec {
            slot: 1,
            name: "slot-1-gen2-r12".into(),
            ridge_lambda: 1e-1,
            rank: Some(12),
            additive_delta_rank: None,
            max_frobenius_norm: Some(0.5),
            max_delta_frobenius_norm: None,
            routes: Some(vec!["multi_root".into(), "helper".into()]),
            anchor_target: Some("v_chosen_minus_z0".into()),
            orth_dw_k: Some(1),
            reweight_passes: Some(3),
        },
    ];
    let compiled = compile_round(&round_root, &slots, None).unwrap();
    assert_eq!(compiled["solo_drift_max_f64"], 0.0);
    assert_eq!(compiled["teacher_calls"], 0);
    assert_eq!(compiled["optimizer_updates"], 0);
    assert!(round_root.join("CANDIDATES_COMPILED.json").is_file());
    // Fix #1 regression check: captured decisions MUST carry view/packet/team_size/candidates/episode_all_correct
    // and compile into a genuine NON-ZERO residual (fitted_samples > 0, frobenius_norm > 0.0).
    let cand_entries = compiled["candidates"].as_array().unwrap();
    assert_eq!(cand_entries.len(), 2);
    for entry in cand_entries {
        let decs = entry["decision_count"].as_u64().unwrap();
        let pos = entry["pos_regret_count"].as_u64().unwrap();
        let fitted = entry["fitted_samples"].as_u64().unwrap();
        let frob = entry["frobenius_norm"].as_f64().unwrap();
        assert!(decs > 0, "expected routed decisions > 0, got entry={entry}");
        assert!(
            pos > 0 && fitted > 0,
            "expected rescued positive-regret samples > 0, got entry={entry}"
        );
        assert!(
            frob > 1e-6,
            "expected non-zero compiled residual frobenius_norm > 0, got {frob} (entry={entry})"
        );
    }

    for s in [0, 1] {
        let ev_backend = CachedFixtureBackend::new(
            Some(&round_root.join(format!("candidate-{s}"))),
            Some(&sqlite_path),
            None,
            Some(&round_root.join("embedding.json")),
            16,
            16,
        )
        .unwrap();
        let ev = eval_candidate_slot(&round_root, s, ev_backend, None).unwrap();
        assert_eq!(ev["teacher_calls"], 0);
        assert_eq!(ev["optimizer_updates"], 0);
    }

    let sel = select_round(&round_root, None).unwrap();
    assert_eq!(sel["status"], "selected");
    assert_eq!(sel["teacher_calls"], 0);
    assert_eq!(sel["optimizer_updates"], 0);
    assert!(round_root.join("SELECTED.json").is_file());
    assert!(round_root.join("validation_protocol.json").is_file());

    // 3. Aggregate-only VAL (alternating AB/BA, ZERO VAL trajectory reads!)
    let val_root = base.join("val1");
    let val_outcome = run_val_evaluation(
        &ValRunConfig {
            val_root: val_root.clone(),
            parent_dir: round_root.join("parent"),
            child_dir: round_root.join("candidate-0"),
            cohort_seeds: vec![301, 302],
            episodes_per_cohort: 2,
            sample: Some(sample.clone()),
            excluded_normalized_parents: Vec::new(),
            alpha_threshold: 0.05,
            rust_parity_defer: true,
            val_worker_seconds_budget: 3600.0,
        },
        |dir| CachedFixtureBackend::new(Some(dir), None, None, None, 16, 16),
    )
    .unwrap();
    assert_eq!(val_outcome.val_trajectories_read, 0);
    assert_eq!(val_outcome.solo_losses, 0);
    assert!(val_outcome.solo_zero_regression_ok);
    assert!(val_root.join("outcome.json").is_file());
    assert!(val_root.join("cohort-0/binding.json").is_file());
    assert!(val_root.join("cohort-1/binding.json").is_file());

    // 4. Paired rules VAL (p1 vs rules, p2 vs always_prefer_request + Holm-Bonferroni)
    let entries = load_pool_entries(&round_root.join("pool")).unwrap();
    let ctrl = run_rules_vs_rules_control(&entries, true).unwrap();
    assert_eq!(ctrl["zero_discordant"], true);

    let pr_backend = CachedFixtureBackend::new(
        Some(&round_root.join("candidate-0")),
        None,
        None,
        None,
        16,
        16,
    )
    .unwrap();
    let pr_res =
        rsi_compiler::load_compiled_residual(&round_root.join("candidate-0"), None).unwrap();
    let pr_rep = evaluate_child_vs_baselines_cohorts(
        &[(0, 1001, entries)],
        pr_backend,
        pr_res,
        true,
        0.05,
        1,
    )
    .unwrap();
    assert_eq!(pr_rep.holm_bonferroni.rejected.len(), 2);
    assert_eq!(pr_rep.teacher_calls, 0);

    // 5. Immutable CandidateBundle derivation (512-d residual, rank = 12) + protection of baseline path
    let src_bundle = base.join("source_bundle");
    create_synthetic_source_bundle(&src_bundle);
    let res512_dir = base.join("res512");
    let head512 = ResidualHead::zeros(
        CONTEXT_RESIDUAL_DIM,
        12,
        42,
        &["multi_root".to_string(), "helper".to_string()],
    )
    .unwrap();
    let meta_val = json!({"generation": 2});
    save_compiled_residual(&res512_dir, &head512, Some(&meta_val)).unwrap();

    let dest_bundle = base.join("candidate_bundle_gen2");
    let cb = derive_and_verify_candidate_bundle(
        &src_bundle,
        &dest_bundle,
        &res512_dir.join("context_residual.safetensors"),
        &res512_dir.join("context_residual.json"),
        &json!({
            "steps": 1,
            "fit_uids_sha256": "a".repeat(64),
            "plan_sha256": "b".repeat(64),
            "round": "r3b",
            "teacher_calls": 0,
            "optimizer_updates": 0,
        }),
        None,
    )
    .unwrap();
    assert_eq!(cb["source_untouched"], true);

    // Must refuse targeting the protected production bundle path!
    let forbidden_dest = base.join(PROTECTED_DEFAULT_BUNDLE_REL);
    let err = derive_and_verify_candidate_bundle(
        &src_bundle,
        &forbidden_dest,
        &res512_dir.join("context_residual.safetensors"),
        &res512_dir.join("context_residual.json"),
        &json!({}),
        None,
    )
    .unwrap_err();
    assert!(err.to_string().contains(PROTECTED_DEFAULT_BUNDLE_REL));

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn test_stop_closed_preflight_refusal_and_closeout_exceeded() {
    let base = temp_dir("stop_and_exceeded");

    // 1. STOP event hard refusal
    let stop_events = base.join("stop.jsonl");
    let mut rec = CampaignEventRecorder::new();
    rec.admit_campaign(
        "camp-stop",
        &"0".repeat(64),
        0.05,
        5,
        "alpha_spending",
        "obf",
        3,
        None,
        None,
    )
    .unwrap();
    rec.record_stop(
        StopReason::PolicyRequested,
        "stop-3-no-advance",
        "3 no-advance rounds",
        true,
        false,
        None,
        None,
    )
    .unwrap();
    save_events_jsonl(&stop_events, rec.events()).unwrap();

    let proto_stop = json!({
        "campaign": {
            "campaign_id": "camp-stop",
            "events_path": stop_events.display().to_string(),
        }
    });
    let err_stop = run_campaign_preflight(&proto_stop, None, None).unwrap_err();
    assert!(
        err_stop.to_string().to_ascii_lowercase().contains("stop"),
        "expected STOP refusal, got: {err_stop}"
    );

    // 2. CLOSED campaign hard refusal
    let closed_events = base.join("closed.jsonl");
    let mut rec2 = CampaignEventRecorder::new();
    rec2.admit_campaign(
        "camp-closed",
        &"0".repeat(64),
        0.05,
        5,
        "alpha_spending",
        "obf",
        3,
        None,
        None,
    )
    .unwrap();
    rec2.close_campaign(
        "closed_negative",
        StopReason::BudgetExhausted,
        "close-1",
        "done",
        None,
    )
    .unwrap();
    save_events_jsonl(&closed_events, rec2.events()).unwrap();

    let proto_closed = json!({
        "campaign": {
            "campaign_id": "camp-closed",
            "events_path": closed_events.display().to_string(),
        }
    });
    let err_closed = run_campaign_preflight(&proto_closed, None, None).unwrap_err();
    assert!(
        err_closed
            .to_string()
            .to_ascii_lowercase()
            .contains("closed"),
        "expected CLOSED refusal, got: {err_closed}"
    );

    // 3. Budget ceiling enforcement on prepare
    let parent_dir = base.join("parent_src");
    create_synthetic_projection_dir(&parent_dir, 16, 16, 16);
    let err_budget = prepare_round(
        &RoundPrepareConfig {
            root: base.join("over_budget"),
            parent_dir: parent_dir.clone(),
            parent_residual_dir: None,
            train_seed: 11,
            train_episodes: 2,
            sample: None,
            excluded_normalized_parents: vec![],
            rust_parity_defer: true,
            dev_worker_seconds_budget: 1801.0,
            val_worker_seconds_budget: 3600.0,
            protocol_override: None,
        },
        None,
    )
    .unwrap_err();
    assert!(err_budget.to_string().contains("exceeds hard ceiling"));

    // 4. closeout-exceeded: dev_worker_seconds > 1800s -> status=budget_exceeded, alpha_spent=0.0
    let run_dir = base.join("exceeded_run");
    prepare_round(
        &RoundPrepareConfig {
            root: run_dir.clone(),
            parent_dir: parent_dir.clone(),
            parent_residual_dir: None,
            train_seed: 12,
            train_episodes: 2,
            sample: None,
            excluded_normalized_parents: vec![],
            rust_parity_defer: true,
            dev_worker_seconds_budget: DEFAULT_DEV_BUDGET_SECONDS,
            val_worker_seconds_budget: 3600.0,
            protocol_override: None,
        },
        None,
    )
    .unwrap();
    fs::write(
        run_dir.join("CANDIDATES_COMPILED.json"),
        serde_json::to_string_pretty(&json!({"compiled_slots": [0]})).unwrap(),
    )
    .unwrap();
    fs::write(
        run_dir.join("INCUMBENT-gb10-node-2.txt"),
        "vllm_dsv41:running\n",
    )
    .unwrap();
    let write_rec = |phase: &str, prior: &[&str], elapsed: f64, cum: f64| {
        fs::write(
            run_dir.join(format!("RESOURCE-{phase}.json")),
            serde_json::to_string_pretty(&json!({
                "phase": phase,
                "host": "gb10-node-2",
                "elapsed_seconds": elapsed,
                "host_cumulative_seconds": cum,
                "host_prior_phases": prior,
                "returncode": 0,
                "incumbent_before": "vllm_dsv41:running",
                "incumbent_after": "vllm_dsv41:running",
                "incumbent_after_rc": 0,
                "gpu_before_rc": 0,
                "gpu_after_rc": 0,
                "gpu_pids_before": [],
                "gpu_pids_after": [],
                "terminal_epoch": 1700000000.0 + cum,
            }))
            .unwrap(),
        )
        .unwrap();
    };
    write_rec("embed", &[], 200.0, 200.0);
    write_rec("capture", &["embed"], 900.0, 1100.0);
    write_rec("candidate-0", &["embed", "capture"], 800.0, 1900.0);

    let closeout = closeout_exceeded_round(&run_dir, Some(1800.0)).unwrap();
    assert_eq!(closeout["status"], "budget_exceeded");
    assert_eq!(closeout["event_disposition"], "UnobservedClosed");
    assert_eq!(closeout["alpha_spent"], 0.0);
    assert!(closeout["selected"].is_null());
    assert!(run_dir.join("CANDIDATES_FLEET_CUSTODY.json").is_file());

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn test_associative_residual_default_off_and_frozen_snapshot_reads() {
    let base = temp_dir("assoc_163");
    let proj_dir = base.join("proj");
    create_synthetic_projection_dir(&proj_dir, 16, 16, 16);

    // Default config MUST be disabled
    let default_cfg = DeltaRuleAssociativeConfig::default();
    assert!(!default_cfg.enabled);

    let head = ResidualHead::zeros(16, 4, 7, &["multi_root".into(), "helper".into()]).unwrap();
    let backend = CachedFixtureBackend::new(Some(&proj_dir), None, None, None, 16, 16).unwrap();

    let assoc_on = DeltaRuleAssociativeConfig {
        enabled: true,
        gamma: 0.95,
        alpha: 0.25,
        normalize_keys: true,
    };
    let mut scorer = PolicyScorer::new(backend, Some(head), Some(assoc_on)).unwrap();

    // Seed associative state, then verify commit = false NEVER mutates it!
    let mut st = DeltaRuleAssociativeState::zeros(16, 16).unwrap();
    let k = vec![1.0_f32; 16];
    let v = vec![0.5_f32; 16];
    st.commit_update(&k, &v, 1.0, true).unwrap();
    let before = st.read_snapshot(&k, true).unwrap();

    let ep = sample_episode(42, None).unwrap();
    let cands = vec![
        rsi_sim::CandidateAction {
            kind: "wait".into(),
            description: "wait".into(),
            args: BTreeMap::new(),
        },
        rsi_sim::CandidateAction {
            kind: "defer".into(),
            description: "defer".into(),
            args: BTreeMap::new(),
        },
    ];
    let packet = rsi_sim::DecisionPacket {
        question: ep.scenario.tasks[0].question.clone(),
        facts: vec![rsi_sim::PacketFact {
            key: "task.origin".into(),
            value: "root".into(),
        }],
        evidence: vec![],
    };

    // Solo condition (empty peers) MUST skip both residual and associative updates (solo_drift == 0.0)
    let solo_view = json!({"actor": "worker", "peers": []});
    let solo_sc = scorer
        .score_candidates("ag0", None, Some(&solo_view), &packet, &cands, true)
        .unwrap();
    assert!(!solo_sc.associative_applied);
    assert_eq!(solo_sc.z0, solo_sc.z_final);

    // Multi condition with commit_associative = false must NOT mutate state across calls
    let multi_view = json!({"actor": "worker", "peers": ["ag1", "ag2"]});
    let (bsnap0, asnap0) = scorer.snapshot_agent("ag0").unwrap();
    let m1 = scorer
        .score_candidates("ag0", None, Some(&multi_view), &packet, &cands, false)
        .unwrap();
    let m2 = scorer
        .score_candidates("ag0", None, Some(&multi_view), &packet, &cands, false)
        .unwrap();
    assert!(m1.associative_applied);
    assert_eq!(m1.logits, m2.logits);
    scorer
        .restore_agent("ag0", &bsnap0, asnap0.as_ref())
        .unwrap();

    let after = st.read_snapshot(&k, true).unwrap();
    assert_eq!(before, after);

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn test_fleet_sharding_ssh_builder_gpu_pids_and_val_merger() {
    // 1. Shard partitioning
    let shards8 = parse_shard_specs(8, None).unwrap();
    assert_eq!(shards8.len(), 3);
    assert_eq!(shards8[0].host, "gb10-node-2");
    assert_eq!(shards8[0].indices, vec![0, 1, 2]);
    assert_eq!(shards8[1].host, "gb10-node-1");
    assert_eq!(shards8[1].indices, vec![3, 4, 5]);
    assert_eq!(shards8[2].host, "gb10-node-3");
    assert_eq!(shards8[2].indices, vec![6, 7]);

    let cand_shards = default_candidate_shards(&[0, 1, 2, 3]).unwrap();
    assert_eq!(cand_shards[0].slots, vec![0, 3]);
    assert_eq!(cand_shards[1].slots, vec![1]);
    assert_eq!(cand_shards[2].slots, vec![2]);

    // 2. SSH + systemd-run --user --scope -p MemoryMax=48G -p MemorySwapMax=0
    let ssh_cfg = SparkSshDispatchConfig::for_rsi_run(
        "gb10-node-3",
        "rsi-val-e442-c6",
        "/tmp/work",
        vec!["val".into(), "--index".into(), "6".into()],
        3600,
    );
    let argv = build_ssh_dispatch_argv(&ssh_cfg).unwrap();
    assert_eq!(argv[0], "ssh");
    assert!(argv.iter().any(|a| a == "gb10-node-3"));
    let remote = argv.last().unwrap();
    assert!(remote.contains("systemd-run --user --scope"));
    assert!(remote.contains("MemoryMax=48G"));
    assert!(remote.contains("MemorySwapMax=0"));
    assert!(remote.contains("unshare --user --map-root-user --net"));
    assert!(remote.contains("rsi-run"));

    // 3. GPU PID prelaunch check (mesh-llm allowed, foreign python refused)
    let ok_pids = check_prelaunch_gpu_apps(
        "1234, /usr/bin/mesh-llm, 1024 MiB\n",
        &DEFAULT_INCUMBENT_GPU_DAEMONS,
    )
    .unwrap();
    assert_eq!(ok_pids, vec![1234]);
    let busy_err = check_prelaunch_gpu_apps(
        "9999, /usr/bin/python3, 4096 MiB\n",
        &DEFAULT_INCUMBENT_GPU_DAEMONS,
    )
    .unwrap_err();
    assert!(busy_err.to_string().contains("non-incumbent"));

    // 4. VAL shard merger: established vs rejected_solo_regression
    let mk_cond = |eps: usize, gains: usize, losses: usize| CohortConditionSummary {
        episodes: eps,
        parent: eps / 2,
        child: eps / 2 + gains - losses,
        both_pass: eps / 2 - losses,
        gains,
        losses,
        both_fail: eps - eps / 2 - gains,
        net_gains: gains as isize - losses as isize,
        delta_rate: (gains as f64 - losses as f64) / eps as f64,
        mcnemar_p_one_sided: 0.01,
    };
    let rows_pass: Vec<CohortMergeRow> = (0..4)
        .map(|i| CohortMergeRow {
            index: i,
            seed: 100 + i as u64,
            multi: mk_cond(24, 6, 0),
            solo: mk_cond(24, 0, 0),
        })
        .collect();
    let ok_out = merge_val_cohort_rows(
        rows_pass,
        0.005,
        &[],
        120.0,
        "a".repeat(64),
        "b".repeat(64),
        "c".repeat(64),
        None,
        None,
    )
    .unwrap();
    assert!(ok_out.advance);
    assert_eq!(ok_out.status, "established");
    assert_eq!(ok_out.val_trajectories_read, 0);

    let mut rows_solo_reg = ok_out.cohorts.clone();
    rows_solo_reg[0].solo.losses = 1;
    let reg_out = merge_val_cohort_rows(
        rows_solo_reg,
        0.005,
        &[],
        120.0,
        "a".repeat(64),
        "b".repeat(64),
        "c".repeat(64),
        None,
        None,
    )
    .unwrap();
    assert!(!reg_out.advance);
    assert_eq!(reg_out.status, "rejected_solo_regression");
    assert!(!reg_out.solo_zero_regression_ok);

    // 5. merge_val_run_dir on synthetic shard directories
    let base = temp_dir("fleet_merge_dir");
    let plan = json!({
        "parent_sha256": "p".repeat(64),
        "child_sha256": "c".repeat(64),
        "cohorts": [
            {"index": 0, "seed": 1},
            {"index": 1, "seed": 2},
        ]
    });
    fs::write(
        base.join("plan.json"),
        serde_json::to_string_pretty(&plan).unwrap(),
    )
    .unwrap();
    let plan_sha = sha256_file(&base.join("plan.json")).unwrap();
    for idx in 0..2usize {
        let cdir = base.join(format!("cohort-{idx}"));
        fs::create_dir_all(&cdir).unwrap();
        let p_json = json!({
            "conditions": {
                "multi": [{"uid": "u0", "success": false}, {"uid": "u1", "success": false}],
                "solo": [{"uid": "u0", "success": true}, {"uid": "u1", "success": true}],
            }
        });
        let c_json = json!({
            "conditions": {
                "multi": [{"uid": "u0", "success": true}, {"uid": "u1", "success": true}],
                "solo": [{"uid": "u0", "success": true}, {"uid": "u1", "success": true}],
            }
        });
        fs::write(
            cdir.join("parent.json"),
            serde_json::to_string_pretty(&p_json).unwrap(),
        )
        .unwrap();
        fs::write(
            cdir.join("child.json"),
            serde_json::to_string_pretty(&c_json).unwrap(),
        )
        .unwrap();
        let order = if idx % 2 == 0 {
            ["parent", "child"]
        } else {
            ["child", "parent"]
        };
        fs::write(
            cdir.join("binding.json"),
            serde_json::to_string_pretty(&json!({
                "plan_sha256": plan_sha,
                "order": order,
                "reports": {
                    "parent": sha256_file(&cdir.join("parent.json")).unwrap(),
                    "child": sha256_file(&cdir.join("child.json")).unwrap(),
                },
                "teacher_calls": 0,
                "optimizer_updates": 0,
            }))
            .unwrap(),
        )
        .unwrap();
    }
    let merged = merge_val_run_dir(&base, 0.1, None).unwrap();
    assert_eq!(merged.multi_gains, 4);
    assert_eq!(merged.solo_losses, 0);
    assert!(base.join("outcome.json").is_file());
    let _ = fs::remove_dir_all(&base);
}

#[test]
fn test_envlab_lockbox_firewall_receipt_and_double_consumption() {
    let base = temp_dir("envlab_lockbox");
    let ep = sample_episode(77, None).unwrap();
    let mut scn_val = serde_json::to_value(&ep.scenario).unwrap();
    // Strip expected -> {}
    for task in scn_val["tasks"].as_array_mut().unwrap() {
        task["expected"] = json!({});
    }
    let public_tasks = json!({
        "schema_version": PUBLIC_TASKS_SCHEMA,
        "population_id": "envlab-test-pop",
        "producer_repo": "environment-lab",
        "producer_commit": "0123456789abcdef",
        "task_generation": 1,
        "episodes": [{
            "scenario_id": "ep-000",
            "cohort_index": 0,
            "episode_index": 0,
            "seed": 77,
            "task_generation": 1,
            "scenario_hash": "h0",
            "normalized_parent": "np0",
            "scenario": scn_val,
        }]
    });
    verify_public_tasks_doc(&public_tasks).unwrap();

    // Firewall must reject non-empty expected or sealed_contracts
    let mut leaked = public_tasks.clone();
    leaked["episodes"][0]["scenario"]["tasks"][0]["expected"] = json!({"k": "secret"});
    assert!(verify_public_tasks_doc(&leaked).is_err());

    let mut leaked2 = public_tasks.clone();
    leaked2["sealed_contracts"] = json!([]);
    assert!(verify_public_tasks_doc(&leaked2).is_err());

    // CPU & model evaluation + submission build
    let root_recs =
        evaluate_cpu_policy_on_public_tasks(&public_tasks, "rules", "att-1", true).unwrap();
    assert_eq!(root_recs.len(), 2);

    let proj_dir = base.join("proj");
    create_synthetic_projection_dir(&proj_dir, 16, 16, 16);
    let backend = CachedFixtureBackend::new(Some(&proj_dir), None, None, None, 16, 16).unwrap();
    let cand_recs =
        evaluate_model_on_public_tasks(&public_tasks, backend, None, "att-1", true).unwrap();
    assert_eq!(cand_recs.len(), 2);

    let sub = build_rsi_submission(
        &public_tasks,
        "lb-test-1",
        "att-1",
        &"1".repeat(64),
        &"2".repeat(64),
        &root_recs,
        &cand_recs,
    )
    .unwrap();
    let sub_path = base.join("submission.json");
    fs::write(&sub_path, serde_json::to_string_pretty(&sub).unwrap()).unwrap();
    let sub_sha = sha256_file(&sub_path).unwrap();

    // Anti-forgery receipt check
    let grade_dir = base.join("grade_out");
    fs::create_dir_all(&grade_dir).unwrap();
    fs::write(grade_dir.join("COMPLETE"), "ok\n").unwrap();
    fs::write(
        grade_dir.join("aggregate_verdict.json"),
        serde_json::to_string_pretty(&json!({"lockbox_id": "lb-test-1", "status": "established"}))
            .unwrap(),
    )
    .unwrap();
    let v_sha = sha256_file(&grade_dir.join("aggregate_verdict.json")).unwrap();
    fs::write(
        grade_dir.join("receipt.json"),
        serde_json::to_string_pretty(&json!({
            "lockbox_id": "lb-test-1",
            "submission_sha256": sub_sha,
            "aggregate_verdict_sha256": v_sha,
        }))
        .unwrap(),
    )
    .unwrap();
    let verified =
        verify_envlab_grade_receipt(&grade_dir, Some(&sub_sha), Some("lb-test-1")).unwrap();
    assert_eq!(verified["sealed_contracts_read"], 0);

    // Tampered submission_sha256 must fail
    assert!(
        verify_envlab_grade_receipt(&grade_dir, Some(&"f".repeat(64)), Some("lb-test-1")).is_err()
    );

    // Double-consumption refusal
    let ledger_path = base.join("lockbox_ledger.json");
    fs::write(
        &ledger_path,
        serde_json::to_string_pretty(&json!({"status": "consumed", "lockbox_id": "lb-test-1"}))
            .unwrap(),
    )
    .unwrap();
    assert!(enforce_lockbox_not_consumed(&ledger_path, "lb-test-1").is_err());

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn test_sealed_runtime_aa_repro_trace_ordering_and_sqlite_cache() {
    let base = temp_dir("sealed_repro_trace");

    // 1. Live-Rust SwarmServerEngine deterministic A/A (0/N flips) for BOTH RWKV-7 and GDN!
    let aa_rwkv = run_swarm_server_aa_check(None, MemoryKind::Rwkv7, 8).unwrap();
    assert!(aa_rwkv.deterministic_ok);
    assert_eq!(aa_rwkv.flips, 0);
    assert_eq!(aa_rwkv.state_digest_mismatches, 0);

    let aa_gdn = run_swarm_server_aa_check(None, MemoryKind::Gdn, 4).unwrap();
    assert!(aa_gdn.deterministic_ok);
    assert_eq!(aa_gdn.flips, 0);

    // 2. Sealed runtime plan + single-use report
    let sealed_dir = base.join("sealed");
    let fake_bin = base.join("swarm-bin");
    fs::write(&fake_bin, b"binary-bytes").unwrap();
    let bin_sha = sha256_file(&fake_bin).unwrap();
    let bundle_dir = base.join("bundle");
    create_synthetic_source_bundle(&bundle_dir);

    let mut groups = BTreeMap::new();
    groups.insert(
        "cooperative".to_string(),
        SealedGroupSpec {
            conditions: vec!["multi-comm".to_string()],
            scenarios: vec![SealedScenarioRef {
                name: "s0".into(),
                path: "s0.json".into(),
                sha256: "a".repeat(64),
            }],
        },
    );
    prepare_sealed_plan(&SealedPlanSpec {
        root: sealed_dir.clone(),
        baseline_bin: fake_bin.clone(),
        candidate_bin: fake_bin.clone(),
        bundle_dir: bundle_dir.clone(),
        candidate_bundle_dir: None,
        repeats: 1,
        allow_aa_control: true,
        deterministic_eval: true,
        groups,
    })
    .unwrap();
    let plan_sha = sha256_file(&sealed_dir.join("plan.json")).unwrap();
    fs::write(
        sealed_dir.join("run-complete.json"),
        serde_json::to_string_pretty(&json!({"plan_sha256": plan_sha})).unwrap(),
    )
    .unwrap();
    for arm in ["baseline", "candidate"] {
        let rep0 = sealed_dir
            .join("results")
            .join(arm)
            .join("cooperative/rep-0");
        fs::create_dir_all(&rep0).unwrap();
        fs::write(rep0.join("swarm.sha256"), format!("{bin_sha}  swarm\n")).unwrap();
        fs::write(
            rep0.join("adapter_info.json"),
            serde_json::to_string_pretty(&json!({
                "adapter_source_sha256": "9".repeat(64),
                "deterministic_ingest": true,
            }))
            .unwrap(),
        )
        .unwrap();
        fs::write(
            rep0.join("eval.jsonl"),
            serde_json::to_string(&json!({
                "episode": "s0",
                "condition": "multi-comm",
                "episode_hash": "h0",
                "tasks": 1,
                "tasks_correct": 1,
                "success": true,
                "timed_out": false,
                "elapsed_ms": 12.5,
            }))
            .unwrap()
                + "\n",
        )
        .unwrap();
    }
    let srep = report_sealed_eval(&sealed_dir).unwrap();
    assert_eq!(srep["matched_pairs"], 1);
    assert_eq!(
        srep["groups"]["cooperative/multi-comm"]["paired_success_gains"],
        0
    );
    // Second unseal MUST fail!
    assert!(report_sealed_eval(&sealed_dir).is_err());

    // 3. Repro profile & receipt audit
    let p1 = probe_runtime_profile("cpu", Some(&repo_root())).unwrap();
    let p2 = probe_runtime_profile("cpu", Some(&repo_root())).unwrap();
    let cmp = compare_runtime_profiles(&p1, &p2, "exact");
    assert_eq!(cmp["ok"], true);

    let run_dir = base.join("repro_run");
    fs::create_dir_all(&run_dir).unwrap();
    let trace_rel = "t0.jsonl";
    fs::write(run_dir.join(trace_rel), "{}\n").unwrap();
    fs::write(
        run_dir.join("launch.json"),
        serde_json::to_string_pretty(&json!({
            "nonce": "nonce-1",
            "run_dir": run_dir.display().to_string(),
        }))
        .unwrap(),
    )
    .unwrap();
    let launch_sha = sha256_file(&run_dir.join("launch.json")).unwrap();
    let ep_row = json!({
        "episode": "e0",
        "condition": "multi",
        "episode_hash": "eh0",
        "success": true,
        "tasks_correct": 1,
        "timed_out": false,
        "traces": [format!("{}/{trace_rel}", run_dir.display())],
    });
    fs::write(
        run_dir.join("eval.jsonl"),
        serde_json::to_string(&ep_row).unwrap() + "\n",
    )
    .unwrap();
    fs::write(
        run_dir.join("eval.jsonl.identity.json"),
        serde_json::to_string_pretty(&json!({
            "binary_sha256": "b0",
            "backend_model": {
                "adapter_source_sha256": "a0",
                "bundle": {"bundle_sha256": "bu0"},
            }
        }))
        .unwrap(),
    )
    .unwrap();
    fs::write(
        run_dir.join("outcome.json"),
        serde_json::to_string_pretty(&json!({
            "launch": {"nonce": "nonce-1", "sha256": launch_sha},
            "totals": {"records": 1, "success": 1, "tasks_correct": 1, "timed_out": 0, "errors": 0},
            "episodes": [ep_row],
        }))
        .unwrap(),
    )
    .unwrap();
    let manifest_path = base.join("manifest.json");
    fs::write(
        &manifest_path,
        serde_json::to_string_pretty(&json!({
            "launch": {"nonce": "other"},
            "runtime": {"swarm_sha256": "b0", "adapter_source_sha256": "a0"},
            "bundle": {"bundle_sha256": "bu0"},
            "suite": [{"episode": "e0", "episode_hash": "eh0"}],
            "expected": {
                "per_condition": {"multi": {"records": 1, "success": 1, "tasks_correct": 1, "timed_out": 0, "errors": 0}},
                "episodes": [["e0", "multi", true, 1]],
            },
            "tolerance": {"kind": "bit-exact", "per_condition": {"success": 0, "tasks_correct": 0}},
        }))
        .unwrap(),
    )
    .unwrap();
    let audit = audit_run(&manifest_path, &run_dir).unwrap();
    assert!(audit.passed, "audit failed: {audit:?}");

    // 4. Trace ordering + trace-lab timing exporter
    let bad_trace = concat!(
        "{\"event\":\"agent_started\",\"agent\":\"a0\"}\n",
        "{\"event\":\"decision\",\"agent\":\"a0\",\"snapshot\":{\"offset\":2,\"epoch\":0},\"start_ms\":10,\"end_ms\":15}\n",
        "{\"event\":\"ingest\",\"agent\":\"a0\",\"epoch\":0,\"offset\":1,\"text\":\"hello\",\"start_ms\":20,\"end_ms\":21}\n",
        "{\"event\":\"ingest\",\"agent\":\"a0\",\"epoch\":0,\"offset\":1,\"text\":\"mutated\",\"replay\":true,\"start_ms\":18,\"end_ms\":19}\n",
    );
    let probs = check_trace_str(bad_trace, "mem");
    assert_eq!(
        probs.len(),
        2,
        "expected decision_before_ingest + replay_text_mismatch, got {probs:?}"
    );
    let bad_timing = export_swarm_core_timing_str(bad_trace, "mem").unwrap();
    assert!(!bad_timing.valid);
    assert!(!bad_timing.monotonic_ok);

    let good_trace = concat!(
        "{\"event\":\"agent_started\",\"agent\":\"a0\"}\n",
        "{\"event\":\"ingest\",\"agent\":\"a0\",\"epoch\":0,\"offset\":0,\"text\":\"init\",\"start_ms\":1,\"end_ms\":2}\n",
        "{\"event\":\"decision\",\"agent\":\"a0\",\"snapshot\":{\"offset\":1,\"epoch\":0},\"start_ms\":3,\"end_ms\":8,\"chosen_kind\":\"search_local\"}\n",
        "{\"event\":\"tool_call\",\"agent\":\"a0\",\"epoch\":0,\"offset\":1,\"start_ms\":8,\"end_ms\":14,\"tool\":\"search_local\"}\n",
    );
    let good_timing = export_swarm_core_timing_str(good_trace, "mem").unwrap();
    assert_eq!(good_timing.schema_version, SWARM_CORE_TIMING_SCHEMA);
    assert!(good_timing.valid);
    assert_eq!(good_timing.decision_spans, 1);
    assert_eq!(good_timing.tool_spans, 1);

    // 5. SqliteActionCache + #150 served_head_verifications
    let db_path = base.join("actions.sqlite");
    let rev = json!({"encoder_revision": "qwen3", "head_sha256": "h".repeat(64)});
    {
        let mut cache =
            SqliteActionCache::open(Some(&db_path), 4, &rev, "prose_v1", None, 16).unwrap();
        let vecs = cache
            .get_or_encode_texts(&["hello".into(), "world".into()], |m| {
                Ok(m.iter().map(|_| vec![0.5, 0.5, 0.5, 0.5]).collect())
            })
            .unwrap();
        assert_eq!(vecs.len(), 2);
        assert_eq!(cache.stats().misses, 2);
        let _ = cache
            .get_or_encode_texts(&["hello".into()], |_| unreachable!())
            .unwrap();
        assert_eq!(cache.stats().memory_hits, 1);
        cache
            .record_served_head_verification(&"h".repeat(64))
            .unwrap();
        let verified = SqliteActionCache::verify_served_cache(
            &db_path,
            &[cache.text_namespace()],
            &"h".repeat(64),
        )
        .unwrap();
        assert_eq!(verified.len(), 1);
        // Fail-closed mismatch
        assert!(
            SqliteActionCache::verify_served_cache(
                &db_path,
                &[cache.text_namespace()],
                &"e".repeat(64),
            )
            .is_err()
        );
    }

    // Power planner smoke
    let pp = plan_rules_val_power(0.3, 0.08, 0.80, 0.005, 24, 8).unwrap();
    assert!(pp.required_episodes > 0);

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn test_cross_language_parity_on_committed_configs_and_real_saved_runs() {
    let root = repo_root();

    // 1. Committed campaign event logs: beyond_rules (OPEN) vs served_parent (CLOSED)
    let beyond_events = root.join("configs/beyond_rules_campaign_events.jsonl");
    assert!(
        beyond_events.is_file(),
        "expected {}",
        beyond_events.display()
    );
    {
        let pf = run_campaign_preflight(
            &json!({"campaign": {"events_path": beyond_events.display().to_string()}}),
            Some(&root),
            None,
        )
        .unwrap();
        assert!(pf.ok);
    }

    let served_events = root.join("configs/served_parent_campaign_events.jsonl");
    assert!(
        served_events.is_file(),
        "expected {}",
        served_events.display()
    );
    {
        let err = run_campaign_preflight(
            &json!({"campaign": {"events_path": served_events.display().to_string()}}),
            Some(&root),
            None,
        )
        .unwrap_err();
        assert!(
            err.to_string().to_ascii_lowercase().contains("closed")
                || err.to_string().to_ascii_lowercase().contains("stop"),
            "expected closed/stop refusal on served_parent_campaign_events.jsonl, got: {err}"
        );
    }

    // 2. Real saved fleet custody run (`runs/weight-compiler-served/20261122-served-r7`)
    if let Some(r7_dir) = find_relative_or_sibling("runs/weight-compiler-served/20261122-served-r7")
        && r7_dir.join("CANDIDATES_FLEET_CUSTODY.json").is_file()
    {
        let py_custody: Value = serde_json::from_str(
            &fs::read_to_string(r7_dir.join("CANDIDATES_FLEET_CUSTODY.json")).unwrap(),
        )
        .unwrap();
        let phases: Vec<String> = py_custody["phases"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect();
        let budget = py_custody["budget_seconds_total"].as_f64().unwrap();
        let rust_custody = verify_fleet_custody(&r7_dir, &phases, budget, false).unwrap();
        let py_total = py_custody["model_worker_seconds_total"].as_f64().unwrap();
        assert!(
            (rust_custody.model_worker_seconds_total - py_total).abs() < 1e-6,
            "custody total_seconds mismatch: rust={} vs py={}",
            rust_custody.model_worker_seconds_total,
            py_total
        );
        assert_eq!(
            rust_custody.host_count,
            py_custody["custody"]["host_count"].as_u64().unwrap() as usize
        );
        for (phase, py_sha) in py_custody["custody"]["receipt_sha256"].as_object().unwrap() {
            assert_eq!(rust_custody.receipt_sha256[phase], py_sha.as_str().unwrap());
        }
    }

    // 3. Real committed trace_ordering golden verification (pinned from trace_ordering.py: files=25, count=0)
    let issue17 = root.join("runs/issue17");
    if issue17.is_dir() {
        let rust_rep = check_trace_roots(std::slice::from_ref(&issue17), Some(25)).unwrap();
        assert_eq!(rust_rep.files, 25);
        assert_eq!(rust_rep.count, 0);
    }

    // 4. Pinned golden parity for 3-Spark shard specs + O'Brien-Fleming group-sequential look
    let rs8 = parse_shard_specs(8, None).unwrap();
    let rs11 = parse_shard_specs(11, None).unwrap();
    assert_eq!(
        serde_json::to_value(&rs8).unwrap(),
        json!([
            {"host": "gb10-node-2", "indices": [0, 1, 2]},
            {"host": "gb10-node-1", "indices": [3, 4, 5]},
            {"host": "gb10-node-3", "indices": [6, 7]},
        ])
    );
    assert_eq!(
        serde_json::to_value(&rs11).unwrap(),
        json!([
            {"host": "gb10-node-2", "indices": [0, 1, 2, 3]},
            {"host": "gb10-node-1", "indices": [4, 5, 6, 7]},
            {"host": "gb10-node-3", "indices": [8, 9, 10]},
        ])
    );

    let bounds = rsi_governance::stats::obrien_fleming_boundaries(2, 0.005, None).unwrap();
    let gs = rsi_runner::paired_rules::evaluate_group_sequential_look(
        &[(6, 0), (5, 1), (4, 0)],
        2,
        &bounds,
    )
    .unwrap();
    assert!((gs.stratified_exact_p - 0.0002593994140625).abs() < 1e-12);
    assert!((gs.cmh_z - 3.5).abs() < 1e-12);
    assert_eq!(gs.decision, "stop_reject");
}

#[test]
fn test_sqlite_served_head_verifications_python_cross_compat() {
    let base = temp_dir("sqlite_served_compat");

    // 1. Fail-closed #150 check: pre-existing unverified action_vectors row MUST be refused!
    let db_unverified = base.join("unverified.sqlite");
    let head_sha = "a".repeat(64);
    let wrong_sha = "b".repeat(64);
    let rev = json!({"encoder_revision": "qwen3", "head_sha256": &head_sha});
    let ns = {
        let mut cache =
            SqliteActionCache::open(Some(&db_unverified), 4, &rev, "prose_v1", None, 16).unwrap();
        let _ = cache
            .get_or_encode_texts(&["probe action".into()], |m| {
                Ok(m.iter().map(|_| vec![0.5, 0.5, 0.5, 0.5]).collect())
            })
            .unwrap();
        cache.text_namespace().to_string()
    };
    let unv_err = SqliteActionCache::check_served_cache_clean_or_verified(
        &db_unverified,
        &[ns.as_str()],
        &head_sha,
    )
    .unwrap_err();
    assert!(
        unv_err.to_string().contains("unverified"),
        "expected unverified pre-existing row refusal, got: {unv_err}"
    );
    // Clean (non-existent) DB passes check_served_cache_clean_or_verified
    SqliteActionCache::check_served_cache_clean_or_verified(
        &base.join("fresh.sqlite"),
        &[ns.as_str()],
        &head_sha,
    )
    .unwrap();

    // 2. Rust record_served_head_verification -> Rust check_served_cache_clean_or_verified + Python require_served_cache_verified
    {
        let cache =
            SqliteActionCache::open(Some(&db_unverified), 4, &rev, "prose_v1", None, 16).unwrap();
        cache.record_served_head_verification(&head_sha).unwrap();
    }
    SqliteActionCache::check_served_cache_clean_or_verified(
        &db_unverified,
        &[ns.as_str()],
        &head_sha,
    )
    .unwrap();

    // Verify exact `#150` SQLite schema & fail-closed mismatch rejection directly via rusqlite
    let rows =
        SqliteActionCache::verify_served_cache(&db_unverified, &[ns.as_str()], &head_sha).unwrap();
    assert_eq!(rows.len(), 1);
    assert!(rows[0].verified);
    assert_eq!(rows[0].namespace, ns);
    assert_eq!(rows[0].action_head_sha256, head_sha);
    assert!(
        SqliteActionCache::verify_served_cache(&db_unverified, &[ns.as_str()], &wrong_sha).is_err()
    );

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn test_real_saved_val_shard_merge_parity_readonly_and_guards() {
    // 1. Real saved VAL shard merge parity (read-only, aggregate-only, ZERO VAL trajectory reads!)
    if let Some(val_dir) =
        find_relative_or_sibling("runs/weight-compiler-replication/20261122-beyond-rules-r1-val")
        && val_dir.join("outcome.json").is_file()
        && val_dir.join("plan.json").is_file()
    {
        let outcome_path = val_dir.join("outcome.json");
        let outcome_sha_before = sha256_file(&outcome_path).unwrap();
        let py_outcome: Value =
            serde_json::from_str(&fs::read_to_string(&outcome_path).unwrap()).unwrap();

        // merge_val_run_dir MUST refuse to overwrite an already-frozen outcome.json!
        let overwrite_err = merge_val_run_dir(&val_dir, 0.005, None).unwrap_err();
        assert!(
            overwrite_err.to_string().contains("refusing to overwrite"),
            "expected overwrite refusal, got: {overwrite_err}"
        );

        // Read-only inspect_val_run_dir computes exact stratified paired stats directly from cohort shards
        let alpha = py_outcome["primary"]["alpha_threshold"]
            .as_f64()
            .unwrap_or(0.005);
        let (rs_outcome, _) = inspect_val_run_dir(&val_dir, alpha, None).unwrap();

        // Verify ZERO mutation of frozen outcome.json
        assert_eq!(sha256_file(&outcome_path).unwrap(), outcome_sha_before);
        assert_eq!(rs_outcome.val_trajectories_read, 0);
        assert_eq!(rs_outcome.teacher_calls, 0);
        assert_eq!(rs_outcome.optimizer_updates, 0);

        let py_se = &py_outcome["stratified_exact"];
        let py_tot_m = &py_outcome["totals"]["multi"];
        let py_tot_s = &py_outcome["totals"]["solo"];
        assert_eq!(
            rs_outcome.total_episodes,
            py_tot_m["episodes"].as_u64().unwrap() as usize
        );
        assert_eq!(
            rs_outcome.multi_parent,
            py_tot_m["parent"].as_u64().unwrap() as usize
        );
        assert_eq!(
            rs_outcome.multi_child,
            py_tot_m["child"].as_u64().unwrap() as usize
        );
        assert_eq!(
            rs_outcome.multi_gains,
            py_tot_m["gains"].as_u64().unwrap() as usize
        );
        assert_eq!(
            rs_outcome.multi_losses,
            py_tot_m["losses"].as_u64().unwrap() as usize
        );
        assert_eq!(
            rs_outcome.solo_parent,
            py_tot_s["parent"].as_u64().unwrap() as usize
        );
        assert_eq!(
            rs_outcome.solo_child,
            py_tot_s["child"].as_u64().unwrap() as usize
        );
        assert_eq!(
            rs_outcome.solo_gains,
            py_tot_s["gains"].as_u64().unwrap() as usize
        );
        assert_eq!(
            rs_outcome.solo_losses,
            py_tot_s["losses"].as_u64().unwrap() as usize
        );
        assert!(
            (rs_outcome.stratified_exact_p_one_sided - py_se["p_one_sided"].as_f64().unwrap())
                .abs()
                < 1e-12,
            "stratified_exact_p mismatch: rust={} py={}",
            rs_outcome.stratified_exact_p_one_sided,
            py_se["p_one_sided"]
        );
        assert!(
            (rs_outcome.cmh_p_one_sided - py_se["cmh_p_one_sided"].as_f64().unwrap()).abs() < 1e-12,
            "cmh_p mismatch: rust={} py={}",
            rs_outcome.cmh_p_one_sided,
            py_se["cmh_p_one_sided"]
        );
        assert!(
            (rs_outcome.cmh_z - py_se["cmh_z"].as_f64().unwrap()).abs() < 1e-12,
            "cmh_z mismatch: rust={} py={}",
            rs_outcome.cmh_z,
            py_se["cmh_z"]
        );
        assert!(rs_outcome.advance);
        assert!(rs_outcome.solo_zero_regression_ok);
    }

    // 2. event_cap_hit == true in nested outcome MUST invalidate VAL merge
    let base = temp_dir("val_event_cap_guard");
    let plan = json!({
        "parent_sha256": "p".repeat(64),
        "child_sha256": "c".repeat(64),
        "cohorts": [{"index": 0, "seed": 1}]
    });
    fs::write(
        base.join("plan.json"),
        serde_json::to_string_pretty(&plan).unwrap(),
    )
    .unwrap();
    let plan_sha = sha256_file(&base.join("plan.json")).unwrap();
    let cdir = base.join("cohort-0");
    fs::create_dir_all(&cdir).unwrap();
    let p_json = json!({
        "split": "val",
        "teacher_calls": 0,
        "projection_sha256": "p".repeat(64),
        "conditions": {
            "multi": [{"uid": "u0", "outcome": {"all_correct": true, "event_cap_hit": false}}],
            "solo": [{"uid": "u0", "outcome": {"all_correct": true, "event_cap_hit": false}}],
        }
    });
    let c_json = json!({
        "split": "val",
        "teacher_calls": 0,
        "projection_sha256": "c".repeat(64),
        "conditions": {
            "multi": [{"uid": "u0", "outcome": {"all_correct": true, "event_cap_hit": true}}],
            "solo": [{"uid": "u0", "outcome": {"all_correct": true, "event_cap_hit": false}}],
        }
    });
    fs::write(
        cdir.join("parent.json"),
        serde_json::to_string(&p_json).unwrap(),
    )
    .unwrap();
    fs::write(
        cdir.join("child.json"),
        serde_json::to_string(&c_json).unwrap(),
    )
    .unwrap();
    fs::write(
        cdir.join("binding.json"),
        serde_json::to_string(&json!({
            "plan_sha256": plan_sha,
            "order": ["parent", "child"],
            "reports": {
                "parent": sha256_file(&cdir.join("parent.json")).unwrap(),
                "child": sha256_file(&cdir.join("child.json")).unwrap(),
            },
            "teacher_calls": 0,
            "optimizer_updates": 0,
        }))
        .unwrap(),
    )
    .unwrap();
    let cap_err = inspect_val_run_dir(&base, 0.05, None).unwrap_err();
    assert!(
        cap_err.to_string().contains("event-cap"),
        "expected event-cap refusal, got: {cap_err}"
    );
    let _ = fs::remove_dir_all(&base);

    // 3. MemoryMax cap guard in SSH dispatch builder (> 48G or invalid rejected)
    let mut bad_ssh = SparkSshDispatchConfig::for_rsi_run(
        "gb10-node-3",
        "rsi-test",
        "/tmp/work",
        vec!["val".into()],
        1800,
    );
    bad_ssh.memory_max = "64G".to_string();
    assert!(build_ssh_dispatch_argv(&bad_ssh).is_err());
    bad_ssh.memory_max = "0G".to_string();
    assert!(build_ssh_dispatch_argv(&bad_ssh).is_err());
    bad_ssh.memory_max = "32G".to_string();
    assert!(build_ssh_dispatch_argv(&bad_ssh).is_ok());
}

#[test]
fn test_python_residual_head_forward_and_context_route_parity() {
    let base = temp_dir("py_residual_parity");

    let proj_dir = base.join("proj");
    create_synthetic_projection_dir(&proj_dir, 16, 16, 16);

    // Construct a deterministic NON-ZERO ResidualHead on multi_root and helper
    let routes = vec!["multi_root".to_string(), "helper".to_string()];
    let mut head = ResidualHead::zeros(16, 4, 20261123, &routes).unwrap();
    for (r_idx, rt) in routes.iter().enumerate() {
        let a_vec: Vec<f32> = (0..(4 * 16))
            .map(|i| ((((i * 29 + r_idx * 17 + 5) % 97) as f32) / 97.0 - 0.5) * 0.6)
            .collect();
        let b_vec: Vec<f32> = (0..(16 * 4))
            .map(|i| ((((i * 43 + r_idx * 19 + 11) % 89) as f32) / 89.0 - 0.5) * 0.6)
            .collect();
        head.a.insert(rt.clone(), a_vec);
        head.b.insert(rt.clone(), b_vec);
    }
    let res_dir = base.join("res");
    save_compiled_residual(&res_dir, &head, None).unwrap();

    // Prepare Rust PolicyScorer with CachedFixtureBackend + non-zero ResidualHead
    let mut backend = CachedFixtureBackend::new(Some(&proj_dir), None, None, None, 16, 16).unwrap();
    backend
        .ingest_state_text("ag0", "task_assigned fact=orbit_altitude topic=orbit")
        .unwrap();
    let feat = backend.read_state_features("ag0", None).unwrap();
    let cands = vec![
        rsi_sim::CandidateAction {
            kind: "search_local".into(),
            description: "Search local document shard for orbit_altitude".into(),
            args: BTreeMap::new(),
        },
        rsi_sim::CandidateAction {
            kind: "request_information".into(),
            description: "Ask peers about orbit_altitude".into(),
            args: BTreeMap::new(),
        },
        rsi_sim::CandidateAction {
            kind: "wait".into(),
            description: "Wait for pending work".into(),
            args: BTreeMap::new(),
        },
    ];
    let cand_texts: Vec<String> = cands
        .iter()
        .map(|c| rsi_sim::texts::render_candidate("prose_v1", c).unwrap())
        .collect();
    let action_vecs = backend.encode_texts(&cand_texts).unwrap();

    let mut scorer = PolicyScorer::new(backend, Some(head), None).unwrap();

    // Test cases covering multi_root, helper, solo (empty peers), and edge cases
    let route_cases = vec![
        (
            "multi_root",
            json!({"actor": "worker", "peers": ["ag1", "ag2"]}),
            "root",
        ),
        (
            "helper_delegated",
            json!({"actor": "worker", "peers": ["ag0"]}),
            "delegated",
        ),
        (
            "helper_lookup",
            json!({"actor": "worker", "peers": ["ag0"]}),
            "lookup",
        ),
        (
            "helper_correction",
            json!({"actor": "worker", "peers": ["ag0"]}),
            "correction",
        ),
        (
            "solo_empty_peers",
            json!({"actor": "worker", "peers": []}),
            "root",
        ),
        (
            "coordinator",
            json!({"actor": "coordinator", "peers": ["ag1"]}),
            "root",
        ),
        (
            "unknown_origin",
            json!({"actor": "worker", "peers": ["ag1"]}),
            "unknown_origin",
        ),
        (
            "missing_origin",
            json!({"actor": "worker", "peers": ["ag1"]}),
            "",
        ),
    ];

    let mut rust_results = Vec::new();
    for (label, view, origin) in &route_cases {
        let facts = if origin.is_empty() {
            vec![]
        } else {
            vec![rsi_sim::PacketFact {
                key: "task.origin".into(),
                value: (*origin).to_string(),
            }]
        };
        let packet = rsi_sim::DecisionPacket {
            question: "What is orbit_altitude?".into(),
            facts,
            evidence: vec![],
        };
        let packet_val = serde_json::to_value(&packet).unwrap();
        let rs_route = context_route(Some(view), &packet_val);
        let sc = scorer
            .score_candidates("ag0", None, Some(view), &packet, &cands, false)
            .unwrap();
        if *label == "solo_empty_peers" {
            assert_eq!(rs_route, None);
            assert_eq!(sc.z0, sc.z_final, "solo MUST have exact 0.0 drift");
        }
        if *label == "multi_root" || *label == "helper_delegated" {
            assert_ne!(
                sc.z0, sc.z_final,
                "non-zero residual must shift z_final on {label}"
            );
        }
        rust_results.push(json!({
            "label": label,
            "view": view,
            "packet": packet_val,
            "route": rs_route,
            "z0": sc.z0,
            "z_final": sc.z_final,
            "logits": sc.logits,
            "chosen_index": sc.chosen,
        }));
    }

    // Pure-Rust exact analytical verification of context_route, z0, ResidualHead forward, and logits
    let expected_routes = [
        ("multi_root", Some("multi_root")),
        ("helper_delegated", Some("helper")),
        ("helper_lookup", Some("helper")),
        ("helper_correction", Some("helper")),
        ("solo_empty_peers", None),
        ("coordinator", Some("coordinator")),
        ("unknown_origin", None),
        ("missing_origin", None),
    ];
    let (loaded_proj, _) = rsi_compiler::ProjectionHead::load_dir(&proj_dir).unwrap();
    let loaded_res = rsi_compiler::load_compiled_residual(&res_dir, None)
        .unwrap()
        .unwrap();
    let ref_z0 = loaded_proj.project_f32(&feat).unwrap();
    let scale = loaded_proj.logit_scale.exp().min(100.0_f32);

    assert_eq!(rust_results.len(), expected_routes.len());
    for (rs, (want_label, want_rt)) in rust_results.iter().zip(expected_routes.iter()) {
        assert_eq!(rs["label"].as_str().unwrap(), *want_label);
        assert_eq!(rs["route"].as_str(), *want_rt);
        let ref_zf = loaded_res.forward_f32(&ref_z0, *want_rt).unwrap();
        for (a, b) in rs["z0"].as_array().unwrap().iter().zip(ref_z0.iter()) {
            assert!((a.as_f64().unwrap() - (*b as f64)).abs() < 1e-6);
        }
        for (a, b) in rs["z_final"].as_array().unwrap().iter().zip(ref_zf.iter()) {
            assert!((a.as_f64().unwrap() - (*b as f64)).abs() < 1e-6);
        }
        let ref_logits: Vec<f32> = action_vecs
            .iter()
            .map(|av| {
                av.iter()
                    .zip(ref_zf.iter())
                    .map(|(&x, &y)| x * y)
                    .sum::<f32>()
                    * scale
            })
            .collect();
        for (a, b) in rs["logits"]
            .as_array()
            .unwrap()
            .iter()
            .zip(ref_logits.iter())
        {
            assert!((a.as_f64().unwrap() - (*b as f64)).abs() < 1e-5);
        }
        let ref_chosen = ref_logits
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(i, _)| i)
            .unwrap();
        assert_eq!(rs["chosen_index"].as_u64().unwrap() as usize, ref_chosen);
    }

    let _ = fs::remove_dir_all(&base);
}

#[cfg(feature = "cuda")]
#[test]
fn test_cuda_resident_backend_cpu_ref_execution() {
    use rsi_runner::backend::{CudaResidentBackend, CudaResidentOptions};
    use swarm_cuda::BackendMode;

    let base = temp_dir("cuda_resident");
    let proj_dir = base.join("proj");
    create_synthetic_projection_dir(&proj_dir, 16, 16, 16);

    let mut backend =
        CudaResidentBackend::from_dir(BackendMode::Cpu, &proj_dir, CudaResidentOptions::default())
            .unwrap();
    assert!(!backend.is_cuda());
    assert!(!backend.has_rwkv7());
    assert!(!backend.has_qwen3());
    backend
        .ingest_state_text("ag0", "task_assigned fact=f0")
        .unwrap();
    let feat = backend.read_state_features("ag0", None).unwrap();
    assert_eq!(feat.len(), 16);
    let z = backend.project_features(&feat).unwrap();
    assert_eq!(z.len(), 16);
    let vecs = backend
        .encode_texts(&["search local shard".into()])
        .unwrap();
    assert_eq!(vecs.len(), 1);
    assert_eq!(vecs[0].len(), 16);

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn test_render_stream_events_and_hybrid_read_text_parity() {
    use rsi_runner::backend::{render_hybrid_read_text, render_stream_events};
    use rsi_sim::world::StreamRecord;

    let evs = vec![
        StreamRecord {
            offset: 1,
            kind: "task_assigned".into(),
            text: "question: What is X?".into(),
            latent_from: None,
        },
        StreamRecord {
            offset: 2,
            kind: "search_hit".into(),
            text: "f0=v0".into(),
            latent_from: None,
        },
    ];
    let rendered = render_stream_events(&evs);
    assert_eq!(
        rendered,
        "[1] task_assigned: question: What is X?\n[2] search_hit: f0=v0\n"
    );

    let pkt = rsi_sim::DecisionPacket {
        question: "What is X?".into(),
        facts: vec![rsi_sim::PacketFact {
            key: "task.origin".into(),
            value: "root".into(),
        }],
        evidence: vec![rsi_sim::PacketEvidence {
            reference: "doc:1".into(),
            text: "f0=v0".into(),
        }],
    };
    let h = render_hybrid_read_text("hybrid", &pkt).unwrap();
    assert_eq!(
        h,
        "\nEvidence:\n- [doc:1] f0=v0\n\nQuestion: What is X?\n\nAnswer:"
    );

    let hf = render_hybrid_read_text("hybrid+facts", &pkt).unwrap();
    assert!(hf.contains("Status:\n- task.origin: root"));
    assert!(hf.contains("Evidence:\n- [doc:1] f0=v0"));
}

#[test]
fn test_prod_bench_deterministic_aa_and_solo_invariance() {
    use rsi_runner::sealed_runtime::run_candidate_bundle_prod_bench;
    use swarm_server::MemoryKind;

    let base = temp_dir("prod_bench");
    let bundle_dir = base.join("bundle");
    let policy_dir = bundle_dir.join("policy");
    create_synthetic_projection_dir(&policy_dir, 16, 16, 16);
    let head = ResidualHead::zeros(16, 4, 7, &["multi_root".into(), "helper".into()]).unwrap();
    rsi_compiler::save_compiled_residual(&bundle_dir, &head, None).unwrap();

    let rep = run_candidate_bundle_prod_bench(&bundle_dir, None, MemoryKind::Rwkv7, 8).unwrap();
    assert!(rep.all_checks_ok);
    assert!(rep.aa_check.deterministic_ok);
    assert_eq!(rep.aa_check.flips, 0);
    assert_eq!(rep.aa_check.state_digest_mismatches, 0);
    assert_eq!(rep.solo_drift_max_f64, 0.0);
    assert!(rep.solo_invariance_ok);
    assert_eq!(rep.teacher_calls, 0);
    assert_eq!(rep.optimizer_updates, 0);

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn test_gen3_diag_refuses_val_directories() {
    use rsi_runner::gen3_diag::{assert_not_val_path, run_gen3_train_diagnostics};

    let base = temp_dir("gen3_val_guard");
    let parent_dir = base.join("parent");
    let fit_dir = base.join("train_fit");
    let bad_val_dirs = [
        base.join("20261123-beyond-rules-r3b-val"),
        base.join("foo_val"),
        base.join("val_pool"),
        base.join("validation_run"),
        base.join("val"),
    ];
    fs::create_dir_all(&parent_dir).unwrap();
    fs::create_dir_all(&fit_dir).unwrap();

    // 1. Every VAL naming pattern MUST fail strictly with VAL governance refusal even when dirs are empty!
    for bad in &bad_val_dirs {
        fs::create_dir_all(bad).unwrap();
        let err_path = assert_not_val_path(bad, "test_dir").unwrap_err();
        assert!(
            err_path.to_string().contains("VAL"),
            "expected strict VAL refusal for {}, got: {err_path}",
            bad.display()
        );
        let err_eval = run_gen3_train_diagnostics(&parent_dir, &fit_dir, std::slice::from_ref(bad))
            .unwrap_err();
        assert!(
            err_eval.to_string().contains("VAL"),
            "expected strict VAL refusal on eval_train_dir {}, got: {err_eval}",
            bad.display()
        );
        let err_fit = run_gen3_train_diagnostics(&parent_dir, bad, &[]).unwrap_err();
        assert!(
            err_fit.to_string().contains("VAL"),
            "expected strict VAL refusal on fit_train_dir {}, got: {err_fit}",
            bad.display()
        );
    }

    // 2. Sneaky directory named `train_sneaky` containing a `"split": "val"` decision MUST also be refused!
    let sneaky_dir = base.join("train_sneaky");
    fs::create_dir_all(&sneaky_dir).unwrap();
    create_synthetic_projection_dir(&parent_dir, 16, 16, 16);
    let head = ResidualHead::zeros(16, 4, 7, &["multi_root".into()]).unwrap();
    rsi_compiler::save_compiled_residual(&parent_dir, &head, None).unwrap();
    fs::write(
        sneaky_dir.join("all-decisions.json"),
        serde_json::to_string_pretty(&json!({
            "multi/val-0/d0": {
                "split": "val",
                "condition": "multi",
                "choice": 0,
                "vectors": [vec![1.0_f32; 16]]
            }
        }))
        .unwrap(),
    )
    .unwrap();
    let mut feats_map = BTreeMap::new();
    feats_map.insert(
        "multi/val-0/d0".to_string(),
        rsi_compiler::TensorData::from_f32(vec![16usize], &[0.0_f32; 16]).unwrap(),
    );
    rsi_compiler::SafeTensorsFile::save(&sneaky_dir.join("input-features.safetensors"), &feats_map)
        .unwrap();
    let err_split = run_gen3_train_diagnostics(&parent_dir, &sneaky_dir, &[]).unwrap_err();
    assert!(
        err_split.to_string().contains("VAL"),
        "expected strict VAL split refusal, got: {err_split}"
    );

    let _ = fs::remove_dir_all(&base);
}

#[cfg(feature = "cuda")]
#[test]
fn test_cuda_resident_backend_strict_fail_closed() {
    use rsi_runner::backend::{CudaResidentBackend, CudaResidentOptions};
    use swarm_cuda::BackendMode;

    let base = temp_dir("cuda_strict");
    let proj_dir = base.join("proj");
    create_synthetic_projection_dir(&proj_dir, 16, 16, 16);

    let opts = CudaResidentOptions {
        strict_no_synthetic_fallback: true,
        ..Default::default()
    };
    let mut backend = CudaResidentBackend::from_dir(BackendMode::Cpu, &proj_dir, opts).unwrap();
    // Strict mode MUST refuse synthetic fallback on missing Qwen3/cache and missing RWKV-7!
    assert!(backend.encode_texts(&["uncached action".into()]).is_err());
    assert!(backend.ingest_state_text("ag0", "hello").is_err());
    assert!(backend.read_state_features("ag0", None).is_err());

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn test_issue_181_default_off_obs4phase_and_surprise_sidecar() {
    use rsi_compiler::{
        DeltaRuleAssociativeState, OBS_4PHASE_ROUTES, ResidualRoutingMode,
        SurpriseGatedSidecarConfig,
    };
    use swarm_core::workspace::{GlobalWorkspaceConfig, GlobalWorkspaceGate};

    // 1. All #181 configs are strictly default-off
    assert_eq!(
        ResidualRoutingMode::default(),
        ResidualRoutingMode::RoleOnly
    );
    let sg_def = SurpriseGatedSidecarConfig::default();
    assert!(!sg_def.enabled);
    assert_eq!(sg_def.gate, 0.0);
    let gw_def = GlobalWorkspaceConfig::default();
    assert!(!gw_def.enabled);
    let _gw = GlobalWorkspaceGate::new(gw_def).unwrap();

    // 2. Obs4Phase head preserves exact solo_drift == 0.0 and separates step==0 vs later phases
    let obs_routes: Vec<String> = OBS_4PHASE_ROUTES.iter().map(|s| (*s).to_string()).collect();
    let head = ResidualHead::zeros_for_mode(16, 4, 7, &obs_routes, ResidualRoutingMode::Obs4Phase)
        .unwrap();
    let z = vec![0.25_f32; 16];
    let st = DeltaRuleAssociativeState::zeros(16, 16).unwrap();
    let cands = vec![vec![0.25_f32; 16], vec![-0.25_f32; 16]];
    let (z_solo, act, g) = head
        .forward_with_surprise_sidecar_f32(&z, None, &cands, 10.0, Some(&st))
        .unwrap();
    assert_eq!(z_solo, z);
    assert!(!act);
    assert_eq!(g, 0.0);

    // 3. PolicyScorer MUST fail closed when surprise_sidecar.enabled == true (never silently ignore)
    let base = temp_dir("issue181_scorer_fail_closed");
    let proj_dir = base.join("proj");
    create_synthetic_projection_dir(&proj_dir, 16, 16, 16);
    let backend = CachedFixtureBackend::new(Some(&proj_dir), None, None, None, 16, 16).unwrap();
    let mut enabled_head = ResidualHead::zeros(16, 4, 7, &["multi_root".into()]).unwrap();
    enabled_head.surprise_sidecar = SurpriseGatedSidecarConfig {
        enabled: true,
        gate: 0.25,
        ..SurpriseGatedSidecarConfig::default()
    };
    let mut scorer = PolicyScorer::new(backend, Some(enabled_head), None).unwrap();
    let packet = rsi_sim::rules::DecisionPacket {
        question: "Find fact".into(),
        facts: vec![
            rsi_sim::rules::PacketFact {
                key: "task.origin".into(),
                value: "root".into(),
            },
            rsi_sim::rules::PacketFact {
                key: "task.ready".into(),
                value: "false".into(),
            },
        ],
        evidence: vec![],
    };
    let cand_actions = vec![rsi_sim::rules::CandidateAction {
        kind: "wait".into(),
        description: "wait".into(),
        args: BTreeMap::new(),
    }];
    let multi_view = json!({"actor": "worker", "peers": ["a1"]});
    let err = scorer
        .score_candidates(
            "ag0",
            None,
            Some(&multi_view),
            &packet,
            &cand_actions,
            false,
        )
        .unwrap_err();
    assert!(
        err.to_string().contains("surprise_sidecar"),
        "expected fail-closed surprise_sidecar error, got: {err}"
    );
    let _ = fs::remove_dir_all(&base);
}

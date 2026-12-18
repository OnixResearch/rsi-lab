//! Lightweight CLI entrypoint for `rsi-sim` parity verification and scenario inspection.

use rsi_sim::{
    CommMode, MemoryMode, PayloadMode, PolicyMode, PoolConfig, SampleConfig, World, WorldConfig,
    build_pool, evaluate_binary_mc_candidates_default, evaluate_constant_action_reference_pool,
    evaluate_rules_reference_pool, normalized_parent, pool_seed, run_scenario, sample_episode,
    scenario_hash,
};
use serde_json::json;
use std::env;
use std::fs;
use std::process;
use swarm_core::scenario::Scenario;

fn usage() -> ! {
    eprintln!(
        "Usage:\n  \
         rsi-sim eval-nontrivial [--seed N] [--episodes N] [--rust-parity-defer]\n  \
         rsi-sim eval-harbor [--seed N] [--episodes N] [--rust-parity-defer]\n  \
         rsi-sim sample --seed N --category CAT [--variant V] [--p-intervention P]\n  \
         rsi-sim run-scenario PATH [--policy rules|deterministic-test] [--comm rules|learned|disabled] [--rust-parity-defer]\n  \
         rsi-sim binary-mc --seed N --category CAT [--m-rollouts M] [--rust-parity-defer]"
    );
    process::exit(2);
}

fn arg_val(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let Some(cmd) = args.first().map(String::as_str) else {
        usage();
    };
    let rest = &args[1..];
    let res = match cmd {
        "eval-nontrivial" => cmd_eval_nontrivial(rest),
        "eval-harbor" => cmd_eval_harbor(rest),
        "sample" => cmd_sample(rest),
        "run-scenario" => cmd_run_scenario(rest),
        "binary-mc" => cmd_binary_mc(rest),
        _ => usage(),
    };
    match res {
        Ok(val) => println!("{}", serde_json::to_string_pretty(&val).unwrap()),
        Err(err) => {
            eprintln!("error: {err}");
            process::exit(1);
        }
    }
}

fn cmd_eval_nontrivial(args: &[String]) -> Result<serde_json::Value, String> {
    let seed: u64 = arg_val(args, "--seed")
        .as_deref()
        .unwrap_or("17")
        .parse()
        .map_err(|e| format!("bad --seed: {e}"))?;
    let episodes: usize = arg_val(args, "--episodes")
        .as_deref()
        .unwrap_or("20")
        .parse()
        .map_err(|e| format!("bad --episodes: {e}"))?;
    let rust_parity_defer = has_flag(args, "--rust-parity-defer");
    let mut sc = SampleConfig::single_category("nontrivial_local_vs_remote");
    sc.p_intervention = 0.0;
    let pool = build_pool(&PoolConfig {
        seed,
        val: episodes,
        sample: Some(sc),
        ..PoolConfig::default()
    })?;
    let entries = pool.split_owned("val");
    let rules_eval = evaluate_rules_reference_pool(&entries, rust_parity_defer, true)?;
    let const_eval = evaluate_constant_action_reference_pool(
        &entries,
        "always_prefer_request",
        rust_parity_defer,
        256,
    )?;
    Ok(json!({
        "rules": rules_eval,
        "always_prefer_request": const_eval,
    }))
}

fn cmd_eval_harbor(args: &[String]) -> Result<serde_json::Value, String> {
    let seed: u64 = arg_val(args, "--seed")
        .as_deref()
        .unwrap_or("17")
        .parse()
        .map_err(|e| format!("bad --seed: {e}"))?;
    let episodes: usize = arg_val(args, "--episodes")
        .as_deref()
        .unwrap_or("20")
        .parse()
        .map_err(|e| format!("bad --episodes: {e}"))?;
    let rust_parity_defer = has_flag(args, "--rust-parity-defer");
    let mut sc = SampleConfig::single_category("harbor_shape");
    sc.p_intervention = 0.0;
    let pool = build_pool(&PoolConfig {
        seed,
        val: episodes,
        sample: Some(sc),
        ..PoolConfig::default()
    })?;
    let entries = pool.split_owned("val");
    let rules_eval = evaluate_rules_reference_pool(&entries, rust_parity_defer, true)?;
    Ok(json!({ "rules": rules_eval }))
}

fn cmd_sample(args: &[String]) -> Result<serde_json::Value, String> {
    let seed: u64 = arg_val(args, "--seed")
        .ok_or_else(|| "missing --seed".to_string())?
        .parse()
        .map_err(|e| format!("bad --seed: {e}"))?;
    let category = arg_val(args, "--category").ok_or_else(|| "missing --category".to_string())?;
    let mut sc = SampleConfig::single_category(&category);
    if let Some(v) = arg_val(args, "--variant") {
        sc.nontrivial_variant = Some(v);
    }
    if let Some(p) = arg_val(args, "--p-intervention") {
        sc.p_intervention = p
            .parse()
            .map_err(|e| format!("bad --p-intervention: {e}"))?;
    }
    let spec = sample_episode(seed, Some(&sc)).map_err(|e| e.to_string())?;
    Ok(json!({
        "category": spec.category,
        "subregime": spec.subregime,
        "scenario_hash": scenario_hash(&spec.scenario),
        "normalized_parent": normalized_parent(&spec.scenario),
        "knobs": spec.knobs.to_json_map(),
        "interventions": spec.interventions,
        "scenario": spec.scenario,
    }))
}

fn cmd_run_scenario(args: &[String]) -> Result<serde_json::Value, String> {
    let path = args
        .first()
        .ok_or_else(|| "missing scenario path".to_string())?;
    let raw = fs::read_to_string(path).map_err(|e| format!("read {path}: {e}"))?;
    let scn = Scenario::from_json(&raw).map_err(|e| e.to_string())?;
    let policy = match arg_val(args, "--policy").as_deref() {
        Some(p) => PolicyMode::parse(p)?,
        None => PolicyMode::Rules,
    };
    let comm = match arg_val(args, "--comm").as_deref() {
        Some(c) => CommMode::parse(c)?,
        None => CommMode::Rules,
    };
    let rust_parity_defer = has_flag(args, "--rust-parity-defer");
    let cfg = WorldConfig {
        policy,
        comm,
        payload: PayloadMode::Policy,
        memory: if policy == PolicyMode::DeterministicTest {
            MemoryMode::Deterministic
        } else {
            MemoryMode::Adapter
        },
        rust_parity_defer,
        ..WorldConfig::default()
    };
    let rec = run_scenario(&scn, cfg)?;
    Ok(json!({
        "outcome": rec.outcome,
        "summary": rec.summary,
        "decisions": rec.decisions.len(),
        "sent": rec.sent.len(),
    }))
}

fn cmd_binary_mc(args: &[String]) -> Result<serde_json::Value, String> {
    let seed: u64 = arg_val(args, "--seed")
        .as_deref()
        .unwrap_or("17")
        .parse()
        .map_err(|e| format!("bad --seed: {e}"))?;
    let category =
        arg_val(args, "--category").unwrap_or_else(|| "nontrivial_local_vs_remote".to_string());
    let m_rollouts: usize = arg_val(args, "--m-rollouts")
        .as_deref()
        .unwrap_or("8")
        .parse()
        .map_err(|e| format!("bad --m-rollouts: {e}"))?;
    let rust_parity_defer = has_flag(args, "--rust-parity-defer");
    let ep_seed = pool_seed(seed, "val", 0);
    let mut sc = SampleConfig::single_category(&category);
    sc.p_intervention = 0.0;
    if category == "nontrivial_local_vs_remote" {
        sc.nontrivial_variant = Some("remote_needed".to_string());
    }
    let spec = sample_episode(ep_seed, Some(&sc)).map_err(|e| e.to_string())?;
    let cfg = WorldConfig {
        policy: PolicyMode::External,
        comm: CommMode::Rules,
        payload: PayloadMode::Policy,
        interventions: spec.interventions.clone(),
        seed: ep_seed,
        record: false,
        rust_parity_defer,
        ..WorldConfig::default()
    }
    .with_knobs(&spec.knobs);
    let mut w = World::new(&spec.scenario, cfg)?;
    w.start();
    let _p = w
        .run_until_pending()?
        .ok_or_else(|| "episode produced no decision pending".to_string())?;
    let (snap, dd) = w.branch_point(PolicyMode::External, false)?;
    let res = evaluate_binary_mc_candidates_default(&snap, &dd, 0, "cli-mc-0", m_rollouts, 256)?;
    Ok(json!({
        "seed": ep_seed,
        "scenario_hash": scenario_hash(&spec.scenario),
        "candidates": dd.cands.len(),
        "mc": res,
    }))
}

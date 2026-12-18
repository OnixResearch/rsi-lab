//! Wave Y5 + Y1: Function-Preserving Parameter Growth ("Grow While RSI") +
//! Gated Symbolic -> Neural Sleep Consolidation (`AGENTS.md` §1 prospective amendment,
//! `regime = "sleep_consolidation"`, strictly default-off, `0.0` existing-campaign alpha).
//!
//! Scientific contract:
//! - Strictly default-off (`--enable-experiment` required).
//! - Zero mutations to active ledgers, VAL splits, lockbox pools, `data/registry.jsonl`,
//!   or the production runtime bundle.
//! - Zero host-local paths in saved JSON reports.
//! - Zero overlap (`0%`) between DEV (`N_dev = 16` synthesis traces + `8` DEV retention
//!   anchors) and HELD-OUT (`N_eval = 36` unseen tasks across 3 brand-new multi-step
//!   families + `12` base-skill retention probes).
//! - Zero ground-truth peeking during candidate generation/repair: candidate synthesis
//!   reads ONLY `task.prompt` (natural-language rule + 2 public checks + target query).
//!   `reference_dsl` on HELD-OUT is used strictly for post-hoc teacher-forced next-token
//!   NLL / perplexity measurement.

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use crate::autonomous_loop::assert_writable_autonomous_loop_dir;
use crate::skill_cache::{
    SkillBytecodeProgram, SkillValue, assert_writable_skill_cache_dir, execute_bytecode,
    parse_llm_integer_answer, validate_preconditions,
};
use crate::tts_synthesis::{
    build_synthesis_chat_prompt, compile_dsl_to_bytecode, parse_prompt_problem,
};

#[cfg(feature = "cuda")]
use crate::rwkv_walls::Rwkv7GpuSolver;
#[cfg(feature = "cuda")]
use crate::skill_cache::LlmTaskSolver;
#[cfg(feature = "cuda")]
use crate::tts_synthesis::ProgramSynthesizer;
#[cfg(feature = "cuda")]
use swarm_cuda::{
    ResidentRwkv7G1jModel, Rwkv7G1jState, bf16_to_f32_scalar, f32_to_bf16_rne, layernorm_1d_cpu,
    max_abs_diff,
};

pub const GROW_CONSOLIDATE_FORMAT: &str = "rwkv-clm-grow-consolidate/1";
pub const GROW_CONSOLIDATE_RESULTS_FILE: &str = "GROW_CONSOLIDATE_RESULTS.json";
pub const DEFAULT_GROW_CONSOLIDATE_ROOT: &str = "runs/wave-y5/20261128-grow-consolidate";
pub const DEFAULT_GROW_SEED: u64 = 2026112805;
pub const DEFAULT_GROW_MAX_CANDIDATES: usize = 4;
pub const DEFAULT_GROW_MAX_NEW_TOKENS: usize = 160;
pub const DEFAULT_EXPERT_HIDDEN_DIM: usize = 256;

// ---------------------------------------------------------------------------
// Configuration & Default-Off Contract
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GrowConsolidateConfig {
    pub enabled: bool,
    pub run_root: PathBuf,
    pub rwkv7_dir: Option<PathBuf>,
    pub max_rwkv7_layers: Option<usize>,
    pub require_cuda: bool,
    pub seed: u64,
    pub max_candidates: usize,
    pub max_new_tokens: usize,
    pub expert_hidden_dim: usize,
}

impl Default for GrowConsolidateConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            run_root: PathBuf::from(DEFAULT_GROW_CONSOLIDATE_ROOT),
            rwkv7_dir: None,
            max_rwkv7_layers: None,
            require_cuda: false,
            seed: DEFAULT_GROW_SEED,
            max_candidates: DEFAULT_GROW_MAX_CANDIDATES,
            max_new_tokens: DEFAULT_GROW_MAX_NEW_TOKENS,
            expert_hidden_dim: DEFAULT_EXPERT_HIDDEN_DIM,
        }
    }
}

pub fn disabled_report() -> Value {
    json!({
        "format": GROW_CONSOLIDATE_FORMAT,
        "status": "disabled",
        "regime": "sleep_consolidation",
        "alpha_spent": 0.0,
        "teacher_calls": 0,
        "optimizer_updates": 0,
        "message": "Wave Y5+Y1 grow-consolidate is default-off; pass --enable-experiment to execute."
    })
}

// ---------------------------------------------------------------------------
// Deterministic PRNG & Statistical Helpers
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn range_i64(&mut self, lo: i64, hi: i64) -> i64 {
        let span = (hi - lo) as u64 + 1;
        lo + (self.next_u64() % span) as i64
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    format!("{:x}", h.finalize())
}

/// Exact two-sided McNemar test on discordant binary outcomes `(n10, n01)`.
/// `n10`: arm_b passed, arm_a failed. `n01`: arm_a passed, arm_b failed.
pub fn exact_mcnemar_two_sided(n10: usize, n01: usize) -> f64 {
    let n = n10 + n01;
    if n == 0 {
        return 1.0;
    }
    let k = n10.min(n01);
    let log_half = -(n as f64) * std::f64::consts::LN_2;
    let mut log_fact = vec![0.0_f64; n + 1];
    for i in 1..=n {
        log_fact[i] = log_fact[i - 1] + (i as f64).ln();
    }
    let mut tail = 0.0_f64;
    for i in 0..=k {
        let log_c = log_fact[n] - log_fact[i] - log_fact[n - i];
        tail += (log_c + log_half).exp();
    }
    (2.0 * tail).min(1.0)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PairedBinaryComparison {
    pub arm_a: String,
    pub arm_b: String,
    pub n: usize,
    pub a_pass: usize,
    pub b_pass: usize,
    pub b_wins_a_loses: usize,
    pub a_wins_b_loses: usize,
    pub delta_pp: f64,
    pub mcnemar_p_two_sided: f64,
}

fn compare_binary(arm_a: &str, a: &[bool], arm_b: &str, b: &[bool]) -> PairedBinaryComparison {
    assert_eq!(a.len(), b.len());
    let n = a.len();
    let mut a_pass = 0usize;
    let mut b_pass = 0usize;
    let mut b_wins = 0usize;
    let mut a_wins = 0usize;
    for (&xa, &xb) in a.iter().zip(b.iter()) {
        if xa {
            a_pass += 1;
        }
        if xb {
            b_pass += 1;
        }
        if xb && !xa {
            b_wins += 1;
        } else if xa && !xb {
            a_wins += 1;
        }
    }
    let delta_pp = if n > 0 {
        ((b_pass as f64 - a_pass as f64) / (n as f64)) * 100.0
    } else {
        0.0
    };
    PairedBinaryComparison {
        arm_a: arm_a.to_string(),
        arm_b: arm_b.to_string(),
        n,
        a_pass,
        b_pass,
        b_wins_a_loses: b_wins,
        a_wins_b_loses: a_wins,
        delta_pp,
        mcnemar_p_two_sided: exact_mcnemar_two_sided(b_wins, a_wins),
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PairedNllComparison {
    pub arm_a: String,
    pub arm_b: String,
    pub n_tasks: usize,
    pub mean_nll_a: f64,
    pub mean_nll_b: f64,
    /// `mean_nll_b - mean_nll_a` (negative = improvement in NLL / lower perplexity).
    pub mean_nll_delta: f64,
    pub ci95_low: f64,
    pub ci95_high: f64,
    pub t_stat: f64,
    pub tasks_improved: usize,
    pub tasks_worsened: usize,
    pub ppl_a: f64,
    pub ppl_b: f64,
    pub ppl_ratio_b_over_a: f64,
}

fn compare_paired_nll(arm_a: &str, a: &[f64], arm_b: &str, b: &[f64]) -> PairedNllComparison {
    assert_eq!(a.len(), b.len());
    let n = a.len();
    let mean_a = a.iter().sum::<f64>() / (n.max(1) as f64);
    let mean_b = b.iter().sum::<f64>() / (n.max(1) as f64);
    let diffs: Vec<f64> = a.iter().zip(b.iter()).map(|(&xa, &xb)| xb - xa).collect();
    let mean_d = diffs.iter().sum::<f64>() / (n.max(1) as f64);
    let var_d = if n > 1 {
        diffs.iter().map(|&d| (d - mean_d) * (d - mean_d)).sum::<f64>() / ((n - 1) as f64)
    } else {
        0.0
    };
    let se = (var_d / (n.max(1) as f64)).sqrt();
    // Conservative t_{0.975, df=35} = 2.0301 (for n=36); use 2.042 for small n.
    let t_crit = if n >= 36 { 2.0301 } else { 2.201 };
    let t_stat = if se > 1e-12 { mean_d / se } else { 0.0 };
    let tasks_improved = diffs.iter().filter(|&&d| d < -1e-9).count();
    let tasks_worsened = diffs.iter().filter(|&&d| d > 1e-9).count();
    let ppl_a = mean_a.exp();
    let ppl_b = mean_b.exp();
    PairedNllComparison {
        arm_a: arm_a.to_string(),
        arm_b: arm_b.to_string(),
        n_tasks: n,
        mean_nll_a: mean_a,
        mean_nll_b: mean_b,
        mean_nll_delta: mean_d,
        ci95_low: mean_d - t_crit * se,
        ci95_high: mean_d + t_crit * se,
        t_stat,
        tasks_improved,
        tasks_worsened,
        ppl_a,
        ppl_b,
        ppl_ratio_b_over_a: if ppl_a > 0.0 { ppl_b / ppl_a } else { 1.0 },
    }
}

/// Reject any host-local absolute filesystem paths in aggregate-only serialized JSON.
pub fn assert_no_host_local_paths(report: &Value) -> Result<()> {
    let serialized = serde_json::to_string(report)?;
    for forbidden in ["/home/", "/tmp/", "/mnt/", "/Users/", "/var/"] {
        if serialized.contains(forbidden) {
            bail!("aggregate report contains forbidden host-local path prefix '{forbidden}'");
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Disjoint DEV vs. HELD-OUT Synthesis Suite & Base-Skill Retention Probes
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SynthesisTask {
    pub task_id: String,
    pub split: String,
    pub family: String,
    pub prompt: String,
    pub expected_answer: i64,
    /// Verified Rust-DSL function body (compiled & check-verified on DEV; strictly used ONLY
    /// for post-hoc teacher-forced NLL/perplexity on HELD-OUT, NEVER visible during generation).
    pub reference_dsl: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetentionProbe {
    pub probe_id: String,
    pub split: String,
    pub prompt: String,
    pub expected_answer: i64,
    /// Canonical short arithmetic response used ONLY for teacher-forced NLL tracking (and DEV replay).
    pub reference_completion: String,
}

// --- DEV Synthesis Families (4 families x 4 tasks = 16 DEV traces; 12 train + 4 val) ---

fn eval_dev_overtime_payroll(
    hours: i64,
    std_cap: i64,
    base_rate: i64,
    ot_rate: i64,
    bonus: i64,
) -> i64 {
    let reg = hours.min(std_cap) * base_rate;
    let ot = (hours - std_cap).max(0) * ot_rate;
    reg + ot + bonus
}

fn eval_dev_warehouse_pallet_cost(
    items: i64,
    per_pallet: i64,
    item_fee: i64,
    pallet_fee: i64,
    handling_pct: i64,
) -> i64 {
    let pallets = (items + per_pallet - 1) / per_pallet;
    let sub = items * item_fee + pallets * pallet_fee;
    sub + (sub * handling_pct) / 100
}

fn eval_dev_battery_drain_loop(
    charge: i64,
    drain: i64,
    recharge: i64,
    cycles: i64,
    floor_min: i64,
) -> i64 {
    let mut cur = charge;
    for _ in 0..cycles {
        cur = (cur - drain).max(floor_min) + recharge;
    }
    cur
}

fn eval_dev_tiered_loyalty_rebate(
    spend: i64,
    cut: i64,
    low_pct: i64,
    high_pct: i64,
    max_rebate: i64,
) -> i64 {
    let low = (spend.min(cut) * low_pct) / 100;
    let high = ((spend - cut).max(0) * high_pct) / 100;
    (low + high).min(max_rebate)
}

pub fn build_dev_synthesis_suite(seed: u64) -> Vec<SynthesisTask> {
    let mut rng = SplitMix64::new(seed ^ 0xD370_1111_2222_3333);
    let mut tasks = Vec::with_capacity(16);

    for idx in 0..4usize {
        // 1. dev_overtime_payroll
        let std_cap = rng.range_i64(35, 45);
        let hours = std_cap + rng.range_i64(5, 25);
        let base_rate = rng.range_i64(22, 48);
        let ot_rate = base_rate + rng.range_i64(10, 28);
        let bonus = rng.range_i64(150, 550);
        let exp = eval_dev_overtime_payroll(hours, std_cap, base_rate, ot_rate, bonus);
        let c1 = (50, 40, 20, 30, 100);
        let c1o = eval_dev_overtime_payroll(c1.0, c1.1, c1.2, c1.3, c1.4);
        let c2 = (30, 40, 25, 40, 50);
        let c2o = eval_dev_overtime_payroll(c2.0, c2.1, c2.2, c2.3, c2.4);
        let split = if idx < 3 { "dev_train" } else { "dev_val" };
        tasks.push(SynthesisTask {
            task_id: format!("dev_payroll_{idx:02}"),
            split: split.to_string(),
            family: "dev_overtime_payroll".to_string(),
            prompt: format!(
                "Compute employee payroll with overtime and flat bonus (exact integer).\n\
                 Given integer inputs: hours, std_cap, base_rate, ot_rate, bonus.\n\
                 Rule: Compute reg = min(hours, std_cap) * base_rate and ot = max(0, hours - std_cap) * ot_rate. Return reg + ot + bonus.\n\
                 Public check 1: hours = {}, std_cap = {}, base_rate = {}, ot_rate = {}, bonus = {} => {c1o}\n\
                 Public check 2: hours = {}, std_cap = {}, base_rate = {}, ot_rate = {}, bonus = {} => {c2o}\n\
                 Target query: hours = {hours}, std_cap = {std_cap}, base_rate = {base_rate}, ot_rate = {ot_rate}, bonus = {bonus}.\n\
                 Return the exact integer answer for the target query.",
                c1.0, c1.1, c1.2, c1.3, c1.4, c2.0, c2.1, c2.2, c2.3, c2.4
            ),
            expected_answer: exp,
            reference_dsl: "reg = min(hours, std_cap) * base_rate\n    ot = max(0, hours - std_cap) * ot_rate\n    total = reg + ot + bonus\n    return total\n}".to_string(),
        });

        // 2. dev_warehouse_pallet_cost
        let per_pallet = rng.range_i64(12, 36);
        let items = rng.range_i64(180, 950);
        let item_fee = rng.range_i64(4, 15);
        let pallet_fee = rng.range_i64(35, 110);
        let handling_pct = rng.range_i64(6, 18);
        let exp =
            eval_dev_warehouse_pallet_cost(items, per_pallet, item_fee, pallet_fee, handling_pct);
        let c1 = (25, 10, 3, 20, 10);
        let c1o = eval_dev_warehouse_pallet_cost(c1.0, c1.1, c1.2, c1.3, c1.4);
        let c2 = (20, 10, 4, 15, 20);
        let c2o = eval_dev_warehouse_pallet_cost(c2.0, c2.1, c2.2, c2.3, c2.4);
        tasks.push(SynthesisTask {
            task_id: format!("dev_pallet_{idx:02}"),
            split: split.to_string(),
            family: "dev_warehouse_pallet_cost".to_string(),
            prompt: format!(
                "Compute warehouse pallet handling invoice (exact integer).\n\
                 Given integer inputs: items, per_pallet, item_fee, pallet_fee, handling_pct.\n\
                 Rule: Compute pallets = (items + per_pallet - 1) / per_pallet (ceiling division). Compute sub = items * item_fee + pallets * pallet_fee. Return sub + (sub * handling_pct) / 100.\n\
                 Public check 1: items = {}, per_pallet = {}, item_fee = {}, pallet_fee = {}, handling_pct = {} => {c1o}\n\
                 Public check 2: items = {}, per_pallet = {}, item_fee = {}, pallet_fee = {}, handling_pct = {} => {c2o}\n\
                 Target query: items = {items}, per_pallet = {per_pallet}, item_fee = {item_fee}, pallet_fee = {pallet_fee}, handling_pct = {handling_pct}.\n\
                 Return the exact integer answer for the target query.",
                c1.0, c1.1, c1.2, c1.3, c1.4, c2.0, c2.1, c2.2, c2.3, c2.4
            ),
            expected_answer: exp,
            reference_dsl: "pallets = (items + per_pallet - 1) / per_pallet\n    sub = items * item_fee + pallets * pallet_fee\n    total = sub + (sub * handling_pct) / 100\n    return total\n}".to_string(),
        });

        // 3. dev_battery_drain_loop
        let charge = rng.range_i64(400, 900);
        let drain = rng.range_i64(90, 190);
        let recharge = rng.range_i64(45, 110);
        let cycles = rng.range_i64(4, 12);
        let floor_min = rng.range_i64(50, 140);
        let exp = eval_dev_battery_drain_loop(charge, drain, recharge, cycles, floor_min);
        let c1 = (100, 40, 15, 3, 20);
        let c1o = eval_dev_battery_drain_loop(c1.0, c1.1, c1.2, c1.3, c1.4);
        let c2 = (50, 60, 10, 2, 15);
        let c2o = eval_dev_battery_drain_loop(c2.0, c2.1, c2.2, c2.3, c2.4);
        tasks.push(SynthesisTask {
            task_id: format!("dev_battery_{idx:02}"),
            split: split.to_string(),
            family: "dev_battery_drain_loop".to_string(),
            prompt: format!(
                "Simulate battery charge over discrete drain-and-recharge cycles (exact integer).\n\
                 Given integer inputs: charge, drain, recharge, cycles, floor_min.\n\
                 Rule: Start cur = charge. Repeat cycles times: update cur = max(floor_min, cur - drain) + recharge. Return cur.\n\
                 Public check 1: charge = {}, drain = {}, recharge = {}, cycles = {}, floor_min = {} => {c1o}\n\
                 Public check 2: charge = {}, drain = {}, recharge = {}, cycles = {}, floor_min = {} => {c2o}\n\
                 Target query: charge = {charge}, drain = {drain}, recharge = {recharge}, cycles = {cycles}, floor_min = {floor_min}.\n\
                 Return the exact integer answer for the target query.",
                c1.0, c1.1, c1.2, c1.3, c1.4, c2.0, c2.1, c2.2, c2.3, c2.4
            ),
            expected_answer: exp,
            reference_dsl: "cur = charge\n    for i in 0..cycles {\n        cur = max(floor_min, cur - drain) + recharge\n    }\n    return cur\n}".to_string(),
        });

        // 4. dev_tiered_loyalty_rebate
        let cut = rng.range_i64(1_000, 3_500);
        let spend = cut + rng.range_i64(600, 4_500);
        let low_pct = rng.range_i64(2, 6);
        let high_pct = low_pct + rng.range_i64(4, 10);
        let max_rebate = rng.range_i64(350, 1_200);
        let exp = eval_dev_tiered_loyalty_rebate(spend, cut, low_pct, high_pct, max_rebate);
        let c1 = (500, 200, 5, 10, 100);
        let c1o = eval_dev_tiered_loyalty_rebate(c1.0, c1.1, c1.2, c1.3, c1.4);
        let c2 = (1000, 300, 5, 20, 100);
        let c2o = eval_dev_tiered_loyalty_rebate(c2.0, c2.1, c2.2, c2.3, c2.4);
        tasks.push(SynthesisTask {
            task_id: format!("dev_loyalty_{idx:02}"),
            split: split.to_string(),
            family: "dev_tiered_loyalty_rebate".to_string(),
            prompt: format!(
                "Compute capped two-tier loyalty rebate (exact integer).\n\
                 Given integer inputs: spend, cut, low_pct, high_pct, max_rebate.\n\
                 Rule: Compute low = (min(spend, cut) * low_pct) / 100 and high = (max(0, spend - cut) * high_pct) / 100. Return min(low + high, max_rebate).\n\
                 Public check 1: spend = {}, cut = {}, low_pct = {}, high_pct = {}, max_rebate = {} => {c1o}\n\
                 Public check 2: spend = {}, cut = {}, low_pct = {}, high_pct = {}, max_rebate = {} => {c2o}\n\
                 Target query: spend = {spend}, cut = {cut}, low_pct = {low_pct}, high_pct = {high_pct}, max_rebate = {max_rebate}.\n\
                 Return the exact integer answer for the target query.",
                c1.0, c1.1, c1.2, c1.3, c1.4, c2.0, c2.1, c2.2, c2.3, c2.4
            ),
            expected_answer: exp,
            reference_dsl: "low = (min(spend, cut) * low_pct) / 100\n    high = (max(0, spend - cut) * high_pct) / 100\n    reb = min(low + high, max_rebate)\n    return reb\n}".to_string(),
        });
    }

    tasks
}

// --- HELD-OUT Synthesis Families (3 brand-new families x 12 tasks = 36 strictly unseen tasks) ---

fn eval_cloud_compute_bill(
    gpu_hrs: i64,
    free_hrs: i64,
    rate_std: i64,
    rate_burst: i64,
    burst_cut: i64,
    sla_credit_pct: i64,
) -> i64 {
    let billable = (gpu_hrs - free_hrs).max(0);
    let std_cost = billable.min(burst_cut) * rate_std;
    let burst_cost = (billable - burst_cut).max(0) * rate_burst;
    let sub = std_cost + burst_cost;
    let disc = (sub * sla_credit_pct) / 100;
    sub - disc
}

fn eval_freight_container_toll(
    crates: i64,
    cap: i64,
    crate_wt: i64,
    tare_wt: i64,
    per_kg: i64,
    bridge_fee: i64,
    cap_toll: i64,
) -> i64 {
    let boxes = (crates + cap - 1) / cap;
    let wt = crates * crate_wt + boxes * tare_wt;
    let raw = wt * per_kg + boxes * bridge_fee;
    raw.min(cap_toll)
}

fn eval_reservoir_flow_sim(
    level: i64,
    inflow: i64,
    outflow: i64,
    max_cap: i64,
    steps: i64,
) -> i64 {
    let mut water = level;
    for _ in 0..steps {
        water = (water + inflow).min(max_cap);
        water = (water - outflow).max(0);
    }
    water
}

pub fn build_eval_synthesis_suite(seed: u64) -> Vec<SynthesisTask> {
    let mut rng = SplitMix64::new(seed ^ 0xE7A1_5555_6666_7777);
    let mut tasks = Vec::with_capacity(36);

    for idx in 0..12usize {
        // Family 1: eval_cloud_compute_bill (6 params, multi-step free tier + split + SLA credit)
        let free_hrs = rng.range_i64(40, 120);
        let burst_cut = rng.range_i64(180, 460);
        let gpu_hrs = free_hrs + burst_cut + rng.range_i64(120, 780);
        let rate_std = rng.range_i64(14, 34);
        let rate_burst = rate_std + rng.range_i64(11, 29);
        let sla_credit_pct = rng.range_i64(5, 22);
        let exp = eval_cloud_compute_bill(
            gpu_hrs,
            free_hrs,
            rate_std,
            rate_burst,
            burst_cut,
            sla_credit_pct,
        );
        let c1 = (100, 20, 10, 20, 50, 10);
        let c1o = eval_cloud_compute_bill(c1.0, c1.1, c1.2, c1.3, c1.4, c1.5);
        let c2 = (15, 20, 10, 25, 40, 15);
        let c2o = eval_cloud_compute_bill(c2.0, c2.1, c2.2, c2.3, c2.4, c2.5);
        tasks.push(SynthesisTask {
            task_id: format!("eval_cloud_{idx:02}"),
            split: "held_out_eval".to_string(),
            family: "eval_cloud_compute_bill".to_string(),
            prompt: format!(
                "Compute monthly cloud GPU compute bill with free allowance, burst pricing, and SLA credit (exact integer).\n\
                 Given integer inputs: gpu_hrs, free_hrs, rate_std, rate_burst, burst_cut, sla_credit_pct.\n\
                 Rule: Compute billable = max(0, gpu_hrs - free_hrs). Compute std_cost = min(billable, burst_cut) * rate_std and burst_cost = max(0, billable - burst_cut) * rate_burst. Let sub = std_cost + burst_cost, and return sub - (sub * sla_credit_pct) / 100.\n\
                 Public check 1: gpu_hrs = {}, free_hrs = {}, rate_std = {}, rate_burst = {}, burst_cut = {}, sla_credit_pct = {} => {c1o}\n\
                 Public check 2: gpu_hrs = {}, free_hrs = {}, rate_std = {}, rate_burst = {}, burst_cut = {}, sla_credit_pct = {} => {c2o}\n\
                 Target query: gpu_hrs = {gpu_hrs}, free_hrs = {free_hrs}, rate_std = {rate_std}, rate_burst = {rate_burst}, burst_cut = {burst_cut}, sla_credit_pct = {sla_credit_pct}.\n\
                 Return the exact integer answer for the target query.",
                c1.0, c1.1, c1.2, c1.3, c1.4, c1.5, c2.0, c2.1, c2.2, c2.3, c2.4, c2.5
            ),
            expected_answer: exp,
            reference_dsl: "billable = max(0, gpu_hrs - free_hrs)\n    std_cost = min(billable, burst_cut) * rate_std\n    burst_cost = max(0, billable - burst_cut) * rate_burst\n    sub = std_cost + burst_cost\n    total = sub - (sub * sla_credit_pct) / 100\n    return total\n}".to_string(),
        });

        // Family 2: eval_freight_container_toll (7 params, ceiling containers + gross weight + capped bridge toll)
        let cap = rng.range_i64(14, 38);
        let crates = rng.range_i64(145, 790);
        let crate_wt = rng.range_i64(12, 34);
        let tare_wt = rng.range_i64(120, 380);
        let per_kg = rng.range_i64(3, 11);
        let bridge_fee = rng.range_i64(180, 520);
        let raw_est = eval_freight_container_toll(
            crates,
            cap,
            crate_wt,
            tare_wt,
            per_kg,
            bridge_fee,
            i64::MAX / 4,
        );
        let cap_toll = if idx % 2 == 0 {
            raw_est - rng.range_i64(250, 3_500).min(raw_est / 3)
        } else {
            raw_est + rng.range_i64(500, 4_000)
        };
        let exp = eval_freight_container_toll(
            crates, cap, crate_wt, tare_wt, per_kg, bridge_fee, cap_toll,
        );
        let c1 = (11, 5, 4, 10, 2, 15, 500);
        let c1o = eval_freight_container_toll(c1.0, c1.1, c1.2, c1.3, c1.4, c1.5, c1.6);
        let c2 = (10, 5, 6, 10, 3, 20, 200);
        let c2o = eval_freight_container_toll(c2.0, c2.1, c2.2, c2.3, c2.4, c2.5, c2.6);
        tasks.push(SynthesisTask {
            task_id: format!("eval_freight_{idx:02}"),
            split: "held_out_eval".to_string(),
            family: "eval_freight_container_toll".to_string(),
            prompt: format!(
                "Compute capped freight container bridge toll from crate count and container tare weight (exact integer).\n\
                 Given integer inputs: crates, cap, crate_wt, tare_wt, per_kg, bridge_fee, cap_toll.\n\
                 Rule: Compute boxes = (crates + cap - 1) / cap (ceiling integer division). Compute wt = crates * crate_wt + boxes * tare_wt. Compute raw = wt * per_kg + boxes * bridge_fee. Return min(raw, cap_toll).\n\
                 Public check 1: crates = {}, cap = {}, crate_wt = {}, tare_wt = {}, per_kg = {}, bridge_fee = {}, cap_toll = {} => {c1o}\n\
                 Public check 2: crates = {}, cap = {}, crate_wt = {}, tare_wt = {}, per_kg = {}, bridge_fee = {}, cap_toll = {} => {c2o}\n\
                 Target query: crates = {crates}, cap = {cap}, crate_wt = {crate_wt}, tare_wt = {tare_wt}, per_kg = {per_kg}, bridge_fee = {bridge_fee}, cap_toll = {cap_toll}.\n\
                 Return the exact integer answer for the target query.",
                c1.0, c1.1, c1.2, c1.3, c1.4, c1.5, c1.6,
                c2.0, c2.1, c2.2, c2.3, c2.4, c2.5, c2.6
            ),
            expected_answer: exp,
            reference_dsl: "boxes = (crates + cap - 1) / cap\n    wt = crates * crate_wt + boxes * tare_wt\n    raw = wt * per_kg + boxes * bridge_fee\n    toll = min(raw, cap_toll)\n    return toll\n}".to_string(),
        });

        // Family 3: eval_reservoir_flow_sim (5 params, bounded loop with upper spill cap AND zero floor)
        let max_cap = rng.range_i64(600, 1_500);
        let level = rng.range_i64(150, max_cap - 100);
        let inflow = rng.range_i64(110, 340);
        let outflow = rng.range_i64(90, 310);
        let steps = rng.range_i64(5, 16);
        let exp = eval_reservoir_flow_sim(level, inflow, outflow, max_cap, steps);
        let c1 = (80, 50, 30, 120, 3);
        let c1o = eval_reservoir_flow_sim(c1.0, c1.1, c1.2, c1.3, c1.4);
        let c2 = (20, 10, 45, 100, 2);
        let c2o = eval_reservoir_flow_sim(c2.0, c2.1, c2.2, c2.3, c2.4);
        tasks.push(SynthesisTask {
            task_id: format!("eval_reservoir_{idx:02}"),
            split: "held_out_eval".to_string(),
            family: "eval_reservoir_flow_sim".to_string(),
            prompt: format!(
                "Simulate water reservoir volume across discrete inflow/spill/outflow steps (exact integer).\n\
                 Given integer inputs: level, inflow, outflow, max_cap, steps.\n\
                 Rule: Start water = level. Repeat steps times: first update water = min(water + inflow, max_cap), then update water = max(0, water - outflow). Return water.\n\
                 Public check 1: level = {}, inflow = {}, outflow = {}, max_cap = {}, steps = {} => {c1o}\n\
                 Public check 2: level = {}, inflow = {}, outflow = {}, max_cap = {}, steps = {} => {c2o}\n\
                 Target query: level = {level}, inflow = {inflow}, outflow = {outflow}, max_cap = {max_cap}, steps = {steps}.\n\
                 Return the exact integer answer for the target query.",
                c1.0, c1.1, c1.2, c1.3, c1.4, c2.0, c2.1, c2.2, c2.3, c2.4
            ),
            expected_answer: exp,
            reference_dsl: "water = level\n    for i in 0..steps {\n        water = min(water + inflow, max_cap)\n        water = max(0, water - outflow)\n    }\n    return water\n}".to_string(),
        });
    }

    tasks
}

pub fn build_dev_retention_anchors() -> Vec<RetentionProbe> {
    vec![
        RetentionProbe {
            probe_id: "dev_ret_00".into(),
            split: "dev_retention".into(),
            prompt: "Compute 14 * 7 + 19.".into(),
            expected_answer: 117,
            reference_completion: "14 * 7 = 98\n98 + 19 = 117\nFinal Answer: 117\n".into(),
        },
        RetentionProbe {
            probe_id: "dev_ret_01".into(),
            split: "dev_retention".into(),
            prompt: "A bakery starts with 96 rolls and sells 38. How many rolls remain?".into(),
            expected_answer: 58,
            reference_completion: "96 - 38 = 58\nFinal Answer: 58\n".into(),
        },
        RetentionProbe {
            probe_id: "dev_ret_02".into(),
            split: "dev_retention".into(),
            prompt: "Compute (25 + 17) * 4.".into(),
            expected_answer: 168,
            reference_completion: "25 + 17 = 42\n42 * 4 = 168\nFinal Answer: 168\n".into(),
        },
        RetentionProbe {
            probe_id: "dev_ret_03".into(),
            split: "dev_retention".into(),
            prompt: "What is 144 / 12 + 31?".into(),
            expected_answer: 43,
            reference_completion: "144 / 12 = 12\n12 + 31 = 43\nFinal Answer: 43\n".into(),
        },
        RetentionProbe {
            probe_id: "dev_ret_04".into(),
            split: "dev_retention".into(),
            prompt: "A train travels 65 km per hour for 3 hours. How many km does it travel?".into(),
            expected_answer: 195,
            reference_completion: "65 * 3 = 195\nFinal Answer: 195\n".into(),
        },
        RetentionProbe {
            probe_id: "dev_ret_05".into(),
            split: "dev_retention".into(),
            prompt: "Compute 210 - 67 - 43.".into(),
            expected_answer: 100,
            reference_completion: "210 - 67 = 143\n143 - 43 = 100\nFinal Answer: 100\n".into(),
        },
        RetentionProbe {
            probe_id: "dev_ret_06".into(),
            split: "dev_retention".into(),
            prompt: "Each crate holds 9 bottles. How many bottles are in 13 crates?".into(),
            expected_answer: 117,
            reference_completion: "9 * 13 = 117\nFinal Answer: 117\n".into(),
        },
        RetentionProbe {
            probe_id: "dev_ret_07".into(),
            split: "dev_retention".into(),
            prompt: "Compute 8 * 8 + 6 * 6.".into(),
            expected_answer: 100,
            reference_completion: "64 + 36 = 100\nFinal Answer: 100\n".into(),
        },
    ]
}

pub fn build_eval_retention_probes() -> Vec<RetentionProbe> {
    vec![
        RetentionProbe {
            probe_id: "eval_ret_00".into(),
            split: "held_out_retention".into(),
            prompt: "Compute 18 * 6 + 15.".into(),
            expected_answer: 123,
            reference_completion: "18 * 6 = 108\n108 + 15 = 123\nFinal Answer: 123\n".into(),
        },
        RetentionProbe {
            probe_id: "eval_ret_01".into(),
            split: "held_out_retention".into(),
            prompt: "A library has 135 books on a shelf and lends out 49. How many remain?".into(),
            expected_answer: 86,
            reference_completion: "135 - 49 = 86\nFinal Answer: 86\n".into(),
        },
        RetentionProbe {
            probe_id: "eval_ret_02".into(),
            split: "held_out_retention".into(),
            prompt: "Compute (34 + 19) * 3.".into(),
            expected_answer: 159,
            reference_completion: "34 + 19 = 53\n53 * 3 = 159\nFinal Answer: 159\n".into(),
        },
        RetentionProbe {
            probe_id: "eval_ret_03".into(),
            split: "held_out_retention".into(),
            prompt: "What is 168 / 8 + 27?".into(),
            expected_answer: 48,
            reference_completion: "168 / 8 = 21\n21 + 27 = 48\nFinal Answer: 48\n".into(),
        },
        RetentionProbe {
            probe_id: "eval_ret_04".into(),
            split: "held_out_retention".into(),
            prompt: "A cyclist rides 24 km per hour for 5 hours. How many km in total?".into(),
            expected_answer: 120,
            reference_completion: "24 * 5 = 120\nFinal Answer: 120\n".into(),
        },
        RetentionProbe {
            probe_id: "eval_ret_05".into(),
            split: "held_out_retention".into(),
            prompt: "Compute 320 - 85 - 55.".into(),
            expected_answer: 180,
            reference_completion: "320 - 85 = 235\n235 - 55 = 180\nFinal Answer: 180\n".into(),
        },
        RetentionProbe {
            probe_id: "eval_ret_06".into(),
            split: "held_out_retention".into(),
            prompt: "A hall has 11 rows with 16 chairs per row. How many chairs in total?".into(),
            expected_answer: 176,
            reference_completion: "11 * 16 = 176\nFinal Answer: 176\n".into(),
        },
        RetentionProbe {
            probe_id: "eval_ret_07".into(),
            split: "held_out_retention".into(),
            prompt: "Compute 9 * 9 + 7 * 7.".into(),
            expected_answer: 130,
            reference_completion: "81 + 49 = 130\nFinal Answer: 130\n".into(),
        },
        RetentionProbe {
            probe_id: "eval_ret_08".into(),
            split: "held_out_retention".into(),
            prompt: "If 7 notebooks cost 12 dollars each, what is the total cost in dollars?".into(),
            expected_answer: 84,
            reference_completion: "7 * 12 = 84\nFinal Answer: 84\n".into(),
        },
        RetentionProbe {
            probe_id: "eval_ret_09".into(),
            split: "held_out_retention".into(),
            prompt: "Compute 45 + 68 + 27.".into(),
            expected_answer: 140,
            reference_completion: "45 + 68 = 113\n113 + 27 = 140\nFinal Answer: 140\n".into(),
        },
        RetentionProbe {
            probe_id: "eval_ret_10".into(),
            split: "held_out_retention".into(),
            prompt: "A tank holds 250 liters and drains 35 liters per minute for 4 minutes. How many liters remain?".into(),
            expected_answer: 110,
            reference_completion: "35 * 4 = 140\n250 - 140 = 110\nFinal Answer: 110\n".into(),
        },
        RetentionProbe {
            probe_id: "eval_ret_11".into(),
            split: "held_out_retention".into(),
            prompt: "Compute (90 - 36) / 6 + 19.".into(),
            expected_answer: 28,
            reference_completion: "90 - 36 = 54\n54 / 6 = 9\n9 + 19 = 28\nFinal Answer: 28\n".into(),
        },
    ]
}

fn verify_program_on_checks(
    prog: &SkillBytecodeProgram,
    public_checks: &[(Vec<i64>, i64)],
) -> (bool, Option<String>) {
    if public_checks.is_empty() {
        return (false, Some("no_public_checks".into()));
    }
    for (idx, (raw_args, want)) in public_checks.iter().enumerate() {
        let args: Vec<SkillValue> = raw_args.iter().copied().map(SkillValue::Int).collect();
        if let Err(e) = validate_preconditions(&prog.schema, &args) {
            return (false, Some(format!("precondition_err_chk{idx}:{e}")));
        }
        match execute_bytecode(prog, &args, true) {
            Ok((got, _)) => {
                if got != *want {
                    return (
                        false,
                        Some(format!("check_{idx}_mismatch:got={got},want={want}")),
                    );
                }
            }
            Err(e) => return (false, Some(format!("vm_err_chk{idx}:{e}"))),
        }
    }
    (true, None)
}

/// Programmatic hygiene gate verifying `0%` overlap between DEV and HELD-OUT suites
/// AND proving every reference DSL compiles and passes 100% of public checks + target answers.
pub fn verify_suite_hygiene(
    dev_tasks: &[SynthesisTask],
    eval_tasks: &[SynthesisTask],
    dev_ret: &[RetentionProbe],
    eval_ret: &[RetentionProbe],
) -> Result<Value> {
    let dev_families: BTreeSet<&str> = dev_tasks.iter().map(|t| t.family.as_str()).collect();
    let eval_families: BTreeSet<&str> = eval_tasks.iter().map(|t| t.family.as_str()).collect();
    let family_overlap: Vec<&str> = dev_families.intersection(&eval_families).copied().collect();
    if !family_overlap.is_empty() {
        bail!("DEV/EVAL family overlap detected: {family_overlap:?}");
    }

    let dev_ids: BTreeSet<&str> = dev_tasks.iter().map(|t| t.task_id.as_str()).collect();
    let eval_ids: BTreeSet<&str> = eval_tasks.iter().map(|t| t.task_id.as_str()).collect();
    if dev_ids.intersection(&eval_ids).next().is_some() {
        bail!("DEV/EVAL task_id overlap detected");
    }

    let dev_prompts: BTreeSet<&str> = dev_tasks.iter().map(|t| t.prompt.as_str()).collect();
    let eval_prompts: BTreeSet<&str> = eval_tasks.iter().map(|t| t.prompt.as_str()).collect();
    if dev_prompts.intersection(&eval_prompts).next().is_some() {
        bail!("DEV/EVAL prompt overlap detected");
    }

    let mut dev_param_sigs: BTreeSet<Vec<String>> = BTreeSet::new();
    let mut eval_param_sigs: BTreeSet<Vec<String>> = BTreeSet::new();

    for (label, list, sig_set) in [
        ("dev", dev_tasks, &mut dev_param_sigs),
        ("eval", eval_tasks, &mut eval_param_sigs),
    ] {
        for task in list {
            let parsed = parse_prompt_problem(&task.prompt)
                .ok_or_else(|| anyhow::anyhow!("failed to parse prompt for {}", task.task_id))?;
            sig_set.insert(parsed.param_names.clone());
            let full_dsl = format!(
                "fn solve({}) {{\n    {}",
                parsed.param_names.join(", "),
                task.reference_dsl
            );
            let prog = compile_dsl_to_bytecode(&full_dsl, &parsed.param_names, &task.task_id)
                .map_err(|e| {
                    anyhow::anyhow!("reference_dsl compile error ({label}/{}): {e}", task.task_id)
                })?;
            let (ok, err) = verify_program_on_checks(&prog, &parsed.public_checks);
            if !ok {
                bail!(
                    "reference_dsl failed public checks ({label}/{}): {:?}",
                    task.task_id,
                    err
                );
            }
            let target_vals: Vec<SkillValue> =
                parsed.target_args.iter().copied().map(SkillValue::Int).collect();
            let (got, _) = execute_bytecode(&prog, &target_vals, true).map_err(|e| {
                anyhow::anyhow!("reference_dsl target exec error ({label}/{}): {e}", task.task_id)
            })?;
            if got != task.expected_answer {
                bail!(
                    "reference_dsl target mismatch ({label}/{}): got={got} want={}",
                    task.task_id,
                    task.expected_answer
                );
            }
        }
    }

    if dev_param_sigs.intersection(&eval_param_sigs).next().is_some() {
        bail!("DEV/EVAL parameter-signature overlap detected");
    }

    let dev_ret_prompts: BTreeSet<&str> = dev_ret.iter().map(|p| p.prompt.as_str()).collect();
    let eval_ret_prompts: BTreeSet<&str> = eval_ret.iter().map(|p| p.prompt.as_str()).collect();
    if dev_ret_prompts.intersection(&eval_ret_prompts).next().is_some() {
        bail!("DEV/EVAL retention probe prompt overlap detected");
    }
    for p in dev_ret.iter().chain(eval_ret.iter()) {
        if parse_llm_integer_answer(&p.reference_completion) != Some(p.expected_answer) {
            bail!(
                "retention probe {} reference_completion does not parse to {}",
                p.probe_id,
                p.expected_answer
            );
        }
    }

    let dev_train_count = dev_tasks.iter().filter(|t| t.split == "dev_train").count();
    let dev_val_count = dev_tasks.iter().filter(|t| t.split == "dev_val").count();

    Ok(json!({
        "dev_total_tasks": dev_tasks.len(),
        "dev_train_tasks": dev_train_count,
        "dev_val_tasks": dev_val_count,
        "dev_families": dev_families.into_iter().collect::<Vec<_>>(),
        "eval_total_tasks": eval_tasks.len(),
        "eval_families": eval_families.into_iter().collect::<Vec<_>>(),
        "dev_retention_anchors": dev_ret.len(),
        "eval_retention_probes": eval_ret.len(),
        "dev_eval_family_overlap": 0,
        "dev_eval_param_signature_overlap": 0,
        "dev_eval_prompt_overlap": 0,
        "dev_eval_retention_overlap": 0,
        "all_reference_dsl_verified": true,
        "suite_digest_sha256": sha256_hex(
            format!("{:?}|{:?}|{:?}|{:?}", dev_tasks, eval_tasks, dev_ret, eval_ret).as_bytes()
        )
    }))
}

// ---------------------------------------------------------------------------
// Exact f64 Linear Algebra Helpers (Cholesky, Nullspace Basis, Router, LN VJP)
// ---------------------------------------------------------------------------

/// Solve symmetric positive-definite `A X = B` (`A` is `n x n`, `B` is `n x m` column-major)
/// via exact `f64` Cholesky factorization `A = L L^T`.
fn cholesky_solve_multi(a: &[f64], n: usize, rhs_cols: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
    if n == 0 {
        return Ok(vec![Vec::new(); rhs_cols.len()]);
    }
    let mut l = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if sum <= 1e-15 {
                    bail!("Cholesky failed: matrix not SPD at diag {i} (sum={sum:.3e})");
                }
                l[i * n + j] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }

    let mut sol = Vec::with_capacity(rhs_cols.len());
    for b in rhs_cols {
        if b.len() != n {
            bail!("RHS length {} != {n}", b.len());
        }
        let mut y = vec![0.0_f64; n];
        for i in 0..n {
            let mut sum = b[i];
            for k in 0..i {
                sum -= l[i * n + k] * y[k];
            }
            y[i] = sum / l[i * n + i];
        }
        let mut x = vec![0.0_f64; n];
        for i in (0..n).rev() {
            let mut sum = y[i];
            for k in (i + 1)..n {
                sum -= l[k * n + i] * x[k];
            }
            x[i] = sum / l[i * n + i];
        }
        sol.push(x);
    }
    Ok(sol)
}

/// Build an orthonormal basis (`Vec<Vec<f64>>`, each length `dim`) spanning the dominant
/// subspace of `rows` using modified Gram-Schmidt with norm-ordered pivoting.
/// Guarantees exact orthogonality (`||U^T U - I|| < 1e-12`) and captures `>= 99.9%` of row energy
/// up to `max_rank`.
fn orthonormal_subspace_basis(rows: &[Vec<f64>], dim: usize, max_rank: usize) -> Vec<Vec<f64>> {
    if rows.is_empty() || dim == 0 || max_rank == 0 {
        return Vec::new();
    }
    let mut residuals: Vec<Vec<f64>> = rows.to_vec();
    let total_energy: f64 = residuals
        .iter()
        .map(|r| r.iter().map(|&v| v * v).sum::<f64>())
        .sum();
    if total_energy <= 1e-18 {
        return Vec::new();
    }
    let mut basis: Vec<Vec<f64>> = Vec::new();
    let mut captured_energy = 0.0_f64;

    for _ in 0..max_rank.min(dim) {
        let mut best_idx = None;
        let mut best_norm_sq = 0.0_f64;
        for (idx, r) in residuals.iter().enumerate() {
            let ns: f64 = r.iter().map(|&v| v * v).sum();
            if ns > best_norm_sq {
                best_norm_sq = ns;
                best_idx = Some(idx);
            }
        }
        if best_norm_sq <= 1e-12 {
            break;
        }
        let idx = best_idx.unwrap();
        let inv = 1.0 / best_norm_sq.sqrt();
        let mut u: Vec<f64> = residuals[idx].iter().map(|&v| v * inv).collect();
        // Re-orthogonalize against existing basis for numerical stability
        for b in &basis {
            let dot: f64 = u.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum();
            for j in 0..dim {
                u[j] -= dot * b[j];
            }
        }
        let u_norm_sq: f64 = u.iter().map(|&v| v * v).sum();
        if u_norm_sq <= 1e-12 {
            break;
        }
        let u_inv = 1.0 / u_norm_sq.sqrt();
        for v in &mut u {
            *v *= u_inv;
        }
        for r in &mut residuals {
            let dot: f64 = r.iter().zip(u.iter()).map(|(&x, &y)| x * y).sum();
            captured_energy += dot * dot;
            for j in 0..dim {
                r[j] -= dot * u[j];
            }
        }
        basis.push(u);
        if captured_energy >= 0.999 * total_energy {
            break;
        }
    }
    basis
}

/// Project vector `v` into the orthogonal complement of `basis`: `v - U (U^T v)`.
fn project_orthogonal(v: &[f64], basis: &[Vec<f64>]) -> Vec<f64> {
    let mut out = v.to_vec();
    for u in basis {
        let dot: f64 = out.iter().zip(u.iter()).map(|(&a, &b)| a * b).sum();
        for (o, &ui) in out.iter_mut().zip(u.iter()) {
            *o -= dot * ui;
        }
    }
    out
}

/// Exact LayerNorm pullback `d_x = J_LN(x)^T g_h` where `h = w * ((x - mean) / std) + b`.
#[cfg(feature = "cuda")]
fn layernorm_pullback(x_in: &[f32], norm_w: &[f32], eps: f32, grad_h: &[f64]) -> Vec<f64> {
    let c = x_in.len();
    let mean = x_in.iter().map(|&v| v as f64).sum::<f64>() / (c as f64);
    let var = x_in
        .iter()
        .map(|&v| {
            let d = (v as f64) - mean;
            d * d
        })
        .sum::<f64>()
        / (c as f64);
    let inv_std = 1.0 / (var + (eps as f64)).sqrt();
    let mut u = vec![0.0_f64; c];
    let mut gw = vec![0.0_f64; c];
    let mut mean_gw = 0.0_f64;
    let mut mean_gw_u = 0.0_f64;
    for j in 0..c {
        u[j] = ((x_in[j] as f64) - mean) * inv_std;
        gw[j] = grad_h[j] * (norm_w[j] as f64);
        mean_gw += gw[j];
        mean_gw_u += gw[j] * u[j];
    }
    mean_gw /= c as f64;
    mean_gw_u /= c as f64;
    (0..c)
        .map(|j| inv_std * (gw[j] - mean_gw - u[j] * mean_gw_u))
        .collect()
}

/// Closed-form regularized Fisher/centroid router separating positive (DEV synthesis) from
/// negative (DEV retention anchor) normalized hidden states, calibrated to hit target
/// positive logit `+2.5` (gate ~0.92) and negative logit `-3.5` (gate ~0.03).
#[cfg(feature = "cuda")]
fn fit_router_gate(pos: &[Vec<f32>], neg: &[Vec<f32>]) -> (Vec<f32>, f32, f64, f64) {
    let c = pos[0].len();
    let mut mu_p = vec![0.0_f64; c];
    let mut mu_n = vec![0.0_f64; c];
    for v in pos {
        for j in 0..c {
            mu_p[j] += v[j] as f64;
        }
    }
    for v in neg {
        for j in 0..c {
            mu_n[j] += v[j] as f64;
        }
    }
    let np = pos.len().max(1) as f64;
    let nn = neg.len().max(1) as f64;
    for j in 0..c {
        mu_p[j] /= np;
        mu_n[j] /= nn;
    }
    let mut var_diag = vec![1e-2_f64; c];
    for v in pos {
        for j in 0..c {
            let d = (v[j] as f64) - mu_p[j];
            var_diag[j] += (d * d) / np;
        }
    }
    for v in neg {
        for j in 0..c {
            let d = (v[j] as f64) - mu_n[j];
            var_diag[j] += (d * d) / nn;
        }
    }
    let mut w: Vec<f64> = (0..c).map(|j| (mu_p[j] - mu_n[j]) / var_diag[j]).collect();
    let w_norm = w.iter().map(|&v| v * v).sum::<f64>().sqrt().max(1e-9);
    for v in &mut w {
        *v /= w_norm;
    }
    let mean_p: f64 = pos
        .iter()
        .map(|v| (0..c).map(|j| (v[j] as f64) * w[j]).sum::<f64>())
        .sum::<f64>()
        / np;
    let mean_n: f64 = neg
        .iter()
        .map(|v| (0..c).map(|j| (v[j] as f64) * w[j]).sum::<f64>())
        .sum::<f64>()
        / nn;
    let sep = (mean_p - mean_n).max(1e-3);
    // Map mean_p -> +2.5 (sigmoid ≈ 0.924) and mean_n -> -3.5 (sigmoid ≈ 0.029)
    let scale = (6.0 / sep).clamp(0.1, 8.0);
    let router_w: Vec<f32> = w.iter().map(|&v| (v * scale) as f32).collect();
    let router_bias = (2.5 - scale * mean_p) as f32;

    let sigmoid = |z: f64| 1.0 / (1.0 + (-z).exp());
    let mean_gate_pos = pos
        .iter()
        .map(|v| {
            let dot: f64 = (0..c).map(|j| (v[j] as f64) * (router_w[j] as f64)).sum();
            sigmoid(dot + (router_bias as f64))
        })
        .sum::<f64>()
        / np;
    let mean_gate_neg = neg
        .iter()
        .map(|v| {
            let dot: f64 = (0..c).map(|j| (v[j] as f64) * (router_w[j] as f64)).sum();
            sigmoid(dot + (router_bias as f64))
        })
        .sum::<f64>()
        / nn;
    (router_w, router_bias, mean_gate_pos, mean_gate_neg)
}

// ---------------------------------------------------------------------------
// Arm Evaluation Types & Report Structures
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FamilySummaryRow {
    pub family: String,
    pub total: usize,
    pub first_try_pass: usize,
    pub k_le_4_pass: usize,
    pub mean_nll: f64,
    pub perplexity: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArmEvalMetrics {
    pub arm_name: String,
    pub num_layers: usize,
    pub total_params: usize,
    pub grown_params: usize,
    pub spawned_experts: usize,
    pub uses_init_state_prefix: bool,
    pub optimizer_updates: usize,
    pub teacher_calls: usize,
    pub eval_total: usize,
    pub first_try_pass: usize,
    pub first_try_rate: f64,
    pub k_le_4_pass: usize,
    pub k_le_4_rate: f64,
    pub mean_verified_dsl_nll: f64,
    pub verified_dsl_perplexity: f64,
    pub total_eval_target_tokens: usize,
    pub retention_total: usize,
    pub retention_pass: usize,
    pub retention_rate: f64,
    pub solo_retention_regressions: usize,
    pub retention_mean_nll: f64,
    pub total_llm_calls: usize,
    pub wall_sec: f64,
    pub family_breakdown: Vec<FamilySummaryRow>,
}

#[cfg(feature = "cuda")]
struct ArmRawOutcomes {
    metrics: ArmEvalMetrics,
    first_try_vec: Vec<bool>,
    k_le_4_vec: Vec<bool>,
    per_task_nll: Vec<f64>,
    synth_outputs: Vec<String>,
    ret_pass_vec: Vec<bool>,
    ret_outputs: Vec<String>,
}

#[cfg(feature = "cuda")]
fn retention_chat_prompt(prompt: &str) -> String {
    format!(
        "User: {prompt}\nDo not restate inputs or use LaTeX/markdown. Write 1-3 short plain arithmetic lines and finish immediately with `Final Answer: <integer>`.\n\nAssistant: <think></think>\nCalculation:\n"
    )
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn evaluate_arm_live(
    arm_name: &str,
    solver: &mut Rwkv7GpuSolver,
    eval_tasks: &[SynthesisTask],
    eval_ret: &[RetentionProbe],
    max_candidates: usize,
    max_new_tokens: usize,
    optimizer_updates: usize,
    base_ret_pass: Option<&[bool]>,
) -> Result<ArmRawOutcomes> {
    let t0 = Instant::now();
    let mut first_try_vec = Vec::with_capacity(eval_tasks.len());
    let mut k_le_4_vec = Vec::with_capacity(eval_tasks.len());
    let mut per_task_nll = Vec::with_capacity(eval_tasks.len());
    let mut synth_outputs = Vec::with_capacity(eval_tasks.len());
    let mut total_llm_calls = 0usize;
    let mut total_eval_target_tokens = 0usize;
    let mut total_eval_nll_sum = 0.0_f64;

    // Per-family accumulators: (total, first_pass, k_pass, nll_sum, tok_sum)
    let mut fam_acc: BTreeMap<String, (usize, usize, usize, f64, usize)> = BTreeMap::new();

    for task in eval_tasks {
        // Zero ground-truth peeking: parse ONLY `task.prompt`!
        let parsed = parse_prompt_problem(&task.prompt)
            .ok_or_else(|| anyhow::anyhow!("cannot parse prompt for {}", task.task_id))?;

        let mut accepted_answer: Option<i64> = None;
        let mut first_try_ok = false;
        let mut first_raw_dsl = String::new();
        let mut last_failure: Option<(String, String)> = None;
        let mut first_min_margin: Option<usize> = None;

        for attempt in 0..max_candidates.max(1) {
            let (variant, repair, branch) = match attempt {
                0 => (0usize, None, None),
                1 => {
                    if let Some((ref prev, ref err)) = last_failure {
                        (0usize, Some((prev.as_str(), err.as_str())), None)
                    } else {
                        (1usize, None, None)
                    }
                }
                2 => (1usize, None, None),
                _ => (0usize, None, first_min_margin),
            };

            let cand = solver.synthesize(
                &task.prompt,
                variant,
                repair,
                branch,
                max_new_tokens,
            )?;
            total_llm_calls += 1;
            if attempt == 0 {
                first_raw_dsl = cand.raw_dsl.clone();
                first_min_margin = cand.min_margin_step;
            }
            let full_dsl = format!(
                "fn solve({}) {{\n    {}",
                parsed.param_names.join(", "),
                cand.raw_dsl
            );
            match compile_dsl_to_bytecode(&full_dsl, &parsed.param_names, &task.task_id) {
                Ok(prog) => {
                    let (checks_ok, err) = verify_program_on_checks(&prog, &parsed.public_checks);
                    if checks_ok {
                        let target_vals: Vec<SkillValue> = parsed
                            .target_args
                            .iter()
                            .copied()
                            .map(SkillValue::Int)
                            .collect();
                        if let Ok((ans, _)) = execute_bytecode(&prog, &target_vals, true) {
                            accepted_answer = Some(ans);
                            if attempt == 0 && ans == task.expected_answer {
                                first_try_ok = true;
                            }
                            break;
                        } else {
                            last_failure = Some((full_dsl, "target_vm_runtime_error".into()));
                        }
                    } else {
                        last_failure = Some((
                            full_dsl,
                            err.unwrap_or_else(|| "public_check_failed".into()),
                        ));
                    }
                }
                Err(compile_err) => {
                    last_failure = Some((full_dsl, format!("compile_error:{compile_err}")));
                }
            }
        }

        let k_ok = accepted_answer == Some(task.expected_answer);
        first_try_vec.push(first_try_ok);
        k_le_4_vec.push(k_ok);
        synth_outputs.push(first_raw_dsl);

        // Post-hoc teacher-forced verified-DSL NLL (strictly independent of generation)
        let tf_prompt = build_synthesis_chat_prompt(&task.prompt, 0, None);
        let (nll_sum, n_toks) = solver.teacher_forced_nll(&tf_prompt, &task.reference_dsl)?;
        let task_mean_nll = if n_toks > 0 {
            nll_sum / (n_toks as f64)
        } else {
            0.0
        };
        per_task_nll.push(task_mean_nll);
        total_eval_nll_sum += nll_sum;
        total_eval_target_tokens += n_toks;

        let e = fam_acc.entry(task.family.clone()).or_default();
        e.0 += 1;
        if first_try_ok {
            e.1 += 1;
        }
        if k_ok {
            e.2 += 1;
        }
        e.3 += nll_sum;
        e.4 += n_toks;
    }

    // Evaluate base-skill retention probes
    let mut ret_pass_vec = Vec::with_capacity(eval_ret.len());
    let mut ret_outputs = Vec::with_capacity(eval_ret.len());
    let mut ret_nll_sum = 0.0_f64;
    let mut ret_nll_toks = 0usize;

    for probe in eval_ret {
        let out = solver.solve(&probe.prompt)?;
        total_llm_calls += 1;
        let passed = out.parsed_answer == Some(probe.expected_answer);
        ret_pass_vec.push(passed);
        ret_outputs.push(out.raw_completion);

        let r_prompt = retention_chat_prompt(&probe.prompt);
        let (ns, nt) = solver.teacher_forced_nll(&r_prompt, &probe.reference_completion)?;
        ret_nll_sum += ns;
        ret_nll_toks += nt;
    }

    let first_try_pass = first_try_vec.iter().filter(|&&b| b).count();
    let k_le_4_pass = k_le_4_vec.iter().filter(|&&b| b).count();
    let retention_pass = ret_pass_vec.iter().filter(|&&b| b).count();
    let solo_retention_regressions = match base_ret_pass {
        Some(base) => base
            .iter()
            .zip(ret_pass_vec.iter())
            .filter(|&(&b, &c)| b && !c)
            .count(),
        None => 0,
    };

    let mean_verified_dsl_nll = if total_eval_target_tokens > 0 {
        total_eval_nll_sum / (total_eval_target_tokens as f64)
    } else {
        0.0
    };
    let retention_mean_nll = if ret_nll_toks > 0 {
        ret_nll_sum / (ret_nll_toks as f64)
    } else {
        0.0
    };

    let family_breakdown = fam_acc
        .into_iter()
        .map(|(family, (tot, fp, kp, ns, nt))| {
            let mn = if nt > 0 { ns / (nt as f64) } else { 0.0 };
            FamilySummaryRow {
                family,
                total: tot,
                first_try_pass: fp,
                k_le_4_pass: kp,
                mean_nll: mn,
                perplexity: mn.exp(),
            }
        })
        .collect();

    let model = solver.model();
    let metrics = ArmEvalMetrics {
        arm_name: arm_name.to_string(),
        num_layers: model.num_layers(),
        total_params: model.total_param_count(),
        grown_params: model.grown_param_count(),
        spawned_experts: model.total_spawned_experts(),
        uses_init_state_prefix: solver.init_state().is_some(),
        optimizer_updates,
        teacher_calls: 0,
        eval_total: eval_tasks.len(),
        first_try_pass,
        first_try_rate: first_try_pass as f64 / (eval_tasks.len().max(1) as f64),
        k_le_4_pass,
        k_le_4_rate: k_le_4_pass as f64 / (eval_tasks.len().max(1) as f64),
        mean_verified_dsl_nll,
        verified_dsl_perplexity: mean_verified_dsl_nll.exp(),
        total_eval_target_tokens,
        retention_total: eval_ret.len(),
        retention_pass,
        retention_rate: retention_pass as f64 / (eval_ret.len().max(1) as f64),
        solo_retention_regressions,
        retention_mean_nll,
        total_llm_calls,
        wall_sec: t0.elapsed().as_secs_f64(),
        family_breakdown,
    };

    Ok(ArmRawOutcomes {
        metrics,
        first_try_vec,
        k_le_4_vec,
        per_task_nll,
        synth_outputs,
        ret_pass_vec,
        ret_outputs,
    })
}

// ---------------------------------------------------------------------------
// Arm 3: DEV-Only Sleep Consolidation into RWKV-7 Persistent Prefix State
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda")]
fn format_dev_dsl_demo(task: &SynthesisTask) -> String {
    let parsed = parse_prompt_problem(&task.prompt).expect("verified DEV task");
    format!(
        "User: Write `fn solve({})` for this rule:\n{}\n\nAssistant: <think></think>\n```dsl\nfn solve({}) {{\n    {}\n```\n\n",
        parsed.param_names.join(", "),
        task.prompt,
        parsed.param_names.join(", "),
        task.reference_dsl
    )
}

#[cfg(feature = "cuda")]
fn format_dev_ret_demo(probe: &RetentionProbe) -> String {
    format!(
        "{}{}\n\n",
        retention_chat_prompt(&probe.prompt),
        probe.reference_completion
    )
}

#[cfg(feature = "cuda")]
fn scale_rwkv7_state(st: &Rwkv7G1jState, gamma: f32) -> Rwkv7G1jState {
    let mut out = st.clone();
    for l in 0..out.att_shift.len() {
        for v in &mut out.att_shift[l] {
            *v *= gamma;
        }
        for v in &mut out.ffn_shift[l] {
            *v *= gamma;
        }
        for v in &mut out.wkv[l] {
            *v *= gamma;
        }
    }
    out
}

#[cfg(feature = "cuda")]
fn average_rwkv7_states(states: &[Rwkv7G1jState], gamma: f32) -> Rwkv7G1jState {
    assert!(!states.is_empty());
    let mut out = states[0].clone();
    let inv = gamma / (states.len() as f32);
    for l in 0..out.att_shift.len() {
        for j in 0..out.att_shift[l].len() {
            let s: f32 = states.iter().map(|st| st.att_shift[l][j]).sum();
            out.att_shift[l][j] = s * inv;
        }
        for j in 0..out.ffn_shift[l].len() {
            let s: f32 = states.iter().map(|st| st.ffn_shift[l][j]).sum();
            out.ffn_shift[l][j] = s * inv;
        }
        for j in 0..out.wkv[l].len() {
            let s: f32 = states.iter().map(|st| st.wkv[l][j]).sum();
            out.wkv[l][j] = s * inv;
        }
    }
    out.ingested_events = states.iter().map(|s| s.ingested_events).sum();
    out
}

#[cfg(feature = "cuda")]
fn eval_dev_val_and_ret_nll(
    solver: &mut Rwkv7GpuSolver,
    dev_val: &[&SynthesisTask],
    dev_ret: &[RetentionProbe],
    check_ret_accuracy: bool,
) -> Result<(f64, f64, usize)> {
    let mut dsl_sum = 0.0_f64;
    let mut dsl_toks = 0usize;
    for t in dev_val {
        let p = build_synthesis_chat_prompt(&t.prompt, 0, None);
        let (ns, nt) = solver.teacher_forced_nll(&p, &t.reference_dsl)?;
        dsl_sum += ns;
        dsl_toks += nt;
    }
    let mut ret_sum = 0.0_f64;
    let mut ret_toks = 0usize;
    let mut ret_pass = 0usize;
    for r in dev_ret {
        let p = retention_chat_prompt(&r.prompt);
        let (ns, nt) = solver.teacher_forced_nll(&p, &r.reference_completion)?;
        ret_sum += ns;
        ret_toks += nt;
        if check_ret_accuracy {
            let out = solver.solve(&r.prompt)?;
            if out.parsed_answer == Some(r.expected_answer) {
                ret_pass += 1;
            }
        }
    }
    Ok((
        dsl_sum / (dsl_toks.max(1) as f64),
        ret_sum / (ret_toks.max(1) as f64),
        ret_pass,
    ))
}

#[cfg(feature = "cuda")]
fn consolidate_dev_prefix_state(
    solver: &mut Rwkv7GpuSolver,
    dev_tasks: &[SynthesisTask],
    dev_ret: &[RetentionProbe],
) -> Result<(Rwkv7G1jState, Value)> {
    let dev_train: Vec<&SynthesisTask> = dev_tasks
        .iter()
        .filter(|t| t.split == "dev_train")
        .collect();
    let dev_val: Vec<&SynthesisTask> = dev_tasks
        .iter()
        .filter(|t| t.split == "dev_val")
        .collect();

    solver.set_init_state(None)?;
    let (base_val_nll, base_ret_nll, base_ret_pass) =
        eval_dev_val_and_ret_nll(solver, &dev_val, dev_ret, true)?;

    // Build candidate prefix states strictly from DEV-train (+ DEV retention anchors for replay)
    let mut single_states = Vec::with_capacity(dev_train.len());
    for t in &dev_train {
        let demo = format_dev_dsl_demo(t);
        let ids = solver.tokenizer().encode(&demo);
        let mut st = solver.model().zero_state();
        solver
            .model_mut()
            .ingest_tokens(&mut st, &ids)
            .map_err(|e| anyhow::anyhow!("ingest DEV trace {}: {e}", t.task_id))?;
        st.ingested_events = ids.len();
        single_states.push(st);
    }

    // Diverse 4-family DEV-train representatives (1 per family: indices 0, 1, 2, 3)
    let chain4_text: String = dev_train
        .iter()
        .take(4)
        .map(|t| format_dev_dsl_demo(t))
        .collect();
    let chain4_ids = solver.tokenizer().encode(&chain4_text);
    let mut chain4_state = solver.model().zero_state();
    solver
        .model_mut()
        .ingest_tokens(&mut chain4_state, &chain4_ids)
        .map_err(|e| anyhow::anyhow!("ingest DEV chain4: {e}"))?;
    chain4_state.ingested_events = chain4_ids.len();

    // Interleaved sleep replay: 4 diverse DEV-train DSL traces + 2 DEV retention anchors
    let mut replay_text = chain4_text.clone();
    for probe in dev_ret.iter().take(2) {
        replay_text.push_str(&format_dev_ret_demo(probe));
    }
    let replay_ids = solver.tokenizer().encode(&replay_text);
    let mut replay_state = solver.model().zero_state();
    solver
        .model_mut()
        .ingest_tokens(&mut replay_state, &replay_ids)
        .map_err(|e| anyhow::anyhow!("ingest DEV sleep replay: {e}"))?;
    replay_state.ingested_events = replay_ids.len();

    let candidates: Vec<(&str, Rwkv7G1jState)> = vec![
        ("avg_dev12_g025", average_rwkv7_states(&single_states, 0.25)),
        ("avg_dev12_g050", average_rwkv7_states(&single_states, 0.50)),
        ("avg_dev12_g100", average_rwkv7_states(&single_states, 1.00)),
        ("chain4_g050", scale_rwkv7_state(&chain4_state, 0.50)),
        ("chain4_g100", chain4_state),
        ("sleep_replay_4dsl_2ret_g050", scale_rwkv7_state(&replay_state, 0.50)),
        ("sleep_replay_4dsl_2ret_g100", replay_state),
    ];

    let mut rows = Vec::new();
    let mut best_safe: Option<(usize, f64)> = None;
    let mut best_any: Option<(usize, f64)> = None;

    for (idx, (name, st)) in candidates.iter().enumerate() {
        solver.set_init_state(Some(st.clone()))?;
        let (val_nll, ret_nll, ret_pass) =
            eval_dev_val_and_ret_nll(solver, &dev_val, dev_ret, true)?;
        let ret_delta = ret_nll - base_ret_nll;
        let safe = ret_pass >= base_ret_pass && ret_delta <= 0.20;
        rows.push(json!({
            "candidate": name,
            "state_bytes": st.byte_len(),
            "ingested_tokens": st.ingested_events,
            "dev_val_dsl_nll": val_nll,
            "dev_val_dsl_nll_delta": val_nll - base_val_nll,
            "dev_ret_nll": ret_nll,
            "dev_ret_nll_delta": ret_delta,
            "dev_ret_pass": ret_pass,
            "dev_ret_base_pass": base_ret_pass,
            "passes_dev_retention_guard": safe,
        }));
        if best_any.is_none_or(|(_, b)| val_nll < b) {
            best_any = Some((idx, val_nll));
        }
        if safe && best_safe.is_none_or(|(_, b)| val_nll < b) {
            best_safe = Some((idx, val_nll));
        }
    }

    solver.set_init_state(None)?;
    let chosen_idx = best_safe.or(best_any).map_or(0, |(i, _)| i);
    let (chosen_name, chosen_state) = candidates.into_iter().nth(chosen_idx).unwrap();
    let diag = json!({
        "base_dev_val_dsl_nll": base_val_nll,
        "base_dev_ret_nll": base_ret_nll,
        "base_dev_ret_pass": base_ret_pass,
        "selected_candidate": chosen_name,
        "selected_state_bytes": chosen_state.byte_len(),
        "selected_state_sha256": chosen_state.digest_hex(),
        "optimizer_updates": 0,
        "candidates": rows,
    });
    Ok((chosen_state, diag))
}

// ---------------------------------------------------------------------------
// Arm 4: DEV-Only Grown Sparse Expert + Nullspace-Orthogonal Head Consolidation
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda")]
struct CapturedTokenSample {
    x_in: Vec<f32>,
    norm_top: Vec<f32>,
    h_post: Vec<f32>,
    logits: Vec<f32>,
    target_tok: u32,
}

#[cfg(feature = "cuda")]
fn capture_dev_token_samples(
    solver: &mut Rwkv7GpuSolver,
    pairs: &[(String, String)],
) -> Result<Vec<CapturedTokenSample>> {
    let c = solver.model().config.hidden_size;
    let eps = solver.model().config.norm_eps;
    let ones = vec![1.0_f32; c];
    let zeros = vec![0.0_f32; c];
    let mut out = Vec::new();

    for (prompt, target) in pairs {
        let prompt_ids = solver.tokenizer().encode(prompt);
        let target_ids = solver.tokenizer().encode(target);
        if prompt_ids.is_empty() || target_ids.is_empty() {
            continue;
        }
        let mut bs = solver
            .model()
            .alloc_gpu_batch_state(1)
            .map_err(|e| anyhow::anyhow!("alloc batch state: {e}"))?;
        let mut logits = solver
            .model_mut()
            .prefill_gpu_state_slot(&mut bs, 0, &prompt_ids)
            .map_err(|e| anyhow::anyhow!("prefill DEV capture: {e}"))?;
        for (idx, &tok) in target_ids.iter().enumerate() {
            let (x_in, h_post) = solver
                .model()
                .last_step_hidden_snapshot()
                .map_err(|e| anyhow::anyhow!("hidden snapshot: {e}"))?;
            let mut norm_top = vec![0.0_f32; c];
            layernorm_1d_cpu(&x_in, Some(&ones), Some(&zeros), &mut norm_top, 1, c, eps)
                .map_err(|e| anyhow::anyhow!("layernorm_1d_cpu: {e}"))?;
            out.push(CapturedTokenSample {
                x_in,
                norm_top,
                h_post,
                logits,
                target_tok: tok,
            });
            if idx + 1 < target_ids.len() {
                logits = solver
                    .model_mut()
                    .forward_last_logits_gpu_step(&mut bs, tok)
                    .map_err(|e| anyhow::anyhow!("decode DEV capture: {e}"))?;
            } else {
                logits = Vec::new();
            }
        }
    }
    Ok(out)
}

#[cfg(feature = "cuda")]
fn softmax_top_k_probs(logits: &[f32], target_tok: u32, top_k: usize) -> (Vec<(u32, f64)>, f64) {
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let mut exp_sum = 0.0_f64;
    for &v in logits {
        exp_sum += ((v as f64) - max_l).exp();
    }
    let inv_z = 1.0 / exp_sum.max(1e-30);

    // Collect top_k tokens by logit value + always include target_tok
    let mut top: Vec<(u32, f32)> = Vec::with_capacity(top_k + 2);
    let mut min_top = f32::NEG_INFINITY;
    for (idx, &v) in logits.iter().enumerate() {
        if top.len() < top_k || v > min_top {
            top.push((idx as u32, v));
            if top.len() > top_k * 2 {
                top.sort_by(|a, b| b.1.total_cmp(&a.1));
                top.truncate(top_k);
                min_top = top.last().map_or(f32::NEG_INFINITY, |x| x.1);
            }
        }
    }
    top.sort_by(|a, b| b.1.total_cmp(&a.1));
    top.truncate(top_k);
    if !top.iter().any(|&(t, _)| t == target_tok) {
        top.push((target_tok, logits[target_tok as usize]));
    }
    let probs: Vec<(u32, f64)> = top
        .into_iter()
        .map(|(t, v)| (t, (((v as f64) - max_l).exp()) * inv_z))
        .collect();
    let p_target = (((logits[target_tok as usize] as f64) - max_l).exp()) * inv_z;
    (probs, p_target)
}

#[cfg(feature = "cuda")]
fn consolidate_grown_expert_and_head_dev(
    solver: &mut Rwkv7GpuSolver,
    expert_layer_idx: usize,
    expert_idx: usize,
    expert_hidden_dim: usize,
    dev_tasks: &[SynthesisTask],
    dev_ret: &[RetentionProbe],
) -> Result<(usize, Value)> {
    let t0 = Instant::now();
    solver.set_init_state(None)?;

    let dev_train: Vec<&SynthesisTask> = dev_tasks
        .iter()
        .filter(|t| t.split == "dev_train")
        .collect();
    let dev_val: Vec<&SynthesisTask> = dev_tasks
        .iter()
        .filter(|t| t.split == "dev_val")
        .collect();

    let (base_val_nll, base_ret_nll, base_ret_pass) =
        eval_dev_val_and_ret_nll(solver, &dev_val, dev_ret, true)?;

    let c = solver.model().config.hidden_size;
    let eps = solver.model().config.norm_eps;
    let fn_w = solver.model().final_norm_weights().0.to_vec();

    // 1. Capture DEV-train synthesis & DEV retention hidden states
    let synth_pairs: Vec<(String, String)> = dev_train
        .iter()
        .map(|t| {
            (
                build_synthesis_chat_prompt(&t.prompt, 0, None),
                t.reference_dsl.clone(),
            )
        })
        .collect();
    let ret_pairs: Vec<(String, String)> = dev_ret
        .iter()
        .map(|r| (retention_chat_prompt(&r.prompt), r.reference_completion.clone()))
        .collect();

    let synth_samples = capture_dev_token_samples(solver, &synth_pairs)?;
    let ret_samples = capture_dev_token_samples(solver, &ret_pairs)?;

    // 2. Fit sparse channel_mix expert router + DEV-prototype key_bf16 + nullspace-projected val_bf16
    let pos_norms: Vec<Vec<f32>> = synth_samples.iter().map(|s| s.norm_top.clone()).collect();
    let neg_norms: Vec<Vec<f32>> = ret_samples.iter().map(|s| s.norm_top.clone()).collect();
    let (router_w, router_bias, mean_gate_dev_synth, mean_gate_dev_ret) =
        fit_router_gate(&pos_norms, &neg_norms);

    // Build key_bf16 [d_exp, C] from evenly spaced normalized DEV-train synthesis norm_top prototypes
    let d_exp = expert_hidden_dim;
    let mut key_f32 = vec![0.0_f32; d_exp * c];
    let mut key_bf16 = vec![0u16; d_exp * c];
    for k in 0..d_exp {
        let src = &synth_samples[(k * synth_samples.len()) / d_exp].norm_top;
        let norm_sq: f64 = src.iter().map(|&v| (v as f64) * (v as f64)).sum();
        let inv = (1.0 / norm_sq.sqrt().max(1e-6)) as f32;
        for j in 0..c {
            let w = src[j] * inv;
            let b = f32_to_bf16_rne(w);
            key_bf16[k * c + j] = b;
            key_f32[k * c + j] = bf16_to_f32_scalar(b);
        }
    }

    let compute_expert_phi = |norm_v: &[f32]| -> (f64, Vec<f64>) {
        let dot: f64 = (0..c)
            .map(|j| (norm_v[j] as f64) * (router_w[j] as f64))
            .sum();
        let gate = 1.0 / (1.0 + (-(dot + (router_bias as f64))).exp());
        let mut phi = vec![0.0_f64; d_exp];
        for k in 0..d_exp {
            let mut s = 0.0_f64;
            let row = &key_f32[k * c..(k + 1) * c];
            for j in 0..c {
                s += (row[j] as f64) * (norm_v[j] as f64);
            }
            let p = s.max(0.0);
            phi[k] = p * p;
        }
        (gate, phi)
    };

    // Orthonormal basis of DEV retention expert features (for strict nullspace orthogonality)
    let ret_phis: Vec<Vec<f64>> = ret_samples
        .iter()
        .map(|s| compute_expert_phi(&s.norm_top).1)
        .collect();
    let u_ret_phi = orthonormal_subspace_basis(&ret_phis, d_exp, 32);

    // Cache lm_head rows for all tokens needed to compute exact top-64 CE hidden gradients on DEV
    let mut needed_toks: BTreeSet<u32> = BTreeSet::new();
    let mut sample_top_probs: Vec<(Vec<(u32, f64)>, f64)> =
        Vec::with_capacity(synth_samples.len());
    for s in &synth_samples {
        let (tp, pt) = softmax_top_k_probs(&s.logits, s.target_tok, 64);
        for &(tok, _) in &tp {
            needed_toks.insert(tok);
        }
        sample_top_probs.push((tp, pt));
    }
    let mut lm_row_cache: BTreeMap<u32, Vec<f32>> = BTreeMap::new();
    for &tok in &needed_toks {
        let row = solver
            .model()
            .lm_head_row_f32(tok)
            .map_err(|e| anyhow::anyhow!("read lm_head row {tok}: {e}"))?;
        lm_row_cache.insert(tok, row);
    }

    // Accumulate normal equations: A_phi [d_exp x d_exp] = sum_t (g_t * phi_orth_t)(g_t * phi_orth_t)^T + lam I
    // and B_phi [C x d_exp] = sum_t d_x_t (g_t * phi_orth_t)^T
    let mut a_phi = vec![0.0_f64; d_exp * d_exp];
    let mut rhs_cols = vec![vec![0.0_f64; d_exp]; c];
    for (s, (top_probs, _)) in synth_samples.iter().zip(sample_top_probs.iter()) {
        let (gate, phi_raw) = compute_expert_phi(&s.norm_top);
        let phi_orth = project_orthogonal(&phi_raw, &u_ret_phi);
        let mut grad_h = vec![0.0_f64; c];
        // steepest descent direction in h-space: W_lm^T (e_y - p)
        if let Some(y_row) = lm_row_cache.get(&s.target_tok) {
            for j in 0..c {
                grad_h[j] += y_row[j] as f64;
            }
        }
        for &(tok, p) in top_probs {
            if let Some(row) = lm_row_cache.get(&tok) {
                for j in 0..c {
                    grad_h[j] -= p * (row[j] as f64);
                }
            }
        }
        let d_x = layernorm_pullback(&s.x_in, &fn_w, eps, &grad_h);
        // Normalize per-token step target magnitude slightly to avoid outlier domination
        let d_norm = d_x.iter().map(|&v| v * v).sum::<f64>().sqrt().max(1e-6);
        let target_scale = (1.0_f64).min(4.0 / d_norm);
        let g_phi: Vec<f64> = phi_orth.iter().map(|&v| gate * v).collect();
        for i in 0..d_exp {
            let gi = g_phi[i];
            if gi == 0.0 {
                continue;
            }
            for j in 0..d_exp {
                a_phi[i * d_exp + j] += gi * g_phi[j];
            }
            for ch in 0..c {
                rhs_cols[ch][i] += (d_x[ch] * target_scale) * gi;
            }
        }
    }
    let trace_a: f64 = (0..d_exp).map(|i| a_phi[i * d_exp + i]).sum();
    let lam_exp = (trace_a / (d_exp as f64)).max(1.0) * 0.25;
    for i in 0..d_exp {
        a_phi[i * d_exp + i] += lam_exp;
    }
    let v_exp_rows = cholesky_solve_multi(&a_phi, d_exp, &rhs_cols)?;
    // Project each row of V_exp orthogonal to u_ret_phi so V_exp @ phi_ret == 0 identically
    let v_exp_orth: Vec<Vec<f64>> = v_exp_rows
        .iter()
        .map(|row| project_orthogonal(row, &u_ret_phi))
        .collect();

    // Line-search expert scale alpha_exp strictly on DEV-val + DEV retention anchors
    let mut optimizer_updates = 0usize;
    let mut best_alpha_exp = 0.0_f64;
    let mut best_val_after_exp = base_val_nll;
    let mut expert_search_log = Vec::new();
    let mut best_exp_val_bf16 = vec![0u16; c * d_exp];

    for &alpha in &[0.02_f64, 0.06, 0.15, 0.35, 0.75, 1.50] {
        let mut cand_val_bf16 = vec![0u16; c * d_exp];
        for ch in 0..c {
            for k in 0..d_exp {
                cand_val_bf16[ch * d_exp + k] = f32_to_bf16_rne((alpha * v_exp_orth[ch][k]) as f32);
            }
        }
        solver
            .model_mut()
            .update_channel_mix_expert(
                expert_layer_idx,
                expert_idx,
                &router_w,
                router_bias,
                Some(&key_bf16),
                &cand_val_bf16,
            )
            .map_err(|e| anyhow::anyhow!("update spawned expert: {e}"))?;
        let (val_nll, ret_nll, ret_pass) =
            eval_dev_val_and_ret_nll(solver, &dev_val, dev_ret, true)?;
        let ret_delta = ret_nll - base_ret_nll;
        let safe = ret_pass >= base_ret_pass && ret_delta <= 0.05;
        expert_search_log.push(json!({
            "alpha_exp": alpha,
            "dev_val_nll": val_nll,
            "dev_val_delta": val_nll - base_val_nll,
            "dev_ret_nll_delta": ret_delta,
            "dev_ret_pass": ret_pass,
            "safe": safe,
        }));
        if safe && val_nll < best_val_after_exp - 1e-5 {
            best_val_after_exp = val_nll;
            best_alpha_exp = alpha;
            best_exp_val_bf16 = cand_val_bf16;
        }
    }

    // Apply winning spawned expert weights (ensure non-zero activation if any safe gain was found)
    solver
        .model_mut()
        .update_channel_mix_expert(
            expert_layer_idx,
            expert_idx,
            &router_w,
            router_bias,
            Some(&key_bf16),
            &best_exp_val_bf16,
        )
        .map_err(|e| anyhow::anyhow!("apply winning spawned expert: {e}"))?;
    let expert_val_frob = solver
        .model()
        .expert_val_frobenius_norm(expert_layer_idx, expert_idx)
        .map_err(|e| anyhow::anyhow!("expert frob norm: {e}"))?;
    if best_alpha_exp > 0.0 {
        optimizer_updates += 1;
    }

    // 3. Fit nullspace-orthogonal output-projection (lm_head) subspace delta strictly on DEV
    //    using exact Woodbury + Cholesky in f64 on active DEV synthesis tokens.
    let mut lm_head_total_frob = 0.0_f64;
    let mut lm_head_rounds_log = Vec::new();
    let mut cur_val_nll = best_val_after_exp;

    for round in 0..2usize {
        let post_synth = capture_dev_token_samples(solver, &synth_pairs)?;
        let post_ret = capture_dev_token_samples(solver, &ret_pairs)?;

        let ret_h_f64: Vec<Vec<f64>> = post_ret
            .iter()
            .map(|s| s.h_post.iter().map(|&v| v as f64).collect())
            .collect();
        let u_ret_h = orthonormal_subspace_basis(&ret_h_f64, c, 48);

        let n_tok = post_synth.len();
        let h_tilde: Vec<Vec<f64>> = post_synth
            .iter()
            .map(|s| {
                let hf: Vec<f64> = s.h_post.iter().map(|&v| v as f64).collect();
                project_orthogonal(&hf, &u_ret_h)
            })
            .collect();

        // Active vocabulary S_dev: all DEV target tokens + top-3 competing tokens on DEV
        let mut active_set: BTreeSet<u32> = BTreeSet::new();
        let mut probs_per_sample = Vec::with_capacity(n_tok);
        for s in &post_synth {
            let (tp, _) = softmax_top_k_probs(&s.logits, s.target_tok, 8);
            active_set.insert(s.target_tok);
            for &(tok, _) in tp.iter().take(3) {
                active_set.insert(tok);
            }
            probs_per_sample.push(tp);
        }
        let active_toks: Vec<u32> = active_set.into_iter().collect();
        let tok_to_idx: BTreeMap<u32, usize> = active_toks
            .iter()
            .enumerate()
            .map(|(i, &t)| (t, i))
            .collect();

        // Gram matrix K = H_tilde H_tilde^T + lambda I_N (N x N)
        let mut gram = vec![0.0_f64; n_tok * n_tok];
        for i in 0..n_tok {
            for j in i..n_tok {
                let dot: f64 = h_tilde[i]
                    .iter()
                    .zip(h_tilde[j].iter())
                    .map(|(&a, &b)| a * b)
                    .sum();
                gram[i * n_tok + j] = dot;
                gram[j * n_tok + i] = dot;
            }
        }
        let mean_diag = (0..n_tok).map(|i| gram[i * n_tok + i]).sum::<f64>() / (n_tok.max(1) as f64);
        let lam_lm = mean_diag.max(1.0) * 1.5;
        for i in 0..n_tok {
            gram[i * n_tok + i] += lam_lm;
        }

        // RHS columns G^T [n_tok] for each active token v
        let mut g_cols = vec![vec![0.0_f64; n_tok]; active_toks.len()];
        for (t, (s, tp)) in post_synth.iter().zip(probs_per_sample.iter()).enumerate() {
            if let Some(&vi) = tok_to_idx.get(&s.target_tok) {
                g_cols[vi][t] += 1.0;
            }
            for &(tok, p) in tp {
                if let Some(&vi) = tok_to_idx.get(&tok) {
                    g_cols[vi][t] -= p;
                }
            }
        }

        // Woodbury: X = K^{-1} G^T, then delta_W[v, :] = X[:, v]^T H_tilde (exact nullspace-orthogonal!)
        let x_cols = cholesky_solve_multi(&gram, n_tok, &g_cols)?;
        let mut unit_deltas: Vec<(u32, Vec<f32>)> = Vec::with_capacity(active_toks.len());
        for (vi, &tok) in active_toks.iter().enumerate() {
            let mut row = vec![0.0_f64; c];
            for t in 0..n_tok {
                let coeff = x_cols[vi][t];
                if coeff.abs() < 1e-12 {
                    continue;
                }
                for j in 0..c {
                    row[j] += coeff * h_tilde[t][j];
                }
            }
            let row_orth = project_orthogonal(&row, &u_ret_h);
            unit_deltas.push((tok, row_orth.into_iter().map(|v| v as f32).collect()));
        }

        // Line search step size eta strictly on DEV-val + DEV retention anchors
        let mut saved_rows: Vec<(u32, Vec<f32>)> = Vec::with_capacity(active_toks.len());
        for &tok in &active_toks {
            saved_rows.push((
                tok,
                solver
                    .model()
                    .lm_head_row_f32(tok)
                    .map_err(|e| anyhow::anyhow!("backup lm_head row {tok}: {e}"))?,
            ));
        }

        let mut best_eta = 0.0_f64;
        let mut best_round_val = cur_val_nll;
        let mut best_round_ret_delta = 0.0_f64;
        let mut best_round_ret_pass = base_ret_pass;

        for &eta in &[0.15_f64, 0.35, 0.70, 1.25, 2.00] {
            // Apply eta * unit_deltas relative to saved_rows
            let scaled: Vec<(u32, Vec<f32>)> = unit_deltas
                .iter()
                .map(|(tok, d)| (*tok, d.iter().map(|&v| v * (eta as f32)).collect()))
                .collect();
            let _ = solver
                .model_mut()
                .apply_lm_head_rows_delta_bf16(&scaled)
                .map_err(|e| anyhow::anyhow!("apply trial lm_head delta: {e}"))?;
            let (val_nll, ret_nll, ret_pass) =
                eval_dev_val_and_ret_nll(solver, &dev_val, dev_ret, true)?;
            let ret_delta = ret_nll - base_ret_nll;
            let safe = ret_pass >= base_ret_pass && ret_delta <= 0.05;
            if safe && val_nll < best_round_val - 1e-5 {
                best_round_val = val_nll;
                best_eta = eta;
                best_round_ret_delta = ret_delta;
                best_round_ret_pass = ret_pass;
            }
            // Restore saved_rows before next trial
            let mut restore = Vec::with_capacity(saved_rows.len());
            for (tok, orig) in &saved_rows {
                let cur = solver
                    .model()
                    .lm_head_row_f32(*tok)
                    .map_err(|e| anyhow::anyhow!("read cur lm_head row {tok}: {e}"))?;
                let diff: Vec<f32> = orig.iter().zip(cur.iter()).map(|(&o, &v)| o - v).collect();
                restore.push((*tok, diff));
            }
            let _ = solver
                .model_mut()
                .apply_lm_head_rows_delta_bf16(&restore)
                .map_err(|e| anyhow::anyhow!("restore lm_head rows: {e}"))?;
        }

        if best_eta > 0.0 {
            let winning: Vec<(u32, Vec<f32>)> = unit_deltas
                .iter()
                .map(|(tok, d)| (*tok, d.iter().map(|&v| v * (best_eta as f32)).collect()))
                .collect();
            let frob = solver
                .model_mut()
                .apply_lm_head_rows_delta_bf16(&winning)
                .map_err(|e| anyhow::anyhow!("commit lm_head delta: {e}"))?;
            lm_head_total_frob = (lm_head_total_frob * lm_head_total_frob + frob * frob).sqrt();
            optimizer_updates += 1;
            cur_val_nll = best_round_val;
            lm_head_rounds_log.push(json!({
                "round": round,
                "active_dev_tokens": active_toks.len(),
                "retention_nullspace_rank": u_ret_h.len(),
                "selected_eta": best_eta,
                "dev_val_nll": best_round_val,
                "dev_val_delta_vs_base": best_round_val - base_val_nll,
                "dev_ret_nll_delta": best_round_ret_delta,
                "dev_ret_pass": best_round_ret_pass,
                "applied_bf16_frobenius_norm": frob,
            }));
        } else {
            lm_head_rounds_log.push(json!({
                "round": round,
                "active_dev_tokens": active_toks.len(),
                "retention_nullspace_rank": u_ret_h.len(),
                "selected_eta": 0.0,
                "skipped_no_safe_dev_val_gain": true,
            }));
            break;
        }
    }

    let diag = json!({
        "base_dev_val_nll": base_val_nll,
        "base_dev_ret_nll": base_ret_nll,
        "base_dev_ret_pass": base_ret_pass,
        "final_dev_val_nll": cur_val_nll,
        "final_dev_val_nll_delta": cur_val_nll - base_val_nll,
        "dev_train_captured_tokens": synth_samples.len(),
        "dev_ret_captured_tokens": ret_samples.len(),
        "expert_layer_idx": expert_layer_idx,
        "expert_hidden_dim": d_exp,
        "expert_router_mean_gate_dev_synth": mean_gate_dev_synth,
        "expert_router_mean_gate_dev_ret": mean_gate_dev_ret,
        "expert_retention_nullspace_rank": u_ret_phi.len(),
        "expert_selected_alpha": best_alpha_exp,
        "expert_val_frobenius_norm": expert_val_frob,
        "expert_is_active_nonzero": expert_val_frob > 0.0,
        "expert_search": expert_search_log,
        "lm_head_delta_frobenius_norm": lm_head_total_frob,
        "lm_head_is_active_nonzero": lm_head_total_frob > 0.0,
        "lm_head_rounds": lm_head_rounds_log,
        "optimizer_updates": optimizer_updates,
        "consolidation_wall_sec": t0.elapsed().as_secs_f64(),
    });

    Ok((optimizer_updates, diag))
}

// ---------------------------------------------------------------------------
// Live 4-Arm Benchmark Entry Point
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda")]
fn capture_birth_drift_probe_logits(
    model: &mut ResidentRwkv7G1jModel,
    probe_token_seqs: &[Vec<u32>],
) -> Result<Vec<Vec<f32>>> {
    let mut out = Vec::new();
    for seq in probe_token_seqs {
        let mut bs = model
            .alloc_gpu_batch_state(1)
            .map_err(|e| anyhow::anyhow!("alloc probe batch state: {e}"))?;
        let mut logits = model
            .prefill_gpu_state_slot(&mut bs, 0, seq)
            .map_err(|e| anyhow::anyhow!("prefill probe: {e}"))?;
        out.push(logits.clone());
        for _ in 0..3 {
            let tok = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map_or(1u32, |(i, _)| i as u32);
            logits = model
                .forward_last_logits_gpu_step(&mut bs, tok)
                .map_err(|e| anyhow::anyhow!("decode probe: {e}"))?;
            out.push(logits.clone());
        }
    }
    Ok(out)
}

pub fn run_grow_consolidate(cfg: &GrowConsolidateConfig) -> Result<Value> {
    if !cfg.enabled {
        return Ok(disabled_report());
    }
    assert_writable_autonomous_loop_dir(&cfg.run_root, "grow_consolidate_root")?;
    assert_writable_skill_cache_dir(&cfg.run_root, "grow_consolidate_root")?;

    let dev_tasks = build_dev_synthesis_suite(cfg.seed);
    let eval_tasks = build_eval_synthesis_suite(cfg.seed);
    let dev_ret = build_dev_retention_anchors();
    let eval_ret = build_eval_retention_probes();
    let hygiene = verify_suite_hygiene(&dev_tasks, &eval_tasks, &dev_ret, &eval_ret)?;

    #[cfg(not(feature = "cuda"))]
    {
        let _ = hygiene;
        bail!("rsi-run grow-consolidate requires building with --features cuda");
    }

    #[cfg(feature = "cuda")]
    {
        let t_total = Instant::now();
        let rwkv_dir = cfg.rwkv7_dir.as_deref().ok_or_else(|| {
            anyhow::anyhow!("--rwkv7-dir <PATH> is required for live grow-consolidate benchmark")
        })?;
        let model_label = rwkv_dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("rwkv7-model")
            .to_string();

        let mut solver = Rwkv7GpuSolver::load(
            rwkv_dir,
            cfg.max_rwkv7_layers,
            cfg.require_cuda,
            cfg.max_new_tokens,
            None,
        )?;
        let device_name = solver.device_name().to_string();
        let base_layers = solver.model().num_layers();
        let base_params = solver.model().base_param_count();
        let lora_audit = solver.model().lora_fold_audit().clone();

        // Capture 24L birth-drift probe logits across 4 diverse prompts (16 logit vectors of len 65536)
        let probe_prompts = [
            build_synthesis_chat_prompt(&eval_tasks[0].prompt, 0, None),
            build_synthesis_chat_prompt(&eval_tasks[1].prompt, 0, None),
            build_synthesis_chat_prompt(&eval_tasks[2].prompt, 0, None),
            retention_chat_prompt(&eval_ret[0].prompt),
        ];
        let probe_seqs: Vec<Vec<u32>> = probe_prompts
            .iter()
            .map(|p| solver.tokenizer().encode(p))
            .collect();
        let base_probe_logits = capture_birth_drift_probe_logits(solver.model_mut(), &probe_seqs)?;

        // -------------------------------------------------------------------
        // Arm 1: Frozen 24L Base RWKV7-G1j-1.5B
        // -------------------------------------------------------------------
        let arm1 = evaluate_arm_live(
            "arm_frozen_base_rwkv7",
            &mut solver,
            &eval_tasks,
            &eval_ret,
            cfg.max_candidates,
            cfg.max_new_tokens,
            0,
            None,
        )?;

        // -------------------------------------------------------------------
        // Arm 3: Sleep-Consolidated Persistent Prefix State (`state_prefix`, 0 grad steps)
        //        Run on frozen 24L weights BEFORE weight mutation in Arm 4!
        // -------------------------------------------------------------------
        let (prefix_state, arm3_dev_diag) =
            consolidate_dev_prefix_state(&mut solver, &dev_tasks, &dev_ret)?;
        solver.set_init_state(Some(prefix_state))?;
        let arm3 = evaluate_arm_live(
            "arm_sleep_consolidated_prefix_state",
            &mut solver,
            &eval_tasks,
            &eval_ret,
            cfg.max_candidates,
            cfg.max_new_tokens,
            0,
            Some(&arm1.ret_pass_vec),
        )?;
        solver.set_init_state(None)?;

        // -------------------------------------------------------------------
        // Arm 2: Physical Parameter Growth (`24L -> 26L` + Spawned Sparse Expert) at Birth
        // -------------------------------------------------------------------
        let mid_idx = (base_layers / 2).max(1);
        solver
            .model_mut()
            .insert_identity_layer(mid_idx)
            .map_err(|e| anyhow::anyhow!("insert_identity_layer({mid_idx}): {e}"))?;
        let top_idx = solver.model().num_layers();
        solver
            .model_mut()
            .insert_identity_layer(top_idx)
            .map_err(|e| anyhow::anyhow!("insert_identity_layer({top_idx}): {e}"))?;
        let expert_layer_idx = solver.model().num_layers() - 1;
        let expert_idx = solver
            .model_mut()
            .spawn_channel_mix_expert(expert_layer_idx, cfg.expert_hidden_dim, cfg.seed)
            .map_err(|e| anyhow::anyhow!("spawn_channel_mix_expert: {e}"))?;

        let birth_expert_frob = solver
            .model()
            .expert_val_frobenius_norm(expert_layer_idx, expert_idx)
            .map_err(|e| anyhow::anyhow!("birth expert frob: {e}"))?;
        let grown_probe_logits =
            capture_birth_drift_probe_logits(solver.model_mut(), &probe_seqs)?;
        let birth_max_abs_logit_diff: f32 = base_probe_logits
            .iter()
            .zip(grown_probe_logits.iter())
            .map(|(a, b)| max_abs_diff(a, b))
            .fold(0.0_f32, f32::max);

        let arm2 = evaluate_arm_live(
            "arm_grown_birth_invariance_check",
            &mut solver,
            &eval_tasks,
            &eval_ret,
            cfg.max_candidates,
            cfg.max_new_tokens,
            0,
            Some(&arm1.ret_pass_vec),
        )?;

        let identical_synth_outputs = arm1
            .synth_outputs
            .iter()
            .zip(arm2.synth_outputs.iter())
            .filter(|(a, b)| a == b)
            .count();
        let identical_ret_outputs = arm1
            .ret_outputs
            .iter()
            .zip(arm2.ret_outputs.iter())
            .filter(|(a, b)| a == b)
            .count();
        let birth_max_abs_nll_diff = arm1
            .per_task_nll
            .iter()
            .zip(arm2.per_task_nll.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);

        // -------------------------------------------------------------------
        // Arm 4: Sleep-Consolidated Grown Sparse Expert + Nullspace-Orthogonal Head
        // -------------------------------------------------------------------
        let (arm4_updates, arm4_dev_diag) = consolidate_grown_expert_and_head_dev(
            &mut solver,
            expert_layer_idx,
            expert_idx,
            cfg.expert_hidden_dim,
            &dev_tasks,
            &dev_ret,
        )?;
        let arm4 = evaluate_arm_live(
            "arm_sleep_consolidated_grown_expert_head",
            &mut solver,
            &eval_tasks,
            &eval_ret,
            cfg.max_candidates,
            cfg.max_new_tokens,
            arm4_updates,
            Some(&arm1.ret_pass_vec),
        )?;

        // -------------------------------------------------------------------
        // Paired Exact Statistical Comparisons & Honest Verdict
        // -------------------------------------------------------------------
        let cmp_arm2_first = compare_binary(
            "arm_frozen_base_rwkv7",
            &arm1.first_try_vec,
            "arm_grown_birth_invariance_check",
            &arm2.first_try_vec,
        );
        let cmp_arm3_first = compare_binary(
            "arm_frozen_base_rwkv7",
            &arm1.first_try_vec,
            "arm_sleep_consolidated_prefix_state",
            &arm3.first_try_vec,
        );
        let cmp_arm3_k4 = compare_binary(
            "arm_frozen_base_rwkv7",
            &arm1.k_le_4_vec,
            "arm_sleep_consolidated_prefix_state",
            &arm3.k_le_4_vec,
        );
        let cmp_arm4_first = compare_binary(
            "arm_frozen_base_rwkv7",
            &arm1.first_try_vec,
            "arm_sleep_consolidated_grown_expert_head",
            &arm4.first_try_vec,
        );
        let cmp_arm4_k4 = compare_binary(
            "arm_frozen_base_rwkv7",
            &arm1.k_le_4_vec,
            "arm_sleep_consolidated_grown_expert_head",
            &arm4.k_le_4_vec,
        );
        let cmp_arm4_vs_arm3_first = compare_binary(
            "arm_sleep_consolidated_prefix_state",
            &arm3.first_try_vec,
            "arm_sleep_consolidated_grown_expert_head",
            &arm4.first_try_vec,
        );

        let nll_arm2 = compare_paired_nll(
            "arm_frozen_base_rwkv7",
            &arm1.per_task_nll,
            "arm_grown_birth_invariance_check",
            &arm2.per_task_nll,
        );
        let nll_arm3 = compare_paired_nll(
            "arm_frozen_base_rwkv7",
            &arm1.per_task_nll,
            "arm_sleep_consolidated_prefix_state",
            &arm3.per_task_nll,
        );
        let nll_arm4 = compare_paired_nll(
            "arm_frozen_base_rwkv7",
            &arm1.per_task_nll,
            "arm_sleep_consolidated_grown_expert_head",
            &arm4.per_task_nll,
        );
        let nll_arm4_vs_arm3 = compare_paired_nll(
            "arm_sleep_consolidated_prefix_state",
            &arm3.per_task_nll,
            "arm_sleep_consolidated_grown_expert_head",
            &arm4.per_task_nll,
        );

        let birth_exact_zero = birth_max_abs_logit_diff == 0.0
            && identical_synth_outputs == eval_tasks.len()
            && identical_ret_outputs == eval_ret.len()
            && arm2.metrics.solo_retention_regressions == 0;

        let any_synth_gain = (arm3.metrics.first_try_pass > arm1.metrics.first_try_pass
            && arm3.metrics.solo_retention_regressions == 0)
            || (arm4.metrics.first_try_pass > arm1.metrics.first_try_pass
                && arm4.metrics.solo_retention_regressions == 0)
            || (arm3.metrics.k_le_4_pass > arm1.metrics.k_le_4_pass
                && arm3.metrics.solo_retention_regressions == 0)
            || (arm4.metrics.k_le_4_pass > arm1.metrics.k_le_4_pass
                && arm4.metrics.solo_retention_regressions == 0);
        let any_nll_gain = (nll_arm3.ci95_high < 0.0 && arm3.metrics.solo_retention_regressions == 0)
            || (nll_arm4.ci95_high < 0.0 && arm4.metrics.solo_retention_regressions == 0);

        let verdict = if !birth_exact_zero {
            "BIRTH_INVARIANCE_FAILED"
        } else if any_synth_gain && any_nll_gain {
            "GROWTH_EXACT_ZERO_DRIFT_AND_SLEEP_CONSOLIDATION_IMPROVED_SYNTHESIS_AND_NLL"
        } else if any_nll_gain {
            "GROWTH_EXACT_ZERO_DRIFT_AND_NLL_IMPROVED_GREEDY_NEUTRAL"
        } else if any_synth_gain {
            "GROWTH_EXACT_ZERO_DRIFT_AND_SYNTHESIS_IMPROVED"
        } else {
            "GROWTH_EXACT_ZERO_DRIFT_CONSOLIDATION_NEUTRAL"
        };

        let report = json!({
            "format": GROW_CONSOLIDATE_FORMAT,
            "status": "completed",
            "verdict": verdict,
            "regime": "sleep_consolidation",
            "alpha_spent": 0.0,
            "teacher_calls": 0,
            "device_name": device_name,
            "model_label": model_label,
            "seed": cfg.seed,
            "max_candidates": cfg.max_candidates,
            "max_new_tokens": cfg.max_new_tokens,
            "expert_hidden_dim": cfg.expert_hidden_dim,
            "total_wall_sec": t_total.elapsed().as_secs_f64(),
            "issue_149_lora_audit": lora_audit,
            "suite_hygiene": hygiene,
            "growth_invariance": {
                "base_layers": base_layers,
                "grown_layers": solver.model().num_layers(),
                "inserted_layer_indices": solver.model().inserted_layer_indices(),
                "spawned_expert_layer_idx": expert_layer_idx,
                "spawned_expert_hidden_dim": cfg.expert_hidden_dim,
                "base_params": base_params,
                "grown_params": solver.model().grown_param_count(),
                "total_params": solver.model().total_param_count(),
                "param_growth_pct": (solver.model().grown_param_count() as f64 / (base_params.max(1) as f64)) * 100.0,
                "birth_expert_val_frobenius_norm": birth_expert_frob,
                "birth_probe_vectors_checked": base_probe_logits.len(),
                "birth_max_abs_logit_diff": birth_max_abs_logit_diff,
                "birth_max_abs_nll_diff": birth_max_abs_nll_diff,
                "birth_identical_synth_outputs": identical_synth_outputs,
                "birth_total_synth_outputs": eval_tasks.len(),
                "birth_identical_retention_outputs": identical_ret_outputs,
                "birth_total_retention_outputs": eval_ret.len(),
                "exact_zero_birth_drift_verified": birth_exact_zero,
            },
            "arms": {
                "arm_frozen_base_rwkv7": arm1.metrics,
                "arm_grown_birth_invariance_check": arm2.metrics,
                "arm_sleep_consolidated_prefix_state": arm3.metrics,
                "arm_sleep_consolidated_grown_expert_head": arm4.metrics,
            },
            "dev_consolidation": {
                "arm3_prefix_state": arm3_dev_diag,
                "arm4_grown_expert_head": arm4_dev_diag,
            },
            "paired_comparisons": {
                "first_try_arm2_vs_arm1": cmp_arm2_first,
                "first_try_arm3_vs_arm1": cmp_arm3_first,
                "k_le_4_arm3_vs_arm1": cmp_arm3_k4,
                "first_try_arm4_vs_arm1": cmp_arm4_first,
                "k_le_4_arm4_vs_arm1": cmp_arm4_k4,
                "first_try_arm4_vs_arm3": cmp_arm4_vs_arm3_first,
                "nll_arm2_vs_arm1": nll_arm2,
                "nll_arm3_vs_arm1": nll_arm3,
                "nll_arm4_vs_arm1": nll_arm4,
                "nll_arm4_vs_arm3": nll_arm4_vs_arm3,
            }
        });

        assert_no_host_local_paths(&report)?;
        fs::create_dir_all(&cfg.run_root)?;
        let out_path = cfg.run_root.join(GROW_CONSOLIDATE_RESULTS_FILE);
        fs::write(&out_path, serde_json::to_string_pretty(&report)? + "\n")?;
        Ok(report)
    }
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_off_contract() {
        let cfg = GrowConsolidateConfig::default();
        assert!(!cfg.enabled);
        let rep = run_grow_consolidate(&cfg).unwrap();
        assert_eq!(rep["status"], "disabled");
        assert_eq!(rep["regime"], "sleep_consolidation");
        assert_eq!(rep["alpha_spent"], 0.0);
        assert_eq!(rep["optimizer_updates"], 0);
        assert_eq!(rep["teacher_calls"], 0);
    }

    #[test]
    fn test_suite_hygiene_zero_overlap_and_all_dsl_verified() {
        let dev = build_dev_synthesis_suite(DEFAULT_GROW_SEED);
        let eval = build_eval_synthesis_suite(DEFAULT_GROW_SEED);
        let dev_ret = build_dev_retention_anchors();
        let eval_ret = build_eval_retention_probes();

        assert_eq!(dev.len(), 16);
        assert_eq!(eval.len(), 36);
        assert_eq!(dev_ret.len(), 8);
        assert_eq!(eval_ret.len(), 12);

        let hygiene = verify_suite_hygiene(&dev, &eval, &dev_ret, &eval_ret).unwrap();
        assert_eq!(hygiene["dev_train_tasks"], 12);
        assert_eq!(hygiene["dev_val_tasks"], 4);
        assert_eq!(hygiene["eval_total_tasks"], 36);
        assert_eq!(hygiene["dev_eval_family_overlap"], 0);
        assert_eq!(hygiene["dev_eval_param_signature_overlap"], 0);
        assert_eq!(hygiene["dev_eval_prompt_overlap"], 0);
        assert_eq!(hygiene["dev_eval_retention_overlap"], 0);
        assert_eq!(hygiene["all_reference_dsl_verified"], true);
        assert_no_host_local_paths(&hygiene).unwrap();
    }

    #[test]
    fn test_exact_mcnemar_and_nullspace_linear_algebra() {
        assert!((exact_mcnemar_two_sided(0, 0) - 1.0).abs() < 1e-12);
        assert!((exact_mcnemar_two_sided(6, 0) - 0.03125).abs() < 1e-12);

        // Cholesky SPD solve check
        let a = vec![4.0, 1.0, 1.0, 3.0];
        let rhs = vec![vec![5.0, 4.0]];
        let sol = cholesky_solve_multi(&a, 2, &rhs).unwrap();
        assert!((sol[0][0] - 1.0).abs() < 1e-12);
        assert!((sol[0][1] - 1.0).abs() < 1e-12);

        // Orthonormal nullspace projection check
        let ret_rows = vec![
            vec![1.0, 0.0, 0.0, 0.0],
            vec![1.0, 2.0, 0.0, 0.0],
        ];
        let basis = orthonormal_subspace_basis(&ret_rows, 4, 4);
        assert_eq!(basis.len(), 2);
        let v = vec![3.0, 4.0, 5.0, 6.0];
        let p = project_orthogonal(&v, &basis);
        assert!(p[0].abs() < 1e-12);
        assert!(p[1].abs() < 1e-12);
        assert!((p[2] - 5.0).abs() < 1e-12);
        assert!((p[3] - 6.0).abs() < 1e-12);
    }

    #[test]
    fn test_host_local_path_guard_rejects_leaks() {
        let bad = json!({"model_path": "/home/alice/models/rwkv7"});
        assert!(assert_no_host_local_paths(&bad).is_err());
        let good = json!({"model_label": "RWKV7-G1j-1.5B-20260831"});
        assert!(assert_no_host_local_paths(&good).is_ok());
    }
}

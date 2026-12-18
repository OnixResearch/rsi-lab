#![forbid(unsafe_code)]
//! Wave R1: Closed Multi-Generation Stacked Self-Improvement (`Gen-0 -> Gen-1 -> Gen-2`)
//! Using Precedence-Aware Egglog `M = 3` Sleep Consolidation on a Brand-New Blind Single-Use
//! External Lockbox (`envlab-stacked-egglog-rsi-lockbox-v1`).
//!
//! Scientific architecture:
//! - **Gen-0 (`24L` frozen `RWKV7-G1j-1.5B`):** Solves Tier-1 DEV families (public checks ONLY,
//!   `0` ground-truth peeking) while struggling on harder Tier-2 multi-stage stateful loop DEV
//!   families. Evaluated blind on all `48` stripped lockbox tasks (`arm_r1_gen0_frozen_24l`).
//! - **Gen-0 -> Gen-1 (`24L -> 26L`, `E = 1`, `birth_max_abs_logit_diff == 0.0`, `3` updates):**
//!   Expands `Gen-0`'s OWN live verified Tier-1 DEV programs via CPU precedence-aware Egglog
//!   `M = 3` equivalence (`0` teacher calls), consolidates Expert 1 (`1` nullspace-orthogonal
//!   channel-mix expert + `2` nullspace-orthogonal sparse `lm_head` updates, `12/12` retention),
//!   and evaluates blind (`arm_r1_gen1_egglog_m3_e1`).
//! - **Gen-1 Tier-2 DEV Self-Play & Gen-1 -> Gen-2 (`26L`, `E = 1 -> E = 2`, exact `0.0` birth
//!   drift on adding Expert 2, `3` updates):** `Gen-1` ITSELF attempts harder Tier-2 stateful
//!   loop DEV tasks (public checks ONLY, logging `gen0_dev_tier2_solved` vs `gen1_dev_tier2_solved`),
//!   expands `Gen-1`'s OWN live Tier-2 discoveries via CPU Egglog `M = 3`, consolidates Expert 2,
//!   fits DEV-only 2-way contrastive LOFO prompt-locked routers + `RoutedLmHeadDeltas`, verifies
//!   `12/12` retention, and evaluates blind (`arm_r1_gen2_stacked_egglog_m3_e2`).
//! - **Matched `Gen-2 1-form` Ablation (`arm_r1_gen2_1form_ablation`):** Exact same `26L`, `E = 2`
//!   architecture, exact same `3 + 3 = 6` updates, exact same `Gen-0` Tier-1 & `Gen-1` Tier-2
//!   verified DEV programs, WITHOUT Egglog `M = 3` expansion (`M = 1` single natural form).
//! - **Quad-Hybrid (`arm_r1_gen2_quad_hybrid_qwen3`):** Fresh `Gen-2` pass (`0` cross-arm
//!   memoization, `0` GT peeking) with public-check gating -> check-failed tasks ONLY escalate
//!   to frozen `Qwen3-8B` -> live Egglog bytecode compression on every accepted program.
//! - **Blind Single-Use Grading:** Submits ONCE to `environment-lab grade-stacked-egglog-rsi-submission`,
//!   reads ONLY `aggregate_verdict.json` + `receipt.json`, and verifies 2nd replay exits `rc = 1`.
//!
//! Governance & Hygiene:
//! - Strictly default-off (`--enable-experiment`), `regime = "sleep_consolidation"`,
//!   `alpha_spent = 0.0`, `teacher_calls = 0`, exact `optimizer_updates` logged per generation,
//!   `ground_truth_peeking = false`, `cross_arm_memoization = false`, `total_wall_secs <= 1,450s`,
//!   `0` host-local paths/IPs in code or saved JSON reports.

use crate::autonomous_loop::assert_writable_autonomous_loop_dir;
use crate::backend::sort_json_value;
use crate::egglog_skills::{
    DslStmt, EgglogTask, SplitMix64, compile_ast_to_bytecode, egglog_optimize_program,
    eval_hidden_vm_tests, parse_dsl_program, verify_bytecode_on_checks,
};
#[cfg(feature = "cuda")]
use crate::egglog_skills::assert_no_host_local_leaks;
use crate::egglog_skills_v2::extract_egglog_equivalent_forms_natural;
#[cfg(feature = "cuda")]
use crate::egglog_skills_v2::format_dsl_body_natural;
use crate::grow_consolidate::{
    RetentionProbe, build_dev_retention_anchors, build_eval_retention_probes,
};
#[cfg(feature = "cuda")]
use crate::hybrid_mix::{
    CapturedTokenSample, DSL_STOP_STRINGS, RoutedLmHeadDeltas, apply_absolute_lm_head_delta,
    apply_router_temperature, capture_probe_logits, capture_token_samples, cholesky_solve_multi,
    cosine_f64, fit_contrastive_router_lofo, orthonormal_subspace_basis, project_orthogonal,
    retention_chat_prompt, rwkv7_teacher_forced_nll_batch, set_expert_slot, truncate_at_stops,
    zero_expert_slot,
};
#[cfg(feature = "cuda")]
use crate::latent_comms::f32_to_bf16_rne;
#[cfg(feature = "cuda")]
use crate::rwkv_walls::Rwkv7GpuSolver;
#[cfg(feature = "cuda")]
use crate::skill_cache::{Qwen3GpuSolver, SkillValue, execute_bytecode};
use crate::skill_cache::{SkillBytecodeProgram, assert_writable_skill_cache_dir};
#[cfg(feature = "cuda")]
use crate::tts_synthesis::build_synthesis_chat_prompt;
use crate::tts_synthesis::parse_prompt_problem;
#[cfg(feature = "cuda")]
use anyhow::Context;
use anyhow::{Result, bail};
use rsi_compiler::sha256_bytes;
#[cfg(feature = "cuda")]
use rsi_compiler::sha256_file;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
#[cfg(feature = "cuda")]
use std::fs;
use std::path::PathBuf;
#[cfg(feature = "cuda")]
use std::process::Command;
#[cfg(feature = "cuda")]
use std::time::Instant;

#[cfg(feature = "cuda")]
use swarm_cuda::max_abs_diff;

pub const STACKED_EGGLOG_RSI_FORMAT: &str = "rwkv-clm-stacked-egglog-rsi/1";
pub const STACKED_EGGLOG_RSI_RESULTS_FILE: &str = "WAVE_R1_STACKED_EGGLOG_RSI_RESULTS.json";
pub const ENVLAB_R1_PUBLIC_SCHEMA: &str = "environment-lab.stacked-egglog-rsi-public-tasks.v1";
pub const ENVLAB_R1_SUBMISSION_SCHEMA: &str = "environment-lab.stacked-egglog-rsi-submission.v1";

pub const DEFAULT_R1_ROOT: &str = "runs/wave-r1/20261128-stacked-egglog-rsi";
pub const DEFAULT_R1_SEED: u64 = 20_261_129_101;
pub const DEFAULT_R1_MAX_CANDIDATES: usize = 2;
pub const DEFAULT_R1_DEV_MAX_CANDIDATES: usize = 3;
pub const DEFAULT_R1_MAX_NEW_TOKENS: usize = 128;
pub const DEFAULT_R1_QWEN3_MAX_NEW_TOKENS: usize = 256;
pub const DEFAULT_R1_EXPERT_HIDDEN_DIM: usize = 256;
pub const DEFAULT_R1_WALL_CAP_SECS: f64 = 1_450.0;
pub const DEFAULT_R1_ATTEMPT_ID: &str = "wave-r1-stacked-egglog-rsi-v1";

pub const ARM_R1_GEN0_FROZEN_24L: &str = "arm_r1_gen0_frozen_24l";
pub const ARM_R1_GEN1_EGGLOG_M3_E1: &str = "arm_r1_gen1_egglog_m3_e1";
pub const ARM_R1_GEN2_STACKED_EGGLOG_M3_E2: &str = "arm_r1_gen2_stacked_egglog_m3_e2";
pub const ARM_R1_GEN2_1FORM_ABLATION: &str = "arm_r1_gen2_1form_ablation";
pub const ARM_R1_GEN2_QUAD_HYBRID_QWEN3: &str = "arm_r1_gen2_quad_hybrid_qwen3";

/// Prior E2/E3/Y6/Y7 family names to prove programmatic 0% overlap with Wave R1 DEV suites.
const PRIOR_E2_E3_Y7_FAMILIES: [&str; 24] = [
    "dev_overtime_wage",
    "dev_parcel_crates",
    "dev_tiered_rebate",
    "dev_pallet_shipping",
    "dev_server_quota",
    "dev_thermostat_clamp",
    "eval_cloud_burst_invoice",
    "eval_cargo_vessel_tariff",
    "eval_grid_battery_dispatch",
    "dev_a_drone_altitude_loop",
    "dev_a_oven_temp_cycle_loop",
    "dev_a_savings_drip_loop",
    "dev_b_parking_tier_branch",
    "dev_b_freight_zone_branch",
    "dev_b_commission_tier_branch",
    "dev_c_sliding_window_avg_span",
    "dev_c_two_slot_buffer_shift",
    "dev_c_windowed_pair_flux",
    "eval_a_reactor_coolant_loop",
    "eval_a_silo_grain_batch_loop",
    "eval_a_credit_line_loop",
    "eval_b_grid_tariff_branch",
    "eval_b_customs_duty_branch",
    "eval_b_cloud_sla_tier_branch",
];

// ---------------------------------------------------------------------------
// Configuration & Default-Off Contract
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StackedEgglogRsiConfig {
    pub enabled: bool,
    pub run_root: PathBuf,
    pub envlab_bin: Option<PathBuf>,
    pub population_dir: Option<PathBuf>,
    pub sealed_dir: Option<PathBuf>,
    pub lockbox_ledger: Option<PathBuf>,
    pub rwkv7_dir: Option<PathBuf>,
    pub qwen3_dir: Option<PathBuf>,
    pub max_rwkv7_layers: Option<usize>,
    pub max_qwen3_layers: Option<usize>,
    pub require_cuda: bool,
    pub attempt_id: String,
    pub seed: u64,
    pub max_candidates: usize,
    pub dev_max_candidates: usize,
    pub max_new_tokens: usize,
    pub qwen3_max_new_tokens: usize,
    pub expert_hidden_dim: usize,
}

impl Default for StackedEgglogRsiConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            run_root: PathBuf::from(DEFAULT_R1_ROOT),
            envlab_bin: None,
            population_dir: None,
            sealed_dir: None,
            lockbox_ledger: None,
            rwkv7_dir: None,
            qwen3_dir: None,
            max_rwkv7_layers: None,
            max_qwen3_layers: None,
            require_cuda: true,
            attempt_id: DEFAULT_R1_ATTEMPT_ID.into(),
            seed: DEFAULT_R1_SEED,
            max_candidates: DEFAULT_R1_MAX_CANDIDATES,
            dev_max_candidates: DEFAULT_R1_DEV_MAX_CANDIDATES,
            max_new_tokens: DEFAULT_R1_MAX_NEW_TOKENS,
            qwen3_max_new_tokens: DEFAULT_R1_QWEN3_MAX_NEW_TOKENS,
            expert_hidden_dim: DEFAULT_R1_EXPERT_HIDDEN_DIM,
        }
    }
}

pub fn disabled_report_r1() -> Value {
    sort_json_value(&json!({
        "format": STACKED_EGGLOG_RSI_FORMAT,
        "status": "disabled_default_off",
        "enabled": false,
        "regime": "sleep_consolidation",
        "alpha_spent": 0.0,
        "teacher_calls": 0,
        "optimizer_updates": 0,
        "ground_truth_peeking": false,
        "cross_arm_memoization": false,
        "message": "Wave R1 stacked-egglog-rsi is strictly default-off; pass --enable-experiment to execute."
    }))
}

// ---------------------------------------------------------------------------
// Strictly Stripped Blind Lockbox Public Task Parser
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct BlindR1Task {
    pub task_id: String,
    pub cohort_index: usize,
    pub episode_index: usize,
    pub prompt: String,
}

pub fn verify_stripped_r1_public_tasks(doc: &Value) -> Result<Vec<BlindR1Task>> {
    let obj = doc
        .as_object()
        .ok_or_else(|| anyhow::anyhow!("public_tasks must be a JSON object"))?;
    if obj.get("schema_version").and_then(Value::as_str) != Some(ENVLAB_R1_PUBLIC_SCHEMA) {
        bail!("unexpected public_tasks schema_version (expected {ENVLAB_R1_PUBLIC_SCHEMA})");
    }
    for forbidden in ["sealed_contracts", "contracts", "expected_answer", "hidden_vm_tests"] {
        if obj.contains_key(forbidden) {
            bail!("leakage firewall: forbidden top-level key `{forbidden}` in public_tasks");
        }
    }
    let tasks = obj
        .get("tasks")
        .and_then(Value::as_array)
        .ok_or_else(|| anyhow::anyhow!("public_tasks missing `tasks` array"))?;
    if tasks.len() != 48 {
        bail!("expected 48 blind lockbox tasks, got {}", tasks.len());
    }
    let mut seen = BTreeSet::new();
    let mut out = Vec::with_capacity(tasks.len());
    for (idx, t) in tasks.iter().enumerate() {
        let tobj = t
            .as_object()
            .ok_or_else(|| anyhow::anyhow!("tasks[{idx}] not an object"))?;
        for forbidden in [
            "expected_answer",
            "family",
            "tier",
            "hidden_vm_tests",
            "reference_dsl",
            "param_names",
            "target_args",
        ] {
            if tobj.contains_key(forbidden) {
                bail!("leakage firewall: tasks[{idx}] leaks sealed key `{forbidden}`");
            }
        }
        let exp = tobj
            .get("expected")
            .and_then(Value::as_object)
            .ok_or_else(|| anyhow::anyhow!("tasks[{idx}] missing `expected: {{}}`"))?;
        if !exp.is_empty() {
            bail!("leakage firewall: tasks[{idx}] has non-empty `expected`");
        }
        let task_id = tobj
            .get("task_id")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow::anyhow!("tasks[{idx}] missing task_id"))?
            .to_string();
        if !seen.insert(task_id.clone()) {
            bail!("duplicate task_id `{task_id}`");
        }
        let prompt = tobj
            .get("prompt")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow::anyhow!("tasks[{idx}] missing prompt"))?
            .to_string();
        if parse_prompt_problem(&prompt).is_none() {
            bail!("tasks[{idx}] (`{task_id}`) prompt failed parse_prompt_problem");
        }
        let cohort_index = tobj
            .get("cohort_index")
            .and_then(Value::as_u64)
            .unwrap_or(0) as usize;
        let episode_index = tobj
            .get("episode_index")
            .and_then(Value::as_u64)
            .unwrap_or(idx as u64) as usize;
        out.push(BlindR1Task {
            task_id,
            cohort_index,
            episode_index,
            prompt,
        });
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Brand-New Wave R1 DEV Suites (Tier-1 = 12 tasks, Tier-2 = 12 tasks)
// 0% overlap with E2/E3/Y7 DEV suites AND 0% overlap with blind lockbox!
// ---------------------------------------------------------------------------

fn eval_r1_dev1_shift_payroll(
    hrs_w: i64,
    std_lim: i64,
    base_r: i64,
    ot_r: i64,
    bonus_flat: i64,
) -> i64 {
    let reg = hrs_w.min(std_lim) * base_r;
    let ot = (hrs_w - std_lim).max(0) * ot_r;
    reg + ot + bonus_flat
}

fn eval_r1_dev1_hopper_sacks(
    grain_lb: i64,
    sack_cap: i64,
    lb_px: i64,
    sack_px: i64,
    levy_pct: i64,
) -> i64 {
    let sacks = (grain_lb + sack_cap - 1) / sack_cap;
    let sub = grain_lb * lb_px + sacks * sack_px;
    sub + (sub * levy_pct) / 100
}

fn eval_r1_dev1_tiered_dividend(
    net_rev: i64,
    split_pt: i64,
    low_bps: i64,
    high_bps: i64,
    min_div: i64,
    max_div: i64,
) -> i64 {
    let lo = (net_rev.min(split_pt) * low_bps) / 100;
    let hi = ((net_rev - split_pt).max(0) * high_bps) / 100;
    (lo + hi).max(min_div).min(max_div)
}

fn eval_r1_dev1_freight_rebate(
    tons: i64,
    cut_tons: i64,
    rate_std: i64,
    rate_over: i64,
    disc_pct: i64,
) -> i64 {
    let base_c = tons.min(cut_tons) * rate_std;
    let over_c = (tons - cut_tons).max(0) * rate_over;
    let sub = base_c + over_c;
    sub - (sub * disc_pct) / 100
}

pub fn build_r1_dev_tier1_suite(seed: u64) -> Vec<EgglogTask> {
    let mut rng = SplitMix64::new(seed ^ 0xA101_0001_2026_1129);
    let mut tasks = Vec::with_capacity(12);

    for idx in 0..3usize {
        let split = if idx < 2 { "dev_train" } else { "dev_val" };

        // 1. r1_dev1_shift_payroll
        let std_lim = rng.range_i64(34, 46);
        let hrs_w = std_lim + rng.range_i64(5, 22);
        let base_r = rng.range_i64(20, 44);
        let ot_r = base_r + rng.range_i64(10, 28);
        let bonus_flat = rng.range_i64(90, 420);
        let exp = eval_r1_dev1_shift_payroll(hrs_w, std_lim, base_r, ot_r, bonus_flat);
        let c1 = (48, 40, 20, 32, 100);
        let c1o = eval_r1_dev1_shift_payroll(c1.0, c1.1, c1.2, c1.3, c1.4);
        let c2 = (32, 40, 25, 40, 60);
        let c2o = eval_r1_dev1_shift_payroll(c2.0, c2.1, c2.2, c2.3, c2.4);
        tasks.push(EgglogTask {
            task_id: format!("r1_dev1_shift_payroll_{idx:02}"),
            split: split.into(),
            family: "r1_dev1_shift_payroll".into(),
            prompt: format!(
                "Compute shift payroll with overtime pay and flat bonus (exact integer).\n\
                 Given integer inputs: hrs_w, std_lim, base_r, ot_r, bonus_flat.\n\
                 Rule: Compute reg = min(hrs_w, std_lim) * base_r and ot = (if hrs_w > std_lim {{ hrs_w - std_lim }} else {{ 0 }}) * ot_r. Return reg + ot + bonus_flat.\n\
                 Public check 1: hrs_w = {}, std_lim = {}, base_r = {}, ot_r = {}, bonus_flat = {} => {c1o}\n\
                 Public check 2: hrs_w = {}, std_lim = {}, base_r = {}, ot_r = {}, bonus_flat = {} => {c2o}\n\
                 Target query: hrs_w = {hrs_w}, std_lim = {std_lim}, base_r = {base_r}, ot_r = {ot_r}, bonus_flat = {bonus_flat}.\n\
                 Return the exact integer answer for the target query.",
                c1.0, c1.1, c1.2, c1.3, c1.4, c2.0, c2.1, c2.2, c2.3, c2.4
            ),
            expected_answer: exp,
            hidden_vm_tests: vec![
                (vec![20, 40, 18, 30, 80], eval_r1_dev1_shift_payroll(20, 40, 18, 30, 80)),
                (vec![40, 40, 24, 36, 120], eval_r1_dev1_shift_payroll(40, 40, 24, 36, 120)),
                (vec![62, 40, 22, 34, 70], eval_r1_dev1_shift_payroll(62, 40, 22, 34, 70)),
                (vec![15, 35, 28, 48, 0], eval_r1_dev1_shift_payroll(15, 35, 28, 48, 0)),
                (vec![hrs_w, std_lim, base_r, ot_r, bonus_flat], exp),
            ],
            reference_dsl: "reg = min(hrs_w, std_lim) * base_r\n    ot = (if hrs_w > std_lim { hrs_w - std_lim } else { 0 }) * ot_r\n    return reg + ot + bonus_flat\n}".into(),
        });

        // 2. r1_dev1_hopper_sacks
        let sack_cap = rng.range_i64(12, 28);
        let grain_lb = rng.range_i64(155, 840);
        let lb_px = rng.range_i64(4, 15);
        let sack_px = rng.range_i64(28, 88);
        let levy_pct = rng.range_i64(6, 18);
        let exp = eval_r1_dev1_hopper_sacks(grain_lb, sack_cap, lb_px, sack_px, levy_pct);
        let c1 = (27, 10, 3, 20, 10);
        let c1o = eval_r1_dev1_hopper_sacks(c1.0, c1.1, c1.2, c1.3, c1.4);
        let c2 = (20, 10, 4, 15, 15);
        let c2o = eval_r1_dev1_hopper_sacks(c2.0, c2.1, c2.2, c2.3, c2.4);
        tasks.push(EgglogTask {
            task_id: format!("r1_dev1_hopper_sacks_{idx:02}"),
            split: split.into(),
            family: "r1_dev1_hopper_sacks".into(),
            prompt: format!(
                "Compute grain hopper sack packing invoice with levy (exact integer).\n\
                 Given integer inputs: grain_lb, sack_cap, lb_px, sack_px, levy_pct.\n\
                 Rule: Compute sacks = (grain_lb + sack_cap - 1) / sack_cap (ceiling integer division). Compute sub = grain_lb * lb_px + sacks * sack_px. Return sub + (sub * levy_pct) / 100.\n\
                 Public check 1: grain_lb = {}, sack_cap = {}, lb_px = {}, sack_px = {}, levy_pct = {} => {c1o}\n\
                 Public check 2: grain_lb = {}, sack_cap = {}, lb_px = {}, sack_px = {}, levy_pct = {} => {c2o}\n\
                 Target query: grain_lb = {grain_lb}, sack_cap = {sack_cap}, lb_px = {lb_px}, sack_px = {sack_px}, levy_pct = {levy_pct}.\n\
                 Return the exact integer answer for the target query.",
                c1.0, c1.1, c1.2, c1.3, c1.4, c2.0, c2.1, c2.2, c2.3, c2.4
            ),
            expected_answer: exp,
            hidden_vm_tests: vec![
                (vec![19, 6, 4, 15, 12], eval_r1_dev1_hopper_sacks(19, 6, 4, 15, 12)),
                (vec![24, 6, 5, 12, 8], eval_r1_dev1_hopper_sacks(24, 6, 5, 12, 8)),
                (vec![51, 12, 7, 25, 16], eval_r1_dev1_hopper_sacks(51, 12, 7, 25, 16)),
                (vec![1, 8, 9, 20, 11], eval_r1_dev1_hopper_sacks(1, 8, 9, 20, 11)),
                (vec![grain_lb, sack_cap, lb_px, sack_px, levy_pct], exp),
            ],
            reference_dsl: "sacks = (grain_lb + sack_cap - 1) / sack_cap\n    sub = grain_lb * lb_px + sacks * sack_px\n    return sub + (sub * levy_pct) / 100\n}".into(),
        });

        // 3. r1_dev1_tiered_dividend (teaches `min(max(..., min_div), max_div)` <-> `clamp` in Tier-1!)
        let split_pt = rng.range_i64(800, 2_800);
        let net_rev = split_pt + rng.range_i64(450, 3_600);
        let low_bps = rng.range_i64(4, 9);
        let high_bps = low_bps + rng.range_i64(6, 12);
        let min_div = rng.range_i64(80, 220);
        let max_div = rng.range_i64(450, 1_100);
        let exp =
            eval_r1_dev1_tiered_dividend(net_rev, split_pt, low_bps, high_bps, min_div, max_div);
        let c1 = (600, 200, 5, 10, 40, 200);
        let c1o = eval_r1_dev1_tiered_dividend(c1.0, c1.1, c1.2, c1.3, c1.4, c1.5);
        let c2 = (100, 200, 5, 15, 40, 200);
        let c2o = eval_r1_dev1_tiered_dividend(c2.0, c2.1, c2.2, c2.3, c2.4, c2.5);
        tasks.push(EgglogTask {
            task_id: format!("r1_dev1_tiered_dividend_{idx:02}"),
            split: split.into(),
            family: "r1_dev1_tiered_dividend".into(),
            prompt: format!(
                "Compute bounded two-tier shareholder dividend payout (exact integer).\n\
                 Given integer inputs: net_rev, split_pt, low_bps, high_bps, min_div, max_div.\n\
                 Rule: Compute lo = (min(net_rev, split_pt) * low_bps) / 100 and hi = (max(0, net_rev - split_pt) * high_bps) / 100. Return min(max(lo + hi, min_div), max_div).\n\
                 Public check 1: net_rev = {}, split_pt = {}, low_bps = {}, high_bps = {}, min_div = {}, max_div = {} => {c1o}\n\
                 Public check 2: net_rev = {}, split_pt = {}, low_bps = {}, high_bps = {}, min_div = {}, max_div = {} => {c2o}\n\
                 Target query: net_rev = {net_rev}, split_pt = {split_pt}, low_bps = {low_bps}, high_bps = {high_bps}, min_div = {min_div}, max_div = {max_div}.\n\
                 Return the exact integer answer for the target query.",
                c1.0, c1.1, c1.2, c1.3, c1.4, c1.5, c2.0, c2.1, c2.2, c2.3, c2.4, c2.5
            ),
            expected_answer: exp,
            hidden_vm_tests: vec![
                (vec![120, 300, 5, 15, 50, 250], eval_r1_dev1_tiered_dividend(120, 300, 5, 15, 50, 250)),
                (vec![300, 300, 7, 13, 50, 250], eval_r1_dev1_tiered_dividend(300, 300, 7, 13, 50, 250)),
                (vec![950, 400, 4, 14, 50, 80], eval_r1_dev1_tiered_dividend(950, 400, 4, 14, 50, 80)),
                (vec![913, 250, 3, 11, 20, 500], eval_r1_dev1_tiered_dividend(913, 250, 3, 11, 20, 500)),
                (vec![net_rev, split_pt, low_bps, high_bps, min_div, max_div], exp),
            ],
            reference_dsl: "lo = (min(net_rev, split_pt) * low_bps) / 100\n    hi = (max(0, net_rev - split_pt) * high_bps) / 100\n    return min(max(lo + hi, min_div), max_div)\n}".into(),
        });

        // 4. r1_dev1_freight_rebate
        let cut_tons = rng.range_i64(110, 320);
        let tons = cut_tons + rng.range_i64(55, 310);
        let rate_std = rng.range_i64(10, 28);
        let rate_over = rate_std + rng.range_i64(9, 24);
        let disc_pct = rng.range_i64(7, 20);
        let exp = eval_r1_dev1_freight_rebate(tons, cut_tons, rate_std, rate_over, disc_pct);
        let c1 = (85, 50, 10, 20, 15);
        let c1o = eval_r1_dev1_freight_rebate(c1.0, c1.1, c1.2, c1.3, c1.4);
        let c2 = (35, 50, 12, 24, 10);
        let c2o = eval_r1_dev1_freight_rebate(c2.0, c2.1, c2.2, c2.3, c2.4);
        tasks.push(EgglogTask {
            task_id: format!("r1_dev1_freight_rebate_{idx:02}"),
            split: split.into(),
            family: "r1_dev1_freight_rebate".into(),
            prompt: format!(
                "Compute bulk freight charge with overage rate and discount (exact integer).\n\
                 Given integer inputs: tons, cut_tons, rate_std, rate_over, disc_pct.\n\
                 Rule: Compute base_c = min(tons, cut_tons) * rate_std and over_c = (if tons > cut_tons {{ tons - cut_tons }} else {{ 0 }}) * rate_over. Let sub = base_c + over_c, and return sub - (sub * disc_pct) / 100.\n\
                 Public check 1: tons = {}, cut_tons = {}, rate_std = {}, rate_over = {}, disc_pct = {} => {c1o}\n\
                 Public check 2: tons = {}, cut_tons = {}, rate_std = {}, rate_over = {}, disc_pct = {} => {c2o}\n\
                 Target query: tons = {tons}, cut_tons = {cut_tons}, rate_std = {rate_std}, rate_over = {rate_over}, disc_pct = {disc_pct}.\n\
                 Return the exact integer answer for the target query.",
                c1.0, c1.1, c1.2, c1.3, c1.4, c2.0, c2.1, c2.2, c2.3, c2.4
            ),
            expected_answer: exp,
            hidden_vm_tests: vec![
                (vec![25, 60, 13, 27, 11], eval_r1_dev1_freight_rebate(25, 60, 13, 27, 11)),
                (vec![60, 60, 13, 27, 17], eval_r1_dev1_freight_rebate(60, 60, 13, 27, 17)),
                (vec![97, 50, 11, 23, 13], eval_r1_dev1_freight_rebate(97, 50, 11, 23, 13)),
                (vec![143, 80, 9, 19, 7], eval_r1_dev1_freight_rebate(143, 80, 9, 19, 7)),
                (vec![tons, cut_tons, rate_std, rate_over, disc_pct], exp),
            ],
            reference_dsl: "base_c = min(tons, cut_tons) * rate_std\n    over_c = (if tons > cut_tons { tons - cut_tons } else { 0 }) * rate_over\n    sub = base_c + over_c\n    return sub - (sub * disc_pct) / 100\n}".into(),
        });
    }

    tasks
}

fn eval_r1_dev2_kiln_cycle_surcharge(
    init_t: i64,
    cool_d: i64,
    heat_u: i64,
    lo_t: i64,
    hi_t: i64,
    cycles: i64,
    levy_pct: i64,
) -> i64 {
    let mut cur = init_t;
    for _ in 0..cycles {
        cur = (cur - cool_d + heat_u).max(lo_t).min(hi_t);
    }
    cur + (cur * levy_pct) / 100
}

fn eval_r1_dev2_basin_decay_loop(
    water: i64,
    evap_div: i64,
    rain_in: i64,
    lo_w: i64,
    hi_w: i64,
    days: i64,
    unit_px: i64,
) -> i64 {
    let mut cur = water;
    for _ in 0..days {
        cur = (cur - cur / evap_div + rain_in).max(lo_w).min(hi_w);
    }
    cur * unit_px
}

fn eval_r1_dev2_turbine_loop_discount(
    rpm: i64,
    drag_div: i64,
    boost_r: i64,
    min_rpm: i64,
    max_rpm: i64,
    ticks: i64,
    disc_pct: i64,
) -> i64 {
    let mut cur = rpm;
    for _ in 0..ticks {
        cur = (cur - cur / drag_div + boost_r).max(min_rpm).min(max_rpm);
    }
    cur - (cur * disc_pct) / 100
}

fn eval_r1_dev2_battery_cycle_tariff(
    soc: i64,
    drain_u: i64,
    charge_u: i64,
    lo_soc: i64,
    hi_soc: i64,
    rounds: i64,
    fee_unit: i64,
) -> i64 {
    let mut cur = soc;
    for _ in 0..rounds {
        cur = (cur - drain_u + charge_u).max(lo_soc).min(hi_soc);
    }
    (cur - lo_soc).max(0) * fee_unit
}

pub fn build_r1_dev_tier2_suite(seed: u64) -> Vec<EgglogTask> {
    let mut rng = SplitMix64::new(seed ^ 0xA102_0002_2026_1129);
    let mut tasks = Vec::with_capacity(12);

    for idx in 0..3usize {
        let split = if idx < 2 { "dev_train" } else { "dev_val" };

        // 1. r1_dev2_kiln_cycle_surcharge
        let lo_t = rng.range_i64(130, 240);
        let hi_t = lo_t + rng.range_i64(180, 350);
        let init_t = rng.range_i64(lo_t, hi_t);
        let cool_d = rng.range_i64(20, 75);
        let heat_u = rng.range_i64(18, 85);
        let cycles = rng.range_i64(4, 10);
        let levy_pct = rng.range_i64(6, 22);
        let exp =
            eval_r1_dev2_kiln_cycle_surcharge(init_t, cool_d, heat_u, lo_t, hi_t, cycles, levy_pct);
        let c1 = (110, 30, 12, 50, 160, 4, 10);
        let c1o = eval_r1_dev2_kiln_cycle_surcharge(c1.0, c1.1, c1.2, c1.3, c1.4, c1.5, c1.6);
        let c2 = (120, 10, 45, 60, 170, 3, 15);
        let c2o = eval_r1_dev2_kiln_cycle_surcharge(c2.0, c2.1, c2.2, c2.3, c2.4, c2.5, c2.6);
        tasks.push(EgglogTask {
            task_id: format!("r1_dev2_kiln_cycle_surcharge_{idx:02}"),
            split: split.into(),
            family: "r1_dev2_kiln_cycle_surcharge".into(),
            prompt: format!(
                "Simulate bounded kiln chamber temperature cycles with post-cycle surcharge (exact integer).\n\
                 Given integer inputs: init_t, cool_d, heat_u, lo_t, hi_t, cycles, levy_pct.\n\
                 Rule: Start cur = init_t. Repeat cycles times: update cur = min(max(cur - cool_d + heat_u, lo_t), hi_t). After the loop, return cur + (cur * levy_pct) / 100.\n\
                 Public check 1: init_t = {}, cool_d = {}, heat_u = {}, lo_t = {}, hi_t = {}, cycles = {}, levy_pct = {} => {c1o}\n\
                 Public check 2: init_t = {}, cool_d = {}, heat_u = {}, lo_t = {}, hi_t = {}, cycles = {}, levy_pct = {} => {c2o}\n\
                 Target query: init_t = {init_t}, cool_d = {cool_d}, heat_u = {heat_u}, lo_t = {lo_t}, hi_t = {hi_t}, cycles = {cycles}, levy_pct = {levy_pct}.\n\
                 Return the exact integer answer for the target query.",
                c1.0, c1.1, c1.2, c1.3, c1.4, c1.5, c1.6, c2.0, c2.1, c2.2, c2.3, c2.4, c2.5, c2.6
            ),
            expected_answer: exp,
            hidden_vm_tests: vec![
                (vec![90, 50, 10, 40, 140, 5, 12], eval_r1_dev2_kiln_cycle_surcharge(90, 50, 10, 40, 140, 5, 12)),
                (vec![110, 10, 60, 40, 150, 4, 18], eval_r1_dev2_kiln_cycle_surcharge(110, 10, 60, 40, 150, 4, 18)),
                (vec![100, 20, 25, 50, 130, 6, 9], eval_r1_dev2_kiln_cycle_surcharge(100, 20, 25, 50, 130, 6, 9)),
                (vec![80, 15, 15, 50, 110, 3, 20], eval_r1_dev2_kiln_cycle_surcharge(80, 15, 15, 50, 110, 3, 20)),
                (vec![init_t, cool_d, heat_u, lo_t, hi_t, cycles, levy_pct], exp),
            ],
            reference_dsl: "cur = init_t\n    for i in 0..cycles {\n        cur = min(max(cur - cool_d + heat_u, lo_t), hi_t)\n    }\n    return cur + (cur * levy_pct) / 100\n}".into(),
        });

        // 2. r1_dev2_basin_decay_loop
        let lo_w = rng.range_i64(100, 220);
        let hi_w = lo_w + rng.range_i64(200, 400);
        let water = rng.range_i64(lo_w, hi_w);
        let evap_div = rng.range_i64(4, 10);
        let rain_in = rng.range_i64(30, 105);
        let days = rng.range_i64(4, 9);
        let unit_px = rng.range_i64(3, 14);
        let exp =
            eval_r1_dev2_basin_decay_loop(water, evap_div, rain_in, lo_w, hi_w, days, unit_px);
        let c1 = (200, 5, 30, 80, 300, 4, 3);
        let c1o = eval_r1_dev2_basin_decay_loop(c1.0, c1.1, c1.2, c1.3, c1.4, c1.5, c1.6);
        let c2 = (120, 4, 80, 90, 250, 3, 5);
        let c2o = eval_r1_dev2_basin_decay_loop(c2.0, c2.1, c2.2, c2.3, c2.4, c2.5, c2.6);
        tasks.push(EgglogTask {
            task_id: format!("r1_dev2_basin_decay_loop_{idx:02}"),
            split: split.into(),
            family: "r1_dev2_basin_decay_loop".into(),
            prompt: format!(
                "Simulate bounded water basin evaporation loop with final unit value (exact integer).\n\
                 Given integer inputs: water, evap_div, rain_in, lo_w, hi_w, days, unit_px.\n\
                 Rule: Start cur = water. Repeat days times: update cur = min(max(cur - cur / evap_div + rain_in, lo_w), hi_w). After the loop, return cur * unit_px.\n\
                 Public check 1: water = {}, evap_div = {}, rain_in = {}, lo_w = {}, hi_w = {}, days = {}, unit_px = {} => {c1o}\n\
                 Public check 2: water = {}, evap_div = {}, rain_in = {}, lo_w = {}, hi_w = {}, days = {}, unit_px = {} => {c2o}\n\
                 Target query: water = {water}, evap_div = {evap_div}, rain_in = {rain_in}, lo_w = {lo_w}, hi_w = {hi_w}, days = {days}, unit_px = {unit_px}.\n\
                 Return the exact integer answer for the target query.",
                c1.0, c1.1, c1.2, c1.3, c1.4, c1.5, c1.6, c2.0, c2.1, c2.2, c2.3, c2.4, c2.5, c2.6
            ),
            expected_answer: exp,
            hidden_vm_tests: vec![
                (vec![240, 4, 15, 70, 300, 5, 4], eval_r1_dev2_basin_decay_loop(240, 4, 15, 70, 300, 5, 4)),
                (vec![90, 6, 95, 70, 220, 4, 6], eval_r1_dev2_basin_decay_loop(90, 6, 95, 70, 220, 4, 6)),
                (vec![180, 5, 40, 80, 260, 6, 7], eval_r1_dev2_basin_decay_loop(180, 5, 40, 80, 260, 6, 7)),
                (vec![150, 3, 25, 60, 200, 2, 9], eval_r1_dev2_basin_decay_loop(150, 3, 25, 60, 200, 2, 9)),
                (vec![water, evap_div, rain_in, lo_w, hi_w, days, unit_px], exp),
            ],
            reference_dsl: "cur = water\n    for i in 0..days {\n        cur = min(max(cur - cur / evap_div + rain_in, lo_w), hi_w)\n    }\n    return cur * unit_px\n}".into(),
        });

        // 3. r1_dev2_turbine_loop_discount
        let min_rpm = rng.range_i64(120, 250);
        let max_rpm = min_rpm + rng.range_i64(210, 420);
        let rpm = rng.range_i64(min_rpm, max_rpm);
        let drag_div = rng.range_i64(5, 11);
        let boost_r = rng.range_i64(35, 110);
        let ticks = rng.range_i64(4, 10);
        let disc_pct = rng.range_i64(7, 21);
        let exp = eval_r1_dev2_turbine_loop_discount(
            rpm, drag_div, boost_r, min_rpm, max_rpm, ticks, disc_pct,
        );
        let c1 = (240, 6, 40, 100, 320, 4, 10);
        let c1o = eval_r1_dev2_turbine_loop_discount(c1.0, c1.1, c1.2, c1.3, c1.4, c1.5, c1.6);
        let c2 = (140, 5, 70, 100, 280, 3, 20);
        let c2o = eval_r1_dev2_turbine_loop_discount(c2.0, c2.1, c2.2, c2.3, c2.4, c2.5, c2.6);
        tasks.push(EgglogTask {
            task_id: format!("r1_dev2_turbine_loop_discount_{idx:02}"),
            split: split.into(),
            family: "r1_dev2_turbine_loop_discount".into(),
            prompt: format!(
                "Simulate bounded turbine speed decay ticks with post-run discount (exact integer).\n\
                 Given integer inputs: rpm, drag_div, boost_r, min_rpm, max_rpm, ticks, disc_pct.\n\
                 Rule: Start cur = rpm. Repeat ticks times: update cur = min(max(cur - cur / drag_div + boost_r, min_rpm), max_rpm). After the loop, return cur - (cur * disc_pct) / 100.\n\
                 Public check 1: rpm = {}, drag_div = {}, boost_r = {}, min_rpm = {}, max_rpm = {}, ticks = {}, disc_pct = {} => {c1o}\n\
                 Public check 2: rpm = {}, drag_div = {}, boost_r = {}, min_rpm = {}, max_rpm = {}, ticks = {}, disc_pct = {} => {c2o}\n\
                 Target query: rpm = {rpm}, drag_div = {drag_div}, boost_r = {boost_r}, min_rpm = {min_rpm}, max_rpm = {max_rpm}, ticks = {ticks}, disc_pct = {disc_pct}.\n\
                 Return the exact integer answer for the target query.",
                c1.0, c1.1, c1.2, c1.3, c1.4, c1.5, c1.6, c2.0, c2.1, c2.2, c2.3, c2.4, c2.5, c2.6
            ),
            expected_answer: exp,
            hidden_vm_tests: vec![
                (vec![300, 5, 20, 90, 350, 5, 12], eval_r1_dev2_turbine_loop_discount(300, 5, 20, 90, 350, 5, 12)),
                (vec![130, 8, 90, 90, 290, 4, 15], eval_r1_dev2_turbine_loop_discount(130, 8, 90, 90, 290, 4, 15)),
                (vec![200, 6, 45, 100, 310, 6, 9], eval_r1_dev2_turbine_loop_discount(200, 6, 45, 100, 310, 6, 9)),
                (vec![170, 4, 30, 80, 240, 2, 18], eval_r1_dev2_turbine_loop_discount(170, 4, 30, 80, 240, 2, 18)),
                (vec![rpm, drag_div, boost_r, min_rpm, max_rpm, ticks, disc_pct], exp),
            ],
            reference_dsl: "cur = rpm\n    for i in 0..ticks {\n        cur = min(max(cur - cur / drag_div + boost_r, min_rpm), max_rpm)\n    }\n    return cur - (cur * disc_pct) / 100\n}".into(),
        });

        // 4. r1_dev2_battery_cycle_tariff
        let lo_soc = rng.range_i64(90, 190);
        let hi_soc = lo_soc + rng.range_i64(190, 380);
        let soc = rng.range_i64(lo_soc, hi_soc);
        let drain_u = rng.range_i64(22, 72);
        let charge_u = rng.range_i64(24, 88);
        let rounds = rng.range_i64(4, 10);
        let fee_unit = rng.range_i64(4, 16);
        let exp = eval_r1_dev2_battery_cycle_tariff(
            soc, drain_u, charge_u, lo_soc, hi_soc, rounds, fee_unit,
        );
        let c1 = (150, 25, 45, 80, 260, 4, 5);
        let c1o = eval_r1_dev2_battery_cycle_tariff(c1.0, c1.1, c1.2, c1.3, c1.4, c1.5, c1.6);
        let c2 = (100, 40, 10, 80, 260, 3, 5);
        let c2o = eval_r1_dev2_battery_cycle_tariff(c2.0, c2.1, c2.2, c2.3, c2.4, c2.5, c2.6);
        tasks.push(EgglogTask {
            task_id: format!("r1_dev2_battery_cycle_tariff_{idx:02}"),
            split: split.into(),
            family: "r1_dev2_battery_cycle_tariff".into(),
            prompt: format!(
                "Simulate bounded battery charge cycles and bill surplus above floor (exact integer).\n\
                 Given integer inputs: soc, drain_u, charge_u, lo_soc, hi_soc, rounds, fee_unit.\n\
                 Rule: Start cur = soc. Repeat rounds times: update cur = min(max(cur - drain_u + charge_u, lo_soc), hi_soc). After the loop, return (if cur > lo_soc {{ cur - lo_soc }} else {{ 0 }}) * fee_unit.\n\
                 Public check 1: soc = {}, drain_u = {}, charge_u = {}, lo_soc = {}, hi_soc = {}, rounds = {}, fee_unit = {} => {c1o}\n\
                 Public check 2: soc = {}, drain_u = {}, charge_u = {}, lo_soc = {}, hi_soc = {}, rounds = {}, fee_unit = {} => {c2o}\n\
                 Target query: soc = {soc}, drain_u = {drain_u}, charge_u = {charge_u}, lo_soc = {lo_soc}, hi_soc = {hi_soc}, rounds = {rounds}, fee_unit = {fee_unit}.\n\
                 Return the exact integer answer for the target query.",
                c1.0, c1.1, c1.2, c1.3, c1.4, c1.5, c1.6, c2.0, c2.1, c2.2, c2.3, c2.4, c2.5, c2.6
            ),
            expected_answer: exp,
            hidden_vm_tests: vec![
                (vec![160, 50, 15, 70, 240, 5, 4], eval_r1_dev2_battery_cycle_tariff(160, 50, 15, 70, 240, 5, 4)),
                (vec![110, 15, 55, 70, 250, 4, 7], eval_r1_dev2_battery_cycle_tariff(110, 15, 55, 70, 250, 4, 7)),
                (vec![130, 25, 30, 80, 220, 6, 9], eval_r1_dev2_battery_cycle_tariff(130, 25, 30, 80, 220, 6, 9)),
                (vec![90, 20, 20, 90, 200, 3, 6], eval_r1_dev2_battery_cycle_tariff(90, 20, 20, 90, 200, 3, 6)),
                (vec![soc, drain_u, charge_u, lo_soc, hi_soc, rounds, fee_unit], exp),
            ],
            reference_dsl: "cur = soc\n    for i in 0..rounds {\n        cur = min(max(cur - drain_u + charge_u, lo_soc), hi_soc)\n    }\n    return (if cur > lo_soc { cur - lo_soc } else { 0 }) * fee_unit\n}".into(),
        });
    }

    tasks
}

/// Programmatic hygiene gate:
/// - `0%` overlap between R1 DEV Tier-1, R1 DEV Tier-2, prior E2/E3/Y7 suites, and retention probes
/// - `0%` overlap between R1 DEV suites and exported blind lockbox tasks (if provided)
/// - Verifies every DEV reference DSL passes `100%` of public checks & hidden VM tests AND
///   extracts `M = 3` distinct VM-equivalent natural Egglog forms (`0` GPU, `0` teacher calls).
pub fn verify_r1_suite_hygiene(
    dev_t1: &[EgglogTask],
    dev_t2: &[EgglogTask],
    dev_ret: &[RetentionProbe],
    eval_ret: &[RetentionProbe],
    blind_lockbox: Option<&[BlindR1Task]>,
) -> Result<Value> {
    let prior_set: BTreeSet<&str> = PRIOR_E2_E3_Y7_FAMILIES.iter().copied().collect();
    let t1_fams: BTreeSet<&str> = dev_t1.iter().map(|t| t.family.as_str()).collect();
    let t2_fams: BTreeSet<&str> = dev_t2.iter().map(|t| t.family.as_str()).collect();

    if !t1_fams.is_disjoint(&t2_fams) {
        bail!("Tier-1 and Tier-2 DEV families overlap!");
    }
    if !t1_fams.is_disjoint(&prior_set) || !t2_fams.is_disjoint(&prior_set) {
        bail!("Wave R1 DEV families overlap prior E2/E3/Y7 families!");
    }

    let mut all_dev_prompts: BTreeSet<&str> = BTreeSet::new();
    let mut all_dev_sigs: BTreeSet<String> = BTreeSet::new();
    let mut total_m3_forms_verified = 0usize;

    for (idx, task) in dev_t1.iter().chain(dev_t2.iter()).enumerate() {
        if !all_dev_prompts.insert(task.prompt.as_str()) {
            bail!("duplicate DEV prompt on {}", task.task_id);
        }
        let parsed = parse_prompt_problem(&task.prompt)
            .ok_or_else(|| anyhow::anyhow!("DEV prompt failed parse: {}", task.task_id))?;
        let sig = parsed.param_names.join(",");
        all_dev_sigs.insert(sig);

        let full_src = format!(
            "fn solve({}) {{\n    {}",
            parsed.param_names.join(", "),
            task.reference_dsl
        );
        let ast = parse_dsl_program(&full_src)
            .map_err(|e| anyhow::anyhow!("parse DEV ref DSL {}: {e}", task.task_id))?;
        let prog = compile_ast_to_bytecode(
            &ast,
            &parsed.param_names,
            &task.task_id,
            &BTreeMap::new(),
            false,
        )
        .map_err(|e| anyhow::anyhow!("compile DEV ref DSL {}: {e}", task.task_id))?;
        let (ok_chk, err_chk) = verify_bytecode_on_checks(&prog, &parsed.public_checks);
        if !ok_chk {
            bail!("DEV ref DSL {} failed public checks: {err_chk:?}", task.task_id);
        }
        let (hp, ht) = eval_hidden_vm_tests(&prog, &task.hidden_vm_tests);
        if hp != ht {
            bail!("DEV ref DSL {} failed hidden VM tests ({hp}/{ht})", task.task_id);
        }
        let forms = extract_egglog_equivalent_forms_natural(
            &ast,
            &parsed.param_names,
            &parsed.public_checks,
            DEFAULT_R1_SEED ^ (idx as u64).wrapping_mul(0x9E37_79B9),
        )?;
        if forms.len() != 3 {
            bail!("DEV ref DSL {} failed M=3 Egglog extraction", task.task_id);
        }
        total_m3_forms_verified += forms.len();
    }

    let ret_prompts: BTreeSet<&str> = dev_ret
        .iter()
        .chain(eval_ret.iter())
        .map(|r| r.prompt.as_str())
        .collect();
    if !all_dev_prompts.is_disjoint(&ret_prompts) {
        bail!("DEV prompts overlap retention prompts!");
    }

    let mut lockbox_prompt_overlap = 0usize;
    let mut lockbox_sig_overlap = 0usize;
    if let Some(lock_tasks) = blind_lockbox {
        for lt in lock_tasks {
            if all_dev_prompts.contains(lt.prompt.as_str()) {
                lockbox_prompt_overlap += 1;
            }
            if let Some(p) = parse_prompt_problem(&lt.prompt)
                && all_dev_sigs.contains(&p.param_names.join(","))
            {
                lockbox_sig_overlap += 1;
            }
        }
        if lockbox_prompt_overlap > 0 || lockbox_sig_overlap > 0 {
            bail!(
                "DEV/lockbox leakage detected: prompt_overlap={lockbox_prompt_overlap}, sig_overlap={lockbox_sig_overlap}"
            );
        }
    }

    let digest_input: String = dev_t1
        .iter()
        .chain(dev_t2.iter())
        .map(|t| format!("{}:{}\n", t.task_id, sha256_bytes(t.prompt.as_bytes())))
        .collect();

    Ok(json!({
        "all_reference_dsl_verified": true,
        "all_dev_m3_egglog_forms_verified": total_m3_forms_verified,
        "dev_tier1_tasks": dev_t1.len(),
        "dev_tier1_families": t1_fams.into_iter().collect::<Vec<_>>(),
        "dev_tier2_tasks": dev_t2.len(),
        "dev_tier2_families": t2_fams.into_iter().collect::<Vec<_>>(),
        "prior_e2_e3_y7_family_overlap": 0,
        "dev_retention_overlap": 0,
        "dev_lockbox_prompt_overlap": lockbox_prompt_overlap,
        "dev_lockbox_param_signature_overlap": lockbox_sig_overlap,
        "dev_retention_anchors": dev_ret.len(),
        "eval_retention_probes": eval_ret.len(),
        "dev_suite_digest_sha256": sha256_bytes(digest_input.as_bytes()),
    }))
}

// ---------------------------------------------------------------------------
// Live Egglog Bytecode Compression Helper (CPU, `0` GPU)
// ---------------------------------------------------------------------------

pub fn egglog_compress_verified_ast(
    ast: &[DslStmt],
    param_names: &[String],
    public_checks: &[(Vec<i64>, i64)],
    task_id: &str,
) -> (usize, usize, SkillBytecodeProgram) {
    let raw_prog =
        compile_ast_to_bytecode(ast, param_names, task_id, &BTreeMap::new(), false)
            .expect("raw verified AST must compile");
    let raw_instrs = raw_prog.instructions.len();

    let (opt_ast, _) = egglog_optimize_program(ast, param_names, true);
    if let Ok(opt_prog) =
        compile_ast_to_bytecode(&opt_ast, param_names, task_id, &BTreeMap::new(), true)
        && verify_bytecode_on_checks(&opt_prog, public_checks).0
        && opt_prog.instructions.len() <= raw_instrs
    {
        let opt_instrs = opt_prog.instructions.len();
        return (raw_instrs, opt_instrs, opt_prog);
    }
    (raw_instrs, raw_instrs, raw_prog)
}

// ---------------------------------------------------------------------------
// Qwen3-8B Check-Gated Escalation Prompt Builder (Zero GT Peeking!)
// ---------------------------------------------------------------------------

pub fn build_r1_qwen3_dsl_prompt(task_prompt: &str, param_names: &[String]) -> String {
    let sig = param_names.join(", ");
    format!(
        "<|im_start|>user\n\
         Translate the exact integer rule below into a concise Rust-DSL function `fn solve({sig}) {{ ... }}`.\n\
         Allowed constructs: integer variables, `+ - * / %`, `min(a, b)`, `max(a, b)`, `clamp(x, lo, hi)`, \
         `if cond {{ a }} else {{ b }}`, `for i in 0..n {{ ... }}`, and `return expr`.\n\
         Do NOT add type annotations or reassign input parameters to constants. Ensure all public checks pass.\n\n\
         Task:\n{task_prompt}\n\
         Output ONLY the `fn solve({sig}) {{ ... }}` function inside a ```dsl code block.<|im_end|>\n\
         <|im_start|>assistant\n<think>\n\n</think>\n```dsl\nfn solve({sig}) {{\n    "
    )
}

// ---------------------------------------------------------------------------
// Live CUDA Multi-Generation Stacked Egglog RSI Engine (`#[cfg(feature = "cuda")]`)
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda")]
const R1_BATCH_CHUNK: usize = 6; // <= 8 guarantees exact bf16_gemv_nt_f32 parity with B=1!

#[cfg(feature = "cuda")]
const QWEN3_DSL_STOPS: &[&str] = &["```", "<|im_end|>", "\n\nUser:", "\nUser:"];

#[cfg(feature = "cuda")]
fn bf16_to_f32_scalar(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[cfg(feature = "cuda")]
fn softmax_top_k_probs(logits: &[f32], target: u32, top_k: usize) -> (Vec<(u32, f64)>, f64) {
    let mut max_l = f32::NEG_INFINITY;
    for &v in logits {
        if v > max_l {
            max_l = v;
        }
    }
    let mut sum_exp = 0.0_f64;
    for &v in logits {
        sum_exp += ((v - max_l) as f64).exp();
    }
    let inv = 1.0 / sum_exp.max(1e-30);
    let mut indexed: Vec<(u32, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (i as u32, v))
        .collect();
    let k = top_k.min(indexed.len());
    indexed.select_nth_unstable_by(k.saturating_sub(1), |a, b| b.1.total_cmp(&a.1));
    indexed.truncate(k);
    indexed.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut top = Vec::with_capacity(k + 1);
    let mut has_target = false;
    for &(tok, l) in &indexed {
        if tok == target {
            has_target = true;
        }
        top.push((tok, ((l - max_l) as f64).exp() * inv));
    }
    let p_target = if (target as usize) < logits.len() {
        ((logits[target as usize] - max_l) as f64).exp() * inv
    } else {
        0.0
    };
    if !has_target && (target as usize) < logits.len() {
        top.push((target, p_target));
    }
    (top, p_target)
}

#[cfg(feature = "cuda")]
fn layernorm_pullback(x_in: &[f32], gamma: &[f32], eps: f32, grad_y: &[f64]) -> Vec<f64> {
    let c = x_in.len();
    let cf = c as f64;
    let mean = x_in.iter().map(|&v| v as f64).sum::<f64>() / cf;
    let var = x_in
        .iter()
        .map(|&v| {
            let d = v as f64 - mean;
            d * d
        })
        .sum::<f64>()
        / cf;
    let inv_std = 1.0 / (var + eps as f64).sqrt();
    let mut x_hat = vec![0.0_f64; c];
    let mut dy_g = vec![0.0_f64; c];
    let mut sum_dy_g = 0.0_f64;
    let mut sum_dy_g_xh = 0.0_f64;
    for i in 0..c {
        let xh = (x_in[i] as f64 - mean) * inv_std;
        let dg = grad_y[i] * (gamma[i] as f64);
        x_hat[i] = xh;
        dy_g[i] = dg;
        sum_dy_g += dg;
        sum_dy_g_xh += dg * xh;
    }
    let mut dx = vec![0.0_f64; c];
    for i in 0..c {
        dx[i] = (inv_std / cf) * (cf * dy_g[i] - sum_dy_g - x_hat[i] * sum_dy_g_xh);
    }
    dx
}

#[cfg(feature = "cuda")]
fn fit_binary_router_gate(pos: &[Vec<f32>], neg: &[Vec<f32>]) -> (Vec<f64>, f64, f64, f64) {
    let c = pos[0].len();
    let mut mu_p = vec![0.0_f64; c];
    let mut mu_n = vec![0.0_f64; c];
    for v in pos {
        for j in 0..c {
            mu_p[j] += v[j] as f64;
        }
    }
    let inv_p = 1.0 / (pos.len().max(1) as f64);
    for v in &mut mu_p {
        *v *= inv_p;
    }
    for v in neg {
        for j in 0..c {
            mu_n[j] += v[j] as f64;
        }
    }
    let inv_n = 1.0 / (neg.len().max(1) as f64);
    for v in &mut mu_n {
        *v *= inv_n;
    }
    let mut dir = vec![0.0_f64; c];
    let mut nsq = 0.0_f64;
    for j in 0..c {
        let d = mu_p[j] - mu_n[j];
        dir[j] = d;
        nsq += d * d;
    }
    let inv = 1.0 / nsq.sqrt().max(1e-8);
    for d in &mut dir {
        *d *= inv;
    }
    let dot_dir = |v: &[f32]| -> f64 {
        v.iter()
            .zip(dir.iter())
            .map(|(&x, &w)| (x as f64) * w)
            .sum()
    };
    let sp: f64 = pos.iter().map(|v| dot_dir(v)).sum::<f64>() / (pos.len().max(1) as f64);
    let sn: f64 = neg.iter().map(|v| dot_dir(v)).sum::<f64>() / (neg.len().max(1) as f64);
    let mid = 0.5 * (sp + sn);
    let gap = (sp - sn).abs().max(0.25);
    let scale = (6.0 / gap).clamp(1.0, 24.0);
    let w: Vec<f64> = dir.iter().map(|&d| d * scale).collect();
    let b = -mid * scale;
    let sig = |z: f64| 1.0 / (1.0 + (-z).exp());
    let mean_pos = pos
        .iter()
        .map(|v| sig(dot_dir(v) * scale + b))
        .sum::<f64>()
        / (pos.len().max(1) as f64);
    let mean_neg = neg
        .iter()
        .map(|v| sig(dot_dir(v) * scale + b))
        .sum::<f64>()
        / (neg.len().max(1) as f64);
    (w, b, mean_pos, mean_neg)
}

#[cfg(feature = "cuda")]
#[derive(Debug, Clone)]
struct R1PromptLockSpec<'a> {
    expert_layer_idx: usize,
    exp_1_idx: usize,
    exp_2_idx: usize,
    rw_1: &'a [f64],
    rb_1: f64,
    rw_2: &'a [f64],
    rb_2: f64,
    routed_head: Option<&'a RoutedLmHeadDeltas>,
}

#[cfg(feature = "cuda")]
fn compute_locked_gates(norm_top: &[f32], spec: &R1PromptLockSpec<'_>) -> (f32, f32) {
    let z1: f64 = norm_top
        .iter()
        .zip(spec.rw_1.iter())
        .map(|(&x, &w)| (x as f64) * w)
        .sum::<f64>()
        + spec.rb_1;
    let z2: f64 = norm_top
        .iter()
        .zip(spec.rw_2.iter())
        .map(|(&x, &w)| (x as f64) * w)
        .sum::<f64>()
        + spec.rb_2;
    let g1 = (1.0 / (1.0 + (-z1).exp())) as f32;
    let g2 = (1.0 / (1.0 + (-z2).exp())) as f32;
    (g1, g2)
}

#[cfg(feature = "cuda")]
type BatchedGenOut = (Vec<String>, Vec<(f32, f32)>, Vec<f64>);

#[cfg(feature = "cuda")]
type BatchedRetOut = (Vec<bool>, Vec<(f32, f32)>);

#[cfg(feature = "cuda")]
struct ConfiguredE2Routing {
    router_temp: f64,
    s_merge: f64,
    rw1: Vec<f64>,
    rb1: f64,
    rw2: Vec<f64>,
    rb2: f64,
    routed_head: RoutedLmHeadDeltas,
    sweep_log: Value,
}

/// Batched greedy generation for arbitrary chat prompts, supporting either standard `RWKV-7`
/// (`lock_spec = None`, for `Gen-0` & `Gen-1`) OR prompt-locked `E = 2` + `RoutedLmHeadDeltas`
/// (`lock_spec = Some(spec)`, for `Gen-2` & `Gen-2 1-form`!).
#[cfg(feature = "cuda")]
fn generate_chat_prompts_batched(
    solver: &mut Rwkv7GpuSolver,
    chat_prompts: &[String],
    max_new_tokens: usize,
    stops: &[&str],
    lock_spec: Option<&R1PromptLockSpec<'_>>,
) -> Result<BatchedGenOut> {
    if chat_prompts.is_empty() {
        return Ok((Vec::new(), Vec::new(), Vec::new()));
    }
    let c = solver.model().config.hidden_size;
    let encoded: Vec<Vec<u32>> = chat_prompts
        .iter()
        .map(|p| solver.tokenizer().encode(p))
        .collect();

    let mut completions = Vec::with_capacity(chat_prompts.len());
    let mut gates_out = Vec::with_capacity(chat_prompts.len());
    let mut per_item_ms = Vec::with_capacity(chat_prompts.len());

    for chunk in encoded.chunks(R1_BATCH_CHUNK) {
        let t_chunk = Instant::now();
        let b = chunk.len();
        solver.model_mut().clear_all_expert_locked_gates();

        if let Some(spec) = lock_spec {
            let mut bs = solver
                .model()
                .alloc_gpu_batch_state(b)
                .map_err(|e| anyhow::anyhow!("alloc prompt-locked batch ({b}): {e}"))?;
            let mut g1s = Vec::with_capacity(b);
            let mut g2s = Vec::with_capacity(b);
            let mut cur_logits = Vec::with_capacity(b);

            for (slot, ids) in chunk.iter().enumerate() {
                let mut logits = solver
                    .model_mut()
                    .prefill_gpu_state_slot(&mut bs, slot, ids)
                    .map_err(|e| anyhow::anyhow!("prefill slot {slot}: {e}"))?;
                let norm_top = solver
                    .model()
                    .last_pre_expert_norm()
                    .map_err(|e| anyhow::anyhow!("last_pre_expert_norm: {e}"))?;
                let (g1, g2) = compute_locked_gates(&norm_top, spec);
                if let Some(rh) = spec.routed_head {
                    let (_, h_post) = solver
                        .model()
                        .last_step_hidden_snapshot()
                        .map_err(|e| anyhow::anyhow!("prefill h_post: {e}"))?;
                    rh.apply_to_logits(&mut logits, &h_post, g1, g2);
                }
                g1s.push(g1);
                g2s.push(g2);
                cur_logits.push(logits);
            }

            solver
                .model_mut()
                .set_expert_locked_batch_gates(spec.expert_layer_idx, spec.exp_1_idx, Some(&g1s))
                .map_err(|e| anyhow::anyhow!("lock batch gates 1: {e}"))?;
            solver
                .model_mut()
                .set_expert_locked_batch_gates(spec.expert_layer_idx, spec.exp_2_idx, Some(&g2s))
                .map_err(|e| anyhow::anyhow!("lock batch gates 2: {e}"))?;

            let mut generated: Vec<Vec<u32>> = vec![Vec::with_capacity(max_new_tokens); b];
            let mut finished = vec![false; b];
            let mut next_tokens = vec![0u32; b];

            for step in 0..max_new_tokens {
                let mut any_active = false;
                for slot in 0..b {
                    if finished[slot] {
                        next_tokens[slot] = 0;
                        continue;
                    }
                    let best_id = cur_logits[slot]
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.total_cmp(b.1))
                        .map_or(0u32, |(i, _)| i as u32);
                    if best_id == 0 {
                        finished[slot] = true;
                        next_tokens[slot] = 0;
                        continue;
                    }
                    generated[slot].push(best_id);
                    if let Ok(raw) = solver.tokenizer().decode_bytes(&generated[slot]) {
                        let text = String::from_utf8_lossy(&raw);
                        if stops.iter().any(|s| text.contains(s)) {
                            finished[slot] = true;
                            next_tokens[slot] = 0;
                            continue;
                        }
                    }
                    next_tokens[slot] = best_id;
                    any_active = true;
                }
                if !any_active || step + 1 >= max_new_tokens {
                    break;
                }
                cur_logits = solver
                    .model_mut()
                    .forward_last_logits_batch_step(&mut bs, &next_tokens)
                    .map_err(|e| anyhow::anyhow!("locked batch step {step}: {e}"))?;
                if let Some(rh) = spec.routed_head {
                    let h_batch = solver
                        .model()
                        .last_batch_post_norm_hidden(b)
                        .map_err(|e| anyhow::anyhow!("batch post_norm hidden: {e}"))?;
                    for slot in 0..b {
                        if !finished[slot] {
                            let h = &h_batch[slot * c..(slot + 1) * c];
                            rh.apply_to_logits(&mut cur_logits[slot], h, g1s[slot], g2s[slot]);
                        }
                    }
                }
            }
            solver.model_mut().clear_all_expert_locked_gates();
            let avg_ms = t_chunk.elapsed().as_secs_f64() * 1e3 / (b as f64);
            for slot in 0..b {
                let raw = solver
                    .tokenizer()
                    .decode_bytes(&generated[slot])
                    .unwrap_or_default();
                let text = String::from_utf8_lossy(&raw).into_owned();
                completions.push(truncate_at_stops(text, stops));
                gates_out.push((g1s[slot], g2s[slot]));
                per_item_ms.push(avg_ms);
            }
        } else {
            let gen_ids = solver
                .model_mut()
                .generate_greedy_batch(chunk, max_new_tokens, &[0])
                .map_err(|e| anyhow::anyhow!("generate_greedy_batch: {e}"))?;
            let avg_ms = t_chunk.elapsed().as_secs_f64() * 1e3 / (b as f64);
            for ids in gen_ids {
                let raw = solver.tokenizer().decode_bytes(&ids).unwrap_or_default();
                let text = String::from_utf8_lossy(&raw).into_owned();
                completions.push(truncate_at_stops(text, stops));
                gates_out.push((0.0, 0.0));
                per_item_ms.push(avg_ms);
            }
        }
    }

    Ok((completions, gates_out, per_item_ms))
}

#[cfg(feature = "cuda")]
fn teacher_forced_nll_prompt_locked_batch(
    solver: &mut Rwkv7GpuSolver,
    pairs: &[(String, String)],
    spec: &R1PromptLockSpec<'_>,
) -> Result<Vec<(f64, usize)>> {
    if pairs.is_empty() {
        return Ok(Vec::new());
    }
    let c = solver.model().config.hidden_size;
    let encoded: Vec<(Vec<u32>, Vec<u32>)> = pairs
        .iter()
        .map(|(p, t)| (solver.tokenizer().encode(p), solver.tokenizer().encode(t)))
        .collect();
    let mut results = Vec::with_capacity(pairs.len());

    for chunk in encoded.chunks(R1_BATCH_CHUNK) {
        let b = chunk.len();
        solver.model_mut().clear_all_expert_locked_gates();
        let mut bs = solver
            .model()
            .alloc_gpu_batch_state(b)
            .map_err(|e| anyhow::anyhow!("alloc NLL locked batch ({b}): {e}"))?;
        let mut g1s = Vec::with_capacity(b);
        let mut g2s = Vec::with_capacity(b);
        let mut cur_logits = Vec::with_capacity(b);
        let mut nll_sums = vec![0.0_f64; b];
        let mut tok_cnts = vec![0usize; b];
        let mut max_t = 0usize;

        for (slot, (pids, tids)) in chunk.iter().enumerate() {
            max_t = max_t.max(tids.len());
            let mut logits = solver
                .model_mut()
                .prefill_gpu_state_slot(&mut bs, slot, pids)
                .map_err(|e| anyhow::anyhow!("NLL locked prefill slot {slot}: {e}"))?;
            let norm_top = solver
                .model()
                .last_pre_expert_norm()
                .map_err(|e| anyhow::anyhow!("NLL last_pre_expert_norm: {e}"))?;
            let (g1, g2) = compute_locked_gates(&norm_top, spec);
            if let Some(rh) = spec.routed_head {
                let (_, h_post) = solver
                    .model()
                    .last_step_hidden_snapshot()
                    .map_err(|e| anyhow::anyhow!("NLL prefill h_post: {e}"))?;
                rh.apply_to_logits(&mut logits, &h_post, g1, g2);
            }
            g1s.push(g1);
            g2s.push(g2);
            cur_logits.push(logits);
        }

        solver
            .model_mut()
            .set_expert_locked_batch_gates(spec.expert_layer_idx, spec.exp_1_idx, Some(&g1s))
            .map_err(|e| anyhow::anyhow!("NLL lock gates 1: {e}"))?;
        solver
            .model_mut()
            .set_expert_locked_batch_gates(spec.expert_layer_idx, spec.exp_2_idx, Some(&g2s))
            .map_err(|e| anyhow::anyhow!("NLL lock gates 2: {e}"))?;

        for step in 0..max_t {
            let mut next_tokens = vec![0u32; b];
            let mut any_more = false;
            for (slot, (_, tids)) in chunk.iter().enumerate() {
                if step < tids.len() {
                    let target = tids[step] as usize;
                    let logits = &cur_logits[slot];
                    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let lse = max_l as f64
                        + logits
                            .iter()
                            .map(|&v| ((v - max_l) as f64).exp())
                            .sum::<f64>()
                            .ln();
                    let t_l = logits.get(target).copied().unwrap_or(f32::NEG_INFINITY) as f64;
                    nll_sums[slot] += (lse - t_l).max(0.0);
                    tok_cnts[slot] += 1;
                    next_tokens[slot] = tids[step];
                    if step + 1 < tids.len() {
                        any_more = true;
                    }
                }
            }
            if !any_more {
                break;
            }
            cur_logits = solver
                .model_mut()
                .forward_last_logits_batch_step(&mut bs, &next_tokens)
                .map_err(|e| anyhow::anyhow!("NLL locked batch step {step}: {e}"))?;
            if let Some(rh) = spec.routed_head {
                let h_batch = solver
                    .model()
                    .last_batch_post_norm_hidden(b)
                    .map_err(|e| anyhow::anyhow!("NLL batch h_post: {e}"))?;
                for slot in 0..b {
                    if step + 1 < chunk[slot].1.len() {
                        let h = &h_batch[slot * c..(slot + 1) * c];
                        rh.apply_to_logits(&mut cur_logits[slot], h, g1s[slot], g2s[slot]);
                    }
                }
            }
        }
        solver.model_mut().clear_all_expert_locked_gates();
        for slot in 0..b {
            results.push((nll_sums[slot], tok_cnts[slot]));
        }
    }

    Ok(results)
}

#[cfg(feature = "cuda")]
fn parse_retention_int(text: &str) -> Option<i64> {
    let mut best: Option<i64> = None;
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i].is_ascii_digit()
            || (bytes[i] == b'-' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit())
        {
            let start = i;
            if bytes[i] == b'-' {
                i += 1;
            }
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            if let Ok(v) = text[start..i].parse::<i64>() {
                best = Some(v);
            }
        } else {
            i += 1;
        }
    }
    best
}

#[cfg(feature = "cuda")]
fn eval_retention_probes_batched(
    solver: &mut Rwkv7GpuSolver,
    probes: &[RetentionProbe],
    max_new_tokens: usize,
    lock_spec: Option<&R1PromptLockSpec<'_>>,
) -> Result<BatchedRetOut> {
    let prompts: Vec<String> = probes
        .iter()
        .map(|r| retention_chat_prompt(&r.prompt))
        .collect();
    let stops = ["\nUser:", "\n\nUser:", "User:"];
    let (outs, gates, _) = generate_chat_prompts_batched(
        solver,
        &prompts,
        max_new_tokens.min(64),
        &stops,
        lock_spec,
    )?;
    let pass: Vec<bool> = outs
        .iter()
        .zip(probes.iter())
        .map(|(txt, r)| parse_retention_int(txt) == Some(r.expected_answer))
        .collect();
    Ok((pass, gates))
}

#[cfg(feature = "cuda")]
fn eval_dev_val_and_ret_nll_batched(
    solver: &mut Rwkv7GpuSolver,
    dev_val_pairs: &[(String, String)],
    dev_ret: &[RetentionProbe],
    lock_spec: Option<&R1PromptLockSpec<'_>>,
) -> Result<(f64, f64)> {
    let mut all_pairs: Vec<(String, String)> =
        Vec::with_capacity(dev_val_pairs.len() + dev_ret.len());
    all_pairs.extend(dev_val_pairs.iter().cloned());
    for r in dev_ret {
        all_pairs.push((retention_chat_prompt(&r.prompt), r.reference_completion.clone()));
    }
    let nlls = if let Some(spec) = lock_spec {
        teacher_forced_nll_prompt_locked_batch(solver, &all_pairs, spec)?
    } else {
        rwkv7_teacher_forced_nll_batch(solver, &all_pairs)?
    };
    let n_val = dev_val_pairs.len();
    let (vs, vt) = nlls[..n_val]
        .iter()
        .fold((0.0_f64, 0usize), |(s, t), &(ns, nt)| (s + ns, t + nt));
    let (rs, rt) = nlls[n_val..]
        .iter()
        .fold((0.0_f64, 0usize), |(s, t), &(ns, nt)| (s + ns, t + nt));
    let val_nll = if vt > 0 { vs / (vt as f64) } else { 0.0 };
    let ret_nll = if rt > 0 { rs / (rt as f64) } else { 0.0 };
    Ok((val_nll, ret_nll))
}

/// Live batched synthesis with public-check gating ONLY (`0` GT peeking!) across arbitrary prompts.
#[cfg(feature = "cuda")]
#[derive(Debug, Clone)]
struct BatchedSynthItem {
    dsl_source: String,
    verified_ast: Option<Vec<DslStmt>>,
    verified_prog: Option<SkillBytecodeProgram>,
    answer: Option<i64>,
    passed_public_checks: bool,
    llm_calls: usize,
    wall_ms: f64,
    gate_pair: (f32, f32),
}

#[cfg(feature = "cuda")]
fn synthesize_prompts_batched_public_only(
    solver: &mut Rwkv7GpuSolver,
    tasks: &[(String, String)], // (task_id, raw_prompt)
    max_candidates: usize,
    max_new_tokens: usize,
    lock_spec: Option<&R1PromptLockSpec<'_>>,
) -> Result<Vec<BatchedSynthItem>> {
    let n = tasks.len();
    let mut parsed_vec = Vec::with_capacity(n);
    for (tid, p) in tasks {
        let parsed = parse_prompt_problem(p)
            .ok_or_else(|| anyhow::anyhow!("cannot parse prompt for {tid}"))?;
        parsed_vec.push(parsed);
    }

    let mut items: Vec<BatchedSynthItem> = (0..n)
        .map(|_| BatchedSynthItem {
            dsl_source: String::new(),
            verified_ast: None,
            verified_prog: None,
            answer: None,
            passed_public_checks: false,
            llm_calls: 0,
            wall_ms: 0.0,
            gate_pair: (0.0, 0.0),
        })
        .collect();
    let mut last_failure: Vec<Option<(String, String)>> = vec![None; n];

    for attempt in 0..max_candidates.max(1) {
        let active_indices: Vec<usize> = (0..n)
            .filter(|&i| !items[i].passed_public_checks)
            .collect();
        if active_indices.is_empty() {
            break;
        }
        let chat_prompts: Vec<String> = active_indices
            .iter()
            .map(|&i| {
                let repair = if attempt == 0 {
                    None
                } else {
                    last_failure[i]
                        .as_ref()
                        .map(|(prev, err)| (prev.as_str(), err.as_str()))
                };
                build_synthesis_chat_prompt(&tasks[i].1, attempt, repair)
            })
            .collect();

        let (completions, gates, ms_vec) = generate_chat_prompts_batched(
            solver,
            &chat_prompts,
            max_new_tokens,
            DSL_STOP_STRINGS,
            lock_spec,
        )?;

        for (((&idx, comp), gate), ms) in active_indices
            .iter()
            .zip(completions)
            .zip(gates)
            .zip(ms_vec)
        {
            items[idx].llm_calls += 1;
            items[idx].wall_ms += ms;
            if attempt == 0 {
                items[idx].gate_pair = gate;
            }
            let p = &parsed_vec[idx];
            let full_dsl = format!("fn solve({}) {{\n    {comp}", p.param_names.join(", "));
            items[idx].dsl_source = full_dsl.clone();
            match parse_dsl_program(&full_dsl) {
                Ok(ast) => match compile_ast_to_bytecode(
                    &ast,
                    &p.param_names,
                    &tasks[idx].0,
                    &BTreeMap::new(),
                    false,
                ) {
                    Ok(prog) => {
                        let (ok, err) = verify_bytecode_on_checks(&prog, &p.public_checks);
                        if ok {
                            let tvals: Vec<SkillValue> =
                                p.target_args.iter().copied().map(SkillValue::Int).collect();
                            items[idx].answer =
                                execute_bytecode(&prog, &tvals, true).map(|(v, _)| v).ok();
                            items[idx].verified_ast = Some(ast);
                            items[idx].verified_prog = Some(prog);
                            items[idx].passed_public_checks = true;
                        } else {
                            last_failure[idx] =
                                Some((full_dsl, err.unwrap_or_else(|| "check_failed".into())));
                        }
                    }
                    Err(e) => {
                        last_failure[idx] = Some((full_dsl, format!("compile_err:{e}")));
                    }
                },
                Err(e) => {
                    last_failure[idx] = Some((full_dsl, format!("parse_err:{e}")));
                }
            }
        }
    }

    Ok(items)
}

#[cfg(feature = "cuda")]
#[derive(Debug, Clone)]
struct ConsolidatedExpertArtifact {
    router_w: Vec<f64>,
    router_b: f64,
    key_bf16: Vec<u16>,
    val_f64: Vec<f64>,
    lm_head_delta: BTreeMap<u32, Vec<f64>>,
    optimizer_updates: usize,
    diag: Value,
}

/// Fast batched nullspace-orthogonal specialist consolidation (`1` sparse channel-mix expert +
/// `2` sparse `lm_head` Woodbury/Cholesky rounds = `3` updates) strictly on live-verified DEV
/// `(prompt, natural_dsl_body)` pairs (`0` GT peeking, `0` EVAL access).
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn consolidate_egglog_specialist_batched(
    label: &str,
    solver: &mut Rwkv7GpuSolver,
    expert_layer_idx: usize,
    expert_slot: usize,
    other_slot: Option<usize>,
    d_exp: usize,
    base_lm_rows: &mut BTreeMap<u32, Vec<f32>>,
    dev_train_pairs: &[(String, String)],
    dev_val_pairs: &[(String, String)],
    dev_ret: &[RetentionProbe],
    base_ret_samples: &[CapturedTokenSample],
    base_ret_nll: f64,
    base_ret_pass: usize,
    max_new_tokens: usize,
) -> Result<ConsolidatedExpertArtifact> {
    let t0 = Instant::now();
    let c = solver.model().config.hidden_size;
    let eps = solver.model().config.norm_eps;
    let fn_w = solver.model().final_norm_weights().0.to_vec();

    // Start cleanly from birth state for this specialist's independent delta computation
    solver.model_mut().clear_all_expert_locked_gates();
    zero_expert_slot(solver.model_mut(), expert_layer_idx, expert_slot, c, d_exp)?;
    if let Some(os) = other_slot {
        zero_expert_slot(solver.model_mut(), expert_layer_idx, os, c, d_exp)?;
    }
    apply_absolute_lm_head_delta(solver.model_mut(), base_lm_rows, &BTreeMap::new())?;

    let (base_val_nll, _) =
        eval_dev_val_and_ret_nll_batched(solver, dev_val_pairs, dev_ret, None)?;
    let synth_samples = capture_token_samples(solver, dev_train_pairs)?;
    if synth_samples.is_empty() {
        bail!("{label}: zero DEV synthesis token samples captured");
    }

    let pos_norms: Vec<Vec<f32>> = synth_samples.iter().map(|s| s.norm_top.clone()).collect();
    let neg_norms: Vec<Vec<f32>> = base_ret_samples.iter().map(|s| s.norm_top.clone()).collect();
    let (router_w, router_b, mean_gate_pos, mean_gate_neg) =
        fit_binary_router_gate(&pos_norms, &neg_norms);

    // Expert prototype keys sampled from this specialist's OWN verified DEV token states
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

    let compute_phi = |norm_v: &[f32]| -> (f64, Vec<f64>) {
        let dot: f64 = (0..c).map(|j| (norm_v[j] as f64) * router_w[j]).sum();
        let gate = 1.0 / (1.0 + (-(dot + router_b)).exp());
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

    let ret_phis: Vec<Vec<f64>> = base_ret_samples
        .iter()
        .map(|s| compute_phi(&s.norm_top).1)
        .collect();
    let u_ret_phi = orthonormal_subspace_basis(&ret_phis, d_exp, 32);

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

    let mut a_phi = vec![0.0_f64; d_exp * d_exp];
    let mut rhs_cols = vec![vec![0.0_f64; d_exp]; c];
    for (s, (top_probs, _)) in synth_samples.iter().zip(sample_top_probs.iter()) {
        let (gate, phi_raw) = compute_phi(&s.norm_top);
        let phi_orth = project_orthogonal(&phi_raw, &u_ret_phi);
        let mut grad_h = vec![0.0_f64; c];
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
    let v_exp_orth: Vec<Vec<f64>> = v_exp_rows
        .iter()
        .map(|row| project_orthogonal(row, &u_ret_phi))
        .collect();

    // Update 1: Batched alpha sweep on DEV-val + DEV-ret
    let mut optimizer_updates = 0usize;
    let mut alpha_cands: Vec<(f64, f64, f64, Vec<f64>)> = Vec::new();
    for &alpha in &[0.10_f64, 0.35, 0.75, 1.50] {
        let mut cand_val_f64 = vec![0.0_f64; c * d_exp];
        for ch in 0..c {
            for k in 0..d_exp {
                cand_val_f64[ch * d_exp + k] = alpha * v_exp_orth[ch][k];
            }
        }
        set_expert_slot(
            solver.model_mut(),
            expert_layer_idx,
            expert_slot,
            &router_w,
            router_b,
            Some(&key_bf16),
            &cand_val_f64,
        )?;
        let (val_nll, ret_nll) =
            eval_dev_val_and_ret_nll_batched(solver, dev_val_pairs, dev_ret, None)?;
        let ret_delta = ret_nll - base_ret_nll;
        if ret_delta <= 0.05 && val_nll < base_val_nll - 1e-5 {
            alpha_cands.push((val_nll, alpha, ret_delta, cand_val_f64));
        }
    }
    alpha_cands.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut best_alpha = 0.0_f64;
    let mut best_val_nll = base_val_nll;
    let mut winning_val_f64 = vec![0.0_f64; c * d_exp];
    for (val_nll, alpha, _, cand_f64) in alpha_cands {
        set_expert_slot(
            solver.model_mut(),
            expert_layer_idx,
            expert_slot,
            &router_w,
            router_b,
            Some(&key_bf16),
            &cand_f64,
        )?;
        let (ret_pass_vec, _) =
            eval_retention_probes_batched(solver, dev_ret, max_new_tokens, None)?;
        let ret_pass = ret_pass_vec.iter().filter(|&&b| b).count();
        if ret_pass >= base_ret_pass {
            best_alpha = alpha;
            best_val_nll = val_nll;
            winning_val_f64 = cand_f64;
            break;
        }
    }
    set_expert_slot(
        solver.model_mut(),
        expert_layer_idx,
        expert_slot,
        &router_w,
        router_b,
        Some(&key_bf16),
        &winning_val_f64,
    )?;
    if best_alpha > 0.0 {
        optimizer_updates += 1;
    }

    // Updates 2 & 3: Nullspace-orthogonal Woodbury/Cholesky sparse `lm_head` updates (`2` rounds)
    let ret_pairs: Vec<(String, String)> = dev_ret
        .iter()
        .map(|r| (retention_chat_prompt(&r.prompt), r.reference_completion.clone()))
        .collect();
    let mut cum_lm_delta: BTreeMap<u32, Vec<f64>> = BTreeMap::new();
    let mut cur_val_nll = best_val_nll;
    let mut lm_rounds_log = Vec::new();

    for round in 0..2usize {
        let post_synth = capture_token_samples(solver, dev_train_pairs)?;
        let post_ret = capture_token_samples(solver, &ret_pairs)?;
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

        // Ensure birth backup exists in `base_lm_rows` for every active token
        for &tok in &active_toks {
            if let std::collections::btree_map::Entry::Vacant(e) = base_lm_rows.entry(tok) {
                let row = solver
                    .model()
                    .lm_head_row_f32(tok)
                    .map_err(|e| anyhow::anyhow!("backup base lm_head row {tok}: {e}"))?;
                e.insert(row);
            }
        }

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
        let mean_diag =
            (0..n_tok).map(|i| gram[i * n_tok + i]).sum::<f64>() / (n_tok.max(1) as f64);
        let lam_lm = mean_diag.max(1.0) * 1.5 * ((n_tok as f64) / 500.0).max(1.0);
        for i in 0..n_tok {
            gram[i * n_tok + i] += lam_lm;
        }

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
        let x_cols = cholesky_solve_multi(&gram, n_tok, &g_cols)?;
        let mut unit_deltas: Vec<(u32, Vec<f64>)> = Vec::with_capacity(active_toks.len());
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
            unit_deltas.push((tok, project_orthogonal(&row, &u_ret_h)));
        }

        let mut eta_cands: Vec<(f64, f64, f64)> = Vec::new();
        for &eta in &[0.25_f64, 0.60, 1.15, 2.00] {
            let mut trial_map = cum_lm_delta.clone();
            for (tok, d) in &unit_deltas {
                let entry = trial_map.entry(*tok).or_insert_with(|| vec![0.0_f64; c]);
                for j in 0..c {
                    entry[j] += eta * d[j];
                }
            }
            apply_absolute_lm_head_delta(solver.model_mut(), base_lm_rows, &trial_map)?;
            let (val_nll, ret_nll) =
                eval_dev_val_and_ret_nll_batched(solver, dev_val_pairs, dev_ret, None)?;
            let ret_delta = ret_nll - base_ret_nll;
            if ret_delta <= 0.05 && val_nll < cur_val_nll - 1e-5 {
                eta_cands.push((val_nll, eta, ret_delta));
            }
        }
        eta_cands.sort_by(|a, b| a.0.total_cmp(&b.0));

        let mut committed = None;
        for (val_nll, eta, ret_delta) in eta_cands {
            let mut trial_map = cum_lm_delta.clone();
            for (tok, d) in &unit_deltas {
                let entry = trial_map.entry(*tok).or_insert_with(|| vec![0.0_f64; c]);
                for j in 0..c {
                    entry[j] += eta * d[j];
                }
            }
            apply_absolute_lm_head_delta(solver.model_mut(), base_lm_rows, &trial_map)?;
            let (ret_pass_vec, _) =
                eval_retention_probes_batched(solver, dev_ret, max_new_tokens, None)?;
            let ret_pass = ret_pass_vec.iter().filter(|&&b| b).count();
            if ret_pass >= base_ret_pass {
                cum_lm_delta = trial_map;
                committed = Some((val_nll, eta, ret_delta, ret_pass));
                break;
            }
        }
        apply_absolute_lm_head_delta(solver.model_mut(), base_lm_rows, &cum_lm_delta)?;

        if let Some((val_nll, eta, ret_delta, ret_pass)) = committed {
            optimizer_updates += 1;
            cur_val_nll = val_nll;
            lm_rounds_log.push(json!({
                "round": round,
                "active_dev_tokens": active_toks.len(),
                "selected_eta": eta,
                "dev_val_nll": val_nll,
                "dev_ret_nll_delta": ret_delta,
                "dev_ret_pass": ret_pass,
            }));
        } else {
            lm_rounds_log.push(json!({
                "round": round,
                "selected_eta": 0.0,
                "skipped_no_safe_dev_val_gain": true,
            }));
            break;
        }
    }

    let diag = json!({
        "label": label,
        "dev_train_pairs": dev_train_pairs.len(),
        "dev_train_captured_tokens": synth_samples.len(),
        "base_dev_val_nll": base_val_nll,
        "final_dev_val_nll": cur_val_nll,
        "final_dev_val_nll_delta": cur_val_nll - base_val_nll,
        "expert_router_mean_gate_pos": mean_gate_pos,
        "expert_router_mean_gate_neg": mean_gate_neg,
        "expert_selected_alpha": best_alpha,
        "lm_head_active_tokens": cum_lm_delta.len(),
        "lm_head_rounds": lm_rounds_log,
        "optimizer_updates": optimizer_updates,
        "consolidation_wall_sec": t0.elapsed().as_secs_f64(),
    });

    Ok(ConsolidatedExpertArtifact {
        router_w,
        router_b,
        key_bf16,
        val_f64: winning_val_f64,
        lm_head_delta: cum_lm_delta,
        optimizer_updates,
        diag,
    })
}

#[cfg(feature = "cuda")]
fn capture_norm_top_sequences_for_verified(
    solver: &mut Rwkv7GpuSolver,
    items: &[(String, String, String)], // (family, chat_prompt, body)
) -> Result<Vec<(String, Vec<Vec<f64>>)>> {
    let mut out = Vec::with_capacity(items.len());
    for (fam, chat_p, body) in items {
        let samples = capture_token_samples(solver, &[(chat_p.clone(), body.clone())])?;
        let vecs: Vec<Vec<f64>> = samples
            .into_iter()
            .map(|s| s.norm_top.into_iter().map(|v| v as f64).collect())
            .collect();
        out.push((fam.clone(), vecs));
    }
    Ok(out)
}

#[cfg(feature = "cuda")]
fn capture_ret_norm_top_sequences_local(
    solver: &mut Rwkv7GpuSolver,
    probes: &[RetentionProbe],
) -> Result<Vec<Vec<Vec<f64>>>> {
    let mut out = Vec::with_capacity(probes.len());
    for r in probes {
        let samples = capture_token_samples(
            solver,
            &[(retention_chat_prompt(&r.prompt), r.reference_completion.clone())],
        )?;
        let vecs: Vec<Vec<f64>> = samples
            .into_iter()
            .map(|s| s.norm_top.into_iter().map(|v| v as f64).collect())
            .collect();
        out.push(vecs);
    }
    Ok(out)
}

#[cfg(feature = "cuda")]
struct BestE2Candidate {
    val_chk_pass: usize,
    val_nll: f64,
    router_temp: f64,
    s_merge: f64,
    rw1: Vec<f64>,
    rb1: f64,
    rw2: Vec<f64>,
    rb2: f64,
}

/// Select prompt-locked `E = 2` `(router_temp, s_merge)` strictly on `DEV_val` + `DEV_ret`!
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn configure_e2_prompt_locked_on_dev(
    solver: &mut Rwkv7GpuSolver,
    expert_layer_idx: usize,
    exp_1_idx: usize,
    exp_2_idx: usize,
    exp_1: &ConsolidatedExpertArtifact,
    exp_2: &ConsolidatedExpertArtifact,
    router_fit_1: &crate::hybrid_mix::ContrastiveRouterFit,
    router_fit_2: &crate::hybrid_mix::ContrastiveRouterFit,
    base_lm_rows: &BTreeMap<u32, Vec<f32>>,
    dev_val_pairs_all: &[(String, String)],
    dev_val_tasks_all: &[(String, String)],
    dev_ret: &[RetentionProbe],
    base_ret_nll: f64,
    base_ret_pass: usize,
    max_new_tokens: usize,
) -> Result<ConfiguredE2Routing> {
    // Keep base `lm_head` 100% frozen; both specialists modulate logits via `RoutedLmHeadDeltas`!
    apply_absolute_lm_head_delta(solver.model_mut(), base_lm_rows, &BTreeMap::new())?;

    let mut best: Option<BestE2Candidate> = None;
    let mut sweep_log = Vec::new();

    for &temp in &[3.5_f64, 6.0, 8.5] {
        let (rw1, rb1) = apply_router_temperature(router_fit_1, temp);
        let (rw2, rb2) = apply_router_temperature(router_fit_2, temp);
        for &s_merge in &[0.75_f64, 1.00] {
            let v1: Vec<f64> = exp_1.val_f64.iter().map(|&v| v * s_merge).collect();
            let v2: Vec<f64> = exp_2.val_f64.iter().map(|&v| v * s_merge).collect();
            set_expert_slot(
                solver.model_mut(),
                expert_layer_idx,
                exp_1_idx,
                &rw1,
                rb1,
                Some(&exp_1.key_bf16),
                &v1,
            )?;
            set_expert_slot(
                solver.model_mut(),
                expert_layer_idx,
                exp_2_idx,
                &rw2,
                rb2,
                Some(&exp_2.key_bf16),
                &v2,
            )?;
            let rh = RoutedLmHeadDeltas::new(
                &exp_1.lm_head_delta,
                &exp_2.lm_head_delta,
                s_merge,
                s_merge,
            );
            let spec = R1PromptLockSpec {
                expert_layer_idx,
                exp_1_idx,
                exp_2_idx,
                rw_1: &rw1,
                rb_1: rb1,
                rw_2: &rw2,
                rb_2: rb2,
                routed_head: Some(&rh),
            };
            let (val_nll, ret_nll) =
                eval_dev_val_and_ret_nll_batched(solver, dev_val_pairs_all, dev_ret, Some(&spec))?;
            let ret_delta = ret_nll - base_ret_nll;
            let (ret_pass_vec, _) =
                eval_retention_probes_batched(solver, dev_ret, max_new_tokens, Some(&spec))?;
            let ret_pass = ret_pass_vec.iter().filter(|&&b| b).count();
            let val_exec = synthesize_prompts_batched_public_only(
                solver,
                dev_val_tasks_all,
                1,
                max_new_tokens,
                Some(&spec),
            )?;
            let val_chk_pass = val_exec.iter().filter(|x| x.passed_public_checks).count();

            sweep_log.push(json!({
                "router_temp": temp,
                "s_merge": s_merge,
                "dev_val_nll": val_nll,
                "dev_val_public_checks_pass": val_chk_pass,
                "dev_val_total": dev_val_tasks_all.len(),
                "dev_ret_nll_delta": ret_delta,
                "dev_ret_pass": ret_pass,
            }));

            if ret_pass >= base_ret_pass && ret_delta <= 0.05 {
                let better = match &best {
                    None => true,
                    Some(b) => {
                        val_chk_pass > b.val_chk_pass
                            || (val_chk_pass == b.val_chk_pass && val_nll < b.val_nll)
                    }
                };
                if better {
                    best = Some(BestE2Candidate {
                        val_chk_pass,
                        val_nll,
                        router_temp: temp,
                        s_merge,
                        rw1: rw1.clone(),
                        rb1,
                        rw2: rw2.clone(),
                        rb2,
                    });
                }
            }
        }
    }

    let winner = best.unwrap_or_else(|| {
        let (rw1, rb1) = apply_router_temperature(router_fit_1, 6.0);
        let (rw2, rb2) = apply_router_temperature(router_fit_2, 6.0);
        BestE2Candidate {
            val_chk_pass: 0,
            val_nll: 0.0,
            router_temp: 6.0,
            s_merge: 1.0,
            rw1,
            rb1,
            rw2,
            rb2,
        }
    });

    // Install winning E=2 weights on GPU
    let v1: Vec<f64> = exp_1.val_f64.iter().map(|&v| v * winner.s_merge).collect();
    let v2: Vec<f64> = exp_2.val_f64.iter().map(|&v| v * winner.s_merge).collect();
    set_expert_slot(
        solver.model_mut(),
        expert_layer_idx,
        exp_1_idx,
        &winner.rw1,
        winner.rb1,
        Some(&exp_1.key_bf16),
        &v1,
    )?;
    set_expert_slot(
        solver.model_mut(),
        expert_layer_idx,
        exp_2_idx,
        &winner.rw2,
        winner.rb2,
        Some(&exp_2.key_bf16),
        &v2,
    )?;
    apply_absolute_lm_head_delta(solver.model_mut(), base_lm_rows, &BTreeMap::new())?;
    let routed_head = RoutedLmHeadDeltas::new(
        &exp_1.lm_head_delta,
        &exp_2.lm_head_delta,
        winner.s_merge,
        winner.s_merge,
    );
    let log = json!({
        "selected_router_temp": winner.router_temp,
        "selected_s_merge": winner.s_merge,
        "routed_lm_head_tokens_e1": routed_head.active_tokens_a(),
        "routed_lm_head_tokens_e2": routed_head.active_tokens_b(),
        "sweep": sweep_log,
    });
    Ok(ConfiguredE2Routing {
        router_temp: winner.router_temp,
        s_merge: winner.s_merge,
        rw1: winner.rw1,
        rb1: winner.rb1,
        rw2: winner.rw2,
        rb2: winner.rb2,
        routed_head,
        sweep_log: log,
    })
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn build_arm_submission_json(
    arm_id: &str,
    state_sha256: &str,
    optimizer_updates: usize,
    retention_pass: usize,
    retention_total: usize,
    items: &[BatchedSynthItem],
    blind_tasks: &[BlindR1Task],
    qwen3_flags: &[bool],
    bc_stats: &[(usize, usize)],
) -> Value {
    let mut responses = Vec::with_capacity(items.len());
    for (((item, bt), &q_esc), &(bc_raw, bc_opt)) in items
        .iter()
        .zip(blind_tasks.iter())
        .zip(qwen3_flags.iter())
        .zip(bc_stats.iter())
    {
        responses.push(json!({
            "task_id": bt.task_id,
            "dsl_source": item.dsl_source,
            "answer": item.answer,
            "claimed_pass": item.passed_public_checks,
            "wall_ms": item.wall_ms,
            "llm_calls": item.llm_calls,
            "qwen3_escalated": q_esc,
            "egglog_raw_bc_instrs": bc_raw,
            "egglog_opt_bc_instrs": bc_opt,
        }));
    }
    json!({
        "arm_id": arm_id,
        "state_sha256": state_sha256,
        "optimizer_updates": optimizer_updates,
        "teacher_calls": 0,
        "retention_pass": retention_pass,
        "retention_total": retention_total,
        "responses": responses,
    })
}

// ---------------------------------------------------------------------------
// Main Live Benchmark Entry Point (`rsi-run stacked-egglog-rsi --enable-experiment`)
// ---------------------------------------------------------------------------

pub fn run_stacked_egglog_rsi(cfg: &StackedEgglogRsiConfig) -> Result<Value> {
    if !cfg.enabled {
        return Ok(disabled_report_r1());
    }
    assert_writable_autonomous_loop_dir(&cfg.run_root, "stacked_egglog_rsi_root")?;
    assert_writable_skill_cache_dir(&cfg.run_root, "stacked_egglog_rsi_root")?;

    let dev_t1 = build_r1_dev_tier1_suite(cfg.seed);
    let dev_t2 = build_r1_dev_tier2_suite(cfg.seed);
    let dev_ret = build_dev_retention_anchors();
    let eval_ret = build_eval_retention_probes();

    #[cfg(not(feature = "cuda"))]
    {
        let _ = verify_r1_suite_hygiene(&dev_t1, &dev_t2, &dev_ret, &eval_ret, None)?;
        bail!("rsi-run stacked-egglog-rsi --enable-experiment requires `--features cuda`");
    }

    #[cfg(feature = "cuda")]
    {
        let t_total = Instant::now();
        let envlab_bin = cfg
            .envlab_bin
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("--envlab-bin <PATH> is required"))?;
        let pop_dir = cfg
            .population_dir
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("--population-dir <PATH> is required"))?;
        let sealed_dir = cfg
            .sealed_dir
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("--sealed-dir <PATH> is required"))?;
        let ledger_path = cfg
            .lockbox_ledger
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("--lockbox-ledger <PATH> is required"))?;
        let rwkv_dir = cfg
            .rwkv7_dir
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("--rwkv7-dir <PATH> is required (never hardcoded)"))?;
        let qwen3_dir = cfg
            .qwen3_dir
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("--qwen3-dir <PATH> is required (never hardcoded)"))?;

        let model_label = rwkv_dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("RWKV7-G1j-1.5B")
            .to_string();
        let qwen3_label = qwen3_dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("Qwen3-8B")
            .to_string();

        fs::create_dir_all(&cfg.run_root)?;

        // -------------------------------------------------------------------
        // STEP 0: Export strictly stripped blind lockbox tasks & verify 0% overlap
        // -------------------------------------------------------------------
        let export_dir = cfg.run_root.join("exported_public");
        if export_dir.exists() {
            fs::remove_dir_all(&export_dir)?;
        }
        let exp_out = Command::new(envlab_bin)
            .arg("export-stacked-egglog-rsi-tasks")
            .arg("--population-dir")
            .arg(pop_dir)
            .arg("--out")
            .arg(&export_dir)
            .output()
            .with_context(|| format!("spawn {}", envlab_bin.display()))?;
        if !exp_out.status.success() {
            bail!(
                "export-stacked-egglog-rsi-tasks failed: {}",
                String::from_utf8_lossy(&exp_out.stderr)
            );
        }
        if !export_dir.join("COMPLETE").is_file() {
            bail!("export-stacked-egglog-rsi-tasks missing COMPLETE marker");
        }
        let pub_path = export_dir.join("public_tasks.json");
        let pub_sha = sha256_file(&pub_path)?;
        let pub_doc: Value = serde_json::from_slice(&fs::read(&pub_path)?)?;
        let lockbox_id = pub_doc["lockbox_id"]
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("public_tasks missing lockbox_id"))?
            .to_string();
        let blind_tasks = verify_stripped_r1_public_tasks(&pub_doc)?;
        let blind_pairs: Vec<(String, String)> = blind_tasks
            .iter()
            .map(|t| (t.task_id.clone(), t.prompt.clone()))
            .collect();

        let hygiene =
            verify_r1_suite_hygiene(&dev_t1, &dev_t2, &dev_ret, &eval_ret, Some(&blind_tasks))?;

        // -------------------------------------------------------------------
        // STEP 1: Load Frozen 24L RWKV7-G1j-1.5B (`Gen-0`)
        // -------------------------------------------------------------------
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

        // Capture 24L birth-drift probe logits (4 diverse prompts = 16 logit vectors)
        let probe_prompts = [
            build_synthesis_chat_prompt(&blind_tasks[0].prompt, 0, None),
            build_synthesis_chat_prompt(&blind_tasks[1].prompt, 0, None),
            build_synthesis_chat_prompt(&blind_tasks[2].prompt, 0, None),
            retention_chat_prompt(&eval_ret[0].prompt),
        ];
        let probe_seqs: Vec<Vec<u32>> = probe_prompts
            .iter()
            .map(|p| solver.tokenizer().encode(p))
            .collect();
        let gen0_probe_logits = capture_probe_logits(solver.model_mut(), &probe_seqs)?;

        // -------------------------------------------------------------------
        // STEP 2: `Gen-0` Live DEV Tier-1 & Tier-2 Self-Play + Blind Arm 1 (`arm_r1_gen0_frozen_24l`)
        // -------------------------------------------------------------------
        let t_gen0_dev = Instant::now();
        let dev_t1_prompts: Vec<(String, String)> = dev_t1
            .iter()
            .map(|t| (t.task_id.clone(), t.prompt.clone()))
            .collect();
        let dev_t2_prompts: Vec<(String, String)> = dev_t2
            .iter()
            .map(|t| (t.task_id.clone(), t.prompt.clone()))
            .collect();

        let gen0_t1_outcomes = synthesize_prompts_batched_public_only(
            &mut solver,
            &dev_t1_prompts,
            cfg.dev_max_candidates,
            cfg.max_new_tokens,
            None,
        )?;
        let gen0_t2_outcomes = synthesize_prompts_batched_public_only(
            &mut solver,
            &dev_t2_prompts,
            cfg.dev_max_candidates,
            cfg.max_new_tokens,
            None,
        )?;
        let gen0_dev_wall = t_gen0_dev.elapsed().as_secs_f64();

        let gen0_dev_tier1_solved = gen0_t1_outcomes
            .iter()
            .filter(|x| x.passed_public_checks)
            .count();
        let gen0_dev_tier2_solved = gen0_t2_outcomes
            .iter()
            .filter(|x| x.passed_public_checks)
            .count();
        eprintln!(
            "[wave-r1] Gen-0 DEV self-play: tier1={gen0_dev_tier1_solved}/{} tier2={gen0_dev_tier2_solved}/{} ({gen0_dev_wall:.1}s)",
            dev_t1.len(),
            dev_t2.len()
        );

        // Blind Arm 1: `arm_r1_gen0_frozen_24l`
        let t_arm0 = Instant::now();
        let arm0_items = synthesize_prompts_batched_public_only(
            &mut solver,
            &blind_pairs,
            cfg.max_candidates,
            cfg.max_new_tokens,
            None,
        )?;
        let (arm0_ret_vec, _) =
            eval_retention_probes_batched(&mut solver, &eval_ret, cfg.max_new_tokens, None)?;
        let arm0_ret_pass = arm0_ret_vec.iter().filter(|&&b| b).count();
        let arm0_wall = t_arm0.elapsed().as_secs_f64();
        let arm0_pub_pass = arm0_items.iter().filter(|x| x.passed_public_checks).count();
        eprintln!(
            "[wave-r1] Arm 1 (Gen-0 24L): pub_chk={arm0_pub_pass}/48 ret={arm0_ret_pass}/12 ({arm0_wall:.1}s)"
        );

        // -------------------------------------------------------------------
        // STEP 3: `Gen-0 -> Gen-1` (`24L -> 26L`, `E = 1`, exact `0.0` birth drift, Egglog `M = 3`)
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
        let exp_1_idx = solver
            .model_mut()
            .spawn_channel_mix_expert(expert_layer_idx, cfg.expert_hidden_dim, cfg.seed ^ 0xE1)
            .map_err(|e| anyhow::anyhow!("spawn_channel_mix_expert(E1): {e}"))?;

        let gen1_birth_logits = capture_probe_logits(solver.model_mut(), &probe_seqs)?;
        let gen1_birth_max_abs_logit_diff: f32 = gen0_probe_logits
            .iter()
            .zip(gen1_birth_logits.iter())
            .map(|(a, b)| max_abs_diff(a, b))
            .fold(0.0_f32, f32::max);
        if gen1_birth_max_abs_logit_diff != 0.0 {
            bail!(
                "Gen-1 birth drift violated exact 0.0 invariant: {}",
                gen1_birth_max_abs_logit_diff
            );
        }

        // Baseline DEV-ret statistics & token samples on clean 26L birth model
        let ret_pairs_dev: Vec<(String, String)> = dev_ret
            .iter()
            .map(|r| (retention_chat_prompt(&r.prompt), r.reference_completion.clone()))
            .collect();
        let base_ret_samples = capture_token_samples(&mut solver, &ret_pairs_dev)?;
        let (_, base_dev_ret_nll) =
            eval_dev_val_and_ret_nll_batched(&mut solver, &[], &dev_ret, None)?;
        let (base_dev_ret_vec, _) =
            eval_retention_probes_batched(&mut solver, &dev_ret, cfg.max_new_tokens, None)?;
        let base_dev_ret_pass = base_dev_ret_vec.iter().filter(|&&b| b).count();
        let dev_ret_norm_seqs = capture_ret_norm_top_sequences_local(&mut solver, &dev_ret)?;

        // Expand `Gen-0`'s OWN live verified Tier-1 DEV programs via CPU Egglog `M = 3`!
        let t_eg1 = Instant::now();
        let mut t1_train_m3: Vec<(String, String)> = Vec::new();
        let mut t1_train_1form: Vec<(String, String)> = Vec::new();
        let mut t1_val_nat: Vec<(String, String)> = Vec::new();
        let mut t1_verified_for_router: Vec<(String, String, String)> = Vec::new();
        let mut t1_egglog_forms_total = 0usize;

        for (idx, (task, out)) in dev_t1.iter().zip(gen0_t1_outcomes.iter()).enumerate() {
            if let Some(ref ast) = out.verified_ast {
                let parsed = parse_prompt_problem(&task.prompt)
                    .ok_or_else(|| anyhow::anyhow!("parse DEV t1 {}", task.task_id))?;
                let chat_p = build_synthesis_chat_prompt(&task.prompt, 0, None);
                let nat_body = format_dsl_body_natural(ast);
                if task.split == "dev_train" {
                    t1_train_1form.push((chat_p.clone(), nat_body.clone()));
                    t1_verified_for_router.push((task.family.clone(), chat_p.clone(), nat_body));
                    let forms = extract_egglog_equivalent_forms_natural(
                        ast,
                        &parsed.param_names,
                        &parsed.public_checks,
                        cfg.seed ^ 0x1100 ^ (idx as u64).wrapping_mul(0x9E37_79B9),
                    )?;
                    for f in forms {
                        t1_egglog_forms_total += 1;
                        t1_train_m3.push((chat_p.clone(), f));
                    }
                } else {
                    t1_val_nat.push((chat_p, nat_body));
                }
            }
        }
        if t1_val_nat.is_empty() && !t1_train_1form.is_empty() {
            t1_val_nat.push(t1_train_1form[0].clone());
        }
        let t1_egglog_cpu_sec = t_eg1.elapsed().as_secs_f64();

        let mut base_lm_rows: BTreeMap<u32, Vec<f32>> = BTreeMap::new();
        let exp1_m3 = consolidate_egglog_specialist_batched(
            "gen1_expert1_egglog_m3",
            &mut solver,
            expert_layer_idx,
            exp_1_idx,
            None,
            cfg.expert_hidden_dim,
            &mut base_lm_rows,
            &t1_train_m3,
            &t1_val_nat,
            &dev_ret,
            &base_ret_samples,
            base_dev_ret_nll,
            base_dev_ret_pass,
            cfg.max_new_tokens,
        )?;
        // Install Gen-1 (Expert 1 + delta_lm_1)
        set_expert_slot(
            solver.model_mut(),
            expert_layer_idx,
            exp_1_idx,
            &exp1_m3.router_w,
            exp1_m3.router_b,
            Some(&exp1_m3.key_bf16),
            &exp1_m3.val_f64,
        )?;
        apply_absolute_lm_head_delta(solver.model_mut(), &base_lm_rows, &exp1_m3.lm_head_delta)?;

        // Blind Arm 2: `arm_r1_gen1_egglog_m3_e1`
        let t_arm1 = Instant::now();
        let arm1_items = synthesize_prompts_batched_public_only(
            &mut solver,
            &blind_pairs,
            cfg.max_candidates,
            cfg.max_new_tokens,
            None,
        )?;
        let (arm1_ret_vec, _) =
            eval_retention_probes_batched(&mut solver, &eval_ret, cfg.max_new_tokens, None)?;
        let arm1_ret_pass = arm1_ret_vec.iter().filter(|&&b| b).count();
        let arm1_ret_reg = arm0_ret_vec
            .iter()
            .zip(arm1_ret_vec.iter())
            .filter(|&(&b, &c)| b && !c)
            .count();
        let arm1_wall = t_arm1.elapsed().as_secs_f64();
        let arm1_pub_pass = arm1_items.iter().filter(|x| x.passed_public_checks).count();
        eprintln!(
            "[wave-r1] Arm 2 (Gen-1 M=3 E=1): pub_chk={arm1_pub_pass}/48 ret={arm1_ret_pass}/12 reg={arm1_ret_reg} ({arm1_wall:.1}s)"
        );

        // -------------------------------------------------------------------
        // STEP 4: `Gen-1` ITSELF Solves Tier-2 DEV Tasks (`gen1_dev_tier2_solved`)!
        // -------------------------------------------------------------------
        let t_gen1_dev2 = Instant::now();
        let gen1_t2_outcomes = synthesize_prompts_batched_public_only(
            &mut solver,
            &dev_t2_prompts,
            cfg.dev_max_candidates,
            cfg.max_new_tokens,
            None,
        )?;
        let gen1_dev2_wall = t_gen1_dev2.elapsed().as_secs_f64();
        let gen1_dev_tier2_solved = gen1_t2_outcomes
            .iter()
            .filter(|x| x.passed_public_checks)
            .count();
        let mut newly_unlocked_tier2_ids: Vec<String> = Vec::new();
        for ((task, o0), o1) in dev_t2
            .iter()
            .zip(gen0_t2_outcomes.iter())
            .zip(gen1_t2_outcomes.iter())
        {
            if !o0.passed_public_checks && o1.passed_public_checks {
                newly_unlocked_tier2_ids.push(task.task_id.clone());
            }
        }
        eprintln!(
            "[wave-r1] Gen-1 Tier-2 DEV self-play: gen1={gen1_dev_tier2_solved}/{} vs gen0={gen0_dev_tier2_solved}/{} newly_unlocked={:?} ({gen1_dev2_wall:.1}s)",
            dev_t2.len(),
            dev_t2.len(),
            newly_unlocked_tier2_ids
        );

        // -------------------------------------------------------------------
        // STEP 5: `Gen-1 -> Gen-2` (`26L`, `E = 1 -> E = 2`, EXACT `0.0` birth drift on adding Expert 2!)
        // -------------------------------------------------------------------
        let gen1_pre_e2_logits = capture_probe_logits(solver.model_mut(), &probe_seqs)?;
        let exp_2_idx = solver
            .model_mut()
            .spawn_channel_mix_expert(expert_layer_idx, cfg.expert_hidden_dim, cfg.seed ^ 0xE2)
            .map_err(|e| anyhow::anyhow!("spawn_channel_mix_expert(E2): {e}"))?;
        let gen2_birth_logits = capture_probe_logits(solver.model_mut(), &probe_seqs)?;
        let gen2_birth_max_abs_logit_diff: f32 = gen1_pre_e2_logits
            .iter()
            .zip(gen2_birth_logits.iter())
            .map(|(a, b)| max_abs_diff(a, b))
            .fold(0.0_f32, f32::max);
        if gen2_birth_max_abs_logit_diff != 0.0 {
            bail!(
                "Gen-2 birth drift on adding Expert 2 violated exact 0.0 invariant: {}",
                gen2_birth_max_abs_logit_diff
            );
        }

        // Expand `Gen-1`'s OWN live verified Tier-2 DEV programs via CPU Egglog `M = 3`!
        let t_eg2 = Instant::now();
        let mut t2_train_m3: Vec<(String, String)> = Vec::new();
        let mut t2_train_1form: Vec<(String, String)> = Vec::new();
        let mut t2_val_nat: Vec<(String, String)> = Vec::new();
        let mut t2_verified_for_router: Vec<(String, String, String)> = Vec::new();
        let mut t2_egglog_forms_total = 0usize;

        for (idx, (task, out)) in dev_t2.iter().zip(gen1_t2_outcomes.iter()).enumerate() {
            if let Some(ref ast) = out.verified_ast {
                let parsed = parse_prompt_problem(&task.prompt)
                    .ok_or_else(|| anyhow::anyhow!("parse DEV t2 {}", task.task_id))?;
                let chat_p = build_synthesis_chat_prompt(&task.prompt, 0, None);
                let nat_body = format_dsl_body_natural(ast);
                if task.split == "dev_train" {
                    t2_train_1form.push((chat_p.clone(), nat_body.clone()));
                    t2_verified_for_router.push((task.family.clone(), chat_p.clone(), nat_body));
                    let forms = extract_egglog_equivalent_forms_natural(
                        ast,
                        &parsed.param_names,
                        &parsed.public_checks,
                        cfg.seed ^ 0x2200 ^ (idx as u64).wrapping_mul(0x9E37_79B9),
                    )?;
                    for f in forms {
                        t2_egglog_forms_total += 1;
                        t2_train_m3.push((chat_p.clone(), f));
                    }
                } else {
                    t2_val_nat.push((chat_p, nat_body));
                }
            }
        }
        // If Gen-1 only solved dev_val items on Tier-2 (or vice-versa), safely mirror verified live ASTs
        if t2_train_1form.is_empty() {
            for (idx, (task, out)) in dev_t2.iter().zip(gen1_t2_outcomes.iter()).enumerate() {
                if let Some(ref ast) = out.verified_ast {
                    let parsed = parse_prompt_problem(&task.prompt).unwrap();
                    let chat_p = build_synthesis_chat_prompt(&task.prompt, 0, None);
                    let nat_body = format_dsl_body_natural(ast);
                    t2_train_1form.push((chat_p.clone(), nat_body.clone()));
                    t2_verified_for_router.push((task.family.clone(), chat_p.clone(), nat_body));
                    let forms = extract_egglog_equivalent_forms_natural(
                        ast,
                        &parsed.param_names,
                        &parsed.public_checks,
                        cfg.seed ^ 0x2299 ^ (idx as u64).wrapping_mul(0x9E37_79B9),
                    )?;
                    for f in forms {
                        t2_egglog_forms_total += 1;
                        t2_train_m3.push((chat_p.clone(), f));
                    }
                }
            }
        }
        if t2_val_nat.is_empty() && !t2_train_1form.is_empty() {
            t2_val_nat.push(t2_train_1form[0].clone());
        }
        let t2_egglog_cpu_sec = t_eg2.elapsed().as_secs_f64();

        // Consolidate Expert 2 (`M = 3` from `Gen-1`'s OWN verified Tier-2 DEV programs)
        let exp2_m3 = consolidate_egglog_specialist_batched(
            "gen2_expert2_egglog_m3",
            &mut solver,
            expert_layer_idx,
            exp_2_idx,
            Some(exp_1_idx),
            cfg.expert_hidden_dim,
            &mut base_lm_rows,
            &t2_train_m3,
            &t2_val_nat,
            &dev_ret,
            &base_ret_samples,
            base_dev_ret_nll,
            base_dev_ret_pass,
            cfg.max_new_tokens,
        )?;

        // Reset cleanly to birth state to capture unbiased norm_top sequences for 2-way contrastive LOFO router!
        let c = solver.model().config.hidden_size;
        zero_expert_slot(
            solver.model_mut(),
            expert_layer_idx,
            exp_1_idx,
            c,
            cfg.expert_hidden_dim,
        )?;
        zero_expert_slot(
            solver.model_mut(),
            expert_layer_idx,
            exp_2_idx,
            c,
            cfg.expert_hidden_dim,
        )?;
        apply_absolute_lm_head_delta(solver.model_mut(), &base_lm_rows, &BTreeMap::new())?;
        let reset_probe_logits = capture_probe_logits(solver.model_mut(), &probe_seqs)?;
        let post_reset_birth_max_abs_logit_diff: f32 = gen0_probe_logits
            .iter()
            .zip(reset_probe_logits.iter())
            .map(|(a, b)| max_abs_diff(a, b))
            .fold(0.0_f32, f32::max);
        if post_reset_birth_max_abs_logit_diff != 0.0 {
            bail!(
                "post-reset birth drift violated exact 0.0 invariant: {}",
                post_reset_birth_max_abs_logit_diff
            );
        }

        // Fit DEV-only 2-way contrastive LOFO routers (`Tier-1` vs `Tier-2` vs `DEV_ret`, `0%` lockbox access!)
        let t1_norm_seqs =
            capture_norm_top_sequences_for_verified(&mut solver, &t1_verified_for_router)?;
        let t2_norm_seqs =
            capture_norm_top_sequences_for_verified(&mut solver, &t2_verified_for_router)?;
        let router_fit_1 =
            fit_contrastive_router_lofo(&t1_norm_seqs, &t2_norm_seqs, &dev_ret_norm_seqs, c)?;
        let router_fit_2 =
            fit_contrastive_router_lofo(&t2_norm_seqs, &t1_norm_seqs, &dev_ret_norm_seqs, c)?;
        let router_cos = cosine_f64(&router_fit_1.w_unit, &router_fit_2.w_unit);
        eprintln!(
            "[wave-r1] Contrastive LOFO routers fit: cos={router_cos:.4} sep1={:.2} sep2={:.2}",
            router_fit_1.lofo_sep_score, router_fit_2.lofo_sep_score
        );

        let mut dev_val_pairs_all: Vec<(String, String)> = Vec::new();
        dev_val_pairs_all.extend(t1_val_nat.iter().cloned());
        dev_val_pairs_all.extend(t2_val_nat.iter().cloned());
        let dev_val_tasks_all: Vec<(String, String)> = dev_t1
            .iter()
            .chain(dev_t2.iter())
            .filter(|t| t.split == "dev_val")
            .map(|t| (t.task_id.clone(), t.prompt.clone()))
            .collect();

        let gen2_cfg = configure_e2_prompt_locked_on_dev(
            &mut solver,
            expert_layer_idx,
            exp_1_idx,
            exp_2_idx,
            &exp1_m3,
            &exp2_m3,
            &router_fit_1,
            &router_fit_2,
            &base_lm_rows,
            &dev_val_pairs_all,
            &dev_val_tasks_all,
            &dev_ret,
            base_dev_ret_nll,
            base_dev_ret_pass,
            cfg.max_new_tokens,
        )?;
        let gen2_temp = gen2_cfg.router_temp;
        let gen2_s_merge = gen2_cfg.s_merge;
        let gen2_rw1 = gen2_cfg.rw1;
        let gen2_rb1 = gen2_cfg.rb1;
        let gen2_rw2 = gen2_cfg.rw2;
        let gen2_rb2 = gen2_cfg.rb2;
        let gen2_routed_head = gen2_cfg.routed_head;
        let gen2_e2_sweep_log = gen2_cfg.sweep_log;
        let gen2_lock_spec = R1PromptLockSpec {
            expert_layer_idx,
            exp_1_idx,
            exp_2_idx,
            rw_1: &gen2_rw1,
            rb_1: gen2_rb1,
            rw_2: &gen2_rw2,
            rb_2: gen2_rb2,
            routed_head: Some(&gen2_routed_head),
        };

        // Blind Arm 3: `arm_r1_gen2_stacked_egglog_m3_e2`
        let t_arm2 = Instant::now();
        let arm2_items = synthesize_prompts_batched_public_only(
            &mut solver,
            &blind_pairs,
            cfg.max_candidates,
            cfg.max_new_tokens,
            Some(&gen2_lock_spec),
        )?;
        let (arm2_ret_vec, arm2_ret_gates) = eval_retention_probes_batched(
            &mut solver,
            &eval_ret,
            cfg.max_new_tokens,
            Some(&gen2_lock_spec),
        )?;
        let arm2_ret_pass = arm2_ret_vec.iter().filter(|&&b| b).count();
        let arm2_ret_reg = arm0_ret_vec
            .iter()
            .zip(arm2_ret_vec.iter())
            .filter(|&(&b, &c)| b && !c)
            .count();
        let arm2_wall = t_arm2.elapsed().as_secs_f64();
        let arm2_pub_pass = arm2_items.iter().filter(|x| x.passed_public_checks).count();
        let arm2_ret_max_gate = arm2_ret_gates
            .iter()
            .map(|&(g1, g2)| g1.max(g2))
            .fold(0.0_f32, f32::max);
        eprintln!(
            "[wave-r1] Arm 3 (Gen-2 M=3 E=2): pub_chk={arm2_pub_pass}/48 ret={arm2_ret_pass}/12 reg={arm2_ret_reg} ret_max_gate={arm2_ret_max_gate:.5} ({arm2_wall:.1}s)"
        );

        // -------------------------------------------------------------------
        // STEP 6: Blind Arm 4 — Matched `Gen-2 1-Form Ablation` (`arm_r1_gen2_1form_ablation`)
        //         Exact same `26L E=2`, exact same `3 + 3 = 6` updates, exact same DEV corpus,
        //         WITHOUT Egglog `M = 3` expansion (`M = 1` single natural form)!
        // -------------------------------------------------------------------
        let exp1_1f = consolidate_egglog_specialist_batched(
            "gen2_ablation_expert1_1form",
            &mut solver,
            expert_layer_idx,
            exp_1_idx,
            Some(exp_2_idx),
            cfg.expert_hidden_dim,
            &mut base_lm_rows,
            &t1_train_1form,
            &t1_val_nat,
            &dev_ret,
            &base_ret_samples,
            base_dev_ret_nll,
            base_dev_ret_pass,
            cfg.max_new_tokens,
        )?;
        let exp2_1f = consolidate_egglog_specialist_batched(
            "gen2_ablation_expert2_1form",
            &mut solver,
            expert_layer_idx,
            exp_2_idx,
            Some(exp_1_idx),
            cfg.expert_hidden_dim,
            &mut base_lm_rows,
            &t2_train_1form,
            &t2_val_nat,
            &dev_ret,
            &base_ret_samples,
            base_dev_ret_nll,
            base_dev_ret_pass,
            cfg.max_new_tokens,
        )?;
        let ab_cfg = configure_e2_prompt_locked_on_dev(
            &mut solver,
            expert_layer_idx,
            exp_1_idx,
            exp_2_idx,
            &exp1_1f,
            &exp2_1f,
            &router_fit_1,
            &router_fit_2,
            &base_lm_rows,
            &dev_val_pairs_all,
            &dev_val_tasks_all,
            &dev_ret,
            base_dev_ret_nll,
            base_dev_ret_pass,
            cfg.max_new_tokens,
        )?;
        let ab_rw1 = ab_cfg.rw1;
        let ab_rb1 = ab_cfg.rb1;
        let ab_rw2 = ab_cfg.rw2;
        let ab_rb2 = ab_cfg.rb2;
        let ab_routed_head = ab_cfg.routed_head;
        let ab_e2_sweep_log = ab_cfg.sweep_log;
        let ab_lock_spec = R1PromptLockSpec {
            expert_layer_idx,
            exp_1_idx,
            exp_2_idx,
            rw_1: &ab_rw1,
            rb_1: ab_rb1,
            rw_2: &ab_rw2,
            rb_2: ab_rb2,
            routed_head: Some(&ab_routed_head),
        };
        let t_arm3 = Instant::now();
        let arm3_items = synthesize_prompts_batched_public_only(
            &mut solver,
            &blind_pairs,
            cfg.max_candidates,
            cfg.max_new_tokens,
            Some(&ab_lock_spec),
        )?;
        let (arm3_ret_vec, _) = eval_retention_probes_batched(
            &mut solver,
            &eval_ret,
            cfg.max_new_tokens,
            Some(&ab_lock_spec),
        )?;
        let arm3_ret_pass = arm3_ret_vec.iter().filter(|&&b| b).count();
        let arm3_ret_reg = arm0_ret_vec
            .iter()
            .zip(arm3_ret_vec.iter())
            .filter(|&(&b, &c)| b && !c)
            .count();
        let arm3_wall = t_arm3.elapsed().as_secs_f64();
        let arm3_pub_pass = arm3_items.iter().filter(|x| x.passed_public_checks).count();
        eprintln!(
            "[wave-r1] Arm 4 (Gen-2 1-form ablation): pub_chk={arm3_pub_pass}/48 ret={arm3_ret_pass}/12 reg={arm3_ret_reg} ({arm3_wall:.1}s)"
        );

        // -------------------------------------------------------------------
        // STEP 7: Blind Arm 5 — `arm_r1_gen2_quad_hybrid_qwen3`
        //         Fresh `Gen-2` pass (0 cross-arm memoization, 0 GT peeking!) ->
        //         Check-gated `Qwen3-8B` escalation ONLY on check-failed tasks ->
        //         Live Egglog bytecode compression on every accepted program!
        // -------------------------------------------------------------------
        let v1_win: Vec<f64> = exp1_m3.val_f64.iter().map(|&v| v * gen2_s_merge).collect();
        let v2_win: Vec<f64> = exp2_m3.val_f64.iter().map(|&v| v * gen2_s_merge).collect();
        set_expert_slot(
            solver.model_mut(),
            expert_layer_idx,
            exp_1_idx,
            &gen2_rw1,
            gen2_rb1,
            Some(&exp1_m3.key_bf16),
            &v1_win,
        )?;
        set_expert_slot(
            solver.model_mut(),
            expert_layer_idx,
            exp_2_idx,
            &gen2_rw2,
            gen2_rb2,
            Some(&exp2_m3.key_bf16),
            &v2_win,
        )?;
        apply_absolute_lm_head_delta(solver.model_mut(), &base_lm_rows, &BTreeMap::new())?;

        let t_arm4 = Instant::now();
        let mut arm4_items = synthesize_prompts_batched_public_only(
            &mut solver,
            &blind_pairs,
            cfg.max_candidates,
            cfg.max_new_tokens,
            Some(&gen2_lock_spec),
        )?;
        let (arm4_ret_vec, _) = eval_retention_probes_batched(
            &mut solver,
            &eval_ret,
            cfg.max_new_tokens,
            Some(&gen2_lock_spec),
        )?;
        let arm4_ret_pass = arm4_ret_vec.iter().filter(|&&b| b).count();
        let arm4_ret_reg = arm0_ret_vec
            .iter()
            .zip(arm4_ret_vec.iter())
            .filter(|&(&b, &c)| b && !c)
            .count();

        let escalated_indices: Vec<usize> = (0..arm4_items.len())
            .filter(|&i| !arm4_items[i].passed_public_checks)
            .collect();
        let mut arm4_qwen3_flags = vec![false; arm4_items.len()];
        let mut qwen3_rescued_public = 0usize;
        let mut qwen3_load_sec = 0.0_f64;

        if !escalated_indices.is_empty() {
            let t_qload = Instant::now();
            let mut qwen3 = Qwen3GpuSolver::load(
                qwen3_dir,
                cfg.max_qwen3_layers,
                cfg.require_cuda,
                cfg.qwen3_max_new_tokens,
            )?;
            qwen3_load_sec = t_qload.elapsed().as_secs_f64();

            for &idx in &escalated_indices {
                arm4_qwen3_flags[idx] = true;
                let parsed = parse_prompt_problem(&blind_tasks[idx].prompt)
                    .ok_or_else(|| anyhow::anyhow!("parse blind prompt {idx}"))?;
                let q_prompt =
                    build_r1_qwen3_dsl_prompt(&blind_tasks[idx].prompt, &parsed.param_names);
                let q_out = qwen3.generate_raw_greedy(
                    &q_prompt,
                    cfg.qwen3_max_new_tokens,
                    QWEN3_DSL_STOPS,
                )?;
                arm4_items[idx].llm_calls += 1;
                arm4_items[idx].wall_ms += q_out.wall_ms;
                let comp = truncate_at_stops(q_out.raw_completion, QWEN3_DSL_STOPS);
                let full_dsl = if comp.trim_start().starts_with("fn solve") {
                    comp
                } else {
                    format!("fn solve({}) {{\n    {comp}", parsed.param_names.join(", "))
                };
                if let Ok(ast) = parse_dsl_program(&full_dsl)
                    && let Ok(prog) = compile_ast_to_bytecode(
                        &ast,
                        &parsed.param_names,
                        &blind_tasks[idx].task_id,
                        &BTreeMap::new(),
                        false,
                    )
                    && verify_bytecode_on_checks(&prog, &parsed.public_checks).0
                {
                    let tvals: Vec<SkillValue> = parsed
                        .target_args
                        .iter()
                        .copied()
                        .map(SkillValue::Int)
                        .collect();
                    arm4_items[idx].dsl_source = full_dsl;
                    arm4_items[idx].answer =
                        execute_bytecode(&prog, &tvals, true).map(|(v, _)| v).ok();
                    arm4_items[idx].verified_ast = Some(ast);
                    arm4_items[idx].verified_prog = Some(prog);
                    arm4_items[idx].passed_public_checks = true;
                    qwen3_rescued_public += 1;
                }
            }
        }

        // Live Egglog bytecode compression on every accepted program across Arm 5!
        let mut arm4_bc_stats: Vec<(usize, usize)> = vec![(0, 0); arm4_items.len()];
        for (idx, item) in arm4_items.iter().enumerate() {
            if let Some(ref ast) = item.verified_ast {
                let parsed = parse_prompt_problem(&blind_tasks[idx].prompt).unwrap();
                let (raw_bc, opt_bc, _) = egglog_compress_verified_ast(
                    ast,
                    &parsed.param_names,
                    &parsed.public_checks,
                    &blind_tasks[idx].task_id,
                );
                arm4_bc_stats[idx] = (raw_bc, opt_bc);
            }
        }
        let arm4_wall = t_arm4.elapsed().as_secs_f64();
        let arm4_pub_pass = arm4_items.iter().filter(|x| x.passed_public_checks).count();
        eprintln!(
            "[wave-r1] Arm 5 (Gen-2 Quad-Hybrid Qwen3): pub_chk={arm4_pub_pass}/48 escalations={} rescued={} ret={arm4_ret_pass}/12 ({arm4_wall:.1}s)",
            escalated_indices.len(),
            qwen3_rescued_public
        );

        // Compute Egglog bytecode compression stats for Arms 1..4 too (0 GPU, pure CPU telemetry)
        let compute_bc_stats = |items: &[BatchedSynthItem]| -> Vec<(usize, usize)> {
            items
                .iter()
                .enumerate()
                .map(|(idx, item)| {
                    if let Some(ref ast) = item.verified_ast {
                        let parsed = parse_prompt_problem(&blind_tasks[idx].prompt).unwrap();
                        let (r, o, _) = egglog_compress_verified_ast(
                            ast,
                            &parsed.param_names,
                            &parsed.public_checks,
                            &blind_tasks[idx].task_id,
                        );
                        (r, o)
                    } else {
                        (0, 0)
                    }
                })
                .collect()
        };
        let arm0_bc = compute_bc_stats(&arm0_items);
        let arm1_bc = compute_bc_stats(&arm1_items);
        let arm2_bc = compute_bc_stats(&arm2_items);
        let arm3_bc = compute_bc_stats(&arm3_items);

        let no_qwen3 = vec![false; blind_tasks.len()];
        let sha_arm0 = sha256_bytes(format!("{ARM_R1_GEN0_FROZEN_24L}:{model_label}:{base_params}").as_bytes());
        let sha_arm1 = sha256_bytes(format!("{ARM_R1_GEN1_EGGLOG_M3_E1}:{model_label}:{}", exp1_m3.optimizer_updates).as_bytes());
        let sha_arm2 = sha256_bytes(format!("{ARM_R1_GEN2_STACKED_EGGLOG_M3_E2}:{model_label}:{gen2_temp}:{gen2_s_merge}").as_bytes());
        let sha_arm3 = sha256_bytes(format!("{ARM_R1_GEN2_1FORM_ABLATION}:{model_label}:{}", exp1_1f.optimizer_updates + exp2_1f.optimizer_updates).as_bytes());
        let sha_arm4 = sha256_bytes(format!("{ARM_R1_GEN2_QUAD_HYBRID_QWEN3}:{model_label}:{qwen3_label}").as_bytes());

        let gen1_updates = exp1_m3.optimizer_updates;
        let gen2_updates = exp1_m3.optimizer_updates + exp2_m3.optimizer_updates;
        let ablation_updates = exp1_1f.optimizer_updates + exp2_1f.optimizer_updates;

        // -------------------------------------------------------------------
        // STEP 8: Single-Use Blind Lockbox Submission + Mandatory 2nd-Replay `rc = 1` Verification
        // -------------------------------------------------------------------
        let submission_json = sort_json_value(&json!({
            "schema_version": ENVLAB_R1_SUBMISSION_SCHEMA,
            "lockbox_id": lockbox_id,
            "attempt_id": cfg.attempt_id,
            "model_label": model_label,
            "qwen3_label": qwen3_label,
            "device_name": device_name,
            "candidate_arm_id": ARM_R1_GEN2_STACKED_EGGLOG_M3_E2,
            "candidate_sha256": sha_arm2,
            "root_arm_id": ARM_R1_GEN0_FROZEN_24L,
            "root_sha256": sha_arm0,
            "arms": [
                build_arm_submission_json(
                    ARM_R1_GEN0_FROZEN_24L,
                    &sha_arm0,
                    0,
                    arm0_ret_pass,
                    eval_ret.len(),
                    &arm0_items,
                    &blind_tasks,
                    &no_qwen3,
                    &arm0_bc,
                ),
                build_arm_submission_json(
                    ARM_R1_GEN1_EGGLOG_M3_E1,
                    &sha_arm1,
                    gen1_updates,
                    arm1_ret_pass,
                    eval_ret.len(),
                    &arm1_items,
                    &blind_tasks,
                    &no_qwen3,
                    &arm1_bc,
                ),
                build_arm_submission_json(
                    ARM_R1_GEN2_STACKED_EGGLOG_M3_E2,
                    &sha_arm2,
                    gen2_updates,
                    arm2_ret_pass,
                    eval_ret.len(),
                    &arm2_items,
                    &blind_tasks,
                    &no_qwen3,
                    &arm2_bc,
                ),
                build_arm_submission_json(
                    ARM_R1_GEN2_1FORM_ABLATION,
                    &sha_arm3,
                    ablation_updates,
                    arm3_ret_pass,
                    eval_ret.len(),
                    &arm3_items,
                    &blind_tasks,
                    &no_qwen3,
                    &arm3_bc,
                ),
                build_arm_submission_json(
                    ARM_R1_GEN2_QUAD_HYBRID_QWEN3,
                    &sha_arm4,
                    gen2_updates,
                    arm4_ret_pass,
                    eval_ret.len(),
                    &arm4_items,
                    &blind_tasks,
                    &arm4_qwen3_flags,
                    &arm4_bc_stats,
                ),
            ]
        }));
        assert_no_host_local_leaks(&submission_json)?;
        let sub_path = cfg.run_root.join("submission.json");
        fs::write(&sub_path, serde_json::to_string_pretty(&submission_json)? + "\n")?;
        let sub_sha = sha256_file(&sub_path)?;

        let grade_dir = cfg.run_root.join("graded_lockbox");
        if grade_dir.exists() {
            fs::remove_dir_all(&grade_dir)?;
        }
        let g1 = Command::new(envlab_bin)
            .arg("grade-stacked-egglog-rsi-submission")
            .arg("--submission")
            .arg(&sub_path)
            .arg("--lockbox-ledger")
            .arg(ledger_path)
            .arg("--population-dir")
            .arg(pop_dir)
            .arg("--sealed-dir")
            .arg(sealed_dir)
            .arg("--out")
            .arg(&grade_dir)
            .output()
            .with_context(|| "invoke grade-stacked-egglog-rsi-submission (1st)")?;
        if !g1.status.success() {
            bail!(
                "grade-stacked-egglog-rsi-submission failed: {}",
                String::from_utf8_lossy(&g1.stderr)
            );
        }
        if !grade_dir.join("COMPLETE").is_file() {
            bail!("grade-stacked-egglog-rsi-submission missing COMPLETE marker");
        }
        let aggregate_verdict: Value =
            serde_json::from_slice(&fs::read(grade_dir.join("aggregate_verdict.json"))?)?;
        let receipt: Value = serde_json::from_slice(&fs::read(grade_dir.join("receipt.json"))?)?;

        // Mandatory 2nd replay check -> MUST exit rc = 1!
        let replay_dir = cfg.run_root.join("graded_lockbox_replay_attempt");
        if replay_dir.exists() {
            fs::remove_dir_all(&replay_dir)?;
        }
        let g2 = Command::new(envlab_bin)
            .arg("grade-stacked-egglog-rsi-submission")
            .arg("--submission")
            .arg(&sub_path)
            .arg("--lockbox-ledger")
            .arg(ledger_path)
            .arg("--population-dir")
            .arg(pop_dir)
            .arg("--sealed-dir")
            .arg(sealed_dir)
            .arg("--out")
            .arg(&replay_dir)
            .output()
            .with_context(|| "invoke grade-stacked-egglog-rsi-submission (2nd replay check)")?;
        let second_replay_rc = g2.status.code().unwrap_or(-1);
        let second_replay_refused = second_replay_rc == 1 && !replay_dir.exists();
        if !second_replay_refused {
            bail!(
                "single-use lockbox replay check failed: expected rc=1, got rc={second_replay_rc}"
            );
        }

        let total_wall_secs = t_total.elapsed().as_secs_f64();
        let total_optimizer_updates = gen2_updates + ablation_updates;

        let report = sort_json_value(&json!({
            "format": STACKED_EGGLOG_RSI_FORMAT,
            "status": "completed",
            "regime": "sleep_consolidation",
            "alpha_spent": 0.0,
            "teacher_calls": 0,
            "ground_truth_peeking": false,
            "cross_arm_memoization": false,
            "model_label": model_label,
            "qwen3_label": qwen3_label,
            "device_name": device_name,
            "seed": cfg.seed,
            "attempt_id": cfg.attempt_id,
            "lockbox_id": lockbox_id,
            "public_tasks_sha256": pub_sha,
            "submission_sha256": sub_sha,
            "second_replay_exit_code": second_replay_rc,
            "second_replay_refused": second_replay_refused,
            "total_wall_secs": total_wall_secs,
            "gpu_wall_cap_secs": DEFAULT_R1_WALL_CAP_SECS,
            "within_gpu_wall_cap": total_wall_secs <= DEFAULT_R1_WALL_CAP_SECS,
            "issue_149_lora_audit": lora_audit,
            "optimizer_updates": total_optimizer_updates,
            "optimizer_updates_breakdown": {
                "arm_r1_gen0_frozen_24l": 0,
                "arm_r1_gen1_egglog_m3_e1": gen1_updates,
                "arm_r1_gen2_stacked_egglog_m3_e2": gen2_updates,
                "arm_r1_gen2_1form_ablation": ablation_updates,
                "arm_r1_gen2_quad_hybrid_qwen3": gen2_updates,
            },
            "growth_and_birth_invariance": {
                "base_layers": base_layers,
                "grown_layers": solver.model().num_layers(),
                "base_params": base_params,
                "total_params_e2": solver.model().total_param_count(),
                "grown_params_e2": solver.model().grown_param_count(),
                "birth_max_abs_logit_diff": gen1_birth_max_abs_logit_diff,
                "gen1_birth_max_abs_logit_diff": gen1_birth_max_abs_logit_diff,
                "gen2_birth_max_abs_logit_diff": gen2_birth_max_abs_logit_diff,
                "post_reset_birth_max_abs_logit_diff": post_reset_birth_max_abs_logit_diff,
                "exact_zero_birth_drift_all_generations": gen1_birth_max_abs_logit_diff == 0.0
                    && gen2_birth_max_abs_logit_diff == 0.0
                    && post_reset_birth_max_abs_logit_diff == 0.0,
            },
            "retention_verification": {
                "eval_retention_total": eval_ret.len(),
                "arm_r1_gen0_frozen_24l": {"pass": arm0_ret_pass, "regressions": 0},
                "arm_r1_gen1_egglog_m3_e1": {"pass": arm1_ret_pass, "regressions": arm1_ret_reg},
                "arm_r1_gen2_stacked_egglog_m3_e2": {"pass": arm2_ret_pass, "regressions": arm2_ret_reg, "max_ret_gate": arm2_ret_max_gate},
                "arm_r1_gen2_1form_ablation": {"pass": arm3_ret_pass, "regressions": arm3_ret_reg},
                "arm_r1_gen2_quad_hybrid_qwen3": {"pass": arm4_ret_pass, "regressions": arm4_ret_reg},
                "all_generations_zero_regression": arm1_ret_reg == 0 && arm2_ret_reg == 0 && arm3_ret_reg == 0 && arm4_ret_reg == 0,
            },
            "self_play_unlock_telemetry": {
                "dev_tier1_total": dev_t1.len(),
                "dev_tier2_total": dev_t2.len(),
                "gen0_dev_tier1_solved": gen0_dev_tier1_solved,
                "gen0_dev_tier2_solved": gen0_dev_tier2_solved,
                "gen1_dev_tier2_solved": gen1_dev_tier2_solved,
                "gen1_tier2_net_unlock_over_gen0": gen1_dev_tier2_solved as i64 - gen0_dev_tier2_solved as i64,
                "newly_unlocked_tier2_task_ids": newly_unlocked_tier2_ids,
                "tier1_egglog_m3_forms_extracted": t1_egglog_forms_total,
                "tier1_egglog_cpu_sec": t1_egglog_cpu_sec,
                "tier2_egglog_m3_forms_extracted": t2_egglog_forms_total,
                "tier2_egglog_cpu_sec": t2_egglog_cpu_sec,
                "gen0_dev_wall_sec": gen0_dev_wall,
                "gen1_dev_tier2_wall_sec": gen1_dev2_wall,
            },
            "consolidation_and_routing_diagnostics": {
                "contrastive_router_cosine": router_cos,
                "router_1_lofo_sep": router_fit_1.lofo_sep_score,
                "router_2_lofo_sep": router_fit_2.lofo_sep_score,
                "gen1_expert1_egglog_m3": exp1_m3.diag,
                "gen2_expert2_egglog_m3": exp2_m3.diag,
                "gen2_e2_prompt_locked_sweep": gen2_e2_sweep_log,
                "ablation_expert1_1form": exp1_1f.diag,
                "ablation_expert2_1form": exp2_1f.diag,
                "ablation_e2_prompt_locked_sweep": ab_e2_sweep_log,
            },
            "arm_timings_sec": {
                "arm_r1_gen0_frozen_24l": arm0_wall,
                "arm_r1_gen1_egglog_m3_e1": arm1_wall,
                "arm_r1_gen2_stacked_egglog_m3_e2": arm2_wall,
                "arm_r1_gen2_1form_ablation": arm3_wall,
                "arm_r1_gen2_quad_hybrid_qwen3": arm4_wall,
                "qwen3_load_sec": qwen3_load_sec,
                "qwen3_escalations": escalated_indices.len(),
                "qwen3_rescued_public_checks": qwen3_rescued_public,
            },
            "suite_hygiene": hygiene,
            "blind_lockbox_aggregate_verdict": aggregate_verdict,
            "blind_lockbox_receipt": receipt,
        }));

        assert_no_host_local_leaks(&report)?;
        let out_path = cfg.run_root.join(STACKED_EGGLOG_RSI_RESULTS_FILE);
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
    fn default_off_contract_holds() {
        let cfg = StackedEgglogRsiConfig::default();
        assert!(!cfg.enabled);
        let rep = run_stacked_egglog_rsi(&cfg).expect("disabled report");
        assert_eq!(rep["status"], "disabled_default_off");
        assert_eq!(rep["alpha_spent"], 0.0);
        assert_eq!(rep["teacher_calls"], 0);
        assert_eq!(rep["optimizer_updates"], 0);
        assert_eq!(rep["ground_truth_peeking"], false);
        assert_eq!(rep["cross_arm_memoization"], false);
    }

    #[test]
    fn r1_dev_suites_zero_overlap_and_egglog_m3_verified() {
        let t1 = build_r1_dev_tier1_suite(DEFAULT_R1_SEED);
        let t2 = build_r1_dev_tier2_suite(DEFAULT_R1_SEED);
        let dev_ret = build_dev_retention_anchors();
        let eval_ret = build_eval_retention_probes();
        assert_eq!(t1.len(), 12);
        assert_eq!(t2.len(), 12);
        let hygiene =
            verify_r1_suite_hygiene(&t1, &t2, &dev_ret, &eval_ret, None).expect("hygiene pass");
        assert_eq!(hygiene["all_reference_dsl_verified"], true);
        assert_eq!(hygiene["all_dev_m3_egglog_forms_verified"], 72);
        assert_eq!(hygiene["prior_e2_e3_y7_family_overlap"], 0);
        assert_eq!(hygiene["dev_retention_overlap"], 0);
    }

    #[test]
    fn r1_egglog_bytecode_compression_preserves_semantics() {
        let t1 = build_r1_dev_tier1_suite(DEFAULT_R1_SEED);
        for task in &t1 {
            let parsed = parse_prompt_problem(&task.prompt).unwrap();
            let full = format!(
                "fn solve({}) {{\n    {}",
                parsed.param_names.join(", "),
                task.reference_dsl
            );
            let ast = parse_dsl_program(&full).unwrap();
            let (raw_bc, opt_bc, prog) = egglog_compress_verified_ast(
                &ast,
                &parsed.param_names,
                &parsed.public_checks,
                &task.task_id,
            );
            assert!(raw_bc > 0);
            assert!(opt_bc <= raw_bc);
            let (hp, ht) = eval_hidden_vm_tests(&prog, &task.hidden_vm_tests);
            assert_eq!(hp, ht);
        }
    }

    #[test]
    fn stripped_public_tasks_firewall_rejects_leaks() {
        let leaky = json!({
            "schema_version": ENVLAB_R1_PUBLIC_SCHEMA,
            "lockbox_id": "envlab-stacked-egglog-rsi-lockbox-v1",
            "tasks": [{
                "task_id": "t0",
                "cohort_index": 0,
                "episode_index": 0,
                "prompt": "x",
                "expected": {"answer": 42}
            }]
        });
        assert!(verify_stripped_r1_public_tasks(&leaky).is_err());
    }
}

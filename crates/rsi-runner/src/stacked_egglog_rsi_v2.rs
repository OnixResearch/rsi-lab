#![forbid(unsafe_code)]
//! Wave R2: True Non-Saturated Monotone Stacked Multi-Generation Self-Improvement
//! (`Gen-0 < Gen-1 < Gen-2`) Using Pure-Prose Specs + Precedence-Aware Egglog `M = 3` Sleep
//! Consolidation on Blind Single-Use External Lockbox `envlab-stacked-egglog-rsi-lockbox-v2`.
//!
//! Scientific architecture (fixing Wave R1's inline-formula ceiling saturation):
//! - **Pure Natural-Language Prose Specs (`0` inline code formulas in `Rule:` lines!):**
//!   Programmatically verified by `verify_pure_prose_rule_no_inline_formulas` across ALL DEV
//!   and exported blind lockbox tasks, with preserved 2/4-space nested `If:`/`Else if:`/`Else:`/
//!   `Repeat ...:` indentation.
//! - **Gen-0 (`24L` frozen `RWKV7-G1j-1.5B`):** Non-saturated on pure-prose Tier-1 (`DEV_T1`) and
//!   heavily challenged on pure-prose multi-stage stateful loop Tier-2 (`DEV_T2`). Evaluated blind
//!   on all `48` stripped lockbox tasks (`arm_r2_gen0_frozen_24l`).
//! - **Gen-0 -> Gen-1 (`24L -> 26L`, `E = 1`, exact `0.0` birth drift, `3` updates):**
//!   Expands `Gen-0`'s OWN live verified Tier-1 pure-prose DEV programs via CPU precedence-aware
//!   Egglog `M = 3` equivalence (`0` teacher calls), consolidates Expert 1 (`1` nullspace-orthogonal
//!   channel-mix expert + `2` sparse Woodbury/Cholesky `lm_head` updates, `12/12` retention),
//!   and evaluates blind (`arm_r2_gen1_egglog_m3_e1`).
//! - **Gen-1 Tier-2 DEV Self-Play & Gen-1 -> Gen-2 (`26L`, `E = 1 -> E = 2`, exact `0.0` birth
//!   drift on adding Expert 2, `3` updates):** `Gen-1` ITSELF attempts harder Tier-2 pure-prose
//!   stateful loop DEV tasks (`dev_max_candidates = 3`, public checks ONLY, logging
//!   `gen0_dev_tier2_solved` vs `gen1_dev_tier2_solved`), expands `Gen-1`'s OWN live Tier-2
//!   discoveries via CPU Egglog `M = 3`, consolidates Expert 2, fits DEV-only 2-way contrastive
//!   LOFO prompt-locked routers + `RoutedLmHeadDeltas`, verifies `12/12` retention, and evaluates
//!   blind (`arm_r2_gen2_stacked_egglog_m3_e2`).
//! - **Matched `Gen-2 1-form` Ablation (`arm_r2_gen2_1form_ablation`):** Exact same `26L`, `E = 2`
//!   architecture, exact same `3 + 3 = 6` updates, exact same `Gen-0` Tier-1 & `Gen-1` Tier-2
//!   verified DEV corpus, WITHOUT Egglog `M = 3` expansion (`M = 1` single natural form).
//! - **Quad-Hybrid (`arm_r2_gen2_quad_hybrid_qwen3`):** Fresh `Gen-2` pass (`0` cross-arm
//!   memoization, `0` GT peeking) with public-check gating -> check-failed tasks ONLY escalate
//!   to frozen `Qwen3-8B` -> live Egglog bytecode compression on every accepted program.
//! - **Blind Single-Use Grading:** Submits ONCE to `environment-lab grade-stacked-egglog-rsi-v2-submission`,
//!   reads ONLY `aggregate_verdict.json` + `receipt.json`, and verifies 2nd replay exits `rc = 1`.
//!
//! Governance & Hygiene:
//! - Strictly default-off (`--enable-experiment`), `regime = "sleep_consolidation"`,
//!   `alpha_spent = 0.0`, `teacher_calls = 0`, exact `optimizer_updates` logged per generation,
//!   `ground_truth_peeking = false`, `cross_arm_memoization = false`, `total_wall_secs <= 1,450s`,
//!   `0` host-local paths/IPs in code or saved JSON reports.

use crate::autonomous_loop::assert_writable_autonomous_loop_dir;
use crate::backend::sort_json_value;
#[cfg(feature = "cuda")]
use crate::egglog_skills::assert_no_host_local_leaks;
use crate::egglog_skills::{
    DslStmt, EgglogTask, SplitMix64, compile_ast_to_bytecode, egglog_optimize_program,
    eval_hidden_vm_tests, parse_dsl_program, verify_bytecode_on_checks,
};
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

pub const STACKED_EGGLOG_RSI_V2_FORMAT: &str = "rwkv-clm-stacked-egglog-rsi-v2/1";
pub const STACKED_EGGLOG_RSI_V2_RESULTS_FILE: &str = "WAVE_R2_STACKED_EGGLOG_V2_RESULTS.json";
pub const ENVLAB_R2_PUBLIC_SCHEMA: &str = "environment-lab.stacked-egglog-rsi-v2-public-tasks.v1";
pub const ENVLAB_R2_SUBMISSION_SCHEMA: &str = "environment-lab.stacked-egglog-rsi-v2-submission.v1";

pub const DEFAULT_R2_ROOT: &str = "runs/wave-r2/20261128-stacked-egglog-rsi-v2";
pub const DEFAULT_R2_SEED: u64 = 20_261_129_202;
pub const DEFAULT_R2_MAX_CANDIDATES: usize = 2;
pub const DEFAULT_R2_DEV_MAX_CANDIDATES: usize = 3;
pub const DEFAULT_R2_MAX_NEW_TOKENS: usize = 192;
pub const DEFAULT_R2_QWEN3_MAX_NEW_TOKENS: usize = 320;
pub const DEFAULT_R2_EXPERT_HIDDEN_DIM: usize = 256;
pub const DEFAULT_R2_WALL_CAP_SECS: f64 = 1_450.0;
pub const DEFAULT_R2_ATTEMPT_ID: &str = "wave-r2-stacked-egglog-rsi-v2";

pub const ARM_R2_GEN0_FROZEN_24L: &str = "arm_r2_gen0_frozen_24l";
pub const ARM_R2_GEN1_EGGLOG_M3_E1: &str = "arm_r2_gen1_egglog_m3_e1";
pub const ARM_R2_GEN2_STACKED_EGGLOG_M3_E2: &str = "arm_r2_gen2_stacked_egglog_m3_e2";
pub const ARM_R2_GEN2_1FORM_ABLATION: &str = "arm_r2_gen2_1form_ablation";
pub const ARM_R2_GEN2_QUAD_HYBRID_QWEN3: &str = "arm_r2_gen2_quad_hybrid_qwen3";

/// Prior E2/E3/Y7/R1/R2-lockbox family names to prove programmatic 0% overlap with Wave R2 DEV.
const PRIOR_ALL_FAMILIES_R2: [&str; 40] = [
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
    "r1_dev1_shift_payroll",
    "r1_dev1_hopper_sacks",
    "r1_dev1_tiered_dividend",
    "r1_dev1_freight_rebate",
    "r1_dev2_kiln_cycle_surcharge",
    "r1_dev2_basin_decay_loop",
    "r1_dev2_turbine_loop_discount",
    "r1_dev2_battery_cycle_tariff",
    "r1_lock_t1_port_container_tariff",
    "r1_lock_t1_substation_load_bill",
    "r1_lock_t2_thermal_vault_schedule",
    "r1_lock_t2_reservoir_decay_ledger",
    "r2_lock_t1_maritime_berth_tariff",
    "r2_lock_t1_orbital_cargo_rebate",
    "r2_lock_t2_cryo_chamber_regulator",
    "r2_lock_t2_aquifer_recharge_ledger",
];

const FORBIDDEN_RULE_CODE_TOKENS: [&str; 22] = [
    " = ", " + ", " - ", " * ", " / ", " % ", "min(", "max(", "clamp(", "abs(", "{", "}", "<=",
    ">=", "==", "!=", " < ", " > ", "..", ":=", "+=", "-=",
];

/// Programmatically verify that `Rule:` uses strictly pure natural-language English prose with
/// ZERO inline code formulas or operator expressions.
pub fn verify_pure_prose_rule_no_inline_formulas(task_id: &str, prompt: &str) -> Result<()> {
    let mut in_rule = false;
    let mut rule_lines = 0usize;
    for (idx, raw) in prompt.lines().enumerate() {
        let trimmed = raw.trim();
        if trimmed == "Rule:" || trimmed.starts_with("Rule:") {
            in_rule = true;
            let rest = trimmed.strip_prefix("Rule:").unwrap_or("").trim();
            if !rest.is_empty() {
                rule_lines += 1;
                for bad in FORBIDDEN_RULE_CODE_TOKENS {
                    if rest.contains(bad) {
                        bail!(
                            "task `{task_id}` line {} contains forbidden inline formula token `{bad}` in Rule",
                            idx + 1
                        );
                    }
                }
            }
            continue;
        }
        if in_rule {
            if trimmed.starts_with("Public check ")
                || trimmed.starts_with("Target query:")
                || trimmed.starts_with("Return the exact integer answer")
            {
                break;
            }
            if trimmed.is_empty() {
                continue;
            }
            rule_lines += 1;
            let body = trimmed
                .strip_prefix("- ")
                .or_else(|| trimmed.strip_prefix("* "))
                .unwrap_or(trimmed);
            for bad in FORBIDDEN_RULE_CODE_TOKENS {
                if body.contains(bad) {
                    bail!(
                        "task `{task_id}` line {} contains forbidden inline formula token `{bad}` in Rule: `{body}`",
                        idx + 1
                    );
                }
            }
        }
    }
    if rule_lines == 0 {
        bail!("task `{task_id}` missing Rule section");
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Configuration & Default-Off Contract
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StackedEgglogRsiV2Config {
    pub enabled: bool,
    pub calibrate_dev_only: bool,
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

impl Default for StackedEgglogRsiV2Config {
    fn default() -> Self {
        Self {
            enabled: false,
            calibrate_dev_only: false,
            run_root: PathBuf::from(DEFAULT_R2_ROOT),
            envlab_bin: None,
            population_dir: None,
            sealed_dir: None,
            lockbox_ledger: None,
            rwkv7_dir: None,
            qwen3_dir: None,
            max_rwkv7_layers: None,
            max_qwen3_layers: None,
            require_cuda: true,
            attempt_id: DEFAULT_R2_ATTEMPT_ID.into(),
            seed: DEFAULT_R2_SEED,
            max_candidates: DEFAULT_R2_MAX_CANDIDATES,
            dev_max_candidates: DEFAULT_R2_DEV_MAX_CANDIDATES,
            max_new_tokens: DEFAULT_R2_MAX_NEW_TOKENS,
            qwen3_max_new_tokens: DEFAULT_R2_QWEN3_MAX_NEW_TOKENS,
            expert_hidden_dim: DEFAULT_R2_EXPERT_HIDDEN_DIM,
        }
    }
}

pub fn disabled_report_r2() -> Value {
    sort_json_value(&json!({
        "format": STACKED_EGGLOG_RSI_V2_FORMAT,
        "status": "disabled_default_off",
        "enabled": false,
        "regime": "sleep_consolidation",
        "alpha_spent": 0.0,
        "teacher_calls": 0,
        "optimizer_updates": 0,
        "ground_truth_peeking": false,
        "cross_arm_memoization": false,
        "message": "Wave R2 stacked-egglog-rsi-v2 is strictly default-off; pass --enable-experiment to execute."
    }))
}

// ---------------------------------------------------------------------------
// Strictly Stripped Blind Lockbox Public Task Parser (`v2`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct BlindR2Task {
    pub task_id: String,
    pub cohort_index: usize,
    pub episode_index: usize,
    pub prompt: String,
}

pub fn verify_stripped_r2_public_tasks(doc: &Value) -> Result<Vec<BlindR2Task>> {
    let obj = doc
        .as_object()
        .ok_or_else(|| anyhow::anyhow!("public_tasks must be a JSON object"))?;
    if obj.get("schema_version").and_then(Value::as_str) != Some(ENVLAB_R2_PUBLIC_SCHEMA) {
        bail!("unexpected v2 public_tasks schema_version (expected {ENVLAB_R2_PUBLIC_SCHEMA})");
    }
    for forbidden in [
        "sealed_contracts",
        "contracts",
        "expected_answer",
        "hidden_vm_tests",
    ] {
        if obj.contains_key(forbidden) {
            bail!("leakage firewall: forbidden top-level key `{forbidden}` in public_tasks");
        }
    }
    let tasks = obj
        .get("tasks")
        .and_then(Value::as_array)
        .ok_or_else(|| anyhow::anyhow!("public_tasks missing `tasks` array"))?;
    if tasks.len() != 48 {
        bail!("expected 48 blind v2 lockbox tasks, got {}", tasks.len());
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
        verify_pure_prose_rule_no_inline_formulas(&task_id, &prompt)?;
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
        out.push(BlindR2Task {
            task_id,
            cohort_index,
            episode_index,
            prompt,
        });
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Brand-New Wave R2 Pure-Prose DEV Suites (Tier-1 = 16 tasks, Tier-2 = 16 tasks)
// ZERO inline formulas in `Rule:` lines, preserved nested indentation, 0% overlap!
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn eval_r2_dev1_cloud_tier_invoice(
    usage_gb: i64,
    free_gb: i64,
    cap_tier: i64,
    low_px: i64,
    high_px: i64,
    floor_fee: i64,
    max_fee: i64,
) -> i64 {
    let bill_gb = (usage_gb - free_gb).max(0);
    let raw = if bill_gb <= cap_tier {
        bill_gb * low_px
    } else {
        cap_tier * low_px + (bill_gb - cap_tier) * high_px
    };
    raw.max(floor_fee).min(max_fee)
}

#[allow(clippy::too_many_arguments)]
fn eval_r2_dev1_crate_dispatch_rebate(
    items: i64,
    crate_lim: i64,
    item_wt: i64,
    tare_wt: i64,
    wt_fee: i64,
    crate_fee: i64,
    cut_pct: i64,
) -> i64 {
    let crates = (items + crate_lim - 1) / crate_lim;
    let total_wt = items * item_wt + crates * tare_wt;
    let gross = total_wt * wt_fee + crates * crate_fee;
    gross - (gross * cut_pct) / 100
}

#[allow(clippy::too_many_arguments)]
fn eval_r2_dev1_progressive_toll_bracket(
    miles: i64,
    band_a: i64,
    band_b: i64,
    rate_a: i64,
    rate_b: i64,
    rate_c: i64,
    toll_bonus: i64,
    cap_toll: i64,
) -> i64 {
    let base = if miles <= band_a {
        miles * rate_a
    } else if miles <= band_b {
        band_a * rate_a + (miles - band_a) * rate_b
    } else {
        band_a * rate_a + (band_b - band_a) * rate_b + (miles - band_b) * rate_c + toll_bonus
    };
    base.min(cap_toll)
}

#[allow(clippy::too_many_arguments)]
fn eval_r2_dev1_broker_payout_band(
    gross_rev: i64,
    exempt_rev: i64,
    split_mark: i64,
    pct_lo: i64,
    pct_hi: i64,
    min_pay: i64,
    max_pay: i64,
    flat_adj: i64,
) -> i64 {
    let elig = (gross_rev - exempt_rev).max(0);
    let comm = if elig <= split_mark {
        (elig * pct_lo) / 100
    } else {
        (split_mark * pct_lo) / 100 + ((elig - split_mark) * pct_hi) / 100
    };
    (comm + flat_adj).max(min_pay).min(max_pay)
}

pub fn build_r2_dev_tier1_suite(seed: u64) -> Vec<EgglogTask> {
    let mut rng = SplitMix64::new(seed ^ 0xB201_0001_2026_1129);
    let mut tasks = Vec::with_capacity(16);

    for idx in 0..4usize {
        let split = if idx < 3 { "dev_train" } else { "dev_val" };

        // 1. r2_dev1_cloud_tier_invoice
        let free_gb = rng.range_i64(40, 120);
        let cap_tier = rng.range_i64(140, 340);
        let usage_gb = if idx % 2 == 0 {
            free_gb + cap_tier + rng.range_i64(60, 360)
        } else {
            free_gb + rng.range_i64(30, cap_tier - 10)
        };
        let low_px = rng.range_i64(7, 18);
        let high_px = low_px + rng.range_i64(8, 22);
        let raw = eval_r2_dev1_cloud_tier_invoice(
            usage_gb,
            free_gb,
            cap_tier,
            low_px,
            high_px,
            0,
            i64::MAX / 4,
        );
        let floor_fee = rng.range_i64(250, 750);
        let max_fee = if idx % 2 == 0 {
            (raw - rng.range_i64(120, 900)).max(floor_fee + 250)
        } else {
            raw + rng.range_i64(350, 1_600)
        };
        let exp = eval_r2_dev1_cloud_tier_invoice(
            usage_gb, free_gb, cap_tier, low_px, high_px, floor_fee, max_fee,
        );
        let c1 = (15, 20, 60, 10, 20, 150, 1500);
        let c1o = eval_r2_dev1_cloud_tier_invoice(c1.0, c1.1, c1.2, c1.3, c1.4, c1.5, c1.6);
        let c2 = (70, 20, 60, 10, 20, 150, 1500);
        let c2o = eval_r2_dev1_cloud_tier_invoice(c2.0, c2.1, c2.2, c2.3, c2.4, c2.5, c2.6);
        let c3 = (130, 20, 60, 10, 20, 150, 1200);
        let c3o = eval_r2_dev1_cloud_tier_invoice(c3.0, c3.1, c3.2, c3.3, c3.4, c3.5, c3.6);
        tasks.push(EgglogTask {
            task_id: format!("r2_dev1_cloud_tier_invoice_{idx:02}"),
            split: split.into(),
            family: "r2_dev1_cloud_tier_invoice".into(),
            prompt: format!(
                "Compute the bounded two-tier cloud storage invoice with free allowance (exact integer).\n\
                 Given integer inputs: usage_gb, free_gb, cap_tier, low_px, high_px, floor_fee, max_fee.\n\
                 Rule:\n\
                 - First compute chargeable usage:\n  \
                   - If usage_gb is strictly greater than free_gb:\n    \
                     - Set chargeable usage to usage_gb minus free_gb.\n  \
                   - Else:\n    \
                     - Set chargeable usage to zero.\n\
                 - Next compute raw charge across two usage tiers:\n  \
                   - If chargeable usage is at most cap_tier:\n    \
                     - Set raw charge to chargeable usage multiplied by low_px.\n  \
                   - Else:\n    \
                     - Set raw charge to cap_tier multiplied by low_px, plus the difference of chargeable usage minus cap_tier multiplied by high_px.\n\
                 - Finally, clamp raw charge so it is at least floor_fee and at most max_fee, and return that exact integer.\n\
                 Public check 1: usage_gb = {}, free_gb = {}, cap_tier = {}, low_px = {}, high_px = {}, floor_fee = {}, max_fee = {} => {c1o}\n\
                 Public check 2: usage_gb = {}, free_gb = {}, cap_tier = {}, low_px = {}, high_px = {}, floor_fee = {}, max_fee = {} => {c2o}\n\
                 Public check 3: usage_gb = {}, free_gb = {}, cap_tier = {}, low_px = {}, high_px = {}, floor_fee = {}, max_fee = {} => {c3o}\n\
                 Target query: usage_gb = {usage_gb}, free_gb = {free_gb}, cap_tier = {cap_tier}, low_px = {low_px}, high_px = {high_px}, floor_fee = {floor_fee}, max_fee = {max_fee}.\n\
                 Return the exact integer answer for the target query.",
                c1.0, c1.1, c1.2, c1.3, c1.4, c1.5, c1.6,
                c2.0, c2.1, c2.2, c2.3, c2.4, c2.5, c2.6,
                c3.0, c3.1, c3.2, c3.3, c3.4, c3.5, c3.6,
            ),
            expected_answer: exp,
            hidden_vm_tests: vec![
                (vec![(free_gb - 10).max(1), free_gb, cap_tier, low_px, high_px, floor_fee, max_fee], eval_r2_dev1_cloud_tier_invoice((free_gb - 10).max(1), free_gb, cap_tier, low_px, high_px, floor_fee, max_fee)),
                (vec![free_gb + cap_tier / 2, free_gb, cap_tier, low_px, high_px, floor_fee, max_fee], eval_r2_dev1_cloud_tier_invoice(free_gb + cap_tier / 2, free_gb, cap_tier, low_px, high_px, floor_fee, max_fee)),
                (vec![free_gb + cap_tier * 2, free_gb, cap_tier, low_px, high_px, floor_fee, max_fee], eval_r2_dev1_cloud_tier_invoice(free_gb + cap_tier * 2, free_gb, cap_tier, low_px, high_px, floor_fee, max_fee)),
                (vec![free_gb + cap_tier, free_gb, cap_tier, low_px, high_px, floor_fee, max_fee], eval_r2_dev1_cloud_tier_invoice(free_gb + cap_tier, free_gb, cap_tier, low_px, high_px, floor_fee, max_fee)),
                (vec![usage_gb, free_gb, cap_tier, low_px, high_px, floor_fee, max_fee], exp),
            ],
            reference_dsl: "bill_gb = max(0, usage_gb - free_gb)\n    raw = 0\n    if bill_gb <= cap_tier {\n        raw = bill_gb * low_px\n    } else {\n        raw = cap_tier * low_px + (bill_gb - cap_tier) * high_px\n    }\n    return clamp(raw, floor_fee, max_fee)\n}".into(),
        });

        // 2. r2_dev1_crate_dispatch_rebate
        let crate_lim = rng.range_i64(11, 29);
        let items = rng.range_i64(110, 680);
        let item_wt = rng.range_i64(8, 26);
        let tare_wt = rng.range_i64(80, 260);
        let wt_fee = rng.range_i64(3, 12);
        let crate_fee = rng.range_i64(100, 380);
        let cut_pct = rng.range_i64(6, 21);
        let exp = eval_r2_dev1_crate_dispatch_rebate(
            items, crate_lim, item_wt, tare_wt, wt_fee, crate_fee, cut_pct,
        );
        let c1 = (11, 5, 4, 10, 2, 15, 10);
        let c1o = eval_r2_dev1_crate_dispatch_rebate(c1.0, c1.1, c1.2, c1.3, c1.4, c1.5, c1.6);
        let c2 = (10, 5, 6, 10, 3, 20, 15);
        let c2o = eval_r2_dev1_crate_dispatch_rebate(c2.0, c2.1, c2.2, c2.3, c2.4, c2.5, c2.6);
        let c3 = (1, 5, 6, 12, 3, 25, 12);
        let c3o = eval_r2_dev1_crate_dispatch_rebate(c3.0, c3.1, c3.2, c3.3, c3.4, c3.5, c3.6);
        tasks.push(EgglogTask {
            task_id: format!("r2_dev1_crate_dispatch_rebate_{idx:02}"),
            split: split.into(),
            family: "r2_dev1_crate_dispatch_rebate".into(),
            prompt: format!(
                "Compute the warehouse crate dispatch invoice after percentage rebate (exact integer).\n\
                 Given integer inputs: items, crate_lim, item_wt, tare_wt, wt_fee, crate_fee, cut_pct.\n\
                 Rule:\n\
                 - First compute the whole crate count by taking items plus crate_lim minus one, then dividing by crate_lim using truncated integer division.\n\
                 - Compute total loaded weight as items multiplied by item_wt, plus the crate count multiplied by tare_wt.\n\
                 - Compute gross charge as total loaded weight multiplied by wt_fee, plus the crate count multiplied by crate_fee.\n\
                 - Compute the rebate by multiplying gross charge by cut_pct first and then dividing that product by one hundred using truncated integer division, and return gross charge minus that rebate.\n\
                 Public check 1: items = {}, crate_lim = {}, item_wt = {}, tare_wt = {}, wt_fee = {}, crate_fee = {}, cut_pct = {} => {c1o}\n\
                 Public check 2: items = {}, crate_lim = {}, item_wt = {}, tare_wt = {}, wt_fee = {}, crate_fee = {}, cut_pct = {} => {c2o}\n\
                 Public check 3: items = {}, crate_lim = {}, item_wt = {}, tare_wt = {}, wt_fee = {}, crate_fee = {}, cut_pct = {} => {c3o}\n\
                 Target query: items = {items}, crate_lim = {crate_lim}, item_wt = {item_wt}, tare_wt = {tare_wt}, wt_fee = {wt_fee}, crate_fee = {crate_fee}, cut_pct = {cut_pct}.\n\
                 Return the exact integer answer for the target query.",
                c1.0, c1.1, c1.2, c1.3, c1.4, c1.5, c1.6,
                c2.0, c2.1, c2.2, c2.3, c2.4, c2.5, c2.6,
                c3.0, c3.1, c3.2, c3.3, c3.4, c3.5, c3.6,
            ),
            expected_answer: exp,
            hidden_vm_tests: vec![
                (vec![crate_lim * 3, crate_lim, item_wt, tare_wt, wt_fee, crate_fee, 11], eval_r2_dev1_crate_dispatch_rebate(crate_lim * 3, crate_lim, item_wt, tare_wt, wt_fee, crate_fee, 11)),
                (vec![crate_lim * 3 + 1, crate_lim, item_wt, tare_wt, wt_fee, crate_fee, 17], eval_r2_dev1_crate_dispatch_rebate(crate_lim * 3 + 1, crate_lim, item_wt, tare_wt, wt_fee, crate_fee, 17)),
                (vec![1, crate_lim, item_wt, tare_wt, wt_fee, crate_fee, 13], eval_r2_dev1_crate_dispatch_rebate(1, crate_lim, item_wt, tare_wt, wt_fee, crate_fee, 13)),
                (vec![crate_lim * 5 + 4, crate_lim, item_wt, tare_wt, wt_fee, crate_fee, 9], eval_r2_dev1_crate_dispatch_rebate(crate_lim * 5 + 4, crate_lim, item_wt, tare_wt, wt_fee, crate_fee, 9)),
                (vec![items, crate_lim, item_wt, tare_wt, wt_fee, crate_fee, cut_pct], exp),
            ],
            reference_dsl: "crates = (items + crate_lim - 1) / crate_lim\n    total_wt = items * item_wt + crates * tare_wt\n    gross = total_wt * wt_fee + crates * crate_fee\n    return gross - (gross * cut_pct) / 100\n}".into(),
        });

        // 3. r2_dev1_progressive_toll_bracket
        let band_a = rng.range_i64(50, 140);
        let band_b = band_a + rng.range_i64(80, 210);
        let miles = match idx % 3 {
            0 => rng.range_i64(15, band_a),
            1 => rng.range_i64(band_a + 10, band_b),
            _ => band_b + rng.range_i64(30, 220),
        };
        let rate_a = rng.range_i64(3, 10);
        let rate_b = rate_a + rng.range_i64(4, 12);
        let rate_c = rate_b + rng.range_i64(5, 14);
        let toll_bonus = rng.range_i64(90, 320);
        let raw_t = eval_r2_dev1_progressive_toll_bracket(
            miles,
            band_a,
            band_b,
            rate_a,
            rate_b,
            rate_c,
            toll_bonus,
            i64::MAX / 4,
        );
        let cap_toll = if idx % 2 == 0 {
            (raw_t - rng.range_i64(50, 350)).max(200)
        } else {
            raw_t + rng.range_i64(180, 750)
        };
        let exp = eval_r2_dev1_progressive_toll_bracket(
            miles, band_a, band_b, rate_a, rate_b, rate_c, toll_bonus, cap_toll,
        );
        let c1 = (40, 60, 140, 4, 8, 12, 100, 2000);
        let c1o = eval_r2_dev1_progressive_toll_bracket(c1.0, c1.1, c1.2, c1.3, c1.4, c1.5, c1.6, c1.7);
        let c2 = (100, 60, 140, 4, 8, 12, 100, 2000);
        let c2o = eval_r2_dev1_progressive_toll_bracket(c2.0, c2.1, c2.2, c2.3, c2.4, c2.5, c2.6, c2.7);
        let c3 = (180, 60, 140, 4, 8, 12, 100, 1200);
        let c3o = eval_r2_dev1_progressive_toll_bracket(c3.0, c3.1, c3.2, c3.3, c3.4, c3.5, c3.6, c3.7);
        tasks.push(EgglogTask {
            task_id: format!("r2_dev1_progressive_toll_bracket_{idx:02}"),
            split: split.into(),
            family: "r2_dev1_progressive_toll_bracket".into(),
            prompt: format!(
                "Compute the capped three-bracket progressive highway freight toll (exact integer).\n\
                 Given integer inputs: miles, band_a, band_b, rate_a, rate_b, rate_c, toll_bonus, cap_toll.\n\
                 Rule:\n\
                 - Compute base toll across three progressive mileage brackets:\n  \
                   - If miles is at most band_a:\n    \
                     - Set base toll to miles multiplied by rate_a.\n  \
                   - Else if miles is at most band_b:\n    \
                     - Set base toll to band_a multiplied by rate_a, plus the mileage above band_a multiplied by rate_b.\n  \
                   - Else:\n    \
                     - Set base toll to band_a multiplied by rate_a, plus the span between band_a and band_b multiplied by rate_b, plus the mileage above band_b multiplied by rate_c, plus toll_bonus.\n\
                 - Finally, return the smaller of base toll and cap_toll.\n\
                 Public check 1: miles = {}, band_a = {}, band_b = {}, rate_a = {}, rate_b = {}, rate_c = {}, toll_bonus = {}, cap_toll = {} => {c1o}\n\
                 Public check 2: miles = {}, band_a = {}, band_b = {}, rate_a = {}, rate_b = {}, rate_c = {}, toll_bonus = {}, cap_toll = {} => {c2o}\n\
                 Public check 3: miles = {}, band_a = {}, band_b = {}, rate_a = {}, rate_b = {}, rate_c = {}, toll_bonus = {}, cap_toll = {} => {c3o}\n\
                 Target query: miles = {miles}, band_a = {band_a}, band_b = {band_b}, rate_a = {rate_a}, rate_b = {rate_b}, rate_c = {rate_c}, toll_bonus = {toll_bonus}, cap_toll = {cap_toll}.\n\
                 Return the exact integer answer for the target query.",
                c1.0, c1.1, c1.2, c1.3, c1.4, c1.5, c1.6, c1.7,
                c2.0, c2.1, c2.2, c2.3, c2.4, c2.5, c2.6, c2.7,
                c3.0, c3.1, c3.2, c3.3, c3.4, c3.5, c3.6, c3.7,
            ),
            expected_answer: exp,
            hidden_vm_tests: vec![
                (vec![band_a / 2, band_a, band_b, rate_a, rate_b, rate_c, toll_bonus, cap_toll], eval_r2_dev1_progressive_toll_bracket(band_a / 2, band_a, band_b, rate_a, rate_b, rate_c, toll_bonus, cap_toll)),
                (vec![band_a, band_a, band_b, rate_a, rate_b, rate_c, toll_bonus, cap_toll], eval_r2_dev1_progressive_toll_bracket(band_a, band_a, band_b, rate_a, rate_b, rate_c, toll_bonus, cap_toll)),
                (vec![(band_a + band_b) / 2, band_a, band_b, rate_a, rate_b, rate_c, toll_bonus, cap_toll], eval_r2_dev1_progressive_toll_bracket((band_a + band_b) / 2, band_a, band_b, rate_a, rate_b, rate_c, toll_bonus, cap_toll)),
                (vec![band_b + 120, band_a, band_b, rate_a, rate_b, rate_c, toll_bonus, cap_toll], eval_r2_dev1_progressive_toll_bracket(band_b + 120, band_a, band_b, rate_a, rate_b, rate_c, toll_bonus, cap_toll)),
                (vec![miles, band_a, band_b, rate_a, rate_b, rate_c, toll_bonus, cap_toll], exp),
            ],
            reference_dsl: "base = 0\n    if miles <= band_a {\n        base = miles * rate_a\n    } else if miles <= band_b {\n        base = band_a * rate_a + (miles - band_a) * rate_b\n    } else {\n        base = band_a * rate_a + (band_b - band_a) * rate_b + (miles - band_b) * rate_c + toll_bonus\n    }\n    return min(base, cap_toll)\n}".into(),
        });

        // 4. r2_dev1_broker_payout_band
        let exempt_rev = rng.range_i64(400, 1_100);
        let split_mark = rng.range_i64(700, 2_000);
        let gross_rev = if idx % 2 == 0 {
            exempt_rev + split_mark + rng.range_i64(400, 2_400)
        } else {
            exempt_rev + rng.range_i64(150, split_mark - 50)
        };
        let pct_lo = rng.range_i64(4, 10);
        let pct_hi = pct_lo + rng.range_i64(5, 14);
        let flat_adj = rng.range_i64(25, 110);
        let min_pay = rng.range_i64(80, 210);
        let max_pay = rng.range_i64(420, 980);
        let exp = eval_r2_dev1_broker_payout_band(
            gross_rev, exempt_rev, split_mark, pct_lo, pct_hi, min_pay, max_pay, flat_adj,
        );
        let c1 = (300, 400, 500, 5, 12, 80, 400, 30);
        let c1o = eval_r2_dev1_broker_payout_band(c1.0, c1.1, c1.2, c1.3, c1.4, c1.5, c1.6, c1.7);
        let c2 = (750, 400, 500, 5, 12, 80, 400, 30);
        let c2o = eval_r2_dev1_broker_payout_band(c2.0, c2.1, c2.2, c2.3, c2.4, c2.5, c2.6, c2.7);
        let c3 = (1900, 400, 500, 5, 12, 80, 400, 30);
        let c3o = eval_r2_dev1_broker_payout_band(c3.0, c3.1, c3.2, c3.3, c3.4, c3.5, c3.6, c3.7);
        tasks.push(EgglogTask {
            task_id: format!("r2_dev1_broker_payout_band_{idx:02}"),
            split: split.into(),
            family: "r2_dev1_broker_payout_band".into(),
            prompt: format!(
                "Compute the bounded two-tier broker commission payout with exemption and flat adjustment (exact integer).\n\
                 Given integer inputs: gross_rev, exempt_rev, split_mark, pct_lo, pct_hi, min_pay, max_pay, flat_adj.\n\
                 Rule:\n\
                 - First compute eligible revenue:\n  \
                   - If gross_rev is strictly greater than exempt_rev:\n    \
                     - Set eligible revenue to gross_rev minus exempt_rev.\n  \
                   - Else:\n    \
                     - Set eligible revenue to zero.\n\
                 - Next compute commission across two percentage brackets, multiplying before dividing by one hundred using truncated integer division:\n  \
                   - If eligible revenue is at most split_mark:\n    \
                     - Set commission to the product of eligible revenue and pct_lo, divided by one hundred.\n  \
                   - Else:\n    \
                     - Set commission to the product of split_mark and pct_lo divided by one hundred, plus the product of the excess above split_mark and pct_hi divided by one hundred.\n\
                 - Next add flat_adj to commission to form the total payout, then clamp total payout so it is at least min_pay and at most max_pay, and return that exact integer.\n\
                 Public check 1: gross_rev = {}, exempt_rev = {}, split_mark = {}, pct_lo = {}, pct_hi = {}, min_pay = {}, max_pay = {}, flat_adj = {} => {c1o}\n\
                 Public check 2: gross_rev = {}, exempt_rev = {}, split_mark = {}, pct_lo = {}, pct_hi = {}, min_pay = {}, max_pay = {}, flat_adj = {} => {c2o}\n\
                 Public check 3: gross_rev = {}, exempt_rev = {}, split_mark = {}, pct_lo = {}, pct_hi = {}, min_pay = {}, max_pay = {}, flat_adj = {} => {c3o}\n\
                 Target query: gross_rev = {gross_rev}, exempt_rev = {exempt_rev}, split_mark = {split_mark}, pct_lo = {pct_lo}, pct_hi = {pct_hi}, min_pay = {min_pay}, max_pay = {max_pay}, flat_adj = {flat_adj}.\n\
                 Return the exact integer answer for the target query.",
                c1.0, c1.1, c1.2, c1.3, c1.4, c1.5, c1.6, c1.7,
                c2.0, c2.1, c2.2, c2.3, c2.4, c2.5, c2.6, c2.7,
                c3.0, c3.1, c3.2, c3.3, c3.4, c3.5, c3.6, c3.7,
            ),
            expected_answer: exp,
            hidden_vm_tests: vec![
                (vec![exempt_rev / 2, exempt_rev, split_mark, pct_lo, pct_hi, min_pay, max_pay, flat_adj], eval_r2_dev1_broker_payout_band(exempt_rev / 2, exempt_rev, split_mark, pct_lo, pct_hi, min_pay, max_pay, flat_adj)),
                (vec![exempt_rev + split_mark / 2, exempt_rev, split_mark, pct_lo, pct_hi, min_pay, max_pay, flat_adj], eval_r2_dev1_broker_payout_band(exempt_rev + split_mark / 2, exempt_rev, split_mark, pct_lo, pct_hi, min_pay, max_pay, flat_adj)),
                (vec![exempt_rev + split_mark, exempt_rev, split_mark, pct_lo, pct_hi, min_pay, max_pay, flat_adj], eval_r2_dev1_broker_payout_band(exempt_rev + split_mark, exempt_rev, split_mark, pct_lo, pct_hi, min_pay, max_pay, flat_adj)),
                (vec![exempt_rev + split_mark * 3, exempt_rev, split_mark, pct_lo, pct_hi, min_pay, max_pay, flat_adj], eval_r2_dev1_broker_payout_band(exempt_rev + split_mark * 3, exempt_rev, split_mark, pct_lo, pct_hi, min_pay, max_pay, flat_adj)),
                (vec![gross_rev, exempt_rev, split_mark, pct_lo, pct_hi, min_pay, max_pay, flat_adj], exp),
            ],
            reference_dsl: "elig = max(0, gross_rev - exempt_rev)\n    comm = 0\n    if elig <= split_mark {\n        comm = (elig * pct_lo) / 100\n    } else {\n        comm = (split_mark * pct_lo) / 100 + ((elig - split_mark) * pct_hi) / 100\n    }\n    return clamp(comm + flat_adj, min_pay, max_pay)\n}".into(),
        });
    }

    tasks
}

#[allow(clippy::too_many_arguments)]
fn eval_r2_dev2_furnace_heat_loop(
    temp0: i64,
    cool_step: i64,
    heat_step: i64,
    warn_t: i64,
    vent_drop: i64,
    min_t: i64,
    max_t: i64,
    rounds: i64,
) -> i64 {
    let mut cur = temp0;
    for _ in 0..rounds {
        cur = cur - cool_step + heat_step;
        if cur > warn_t {
            cur -= vent_drop;
        }
        cur = cur.max(min_t).min(max_t);
    }
    if cur >= warn_t {
        cur - min_t + vent_drop
    } else {
        (cur - min_t).max(0)
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_r2_dev2_cistern_decay_dispatch(
    liters0: i64,
    evap_div: i64,
    inflow: i64,
    alert_lvl: i64,
    boost_in: i64,
    hi_lvl: i64,
    cycles: i64,
    fee_pct: i64,
) -> i64 {
    let mut vol = liters0;
    for _ in 0..cycles {
        vol = vol - vol / evap_div + inflow;
        if vol < alert_lvl {
            vol += boost_in;
        }
        vol = vol.max(0).min(hi_lvl);
    }
    vol - (vol * fee_pct) / 100
}

#[allow(clippy::too_many_arguments)]
fn eval_r2_dev2_credit_vault_cycle(
    bal0: i64,
    draw_amt: i64,
    repay_amt: i64,
    lim_bal: i64,
    over_pen: i64,
    rate_pct: i64,
    cap_bal: i64,
    terms: i64,
) -> i64 {
    let mut debt = bal0;
    for _ in 0..terms {
        debt += draw_amt;
        if debt > lim_bal {
            debt += over_pen;
        }
        debt = (debt - repay_amt).max(0);
        debt = (debt + (debt * rate_pct) / 100).min(cap_bal);
    }
    debt
}

#[allow(clippy::too_many_arguments)]
fn eval_r2_dev2_grid_cell_governor(
    soc0: i64,
    drain_u: i64,
    solar_u: i64,
    trig_soc: i64,
    boost_u: i64,
    lo_soc: i64,
    hi_soc: i64,
    steps: i64,
) -> i64 {
    let mut lvl = soc0;
    for _ in 0..steps {
        if lvl > trig_soc {
            lvl -= drain_u;
        } else {
            lvl = lvl + solar_u + boost_u;
        }
        lvl = lvl.max(lo_soc).min(hi_soc);
    }
    if lvl > trig_soc {
        lvl * 2 - lo_soc
    } else {
        lvl + boost_u
    }
}

pub fn build_r2_dev_tier2_suite(seed: u64) -> Vec<EgglogTask> {
    let mut rng = SplitMix64::new(seed ^ 0xB202_0002_2026_1129);
    let mut tasks = Vec::with_capacity(16);

    for idx in 0..4usize {
        let split = if idx < 3 { "dev_train" } else { "dev_val" };

        // 1. r2_dev2_furnace_heat_loop
        let min_t = rng.range_i64(90, 180);
        let max_t = min_t + rng.range_i64(190, 340);
        let warn_t = min_t + rng.range_i64(75, (max_t - min_t) - 45);
        let temp0 = rng.range_i64(min_t, max_t);
        let cool_step = rng.range_i64(18, 65);
        let heat_step = rng.range_i64(25, 85);
        let vent_drop = rng.range_i64(15, 50);
        let rounds = rng.range_i64(4, 9);
        let exp = eval_r2_dev2_furnace_heat_loop(
            temp0, cool_step, heat_step, warn_t, vent_drop, min_t, max_t, rounds,
        );
        let c1 = (150, 15, 40, 180, 25, 90, 260, 4);
        let c1o = eval_r2_dev2_furnace_heat_loop(c1.0, c1.1, c1.2, c1.3, c1.4, c1.5, c1.6, c1.7);
        let c2 = (140, 45, 10, 180, 25, 90, 260, 4);
        let c2o = eval_r2_dev2_furnace_heat_loop(c2.0, c2.1, c2.2, c2.3, c2.4, c2.5, c2.6, c2.7);
        let c3 = (170, 10, 25, 180, 15, 90, 260, 3);
        let c3o = eval_r2_dev2_furnace_heat_loop(c3.0, c3.1, c3.2, c3.3, c3.4, c3.5, c3.6, c3.7);
        tasks.push(EgglogTask {
            task_id: format!("r2_dev2_furnace_heat_loop_{idx:02}"),
            split: split.into(),
            family: "r2_dev2_furnace_heat_loop".into(),
            prompt: format!(
                "Simulate a bounded furnace heating loop with conditional safety venting and post-cycle score (exact integer).\n\
                 Given integer inputs: temp0, cool_step, heat_step, warn_t, vent_drop, min_t, max_t, rounds.\n\
                 Rule:\n\
                 - Start with cur initialized to temp0.\n\
                 Repeat rounds times:\n\
                 - Subtract cool_step from cur and add heat_step.\n\
                 - If cur is strictly greater than warn_t:\n  \
                   - Subtract vent_drop from cur.\n\
                 - Clamp cur so it is at least min_t and at most max_t.\n\
                 After the loop finishes:\n\
                 - If cur is at least warn_t:\n  \
                   - Return cur minus min_t plus vent_drop.\n\
                 - Else:\n  \
                   - Return cur minus min_t, floored at zero.\n\
                 Public check 1: temp0 = {}, cool_step = {}, heat_step = {}, warn_t = {}, vent_drop = {}, min_t = {}, max_t = {}, rounds = {} => {c1o}\n\
                 Public check 2: temp0 = {}, cool_step = {}, heat_step = {}, warn_t = {}, vent_drop = {}, min_t = {}, max_t = {}, rounds = {} => {c2o}\n\
                 Public check 3: temp0 = {}, cool_step = {}, heat_step = {}, warn_t = {}, vent_drop = {}, min_t = {}, max_t = {}, rounds = {} => {c3o}\n\
                 Target query: temp0 = {temp0}, cool_step = {cool_step}, heat_step = {heat_step}, warn_t = {warn_t}, vent_drop = {vent_drop}, min_t = {min_t}, max_t = {max_t}, rounds = {rounds}.\n\
                 Return the exact integer answer for the target query.",
                c1.0, c1.1, c1.2, c1.3, c1.4, c1.5, c1.6, c1.7,
                c2.0, c2.1, c2.2, c2.3, c2.4, c2.5, c2.6, c2.7,
                c3.0, c3.1, c3.2, c3.3, c3.4, c3.5, c3.6, c3.7,
            ),
            expected_answer: exp,
            hidden_vm_tests: vec![
                (vec![min_t, 50, 10, warn_t, vent_drop, min_t, max_t, 5], eval_r2_dev2_furnace_heat_loop(min_t, 50, 10, warn_t, vent_drop, min_t, max_t, 5)),
                (vec![max_t, 10, 60, warn_t, vent_drop, min_t, max_t, 5], eval_r2_dev2_furnace_heat_loop(max_t, 10, 60, warn_t, vent_drop, min_t, max_t, 5)),
                (vec![warn_t, 10, 10, warn_t, vent_drop, min_t, max_t, 3], eval_r2_dev2_furnace_heat_loop(warn_t, 10, 10, warn_t, vent_drop, min_t, max_t, 3)),
                (vec![temp0, cool_step, heat_step, warn_t, vent_drop, min_t, max_t, rounds + 2], eval_r2_dev2_furnace_heat_loop(temp0, cool_step, heat_step, warn_t, vent_drop, min_t, max_t, rounds + 2)),
                (vec![temp0, cool_step, heat_step, warn_t, vent_drop, min_t, max_t, rounds], exp),
            ],
            reference_dsl: "cur = temp0\n    for i in 0..rounds {\n        cur = cur - cool_step + heat_step\n        if cur > warn_t {\n            cur = cur - vent_drop\n        }\n        cur = clamp(cur, min_t, max_t)\n    }\n    if cur >= warn_t {\n        return cur - min_t + vent_drop\n    } else {\n        return max(0, cur - min_t)\n    }\n}".into(),
        });

        // 2. r2_dev2_cistern_decay_dispatch
        let hi_lvl = rng.range_i64(340, 680);
        let alert_lvl = rng.range_i64(120, hi_lvl - 130);
        let liters0 = rng.range_i64(90, hi_lvl);
        let evap_div = rng.range_i64(4, 9);
        let inflow = rng.range_i64(25, 90);
        let boost_in = rng.range_i64(30, 105);
        let cycles = rng.range_i64(4, 9);
        let fee_pct = rng.range_i64(6, 20);
        let exp = eval_r2_dev2_cistern_decay_dispatch(
            liters0, evap_div, inflow, alert_lvl, boost_in, hi_lvl, cycles, fee_pct,
        );
        let c1 = (280, 5, 40, 150, 65, 460, 4, 10);
        let c1o = eval_r2_dev2_cistern_decay_dispatch(c1.0, c1.1, c1.2, c1.3, c1.4, c1.5, c1.6, c1.7);
        let c2 = (110, 4, 15, 150, 75, 460, 4, 15);
        let c2o = eval_r2_dev2_cistern_decay_dispatch(c2.0, c2.1, c2.2, c2.3, c2.4, c2.5, c2.6, c2.7);
        let c3 = (410, 8, 85, 150, 45, 460, 3, 12);
        let c3o = eval_r2_dev2_cistern_decay_dispatch(c3.0, c3.1, c3.2, c3.3, c3.4, c3.5, c3.6, c3.7);
        tasks.push(EgglogTask {
            task_id: format!("r2_dev2_cistern_decay_dispatch_{idx:02}"),
            split: split.into(),
            family: "r2_dev2_cistern_decay_dispatch".into(),
            prompt: format!(
                "Simulate a cistern water volume loop with evaporation decay, conditional booster refill, and post-loop fee (exact integer).\n\
                 Given integer inputs: liters0, evap_div, inflow, alert_lvl, boost_in, hi_lvl, cycles, fee_pct.\n\
                 Rule:\n\
                 - Start with vol initialized to liters0.\n\
                 Repeat cycles times:\n\
                 - First compute evaporation loss as vol divided by evap_div using truncated integer division, subtract that evaporation loss from vol, and then add inflow to vol.\n\
                 - If vol is strictly less than alert_lvl:\n  \
                   - Add boost_in to vol.\n\
                 - Clamp vol so it is at least zero and at most hi_lvl.\n\
                 After the loop finishes:\n\
                 - Compute the fee by multiplying vol by fee_pct first and then dividing that product by one hundred using truncated integer division, and return vol minus that fee.\n\
                 Public check 1: liters0 = {}, evap_div = {}, inflow = {}, alert_lvl = {}, boost_in = {}, hi_lvl = {}, cycles = {}, fee_pct = {} => {c1o}\n\
                 Public check 2: liters0 = {}, evap_div = {}, inflow = {}, alert_lvl = {}, boost_in = {}, hi_lvl = {}, cycles = {}, fee_pct = {} => {c2o}\n\
                 Public check 3: liters0 = {}, evap_div = {}, inflow = {}, alert_lvl = {}, boost_in = {}, hi_lvl = {}, cycles = {}, fee_pct = {} => {c3o}\n\
                 Target query: liters0 = {liters0}, evap_div = {evap_div}, inflow = {inflow}, alert_lvl = {alert_lvl}, boost_in = {boost_in}, hi_lvl = {hi_lvl}, cycles = {cycles}, fee_pct = {fee_pct}.\n\
                 Return the exact integer answer for the target query.",
                c1.0, c1.1, c1.2, c1.3, c1.4, c1.5, c1.6, c1.7,
                c2.0, c2.1, c2.2, c2.3, c2.4, c2.5, c2.6, c2.7,
                c3.0, c3.1, c3.2, c3.3, c3.4, c3.5, c3.6, c3.7,
            ),
            expected_answer: exp,
            hidden_vm_tests: vec![
                (vec![hi_lvl, 3, 10, alert_lvl, boost_in, hi_lvl, 6, fee_pct], eval_r2_dev2_cistern_decay_dispatch(hi_lvl, 3, 10, alert_lvl, boost_in, hi_lvl, 6, fee_pct)),
                (vec![50, 4, 10, alert_lvl, boost_in, hi_lvl, 5, fee_pct], eval_r2_dev2_cistern_decay_dispatch(50, 4, 10, alert_lvl, boost_in, hi_lvl, 5, fee_pct)),
                (vec![liters0, evap_div, inflow, alert_lvl, boost_in, hi_lvl, cycles + 2, 13], eval_r2_dev2_cistern_decay_dispatch(liters0, evap_div, inflow, alert_lvl, boost_in, hi_lvl, cycles + 2, 13)),
                (vec![alert_lvl, 5, 95, alert_lvl, boost_in, hi_lvl, 4, 9], eval_r2_dev2_cistern_decay_dispatch(alert_lvl, 5, 95, alert_lvl, boost_in, hi_lvl, 4, 9)),
                (vec![liters0, evap_div, inflow, alert_lvl, boost_in, hi_lvl, cycles, fee_pct], exp),
            ],
            reference_dsl: "vol = liters0\n    for i in 0..cycles {\n        vol = vol - vol / evap_div + inflow\n        if vol < alert_lvl {\n            vol = vol + boost_in\n        }\n        vol = clamp(vol, 0, hi_lvl)\n    }\n    return vol - (vol * fee_pct) / 100\n}".into(),
        });

        // 3. r2_dev2_credit_vault_cycle
        let lim_bal = rng.range_i64(450, 1_100);
        let cap_bal = lim_bal + rng.range_i64(250, 650);
        let bal0 = rng.range_i64(180, lim_bal - 60);
        let draw_amt = rng.range_i64(140, 360);
        let repay_amt = rng.range_i64(110, 330);
        let over_pen = rng.range_i64(40, 140);
        let rate_pct = rng.range_i64(3, 10);
        let terms = rng.range_i64(4, 9);
        let exp = eval_r2_dev2_credit_vault_cycle(
            bal0, draw_amt, repay_amt, lim_bal, over_pen, rate_pct, cap_bal, terms,
        );
        let c1 = (350, 200, 120, 500, 50, 5, 900, 3);
        let c1o = eval_r2_dev2_credit_vault_cycle(c1.0, c1.1, c1.2, c1.3, c1.4, c1.5, c1.6, c1.7);
        let c2 = (120, 50, 210, 500, 50, 8, 900, 3);
        let c2o = eval_r2_dev2_credit_vault_cycle(c2.0, c2.1, c2.2, c2.3, c2.4, c2.5, c2.6, c2.7);
        let c3 = (600, 280, 100, 500, 80, 10, 900, 4);
        let c3o = eval_r2_dev2_credit_vault_cycle(c3.0, c3.1, c3.2, c3.3, c3.4, c3.5, c3.6, c3.7);
        tasks.push(EgglogTask {
            task_id: format!("r2_dev2_credit_vault_cycle_{idx:02}"),
            split: split.into(),
            family: "r2_dev2_credit_vault_cycle".into(),
            prompt: format!(
                "Simulate a capped revolving credit vault balance with over-limit penalty and integer interest (exact integer).\n\
                 Given integer inputs: bal0, draw_amt, repay_amt, lim_bal, over_pen, rate_pct, cap_bal, terms.\n\
                 Rule:\n\
                 - Start with debt initialized to bal0.\n\
                 Repeat terms times:\n\
                 - Add draw_amt to debt.\n\
                 - If debt is strictly greater than lim_bal:\n  \
                   - Add over_pen to debt.\n\
                 - Subtract repay_amt from debt, and if debt becomes negative set debt to zero.\n\
                 - Compute interest by multiplying debt by rate_pct first and dividing that product by one hundred using truncated integer division, add that interest to debt, and cap debt at cap_bal.\n\
                 After the loop finishes:\n\
                 - Return debt.\n\
                 Public check 1: bal0 = {}, draw_amt = {}, repay_amt = {}, lim_bal = {}, over_pen = {}, rate_pct = {}, cap_bal = {}, terms = {} => {c1o}\n\
                 Public check 2: bal0 = {}, draw_amt = {}, repay_amt = {}, lim_bal = {}, over_pen = {}, rate_pct = {}, cap_bal = {}, terms = {} => {c2o}\n\
                 Public check 3: bal0 = {}, draw_amt = {}, repay_amt = {}, lim_bal = {}, over_pen = {}, rate_pct = {}, cap_bal = {}, terms = {} => {c3o}\n\
                 Target query: bal0 = {bal0}, draw_amt = {draw_amt}, repay_amt = {repay_amt}, lim_bal = {lim_bal}, over_pen = {over_pen}, rate_pct = {rate_pct}, cap_bal = {cap_bal}, terms = {terms}.\n\
                 Return the exact integer answer for the target query.",
                c1.0, c1.1, c1.2, c1.3, c1.4, c1.5, c1.6, c1.7,
                c2.0, c2.1, c2.2, c2.3, c2.4, c2.5, c2.6, c2.7,
                c3.0, c3.1, c3.2, c3.3, c3.4, c3.5, c3.6, c3.7,
            ),
            expected_answer: exp,
            hidden_vm_tests: vec![
                (vec![50, 20, 180, lim_bal, over_pen, rate_pct, cap_bal, 4], eval_r2_dev2_credit_vault_cycle(50, 20, 180, lim_bal, over_pen, rate_pct, cap_bal, 4)),
                (vec![lim_bal, 300, 50, lim_bal, over_pen, rate_pct, cap_bal, 5], eval_r2_dev2_credit_vault_cycle(lim_bal, 300, 50, lim_bal, over_pen, rate_pct, cap_bal, 5)),
                (vec![bal0, draw_amt, repay_amt, lim_bal, over_pen, rate_pct, cap_bal, terms + 2], eval_r2_dev2_credit_vault_cycle(bal0, draw_amt, repay_amt, lim_bal, over_pen, rate_pct, cap_bal, terms + 2)),
                (vec![lim_bal - 20, 20, 40, lim_bal, over_pen, 6, cap_bal, 3], eval_r2_dev2_credit_vault_cycle(lim_bal - 20, 20, 40, lim_bal, over_pen, 6, cap_bal, 3)),
                (vec![bal0, draw_amt, repay_amt, lim_bal, over_pen, rate_pct, cap_bal, terms], exp),
            ],
            reference_dsl: "debt = bal0\n    for i in 0..terms {\n        debt = debt + draw_amt\n        if debt > lim_bal {\n            debt = debt + over_pen\n        }\n        debt = max(0, debt - repay_amt)\n        debt = min(cap_bal, debt + (debt * rate_pct) / 100)\n    }\n    return debt\n}".into(),
        });

        // 4. r2_dev2_grid_cell_governor
        let lo_soc = rng.range_i64(70, 160);
        let hi_soc = lo_soc + rng.range_i64(180, 340);
        let trig_soc = lo_soc + rng.range_i64(70, (hi_soc - lo_soc) - 50);
        let soc0 = rng.range_i64(lo_soc, hi_soc);
        let drain_u = rng.range_i64(30, 85);
        let solar_u = rng.range_i64(25, 70);
        let boost_u = rng.range_i64(15, 50);
        let steps = rng.range_i64(4, 10);
        let exp = eval_r2_dev2_grid_cell_governor(
            soc0, drain_u, solar_u, trig_soc, boost_u, lo_soc, hi_soc, steps,
        );
        let c1 = (190, 50, 35, 160, 25, 80, 260, 4);
        let c1o = eval_r2_dev2_grid_cell_governor(c1.0, c1.1, c1.2, c1.3, c1.4, c1.5, c1.6, c1.7);
        let c2 = (100, 50, 10, 85, 10, 80, 220, 4);
        let c2o = eval_r2_dev2_grid_cell_governor(c2.0, c2.1, c2.2, c2.3, c2.4, c2.5, c2.6, c2.7);
        let c3 = (210, 15, 45, 220, 30, 80, 240, 3);
        let c3o = eval_r2_dev2_grid_cell_governor(c3.0, c3.1, c3.2, c3.3, c3.4, c3.5, c3.6, c3.7);
        tasks.push(EgglogTask {
            task_id: format!("r2_dev2_grid_cell_governor_{idx:02}"),
            split: split.into(),
            family: "r2_dev2_grid_cell_governor".into(),
            prompt: format!(
                "Simulate a grid battery cell charge governor with alternating drain and boosted solar recharge (exact integer).\n\
                 Given integer inputs: soc0, drain_u, solar_u, trig_soc, boost_u, lo_soc, hi_soc, steps.\n\
                 Rule:\n\
                 - Start with lvl initialized to soc0.\n\
                 Repeat steps times:\n\
                 - If lvl is strictly greater than trig_soc:\n  \
                   - Subtract drain_u from lvl.\n\
                 - Else:\n  \
                   - Add solar_u and boost_u to lvl.\n\
                 - Clamp lvl so it is at least lo_soc and at most hi_soc.\n\
                 After the loop finishes:\n\
                 - If lvl is strictly greater than trig_soc:\n  \
                   - Return lvl multiplied by two, minus lo_soc.\n\
                 - Else:\n  \
                   - Return lvl plus boost_u.\n\
                 Public check 1: soc0 = {}, drain_u = {}, solar_u = {}, trig_soc = {}, boost_u = {}, lo_soc = {}, hi_soc = {}, steps = {} => {c1o}\n\
                 Public check 2: soc0 = {}, drain_u = {}, solar_u = {}, trig_soc = {}, boost_u = {}, lo_soc = {}, hi_soc = {}, steps = {} => {c2o}\n\
                 Public check 3: soc0 = {}, drain_u = {}, solar_u = {}, trig_soc = {}, boost_u = {}, lo_soc = {}, hi_soc = {}, steps = {} => {c3o}\n\
                 Target query: soc0 = {soc0}, drain_u = {drain_u}, solar_u = {solar_u}, trig_soc = {trig_soc}, boost_u = {boost_u}, lo_soc = {lo_soc}, hi_soc = {hi_soc}, steps = {steps}.\n\
                 Return the exact integer answer for the target query.",
                c1.0, c1.1, c1.2, c1.3, c1.4, c1.5, c1.6, c1.7,
                c2.0, c2.1, c2.2, c2.3, c2.4, c2.5, c2.6, c2.7,
                c3.0, c3.1, c3.2, c3.3, c3.4, c3.5, c3.6, c3.7,
            ),
            expected_answer: exp,
            hidden_vm_tests: vec![
                (vec![hi_soc, 90, 20, trig_soc, boost_u, lo_soc, hi_soc, 5], eval_r2_dev2_grid_cell_governor(hi_soc, 90, 20, trig_soc, boost_u, lo_soc, hi_soc, 5)),
                (vec![lo_soc, 20, 80, trig_soc, boost_u, lo_soc, hi_soc, 4], eval_r2_dev2_grid_cell_governor(lo_soc, 20, 80, trig_soc, boost_u, lo_soc, hi_soc, 4)),
                (vec![trig_soc, drain_u, solar_u, trig_soc, boost_u, lo_soc, hi_soc, 3], eval_r2_dev2_grid_cell_governor(trig_soc, drain_u, solar_u, trig_soc, boost_u, lo_soc, hi_soc, 3)),
                (vec![soc0, drain_u, solar_u, trig_soc, boost_u, lo_soc, hi_soc, steps + 2], eval_r2_dev2_grid_cell_governor(soc0, drain_u, solar_u, trig_soc, boost_u, lo_soc, hi_soc, steps + 2)),
                (vec![soc0, drain_u, solar_u, trig_soc, boost_u, lo_soc, hi_soc, steps], exp),
            ],
            reference_dsl: "lvl = soc0\n    for i in 0..steps {\n        if lvl > trig_soc {\n            lvl = lvl - drain_u\n        } else {\n            lvl = lvl + solar_u + boost_u\n        }\n        lvl = clamp(lvl, lo_soc, hi_soc)\n    }\n    if lvl > trig_soc {\n        return lvl * 2 - lo_soc\n    } else {\n        return lvl + boost_u\n    }\n}".into(),
        });
    }

    tasks
}

/// Programmatic hygiene gate for Wave R2:
/// - `0%` overlap between R2 DEV Tier-1, R2 DEV Tier-2, all prior suites, and retention probes
/// - `0%` overlap between R2 DEV suites and exported blind v2 lockbox tasks (if provided)
/// - Verifies `0` inline code formulas in `Rule:` across ALL DEV & lockbox prompts
/// - Verifies every DEV reference DSL passes 100% of public checks & hidden VM tests AND
///   extracts `M = 3` distinct VM-equivalent natural Egglog forms (`0` GPU, `0` teacher calls).
pub fn verify_r2_suite_hygiene(
    dev_t1: &[EgglogTask],
    dev_t2: &[EgglogTask],
    dev_ret: &[RetentionProbe],
    eval_ret: &[RetentionProbe],
    blind_lockbox: Option<&[BlindR2Task]>,
) -> Result<Value> {
    let prior_set: BTreeSet<&str> = PRIOR_ALL_FAMILIES_R2.iter().copied().collect();
    let t1_fams: BTreeSet<&str> = dev_t1.iter().map(|t| t.family.as_str()).collect();
    let t2_fams: BTreeSet<&str> = dev_t2.iter().map(|t| t.family.as_str()).collect();

    if !t1_fams.is_disjoint(&t2_fams) {
        bail!("Wave R2 Tier-1 and Tier-2 DEV families overlap!");
    }
    if !t1_fams.is_disjoint(&prior_set) || !t2_fams.is_disjoint(&prior_set) {
        bail!("Wave R2 DEV families overlap prior/lockbox families!");
    }

    let mut all_dev_prompts: BTreeSet<&str> = BTreeSet::new();
    let mut all_dev_sigs: BTreeSet<String> = BTreeSet::new();
    let mut total_m3_forms_verified = 0usize;

    for (idx, task) in dev_t1.iter().chain(dev_t2.iter()).enumerate() {
        verify_pure_prose_rule_no_inline_formulas(&task.task_id, &task.prompt)?;
        if !all_dev_prompts.insert(task.prompt.as_str()) {
            bail!("duplicate DEV prompt on {}", task.task_id);
        }
        let parsed = parse_prompt_problem(&task.prompt)
            .ok_or_else(|| anyhow::anyhow!("DEV prompt failed parse: {}", task.task_id))?;
        if parsed.public_checks.len() < 3 {
            bail!(
                "DEV task {} expected >= 3 public checks, got {}",
                task.task_id,
                parsed.public_checks.len()
            );
        }
        all_dev_sigs.insert(parsed.param_names.join(","));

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
            DEFAULT_R2_SEED ^ (idx as u64).wrapping_mul(0x9E37_79B9),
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
            verify_pure_prose_rule_no_inline_formulas(&lt.task_id, &lt.prompt)?;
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
        "all_dev_pure_prose_verified": true,
        "all_dev_m3_egglog_forms_verified": total_m3_forms_verified,
        "dev_tier1_tasks": dev_t1.len(),
        "dev_tier1_families": t1_fams.into_iter().collect::<Vec<_>>(),
        "dev_tier2_tasks": dev_t2.len(),
        "dev_tier2_families": t2_fams.into_iter().collect::<Vec<_>>(),
        "prior_all_family_overlap": 0,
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

pub fn egglog_compress_verified_ast_r2(
    ast: &[DslStmt],
    param_names: &[String],
    public_checks: &[(Vec<i64>, i64)],
    task_id: &str,
) -> (usize, usize, SkillBytecodeProgram) {
    let raw_prog = compile_ast_to_bytecode(ast, param_names, task_id, &BTreeMap::new(), false)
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

/// Safe Egglog M=3 extractor for live-synthesized ASTs (never panics on unusual live ASTs).
#[cfg(feature = "cuda")]
fn extract_egglog_forms_live_safe(
    ast: &[DslStmt],
    param_names: &[String],
    public_checks: &[(Vec<i64>, i64)],
    seed: u64,
) -> Vec<String> {
    if let Ok(forms) = extract_egglog_equivalent_forms_natural(ast, param_names, public_checks, seed)
        && !forms.is_empty()
    {
        return forms;
    }
    vec![format_dsl_body_natural(ast)]
}

// ---------------------------------------------------------------------------
// Qwen3-8B Check-Gated Escalation Prompt Builder (Zero GT Peeking!)
// ---------------------------------------------------------------------------

pub fn build_r2_qwen3_dsl_prompt(task_prompt: &str, param_names: &[String]) -> String {
    let sig = param_names.join(", ");
    format!(
        "<|im_start|>user\n\
         Translate the exact pure-prose integer rule below into a concise Rust-DSL function `fn solve({sig}) {{ ... }}`.\n\
         Allowed constructs: integer variables, `+ - * / %`, `min(a, b)`, `max(a, b)`, `clamp(x, lo, hi)`, \
         `if cond {{ ... }} else if cond2 {{ ... }} else {{ ... }}`, `for i in 0..n {{ ... }}`, and `return expr`.\n\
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
const R2_BATCH_CHUNK: usize = 6; // <= 8 guarantees exact bf16_gemv_nt_f32 parity with B=1!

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
struct R2PromptLockSpec<'a> {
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
fn compute_locked_gates(norm_top: &[f32], spec: &R2PromptLockSpec<'_>) -> (f32, f32) {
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

#[cfg(feature = "cuda")]
fn generate_chat_prompts_batched(
    solver: &mut Rwkv7GpuSolver,
    chat_prompts: &[String],
    max_new_tokens: usize,
    stops: &[&str],
    lock_spec: Option<&R2PromptLockSpec<'_>>,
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

    for chunk in encoded.chunks(R2_BATCH_CHUNK) {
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
    spec: &R2PromptLockSpec<'_>,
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

    for chunk in encoded.chunks(R2_BATCH_CHUNK) {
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
    lock_spec: Option<&R2PromptLockSpec<'_>>,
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
    lock_spec: Option<&R2PromptLockSpec<'_>>,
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

#[cfg(feature = "cuda")]
#[derive(Debug, Clone)]
struct BatchedSynthItem {
    dsl_source: String,
    verified_ast: Option<Vec<DslStmt>>,
    verified_prog: Option<SkillBytecodeProgram>,
    answer: Option<i64>,
    passed_public_checks: bool,
    first_try_passed: bool,
    llm_calls: usize,
    wall_ms: f64,
    gate_pair: (f32, f32),
}

#[cfg(feature = "cuda")]
fn synthesize_prompts_batched_public_only(
    solver: &mut Rwkv7GpuSolver,
    tasks: &[(String, String)],
    max_candidates: usize,
    max_new_tokens: usize,
    lock_spec: Option<&R2PromptLockSpec<'_>>,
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
            first_try_passed: false,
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
                            if attempt == 0 {
                                items[idx].first_try_passed = true;
                            }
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
    items: &[(String, String, String)],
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
            let spec = R2PromptLockSpec {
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
    blind_tasks: &[BlindR2Task],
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

#[cfg(feature = "cuda")]
fn per_family_dev_summary(tasks: &[EgglogTask], outcomes: &[BatchedSynthItem]) -> Value {
    let mut map: BTreeMap<String, (usize, usize, usize)> = BTreeMap::new();
    for (t, o) in tasks.iter().zip(outcomes.iter()) {
        let e = map.entry(t.family.clone()).or_insert((0, 0, 0));
        e.0 += 1;
        if o.first_try_passed {
            e.1 += 1;
        }
        if o.passed_public_checks {
            e.2 += 1;
        }
    }
    let mut obj = serde_json::Map::new();
    for (fam, (tot, f1, any_k)) in map {
        obj.insert(
            fam,
            json!({
                "total": tot,
                "first_try_pass": f1,
                "k_pass": any_k,
            }),
        );
    }
    Value::Object(obj)
}

// ---------------------------------------------------------------------------
// Main Live Benchmark Entry Point (`rsi-run stacked-egglog-rsi-v2 --enable-experiment`)
// ---------------------------------------------------------------------------

pub fn run_stacked_egglog_rsi_v2(cfg: &StackedEgglogRsiV2Config) -> Result<Value> {
    if !cfg.enabled {
        return Ok(disabled_report_r2());
    }
    assert_writable_autonomous_loop_dir(&cfg.run_root, "stacked_egglog_rsi_v2_root")?;
    assert_writable_skill_cache_dir(&cfg.run_root, "stacked_egglog_rsi_v2_root")?;

    let dev_t1 = build_r2_dev_tier1_suite(cfg.seed);
    let dev_t2 = build_r2_dev_tier2_suite(cfg.seed);
    let dev_ret = build_dev_retention_anchors();
    let eval_ret = build_eval_retention_probes();

    #[cfg(not(feature = "cuda"))]
    {
        let _ = verify_r2_suite_hygiene(&dev_t1, &dev_t2, &dev_ret, &eval_ret, None)?;
        bail!("rsi-run stacked-egglog-rsi-v2 --enable-experiment requires `--features cuda`");
    }

    #[cfg(feature = "cuda")]
    {
        let t_total = Instant::now();
        let rwkv_dir = cfg
            .rwkv7_dir
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("--rwkv7-dir <PATH> is required (never hardcoded)"))?;

        let model_label = rwkv_dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("RWKV7-G1j-1.5B")
            .to_string();

        fs::create_dir_all(&cfg.run_root)?;

        // -------------------------------------------------------------------
        // OPTIONAL PRE-FREEZE DEV-ONLY CALIBRATION MODE (`0` lockbox access!)
        // -------------------------------------------------------------------
        if cfg.calibrate_dev_only {
            let hygiene = verify_r2_suite_hygiene(&dev_t1, &dev_t2, &dev_ret, &eval_ret, None)?;
            let mut solver = Rwkv7GpuSolver::load(
                rwkv_dir,
                cfg.max_rwkv7_layers,
                cfg.require_cuda,
                cfg.max_new_tokens,
                None,
            )?;
            let device_name = solver.device_name().to_string();
            let base_layers = solver.model().num_layers();

            let dev_t1_prompts: Vec<(String, String)> = dev_t1
                .iter()
                .map(|t| (t.task_id.clone(), t.prompt.clone()))
                .collect();
            let dev_t2_prompts: Vec<(String, String)> = dev_t2
                .iter()
                .map(|t| (t.task_id.clone(), t.prompt.clone()))
                .collect();

            let gen0_t1 = synthesize_prompts_batched_public_only(
                &mut solver,
                &dev_t1_prompts,
                cfg.dev_max_candidates,
                cfg.max_new_tokens,
                None,
            )?;
            let gen0_t2 = synthesize_prompts_batched_public_only(
                &mut solver,
                &dev_t2_prompts,
                cfg.dev_max_candidates,
                cfg.max_new_tokens,
                None,
            )?;
            let g0_t1_f1 = gen0_t1.iter().filter(|x| x.first_try_passed).count();
            let g0_t1_k = gen0_t1.iter().filter(|x| x.passed_public_checks).count();
            let g0_t2_f1 = gen0_t2.iter().filter(|x| x.first_try_passed).count();
            let g0_t2_k = gen0_t2.iter().filter(|x| x.passed_public_checks).count();
            eprintln!(
                "[wave-r2-cal] Gen-0 DEV: T1 first_try={g0_t1_f1}/{} k<={}: {g0_t1_k}/{} | T2 first_try={g0_t2_f1}/{} k<={}: {g0_t2_k}/{}",
                dev_t1.len(),
                cfg.dev_max_candidates,
                dev_t1.len(),
                dev_t2.len(),
                cfg.dev_max_candidates,
                dev_t2.len(),
            );

            // Also test Gen-0 -> Gen-1 consolidation & Gen-1 Tier-2 DEV unlock if T1 solved >= 1
            let mut gen1_t1_k = 0usize;
            let mut gen1_t1_f1 = 0usize;
            let mut gen1_t2_k = 0usize;
            let mut gen1_t2_f1 = 0usize;
            let mut gen1_t2_by_fam = json!({});
            let mut gen1_t1_by_fam = json!({});

            if g0_t1_k > 0 {
                let mid_idx = (base_layers / 2).max(1);
                solver.model_mut().insert_identity_layer(mid_idx).map_err(|e| anyhow::anyhow!("{e}"))?;
                let top_idx = solver.model().num_layers();
                solver.model_mut().insert_identity_layer(top_idx).map_err(|e| anyhow::anyhow!("{e}"))?;
                let expert_layer_idx = solver.model().num_layers() - 1;
                let exp_1_idx = solver
                    .model_mut()
                    .spawn_channel_mix_expert(expert_layer_idx, cfg.expert_hidden_dim, cfg.seed ^ 0xE1)
                    .map_err(|e| anyhow::anyhow!("{e}"))?;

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

                let mut t1_train_m3 = Vec::new();
                let mut t1_val_nat = Vec::new();
                for (idx, (task, out)) in dev_t1.iter().zip(gen0_t1.iter()).enumerate() {
                    if let Some(ref ast) = out.verified_ast {
                        let parsed = parse_prompt_problem(&task.prompt).unwrap();
                        let chat_p = build_synthesis_chat_prompt(&task.prompt, 0, None);
                        let nat_body = format_dsl_body_natural(ast);
                        if task.split == "dev_train" {
                            for f in extract_egglog_forms_live_safe(
                                ast,
                                &parsed.param_names,
                                &parsed.public_checks,
                                cfg.seed ^ 0x1100 ^ (idx as u64).wrapping_mul(0x9E37_79B9),
                            ) {
                                t1_train_m3.push((chat_p.clone(), f));
                            }
                        } else {
                            t1_val_nat.push((chat_p, nat_body));
                        }
                    }
                }
                if t1_train_m3.is_empty() {
                    for (idx, (task, out)) in dev_t1.iter().zip(gen0_t1.iter()).enumerate() {
                        if let Some(ref ast) = out.verified_ast {
                            let parsed = parse_prompt_problem(&task.prompt).unwrap();
                            let chat_p = build_synthesis_chat_prompt(&task.prompt, 0, None);
                            for f in extract_egglog_forms_live_safe(
                                ast,
                                &parsed.param_names,
                                &parsed.public_checks,
                                cfg.seed ^ 0x1199 ^ (idx as u64).wrapping_mul(0x9E37_79B9),
                            ) {
                                t1_train_m3.push((chat_p.clone(), f));
                            }
                        }
                    }
                }
                if t1_val_nat.is_empty() && !t1_train_m3.is_empty() {
                    t1_val_nat.push(t1_train_m3[0].clone());
                }

                let mut base_lm_rows: BTreeMap<u32, Vec<f32>> = BTreeMap::new();
                let exp1_m3 = consolidate_egglog_specialist_batched(
                    "cal_gen1_expert1_egglog_m3",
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
                set_expert_slot(
                    solver.model_mut(),
                    expert_layer_idx,
                    exp_1_idx,
                    &exp1_m3.router_w,
                    exp1_m3.router_b,
                    Some(&exp1_m3.key_bf16),
                    &exp1_m3.val_f64,
                )?;
                apply_absolute_lm_head_delta(
                    solver.model_mut(),
                    &base_lm_rows,
                    &exp1_m3.lm_head_delta,
                )?;

                let gen1_t1 = synthesize_prompts_batched_public_only(
                    &mut solver,
                    &dev_t1_prompts,
                    cfg.max_candidates,
                    cfg.max_new_tokens,
                    None,
                )?;
                let gen1_t2 = synthesize_prompts_batched_public_only(
                    &mut solver,
                    &dev_t2_prompts,
                    cfg.dev_max_candidates,
                    cfg.max_new_tokens,
                    None,
                )?;
                gen1_t1_f1 = gen1_t1.iter().filter(|x| x.first_try_passed).count();
                gen1_t1_k = gen1_t1.iter().filter(|x| x.passed_public_checks).count();
                gen1_t2_f1 = gen1_t2.iter().filter(|x| x.first_try_passed).count();
                gen1_t2_k = gen1_t2.iter().filter(|x| x.passed_public_checks).count();
                gen1_t1_by_fam = per_family_dev_summary(&dev_t1, &gen1_t1);
                gen1_t2_by_fam = per_family_dev_summary(&dev_t2, &gen1_t2);
                eprintln!(
                    "[wave-r2-cal] Gen-1 DEV: T1 first_try={gen1_t1_f1}/{} k<={}: {gen1_t1_k}/{} | T2 first_try={gen1_t2_f1}/{} k<={}: {gen1_t2_k}/{}",
                    dev_t1.len(),
                    cfg.max_candidates,
                    dev_t1.len(),
                    dev_t2.len(),
                    cfg.dev_max_candidates,
                    dev_t2.len(),
                );
            }

            let cal_report = sort_json_value(&json!({
                "mode": "calibrate_dev_only",
                "lockbox_accessed": false,
                "model_label": model_label,
                "device_name": device_name,
                "wall_secs": t_total.elapsed().as_secs_f64(),
                "gen0_dev_tier1_first_try": g0_t1_f1,
                "gen0_dev_tier1_k_pass": g0_t1_k,
                "gen0_dev_tier1_total": dev_t1.len(),
                "gen0_dev_tier1_by_family": per_family_dev_summary(&dev_t1, &gen0_t1),
                "gen0_dev_tier2_first_try": g0_t2_f1,
                "gen0_dev_tier2_k_pass": g0_t2_k,
                "gen0_dev_tier2_total": dev_t2.len(),
                "gen0_dev_tier2_by_family": per_family_dev_summary(&dev_t2, &gen0_t2),
                "gen1_dev_tier1_first_try": gen1_t1_f1,
                "gen1_dev_tier1_k_pass": gen1_t1_k,
                "gen1_dev_tier1_by_family": gen1_t1_by_fam,
                "gen1_dev_tier2_first_try": gen1_t2_f1,
                "gen1_dev_tier2_k_pass": gen1_t2_k,
                "gen1_dev_tier2_by_family": gen1_t2_by_fam,
                "suite_hygiene": hygiene,
            }));
            return Ok(cal_report);
        }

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
        let qwen3_dir = cfg
            .qwen3_dir
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("--qwen3-dir <PATH> is required (never hardcoded)"))?;

        let qwen3_label = qwen3_dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("Qwen3-8B")
            .to_string();

        // -------------------------------------------------------------------
        // STEP 0: Export strictly stripped blind lockbox v2 tasks & verify 0% overlap
        // -------------------------------------------------------------------
        let export_dir = cfg.run_root.join("exported_public");
        if export_dir.exists() {
            fs::remove_dir_all(&export_dir)?;
        }
        let exp_out = Command::new(envlab_bin)
            .arg("export-stacked-egglog-rsi-v2-tasks")
            .arg("--population-dir")
            .arg(pop_dir)
            .arg("--out")
            .arg(&export_dir)
            .output()
            .with_context(|| format!("spawn {}", envlab_bin.display()))?;
        if !exp_out.status.success() {
            bail!(
                "export-stacked-egglog-rsi-v2-tasks failed: {}",
                String::from_utf8_lossy(&exp_out.stderr)
            );
        }
        if !export_dir.join("COMPLETE").is_file() {
            bail!("export-stacked-egglog-rsi-v2-tasks missing COMPLETE marker");
        }
        let pub_path = export_dir.join("public_tasks.json");
        let pub_sha = sha256_file(&pub_path)?;
        let pub_doc: Value = serde_json::from_slice(&fs::read(&pub_path)?)?;
        let lockbox_id = pub_doc["lockbox_id"]
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("public_tasks missing lockbox_id"))?
            .to_string();
        let blind_tasks = verify_stripped_r2_public_tasks(&pub_doc)?;
        let blind_pairs: Vec<(String, String)> = blind_tasks
            .iter()
            .map(|t| (t.task_id.clone(), t.prompt.clone()))
            .collect();

        let hygiene =
            verify_r2_suite_hygiene(&dev_t1, &dev_t2, &dev_ret, &eval_ret, Some(&blind_tasks))?;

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
        // STEP 2: `Gen-0` Live DEV Tier-1 & Tier-2 Self-Play + Blind Arm 1 (`arm_r2_gen0_frozen_24l`)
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
        let gen0_dev_tier1_first_try = gen0_t1_outcomes
            .iter()
            .filter(|x| x.first_try_passed)
            .count();
        let gen0_dev_tier2_solved = gen0_t2_outcomes
            .iter()
            .filter(|x| x.passed_public_checks)
            .count();
        let gen0_dev_tier2_first_try = gen0_t2_outcomes
            .iter()
            .filter(|x| x.first_try_passed)
            .count();
        eprintln!(
            "[wave-r2] Gen-0 DEV self-play: tier1={gen0_dev_tier1_solved}/{} (f1={gen0_dev_tier1_first_try}) tier2={gen0_dev_tier2_solved}/{} (f1={gen0_dev_tier2_first_try}) ({gen0_dev_wall:.1}s)",
            dev_t1.len(),
            dev_t2.len()
        );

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
            "[wave-r2] Arm 1 (Gen-0 24L): pub_chk={arm0_pub_pass}/48 ret={arm0_ret_pass}/12 ({arm0_wall:.1}s)"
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
                    for f in extract_egglog_forms_live_safe(
                        ast,
                        &parsed.param_names,
                        &parsed.public_checks,
                        cfg.seed ^ 0x1100 ^ (idx as u64).wrapping_mul(0x9E37_79B9),
                    ) {
                        t1_egglog_forms_total += 1;
                        t1_train_m3.push((chat_p.clone(), f));
                    }
                } else {
                    t1_val_nat.push((chat_p, nat_body));
                }
            }
        }
        if t1_train_1form.is_empty() {
            for (idx, (task, out)) in dev_t1.iter().zip(gen0_t1_outcomes.iter()).enumerate() {
                if let Some(ref ast) = out.verified_ast {
                    let parsed = parse_prompt_problem(&task.prompt).unwrap();
                    let chat_p = build_synthesis_chat_prompt(&task.prompt, 0, None);
                    let nat_body = format_dsl_body_natural(ast);
                    t1_train_1form.push((chat_p.clone(), nat_body.clone()));
                    t1_verified_for_router.push((task.family.clone(), chat_p.clone(), nat_body));
                    for f in extract_egglog_forms_live_safe(
                        ast,
                        &parsed.param_names,
                        &parsed.public_checks,
                        cfg.seed ^ 0x1199 ^ (idx as u64).wrapping_mul(0x9E37_79B9),
                    ) {
                        t1_egglog_forms_total += 1;
                        t1_train_m3.push((chat_p.clone(), f));
                    }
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
            "[wave-r2] Arm 2 (Gen-1 M=3 E=1): pub_chk={arm1_pub_pass}/48 ret={arm1_ret_pass}/12 reg={arm1_ret_reg} ({arm1_wall:.1}s)"
        );

        // -------------------------------------------------------------------
        // STEP 4: `Gen-1` ITSELF Solves Tier-2 Pure-Prose DEV Tasks (`gen1_dev_tier2_solved`)!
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
        let gen1_dev_tier2_first_try = gen1_t2_outcomes
            .iter()
            .filter(|x| x.first_try_passed)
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
            "[wave-r2] Gen-1 Tier-2 DEV self-play: gen1={gen1_dev_tier2_solved}/{} (f1={gen1_dev_tier2_first_try}) vs gen0={gen0_dev_tier2_solved}/{} newly_unlocked={:?} ({gen1_dev2_wall:.1}s)",
            dev_t2.len(),
            dev_t2.len(),
            newly_unlocked_tier2_ids
        );

        // -------------------------------------------------------------------
        // STEP 5: `Gen-1 -> Gen-2` (`26L`, `E = 1 -> E = 2`, EXACT `0.0` birth drift on Expert 2!)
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

        let t_eg2 = Instant::now();
        let mut t2_train_m3: Vec<(String, String)> = Vec::new();
        let mut t2_train_1form: Vec<(String, String)> = Vec::new();
        let mut t2_val_nat: Vec<(String, String)> = Vec::new();
        let mut t2_verified_for_router: Vec<(String, String, String)> = Vec::new();
        let mut t2_egglog_forms_total = 0usize;
        let mut t2_cumulative_verified_count = 0usize;

        // Cumulative verified self-play replay buffer: Gen-1's OWN live verified Tier-2 ASTs
        // prioritized, retaining Gen-0's OWN verified Tier-2 ASTs when Gen-1's global E=1 head
        // didn't re-verify them (`0` GT peeking, `0` teacher calls, `0` reference DSLs!).
        for (idx, ((task, o0), o1)) in dev_t2
            .iter()
            .zip(gen0_t2_outcomes.iter())
            .zip(gen1_t2_outcomes.iter())
            .enumerate()
        {
            let verified_ast = o1.verified_ast.as_ref().or(o0.verified_ast.as_ref());
            if let Some(ast) = verified_ast {
                t2_cumulative_verified_count += 1;
                let parsed = parse_prompt_problem(&task.prompt)
                    .ok_or_else(|| anyhow::anyhow!("parse DEV t2 {}", task.task_id))?;
                let chat_p = build_synthesis_chat_prompt(&task.prompt, 0, None);
                let nat_body = format_dsl_body_natural(ast);
                if task.split == "dev_train" {
                    t2_train_1form.push((chat_p.clone(), nat_body.clone()));
                    t2_verified_for_router.push((task.family.clone(), chat_p.clone(), nat_body));
                    for f in extract_egglog_forms_live_safe(
                        ast,
                        &parsed.param_names,
                        &parsed.public_checks,
                        cfg.seed ^ 0x2200 ^ (idx as u64).wrapping_mul(0x9E37_79B9),
                    ) {
                        t2_egglog_forms_total += 1;
                        t2_train_m3.push((chat_p.clone(), f));
                    }
                } else {
                    t2_val_nat.push((chat_p, nat_body));
                }
            }
        }
        if t2_train_1form.is_empty() {
            for (idx, ((task, o0), o1)) in dev_t2
                .iter()
                .zip(gen0_t2_outcomes.iter())
                .zip(gen1_t2_outcomes.iter())
                .enumerate()
            {
                let verified_ast = o1.verified_ast.as_ref().or(o0.verified_ast.as_ref());
                if let Some(ast) = verified_ast {
                    let parsed = parse_prompt_problem(&task.prompt).unwrap();
                    let chat_p = build_synthesis_chat_prompt(&task.prompt, 0, None);
                    let nat_body = format_dsl_body_natural(ast);
                    t2_train_1form.push((chat_p.clone(), nat_body.clone()));
                    t2_verified_for_router.push((task.family.clone(), chat_p.clone(), nat_body));
                    for f in extract_egglog_forms_live_safe(
                        ast,
                        &parsed.param_names,
                        &parsed.public_checks,
                        cfg.seed ^ 0x2299 ^ (idx as u64).wrapping_mul(0x9E37_79B9),
                    ) {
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
            "[wave-r2] Contrastive LOFO routers fit: cos={router_cos:.4} sep1={:.2} sep2={:.2}",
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
        let gen2_lock_spec = R2PromptLockSpec {
            expert_layer_idx,
            exp_1_idx,
            exp_2_idx,
            rw_1: &gen2_rw1,
            rb_1: gen2_rb1,
            rw_2: &gen2_rw2,
            rb_2: gen2_rb2,
            routed_head: Some(&gen2_routed_head),
        };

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
            "[wave-r2] Arm 3 (Gen-2 M=3 E=2): pub_chk={arm2_pub_pass}/48 ret={arm2_ret_pass}/12 reg={arm2_ret_reg} ret_max_gate={arm2_ret_max_gate:.5} ({arm2_wall:.1}s)"
        );

        // -------------------------------------------------------------------
        // STEP 6: Blind Arm 4 — Matched `Gen-2 1-Form Ablation` (`arm_r2_gen2_1form_ablation`)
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
        let ab_lock_spec = R2PromptLockSpec {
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
            "[wave-r2] Arm 4 (Gen-2 1-form ablation): pub_chk={arm3_pub_pass}/48 ret={arm3_ret_pass}/12 reg={arm3_ret_reg} ({arm3_wall:.1}s)"
        );

        // -------------------------------------------------------------------
        // STEP 7: Blind Arm 5 — `arm_r2_gen2_quad_hybrid_qwen3`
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
                    build_r2_qwen3_dsl_prompt(&blind_tasks[idx].prompt, &parsed.param_names);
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

        let compute_bc_stats = |items: &[BatchedSynthItem]| -> Vec<(usize, usize)> {
            items
                .iter()
                .enumerate()
                .map(|(idx, item)| {
                    if let Some(ref ast) = item.verified_ast {
                        let parsed = parse_prompt_problem(&blind_tasks[idx].prompt).unwrap();
                        let (r, o, _) = egglog_compress_verified_ast_r2(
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
        let arm4_bc_stats = compute_bc_stats(&arm4_items);
        let arm4_wall = t_arm4.elapsed().as_secs_f64();
        let arm4_pub_pass = arm4_items.iter().filter(|x| x.passed_public_checks).count();
        eprintln!(
            "[wave-r2] Arm 5 (Gen-2 Quad-Hybrid Qwen3): pub_chk={arm4_pub_pass}/48 escalations={} rescued={} ret={arm4_ret_pass}/12 ({arm4_wall:.1}s)",
            escalated_indices.len(),
            qwen3_rescued_public
        );

        let arm0_bc = compute_bc_stats(&arm0_items);
        let arm1_bc = compute_bc_stats(&arm1_items);
        let arm2_bc = compute_bc_stats(&arm2_items);
        let arm3_bc = compute_bc_stats(&arm3_items);

        let no_qwen3 = vec![false; blind_tasks.len()];
        let sha_arm0 =
            sha256_bytes(format!("{ARM_R2_GEN0_FROZEN_24L}:{model_label}:{base_params}").as_bytes());
        let sha_arm1 = sha256_bytes(
            format!("{ARM_R2_GEN1_EGGLOG_M3_E1}:{model_label}:{}", exp1_m3.optimizer_updates)
                .as_bytes(),
        );
        let sha_arm2 = sha256_bytes(
            format!(
                "{ARM_R2_GEN2_STACKED_EGGLOG_M3_E2}:{model_label}:{gen2_temp}:{gen2_s_merge}"
            )
            .as_bytes(),
        );
        let sha_arm3 = sha256_bytes(
            format!(
                "{ARM_R2_GEN2_1FORM_ABLATION}:{model_label}:{}",
                exp1_1f.optimizer_updates + exp2_1f.optimizer_updates
            )
            .as_bytes(),
        );
        let sha_arm4 = sha256_bytes(
            format!("{ARM_R2_GEN2_QUAD_HYBRID_QWEN3}:{model_label}:{qwen3_label}").as_bytes(),
        );

        let gen1_updates = exp1_m3.optimizer_updates;
        let gen2_updates = exp1_m3.optimizer_updates + exp2_m3.optimizer_updates;
        let ablation_updates = exp1_1f.optimizer_updates + exp2_1f.optimizer_updates;

        // -------------------------------------------------------------------
        // STEP 8: Single-Use Blind Lockbox v2 Submission + 2nd-Replay `rc = 1` Verification
        // -------------------------------------------------------------------
        let submission_json = sort_json_value(&json!({
            "schema_version": ENVLAB_R2_SUBMISSION_SCHEMA,
            "lockbox_id": lockbox_id,
            "attempt_id": cfg.attempt_id,
            "model_label": model_label,
            "qwen3_label": qwen3_label,
            "device_name": device_name,
            "candidate_arm_id": ARM_R2_GEN2_STACKED_EGGLOG_M3_E2,
            "candidate_sha256": sha_arm2,
            "root_arm_id": ARM_R2_GEN0_FROZEN_24L,
            "root_sha256": sha_arm0,
            "arms": [
                build_arm_submission_json(
                    ARM_R2_GEN0_FROZEN_24L,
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
                    ARM_R2_GEN1_EGGLOG_M3_E1,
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
                    ARM_R2_GEN2_STACKED_EGGLOG_M3_E2,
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
                    ARM_R2_GEN2_1FORM_ABLATION,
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
                    ARM_R2_GEN2_QUAD_HYBRID_QWEN3,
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
            .arg("grade-stacked-egglog-rsi-v2-submission")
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
            .with_context(|| "invoke grade-stacked-egglog-rsi-v2-submission (1st)")?;
        if !g1.status.success() {
            bail!(
                "grade-stacked-egglog-rsi-v2-submission failed: {}",
                String::from_utf8_lossy(&g1.stderr)
            );
        }
        if !grade_dir.join("COMPLETE").is_file() {
            bail!("grade-stacked-egglog-rsi-v2-submission missing COMPLETE marker");
        }
        let aggregate_verdict: Value =
            serde_json::from_slice(&fs::read(grade_dir.join("aggregate_verdict.json"))?)?;
        let receipt: Value = serde_json::from_slice(&fs::read(grade_dir.join("receipt.json"))?)?;

        let replay_dir = cfg.run_root.join("graded_lockbox_replay_attempt");
        if replay_dir.exists() {
            fs::remove_dir_all(&replay_dir)?;
        }
        let g2 = Command::new(envlab_bin)
            .arg("grade-stacked-egglog-rsi-v2-submission")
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
            .with_context(|| "invoke grade-stacked-egglog-rsi-v2-submission (2nd replay)")?;
        let second_replay_rc = g2.status.code().unwrap_or(-1);
        let second_replay_refused = second_replay_rc == 1 && !replay_dir.exists();
        if !second_replay_refused {
            bail!(
                "single-use lockbox v2 replay check failed: expected rc=1, got rc={second_replay_rc}"
            );
        }

        let total_wall_secs = t_total.elapsed().as_secs_f64();
        let total_optimizer_updates = gen2_updates + ablation_updates;

        let growth_json = json!({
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
        });
        let retention_json = json!({
            "eval_retention_total": eval_ret.len(),
            "arm_r2_gen0_frozen_24l": {"pass": arm0_ret_pass, "regressions": 0},
            "arm_r2_gen1_egglog_m3_e1": {"pass": arm1_ret_pass, "regressions": arm1_ret_reg},
            "arm_r2_gen2_stacked_egglog_m3_e2": {"pass": arm2_ret_pass, "regressions": arm2_ret_reg, "max_ret_gate": arm2_ret_max_gate},
            "arm_r2_gen2_1form_ablation": {"pass": arm3_ret_pass, "regressions": arm3_ret_reg},
            "arm_r2_gen2_quad_hybrid_qwen3": {"pass": arm4_ret_pass, "regressions": arm4_ret_reg},
            "all_generations_zero_regression": arm1_ret_reg == 0 && arm2_ret_reg == 0 && arm3_ret_reg == 0 && arm4_ret_reg == 0,
        });
        let self_play_json = json!({
            "dev_tier1_total": dev_t1.len(),
            "dev_tier2_total": dev_t2.len(),
            "gen0_dev_tier1_first_try": gen0_dev_tier1_first_try,
            "gen0_dev_tier1_solved": gen0_dev_tier1_solved,
            "gen0_dev_tier2_first_try": gen0_dev_tier2_first_try,
            "gen0_dev_tier2_solved": gen0_dev_tier2_solved,
            "gen1_dev_tier2_first_try": gen1_dev_tier2_first_try,
            "gen1_dev_tier2_solved": gen1_dev_tier2_solved,
            "tier2_cumulative_self_play_verified": t2_cumulative_verified_count,
            "gen1_tier2_net_unlock_over_gen0": gen1_dev_tier2_solved as i64 - gen0_dev_tier2_solved as i64,
            "newly_unlocked_tier2_task_ids": newly_unlocked_tier2_ids,
            "gen0_dev_tier1_by_family": per_family_dev_summary(&dev_t1, &gen0_t1_outcomes),
            "gen0_dev_tier2_by_family": per_family_dev_summary(&dev_t2, &gen0_t2_outcomes),
            "gen1_dev_tier2_by_family": per_family_dev_summary(&dev_t2, &gen1_t2_outcomes),
            "tier1_egglog_m3_forms_extracted": t1_egglog_forms_total,
            "tier1_egglog_cpu_sec": t1_egglog_cpu_sec,
            "tier2_egglog_m3_forms_extracted": t2_egglog_forms_total,
            "tier2_egglog_cpu_sec": t2_egglog_cpu_sec,
            "gen0_dev_wall_sec": gen0_dev_wall,
            "gen1_dev_tier2_wall_sec": gen1_dev2_wall,
        });
        let routing_json = json!({
            "contrastive_router_cosine": router_cos,
            "router_1_lofo_sep": router_fit_1.lofo_sep_score,
            "router_2_lofo_sep": router_fit_2.lofo_sep_score,
            "gen1_expert1_egglog_m3": exp1_m3.diag,
            "gen2_expert2_egglog_m3": exp2_m3.diag,
            "gen2_e2_prompt_locked_sweep": gen2_e2_sweep_log,
            "ablation_expert1_1form": exp1_1f.diag,
            "ablation_expert2_1form": exp2_1f.diag,
            "ablation_e2_prompt_locked_sweep": ab_e2_sweep_log,
        });
        let timings_json = json!({
            "arm_r2_gen0_frozen_24l": arm0_wall,
            "arm_r2_gen1_egglog_m3_e1": arm1_wall,
            "arm_r2_gen2_stacked_egglog_m3_e2": arm2_wall,
            "arm_r2_gen2_1form_ablation": arm3_wall,
            "arm_r2_gen2_quad_hybrid_qwen3": arm4_wall,
            "qwen3_load_sec": qwen3_load_sec,
            "qwen3_escalations": escalated_indices.len(),
            "qwen3_rescued_public_checks": qwen3_rescued_public,
        });

        let report = sort_json_value(&json!({
            "format": STACKED_EGGLOG_RSI_V2_FORMAT,
            "status": "completed",
            "regime": "sleep_consolidation",
            "alpha_spent": 0.0,
            "teacher_calls": 0,
            "ground_truth_peeking": false,
            "cross_arm_memoization": false,
            "pure_prose_no_inline_formulas": true,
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
            "gpu_wall_cap_secs": DEFAULT_R2_WALL_CAP_SECS,
            "within_gpu_wall_cap": total_wall_secs <= DEFAULT_R2_WALL_CAP_SECS,
            "issue_149_lora_audit": lora_audit,
            "optimizer_updates": total_optimizer_updates,
            "optimizer_updates_breakdown": {
                "arm_r2_gen0_frozen_24l": 0,
                "arm_r2_gen1_egglog_m3_e1": gen1_updates,
                "arm_r2_gen2_stacked_egglog_m3_e2": gen2_updates,
                "arm_r2_gen2_1form_ablation": ablation_updates,
                "arm_r2_gen2_quad_hybrid_qwen3": gen2_updates,
            },
            "growth_and_birth_invariance": growth_json,
            "retention_verification": retention_json,
            "self_play_unlock_telemetry": self_play_json,
            "consolidation_and_routing_diagnostics": routing_json,
            "arm_timings_sec": timings_json,
            "suite_hygiene": hygiene,
            "blind_lockbox_aggregate_verdict": aggregate_verdict,
            "blind_lockbox_receipt": receipt,
        }));

        assert_no_host_local_leaks(&report)?;
        let out_path = cfg.run_root.join(STACKED_EGGLOG_RSI_V2_RESULTS_FILE);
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
    fn default_off_contract_r2_holds() {
        let cfg = StackedEgglogRsiV2Config::default();
        assert!(!cfg.enabled);
        let rep = run_stacked_egglog_rsi_v2(&cfg).expect("disabled report");
        assert_eq!(rep["status"], "disabled_default_off");
        assert_eq!(rep["alpha_spent"], 0.0);
        assert_eq!(rep["teacher_calls"], 0);
        assert_eq!(rep["optimizer_updates"], 0);
        assert_eq!(rep["ground_truth_peeking"], false);
        assert_eq!(rep["cross_arm_memoization"], false);
    }

    #[test]
    fn r2_dev_suites_pure_prose_zero_overlap_and_egglog_m3_verified() {
        let t1 = build_r2_dev_tier1_suite(DEFAULT_R2_SEED);
        let t2 = build_r2_dev_tier2_suite(DEFAULT_R2_SEED);
        let dev_ret = build_dev_retention_anchors();
        let eval_ret = build_eval_retention_probes();
        assert_eq!(t1.len(), 16);
        assert_eq!(t2.len(), 16);
        let hygiene =
            verify_r2_suite_hygiene(&t1, &t2, &dev_ret, &eval_ret, None).expect("hygiene pass");
        assert_eq!(hygiene["all_reference_dsl_verified"], true);
        assert_eq!(hygiene["all_dev_pure_prose_verified"], true);
        assert_eq!(hygiene["all_dev_m3_egglog_forms_verified"], 96);
        assert_eq!(hygiene["prior_all_family_overlap"], 0);
        assert_eq!(hygiene["dev_retention_overlap"], 0);
    }

    #[test]
    fn r2_pure_prose_gate_rejects_inline_formulas() {
        let bad = "Rule:\n- Compute x = a + b.\nPublic check 1: a = 1, b = 2 => 3\n";
        assert!(verify_pure_prose_rule_no_inline_formulas("bad", bad).is_err());
    }

    #[test]
    fn r2_egglog_bytecode_compression_preserves_semantics() {
        let t1 = build_r2_dev_tier1_suite(DEFAULT_R2_SEED);
        let t2 = build_r2_dev_tier2_suite(DEFAULT_R2_SEED);
        for task in t1.iter().chain(t2.iter()) {
            let parsed = parse_prompt_problem(&task.prompt).unwrap();
            let full = format!(
                "fn solve({}) {{\n    {}",
                parsed.param_names.join(", "),
                task.reference_dsl
            );
            let ast = parse_dsl_program(&full).unwrap();
            let (raw_bc, opt_bc, prog) = egglog_compress_verified_ast_r2(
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
    fn stripped_public_tasks_r2_firewall_rejects_leaks() {
        let leaky = json!({
            "schema_version": ENVLAB_R2_PUBLIC_SCHEMA,
            "lockbox_id": "envlab-stacked-egglog-rsi-lockbox-v2",
            "tasks": [{
                "task_id": "t0",
                "cohort_index": 0,
                "episode_index": 0,
                "prompt": "x",
                "expected": {"answer": 42}
            }]
        });
        assert!(verify_stripped_r2_public_tasks(&leaky).is_err());
    }
}

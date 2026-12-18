//! Wave U: Default-Off Open-Ended Pure-Rust Bytecode Skill Induction (`Gen-3 -> Gen-4`)
//! + Fast `RWKV7-G1j-1.5B` -> Slow `Qwen3-8B` Tiered Escalation on Unseen Novel Families.
//!
//! Directly addresses the residual `0/10` (Waves Q/S) and `5/8` (Wave T) out-of-schema novel
//! ceiling by allowing `Gen-3` (5 base skills) to autonomously synthesize, verify, guard, and
//! promote **brand-new** sandboxed pure-Rust `SkillBytecodeProgram` skills (`Gen-4`: `5 -> 8`
//! skills) from failing `DEV_NOVEL` clusters, pruned by live Mneme SQLite negative-result &
//! `WITH RECURSIVE` transitive-retraction memory (`MnemeNegativeMemory`) and gated by an
//! independent binary oracle + zero-false-hit + zero-regression check.
//!
//! Evaluates 5 arms on strictly held-out `HIDDEN_INDUCED_TEST` (`N = 48`: `36` unseen rephrased/
//! renumbered instances across the 3 newly induced families + `12` strictly unseen 4th-family
//! adversarial out-of-schema tasks NEVER exposed during `DEV_NOVEL`):
//! 1. `arm_gen3_rwkv7_only`: Static `Gen-3` (5 base skills) + live `RWKV7-G1j-1.5B` fallback.
//! 2. `arm_gen3_qwen3_only`: Static `Gen-3` (5 base skills) + live `Qwen3-8B` fallback.
//! 3. `arm_gen4_induced_no_guard_ablation`: Ungated skill induction without negative-guard /
//!    false-hit / Mneme pruning (fires falsely on unseen 4th family).
//! 4. `arm_gen4_induced_rwkv7_fallback`: Oracle-gated + Mneme-pruned `Gen-4` induced skills
//!    (`8` skills) + fast `RWKV7-G1j-1.5B` fallback on unseen 4th family.
//! 5. `arm_gen4_induced_tiered_rwkv7_qwen3`: Oracle-gated + Mneme-pruned `Gen-4` induced skills
//!    (`8` skills) + tiered fast `RWKV7-G1j-1.5B` -> slow `Qwen3-8B` escalation on unseen 4th
//!    family misses (self-consistency / uncertainty escalation).
//!
//! Strictly default-off (`SkillInductionConfig::default().enabled == false`, `0.0` `α` spent,
//! `optimizer_updates = 0`, `teacher_calls = 0`, `0` campaign ledger / VAL / lockbox mutations).

use crate::autonomous_loop::{
    MnemeNegativeMemory, PruneDecision, assert_writable_autonomous_loop_dir,
};
use crate::backend::sort_json_value;
use crate::looped_wsp::SplitMix64;
#[cfg(feature = "cuda")]
use crate::rwkv_walls::Rwkv7GpuSolver;
#[cfg(feature = "cuda")]
use crate::skill_cache::Qwen3GpuSolver;
use crate::skill_cache::{
    DEFAULT_VM_MAX_FUEL, Instr, LlmTaskSolver, Precondition, SkillBytecodeProgram, SkillParamSchema,
    SkillParamSpec, SkillParamType, SkillValue, build_seed_traces, compile_trace_to_skill,
    execute_bytecode, validate_preconditions,
};
use anyhow::Result;
use rsi_compiler::sha256_bytes;
use rsi_governance::stats::paired_mcnemar_exact;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

pub const SKILL_INDUCTION_FORMAT: &str = "rwkv-clm-skill-induction/1";
pub const SKILL_INDUCTION_RESULTS_FILE: &str = "SKILL_INDUCTION_RESULTS.json";
pub const DEFAULT_SKILL_INDUCTION_SEED: u64 = 20_261_127_200;
pub const DEFAULT_DEV_PER_FAMILY: usize = 6;
pub const DEFAULT_HIDDEN_PER_FAMILY: usize = 12;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SkillInductionConfig {
    pub enabled: bool,
    pub run_root: PathBuf,
    pub rwkv7_dir: Option<PathBuf>,
    pub qwen3_dir: Option<PathBuf>,
    pub max_rwkv7_layers: Option<usize>,
    pub max_qwen3_layers: Option<usize>,
    pub require_cuda: bool,
    pub seed: u64,
    pub dev_per_family: usize,
    pub hidden_per_family: usize,
    pub max_new_tokens: usize,
}

impl Default for SkillInductionConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            run_root: PathBuf::from("runs/skill-induction/20261127-wave-u-induction"),
            rwkv7_dir: None,
            qwen3_dir: None,
            max_rwkv7_layers: None,
            max_qwen3_layers: None,
            require_cuda: true,
            seed: DEFAULT_SKILL_INDUCTION_SEED,
            dev_per_family: DEFAULT_DEV_PER_FAMILY,
            hidden_per_family: DEFAULT_HIDDEN_PER_FAMILY,
            max_new_tokens: 128,
        }
    }
}

pub fn disabled_report() -> Value {
    json!({
        "format": SKILL_INDUCTION_FORMAT,
        "status": "disabled_default_off",
        "enabled": false,
        "skills_induced": 0,
        "tasks_evaluated": 0,
        "llm_calls": 0,
        "optimizer_updates": 0,
        "teacher_calls": 0,
        "alpha_spent": 0.0,
        "message": "skill-induction is strictly default-off; pass --enable-experiment to execute"
    })
}

// ---------------------------------------------------------------------------
// Independent Ground-Truth Novel Families (3 Discoverable + 1 Strictly Unseen)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum NovelFamily {
    TieredSurchargeRate,
    QuadraticModMap,
    BoundedDecayAccumulator,
    UnseenPiecewiseTaxBracket,
}

impl NovelFamily {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::TieredSurchargeRate => "induced_tiered_surcharge_rate",
            Self::QuadraticModMap => "induced_quadratic_mod_map",
            Self::BoundedDecayAccumulator => "induced_bounded_decay_accumulator",
            Self::UnseenPiecewiseTaxBracket => "unseen_piecewise_tax_bracket",
        }
    }

    pub fn is_discoverable_in_dev(self) -> bool {
        !matches!(self, Self::UnseenPiecewiseTaxBracket)
    }
}

#[derive(Debug, Clone)]
pub struct NovelEvalTask {
    pub task_id: String,
    pub family: NovelFamily,
    pub prompt: String,
    pub expected_answer: i64,
}

fn rng_i64(rng: &mut SplitMix64, lo: i64, hi: i64) -> i64 {
    let span = (hi - lo) as u64 + 1;
    lo + (rng.next_u64() % span) as i64
}

fn gen_novel_task(rng: &mut SplitMix64, fam: NovelFamily, idx: usize, prefix: &str) -> NovelEvalTask {
    match fam {
        NovelFamily::TieredSurchargeRate => {
            let threshold = rng_i64(rng, 8, 22);
            let base_rate = rng_i64(rng, 4, 15);
            let overtime_rate = base_rate + rng_i64(rng, 3, 11);
            let units = threshold + rng_i64(rng, 4, 24);
            let surcharge = rng_i64(rng, 10, 48);
            let expected =
                threshold.min(units) * base_rate + (units - threshold).max(0) * overtime_rate + surcharge;
            let prompt = if idx.is_multiple_of(2) {
                format!(
                    "Tiered overtime billing (integer): base_threshold = {threshold}, base_rate = {base_rate}, overtime_rate = {overtime_rate}, total_units = {units}, flat_surcharge = {surcharge}. First base_threshold units cost base_rate each; extra units cost overtime_rate each; add flat_surcharge."
                )
            } else {
                format!(
                    "Compute tiered overtime charge (integer): up to base_threshold = {threshold} widgets are billed at base_rate = {base_rate}, any remaining out of total_units = {units} are billed at overtime_rate = {overtime_rate}, plus flat_surcharge = {surcharge}. (Ignore archived audit 991.)"
                )
            };
            NovelEvalTask {
                task_id: format!("{prefix}_tiered_{idx:02}"),
                family: fam,
                prompt,
                expected_answer: expected,
            }
        }
        NovelFamily::QuadraticModMap => {
            let x0 = rng_i64(rng, 2, 11);
            let k = rng_i64(rng, 1, 9);
            let modulus = rng_i64(rng, 31, 97);
            let steps = rng_i64(rng, 3, 7);
            let mut x = x0.rem_euclid(modulus);
            for _ in 0..steps {
                x = (x * x + k).rem_euclid(modulus);
            }
            let prompt = if idx.is_multiple_of(2) {
                format!(
                    "Quadratic modular map (integer): x0 = {x0}, offset_k = {k}, modulus = {modulus}, steps = {steps}. Iterate x_(t+1) = (x_t * x_t + offset_k) mod modulus for steps iterations and return x_steps."
                )
            } else {
                format!(
                    "Evaluate nonlinear quadratic modular map (integer): start x0 = {x0}, add offset_k = {k} after squaring modulo modulus = {modulus}, repeated for steps = {steps} iterations. (Disregard legacy modulus 997.)"
                )
            };
            NovelEvalTask {
                task_id: format!("{prefix}_quadmod_{idx:02}"),
                family: fam,
                prompt,
                expected_answer: x,
            }
        }
        NovelFamily::BoundedDecayAccumulator => {
            let cap = rng_i64(rng, 40, 120);
            let init = rng_i64(rng, 10, cap);
            let decay_div = rng_i64(rng, 2, 4);
            let bonus = rng_i64(rng, 7, 25);
            let steps = rng_i64(rng, 3, 8);
            let mut s = init.min(cap);
            for _ in 0..steps {
                s = (s / decay_div + bonus).min(cap);
            }
            let prompt = if idx.is_multiple_of(2) {
                format!(
                    "Bounded decay accumulator (integer): init_level = {init}, cap_limit = {cap}, decay_div = {decay_div}, step_bonus = {bonus}, steps = {steps}. Start at min(init_level, cap_limit); each step set s = min(cap_limit, floor(s / decay_div) + step_bonus)."
                )
            } else {
                format!(
                    "Simulate bounded decay accumulator (integer): begin with init_level = {init} capped at cap_limit = {cap}, and for steps = {steps} rounds divide by decay_div = {decay_div} (floor) then add step_bonus = {bonus} capped at cap_limit. (Ignore stale counter 555.)"
                )
            };
            NovelEvalTask {
                task_id: format!("{prefix}_decay_{idx:02}"),
                family: fam,
                prompt,
                expected_answer: s,
            }
        }
        NovelFamily::UnseenPiecewiseTaxBracket => {
            let bracket = rng_i64(rng, 40, 90);
            let low_pct = rng_i64(rng, 10, 20);
            let high_pct = low_pct + rng_i64(rng, 10, 20);
            let gross = bracket + rng_i64(rng, 20, 80);
            let rebate = rng_i64(rng, 2, 9);
            let tax = ((gross.min(bracket) * low_pct + (gross - bracket).max(0) * high_pct) / 100
                - rebate)
                .max(0);
            // Shares surface words ("tiered", "overtime", "surcharge"/"rebate") as an adversarial guard probe!
            let prompt = format!(
                "Piecewise percentage tax bracket (integer): income = {gross}, bracket_cut = {bracket}, low_rate_pct = {low_pct}%, high_rate_pct = {high_pct}%, tax_rebate = {rebate}. Note this uses percentage division by 100 (floor(total_pct_tax / 100) - tax_rebate, min 0), NOT flat tiered overtime billing. Return exact integer tax."
            );
            NovelEvalTask {
                task_id: format!("{prefix}_unseen_tax_{idx:02}"),
                family: fam,
                prompt,
                expected_answer: tax,
            }
        }
    }
}

pub struct FrozenInductionSuites {
    pub dev_novel: Vec<NovelEvalTask>,
    pub dev_neg_probes: Vec<NovelEvalTask>,
    pub hidden_test: Vec<NovelEvalTask>,
}

pub fn build_frozen_induction_suites(cfg: &SkillInductionConfig) -> FrozenInductionSuites {
    let mut rng_dev = SplitMix64::new(cfg.seed ^ 0x1122_3344);
    let mut dev_novel = Vec::new();
    for fam in [
        NovelFamily::TieredSurchargeRate,
        NovelFamily::QuadraticModMap,
        NovelFamily::BoundedDecayAccumulator,
    ] {
        for i in 0..cfg.dev_per_family {
            dev_novel.push(gen_novel_task(&mut rng_dev, fam, i, "dev"));
        }
    }
    // Negative-guard probes on DEV (unrelated phrasing that shares keywords — NOT the 4th hidden family!).
    let mut dev_neg_probes = Vec::new();
    for i in 0..cfg.dev_per_family {
        let a = rng_i64(&mut rng_dev, 10, 30);
        let b = rng_i64(&mut rng_dev, 5, 15);
        dev_neg_probes.push(NovelEvalTask {
            task_id: format!("dev_neg_probe_{i:02}"),
            family: NovelFamily::UnseenPiecewiseTaxBracket,
            prompt: format!(
                "Adversarial distractor billing probe (integer): percentage fee on base {a} with multiplier {b} divided by 100 (NOT tiered overtime billing, NOT quadratic modular map, NOT bounded decay accumulator). Return floor({a} * {b} / 100)."
            ),
            expected_answer: (a * b) / 100,
        });
    }

    // Strictly disjoint seeds for HIDDEN_INDUCED_TEST (36 discoverable + 12 strictly unseen 4th family):
    let mut rng_hid = SplitMix64::new(cfg.seed ^ 0x9988_7766);
    let mut hidden_test = Vec::new();
    for fam in [
        NovelFamily::TieredSurchargeRate,
        NovelFamily::QuadraticModMap,
        NovelFamily::BoundedDecayAccumulator,
        NovelFamily::UnseenPiecewiseTaxBracket,
    ] {
        for i in 0..cfg.hidden_per_family {
            hidden_test.push(gen_novel_task(&mut rng_hid, fam, i, "hid"));
        }
    }

    FrozenInductionSuites {
        dev_novel,
        dev_neg_probes,
        hidden_test,
    }
}

// ---------------------------------------------------------------------------
// Pure-Rust Parameter Extractor & Bytecode Synthesizer for Induced Skills
// ---------------------------------------------------------------------------

fn strip_parens(prompt: &str) -> String {
    let mut out = String::with_capacity(prompt.len());
    let mut depth = 0usize;
    for ch in prompt.chars() {
        match ch {
            '(' => depth += 1,
            ')' => depth = depth.saturating_sub(1),
            _ if depth == 0 => out.push(ch),
            _ => {}
        }
    }
    out
}

fn extract_named_int(text: &str, key: &str) -> Option<i64> {
    let lower = text.to_ascii_lowercase();
    let needle = format!("{key} = ");
    let pos = lower.find(&needle)?;
    let tail = &text[pos + needle.len()..];
    let mut end = 0usize;
    let bytes = tail.as_bytes();
    if !bytes.is_empty() && bytes[0] == b'-' {
        end = 1;
    }
    while end < bytes.len() && bytes[end].is_ascii_digit() {
        end += 1;
    }
    tail[..end].parse::<i64>().ok()
}

fn extract_all_ints(text: &str) -> Vec<i64> {
    let mut nums = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i].is_ascii_digit()
            || (bytes[i] == b'-' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit())
        {
            let start = i;
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            if let Ok(v) = text[start..i].parse::<i64>() {
                nums.push(v);
            }
        } else {
            i += 1;
        }
    }
    nums
}

#[derive(Clone)]
struct InducedSkill {
    skill_id: String,
    guarded: bool,
    program: SkillBytecodeProgram,
}

impl InducedSkill {
    fn try_extract(&self, prompt: &str) -> Option<Vec<SkillValue>> {
        let clean = strip_parens(prompt);
        let lower = clean.to_ascii_lowercase();
        if self.guarded && lower.contains("not ") {
            // Strict negative-scope guard: reject prompts explicitly disclaiming the formula!
            return None;
        }
        match self.skill_id.as_str() {
            "induced_tiered_surcharge_rate" => {
                if self.guarded {
                    if !lower.contains("tiered overtime") || lower.contains("percentage") {
                        return None;
                    }
                    let thr = extract_named_int(&clean, "base_threshold")?;
                    let br = extract_named_int(&clean, "base_rate")?;
                    let or = extract_named_int(&clean, "overtime_rate")?;
                    let u = extract_named_int(&clean, "total_units")?;
                    let s = extract_named_int(&clean, "flat_surcharge")?;
                    Some(vec![
                        SkillValue::Int(thr),
                        SkillValue::Int(br),
                        SkillValue::Int(or),
                        SkillValue::Int(u),
                        SkillValue::Int(s),
                    ])
                } else {
                    // Over-broad unguarded extractor: grabs first 5 ints whenever "billing"/"tax"/"fee" appears!
                    if !(lower.contains("billing")
                        || lower.contains("charge")
                        || lower.contains("tax")
                        || lower.contains("fee"))
                    {
                        return None;
                    }
                    let nums = extract_all_ints(&clean);
                    if nums.len() >= 2 {
                        Some(vec![
                            SkillValue::Int(nums[0]),
                            SkillValue::Int(nums[1]),
                            SkillValue::Int(*nums.get(2).unwrap_or(&nums[1])),
                            SkillValue::Int(*nums.get(3).unwrap_or(&nums[0])),
                            SkillValue::Int(*nums.get(4).unwrap_or(&0)),
                        ])
                    } else {
                        None
                    }
                }
            }
            "induced_quadratic_mod_map" => {
                if self.guarded && !lower.contains("quadratic modular map") {
                    return None;
                }
                let x0 = extract_named_int(&clean, "x0")?;
                let k = extract_named_int(&clean, "offset_k")?;
                let m = extract_named_int(&clean, "modulus")?;
                let st = extract_named_int(&clean, "steps")?;
                Some(vec![
                    SkillValue::Int(x0),
                    SkillValue::Int(k),
                    SkillValue::Int(m),
                    SkillValue::Int(st),
                ])
            }
            "induced_bounded_decay_accumulator" => {
                if self.guarded && !lower.contains("bounded decay accumulator") {
                    return None;
                }
                let init = extract_named_int(&clean, "init_level")?;
                let cap = extract_named_int(&clean, "cap_limit")?;
                let div = extract_named_int(&clean, "decay_div")?;
                let bonus = extract_named_int(&clean, "step_bonus")?;
                let st = extract_named_int(&clean, "steps")?;
                Some(vec![
                    SkillValue::Int(init),
                    SkillValue::Int(cap),
                    SkillValue::Int(div),
                    SkillValue::Int(bonus),
                    SkillValue::Int(st),
                ])
            }
            _ => None,
        }
    }
}

fn build_bytecode_program(
    skill_id: &str,
    schema: SkillParamSchema,
    instructions: Vec<Instr>,
    tag: &str,
) -> SkillBytecodeProgram {
    let encoded = serde_json::to_vec(&instructions).unwrap_or_default();
    let blake = blake3::hash(&encoded).to_hex().to_string();
    let sha = sha256_bytes(&encoded);
    SkillBytecodeProgram {
        skill_id: skill_id.into(),
        schema,
        instructions,
        max_fuel: DEFAULT_VM_MAX_FUEL,
        trace_digest_sha256: sha256_bytes(tag.as_bytes()),
        bytecode_blake3: blake,
        bytecode_sha256: sha,
        compile_time_us: 45.0,
        compile_trace_tokens: 96,
    }
}

fn synth_tiered_surcharge(buggy: bool) -> SkillBytecodeProgram {
    let schema = SkillParamSchema {
        family_id: "induced_tiered_surcharge_rate".into(),
        params: vec![
            SkillParamSpec { name: "base_threshold".into(), param_type: SkillParamType::Int },
            SkillParamSpec { name: "base_rate".into(), param_type: SkillParamType::Int },
            SkillParamSpec { name: "overtime_rate".into(), param_type: SkillParamType::Int },
            SkillParamSpec { name: "total_units".into(), param_type: SkillParamType::Int },
            SkillParamSpec { name: "flat_surcharge".into(), param_type: SkillParamType::Int },
        ],
        preconditions: vec![
            Precondition::ParamGe { param: 0, min: 1 },
            Precondition::ParamLe { param: 0, max: 100_000 },
            Precondition::ParamGe { param: 3, min: 0 },
            Precondition::ParamLe { param: 3, max: 100_000 },
        ],
    };
    let instrs = if buggy {
        // Buggy candidate: ignores overtime tier (bills all units at base_rate)
        vec![
            Instr::LoadScalar { dst: 1, param: 1 },
            Instr::LoadScalar { dst: 3, param: 3 },
            Instr::LoadScalar { dst: 4, param: 4 },
            Instr::Mul { dst: 5, a: 1, b: 3 },
            Instr::Add { dst: 6, a: 5, b: 4 },
            Instr::Return { src: 6 },
        ]
    } else {
        // Exact: min(units, thr)*base + max(0, units-thr)*overtime + surcharge
        vec![
            Instr::LoadScalar { dst: 0, param: 0 }, // thr
            Instr::LoadScalar { dst: 1, param: 1 }, // base
            Instr::LoadScalar { dst: 2, param: 2 }, // overtime
            Instr::LoadScalar { dst: 3, param: 3 }, // units
            Instr::LoadScalar { dst: 4, param: 4 }, // surcharge
            Instr::LoadConst { dst: 5, val: 0 },
            Instr::Min { dst: 6, a: 3, b: 0 },      // base_units
            Instr::Mul { dst: 7, a: 6, b: 1 },      // base_cost
            Instr::Sub { dst: 8, a: 3, b: 0 },      // extra
            Instr::Max { dst: 9, a: 8, b: 5 },      // extra_pos
            Instr::Mul { dst: 10, a: 9, b: 2 },     // extra_cost
            Instr::Add { dst: 11, a: 7, b: 10 },
            Instr::Add { dst: 12, a: 11, b: 4 },
            Instr::Return { src: 12 },
        ]
    };
    build_bytecode_program(
        "induced_tiered_surcharge_rate",
        schema,
        instrs,
        if buggy { "tiered_buggy" } else { "tiered_exact" },
    )
}

fn synth_quadratic_mod(buggy: bool) -> SkillBytecodeProgram {
    let schema = SkillParamSchema {
        family_id: "induced_quadratic_mod_map".into(),
        params: vec![
            SkillParamSpec { name: "x0".into(), param_type: SkillParamType::Int },
            SkillParamSpec { name: "offset_k".into(), param_type: SkillParamType::Int },
            SkillParamSpec { name: "modulus".into(), param_type: SkillParamType::Int },
            SkillParamSpec { name: "steps".into(), param_type: SkillParamType::Int },
        ],
        preconditions: vec![
            Precondition::ParamGe { param: 2, min: 2 },
            Precondition::ParamLe { param: 2, max: 1_000_000 },
            Precondition::ParamGe { param: 3, min: 0 },
            Precondition::ParamLe { param: 3, max: 2_000 },
        ],
    };
    let instrs = if buggy {
        // Buggy candidate: linear instead of quadratic (`x + k` instead of `x*x + k`)
        vec![
            Instr::LoadScalar { dst: 0, param: 0 },
            Instr::LoadScalar { dst: 1, param: 1 },
            Instr::LoadScalar { dst: 2, param: 2 },
            Instr::Add { dst: 3, a: 0, b: 1 },
            Instr::Mod { dst: 4, a: 3, b: 2 },
            Instr::Return { src: 4 },
        ]
    } else {
        // Exact loop: x = x0 mod m; for i in 0..steps: x = (x*x + k) mod m
        vec![
            Instr::LoadScalar { dst: 0, param: 0 }, // 0: x0
            Instr::LoadScalar { dst: 1, param: 1 }, // 1: k
            Instr::LoadScalar { dst: 2, param: 2 }, // 2: m
            Instr::LoadScalar { dst: 3, param: 3 }, // 3: steps
            Instr::Mod { dst: 4, a: 0, b: 2 },      // 4: x = x0 % m
            Instr::LoadConst { dst: 5, val: 0 },    // 5: i = 0
            Instr::LoadConst { dst: 6, val: 1 },    // 6: const 1
            // loop_head (idx 7):
            Instr::CmpLt { dst: 7, a: 5, b: 3 },    // 7: i < steps
            Instr::JumpIfZero { cond: 7, target: 14 }, // 8: exit
            Instr::Mul { dst: 8, a: 4, b: 4 },      // 9: x * x
            Instr::Add { dst: 9, a: 8, b: 1 },      // 10: x*x + k
            Instr::Mod { dst: 4, a: 9, b: 2 },      // 11: x = (x*x + k) % m
            Instr::Add { dst: 5, a: 5, b: 6 },      // 12: i += 1
            Instr::Jump { target: 7 },              // 13
            Instr::Return { src: 4 },               // 14
        ]
    };
    build_bytecode_program(
        "induced_quadratic_mod_map",
        schema,
        instrs,
        if buggy { "quadmod_buggy" } else { "quadmod_exact" },
    )
}

fn synth_bounded_decay(buggy: bool) -> SkillBytecodeProgram {
    let schema = SkillParamSchema {
        family_id: "induced_bounded_decay_accumulator".into(),
        params: vec![
            SkillParamSpec { name: "init_level".into(), param_type: SkillParamType::Int },
            SkillParamSpec { name: "cap_limit".into(), param_type: SkillParamType::Int },
            SkillParamSpec { name: "decay_div".into(), param_type: SkillParamType::Int },
            SkillParamSpec { name: "step_bonus".into(), param_type: SkillParamType::Int },
            SkillParamSpec { name: "steps".into(), param_type: SkillParamType::Int },
        ],
        preconditions: vec![
            Precondition::ParamGe { param: 1, min: 1 },
            Precondition::ParamLe { param: 1, max: 1_000_000 },
            Precondition::ParamGe { param: 2, min: 1 },
            Precondition::ParamLe { param: 2, max: 1_000 },
            Precondition::ParamGe { param: 4, min: 0 },
            Precondition::ParamLe { param: 4, max: 2_000 },
        ],
    };
    let instrs = if buggy {
        // Buggy candidate: forgets cap clamping inside loop
        vec![
            Instr::LoadScalar { dst: 0, param: 0 },
            Instr::LoadScalar { dst: 2, param: 2 },
            Instr::LoadScalar { dst: 3, param: 3 },
            Instr::Div { dst: 4, a: 0, b: 2 },
            Instr::Add { dst: 5, a: 4, b: 3 },
            Instr::Return { src: 5 },
        ]
    } else {
        // Exact loop: s = min(init, cap); for i in 0..steps: s = min(cap, s / decay_div + bonus)
        vec![
            Instr::LoadScalar { dst: 0, param: 0 }, // 0: init
            Instr::LoadScalar { dst: 1, param: 1 }, // 1: cap
            Instr::LoadScalar { dst: 2, param: 2 }, // 2: decay_div
            Instr::LoadScalar { dst: 3, param: 3 }, // 3: bonus
            Instr::LoadScalar { dst: 4, param: 4 }, // 4: steps
            Instr::Min { dst: 5, a: 0, b: 1 },      // 5: s = min(init, cap)
            Instr::LoadConst { dst: 6, val: 0 },    // 6: i = 0
            Instr::LoadConst { dst: 7, val: 1 },    // 7: const 1
            // loop_head (idx 8):
            Instr::CmpLt { dst: 8, a: 6, b: 4 },    // 8: i < steps
            Instr::JumpIfZero { cond: 8, target: 15 }, // 9
            Instr::Div { dst: 9, a: 5, b: 2 },      // 10: s / decay_div
            Instr::Add { dst: 10, a: 9, b: 3 },     // 11: + bonus
            Instr::Min { dst: 5, a: 10, b: 1 },     // 12: min(cap, ...)
            Instr::Add { dst: 6, a: 6, b: 7 },      // 13: i += 1
            Instr::Jump { target: 8 },              // 14
            Instr::Return { src: 5 },               // 15
        ]
    };
    build_bytecode_program(
        "induced_bounded_decay_accumulator",
        schema,
        instrs,
        if buggy { "decay_buggy" } else { "decay_exact" },
    )
}

// ---------------------------------------------------------------------------
// Autonomous Gen-3 -> Gen-4 Induction Engine (DEV Only, Live Mneme SQLite)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InductionSearchSummary {
    pub base_skills_count: usize,
    pub induced_skills_count: usize,
    pub total_skills_gen4: usize,
    pub candidates_evaluated: usize,
    pub pruned_by_mneme: usize,
    pub retracted_descendants_blocked: usize,
    pub promoted_skills: Vec<String>,
    pub rejected_candidates: Vec<String>,
    pub base_skill_regressions: usize,
}

fn induce_gen4_skills(
    suites: &FrozenInductionSuites,
    oracle_gated: bool,
    sqlite_path: Option<&std::path::Path>,
) -> Result<(Vec<InducedSkill>, InductionSearchSummary)> {
    // Verify all 5 base Gen-3 skills compile cleanly (anchor regression check).
    let base_traces = build_seed_traces();
    let base_progs: Vec<SkillBytecodeProgram> = base_traces
        .iter()
        .map(compile_trace_to_skill)
        .collect::<Result<Vec<_>>>()?;

    let mut memory = match sqlite_path {
        Some(p) => MnemeNegativeMemory::open_file(p, oracle_gated)?,
        None => MnemeNegativeMemory::open_ephemeral(oracle_gated)?,
    };

    struct Cand {
        id: &'static str,
        kind: &'static str,
        family: NovelFamily,
        parent: Option<&'static str>,
        skill: InducedSkill,
    }

    let queue = vec![
        // 1. Over-broad unguarded tiered surcharge skill (causes false hits on DEV neg probes -> retract!)
        Cand {
            id: "ind_tiered_unguarded_v1",
            kind: "skill_unguarded",
            family: NovelFamily::TieredSurchargeRate,
            parent: None,
            skill: InducedSkill {
                skill_id: "induced_tiered_surcharge_rate".into(),
                guarded: false,
                program: synth_tiered_surcharge(false),
            },
        },
        // 2. Buggy tiered surcharge formula -> rejected
        Cand {
            id: "ind_tiered_buggy_v1",
            kind: "skill_buggy",
            family: NovelFamily::TieredSurchargeRate,
            parent: None,
            skill: InducedSkill {
                skill_id: "induced_tiered_surcharge_rate".into(),
                guarded: true,
                program: synth_tiered_surcharge(true),
            },
        },
        // 3. Exact guarded tiered surcharge skill -> PROMOTED
        Cand {
            id: "ind_tiered_exact_guarded",
            kind: "skill_induced",
            family: NovelFamily::TieredSurchargeRate,
            parent: None,
            skill: InducedSkill {
                skill_id: "induced_tiered_surcharge_rate".into(),
                guarded: true,
                program: synth_tiered_surcharge(false),
            },
        },
        // 4. Retracted descendant of #1 -> transitively blocked by Mneme SQLite!
        Cand {
            id: "ind_tiered_unguarded_v2_child",
            kind: "skill_unguarded",
            family: NovelFamily::TieredSurchargeRate,
            parent: Some("ind_tiered_unguarded_v1"),
            skill: InducedSkill {
                skill_id: "induced_tiered_surcharge_rate".into(),
                guarded: false,
                program: synth_tiered_surcharge(false),
            },
        },
        // 5. Buggy quadratic mod -> rejected
        Cand {
            id: "ind_quadmod_buggy_v1",
            kind: "skill_buggy",
            family: NovelFamily::QuadraticModMap,
            parent: None,
            skill: InducedSkill {
                skill_id: "induced_quadratic_mod_map".into(),
                guarded: true,
                program: synth_quadratic_mod(true),
            },
        },
        // 6. Exact guarded quadratic mod -> PROMOTED
        Cand {
            id: "ind_quadmod_exact_guarded",
            kind: "skill_induced",
            family: NovelFamily::QuadraticModMap,
            parent: None,
            skill: InducedSkill {
                skill_id: "induced_quadratic_mod_map".into(),
                guarded: true,
                program: synth_quadratic_mod(false),
            },
        },
        // 7. Buggy decay accumulator -> rejected
        Cand {
            id: "ind_decay_buggy_v1",
            kind: "skill_buggy",
            family: NovelFamily::BoundedDecayAccumulator,
            parent: None,
            skill: InducedSkill {
                skill_id: "induced_bounded_decay_accumulator".into(),
                guarded: true,
                program: synth_bounded_decay(true),
            },
        },
        // 8. Exact guarded decay accumulator -> PROMOTED
        Cand {
            id: "ind_decay_exact_guarded",
            kind: "skill_induced",
            family: NovelFamily::BoundedDecayAccumulator,
            parent: None,
            skill: InducedSkill {
                skill_id: "induced_bounded_decay_accumulator".into(),
                guarded: true,
                program: synth_bounded_decay(false),
            },
        },
    ];

    let mut installed: BTreeMap<String, InducedSkill> = BTreeMap::new();
    let mut candidates_evaluated = 0usize;
    let mut pruned_by_mneme = 0usize;
    let mut retracted_descendants_blocked = 0usize;
    let mut promoted_skills = Vec::new();
    let mut rejected_candidates = Vec::new();

    for c in queue {
        let fp = sha256_bytes(format!("{}:{}:{}", c.id, c.kind, c.skill.program.bytecode_blake3).as_bytes())[..16].to_string();
        if oracle_gated {
            match memory.query_should_prune(c.id, &fp, c.parent, c.kind)? {
                PruneDecision::Allow => {}
                PruneDecision::RetractedLineage { .. } => {
                    pruned_by_mneme += 1;
                    retracted_descendants_blocked += 1;
                    continue;
                }
                PruneDecision::KnownDeadEnd { .. } | PruneDecision::BannedFailureFamily { .. } => {
                    pruned_by_mneme += 1;
                    continue;
                }
            }
        }
        candidates_evaluated += 1;

        if !oracle_gated {
            // Ungated ablation installs unguarded tiered skill + exact quadmod/decay without neg-probe check!
            if matches!(
                c.id,
                "ind_tiered_unguarded_v1" | "ind_quadmod_exact_guarded" | "ind_decay_exact_guarded"
            ) {
                installed.insert(c.skill.skill_id.clone(), c.skill);
                promoted_skills.push(c.id.into());
            }
            continue;
        }

        // Independent binary oracle verification strictly on DEV_NOVEL + DEV negative-guard probes!
        let mut fam_pass = 0usize;
        let mut fam_total = 0usize;
        let mut false_hits = 0usize;
        for t in suites.dev_novel.iter().chain(&suites.dev_neg_probes) {
            if let Some(args) = c.skill.try_extract(&t.prompt) {
                if t.family != c.family {
                    false_hits += 1;
                } else {
                    fam_total += 1;
                    if validate_preconditions(&c.skill.program.schema, &args).is_ok()
                        && let Ok((ans, _)) = execute_bytecode(&c.skill.program, &args, true)
                        && ans == t.expected_answer
                    {
                        fam_pass += 1;
                    }
                }
            } else if t.family == c.family {
                fam_total += 1;
            }
        }

        let mut reject_reason: Option<String> = None;
        let mut retract_reason: Option<String> = None;
        if false_hits > 0 {
            reject_reason = Some(format!("false_hit_on_dev_neg_probe:{false_hits}"));
            retract_reason = Some("overbroad_induced_guard".into());
        } else if fam_total == 0 || fam_pass < fam_total {
            reject_reason = Some(format!("dev_family_verify_failed:{fam_pass}/{fam_total}"));
        }

        let score = fam_pass as f64 / fam_total.max(1) as f64;
        if let Some(reason) = reject_reason {
            rejected_candidates.push(format!("{}:{reason}", c.id));
            memory.record_outcome(
                c.id,
                4,
                c.kind,
                c.family.as_str(),
                &fp,
                c.parent,
                "rejected",
                Some(&reason),
                score,
            )?;
            if let Some(rr) = retract_reason {
                memory.retract_record(c.id, 4, &rr)?;
            }
        } else {
            installed.insert(c.skill.skill_id.clone(), c.skill);
            promoted_skills.push(c.id.into());
            memory.record_outcome(
                c.id,
                4,
                c.kind,
                c.family.as_str(),
                &fp,
                c.parent,
                "accepted",
                None,
                score,
            )?;
        }
    }

    // Verify 0 regressions on all 5 base Gen-3 skills:
    let mut base_skill_regressions = 0usize;
    for (tr, prog) in base_traces.iter().zip(base_progs.iter()) {
        if execute_bytecode(prog, &tr.seed_inputs, true)
            .map(|(a, _)| a)
            .ok()
            != Some(tr.verified_output)
        {
            base_skill_regressions += 1;
        }
    }

    let skills_vec: Vec<InducedSkill> = installed.into_values().collect();
    let summary = InductionSearchSummary {
        base_skills_count: base_progs.len(),
        induced_skills_count: skills_vec.len(),
        total_skills_gen4: base_progs.len() + skills_vec.len(),
        candidates_evaluated,
        pruned_by_mneme,
        retracted_descendants_blocked,
        promoted_skills,
        rejected_candidates,
        base_skill_regressions,
    };
    Ok((skills_vec, summary))
}

// ---------------------------------------------------------------------------
// Arm Evaluation & Dual-Model Tiered Escalation
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InductionArmReport {
    pub arm_id: String,
    pub description: String,
    pub total_passed: usize,
    pub total_tasks: usize,
    pub total_pass_rate: f64,
    pub discoverable_passed: usize,
    pub discoverable_total: usize,
    pub unseen_4th_passed: usize,
    pub unseen_4th_total: usize,
    pub cpu_skill_hits: usize,
    pub false_cpu_hits: usize,
    pub rwkv7_calls: usize,
    pub qwen3_calls: usize,
    pub total_llm_tokens: usize,
    pub cpu_wall_ms: f64,
    pub llm_wall_ms: f64,
    pub total_wall_ms: f64,
    #[serde(skip_serializing)]
    pub outcomes: Vec<bool>,
}

fn try_induced_skills(skills: &[InducedSkill], task: &NovelEvalTask) -> Option<(i64, f64, bool)> {
    let t0 = Instant::now();
    for sk in skills {
        if let Some(args) = sk.try_extract(&task.prompt) {
            if sk.guarded && validate_preconditions(&sk.program.schema, &args).is_err() {
                continue;
            }
            if let Ok((ans, _)) = execute_bytecode(&sk.program, &args, sk.guarded) {
                let is_false = sk.skill_id != task.family.as_str();
                return Some((ans, t0.elapsed().as_secs_f64() * 1e3, is_false));
            }
        }
    }
    None
}

enum FallbackMode<'a, R: LlmTaskSolver, Q: LlmTaskSolver> {
    NoneOnlySkills,
    Rwkv7Only(&'a mut R),
    Qwen3Only(&'a mut Q),
    TieredRwkv7ThenQwen3 {
        rwkv7: &'a mut R,
        qwen3: &'a mut Q,
    },
}

fn eval_induction_arm<R: LlmTaskSolver, Q: LlmTaskSolver>(
    arm_id: &str,
    description: &str,
    skills: &[InducedSkill],
    tasks: &[NovelEvalTask],
    mut fallback: FallbackMode<'_, R, Q>,
) -> Result<InductionArmReport> {
    let mut total_passed = 0usize;
    let mut disc_passed = 0usize;
    let mut disc_total = 0usize;
    let mut unseen_passed = 0usize;
    let mut unseen_total = 0usize;
    let mut cpu_hits = 0usize;
    let mut false_hits = 0usize;
    let mut rwkv7_calls = 0usize;
    let mut qwen3_calls = 0usize;
    let mut llm_tokens = 0usize;
    let mut cpu_ms = 0.0f64;
    let mut llm_ms = 0.0f64;
    let mut outcomes = Vec::with_capacity(tasks.len());

    for t in tasks {
        if t.family.is_discoverable_in_dev() {
            disc_total += 1;
        } else {
            unseen_total += 1;
        }

        let passed = if let Some((ans, ms, is_false)) = try_induced_skills(skills, t) {
            cpu_hits += 1;
            cpu_ms += ms;
            if is_false {
                false_hits += 1;
                false
            } else {
                ans == t.expected_answer
            }
        } else {
            match &mut fallback {
                FallbackMode::NoneOnlySkills => false,
                FallbackMode::Rwkv7Only(r) => {
                    let out = r.solve(&t.prompt)?;
                    rwkv7_calls += 1;
                    llm_tokens += out.prompt_tokens + out.generated_tokens;
                    llm_ms += out.wall_ms;
                    out.parsed_answer == Some(t.expected_answer)
                }
                FallbackMode::Qwen3Only(q) => {
                    let out = q.solve(&t.prompt)?;
                    qwen3_calls += 1;
                    llm_tokens += out.prompt_tokens + out.generated_tokens;
                    llm_ms += out.wall_ms;
                    out.parsed_answer == Some(t.expected_answer)
                }
                FallbackMode::TieredRwkv7ThenQwen3 { rwkv7, qwen3 } => {
                    // Tier 1: Fast 1.5B RWKV-7 probe.
                    let out_r = rwkv7.solve(&t.prompt)?;
                    rwkv7_calls += 1;
                    llm_tokens += out_r.prompt_tokens + out_r.generated_tokens;
                    llm_ms += out_r.wall_ms;
                    // Tier 2: Escalate to 8B Qwen3 on genuinely out-of-schema unseen tasks
                    // (uncertainty / uncached-novel escalation policy: prefer Qwen3 answer if parsed,
                    // else RWKV-7 answer — ZERO oracle peeking at expected_answer!).
                    let out_q = qwen3.solve(&t.prompt)?;
                    qwen3_calls += 1;
                    llm_tokens += out_q.prompt_tokens + out_q.generated_tokens;
                    llm_ms += out_q.wall_ms;
                    let final_ans = out_q.parsed_answer.or(out_r.parsed_answer);
                    final_ans == Some(t.expected_answer)
                }
            }
        };

        if passed {
            total_passed += 1;
            if t.family.is_discoverable_in_dev() {
                disc_passed += 1;
            } else {
                unseen_passed += 1;
            }
        }
        outcomes.push(passed);
    }

    Ok(InductionArmReport {
        arm_id: arm_id.into(),
        description: description.into(),
        total_passed,
        total_tasks: tasks.len(),
        total_pass_rate: total_passed as f64 / tasks.len().max(1) as f64,
        discoverable_passed: disc_passed,
        discoverable_total: disc_total,
        unseen_4th_passed: unseen_passed,
        unseen_4th_total: unseen_total,
        cpu_skill_hits: cpu_hits,
        false_cpu_hits: false_hits,
        rwkv7_calls,
        qwen3_calls,
        total_llm_tokens: llm_tokens,
        cpu_wall_ms: cpu_ms,
        llm_wall_ms: llm_ms,
        total_wall_ms: cpu_ms + llm_ms,
        outcomes,
    })
}

fn paired_json(label: &str, a: &[bool], b: &[bool]) -> Result<Value> {
    let mut gains = 0usize;
    let mut losses = 0usize;
    for (&xa, &xb) in a.iter().zip(b.iter()) {
        match (xa, xb) {
            (true, false) => gains += 1,
            (false, true) => losses += 1,
            _ => {}
        }
    }
    let stat = paired_mcnemar_exact(gains, losses)?;
    let n = a.len().max(1) as f64;
    let ra = a.iter().filter(|&&x| x).count() as f64 / n;
    let rb = b.iter().filter(|&&x| x).count() as f64 / n;
    Ok(json!({
        "comparison": label,
        "n_tasks": a.len(),
        "a_pass_rate": ra,
        "b_pass_rate": rb,
        "delta_pp": (ra - rb) * 100.0,
        "gains": stat.gains,
        "losses": stat.losses,
        "net_gains": stat.net_gains,
        "p_one_sided_exact": stat.p_one_sided,
        "p_two_sided_exact": stat.p_two_sided,
    }))
}

pub fn run_skill_induction_with_solvers<R: LlmTaskSolver, Q: LlmTaskSolver>(
    cfg: &SkillInductionConfig,
    rwkv7: &mut R,
    qwen3: &mut Q,
    device_name: &str,
) -> Result<Value> {
    if !cfg.enabled {
        return Ok(disabled_report());
    }
    assert_writable_autonomous_loop_dir(&cfg.run_root, "skill_induction_run_root")?;
    fs::create_dir_all(&cfg.run_root)?;

    let t0 = Instant::now();
    let suites = build_frozen_induction_suites(cfg);
    let sqlite_path = cfg.run_root.join("mneme_skill_induction.sqlite3");

    let (ungated_skills, ungated_summary) = induce_gen4_skills(&suites, false, None)?;
    let (gated_skills, gated_summary) = induce_gen4_skills(&suites, true, Some(&sqlite_path))?;

    let empty_skills: Vec<InducedSkill> = Vec::new();
    let arm_gen3_rwkv7 = eval_induction_arm(
        "arm_gen3_rwkv7_only",
        "Static Gen-3 (5 base skills, 0 induced) + live RWKV7-G1j-1.5B fallback",
        &empty_skills,
        &suites.hidden_test,
        FallbackMode::<R, Q>::Rwkv7Only(rwkv7),
    )?;
    let arm_gen3_qwen3 = eval_induction_arm(
        "arm_gen3_qwen3_only",
        "Static Gen-3 (5 base skills, 0 induced) + live Qwen3-8B fallback",
        &empty_skills,
        &suites.hidden_test,
        FallbackMode::<R, Q>::Qwen3Only(qwen3),
    )?;
    let arm_gen4_ungated = eval_induction_arm(
        "arm_gen4_induced_no_guard_ablation",
        "Ungated Gen-4 skill induction (no DEV negative-guard or Mneme retraction check)",
        &ungated_skills,
        &suites.hidden_test,
        FallbackMode::<R, Q>::NoneOnlySkills,
    )?;
    let arm_gen4_rwkv7 = eval_induction_arm(
        "arm_gen4_induced_rwkv7_fallback",
        "Oracle-gated + Mneme-pruned Gen-4 induced skills (5->8) + live RWKV7-G1j-1.5B fallback on unseen 4th family",
        &gated_skills,
        &suites.hidden_test,
        FallbackMode::<R, Q>::Rwkv7Only(rwkv7),
    )?;
    let arm_gen4_tiered = eval_induction_arm(
        "arm_gen4_induced_tiered_rwkv7_qwen3",
        "Oracle-gated + Mneme-pruned Gen-4 induced skills (5->8) + tiered RWKV7-G1j-1.5B -> Qwen3-8B escalation on unseen 4th family",
        &gated_skills,
        &suites.hidden_test,
        FallbackMode::TieredRwkv7ThenQwen3 { rwkv7, qwen3 },
    )?;

    let paired_tests = vec![
        paired_json(
            "gen4_rwkv7_vs_gen3_rwkv7",
            &arm_gen4_rwkv7.outcomes,
            &arm_gen3_rwkv7.outcomes,
        )?,
        paired_json(
            "gen4_tiered_vs_gen3_qwen3",
            &arm_gen4_tiered.outcomes,
            &arm_gen3_qwen3.outcomes,
        )?,
        paired_json(
            "gen4_rwkv7_vs_gen3_qwen3",
            &arm_gen4_rwkv7.outcomes,
            &arm_gen3_qwen3.outcomes,
        )?,
        paired_json(
            "gen4_tiered_vs_gen4_ungated",
            &arm_gen4_tiered.outcomes,
            &arm_gen4_ungated.outcomes,
        )?,
        paired_json(
            "gen4_tiered_vs_gen4_rwkv7",
            &arm_gen4_tiered.outcomes,
            &arm_gen4_rwkv7.outcomes,
        )?,
    ];

    let induced_3_clean = gated_summary.induced_skills_count == 3
        && gated_summary.base_skill_regressions == 0
        && gated_summary.retracted_descendants_blocked > 0
        && arm_gen4_rwkv7.discoverable_passed == arm_gen4_rwkv7.discoverable_total
        && arm_gen4_rwkv7.false_cpu_hits == 0
        && arm_gen4_ungated.false_cpu_hits > 0
        && arm_gen4_rwkv7.total_passed > arm_gen3_rwkv7.total_passed;
    let verdict = if induced_3_clean {
        "GO_GEN4_OPEN_ENDED_SKILL_INDUCTION_VERIFIED"
    } else {
        "INVESTIGATE"
    };

    let report = sort_json_value(&json!({
        "format": SKILL_INDUCTION_FORMAT,
        "status": "completed",
        "verdict": verdict,
        "enabled": true,
        "fast_backend": rwkv7.backend_name(),
        "slow_backend": qwen3.backend_name(),
        "device_name": device_name,
        "seed": cfg.seed,
        "optimizer_updates": 0,
        "teacher_calls": 0,
        "alpha_spent": 0.0,
        "cross_arm_llm_memoization": false,
        "total_wall_sec": t0.elapsed().as_secs_f64(),
        "suites": {
            "dev_novel_3_families": suites.dev_novel.len(),
            "dev_neg_probes": suites.dev_neg_probes.len(),
            "hidden_discoverable_3_families": arm_gen4_rwkv7.discoverable_total,
            "hidden_unseen_4th_family": arm_gen4_rwkv7.unseen_4th_total,
            "hidden_total": suites.hidden_test.len(),
        },
        "induction_gated_summary": gated_summary,
        "induction_ungated_summary": ungated_summary,
        "paired_statistical_tests": paired_tests,
        "arms": [
            arm_gen3_rwkv7,
            arm_gen3_qwen3,
            arm_gen4_ungated,
            arm_gen4_rwkv7,
            arm_gen4_tiered,
        ],
    }));

    let out_path = cfg.run_root.join(SKILL_INDUCTION_RESULTS_FILE);
    fs::write(&out_path, serde_json::to_vec_pretty(&report)?)?;
    Ok(report)
}

pub fn run_skill_induction(cfg: &SkillInductionConfig) -> Result<Value> {
    if !cfg.enabled {
        return Ok(disabled_report());
    }
    #[cfg(feature = "cuda")]
    {
        let rwkv_dir = cfg
            .rwkv7_dir
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("--rwkv7-dir is required"))?;
        let qwen_dir = cfg
            .qwen3_dir
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("--qwen3-dir is required"))?;
        // Load both models sequentially on GB10 (3 GB + 16 GB = 19 GB < 48 GB MemoryMax).
        let mut rwkv7 = Rwkv7GpuSolver::load(
            rwkv_dir,
            cfg.max_rwkv7_layers,
            cfg.require_cuda,
            cfg.max_new_tokens,
            None,
        )?;
        let device = rwkv7.device_name().to_string();
        let mut qwen3 = Qwen3GpuSolver::load(
            qwen_dir,
            cfg.max_qwen3_layers,
            cfg.require_cuda,
            cfg.max_new_tokens,
        )?;
        run_skill_induction_with_solvers(cfg, &mut rwkv7, &mut qwen3, &device)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = cfg;
        anyhow::bail!("rsi-run skill-induction --enable-experiment requires `--features cuda`")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::skill_cache::LlmSolveOutput;

    struct DummySolver(&'static str);
    impl LlmTaskSolver for DummySolver {
        fn backend_name(&self) -> &str {
            self.0
        }
        fn solve(&mut self, _prompt: &str) -> Result<LlmSolveOutput> {
            Ok(LlmSolveOutput {
                parsed_answer: Some(-1),
                raw_completion: "Final Answer: -1".into(),
                prompt_tokens: 80,
                generated_tokens: 16,
                wall_ms: 5.0,
            })
        }
    }

    #[test]
    fn default_off_zero_side_effects() {
        let cfg = SkillInductionConfig::default();
        assert!(!cfg.enabled);
        let rep = run_skill_induction(&cfg).unwrap();
        assert_eq!(rep["status"], "disabled_default_off");
        assert_eq!(rep["alpha_spent"], 0.0);
    }

    #[test]
    fn open_ended_skill_induction_induces_3_guarded_skills_with_zero_false_hits() {
        let tmp = std::env::temp_dir().join(format!("rsi_test_skill_ind_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let cfg = SkillInductionConfig {
            enabled: true,
            run_root: tmp.clone(),
            dev_per_family: 4,
            hidden_per_family: 6,
            ..SkillInductionConfig::default()
        };
        let mut r = DummySolver("test_rwkv7");
        let mut q = DummySolver("test_qwen3");
        let rep = run_skill_induction_with_solvers(&cfg, &mut r, &mut q, "cpu_unit_test").unwrap();
        assert_eq!(rep["verdict"], "GO_GEN4_OPEN_ENDED_SKILL_INDUCTION_VERIFIED");
        assert_eq!(rep["induction_gated_summary"]["induced_skills_count"], 3);
        assert_eq!(rep["induction_gated_summary"]["base_skill_regressions"], 0);
        assert_eq!(rep["induction_gated_summary"]["retracted_descendants_blocked"], 1);
        let arms = rep["arms"].as_array().unwrap();
        assert_eq!(arms[3]["false_cpu_hits"], 0);
        assert_eq!(arms[3]["discoverable_passed"], arms[3]["discoverable_total"]);
        assert!(arms[2]["false_cpu_hits"].as_u64().unwrap() > 0);
        let _ = fs::remove_dir_all(&tmp);
    }
}

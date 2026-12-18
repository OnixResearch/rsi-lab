#![forbid(unsafe_code)]

//! Procedural short-output `RustLadder-8` generator (`F01..F08`, `<= 2` canonical signatures/family,
//! `ref <= 120` tokens, `prompt <= 368` tokens, `3` public + `20` hidden assertions, `>= 2` mutants/task).
//! Strictly driven by `W6Spec` + `W6KnobPreset` + deterministic split salts.

use crate::w6_ladder::spec::{W6Family, W6KnobPreset, W6KnobTuple, W6Spec, W6Split};
use anyhow::{Result, bail};
use sha2::{Digest, Sha256};

#[path = "families_a.rs"]
pub mod families_a;
#[path = "families_b.rs"]
pub mod families_b;

#[derive(Debug, Clone)]
pub struct W6Task {
    pub id: String,
    pub split: W6Split,
    pub family: W6Family,
    pub knob: W6KnobTuple,
    pub preset_index: usize,
    pub template_id: String,
    pub sig_class: String,
    pub fn_name: String,
    pub signature: String,
    pub spec_prose: String,
    pub public_examples_text: String,
    pub reference_code: String,
    /// `(mutant_name, mutant_code)` — each must pass `PUB=3/3` and fail `HID=20/20`.
    pub mutants: Vec<(String, String)>,
    /// Rust statements inside `run_public_tests()` printing `PUB_FAIL_DIAG:...` on failure
    /// and returning `pub_ok: usize` (0..=3).
    pub public_test_body: String,
    /// Rust statements inside `run_hidden_tests()` returning `hid_ok: usize` (0..=20).
    pub hidden_test_body: String,
    pub default_return_expr: String,
    pub public_lookup_body: String,
    /// Numeric literals extracted from the prompt for `arm_0d` generator-aware enumeration.
    pub prompt_literals: Vec<i64>,
}

impl W6Task {
    /// Exact direct-code Qwen3 prompt matching `base_model.prompt_suffix_required` in `W6Spec`.
    pub fn build_qwen3_prompt(&self, suffix_required: &str) -> String {
        format!(
            "<|im_start|>system\nOutput ONLY one fenced ```rust block (`std` only, no `unsafe`/`main`/tests/I/O).<|im_end|>\n<|im_start|>user\n```rust\n{}\n```\nSpec: {}\nExamples:\n{}<|im_end|>\n{}",
            self.signature,
            self.spec_prose,
            self.public_examples_text,
            suffix_required
        )
    }

    pub fn fenced_reference(&self) -> String {
        format!("```rust\n{}\n```", self.reference_code.trim())
    }

    pub fn cell_key(&self) -> String {
        format!("{}_{}", self.family.code(), self.knob.label())
    }
}

/// Deterministic SplitMix64 helper seeded from `(base_seed, salt, family, split_idx, task_idx)`.
#[derive(Debug, Clone)]
pub struct TaskRng {
    state: u64,
}

impl TaskRng {
    pub fn from_parts(base_seed: u64, salt: &str, family: W6Family, idx: usize) -> Self {
        let mut h = Sha256::new();
        h.update(base_seed.to_le_bytes());
        h.update(salt.as_bytes());
        h.update(family.code().as_bytes());
        h.update((idx as u64).to_le_bytes());
        let dig = h.finalize();
        let mut b = [0u8; 8];
        b.copy_from_slice(&dig[0..8]);
        Self {
            state: u64::from_le_bytes(b) ^ 0x9E37_79B9_7F4A_7C15,
        }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn usize_range(&mut self, lo: usize, hi_incl: usize) -> usize {
        if hi_incl <= lo {
            return lo;
        }
        lo + (self.next_u64() as usize) % (hi_incl - lo + 1)
    }

    pub fn i64_range(&mut self, lo: i64, hi_incl: i64) -> i64 {
        if hi_incl <= lo {
            return lo;
        }
        let span = (hi_incl as i128 - lo as i128 + 1) as u64;
        lo + ((self.next_u64() % span) as i64)
    }

    pub fn u64_range(&mut self, lo: u64, hi_incl: u64) -> u64 {
        if hi_incl <= lo {
            return lo;
        }
        let span = hi_incl - lo + 1;
        lo + (self.next_u64() % span)
    }

    pub fn bool_coin(&mut self) -> bool {
        (self.next_u64() & 1) == 1
    }
}

pub fn generate_single_task(
    spec: &W6Spec,
    preset: &W6KnobPreset,
    split: W6Split,
    family: W6Family,
    knob: W6KnobTuple,
    slot_idx: usize,
    salt: &str,
) -> Result<W6Task> {
    let mut rng = TaskRng::from_parts(spec.benchmark.generator_seed_base, salt, family, slot_idx);
    // Preset 1 ("easier_fallback") caps active edge_rule_count at 1 across DEV & EvalMatched for monotonic difficulty shift!
    let eff_knob = if preset.index == 1 && split != W6Split::EvalOodKnobs {
        W6KnobTuple {
            edge_rule_count: 1,
            mixed_int_widths: knob.mixed_int_widths,
            state_depth: knob.state_depth,
        }
    } else {
        knob
    };
    let task = match family {
        W6Family::F01 => families_a::gen_f01(preset, split, eff_knob, slot_idx, &mut rng),
        W6Family::F02 => families_a::gen_f02(preset, split, eff_knob, slot_idx, &mut rng),
        W6Family::F03 => families_a::gen_f03(preset, split, eff_knob, slot_idx, &mut rng),
        W6Family::F04 => families_a::gen_f04(preset, split, eff_knob, slot_idx, &mut rng),
        W6Family::F05 => families_b::gen_f05(preset, split, eff_knob, slot_idx, &mut rng),
        W6Family::F06 => families_b::gen_f06(preset, split, eff_knob, slot_idx, &mut rng),
        W6Family::F07 => families_b::gen_f07(preset, split, eff_knob, slot_idx, &mut rng),
        W6Family::F08 => families_b::gen_f08(preset, split, eff_knob, slot_idx, &mut rng),
    };
    if task.mutants.len() < spec.benchmark.min_mutants_per_task {
        bail!(
            "task {} produced only {} mutants (< {})",
            task.id,
            task.mutants.len(),
            spec.benchmark.min_mutants_per_task
        );
    }
    Ok(task)
}

/// Build ONLY the DEV splits (`DEV_SMOKE (16)`, `CALIB_64 (64)`, `DEV_TRAIN (480)`)
/// for a given `knob_preset_index`. Never instantiates sealed `EVAL_FRESH`.
pub fn build_w6_dev_splits(spec: &W6Spec, preset_index: usize) -> Result<Vec<W6Task>> {
    let preset = spec.preset(preset_index)?;
    let matched = spec.matched_tuples();
    if matched.is_empty() {
        bail!("expected non-empty matched knob tuples");
    }
    let mut out = Vec::with_capacity(
        spec.benchmark.splits.dev_smoke_total
            + spec.benchmark.splits.calib_total
            + spec.benchmark.splits.dev_train_total,
    );

    // 1. DEV_SMOKE: 2 per family (distinct matched tuples per family)
    let smoke_salt = format!("{}{}", spec.benchmark.split_salts.dev_smoke_prefix, preset_index);
    for fam in W6Family::ALL {
        let mut shuf = matched.clone();
        let mut srng = TaskRng::from_parts(spec.benchmark.generator_seed_base, &smoke_salt, fam, 999);
        for i in (1..shuf.len()).rev() {
            let j = (srng.next_u64() as usize) % (i + 1);
            shuf.swap(i, j);
        }
        for k in 0..spec.benchmark.splits.dev_smoke_per_family {
            out.push(generate_single_task(
                spec,
                preset,
                W6Split::DevSmoke,
                fam,
                shuf[k % shuf.len()],
                k,
                &smoke_salt,
            )?);
        }
    }

    // 2. CALIB_64: 8 per family (stratified shuffle of 8 distinct matched tuples)
    let calib_salt = format!("{}{}", spec.benchmark.split_salts.calib_prefix, preset_index);
    for fam in W6Family::ALL {
        let mut shuf = matched.clone();
        let mut srng = TaskRng::from_parts(spec.benchmark.generator_seed_base, &calib_salt, fam, 888);
        for i in (1..shuf.len()).rev() {
            let j = (srng.next_u64() as usize) % (i + 1);
            shuf.swap(i, j);
        }
        for k in 0..spec.benchmark.splits.calib_per_family {
            out.push(generate_single_task(
                spec,
                preset,
                W6Split::Calib64,
                fam,
                shuf[k % shuf.len()],
                k,
                &calib_salt,
            )?);
        }
    }

    // 3. DEV_TRAIN: 60 per family = exact 6 tasks per matched tuple
    let train_salt = format!("{}{}", spec.benchmark.split_salts.dev_train_prefix, preset_index);
    let per_tuple = spec.benchmark.splits.dev_train_per_family / matched.len();
    for fam in W6Family::ALL {
        let mut idx = 0usize;
        for &tup in &matched {
            for _ in 0..per_tuple {
                out.push(generate_single_task(
                    spec,
                    preset,
                    W6Split::DevTrain,
                    fam,
                    tup,
                    idx,
                    &train_salt,
                )?);
                idx += 1;
            }
        }
    }

    Ok(out)
}

/// Build ONLY the sealed `EVAL_FRESH (400)` split (`320` matched + `80` held-out knobs)
/// for the frozen `knob_preset_index`. Must only be invoked AFTER Stage 1c freezes the preset.
pub fn build_w6_eval_fresh_split(spec: &W6Spec, preset_index: usize) -> Result<Vec<W6Task>> {
    let preset = spec.preset(preset_index)?;
    let matched = spec.matched_tuples();
    let heldout = spec.heldout_tuples();
    if matched.is_empty() || heldout.is_empty() {
        bail!("expected non-empty matched and heldout knob tuples");
    }
    let eval_salt = format!("{}{}", spec.benchmark.split_salts.eval_fresh_prefix, preset_index);
    let mut out = Vec::with_capacity(spec.benchmark.splits.eval_fresh_total);

    let matched_per_tuple = spec.benchmark.splits.eval_matched_knobs_per_family / matched.len();
    let heldout_per_tuple = spec.benchmark.splits.eval_heldout_knobs_per_family / heldout.len();

    for fam in W6Family::ALL {
        let mut idx = 0usize;
        for &tup in &matched {
            for _ in 0..matched_per_tuple {
                out.push(generate_single_task(
                    spec,
                    preset,
                    W6Split::EvalMatched,
                    fam,
                    tup,
                    idx,
                    &eval_salt,
                )?);
                idx += 1;
            }
        }
        for &tup in &heldout {
            for _ in 0..heldout_per_tuple {
                out.push(generate_single_task(
                    spec,
                    preset,
                    W6Split::EvalOodKnobs,
                    fam,
                    tup,
                    idx,
                    &eval_salt,
                )?);
                idx += 1;
            }
        }
    }
    Ok(out)
}

/// Compute a deterministic SHA-256 over a task pool's `(id, signature, spec_prose, reference_code)`.
pub fn hash_task_pool(tasks: &[W6Task]) -> String {
    let mut h = Sha256::new();
    for t in tasks {
        h.update(t.id.as_bytes());
        h.update(b"\x00");
        h.update(t.signature.as_bytes());
        h.update(b"\x00");
        h.update(t.spec_prose.as_bytes());
        h.update(b"\x00");
        h.update(t.reference_code.as_bytes());
        h.update(b"\n");
    }
    format!("{:x}", h.finalize())
}

/// Generator-aware `arm_0d` (`B = 128`) candidate enumerator.
/// Given ONLY `(family, signature, prompt_literals, 3_public_examples)`, enumerates up to `budget`
/// family template candidates and returns the Rust source of the FIRST candidate that matches
/// all 3 public examples (or `None` if none match all 3).
pub fn arm_0d_select_candidate(task: &W6Task, budget: usize) -> Option<String> {
    match task.family {
        W6Family::F01 => families_a::arm_0d_f01(task, budget),
        W6Family::F02 => families_a::arm_0d_f02(task, budget),
        W6Family::F03 => families_a::arm_0d_f03(task, budget),
        W6Family::F04 => families_a::arm_0d_f04(task, budget),
        W6Family::F05 => families_b::arm_0d_f05(task, budget),
        W6Family::F06 => families_b::arm_0d_f06(task, budget),
        W6Family::F07 => families_b::arm_0d_f07(task, budget),
        W6Family::F08 => families_b::arm_0d_f08(task, budget),
    }
}

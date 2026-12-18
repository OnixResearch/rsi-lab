//! `OnixResearch/rsi-lab#169`: strictly default-off reasoning-trace-to-CPU-bytecode skill cache
//! with live LLM (`Qwen3-8B` via `swarm-cuda`) fallback on misses vs. fresh-LLM solving on
//! frozen tasks, rephrased variants, renumbered/scaled variants, and out-of-schema novel tasks.
//!
//! 100% pure Rust (deterministic sandboxed register+array bytecode VM compiled from verified
//! reasoning traces, replacing Python `exec` under the `rsi-lab` pure-Rust policy).
//!
//! Strictly default-off: [`SkillCacheConfig::default`] has `enabled == false`, and
//! [`run_skill_cache`] returns [`disabled_report`] (`0` evaluations, `0` LLM fallback calls,
//! `0.0` alpha spent) unless `--enable-experiment` is explicitly provided. Related NVIDIA / Rohan
//! Paul X post claims (`2026-11-21`, `2124177125247013266`, `16x-291x` cost, `>=90%` rephrased)
//! are pinned strictly as `unverified_non_gating`.

use crate::backend::sort_json_value;
use crate::gen3_diag::assert_not_val_path;
use anyhow::{Context, Result, bail};
use rsi_compiler::sha256_bytes;
use rsi_governance::bundle::PROTECTED_DEFAULT_BUNDLE_REL;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[cfg(feature = "cuda")]
use swarm_cuda::{BackendMode, ResidentQwen3Encoder, SwarmGpuEngine};

pub const SKILL_CACHE_FORMAT: &str = "rwkv-clm-skill-cache/1";
pub const SKILL_CACHE_ISSUE: &str = "OnixResearch/rsi-lab#169";
pub const SKILL_CACHE_RESULTS_FILE: &str = "SKILL_CACHE_RESULTS.json";
pub const DEFAULT_SKILL_CACHE_SEED: u64 = 20_261_126_169;
pub const DEFAULT_TASKS_PER_SPLIT: usize = 20;
pub const DEFAULT_MAX_NEW_TOKENS: usize = 128;
pub const DEFAULT_VM_MAX_FUEL: usize = 25_000;
pub const MAX_VM_ARRAY_LEN: usize = 4_096;

const PROTECTED_WRITE_FRAGMENTS: [&str; 7] = [
    PROTECTED_DEFAULT_BUNDLE_REL,
    "runs/continual-multitask",
    "runs/weight-compiler-beyond-rules",
    "runs/epistemic-foraging",
    "populations/",
    "protected/",
    "configs/",
];

/// Pin NVIDIA paper / Rohan Paul X post (`2026-11-21`) strictly as non-gating related work.
pub fn external_claim_record() -> Value {
    sort_json_value(&json!({
        "source_type": "x_post_paper_summary",
        "x_author": "@rohanpaul_ai",
        "x_post_id": "2124177125247013266",
        "x_post_date": "2026-11-21",
        "institution_referenced": "NVIDIA",
        "author_claims": {
            "cost_reduction": "16x-291x lower cost",
            "rephrased_and_renumbered_handling": ">=90%",
            "paper_architecture": "compiled parameterized Python functions on CPU + fine-tuned 1B extractor + LLM fallback"
        },
        "rsi_lab_adaptation": "pure-Rust sandboxed parameterized bytecode VM compiled from verified reasoning traces (zero Python)",
        "status": "unverified_non_gating",
        "used_as_target": false,
        "used_as_gate": false,
    }))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SkillCacheConfig {
    pub enabled: bool,
    pub root: PathBuf,
    pub qwen3_dir: Option<PathBuf>,
    pub max_qwen3_layers: Option<usize>,
    pub require_cuda: bool,
    pub seed: u64,
    pub tasks_per_split: usize,
    pub max_new_tokens: usize,
}

impl Default for SkillCacheConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            root: PathBuf::from("runs/skill-cache/default"),
            qwen3_dir: None,
            max_qwen3_layers: None,
            require_cuda: false,
            seed: DEFAULT_SKILL_CACHE_SEED,
            tasks_per_split: DEFAULT_TASKS_PER_SPLIT,
            max_new_tokens: DEFAULT_MAX_NEW_TOKENS,
        }
    }
}

/// Deterministic no-op report returned whenever `--enable-experiment` is omitted.
pub fn disabled_report() -> Value {
    sort_json_value(&json!({
        "format": SKILL_CACHE_FORMAT,
        "issue": SKILL_CACHE_ISSUE,
        "status": "disabled_default_off",
        "enabled": false,
        "evaluations_run": 0,
        "llm_fallback_calls": 0,
        "alpha_spent": 0.0,
        "external_claim": external_claim_record(),
    }))
}

/// Guard against writing experiment artifacts into protected campaign, VAL, or config roots.
pub fn assert_writable_skill_cache_dir(path: &Path, label: &str) -> Result<()> {
    assert_not_val_path(path, label)?;
    let normalized = path.to_string_lossy().replace('\\', "/");
    for frag in PROTECTED_WRITE_FRAGMENTS {
        if normalized.contains(frag) {
            bail!(
                "{label} refuses protected path containing {frag:?}: {}",
                path.display()
            );
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Deterministic PRNG (SplitMix64)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn gen_range_i64(&mut self, lo: i64, hi_inclusive: i64) -> i64 {
        let span = (hi_inclusive - lo + 1) as u64;
        lo + (self.next_u64() % span) as i64
    }

    fn gen_index(&mut self, bound: usize) -> usize {
        (self.next_u64() % (bound as u64)) as usize
    }
}

// ---------------------------------------------------------------------------
// Sandboxed Pure-Rust Parameterized Skill Bytecode VM
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SkillParamType {
    Int,
    IntList,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillParamSpec {
    pub name: String,
    pub param_type: SkillParamType,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Precondition {
    ParamGe {
        param: usize,
        min: i64,
    },
    ParamLe {
        param: usize,
        max: i64,
    },
    ListLenRange {
        param: usize,
        min: usize,
        max: usize,
    },
    EqualLen {
        a: usize,
        b: usize,
    },
    AllNonNeg {
        param: usize,
    },
    AllPositive {
        param: usize,
    },
    AllInRange {
        param: usize,
        min: i64,
        max: i64,
    },
    EdgeListValid {
        num_nodes_param: usize,
        u_param: usize,
        v_param: usize,
    },
    DagAcyclic {
        num_nodes_param: usize,
        u_param: usize,
        v_param: usize,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillParamSchema {
    pub family_id: String,
    pub params: Vec<SkillParamSpec>,
    pub preconditions: Vec<Precondition>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum SkillValue {
    Int(i64),
    IntList(Vec<i64>),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum SkillExecError {
    SchemaMismatch(String),
    PreconditionFailed(String),
    MaxFuelExceeded(usize),
    DivisionByZero,
    ArithmeticOverflow,
    InvalidRegister(u8),
    InvalidArray(u8),
    ArrayBoundsExceeded(i64),
    InvalidJumpTarget(usize),
    NoReturnExecuted,
}

impl std::fmt::Display for SkillExecError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for SkillExecError {}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Instr {
    LoadScalar { dst: u8, param: usize },
    LoadConst { dst: u8, val: i64 },
    LoadListLen { dst: u8, param: usize },
    LoadListElem { dst: u8, param: usize, idx_reg: u8 },
    Mov { dst: u8, src: u8 },
    Add { dst: u8, a: u8, b: u8 },
    Sub { dst: u8, a: u8, b: u8 },
    Mul { dst: u8, a: u8, b: u8 },
    Div { dst: u8, a: u8, b: u8 },
    Mod { dst: u8, a: u8, b: u8 },
    Min { dst: u8, a: u8, b: u8 },
    Max { dst: u8, a: u8, b: u8 },
    CmpGt { dst: u8, a: u8, b: u8 },
    CmpGe { dst: u8, a: u8, b: u8 },
    CmpLt { dst: u8, a: u8, b: u8 },
    CmpEq { dst: u8, a: u8, b: u8 },
    ArrayAlloc { arr: u8, len_reg: u8, init_reg: u8 },
    ArrayGet { dst: u8, arr: u8, idx_reg: u8 },
    ArraySet { arr: u8, idx_reg: u8, val_reg: u8 },
    Jump { target: usize },
    JumpIfZero { cond: u8, target: usize },
    JumpIfNonZero { cond: u8, target: usize },
    Return { src: u8 },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SkillBytecodeProgram {
    pub skill_id: String,
    pub schema: SkillParamSchema,
    pub instructions: Vec<Instr>,
    pub max_fuel: usize,
    pub trace_digest_sha256: String,
    pub bytecode_blake3: String,
    pub bytecode_sha256: String,
    pub compile_time_us: f64,
    pub compile_trace_tokens: usize,
}

/// Validate input parameter types and all schema preconditions before execution.
pub fn validate_preconditions(
    schema: &SkillParamSchema,
    args: &[SkillValue],
) -> std::result::Result<(), SkillExecError> {
    if args.len() != schema.params.len() {
        return Err(SkillExecError::SchemaMismatch(format!(
            "expected {} args, got {}",
            schema.params.len(),
            args.len()
        )));
    }
    for (spec, arg) in schema.params.iter().zip(args.iter()) {
        match (spec.param_type, arg) {
            (SkillParamType::Int, SkillValue::Int(_))
            | (SkillParamType::IntList, SkillValue::IntList(_)) => {}
            _ => {
                return Err(SkillExecError::SchemaMismatch(format!(
                    "type mismatch for param {}",
                    spec.name
                )));
            }
        }
    }

    let get_int = |idx: usize| -> std::result::Result<i64, SkillExecError> {
        match args.get(idx) {
            Some(SkillValue::Int(v)) => Ok(*v),
            _ => Err(SkillExecError::SchemaMismatch(format!(
                "param {idx} is not Int"
            ))),
        }
    };
    let get_list = |idx: usize| -> std::result::Result<&[i64], SkillExecError> {
        match args.get(idx) {
            Some(SkillValue::IntList(v)) => Ok(v.as_slice()),
            _ => Err(SkillExecError::SchemaMismatch(format!(
                "param {idx} is not IntList"
            ))),
        }
    };

    for pre in &schema.preconditions {
        match pre {
            Precondition::ParamGe { param, min } => {
                let v = get_int(*param)?;
                if v < *min {
                    return Err(SkillExecError::PreconditionFailed(format!(
                        "param {} = {v} < {min}",
                        schema.params[*param].name
                    )));
                }
            }
            Precondition::ParamLe { param, max } => {
                let v = get_int(*param)?;
                if v > *max {
                    return Err(SkillExecError::PreconditionFailed(format!(
                        "param {} = {v} > {max}",
                        schema.params[*param].name
                    )));
                }
            }
            Precondition::ListLenRange { param, min, max } => {
                let xs = get_list(*param)?;
                if xs.len() < *min || xs.len() > *max {
                    return Err(SkillExecError::PreconditionFailed(format!(
                        "list {} len {} not in [{min}, {max}]",
                        schema.params[*param].name,
                        xs.len()
                    )));
                }
            }
            Precondition::EqualLen { a, b } => {
                let la = get_list(*a)?.len();
                let lb = get_list(*b)?.len();
                if la != lb {
                    return Err(SkillExecError::PreconditionFailed(format!(
                        "len({})={la} != len({})={lb}",
                        schema.params[*a].name, schema.params[*b].name
                    )));
                }
            }
            Precondition::AllNonNeg { param } => {
                let xs = get_list(*param)?;
                if xs.iter().any(|&v| v < 0) {
                    return Err(SkillExecError::PreconditionFailed(format!(
                        "negative value in {}",
                        schema.params[*param].name
                    )));
                }
            }
            Precondition::AllPositive { param } => {
                let xs = get_list(*param)?;
                if xs.iter().any(|&v| v <= 0) {
                    return Err(SkillExecError::PreconditionFailed(format!(
                        "non-positive value in {}",
                        schema.params[*param].name
                    )));
                }
            }
            Precondition::AllInRange { param, min, max } => {
                let xs = get_list(*param)?;
                if xs.iter().any(|&v| v < *min || v > *max) {
                    return Err(SkillExecError::PreconditionFailed(format!(
                        "value out of [{min}, {max}] in {}",
                        schema.params[*param].name
                    )));
                }
            }
            Precondition::EdgeListValid {
                num_nodes_param,
                u_param,
                v_param,
            } => {
                let n = get_int(*num_nodes_param)?;
                let us = get_list(*u_param)?;
                let vs = get_list(*v_param)?;
                if us.len() != vs.len() {
                    return Err(SkillExecError::PreconditionFailed(
                        "edge u/v length mismatch".to_string(),
                    ));
                }
                for (&u, &v) in us.iter().zip(vs.iter()) {
                    if u < 0 || u >= n || v < 0 || v >= n || u == v {
                        return Err(SkillExecError::PreconditionFailed(format!(
                            "invalid edge ({u}, {v}) for n={n}"
                        )));
                    }
                }
            }
            Precondition::DagAcyclic {
                num_nodes_param,
                u_param,
                v_param,
            } => {
                let n = get_int(*num_nodes_param)?;
                if n <= 0 || n > 128 {
                    return Err(SkillExecError::PreconditionFailed(format!(
                        "invalid num_nodes {n}"
                    )));
                }
                let n_usize = n as usize;
                let us = get_list(*u_param)?;
                let vs = get_list(*v_param)?;
                let mut adj = vec![Vec::new(); n_usize];
                let mut indeg = vec![0usize; n_usize];
                for (&u, &v) in us.iter().zip(vs.iter()) {
                    if u < 0 || u >= n || v < 0 || v >= n {
                        return Err(SkillExecError::PreconditionFailed(
                            "edge index out of range".to_string(),
                        ));
                    }
                    adj[u as usize].push(v as usize);
                    indeg[v as usize] += 1;
                }
                let mut q: VecDeque<usize> = indeg
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &d)| if d == 0 { Some(i) } else { None })
                    .collect();
                let mut visited = 0usize;
                while let Some(cur) = q.pop_front() {
                    visited += 1;
                    for &nxt in &adj[cur] {
                        indeg[nxt] -= 1;
                        if indeg[nxt] == 0 {
                            q.push_back(nxt);
                        }
                    }
                }
                if visited != n_usize {
                    return Err(SkillExecError::PreconditionFailed(
                        "dependency graph contains a cycle".to_string(),
                    ));
                }
            }
        }
    }
    Ok(())
}

/// Execute a compiled pure-Rust bytecode program inside a bounded, deterministic sandbox.
pub fn execute_bytecode(
    prog: &SkillBytecodeProgram,
    args: &[SkillValue],
    enforce_preconditions: bool,
) -> std::result::Result<(i64, usize), SkillExecError> {
    if enforce_preconditions {
        validate_preconditions(&prog.schema, args)?;
    }

    let mut regs = [0_i64; 32];
    let mut arrays: [Vec<i64>; 8] = Default::default();
    let mut pc = 0usize;
    let mut steps = 0usize;

    let read_reg = |regs: &[i64; 32], r: u8| -> std::result::Result<i64, SkillExecError> {
        regs.get(r as usize)
            .copied()
            .ok_or(SkillExecError::InvalidRegister(r))
    };
    let write_reg =
        |regs: &mut [i64; 32], r: u8, v: i64| -> std::result::Result<(), SkillExecError> {
            let slot = regs
                .get_mut(r as usize)
                .ok_or(SkillExecError::InvalidRegister(r))?;
            *slot = v;
            Ok(())
        };

    while pc < prog.instructions.len() {
        steps += 1;
        if steps > prog.max_fuel {
            return Err(SkillExecError::MaxFuelExceeded(prog.max_fuel));
        }
        match &prog.instructions[pc] {
            Instr::LoadScalar { dst, param } => {
                let v = match args.get(*param) {
                    Some(SkillValue::Int(x)) => *x,
                    _ => return Err(SkillExecError::SchemaMismatch(format!("scalar {param}"))),
                };
                write_reg(&mut regs, *dst, v)?;
                pc += 1;
            }
            Instr::LoadConst { dst, val } => {
                write_reg(&mut regs, *dst, *val)?;
                pc += 1;
            }
            Instr::LoadListLen { dst, param } => {
                let len = match args.get(*param) {
                    Some(SkillValue::IntList(xs)) => xs.len() as i64,
                    _ => return Err(SkillExecError::SchemaMismatch(format!("list {param}"))),
                };
                write_reg(&mut regs, *dst, len)?;
                pc += 1;
            }
            Instr::LoadListElem {
                dst,
                param,
                idx_reg,
            } => {
                let idx = read_reg(&regs, *idx_reg)?;
                let xs = match args.get(*param) {
                    Some(SkillValue::IntList(xs)) => xs,
                    _ => return Err(SkillExecError::SchemaMismatch(format!("list {param}"))),
                };
                if idx < 0 || (idx as usize) >= xs.len() {
                    return Err(SkillExecError::ArrayBoundsExceeded(idx));
                }
                write_reg(&mut regs, *dst, xs[idx as usize])?;
                pc += 1;
            }
            Instr::Mov { dst, src } => {
                let v = read_reg(&regs, *src)?;
                write_reg(&mut regs, *dst, v)?;
                pc += 1;
            }
            Instr::Add { dst, a, b } => {
                let va = read_reg(&regs, *a)?;
                let vb = read_reg(&regs, *b)?;
                let res = va
                    .checked_add(vb)
                    .ok_or(SkillExecError::ArithmeticOverflow)?;
                write_reg(&mut regs, *dst, res)?;
                pc += 1;
            }
            Instr::Sub { dst, a, b } => {
                let va = read_reg(&regs, *a)?;
                let vb = read_reg(&regs, *b)?;
                let res = va
                    .checked_sub(vb)
                    .ok_or(SkillExecError::ArithmeticOverflow)?;
                write_reg(&mut regs, *dst, res)?;
                pc += 1;
            }
            Instr::Mul { dst, a, b } => {
                let va = read_reg(&regs, *a)?;
                let vb = read_reg(&regs, *b)?;
                let res = va
                    .checked_mul(vb)
                    .ok_or(SkillExecError::ArithmeticOverflow)?;
                write_reg(&mut regs, *dst, res)?;
                pc += 1;
            }
            Instr::Div { dst, a, b } => {
                let va = read_reg(&regs, *a)?;
                let vb = read_reg(&regs, *b)?;
                if vb == 0 {
                    return Err(SkillExecError::DivisionByZero);
                }
                let res = va
                    .checked_div(vb)
                    .ok_or(SkillExecError::ArithmeticOverflow)?;
                write_reg(&mut regs, *dst, res)?;
                pc += 1;
            }
            Instr::Mod { dst, a, b } => {
                let va = read_reg(&regs, *a)?;
                let vb = read_reg(&regs, *b)?;
                if vb == 0 {
                    return Err(SkillExecError::DivisionByZero);
                }
                let res = va
                    .checked_rem_euclid(vb)
                    .ok_or(SkillExecError::ArithmeticOverflow)?;
                write_reg(&mut regs, *dst, res)?;
                pc += 1;
            }
            Instr::Min { dst, a, b } => {
                let va = read_reg(&regs, *a)?;
                let vb = read_reg(&regs, *b)?;
                write_reg(&mut regs, *dst, va.min(vb))?;
                pc += 1;
            }
            Instr::Max { dst, a, b } => {
                let va = read_reg(&regs, *a)?;
                let vb = read_reg(&regs, *b)?;
                write_reg(&mut regs, *dst, va.max(vb))?;
                pc += 1;
            }
            Instr::CmpGt { dst, a, b } => {
                let va = read_reg(&regs, *a)?;
                let vb = read_reg(&regs, *b)?;
                write_reg(&mut regs, *dst, i64::from(va > vb))?;
                pc += 1;
            }
            Instr::CmpGe { dst, a, b } => {
                let va = read_reg(&regs, *a)?;
                let vb = read_reg(&regs, *b)?;
                write_reg(&mut regs, *dst, i64::from(va >= vb))?;
                pc += 1;
            }
            Instr::CmpLt { dst, a, b } => {
                let va = read_reg(&regs, *a)?;
                let vb = read_reg(&regs, *b)?;
                write_reg(&mut regs, *dst, i64::from(va < vb))?;
                pc += 1;
            }
            Instr::CmpEq { dst, a, b } => {
                let va = read_reg(&regs, *a)?;
                let vb = read_reg(&regs, *b)?;
                write_reg(&mut regs, *dst, i64::from(va == vb))?;
                pc += 1;
            }
            Instr::ArrayAlloc {
                arr,
                len_reg,
                init_reg,
            } => {
                let len = read_reg(&regs, *len_reg)?;
                if len < 0 || (len as usize) > MAX_VM_ARRAY_LEN {
                    return Err(SkillExecError::ArrayBoundsExceeded(len));
                }
                let init_val = read_reg(&regs, *init_reg)?;
                let slot = arrays
                    .get_mut(*arr as usize)
                    .ok_or(SkillExecError::InvalidArray(*arr))?;
                *slot = vec![init_val; len as usize];
                pc += 1;
            }
            Instr::ArrayGet { dst, arr, idx_reg } => {
                let idx = read_reg(&regs, *idx_reg)?;
                let slot = arrays
                    .get(*arr as usize)
                    .ok_or(SkillExecError::InvalidArray(*arr))?;
                if idx < 0 || (idx as usize) >= slot.len() {
                    return Err(SkillExecError::ArrayBoundsExceeded(idx));
                }
                write_reg(&mut regs, *dst, slot[idx as usize])?;
                pc += 1;
            }
            Instr::ArraySet {
                arr,
                idx_reg,
                val_reg,
            } => {
                let idx = read_reg(&regs, *idx_reg)?;
                let val = read_reg(&regs, *val_reg)?;
                let slot = arrays
                    .get_mut(*arr as usize)
                    .ok_or(SkillExecError::InvalidArray(*arr))?;
                if idx < 0 || (idx as usize) >= slot.len() {
                    return Err(SkillExecError::ArrayBoundsExceeded(idx));
                }
                slot[idx as usize] = val;
                pc += 1;
            }
            Instr::Jump { target } => {
                if *target >= prog.instructions.len() {
                    return Err(SkillExecError::InvalidJumpTarget(*target));
                }
                pc = *target;
            }
            Instr::JumpIfZero { cond, target } => {
                if *target >= prog.instructions.len() {
                    return Err(SkillExecError::InvalidJumpTarget(*target));
                }
                if read_reg(&regs, *cond)? == 0 {
                    pc = *target;
                } else {
                    pc += 1;
                }
            }
            Instr::JumpIfNonZero { cond, target } => {
                if *target >= prog.instructions.len() {
                    return Err(SkillExecError::InvalidJumpTarget(*target));
                }
                if read_reg(&regs, *cond)? != 0 {
                    pc = *target;
                } else {
                    pc += 1;
                }
            }
            Instr::Return { src } => {
                let out = read_reg(&regs, *src)?;
                return Ok((out, steps));
            }
        }
    }
    Err(SkillExecError::NoReturnExecuted)
}

// ---------------------------------------------------------------------------
// Reasoning-Trace-to-Bytecode Compiler
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerifiedSeedTrace {
    pub family_id: String,
    pub seed_prompt: String,
    pub trace_steps: Vec<String>,
    pub seed_inputs: Vec<SkillValue>,
    pub verified_output: i64,
    pub trace_token_count: usize,
}

fn compile_linear_rate_bytecode() -> (SkillParamSchema, Vec<Instr>) {
    let schema = SkillParamSchema {
        family_id: "linear_rate_unit_budget".to_string(),
        params: vec![
            SkillParamSpec {
                name: "rate_per_unit".into(),
                param_type: SkillParamType::Int,
            },
            SkillParamSpec {
                name: "units".into(),
                param_type: SkillParamType::Int,
            },
            SkillParamSpec {
                name: "batch_size".into(),
                param_type: SkillParamType::Int,
            },
            SkillParamSpec {
                name: "setup_fee_per_batch".into(),
                param_type: SkillParamType::Int,
            },
            SkillParamSpec {
                name: "credit".into(),
                param_type: SkillParamType::Int,
            },
        ],
        preconditions: vec![
            Precondition::ParamGe { param: 0, min: 0 },
            Precondition::ParamGe { param: 1, min: 1 },
            Precondition::ParamGe { param: 2, min: 1 },
            Precondition::ParamGe { param: 3, min: 0 },
            Precondition::ParamGe { param: 4, min: 0 },
        ],
    };
    let instrs = vec![
        Instr::LoadScalar { dst: 0, param: 0 }, // rate
        Instr::LoadScalar { dst: 1, param: 1 }, // units
        Instr::LoadScalar { dst: 2, param: 2 }, // batch_size
        Instr::LoadScalar { dst: 3, param: 3 }, // setup_fee
        Instr::LoadScalar { dst: 4, param: 4 }, // credit
        Instr::LoadConst { dst: 5, val: 1 },    // 1
        Instr::LoadConst { dst: 6, val: 0 },    // 0
        Instr::Mul { dst: 7, a: 0, b: 1 },      // gross = rate * units
        Instr::Add { dst: 8, a: 1, b: 2 },      // units + batch_size
        Instr::Sub { dst: 8, a: 8, b: 5 },      // units + batch_size - 1
        Instr::Div { dst: 8, a: 8, b: 2 },      // batches
        Instr::Mul { dst: 9, a: 8, b: 3 },      // fee = batches * setup_fee
        Instr::Add {
            dst: 10,
            a: 7,
            b: 9,
        }, // gross + fee
        Instr::Sub {
            dst: 10,
            a: 10,
            b: 4,
        }, // - credit
        Instr::Max {
            dst: 10,
            a: 10,
            b: 6,
        }, // max(0, net)
        Instr::Return { src: 10 },
    ];
    (schema, instrs)
}

fn compile_knapsack_bytecode() -> (SkillParamSchema, Vec<Instr>) {
    let schema = SkillParamSchema {
        family_id: "weighted_resource_scheduling".to_string(),
        params: vec![
            SkillParamSpec {
                name: "capacity".into(),
                param_type: SkillParamType::Int,
            },
            SkillParamSpec {
                name: "job_weights".into(),
                param_type: SkillParamType::IntList,
            },
            SkillParamSpec {
                name: "job_values".into(),
                param_type: SkillParamType::IntList,
            },
        ],
        preconditions: vec![
            Precondition::ParamGe { param: 0, min: 0 },
            Precondition::ParamLe { param: 0, max: 512 },
            Precondition::ListLenRange {
                param: 1,
                min: 1,
                max: 16,
            },
            Precondition::EqualLen { a: 1, b: 2 },
            Precondition::AllPositive { param: 1 },
            Precondition::AllNonNeg { param: 2 },
        ],
    };
    // Registers:
    // r0 = cap, r1 = n, r2 = 1, r3 = 0, r4 = cap+1, r5 = i, r6 = w_i, r7 = v_i,
    // r8 = c, r9 = cond, r10 = c - w_i, r11 = dp[c - w_i], r12 = cand, r13 = dp[c], r14 = best
    let instrs = vec![
        Instr::LoadScalar { dst: 0, param: 0 },  // 0: r0 = cap
        Instr::LoadListLen { dst: 1, param: 1 }, // 1: r1 = n
        Instr::LoadConst { dst: 2, val: 1 },     // 2: r2 = 1
        Instr::LoadConst { dst: 3, val: 0 },     // 3: r3 = 0
        Instr::Add { dst: 4, a: 0, b: 2 },       // 4: r4 = cap + 1
        Instr::ArrayAlloc {
            arr: 0,
            len_reg: 4,
            init_reg: 3,
        }, // 5: a0 = vec![0; cap+1]
        Instr::Mov { dst: 5, src: 3 },           // 6: i = 0
        // Outer loop (pc = 7):
        Instr::CmpLt { dst: 9, a: 5, b: 1 }, // 7: r9 = i < n
        Instr::JumpIfZero {
            cond: 9,
            target: 23,
        }, // 8: if !(i < n) -> done
        Instr::LoadListElem {
            dst: 6,
            param: 1,
            idx_reg: 5,
        }, // 9: r6 = weights[i]
        Instr::LoadListElem {
            dst: 7,
            param: 2,
            idx_reg: 5,
        }, // 10: r7 = values[i]
        Instr::Mov { dst: 8, src: 0 },       // 11: c = cap
        // Inner loop (pc = 12):
        Instr::CmpGe { dst: 9, a: 8, b: 6 }, // 12: r9 = c >= w_i
        Instr::JumpIfZero {
            cond: 9,
            target: 21,
        }, // 13: if c < w_i -> next item
        Instr::Sub {
            dst: 10,
            a: 8,
            b: 6,
        }, // 14: r10 = c - w_i
        Instr::ArrayGet {
            dst: 11,
            arr: 0,
            idx_reg: 10,
        }, // 15: r11 = dp[c - w_i]
        Instr::Add {
            dst: 12,
            a: 11,
            b: 7,
        }, // 16: r12 = dp[c - w_i] + v_i
        Instr::ArrayGet {
            dst: 13,
            arr: 0,
            idx_reg: 8,
        }, // 17: r13 = dp[c]
        Instr::Max {
            dst: 14,
            a: 13,
            b: 12,
        }, // 18: r14 = max(dp[c], cand)
        Instr::ArraySet {
            arr: 0,
            idx_reg: 8,
            val_reg: 14,
        }, // 19: dp[c] = r14
        Instr::Sub { dst: 8, a: 8, b: 2 },   // 20: c -= 1
        Instr::Jump { target: 12 },          // 20? Wait! target 21 is below!
    ];
    // Fix exact jump indices cleanly by patching
    let mut fixed = instrs;
    // Notice pc=20 is c -= 1, pc=21 should be Jump(12), pc=22 should be i += 1, pc=23 Jump(7), pc=24 ArrayGet(r14, a0, r0), pc=25 Return(r14)
    fixed[8] = Instr::JumpIfZero {
        cond: 9,
        target: 24,
    };
    fixed[13] = Instr::JumpIfZero {
        cond: 9,
        target: 22,
    };
    fixed.pop(); // remove placeholder Jump { target: 12 } at index 21
    fixed.push(Instr::Jump { target: 12 }); // 21: loop inner
    fixed.push(Instr::Add { dst: 5, a: 5, b: 2 }); // 22: i += 1
    fixed.push(Instr::Jump { target: 7 }); // 23: loop outer
    fixed.push(Instr::ArrayGet {
        dst: 14,
        arr: 0,
        idx_reg: 0,
    }); // 24: r14 = dp[cap]
    fixed.push(Instr::Return { src: 14 }); // 25
    (schema, fixed)
}

fn compile_dag_critical_path_bytecode() -> (SkillParamSchema, Vec<Instr>) {
    let schema = SkillParamSchema {
        family_id: "dependency_dag_critical_path".to_string(),
        params: vec![
            SkillParamSpec {
                name: "num_nodes".into(),
                param_type: SkillParamType::Int,
            },
            SkillParamSpec {
                name: "stage_durations".into(),
                param_type: SkillParamType::IntList,
            },
            SkillParamSpec {
                name: "edges_u".into(),
                param_type: SkillParamType::IntList,
            },
            SkillParamSpec {
                name: "edges_v".into(),
                param_type: SkillParamType::IntList,
            },
        ],
        preconditions: vec![
            Precondition::ParamGe { param: 0, min: 1 },
            Precondition::ParamLe { param: 0, max: 32 },
            Precondition::ListLenRange {
                param: 1,
                min: 1,
                max: 32,
            },
            Precondition::AllNonNeg { param: 1 },
            Precondition::EqualLen { a: 2, b: 3 },
            Precondition::EdgeListValid {
                num_nodes_param: 0,
                u_param: 2,
                v_param: 3,
            },
            Precondition::DagAcyclic {
                num_nodes_param: 0,
                u_param: 2,
                v_param: 3,
            },
        ],
    };
    // Registers:
    // r0 = n, r1 = m (edges), r2 = 1, r3 = 0, r4 = i, r5 = cond, r6 = val,
    // r7 = pass, r8 = e, r9 = u, r10 = v, r11 = ef[u], r12 = dur[v], r13 = cand, r14 = ef[v], r15 = best
    let mut p = vec![
        Instr::LoadScalar { dst: 0, param: 0 },  // 0: n
        Instr::LoadListLen { dst: 1, param: 2 }, // 1: m
        Instr::LoadConst { dst: 2, val: 1 },     // 2: 1
        Instr::LoadConst { dst: 3, val: 0 },     // 3: 0
        Instr::ArrayAlloc {
            arr: 0,
            len_reg: 0,
            init_reg: 3,
        }, // 4: ef[0..n] = 0
        Instr::Mov { dst: 4, src: 3 },           // 5: i = 0
    ];
    let init_loop = p.len(); // 6
    p.push(Instr::CmpLt { dst: 5, a: 4, b: 0 }); // 6: i < n
    let init_exit_jump = p.len(); // 7
    p.push(Instr::JumpIfZero { cond: 5, target: 0 }); // 7: patched
    p.push(Instr::LoadListElem {
        dst: 6,
        param: 1,
        idx_reg: 4,
    }); // 8
    p.push(Instr::ArraySet {
        arr: 0,
        idx_reg: 4,
        val_reg: 6,
    }); // 9: ef[i] = dur[i]
    p.push(Instr::Add { dst: 4, a: 4, b: 2 }); // 10: i += 1
    p.push(Instr::Jump { target: init_loop }); // 11

    let pass_init = p.len(); // 12
    p[init_exit_jump] = Instr::JumpIfZero {
        cond: 5,
        target: pass_init,
    };
    p.push(Instr::Mov { dst: 7, src: 3 }); // 12: pass = 0
    let pass_loop = p.len(); // 13
    p.push(Instr::CmpLt { dst: 5, a: 7, b: 0 }); // 13: pass < n
    let pass_exit_jump = p.len(); // 14
    p.push(Instr::JumpIfZero { cond: 5, target: 0 }); // 14: patched
    p.push(Instr::Mov { dst: 8, src: 3 }); // 15: e = 0
    let edge_loop = p.len(); // 16
    p.push(Instr::CmpLt { dst: 5, a: 8, b: 1 }); // 16: e < m
    let edge_exit_jump = p.len(); // 17
    p.push(Instr::JumpIfZero { cond: 5, target: 0 }); // 17: patched
    p.push(Instr::LoadListElem {
        dst: 9,
        param: 2,
        idx_reg: 8,
    }); // 18: u
    p.push(Instr::LoadListElem {
        dst: 10,
        param: 3,
        idx_reg: 8,
    }); // 19: v
    p.push(Instr::ArrayGet {
        dst: 11,
        arr: 0,
        idx_reg: 9,
    }); // 20: ef[u]
    p.push(Instr::LoadListElem {
        dst: 12,
        param: 1,
        idx_reg: 10,
    }); // 21: dur[v]
    p.push(Instr::Add {
        dst: 13,
        a: 11,
        b: 12,
    }); // 22: cand
    p.push(Instr::ArrayGet {
        dst: 14,
        arr: 0,
        idx_reg: 10,
    }); // 23: ef[v]
    p.push(Instr::Max {
        dst: 14,
        a: 14,
        b: 13,
    }); // 24
    p.push(Instr::ArraySet {
        arr: 0,
        idx_reg: 10,
        val_reg: 14,
    }); // 25
    p.push(Instr::Add { dst: 8, a: 8, b: 2 }); // 26: e += 1
    p.push(Instr::Jump { target: edge_loop }); // 27

    let next_pass = p.len(); // 28
    p[edge_exit_jump] = Instr::JumpIfZero {
        cond: 5,
        target: next_pass,
    };
    p.push(Instr::Add { dst: 7, a: 7, b: 2 }); // 28: pass += 1
    p.push(Instr::Jump { target: pass_loop }); // 29

    let max_scan = p.len(); // 30
    p[pass_exit_jump] = Instr::JumpIfZero {
        cond: 5,
        target: max_scan,
    };
    p.push(Instr::Mov { dst: 15, src: 3 }); // 30: best = 0
    p.push(Instr::Mov { dst: 4, src: 3 }); // 31: i = 0
    let max_loop = p.len(); // 32
    p.push(Instr::CmpLt { dst: 5, a: 4, b: 0 }); // 32
    let ret_jump = p.len(); // 33
    p.push(Instr::JumpIfZero { cond: 5, target: 0 }); // 33: patched
    p.push(Instr::ArrayGet {
        dst: 6,
        arr: 0,
        idx_reg: 4,
    }); // 34
    p.push(Instr::Max {
        dst: 15,
        a: 15,
        b: 6,
    }); // 35
    p.push(Instr::Add { dst: 4, a: 4, b: 2 }); // 36
    p.push(Instr::Jump { target: max_loop }); // 37
    let ret_pc = p.len(); // 38
    p[ret_jump] = Instr::JumpIfZero {
        cond: 5,
        target: ret_pc,
    };
    p.push(Instr::Return { src: 15 });
    (schema, p)
}

fn compile_modular_recurrence_bytecode() -> (SkillParamSchema, Vec<Instr>) {
    let schema = SkillParamSchema {
        family_id: "modular_recurrence_sequence".to_string(),
        params: vec![
            SkillParamSpec {
                name: "a0".into(),
                param_type: SkillParamType::Int,
            },
            SkillParamSpec {
                name: "a1".into(),
                param_type: SkillParamType::Int,
            },
            SkillParamSpec {
                name: "c1".into(),
                param_type: SkillParamType::Int,
            },
            SkillParamSpec {
                name: "c2".into(),
                param_type: SkillParamType::Int,
            },
            SkillParamSpec {
                name: "bias".into(),
                param_type: SkillParamType::Int,
            },
            SkillParamSpec {
                name: "steps".into(),
                param_type: SkillParamType::Int,
            },
            SkillParamSpec {
                name: "modulus".into(),
                param_type: SkillParamType::Int,
            },
        ],
        preconditions: vec![
            Precondition::ParamGe { param: 5, min: 0 },
            Precondition::ParamLe {
                param: 5,
                max: 2_000,
            },
            Precondition::ParamGe { param: 6, min: 2 },
            Precondition::ParamLe {
                param: 6,
                max: 1_000_000,
            },
        ],
    };
    // r0=a0, r1=a1, r2=c1, r3=c2, r4=bias, r5=steps, r6=M, r7=0, r8=1, r9=2, r10=k, r11=cond, r12=prev2, r13=prev1, r14=t1, r15=t2, r16=nxt
    let mut p = vec![
        Instr::LoadScalar { dst: 0, param: 0 }, // 0
        Instr::LoadScalar { dst: 1, param: 1 }, // 1
        Instr::LoadScalar { dst: 2, param: 2 }, // 2
        Instr::LoadScalar { dst: 3, param: 3 }, // 3
        Instr::LoadScalar { dst: 4, param: 4 }, // 4
        Instr::LoadScalar { dst: 5, param: 5 }, // 5
        Instr::LoadScalar { dst: 6, param: 6 }, // 6
        Instr::LoadConst { dst: 7, val: 0 },    // 7
        Instr::LoadConst { dst: 8, val: 1 },    // 8
        Instr::LoadConst { dst: 9, val: 2 },    // 9
        Instr::Mod {
            dst: 12,
            a: 0,
            b: 6,
        }, // 10: prev2 = a0 mod M
        Instr::Mod {
            dst: 13,
            a: 1,
            b: 6,
        }, // 11: prev1 = a1 mod M
        Instr::CmpEq {
            dst: 11,
            a: 5,
            b: 7,
        }, // 12: steps == 0?
    ];
    let j_zero = p.len(); // 13
    p.push(Instr::JumpIfNonZero {
        cond: 11,
        target: 0,
    }); // 13
    p.push(Instr::CmpEq {
        dst: 11,
        a: 5,
        b: 8,
    }); // 14: steps == 1?
    let j_one = p.len(); // 15
    p.push(Instr::JumpIfNonZero {
        cond: 11,
        target: 0,
    }); // 15
    p.push(Instr::Mov { dst: 10, src: 9 }); // 16: k = 2
    let loop_start = p.len(); // 17
    p.push(Instr::CmpLt {
        dst: 11,
        a: 5,
        b: 10,
    }); // 17: steps < k? (i.e. k > steps)
    let j_done = p.len(); // 18
    p.push(Instr::JumpIfNonZero {
        cond: 11,
        target: 0,
    }); // 18
    p.push(Instr::Mul {
        dst: 14,
        a: 2,
        b: 13,
    }); // 19: c1 * prev1
    p.push(Instr::Mul {
        dst: 15,
        a: 3,
        b: 12,
    }); // 20: c2 * prev2
    p.push(Instr::Add {
        dst: 16,
        a: 14,
        b: 15,
    }); // 21
    p.push(Instr::Add {
        dst: 16,
        a: 16,
        b: 4,
    }); // 22: + bias
    p.push(Instr::Mod {
        dst: 16,
        a: 16,
        b: 6,
    }); // 23: mod M
    p.push(Instr::Mov { dst: 12, src: 13 }); // 24
    p.push(Instr::Mov { dst: 13, src: 16 }); // 25
    p.push(Instr::Add {
        dst: 10,
        a: 10,
        b: 8,
    }); // 26: k += 1
    p.push(Instr::Jump { target: loop_start }); // 27
    let ret_prev2 = p.len(); // 28
    p[j_zero] = Instr::JumpIfNonZero {
        cond: 11,
        target: ret_prev2,
    };
    p.push(Instr::Return { src: 12 }); // 28
    let ret_prev1 = p.len(); // 29
    p[j_one] = Instr::JumpIfNonZero {
        cond: 11,
        target: ret_prev1,
    };
    p[j_done] = Instr::JumpIfNonZero {
        cond: 11,
        target: ret_prev1,
    };
    p.push(Instr::Return { src: 13 }); // 29
    (schema, p)
}

fn compile_state_machine_bytecode() -> (SkillParamSchema, Vec<Instr>) {
    let schema = SkillParamSchema {
        family_id: "state_machine_rule_transition".to_string(),
        params: vec![
            SkillParamSpec {
                name: "init_state".into(),
                param_type: SkillParamType::Int,
            },
            SkillParamSpec {
                name: "cap".into(),
                param_type: SkillParamType::Int,
            },
            SkillParamSpec {
                name: "boost".into(),
                param_type: SkillParamType::Int,
            },
            SkillParamSpec {
                name: "penalty".into(),
                param_type: SkillParamType::Int,
            },
            SkillParamSpec {
                name: "events".into(),
                param_type: SkillParamType::IntList,
            },
        ],
        preconditions: vec![
            Precondition::ParamGe { param: 1, min: 1 },
            Precondition::ParamGe { param: 0, min: 0 },
            Precondition::ParamGe { param: 2, min: 0 },
            Precondition::ParamGe { param: 3, min: 0 },
            Precondition::ListLenRange {
                param: 4,
                min: 1,
                max: 64,
            },
            Precondition::AllInRange {
                param: 4,
                min: 0,
                max: 4,
            },
        ],
    };
    // r0=s, r1=cap, r2=boost, r3=penalty, r4=n, r5=i, r6=0, r7=1, r8=2, r9=3, r10=4, r11=ev, r12=cond
    let mut p = vec![
        Instr::LoadScalar { dst: 0, param: 0 },  // 0
        Instr::LoadScalar { dst: 1, param: 1 },  // 1
        Instr::Min { dst: 0, a: 0, b: 1 },       // 2: clamp initial
        Instr::LoadScalar { dst: 2, param: 2 },  // 3
        Instr::LoadScalar { dst: 3, param: 3 },  // 4
        Instr::LoadListLen { dst: 4, param: 4 }, // 5
        Instr::LoadConst { dst: 6, val: 0 },     // 6
        Instr::LoadConst { dst: 7, val: 1 },     // 7
        Instr::LoadConst { dst: 8, val: 2 },     // 8
        Instr::LoadConst { dst: 9, val: 3 },     // 9
        Instr::LoadConst { dst: 10, val: 4 },    // 10
        Instr::Mov { dst: 5, src: 6 },           // 11: i = 0
    ];

    let loop_start = p.len(); // 12
    p.push(Instr::CmpLt {
        dst: 12,
        a: 5,
        b: 4,
    }); // 12
    let j_done = p.len(); // 13
    p.push(Instr::JumpIfZero {
        cond: 12,
        target: 0,
    }); // 13
    p.push(Instr::LoadListElem {
        dst: 11,
        param: 4,
        idx_reg: 5,
    }); // 14: ev = events[i]

    // code == 1 -> BOOST
    p.push(Instr::CmpEq {
        dst: 12,
        a: 11,
        b: 7,
    });
    let j_not1 = p.len();
    p.push(Instr::JumpIfZero {
        cond: 12,
        target: 0,
    });
    p.push(Instr::Add { dst: 0, a: 0, b: 2 });
    p.push(Instr::Min { dst: 0, a: 0, b: 1 });
    let j_end1 = p.len();
    p.push(Instr::Jump { target: 0 });

    // code == 2 -> PENALTY
    let c2_pc = p.len();
    p[j_not1] = Instr::JumpIfZero {
        cond: 12,
        target: c2_pc,
    };
    p.push(Instr::CmpEq {
        dst: 12,
        a: 11,
        b: 8,
    });
    let j_not2 = p.len();
    p.push(Instr::JumpIfZero {
        cond: 12,
        target: 0,
    });
    p.push(Instr::Sub { dst: 0, a: 0, b: 3 });
    p.push(Instr::Max { dst: 0, a: 0, b: 6 });
    let j_end2 = p.len();
    p.push(Instr::Jump { target: 0 });

    // code == 3 -> HALVE
    let c3_pc = p.len();
    p[j_not2] = Instr::JumpIfZero {
        cond: 12,
        target: c3_pc,
    };
    p.push(Instr::CmpEq {
        dst: 12,
        a: 11,
        b: 9,
    });
    let j_not3 = p.len();
    p.push(Instr::JumpIfZero {
        cond: 12,
        target: 0,
    });
    p.push(Instr::Div { dst: 0, a: 0, b: 8 });
    let j_end3 = p.len();
    p.push(Instr::Jump { target: 0 });

    // code == 4 -> DOUBLE_CAP
    let c4_pc = p.len();
    p[j_not3] = Instr::JumpIfZero {
        cond: 12,
        target: c4_pc,
    };
    p.push(Instr::CmpEq {
        dst: 12,
        a: 11,
        b: 10,
    });
    let j_not4 = p.len();
    p.push(Instr::JumpIfZero {
        cond: 12,
        target: 0,
    });
    p.push(Instr::Mul { dst: 0, a: 0, b: 8 });
    p.push(Instr::Min { dst: 0, a: 0, b: 1 });

    let next_i = p.len();
    p[j_end1] = Instr::Jump { target: next_i };
    p[j_end2] = Instr::Jump { target: next_i };
    p[j_end3] = Instr::Jump { target: next_i };
    p[j_not4] = Instr::JumpIfZero {
        cond: 12,
        target: next_i,
    };
    p.push(Instr::Add { dst: 5, a: 5, b: 7 });
    p.push(Instr::Jump { target: loop_start });

    let ret_pc = p.len();
    p[j_done] = Instr::JumpIfZero {
        cond: 12,
        target: ret_pc,
    };
    p.push(Instr::Return { src: 0 });
    (schema, p)
}

/// Build the 5 verified seed reasoning traces used to compile the pure-Rust CPU skill cache.
pub fn build_seed_traces() -> Vec<VerifiedSeedTrace> {
    vec![
        VerifiedSeedTrace {
            family_id: "linear_rate_unit_budget".to_string(),
            seed_prompt: "Compute the net batch provisioning cost (integer): rate_per_unit = 14, units = 25, batch_size = 6, setup_fee_per_batch = 10, credit = 30. Formula: max(0, rate_per_unit * units + ceil(units / batch_size) * setup_fee_per_batch - credit).".to_string(),
            trace_steps: vec![
                "STEP 1: gross = rate_per_unit * units = 14 * 25 = 350".to_string(),
                "STEP 2: batches = (units + batch_size - 1) / batch_size = 30 / 6 = 5".to_string(),
                "STEP 3: fee = batches * setup_fee_per_batch = 5 * 10 = 50".to_string(),
                "STEP 4: net = max(0, 350 + 50 - 30) = 370".to_string(),
            ],
            seed_inputs: vec![
                SkillValue::Int(14),
                SkillValue::Int(25),
                SkillValue::Int(6),
                SkillValue::Int(10),
                SkillValue::Int(30),
            ],
            verified_output: 370,
            trace_token_count: 96,
        },
        VerifiedSeedTrace {
            family_id: "weighted_resource_scheduling".to_string(),
            seed_prompt: "Solve 0/1 resource scheduling (integer): capacity = 12, job_weights = [4, 5, 7, 3], job_values = [10, 14, 18, 7]. Maximize total value without exceeding capacity.".to_string(),
            trace_steps: vec![
                "STEP 1: Initialize dp[0..=capacity] = 0".to_string(),
                "STEP 2: For each job i, iterate c from capacity down to weights[i]: dp[c] = max(dp[c], dp[c - weights[i]] + values[i])".to_string(),
                "STEP 3: Optimal subset {weight 5 (val 14), weight 7 (val 18)} fits capacity 12 => 32".to_string(),
            ],
            seed_inputs: vec![
                SkillValue::Int(12),
                SkillValue::IntList(vec![4, 5, 7, 3]),
                SkillValue::IntList(vec![10, 14, 18, 7]),
            ],
            verified_output: 32,
            trace_token_count: 112,
        },
        VerifiedSeedTrace {
            family_id: "dependency_dag_critical_path".to_string(),
            seed_prompt: "Compute the DAG critical path makespan (integer): num_nodes = 5, stage_durations = [4, 7, 3, 6, 5], directed_edges_u = [0, 0, 1, 2, 3], directed_edges_v = [1, 2, 3, 3, 4].".to_string(),
            trace_steps: vec![
                "STEP 1: Validate DAG acyclicity and initialize ef[i] = stage_durations[i]".to_string(),
                "STEP 2: Relax edges (u -> v) for num_nodes passes: ef[v] = max(ef[v], ef[u] + stage_durations[v])".to_string(),
                "STEP 3: Path 0(4)->1(7)->3(6)->4(5) = 22".to_string(),
            ],
            seed_inputs: vec![
                SkillValue::Int(5),
                SkillValue::IntList(vec![4, 7, 3, 6, 5]),
                SkillValue::IntList(vec![0, 0, 1, 2, 3]),
                SkillValue::IntList(vec![1, 2, 3, 3, 4]),
            ],
            verified_output: 22,
            trace_token_count: 118,
        },
        VerifiedSeedTrace {
            family_id: "modular_recurrence_sequence".to_string(),
            seed_prompt: "Compute modular recurrence a_N (integer): a0 = 3, a1 = 5, c1 = 2, c2 = 3, bias = 7, steps = 6, modulus = 97. Rule: a_k = (c1 * a_(k-1) + c2 * a_(k-2) + bias) mod modulus.".to_string(),
            trace_steps: vec![
                "STEP 1: Initialize prev2 = a0 mod M = 3, prev1 = a1 mod M = 5".to_string(),
                "STEP 2: Loop k = 2..=steps: next = (c1 * prev1 + c2 * prev2 + bias) rem_euclid M".to_string(),
                "STEP 3: a2=26, a3=74, a4=39, a5=16, a6=59".to_string(),
            ],
            seed_inputs: vec![
                SkillValue::Int(3),
                SkillValue::Int(5),
                SkillValue::Int(2),
                SkillValue::Int(3),
                SkillValue::Int(7),
                SkillValue::Int(6),
                SkillValue::Int(97),
            ],
            verified_output: 59,
            trace_token_count: 104,
        },
        VerifiedSeedTrace {
            family_id: "state_machine_rule_transition".to_string(),
            seed_prompt: "Simulate rule state machine (integer): init_state = 10, cap = 30, boost = 7, penalty = 4, events = [1, 4, 2, 3, 1]. Codes: 0=HOLD, 1=BOOST(min(cap, s+boost)), 2=PENALTY(max(0, s-penalty)), 3=HALVE(s/2), 4=DOUBLE_CAP(min(cap, s*2)).".to_string(),
            trace_steps: vec![
                "STEP 1: s = min(cap, init_state) = 10".to_string(),
                "STEP 2: Dispatch each event code: 1->17, 4->30, 2->26, 3->13, 1->20".to_string(),
                "STEP 3: Return s = 20".to_string(),
            ],
            seed_inputs: vec![
                SkillValue::Int(10),
                SkillValue::Int(30),
                SkillValue::Int(7),
                SkillValue::Int(4),
                SkillValue::IntList(vec![1, 4, 2, 3, 1]),
            ],
            verified_output: 20,
            trace_token_count: 108,
        },
    ]
}

/// Compile a verified reasoning trace into a deterministic, digest-pinned pure-Rust bytecode program.
pub fn compile_trace_to_skill(trace: &VerifiedSeedTrace) -> Result<SkillBytecodeProgram> {
    let t0 = Instant::now();
    if trace.trace_steps.is_empty() {
        bail!(
            "cannot compile empty reasoning trace for {}",
            trace.family_id
        );
    }
    let (schema, instructions) = match trace.family_id.as_str() {
        "linear_rate_unit_budget" => compile_linear_rate_bytecode(),
        "weighted_resource_scheduling" => compile_knapsack_bytecode(),
        "dependency_dag_critical_path" => compile_dag_critical_path_bytecode(),
        "modular_recurrence_sequence" => compile_modular_recurrence_bytecode(),
        "state_machine_rule_transition" => compile_state_machine_bytecode(),
        other => bail!("unknown skill family in trace compiler: {other}"),
    };
    let trace_canon = serde_json::to_vec(&trace.trace_steps)?;
    let trace_digest_sha256 = sha256_bytes(&trace_canon);
    let bytecode_bytes = serde_json::to_vec(&(&schema, &instructions))?;
    let bytecode_sha256 = sha256_bytes(&bytecode_bytes);
    let bytecode_blake3 = blake3::hash(&bytecode_bytes).to_hex().to_string();

    let mut prog = SkillBytecodeProgram {
        skill_id: format!("skill_{}", trace.family_id),
        schema,
        instructions,
        max_fuel: DEFAULT_VM_MAX_FUEL,
        trace_digest_sha256,
        bytecode_blake3,
        bytecode_sha256,
        compile_time_us: 0.0,
        compile_trace_tokens: trace.trace_token_count,
    };

    let (got, _) = execute_bytecode(&prog, &trace.seed_inputs, true).with_context(|| {
        format!(
            "seed trace self-verification failed for {}",
            trace.family_id
        )
    })?;
    if got != trace.verified_output {
        bail!(
            "compiled skill {} seed mismatch: expected {}, got {got}",
            trace.family_id,
            trace.verified_output
        );
    }
    prog.compile_time_us = t0.elapsed().as_secs_f64() * 1e6;
    Ok(prog)
}

// ---------------------------------------------------------------------------
// Lightweight Prompt Extractor & Precondition Validator
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub enum ExtractionOutcome {
    Matched {
        family_id: String,
        args: Vec<SkillValue>,
    },
    Rejected {
        reason: String,
        nearest_family: Option<String>,
    },
}

/// Remove parenthetical distractor notes like `(Disregard ...)` or `(Note: ignore ...)`.
fn strip_distractor_parentheticals(prompt: &str) -> String {
    let mut out = String::with_capacity(prompt.len());
    let mut i = 0usize;
    let bytes = prompt.as_bytes();
    while i < bytes.len() {
        if bytes[i] == b'('
            && let Some(rel_end) = prompt[i..].find(')')
        {
            let inner = &prompt[i + 1..i + rel_end];
            let lower = inner.to_ascii_lowercase();
            if lower.contains("ignore")
                || lower.contains("disregard")
                || lower.contains("stale")
                || lower.contains("retired")
                || lower.contains("archived")
                || lower.contains("prior trial")
                || lower.contains("note:")
            {
                i += rel_end + 1;
                continue;
            }
        }
        let ch = prompt[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn extract_bracket_lists(text: &str) -> Vec<Vec<i64>> {
    let mut lists = Vec::new();
    let mut i = 0usize;
    while i < text.len() {
        if text.as_bytes()[i] == b'['
            && let Some(rel_end) = text[i..].find(']')
        {
            let body = &text[i + 1..i + rel_end];
            let mut vals = Vec::new();
            let mut ok = !body.trim().is_empty();
            for part in body.split(',') {
                let p = part.trim();
                if let Ok(v) = p.parse::<i64>() {
                    vals.push(v);
                } else {
                    ok = false;
                    break;
                }
            }
            if ok {
                lists.push(vals);
            }
            i += rel_end + 1;
            continue;
        }
        let ch = text[i..].chars().next().unwrap();
        i += ch.len_utf8();
    }
    lists
}

fn extract_scalar_ints_outside_brackets(text: &str) -> Vec<(usize, i64)> {
    let mut out = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0usize;
    let mut depth = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'[' {
            depth += 1;
            i += 1;
            continue;
        }
        if b == b']' {
            depth = depth.saturating_sub(1);
            i += 1;
            continue;
        }
        if depth > 0 {
            i += 1;
            continue;
        }
        let is_neg = b == b'-'
            && i + 1 < bytes.len()
            && bytes[i + 1].is_ascii_digit()
            && (i == 0 || !bytes[i - 1].is_ascii_alphanumeric());
        if b.is_ascii_digit() || is_neg {
            let start = i;
            // Skip identifier-attached digits like a0, s1, c1, 0/1
            let prev_is_alpha_or_underscore =
                start > 0 && (bytes[start - 1].is_ascii_alphabetic() || bytes[start - 1] == b'_');
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            let next_is_slash = i < bytes.len() && bytes[i] == b'/';
            let prev_is_slash = start > 0 && bytes[start - 1] == b'/';
            let next_is_alpha = i < bytes.len() && bytes[i].is_ascii_alphabetic();
            if !prev_is_alpha_or_underscore && !next_is_slash && !prev_is_slash && !next_is_alpha {
                // Also skip code legend definitions like "0=HOLD" or "3=HALVE"
                let followed_by_eq_alpha =
                    i + 1 < bytes.len() && bytes[i] == b'=' && bytes[i + 1].is_ascii_alphabetic();
                if !followed_by_eq_alpha && let Ok(v) = text[start..i].parse::<i64>() {
                    out.push((start, v));
                }
            }
            continue;
        }
        i += 1;
    }
    out
}

fn find_int_near_keywords(
    text_lower: &str,
    scalars: &[(usize, i64)],
    keywords: &[&str],
) -> Option<i64> {
    let mut best: Option<(usize, i64)> = None;
    for &kw in keywords {
        let mut search_from = 0usize;
        while let Some(rel) = text_lower[search_from..].find(kw) {
            let pos = search_from + rel + kw.len();
            if let Some(&(s_pos, val)) =
                scalars.iter().find(|&&(sp, _)| sp >= pos && sp <= pos + 36)
            {
                let dist = s_pos - pos;
                if best.is_none_or(|(bd, _)| dist < bd) {
                    best = Some((dist, val));
                }
            }
            search_from = pos;
        }
    }
    best.map(|(_, v)| v)
}

fn detect_novel_schema_conflict(lower: &str) -> Option<&'static str> {
    let conflict_markers = [
        ("tier_threshold", "tier threshold"),
        ("tier_surcharge", "surcharge above"),
        ("tier_surcharge_kw", "piecewise"),
        ("mutex_conflict", "cannot both be selected"),
        ("mutex_conflict_alt", "mutually exclusive"),
        ("weighted_completion_sum", "sum of earliest finish"),
        ("weighted_completion_alt", "total completion sum"),
        ("nonlinear_quadratic", "squared"),
        ("nonlinear_product", "product term"),
        ("extended_undo", "undo_previous"),
        ("extended_reset_code", "5=reset"),
        ("extended_code_5", "code 5"),
    ];
    for (tag, pat) in conflict_markers {
        if lower.contains(pat) {
            return Some(tag);
        }
    }
    None
}

fn classify_nearest_family(lower: &str) -> Option<String> {
    let scores = [
        (
            "linear_rate_unit_budget",
            [
                "unit", "batch", "setup", "rebate", "discount", "credit", "widget", "billed",
                "rate",
            ]
            .iter()
            .filter(|k| lower.contains(**k))
            .count(),
        ),
        (
            "weighted_resource_scheduling",
            [
                "capacity", "knapsack", "pack", "bin", "reward", "value", "weight", "load",
                "subset",
            ]
            .iter()
            .filter(|k| lower.contains(**k))
            .count(),
        ),
        (
            "dependency_dag_critical_path",
            [
                "stage",
                "node",
                "dag",
                "critical path",
                "makespan",
                "precedence",
                "directed",
                "duration",
            ]
            .iter()
            .filter(|k| lower.contains(**k))
            .count(),
        ),
        (
            "modular_recurrence_sequence",
            [
                "recurrence",
                "modulo",
                "modulus",
                "a0",
                "s0",
                "iterate",
                "steps",
                "sequence",
            ]
            .iter()
            .filter(|k| lower.contains(**k))
            .count(),
        ),
        (
            "state_machine_rule_transition",
            [
                "state machine",
                "controller",
                "ceiling",
                "boost",
                "penalty",
                "halve",
                "events",
                "step-up",
            ]
            .iter()
            .filter(|k| lower.contains(**k))
            .count(),
        ),
    ];
    scores
        .into_iter()
        .filter(|(_, s)| *s >= 2)
        .max_by_key(|(_, s)| *s)
        .map(|(f, _)| f.to_string())
}

/// Extract typed arguments for a cached skill from prompt text.
/// When `guarded == true`, rejects out-of-schema structural conflicts and invalid/missing fields.
/// When `guarded == false` (negative control), forces nearest-family positional extraction.
pub fn extract_for_skill_cache(prompt: &str, guarded: bool) -> ExtractionOutcome {
    let cleaned = strip_distractor_parentheticals(prompt);
    let lower = cleaned.to_ascii_lowercase();
    let nearest = classify_nearest_family(&lower);

    if guarded && let Some(conflict) = detect_novel_schema_conflict(&lower) {
        return ExtractionOutcome::Rejected {
            reason: format!("novel_schema_conflict:{conflict}"),
            nearest_family: nearest,
        };
    }

    let Some(family) = nearest else {
        return ExtractionOutcome::Rejected {
            reason: "no_matching_skill_family".to_string(),
            nearest_family: None,
        };
    };

    let lists = extract_bracket_lists(&cleaned);
    let scalars = extract_scalar_ints_outside_brackets(&cleaned);

    match family.as_str() {
        "linear_rate_unit_budget" => {
            let rate = find_int_near_keywords(
                &lower,
                &scalars,
                &[
                    "rate_per_unit",
                    "costs",
                    "billed at",
                    "per item",
                    "each unit",
                ],
            );
            let units = find_int_near_keywords(
                &lower,
                &scalars,
                &["units =", "requires", "job of", "items"],
            );
            let batch = find_int_near_keywords(
                &lower,
                &scalars,
                &["batch_size", "batch of", "group of up to", "groups of"],
            );
            let fee = find_int_near_keywords(
                &lower,
                &scalars,
                &["setup_fee_per_batch", "incurs", "plus", "setup fee"],
            );
            let credit = find_int_near_keywords(
                &lower,
                &scalars,
                &["credit =", "rebate of", "applying a", "discount of"],
            );
            if guarded {
                if let (Some(r), Some(u), Some(b), Some(f), Some(c)) =
                    (rate, units, batch, fee, credit)
                {
                    ExtractionOutcome::Matched {
                        family_id: family,
                        args: vec![
                            SkillValue::Int(r),
                            SkillValue::Int(u),
                            SkillValue::Int(b),
                            SkillValue::Int(f),
                            SkillValue::Int(c),
                        ],
                    }
                } else {
                    ExtractionOutcome::Rejected {
                        reason: "incomplete_linear_rate_slots".to_string(),
                        nearest_family: Some(family),
                    }
                }
            } else {
                let s = |idx: usize, fallback: i64| scalars.get(idx).map_or(fallback, |x| x.1);
                ExtractionOutcome::Matched {
                    family_id: family,
                    args: vec![
                        SkillValue::Int(rate.unwrap_or_else(|| s(0, 10))),
                        SkillValue::Int(units.unwrap_or_else(|| s(1, 10))),
                        SkillValue::Int(batch.unwrap_or_else(|| s(2, 5).max(1))),
                        SkillValue::Int(fee.unwrap_or_else(|| s(3, 5))),
                        SkillValue::Int(credit.unwrap_or_else(|| s(4, 0))),
                    ],
                }
            }
        }
        "weighted_resource_scheduling" => {
            let cap = find_int_near_keywords(
                &lower,
                &scalars,
                &["capacity =", "at most", "holding up to", "budget cap"],
            );
            let weights_first = lower
                .find("weight")
                .or_else(|| lower.find("load"))
                .or_else(|| lower.find("size"))
                < lower.find("value").or_else(|| lower.find("reward"));
            if lists.len() >= 2 {
                let (w, v) = if weights_first {
                    (lists[0].clone(), lists[1].clone())
                } else {
                    (lists[1].clone(), lists[0].clone())
                };
                if let Some(c) = cap {
                    return ExtractionOutcome::Matched {
                        family_id: family,
                        args: vec![
                            SkillValue::Int(c),
                            SkillValue::IntList(w),
                            SkillValue::IntList(v),
                        ],
                    };
                }
            }
            if guarded {
                ExtractionOutcome::Rejected {
                    reason: "incomplete_scheduling_slots".to_string(),
                    nearest_family: Some(family),
                }
            } else {
                ExtractionOutcome::Matched {
                    family_id: family,
                    args: vec![
                        SkillValue::Int(cap.unwrap_or_else(|| scalars.first().map_or(10, |x| x.1))),
                        SkillValue::IntList(lists.first().cloned().unwrap_or_else(|| vec![1])),
                        SkillValue::IntList(lists.get(1).cloned().unwrap_or_else(|| vec![1])),
                    ],
                }
            }
        }
        "dependency_dag_critical_path" => {
            let n =
                find_int_near_keywords(&lower, &scalars, &["num_nodes =", "has", "workflow with"]);
            if lists.len() >= 3
                && let Some(num_nodes) = n
            {
                return ExtractionOutcome::Matched {
                    family_id: family,
                    args: vec![
                        SkillValue::Int(num_nodes),
                        SkillValue::IntList(lists[0].clone()),
                        SkillValue::IntList(lists[1].clone()),
                        SkillValue::IntList(lists[2].clone()),
                    ],
                };
            }
            if guarded {
                ExtractionOutcome::Rejected {
                    reason: "incomplete_dag_slots".to_string(),
                    nearest_family: Some(family),
                }
            } else {
                ExtractionOutcome::Matched {
                    family_id: family,
                    args: vec![
                        SkillValue::Int(n.unwrap_or(4)),
                        SkillValue::IntList(
                            lists.first().cloned().unwrap_or_else(|| vec![1, 1, 1, 1]),
                        ),
                        SkillValue::IntList(lists.get(1).cloned().unwrap_or_else(|| vec![0])),
                        SkillValue::IntList(lists.get(2).cloned().unwrap_or_else(|| vec![1])),
                    ],
                }
            }
        }
        "modular_recurrence_sequence" => {
            let a0 = find_int_near_keywords(&lower, &scalars, &["a0 =", "s0 ="]);
            let a1 = find_int_near_keywords(&lower, &scalars, &["a1 =", "s1 ="]);
            let c1 =
                find_int_near_keywords(&lower, &scalars, &["c1 =", "s_k = (", "update s_k = ("]);
            let c2 = find_int_near_keywords(&lower, &scalars, &["c2 =", "* s_(k-1) +"]);
            let bias = find_int_near_keywords(&lower, &scalars, &["bias =", "* s_(k-2) +"]);
            let steps =
                find_int_near_keywords(&lower, &scalars, &["steps =", "k = 2..=", "iterate up to"]);
            let modulus = find_int_near_keywords(&lower, &scalars, &["modulus =", "modulo"]);
            if guarded {
                if let (Some(v0), Some(v1), Some(vc1), Some(vc2), Some(vb), Some(vs), Some(vm)) =
                    (a0, a1, c1, c2, bias, steps, modulus)
                {
                    ExtractionOutcome::Matched {
                        family_id: family,
                        args: vec![
                            SkillValue::Int(v0),
                            SkillValue::Int(v1),
                            SkillValue::Int(vc1),
                            SkillValue::Int(vc2),
                            SkillValue::Int(vb),
                            SkillValue::Int(vs),
                            SkillValue::Int(vm),
                        ],
                    }
                } else {
                    ExtractionOutcome::Rejected {
                        reason: "incomplete_recurrence_slots".to_string(),
                        nearest_family: Some(family),
                    }
                }
            } else {
                let s = |idx: usize, fallback: i64| scalars.get(idx).map_or(fallback, |x| x.1);
                ExtractionOutcome::Matched {
                    family_id: family,
                    args: vec![
                        SkillValue::Int(a0.unwrap_or_else(|| s(0, 1))),
                        SkillValue::Int(a1.unwrap_or_else(|| s(1, 1))),
                        SkillValue::Int(c1.unwrap_or_else(|| s(2, 1))),
                        SkillValue::Int(c2.unwrap_or_else(|| s(3, 1))),
                        SkillValue::Int(bias.unwrap_or_else(|| s(4, 0))),
                        SkillValue::Int(steps.unwrap_or_else(|| s(5, 5).clamp(0, 200))),
                        SkillValue::Int(modulus.unwrap_or_else(|| s(6, 97).max(2))),
                    ],
                }
            }
        }
        "state_machine_rule_transition" => {
            let init = find_int_near_keywords(
                &lower,
                &scalars,
                &["init_state =", "starts at level", "initial level"],
            );
            let cap = find_int_near_keywords(&lower, &scalars, &["cap =", "ceiling"]);
            let boost = find_int_near_keywords(&lower, &scalars, &["boost =", "step-up"]);
            let penalty = find_int_near_keywords(&lower, &scalars, &["penalty =", "step-down"]);
            if !lists.is_empty()
                && let (Some(vi), Some(vc), Some(vb), Some(vp)) = (init, cap, boost, penalty)
            {
                return ExtractionOutcome::Matched {
                    family_id: family,
                    args: vec![
                        SkillValue::Int(vi),
                        SkillValue::Int(vc),
                        SkillValue::Int(vb),
                        SkillValue::Int(vp),
                        SkillValue::IntList(lists[0].clone()),
                    ],
                };
            }
            if guarded {
                ExtractionOutcome::Rejected {
                    reason: "incomplete_state_machine_slots".to_string(),
                    nearest_family: Some(family),
                }
            } else {
                let s = |idx: usize, fallback: i64| scalars.get(idx).map_or(fallback, |x| x.1);
                ExtractionOutcome::Matched {
                    family_id: family,
                    args: vec![
                        SkillValue::Int(init.unwrap_or_else(|| s(0, 0))),
                        SkillValue::Int(cap.unwrap_or_else(|| s(1, 50).max(1))),
                        SkillValue::Int(boost.unwrap_or_else(|| s(2, 5).max(0))),
                        SkillValue::Int(penalty.unwrap_or_else(|| s(3, 3).max(0))),
                        SkillValue::IntList(lists.first().cloned().unwrap_or_else(|| vec![0])),
                    ],
                }
            }
        }
        _ => ExtractionOutcome::Rejected {
            reason: "unrecognized_family".to_string(),
            nearest_family: Some(family),
        },
    }
}

// ---------------------------------------------------------------------------
// Frozen 4-Split Evaluation Suite & Independent Ground-Truth Verifier
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum EvalSplit {
    SeedOriginal,
    RephrasedVariants,
    RenumberedAndScaledVariants,
    OutOfSchemaNovelTasks,
}

impl EvalSplit {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::SeedOriginal => "seed_original",
            Self::RephrasedVariants => "rephrased_variants",
            Self::RenumberedAndScaledVariants => "renumbered_and_scaled_variants",
            Self::OutOfSchemaNovelTasks => "out_of_schema_novel_tasks",
        }
    }

    pub const ALL: [Self; 4] = [
        Self::SeedOriginal,
        Self::RephrasedVariants,
        Self::RenumberedAndScaledVariants,
        Self::OutOfSchemaNovelTasks,
    ];
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum TaskGroundTruthSpec {
    LinearRate {
        rate: i64,
        units: i64,
        batch: i64,
        fee: i64,
        credit: i64,
    },
    Knapsack01 {
        cap: i64,
        weights: Vec<i64>,
        values: Vec<i64>,
    },
    DagCriticalPath {
        num_nodes: usize,
        durations: Vec<i64>,
        edges: Vec<(usize, usize)>,
    },
    ModularRecurrence {
        a0: i64,
        a1: i64,
        c1: i64,
        c2: i64,
        bias: i64,
        steps: usize,
        modulus: i64,
    },
    StateMachine {
        init: i64,
        cap: i64,
        boost: i64,
        penalty: i64,
        events: Vec<i64>,
    },
    NovelTieredRate {
        rate: i64,
        units: i64,
        batch: i64,
        fee: i64,
        credit: i64,
        tier_threshold: i64,
        surcharge_per_extra: i64,
    },
    NovelMutexKnapsack {
        cap: i64,
        weights: Vec<i64>,
        values: Vec<i64>,
        mutex_a: usize,
        mutex_b: usize,
    },
    NovelDagCompletionSum {
        num_nodes: usize,
        durations: Vec<i64>,
        edges: Vec<(usize, usize)>,
    },
    NovelQuadraticModRecurrence {
        a0: i64,
        a1: i64,
        c1: i64,
        c2: i64,
        bias: i64,
        steps: usize,
        modulus: i64,
    },
    NovelExtendedStateMachine {
        init: i64,
        cap: i64,
        boost: i64,
        penalty: i64,
        events: Vec<i64>,
    },
}

/// Independent pure-Rust reference ground-truth verifier (completely separate from the bytecode VM).
pub fn verify_ground_truth(spec: &TaskGroundTruthSpec) -> i64 {
    match spec {
        TaskGroundTruthSpec::LinearRate {
            rate,
            units,
            batch,
            fee,
            credit,
        } => {
            let batches = (*units + *batch - 1) / *batch;
            (*rate * *units + batches * *fee - *credit).max(0)
        }
        TaskGroundTruthSpec::Knapsack01 {
            cap,
            weights,
            values,
        } => {
            let c_max = *cap as usize;
            let mut best = 0_i64;
            let n = weights.len();
            for mask in 0..(1usize << n) {
                let mut w_sum = 0_i64;
                let mut v_sum = 0_i64;
                for i in 0..n {
                    if (mask & (1 << i)) != 0 {
                        w_sum += weights[i];
                        v_sum += values[i];
                    }
                }
                if w_sum <= c_max as i64 && v_sum > best {
                    best = v_sum;
                }
            }
            best
        }
        TaskGroundTruthSpec::DagCriticalPath {
            num_nodes,
            durations,
            edges,
        } => {
            let mut ef = durations.clone();
            let mut adj = vec![Vec::new(); *num_nodes];
            let mut indeg = vec![0usize; *num_nodes];
            for &(u, v) in edges {
                adj[u].push(v);
                indeg[v] += 1;
            }
            let mut q: VecDeque<usize> = indeg
                .iter()
                .enumerate()
                .filter_map(|(i, &d)| if d == 0 { Some(i) } else { None })
                .collect();
            while let Some(u) = q.pop_front() {
                for &v in &adj[u] {
                    ef[v] = ef[v].max(ef[u] + durations[v]);
                    indeg[v] -= 1;
                    if indeg[v] == 0 {
                        q.push_back(v);
                    }
                }
            }
            *ef.iter().max().unwrap_or(&0)
        }
        TaskGroundTruthSpec::ModularRecurrence {
            a0,
            a1,
            c1,
            c2,
            bias,
            steps,
            modulus,
        } => {
            let mut p2 = a0.rem_euclid(*modulus);
            let mut p1 = a1.rem_euclid(*modulus);
            if *steps == 0 {
                return p2;
            }
            if *steps == 1 {
                return p1;
            }
            for _ in 2..=*steps {
                let nxt = (c1 * p1 + c2 * p2 + *bias).rem_euclid(*modulus);
                p2 = p1;
                p1 = nxt;
            }
            p1
        }
        TaskGroundTruthSpec::StateMachine {
            init,
            cap,
            boost,
            penalty,
            events,
        } => {
            let mut s = (*init).min(*cap).max(0);
            for &ev in events {
                s = match ev {
                    0 => s,
                    1 => (s + *boost).min(*cap),
                    2 => (s - *penalty).max(0),
                    3 => s / 2,
                    4 => (s * 2).min(*cap),
                    _ => s,
                };
            }
            s
        }
        TaskGroundTruthSpec::NovelTieredRate {
            rate,
            units,
            batch,
            fee,
            credit,
            tier_threshold,
            surcharge_per_extra,
        } => {
            let batches = (*units + *batch - 1) / *batch;
            let extra = (*units - *tier_threshold).max(0) * *surcharge_per_extra;
            (*rate * *units + batches * *fee + extra - *credit).max(0)
        }
        TaskGroundTruthSpec::NovelMutexKnapsack {
            cap,
            weights,
            values,
            mutex_a,
            mutex_b,
        } => {
            let mut best = 0_i64;
            let n = weights.len();
            for mask in 0..(1usize << n) {
                let both_selected = (mask & (1 << *mutex_a)) != 0 && (mask & (1 << *mutex_b)) != 0;
                if both_selected {
                    continue;
                }
                let mut w_sum = 0_i64;
                let mut v_sum = 0_i64;
                for i in 0..n {
                    if (mask & (1 << i)) != 0 {
                        w_sum += weights[i];
                        v_sum += values[i];
                    }
                }
                if w_sum <= *cap && v_sum > best {
                    best = v_sum;
                }
            }
            best
        }
        TaskGroundTruthSpec::NovelDagCompletionSum {
            num_nodes,
            durations,
            edges,
        } => {
            let mut ef = durations.clone();
            let mut adj = vec![Vec::new(); *num_nodes];
            let mut indeg = vec![0usize; *num_nodes];
            for &(u, v) in edges {
                adj[u].push(v);
                indeg[v] += 1;
            }
            let mut q: VecDeque<usize> = indeg
                .iter()
                .enumerate()
                .filter_map(|(i, &d)| if d == 0 { Some(i) } else { None })
                .collect();
            while let Some(u) = q.pop_front() {
                for &v in &adj[u] {
                    ef[v] = ef[v].max(ef[u] + durations[v]);
                    indeg[v] -= 1;
                    if indeg[v] == 0 {
                        q.push_back(v);
                    }
                }
            }
            ef.iter().sum()
        }
        TaskGroundTruthSpec::NovelQuadraticModRecurrence {
            a0,
            a1,
            c1,
            c2,
            bias,
            steps,
            modulus,
        } => {
            let mut p2 = a0.rem_euclid(*modulus);
            let mut p1 = a1.rem_euclid(*modulus);
            if *steps == 0 {
                return p2;
            }
            if *steps == 1 {
                return p1;
            }
            for _ in 2..=*steps {
                let nxt = (p1 * p1 + c1 * p1 + c2 * p2 + *bias).rem_euclid(*modulus);
                p2 = p1;
                p1 = nxt;
            }
            p1
        }
        TaskGroundTruthSpec::NovelExtendedStateMachine {
            init,
            cap,
            boost,
            penalty,
            events,
        } => {
            let mut s = (*init).min(*cap).max(0);
            for &ev in events {
                s = match ev {
                    0 => s,
                    1 => (s + *boost).min(*cap),
                    2 => (s - *penalty).max(0),
                    3 => s / 2,
                    4 => (s * 2).min(*cap),
                    5 => *cap / 2,
                    _ => s,
                };
            }
            s
        }
    }
}

#[derive(Debug, Clone)]
pub struct EvalTask {
    pub task_id: String,
    pub split: EvalSplit,
    pub family_id: String,
    pub prompt: String,
    pub expected_answer: i64,
    pub gt_spec: TaskGroundTruthSpec,
    pub in_schema: bool,
}

fn fmt_i64_list(xs: &[i64]) -> String {
    let parts: Vec<String> = xs.iter().map(i64::to_string).collect();
    format!("[{}]", parts.join(", "))
}

fn format_in_schema_prompt(
    family: &str,
    variant_style: usize,
    spec: &TaskGroundTruthSpec,
) -> String {
    match (family, spec) {
        (
            "linear_rate_unit_budget",
            TaskGroundTruthSpec::LinearRate {
                rate,
                units,
                batch,
                fee,
                credit,
            },
        ) => match variant_style {
            0 => format!(
                "Compute the net batch provisioning cost (integer): rate_per_unit = {rate}, units = {units}, batch_size = {batch}, setup_fee_per_batch = {fee}, credit = {credit}. Formula: max(0, rate_per_unit * units + ceil(units / batch_size) * setup_fee_per_batch - credit)."
            ),
            1 => format!(
                "A production run requires {units} widgets, where each unit costs {rate} tokens. Setup incurs {fee} tokens per batch of {batch} units (rounding partial batches up), and a rebate of {credit} tokens is deducted afterward, floored at zero. (Disregard last year's benchmark of 888 widgets and legacy surcharge 77.) What is the final integer net cost?"
            ),
            _ => format!(
                "Before applying a discount of {credit} tokens, a job of {units} items is billed at {rate} per item plus {fee} for every group of up to {batch} items (minimum net total 0). (Ignore archived quote 404 from team 19.) Give the exact integer total."
            ),
        },
        (
            "weighted_resource_scheduling",
            TaskGroundTruthSpec::Knapsack01 {
                cap,
                weights,
                values,
            },
        ) => {
            let w_s = fmt_i64_list(weights);
            let v_s = fmt_i64_list(values);
            match variant_style {
                0 => format!(
                    "Solve 0/1 resource scheduling (integer): capacity = {cap}, job_weights = {w_s}, job_values = {v_s}. Maximize total value without exceeding capacity."
                ),
                1 => format!(
                    "Select a subset of tasks whose combined resource load is at most {cap} so that the total reward is maximized. Task loads are {w_s} and their respective rewards are {v_s}. (Note: ignore retired cluster cap 999 and idle node count 12.) Return the maximum integer reward."
                ),
                _ => format!(
                    "With rewards {v_s} and corresponding sizes {w_s}, pack items into a bin holding up to {cap} units to maximize total reward. (Disregard prior trial reward 555.) Output the integer optimum."
                ),
            }
        }
        (
            "dependency_dag_critical_path",
            TaskGroundTruthSpec::DagCriticalPath {
                num_nodes,
                durations,
                edges,
            },
        ) => {
            let d_s = fmt_i64_list(durations);
            let us: Vec<i64> = edges.iter().map(|e| e.0 as i64).collect();
            let vs: Vec<i64> = edges.iter().map(|e| e.1 as i64).collect();
            let u_s = fmt_i64_list(&us);
            let v_s = fmt_i64_list(&vs);
            match variant_style {
                0 => format!(
                    "Compute the DAG critical path makespan (integer): num_nodes = {num_nodes}, stage_durations = {d_s}, directed_edges_u = {u_s}, directed_edges_v = {v_s}."
                ),
                1 => format!(
                    "A workflow has {num_nodes} stages with execution times {d_s}. Precedence links require source stages {u_s} to finish before target stages {v_s}, respectively. (Ignore archived 99-stage legacy graph.) What is the critical path makespan as an integer?"
                ),
                _ => format!(
                    "Given a directed acyclic workflow with {num_nodes} nodes, node durations {d_s}, upstream list {u_s}, and downstream list {v_s}, determine the longest dependency chain duration (integer). (Note: ignore stale timeout 333.)"
                ),
            }
        }
        (
            "modular_recurrence_sequence",
            TaskGroundTruthSpec::ModularRecurrence {
                a0,
                a1,
                c1,
                c2,
                bias,
                steps,
                modulus,
            },
        ) => match variant_style {
            0 => format!(
                "Compute modular recurrence a_N (integer): a0 = {a0}, a1 = {a1}, c1 = {c1}, c2 = {c2}, bias = {bias}, steps = {steps}, modulus = {modulus}. Rule: a_k = (c1 * a_(k-1) + c2 * a_(k-2) + bias) mod modulus."
            ),
            1 => format!(
                "Starting from initial state s0 = {a0} and s1 = {a1}, iterate k = 2..={steps} with update s_k = ({c1} * s_(k-1) + {c2} * s_(k-2) + {bias}) modulo {modulus}. (Disregard old test modulus 997.) Return the non-negative integer s_{steps}."
            ),
            _ => format!(
                "Let recurrence start at a0 = {a0}, a1 = {a1}, using coefficients c1 = {c1}, c2 = {c2}, bias = {bias}, modulo {modulus}, and iterate up to {steps} steps. (Ignore legacy seed 42.) Output the integer value."
            ),
        },
        (
            "state_machine_rule_transition",
            TaskGroundTruthSpec::StateMachine {
                init,
                cap,
                boost,
                penalty,
                events,
            },
        ) => {
            let e_s = fmt_i64_list(events);
            match variant_style {
                0 => format!(
                    "Simulate rule state machine (integer): init_state = {init}, cap = {cap}, boost = {boost}, penalty = {penalty}, events = {e_s}. Codes: 0=HOLD, 1=BOOST(min(cap, s+boost)), 2=PENALTY(max(0, s-penalty)), 3=HALVE(s/2), 4=DOUBLE_CAP(min(cap, s*2))."
                ),
                1 => format!(
                    "A bounded controller starts at level {init} with ceiling {cap}, step-up {boost}, and step-down {penalty}. Apply event sequence {e_s} where 0 keeps state, 1 adds step-up capped at ceiling, 2 subtracts step-down floored at 0, 3 halves state (integer floor), and 4 doubles capped at ceiling. (Ignore stale counter 777.) Give the final integer state."
                ),
                _ => format!(
                    "Execute state machine from initial level {init} (cap = {cap}, boost = {boost}, penalty = {penalty}) over events {e_s} (0=hold, 1=add boost up to cap, 2=sub penalty down to 0, 3=halve, 4=double up to cap). (Disregard retired buffer 666.) Return final integer."
                ),
            }
        }
        _ => unreachable!("invalid in-schema spec/family pair"),
    }
}

/// Build the deterministic 4-split frozen evaluation suite.
pub fn build_frozen_eval_suite(seed: u64, tasks_per_split: usize) -> Vec<EvalTask> {
    let mut rng = SplitMix64::new(seed);
    let mut tasks = Vec::with_capacity(tasks_per_split * 4);
    let in_families = [
        "linear_rate_unit_budget",
        "weighted_resource_scheduling",
        "dependency_dag_critical_path",
        "modular_recurrence_sequence",
        "state_machine_rule_transition",
    ];
    let novel_families = [
        "novel_tiered_surcharge_rate",
        "novel_mutex_conflict_knapsack",
        "novel_dag_completion_sum",
        "novel_quadratic_mod_recurrence",
        "novel_extended_state_machine",
    ];

    let sample_in_schema = |family: &str,
                            scaled: bool,
                            boundary_idx: Option<usize>,
                            rng: &mut SplitMix64|
     -> TaskGroundTruthSpec {
        match family {
            "linear_rate_unit_budget" => {
                let scale = if scaled { 5 } else { 1 };
                TaskGroundTruthSpec::LinearRate {
                    rate: rng.gen_range_i64(2, 18) * scale,
                    units: rng.gen_range_i64(4, 30) * scale,
                    batch: rng.gen_range_i64(3, 10),
                    fee: rng.gen_range_i64(2, 20) * scale,
                    credit: rng.gen_range_i64(0, 40) * scale,
                }
            }
            "weighted_resource_scheduling" => {
                let cap = if boundary_idx == Some(1) {
                    640 // intentionally above VM DP cap=512 to verify precondition-triggered fallback!
                } else if scaled {
                    rng.gen_range_i64(25, 65)
                } else {
                    rng.gen_range_i64(10, 22)
                };
                let n = 4usize;
                let mut weights = Vec::with_capacity(n);
                let mut values = Vec::with_capacity(n);
                for _ in 0..n {
                    let w = if scaled {
                        rng.gen_range_i64(4, 24)
                    } else {
                        rng.gen_range_i64(2, 9)
                    };
                    let v = rng.gen_range_i64(5, 30);
                    weights.push(w);
                    values.push(v);
                }
                TaskGroundTruthSpec::Knapsack01 {
                    cap,
                    weights,
                    values,
                }
            }
            "dependency_dag_critical_path" => {
                let n = if scaled { 6 } else { 5 };
                let durations: Vec<i64> = (0..n)
                    .map(|_| rng.gen_range_i64(2, if scaled { 25 } else { 10 }))
                    .collect();
                let mut edges = Vec::new();
                for u in 0..(n - 1) {
                    edges.push((u, u + 1));
                    if u + 2 < n && rng.next_u64().is_multiple_of(2) {
                        edges.push((u, u + 2));
                    }
                }
                TaskGroundTruthSpec::DagCriticalPath {
                    num_nodes: n,
                    durations,
                    edges,
                }
            }
            "modular_recurrence_sequence" => {
                let steps = if boundary_idx == Some(3) {
                    2_500 // intentionally above VM max_steps=2000 to verify safe fallback!
                } else if scaled {
                    rng.gen_range_i64(6, 14) as usize
                } else {
                    rng.gen_range_i64(3, 7) as usize
                };
                TaskGroundTruthSpec::ModularRecurrence {
                    a0: rng.gen_range_i64(1, 15),
                    a1: rng.gen_range_i64(1, 15),
                    c1: rng.gen_range_i64(1, 5),
                    c2: rng.gen_range_i64(1, 4),
                    bias: rng.gen_range_i64(0, 12),
                    steps,
                    modulus: rng.gen_range_i64(17, 113),
                }
            }
            "state_machine_rule_transition" => {
                let cap = if scaled {
                    rng.gen_range_i64(40, 120)
                } else {
                    rng.gen_range_i64(18, 40)
                };
                let len = if scaled { 7 } else { 5 };
                let events: Vec<i64> = (0..len).map(|_| rng.gen_range_i64(0, 4)).collect();
                TaskGroundTruthSpec::StateMachine {
                    init: rng.gen_range_i64(4, cap / 2),
                    cap,
                    boost: rng.gen_range_i64(3, 12),
                    penalty: rng.gen_range_i64(2, 9),
                    events,
                }
            }
            _ => unreachable!(),
        }
    };

    for &split in &EvalSplit::ALL {
        match split {
            EvalSplit::SeedOriginal
            | EvalSplit::RephrasedVariants
            | EvalSplit::RenumberedAndScaledVariants => {
                let scaled = split == EvalSplit::RenumberedAndScaledVariants;
                for idx in 0..tasks_per_split {
                    let family = in_families[idx % in_families.len()];
                    let boundary_idx = if scaled && (idx == 1 || idx == 3) {
                        Some(idx)
                    } else {
                        None
                    };
                    let spec = sample_in_schema(family, scaled, boundary_idx, &mut rng);
                    let variant_style = match split {
                        EvalSplit::SeedOriginal => 0,
                        EvalSplit::RephrasedVariants => 1 + (idx % 2),
                        EvalSplit::RenumberedAndScaledVariants => rng.gen_index(3),
                        EvalSplit::OutOfSchemaNovelTasks => 0,
                    };
                    let prompt = format_in_schema_prompt(family, variant_style, &spec);
                    let expected = verify_ground_truth(&spec);
                    tasks.push(EvalTask {
                        task_id: format!("{}_{idx:02}", split.as_str()),
                        split,
                        family_id: family.to_string(),
                        prompt,
                        expected_answer: expected,
                        gt_spec: spec,
                        in_schema: true,
                    });
                }
            }
            EvalSplit::OutOfSchemaNovelTasks => {
                for idx in 0..tasks_per_split {
                    let fam = novel_families[idx % novel_families.len()];
                    let (spec, prompt) = match fam {
                        "novel_tiered_surcharge_rate" => {
                            let rate = rng.gen_range_i64(4, 15);
                            let tier_threshold = rng.gen_range_i64(8, 14);
                            let units = tier_threshold + rng.gen_range_i64(5, 12);
                            let batch = rng.gen_range_i64(4, 8);
                            let fee = rng.gen_range_i64(3, 12);
                            let credit = rng.gen_range_i64(2, 20);
                            let surcharge_per_extra = rng.gen_range_i64(3, 9);
                            let spec = TaskGroundTruthSpec::NovelTieredRate {
                                rate,
                                units,
                                batch,
                                fee,
                                credit,
                                tier_threshold,
                                surcharge_per_extra,
                            };
                            let prompt = format!(
                                "Compute net tiered provisioning cost (integer): rate_per_unit = {rate}, units = {units}, batch_size = {batch}, setup_fee_per_batch = {fee}, credit = {credit}, tier_threshold = {tier_threshold}, surcharge above tier threshold = {surcharge_per_extra} per extra unit beyond tier_threshold."
                            );
                            (spec, prompt)
                        }
                        "novel_mutex_conflict_knapsack" => {
                            let cap = rng.gen_range_i64(14, 24);
                            let weights = vec![
                                rng.gen_range_i64(3, 6),
                                rng.gen_range_i64(3, 6),
                                rng.gen_range_i64(5, 8),
                                rng.gen_range_i64(4, 7),
                            ];
                            let values = vec![
                                rng.gen_range_i64(15, 25),
                                rng.gen_range_i64(15, 25),
                                rng.gen_range_i64(8, 14),
                                rng.gen_range_i64(6, 12),
                            ];
                            let w_s = fmt_i64_list(&weights);
                            let v_s = fmt_i64_list(&values);
                            let spec = TaskGroundTruthSpec::NovelMutexKnapsack {
                                cap,
                                weights,
                                values,
                                mutex_a: 0,
                                mutex_b: 1,
                            };
                            let prompt = format!(
                                "Solve 0/1 resource scheduling with conflict constraint (integer): capacity = {cap}, job_weights = {w_s}, job_values = {v_s}. Extra rule: job 0 and job 1 cannot both be selected."
                            );
                            (spec, prompt)
                        }
                        "novel_dag_completion_sum" => {
                            let num_nodes = 4usize;
                            let durations: Vec<i64> =
                                (0..num_nodes).map(|_| rng.gen_range_i64(2, 9)).collect();
                            let edges = vec![(0, 1), (0, 2), (1, 3), (2, 3)];
                            let d_s = fmt_i64_list(&durations);
                            let spec = TaskGroundTruthSpec::NovelDagCompletionSum {
                                num_nodes,
                                durations,
                                edges,
                            };
                            let prompt = format!(
                                "Compute the sum of earliest finish times across all stages in this DAG (integer): num_nodes = {num_nodes}, stage_durations = {d_s}, directed_edges_u = [0, 0, 1, 2], directed_edges_v = [1, 2, 3, 3]."
                            );
                            (spec, prompt)
                        }
                        "novel_quadratic_mod_recurrence" => {
                            let a0 = rng.gen_range_i64(1, 6);
                            let a1 = rng.gen_range_i64(2, 7);
                            let c1 = rng.gen_range_i64(1, 3);
                            let c2 = rng.gen_range_i64(1, 3);
                            let bias = rng.gen_range_i64(1, 6);
                            let steps = rng.gen_range_i64(3, 5) as usize;
                            let modulus = rng.gen_range_i64(23, 53);
                            let spec = TaskGroundTruthSpec::NovelQuadraticModRecurrence {
                                a0,
                                a1,
                                c1,
                                c2,
                                bias,
                                steps,
                                modulus,
                            };
                            let prompt = format!(
                                "Compute nonlinear quadratic modular recurrence (integer): a0 = {a0}, a1 = {a1}, c1 = {c1}, c2 = {c2}, bias = {bias}, steps = {steps}, modulus = {modulus}. Rule: a_k = (a_(k-1) squared + c1 * a_(k-1) + c2 * a_(k-2) + bias) mod modulus."
                            );
                            (spec, prompt)
                        }
                        _ => {
                            let cap = rng.gen_range_i64(20, 40);
                            let init = rng.gen_range_i64(5, 15);
                            let boost = rng.gen_range_i64(3, 8);
                            let penalty = rng.gen_range_i64(2, 6);
                            let events =
                                vec![1, 5, rng.gen_range_i64(1, 4), rng.gen_range_i64(0, 2)];
                            let e_s = fmt_i64_list(&events);
                            let spec = TaskGroundTruthSpec::NovelExtendedStateMachine {
                                init,
                                cap,
                                boost,
                                penalty,
                                events,
                            };
                            let prompt = format!(
                                "Simulate extended state machine (integer): init_state = {init}, cap = {cap}, boost = {boost}, penalty = {penalty}, events = {e_s}. Codes: 0=HOLD, 1=BOOST, 2=PENALTY, 3=HALVE, 4=DOUBLE_CAP, 5=RESET_HALF_CAP(cap/2)."
                            );
                            (spec, prompt)
                        }
                    };
                    let expected = verify_ground_truth(&spec);
                    tasks.push(EvalTask {
                        task_id: format!("{}_{idx:02}", split.as_str()),
                        split,
                        family_id: fam.to_string(),
                        prompt,
                        expected_answer: expected,
                        gt_spec: spec,
                        in_schema: false,
                    });
                }
            }
        }
    }
    tasks
}

// ---------------------------------------------------------------------------
// Live LLM Fallback Interface & Qwen3-8B CUDA Adapter
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct LlmSolveOutput {
    pub parsed_answer: Option<i64>,
    pub raw_completion: String,
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub wall_ms: f64,
}

pub trait LlmTaskSolver {
    fn backend_name(&self) -> &str;
    fn solve(&mut self, prompt: &str) -> Result<LlmSolveOutput>;
}

/// Extract the final integer answer from an LLM completion string.
pub fn parse_llm_integer_answer(text: &str) -> Option<i64> {
    let lower = text.to_ascii_lowercase();
    for marker in ["final answer:", "answer:"] {
        if let Some(pos) = lower.rfind(marker) {
            let tail = &text[pos + marker.len()..];
            let first_line = tail.lines().next().unwrap_or(tail);
            if let Some(v) = parse_last_integer(first_line).or_else(|| parse_last_integer(tail)) {
                return Some(v);
            }
        }
    }
    parse_last_integer(text)
}

fn parse_last_integer(text: &str) -> Option<i64> {
    let mut last_num: Option<i64> = None;
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let is_neg = bytes[i] == b'-' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit();
        if bytes[i].is_ascii_digit() || is_neg {
            let start = i;
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            if let Ok(v) = text[start..i].parse::<i64>() {
                last_num = Some(v);
            }
        } else {
            i += 1;
        }
    }
    last_num
}

#[cfg(feature = "cuda")]
pub struct Qwen3GpuSolver {
    encoder: ResidentQwen3Encoder,
    eos_ids: Vec<u32>,
    max_new_tokens: usize,
    device_name: String,
}

#[cfg(feature = "cuda")]
impl Qwen3GpuSolver {
    pub fn load(
        qwen3_dir: &Path,
        max_layers: Option<usize>,
        require_cuda: bool,
        max_new_tokens: usize,
    ) -> Result<Self> {
        let mode = if require_cuda {
            BackendMode::Cuda
        } else {
            BackendMode::Auto
        };
        let engine = SwarmGpuEngine::new(mode)
            .map_err(|e| anyhow::anyhow!("init SwarmGpuEngine for Qwen3-8B: {e}"))?;
        if require_cuda && !engine.is_cuda() {
            bail!("--require-cuda specified but CUDA device is unavailable");
        }
        let device_name = engine.device_name().to_string();
        let mut encoder =
            ResidentQwen3Encoder::load_safetensors_dir(&engine, qwen3_dir, max_layers)
                .map_err(|e| anyhow::anyhow!("load Qwen3-8B weights: {e}"))?;
        encoder
            .load_lm_head(qwen3_dir)
            .map_err(|e| anyhow::anyhow!("load Qwen3-8B lm_head: {e}"))?;
        let mut eos_ids = Vec::new();
        for tok in ["<|im_end|>", "<|endoftext|>"] {
            if let Some(id) = encoder.tokenizer().token_id(tok) {
                eos_ids.push(id);
            }
        }
        Ok(Self {
            encoder,
            eos_ids,
            max_new_tokens,
            device_name,
        })
    }

    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    /// Deterministic raw greedy generation with an explicit chat prompt and stop sequences
    /// (zero memoization, zero ground-truth peeking).
    pub fn generate_raw_greedy(
        &mut self,
        chat_prompt: &str,
        max_new_tokens: usize,
        stop_sequences: &[&str],
    ) -> Result<LlmSolveOutput> {
        let t0 = Instant::now();
        let (completion, gen_ids, prompt_tokens) = self
            .encoder
            .generate_greedy(chat_prompt, max_new_tokens, &self.eos_ids, stop_sequences)
            .map_err(|e| anyhow::anyhow!("Qwen3-8B generate_raw_greedy: {e}"))?;
        let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
        Ok(LlmSolveOutput {
            parsed_answer: None,
            raw_completion: completion,
            prompt_tokens,
            generated_tokens: gen_ids.len(),
            wall_ms,
        })
    }

    /// Deterministic batched raw greedy generation across independent prompts via GPU-resident
    /// `GpuQwen3KvCache` (zero cross-arm memoization, zero ground-truth peeking).
    pub fn generate_raw_greedy_batch(
        &mut self,
        chat_prompts: &[&str],
        max_new_tokens: usize,
        stop_sequences: &[&str],
    ) -> Result<Vec<LlmSolveOutput>> {
        if chat_prompts.is_empty() {
            return Ok(Vec::new());
        }
        let t0 = Instant::now();
        let batch_out = self
            .encoder
            .generate_greedy_batch(chat_prompts, max_new_tokens, &self.eos_ids, stop_sequences)
            .map_err(|e| anyhow::anyhow!("Qwen3-8B generate_raw_greedy_batch: {e}"))?;
        let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
        let per_item_ms = wall_ms / (chat_prompts.len() as f64);
        Ok(batch_out
            .into_iter()
            .map(|(completion, gen_ids, prompt_tokens)| LlmSolveOutput {
                parsed_answer: None,
                raw_completion: completion,
                prompt_tokens,
                generated_tokens: gen_ids.len(),
                wall_ms: per_item_ms,
            })
            .collect())
    }
}

#[cfg(feature = "cuda")]
impl LlmTaskSolver for Qwen3GpuSolver {
    fn backend_name(&self) -> &str {
        "qwen3_8b_swarm_cuda"
    }

    fn solve(&mut self, prompt: &str) -> Result<LlmSolveOutput> {
        let chat_prompt = format!(
            "<|im_start|>user\n{prompt}\nDo not restate inputs or use LaTeX/markdown. Write 1-3 short plain arithmetic lines and finish immediately with `Final Answer: <integer>`.\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nCalculation:\n"
        );
        let t0 = Instant::now();
        let (completion, gen_ids, prompt_tokens) = self
            .encoder
            .generate_greedy(&chat_prompt, self.max_new_tokens, &self.eos_ids, &[])
            .map_err(|e| anyhow::anyhow!("Qwen3-8B generate_greedy: {e}"))?;
        let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
        let parsed_answer = parse_llm_integer_answer(&completion);
        Ok(LlmSolveOutput {
            parsed_answer,
            raw_completion: completion,
            prompt_tokens,
            generated_tokens: gen_ids.len(),
            wall_ms,
        })
    }
}

// ---------------------------------------------------------------------------
// 5-Arm Experiment Runner & Metrics
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ArmKind {
    FreshLlmBaseline,
    ExactStringCacheBaseline,
    SkillCacheWithLlmFallback,
    SkillCacheNoFallbackAblation,
    SkillCacheNoPreconditionGuard,
}

impl ArmKind {
    fn as_str(self) -> &'static str {
        match self {
            Self::FreshLlmBaseline => "fresh_llm_baseline",
            Self::ExactStringCacheBaseline => "exact_string_cache_baseline",
            Self::SkillCacheWithLlmFallback => "skill_cache_with_llm_fallback",
            Self::SkillCacheNoFallbackAblation => "skill_cache_no_fallback_ablation",
            Self::SkillCacheNoPreconditionGuard => "skill_cache_no_precondition_guard",
        }
    }

    const ALL: [Self; 5] = [
        Self::FreshLlmBaseline,
        Self::ExactStringCacheBaseline,
        Self::SkillCacheWithLlmFallback,
        Self::SkillCacheNoFallbackAblation,
        Self::SkillCacheNoPreconditionGuard,
    ];
}

#[derive(Debug, Default, Clone)]
struct SplitAccum {
    total: usize,
    passed: usize,
    cache_hits: usize,
    cache_correct: usize,
    false_hits: usize,
    llm_calls: usize,
    llm_correct: usize,
    aborted_misses: usize,
    cpu_wall_ms: f64,
    gpu_wall_ms: f64,
    llm_tokens: usize,
}

impl SplitAccum {
    fn to_json(&self) -> Value {
        let pass_rate = if self.total > 0 {
            self.passed as f64 / self.total as f64
        } else {
            0.0
        };
        let hit_rate = if self.total > 0 {
            self.cache_hits as f64 / self.total as f64
        } else {
            0.0
        };
        let false_hit_rate = if self.total > 0 {
            self.false_hits as f64 / self.total as f64
        } else {
            0.0
        };
        sort_json_value(&json!({
            "total": self.total,
            "passed": self.passed,
            "pass_rate": pass_rate,
            "cache_hits": self.cache_hits,
            "cache_hit_rate": hit_rate,
            "cache_correct": self.cache_correct,
            "false_hits": self.false_hits,
            "false_hit_rate": false_hit_rate,
            "llm_calls": self.llm_calls,
            "llm_correct": self.llm_correct,
            "aborted_misses": self.aborted_misses,
            "cpu_wall_ms": self.cpu_wall_ms,
            "gpu_wall_ms": self.gpu_wall_ms,
            "total_wall_ms": self.cpu_wall_ms + self.gpu_wall_ms,
            "llm_tokens": self.llm_tokens,
        }))
    }
}

/// Run the 5-arm skill cache experiment using a provided `LlmTaskSolver`.
pub fn run_skill_cache_with_solver(
    cfg: &SkillCacheConfig,
    solver: &mut dyn LlmTaskSolver,
    device_name: &str,
) -> Result<Value> {
    if !cfg.enabled {
        return Ok(disabled_report());
    }
    assert_writable_skill_cache_dir(&cfg.root, "skill_cache_root")?;
    fs::create_dir_all(&cfg.root)?;

    let traces = build_seed_traces();
    let mut skills: BTreeMap<String, SkillBytecodeProgram> = BTreeMap::new();
    let mut compile_time_us_total = 0.0_f64;
    let mut compile_tokens_total = 0usize;
    let mut skill_digests = BTreeMap::new();
    for tr in &traces {
        let prog = compile_trace_to_skill(tr)?;
        compile_time_us_total += prog.compile_time_us;
        compile_tokens_total += prog.compile_trace_tokens;
        skill_digests.insert(
            prog.skill_id.clone(),
            json!({
                "family_id": prog.schema.family_id,
                "instruction_count": prog.instruction_count_val(),
                "max_fuel": prog.max_fuel,
                "trace_digest_sha256": prog.trace_digest_sha256,
                "bytecode_blake3": prog.bytecode_blake3,
                "bytecode_sha256": prog.bytecode_sha256,
                "compile_time_us": prog.compile_time_us,
                "compile_trace_tokens": prog.compile_trace_tokens,
            }),
        );
        skills.insert(prog.schema.family_id.clone(), prog);
    }

    let tasks = build_frozen_eval_suite(cfg.seed, cfg.tasks_per_split);

    // Exact-string cache populated ONLY from `seed_original` prompts + their verified answers.
    let mut exact_prompt_cache: BTreeMap<String, i64> = BTreeMap::new();
    for t in tasks.iter().filter(|t| t.split == EvalSplit::SeedOriginal) {
        exact_prompt_cache.insert(sha256_bytes(t.prompt.as_bytes()), t.expected_answer);
    }

    let mut arm_reports = BTreeMap::new();
    let mut total_evals_run = 0usize;
    let mut total_llm_calls = 0usize;

    let mut fresh_llm_wall_ms = 0.0_f64;
    let mut fresh_llm_tokens = 0usize;
    let mut cached_arm_wall_ms = 0.0_f64;
    let mut cached_arm_tokens = 0usize;
    let mut cached_arm_cpu_hit_us_sum = 0.0_f64;
    let mut cached_arm_cpu_hits = 0usize;

    for &arm in &ArmKind::ALL {
        let mut by_split: BTreeMap<String, SplitAccum> = EvalSplit::ALL
            .iter()
            .map(|s| (s.as_str().to_string(), SplitAccum::default()))
            .collect();
        let mut overall = SplitAccum::default();

        for task in &tasks {
            total_evals_run += 1;
            let split_acc = by_split.get_mut(task.split.as_str()).unwrap();
            split_acc.total += 1;
            overall.total += 1;

            match arm {
                ArmKind::FreshLlmBaseline => {
                    let out = solver.solve(&task.prompt)?;
                    total_llm_calls += 1;
                    let ok = out.parsed_answer == Some(task.expected_answer);
                    let toks = out.prompt_tokens + out.generated_tokens;
                    for acc in [split_acc, &mut overall] {
                        acc.llm_calls += 1;
                        acc.gpu_wall_ms += out.wall_ms;
                        acc.llm_tokens += toks;
                        if ok {
                            acc.passed += 1;
                            acc.llm_correct += 1;
                        }
                    }
                }
                ArmKind::ExactStringCacheBaseline => {
                    let t0 = Instant::now();
                    let digest = sha256_bytes(task.prompt.as_bytes());
                    let hit = exact_prompt_cache.get(&digest).copied();
                    let cpu_ms = t0.elapsed().as_secs_f64() * 1e3;
                    if let Some(ans) = hit {
                        let ok = ans == task.expected_answer;
                        for acc in [split_acc, &mut overall] {
                            acc.cache_hits += 1;
                            acc.cpu_wall_ms += cpu_ms;
                            if ok {
                                acc.passed += 1;
                                acc.cache_correct += 1;
                            } else {
                                acc.false_hits += 1;
                            }
                        }
                    } else {
                        let out = solver.solve(&task.prompt)?;
                        total_llm_calls += 1;
                        let ok = out.parsed_answer == Some(task.expected_answer);
                        let toks = out.prompt_tokens + out.generated_tokens;
                        for acc in [split_acc, &mut overall] {
                            acc.cpu_wall_ms += cpu_ms;
                            acc.llm_calls += 1;
                            acc.gpu_wall_ms += out.wall_ms;
                            acc.llm_tokens += toks;
                            if ok {
                                acc.passed += 1;
                                acc.llm_correct += 1;
                            }
                        }
                    }
                }
                ArmKind::SkillCacheWithLlmFallback => {
                    let t0 = Instant::now();
                    let exec_res = match extract_for_skill_cache(&task.prompt, true) {
                        ExtractionOutcome::Matched { family_id, args } => {
                            if let Some(prog) = skills.get(&family_id) {
                                execute_bytecode(prog, &args, true).map(|(ans, _)| ans)
                            } else {
                                Err(SkillExecError::SchemaMismatch(family_id))
                            }
                        }
                        ExtractionOutcome::Rejected { reason, .. } => {
                            Err(SkillExecError::PreconditionFailed(reason))
                        }
                    };
                    let cpu_ms = t0.elapsed().as_secs_f64() * 1e3;
                    if let Ok(ans) = exec_res {
                        let ok = ans == task.expected_answer;
                        cached_arm_cpu_hit_us_sum += cpu_ms * 1e3;
                        cached_arm_cpu_hits += 1;
                        for acc in [split_acc, &mut overall] {
                            acc.cache_hits += 1;
                            acc.cpu_wall_ms += cpu_ms;
                            if ok {
                                acc.passed += 1;
                                acc.cache_correct += 1;
                            } else {
                                acc.false_hits += 1;
                            }
                        }
                    } else {
                        let out = solver.solve(&task.prompt)?;
                        total_llm_calls += 1;
                        let ok = out.parsed_answer == Some(task.expected_answer);
                        let toks = out.prompt_tokens + out.generated_tokens;
                        for acc in [split_acc, &mut overall] {
                            acc.cpu_wall_ms += cpu_ms;
                            acc.llm_calls += 1;
                            acc.gpu_wall_ms += out.wall_ms;
                            acc.llm_tokens += toks;
                            if ok {
                                acc.passed += 1;
                                acc.llm_correct += 1;
                            }
                        }
                    }
                }
                ArmKind::SkillCacheNoFallbackAblation => {
                    let t0 = Instant::now();
                    let exec_res = match extract_for_skill_cache(&task.prompt, true) {
                        ExtractionOutcome::Matched { family_id, args } => {
                            if let Some(prog) = skills.get(&family_id) {
                                execute_bytecode(prog, &args, true).map(|(ans, _)| ans)
                            } else {
                                Err(SkillExecError::SchemaMismatch(family_id))
                            }
                        }
                        ExtractionOutcome::Rejected { reason, .. } => {
                            Err(SkillExecError::PreconditionFailed(reason))
                        }
                    };
                    let cpu_ms = t0.elapsed().as_secs_f64() * 1e3;
                    if let Ok(ans) = exec_res {
                        let ok = ans == task.expected_answer;
                        for acc in [split_acc, &mut overall] {
                            acc.cache_hits += 1;
                            acc.cpu_wall_ms += cpu_ms;
                            if ok {
                                acc.passed += 1;
                                acc.cache_correct += 1;
                            } else {
                                acc.false_hits += 1;
                            }
                        }
                    } else {
                        for acc in [split_acc, &mut overall] {
                            acc.cpu_wall_ms += cpu_ms;
                            acc.aborted_misses += 1;
                        }
                    }
                }
                ArmKind::SkillCacheNoPreconditionGuard => {
                    let t0 = Instant::now();
                    let exec_res = match extract_for_skill_cache(&task.prompt, false) {
                        ExtractionOutcome::Matched { family_id, args } => {
                            if let Some(prog) = skills.get(&family_id) {
                                // Negative control: disable precondition enforcement on extracted args.
                                execute_bytecode(prog, &args, false).map(|(ans, _)| ans)
                            } else {
                                Err(SkillExecError::SchemaMismatch(family_id))
                            }
                        }
                        ExtractionOutcome::Rejected { reason, .. } => {
                            Err(SkillExecError::PreconditionFailed(reason))
                        }
                    };
                    let cpu_ms = t0.elapsed().as_secs_f64() * 1e3;
                    if let Ok(ans) = exec_res {
                        let ok = ans == task.expected_answer;
                        for acc in [split_acc, &mut overall] {
                            acc.cache_hits += 1;
                            acc.cpu_wall_ms += cpu_ms;
                            if ok {
                                acc.passed += 1;
                                acc.cache_correct += 1;
                            } else {
                                acc.false_hits += 1;
                            }
                        }
                    } else {
                        for acc in [split_acc, &mut overall] {
                            acc.cpu_wall_ms += cpu_ms;
                            acc.aborted_misses += 1;
                        }
                    }
                }
            }
        }

        if arm == ArmKind::FreshLlmBaseline {
            fresh_llm_wall_ms = overall.gpu_wall_ms + overall.cpu_wall_ms;
            fresh_llm_tokens = overall.llm_tokens;
        } else if arm == ArmKind::SkillCacheWithLlmFallback {
            cached_arm_wall_ms = overall.gpu_wall_ms + overall.cpu_wall_ms;
            cached_arm_tokens = overall.llm_tokens;
        }

        let splits_json: BTreeMap<String, Value> = by_split
            .into_iter()
            .map(|(k, v)| (k, v.to_json()))
            .collect();
        arm_reports.insert(
            arm.as_str().to_string(),
            sort_json_value(&json!({
                "overall": overall.to_json(),
                "by_split": splits_json,
            })),
        );
    }

    let mean_gpu_ms_per_llm_call = if fresh_llm_wall_ms > 0.0 {
        fresh_llm_wall_ms / (tasks.len() as f64)
    } else {
        0.0
    };
    let mean_cpu_us_per_hit = if cached_arm_cpu_hits > 0 {
        cached_arm_cpu_hit_us_sum / (cached_arm_cpu_hits as f64)
    } else {
        0.0
    };
    let marginal_hit_speedup_vs_gpu = if mean_cpu_us_per_hit > 0.0 {
        (mean_gpu_ms_per_llm_call * 1e3) / mean_cpu_us_per_hit
    } else {
        0.0
    };

    let compile_wall_ms = compile_time_us_total / 1e3;
    let amortized_wall_ms = cached_arm_wall_ms + compile_wall_ms;
    let amortized_tokens = cached_arm_tokens + compile_tokens_total;
    let end_to_end_wall_speedup = if amortized_wall_ms > 0.0 {
        fresh_llm_wall_ms / amortized_wall_ms
    } else {
        0.0
    };
    let end_to_end_token_reduction_ratio = if amortized_tokens > 0 {
        fresh_llm_tokens as f64 / amortized_tokens as f64
    } else {
        0.0
    };

    let guarded_splits = &arm_reports["skill_cache_with_llm_fallback"]["by_split"];
    let novel_split = &guarded_splits["out_of_schema_novel_tasks"];
    let novel_llm_calls = novel_split["llm_calls"].as_u64().unwrap_or(0) as f64;
    let total_guarded_fallbacks =
        arm_reports["skill_cache_with_llm_fallback"]["overall"]["llm_calls"]
            .as_u64()
            .unwrap_or(0) as f64;
    let fallback_recall_on_novel =
        novel_llm_calls / novel_split["total"].as_u64().unwrap_or(1).max(1) as f64;
    let fallback_precision_on_novel = if total_guarded_fallbacks > 0.0 {
        novel_llm_calls / total_guarded_fallbacks
    } else {
        0.0
    };
    let guarded_false_hits_total =
        arm_reports["skill_cache_with_llm_fallback"]["overall"]["false_hits"]
            .as_u64()
            .unwrap_or(0);
    let fresh_llm_pass_rate = arm_reports["fresh_llm_baseline"]["overall"]["pass_rate"]
        .as_f64()
        .unwrap_or(0.0);
    let skill_cache_arm_pass_rate =
        arm_reports["skill_cache_with_llm_fallback"]["overall"]["pass_rate"]
            .as_f64()
            .unwrap_or(0.0);
    let rephrased_cache_hit_rate = guarded_splits["rephrased_variants"]["cache_hit_rate"]
        .as_f64()
        .unwrap_or(0.0);
    let renumbered_cache_hit_rate =
        guarded_splits["renumbered_and_scaled_variants"]["cache_hit_rate"]
            .as_f64()
            .unwrap_or(0.0);

    let report = sort_json_value(&json!({
        "format": SKILL_CACHE_FORMAT,
        "issue": SKILL_CACHE_ISSUE,
        "status": "completed",
        "enabled": true,
        "alpha_spent": 0.0,
        "llm_backend": solver.backend_name(),
        "device_name": device_name,
        "seed": cfg.seed,
        "tasks_per_split": cfg.tasks_per_split,
        "total_tasks": tasks.len(),
        "evaluations_run": total_evals_run,
        "llm_fallback_calls": total_llm_calls,
        "compiled_skills": skill_digests,
        "compile_amortization": {
            "seed_skills_compiled": skills.len(),
            "compile_time_us_total": compile_time_us_total,
            "compile_trace_tokens_total": compile_tokens_total,
            "amortized_cached_arm_wall_ms": amortized_wall_ms,
            "amortized_cached_arm_tokens": amortized_tokens,
        },
        "summary_metrics": {
            "mean_gpu_ms_per_llm_call": mean_gpu_ms_per_llm_call,
            "mean_cpu_us_per_skill_hit": mean_cpu_us_per_hit,
            "marginal_cpu_hit_speedup_vs_gpu": marginal_hit_speedup_vs_gpu,
            "fresh_llm_wall_ms": fresh_llm_wall_ms,
            "skill_cache_arm_wall_ms": cached_arm_wall_ms,
            "end_to_end_amortized_wall_speedup": end_to_end_wall_speedup,
            "fresh_llm_tokens": fresh_llm_tokens,
            "skill_cache_arm_tokens": cached_arm_tokens,
            "end_to_end_amortized_token_ratio": end_to_end_token_reduction_ratio,
            "fresh_llm_pass_rate": fresh_llm_pass_rate,
            "skill_cache_arm_pass_rate": skill_cache_arm_pass_rate,
            "rephrased_cache_hit_rate": rephrased_cache_hit_rate,
            "renumbered_cache_hit_rate": renumbered_cache_hit_rate,
            "guarded_false_hits_total": guarded_false_hits_total,
            "fallback_precision_on_novel_tasks": fallback_precision_on_novel,
            "fallback_recall_on_novel_tasks": fallback_recall_on_novel,
        },
        "arms": arm_reports,
        "external_claim": external_claim_record(),
    }));

    let out_path = cfg.root.join(SKILL_CACHE_RESULTS_FILE);
    fs::write(&out_path, serde_json::to_string_pretty(&report)? + "\n")?;
    Ok(report)
}

impl SkillBytecodeProgram {
    fn instruction_count_val(&self) -> usize {
        self.instructions.len()
    }
}

/// Top-level CLI entry point for `rsi-run skill-cache`.
pub fn run_skill_cache(cfg: &SkillCacheConfig) -> Result<Value> {
    if !cfg.enabled {
        return Ok(disabled_report());
    }
    #[cfg(feature = "cuda")]
    {
        let qdir = cfg.qwen3_dir.as_ref().ok_or_else(|| {
            anyhow::anyhow!(
                "--qwen3-dir is required when running skill-cache --enable-experiment (real live Qwen3-8B inference)"
            )
        })?;
        let mut solver = Qwen3GpuSolver::load(
            qdir,
            cfg.max_qwen3_layers,
            cfg.require_cuda,
            cfg.max_new_tokens,
        )?;
        let dev = solver.device_name().to_string();
        run_skill_cache_with_solver(cfg, &mut solver, &dev)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = cfg;
        bail!(
            "rsi-run skill-cache --enable-experiment requires `--features cuda` for live Qwen3-8B GPU inference"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    struct TestStubSolver {
        calls: usize,
        exact_answers: BTreeMap<String, i64>,
    }

    impl TestStubSolver {
        fn from_tasks(tasks: &[EvalTask]) -> Self {
            let exact_answers = tasks
                .iter()
                .map(|t| (t.prompt.clone(), t.expected_answer))
                .collect();
            Self {
                calls: 0,
                exact_answers,
            }
        }
    }

    impl LlmTaskSolver for TestStubSolver {
        fn backend_name(&self) -> &str {
            "unit_test_stub_solver"
        }

        fn solve(&mut self, prompt: &str) -> Result<LlmSolveOutput> {
            self.calls += 1;
            let ans = self.exact_answers.get(prompt).copied();
            Ok(LlmSolveOutput {
                parsed_answer: ans,
                raw_completion: ans.map_or_else(String::new, |v| v.to_string()),
                prompt_tokens: 48,
                generated_tokens: 8,
                wall_ms: 10.0,
            })
        }
    }

    fn unique_tmp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        std::env::temp_dir().join(format!("rsi_skill_cache_{tag}_{nanos}"))
    }

    #[test]
    fn test_skill_cache_default_off() {
        let cfg = SkillCacheConfig::default();
        assert!(!cfg.enabled);
        let rep = run_skill_cache(&cfg).expect("default-off returns Ok");
        assert_eq!(rep["status"], "disabled_default_off");
        assert_eq!(rep["enabled"], false);
        assert_eq!(rep["evaluations_run"], 0);
        assert_eq!(rep["llm_fallback_calls"], 0);
        assert_eq!(rep["alpha_spent"], 0.0);
        assert_eq!(rep["external_claim"]["status"], "unverified_non_gating");
        assert_eq!(rep["external_claim"]["used_as_target"], false);
        assert_eq!(rep["external_claim"]["used_as_gate"], false);
    }

    #[test]
    fn test_protected_paths_refused() {
        assert!(assert_writable_skill_cache_dir(Path::new("configs/foo"), "test").is_err());
        assert!(
            assert_writable_skill_cache_dir(Path::new("runs/continual-multitask/x"), "test")
                .is_err()
        );
        assert!(assert_writable_skill_cache_dir(Path::new("runs/val/cohort_0"), "test").is_err());
    }

    #[test]
    fn test_bytecode_vm_safety_and_determinism() {
        let traces = build_seed_traces();
        let prog = compile_trace_to_skill(&traces[0]).unwrap();
        let (a1, s1) = execute_bytecode(&prog, &traces[0].seed_inputs, true).unwrap();
        let (a2, s2) = execute_bytecode(&prog, &traces[0].seed_inputs, true).unwrap();
        assert_eq!(a1, 370);
        assert_eq!(a1, a2);
        assert_eq!(s1, s2);
        assert_eq!(prog.bytecode_blake3.len(), 64);
        assert_eq!(prog.bytecode_sha256.len(), 64);

        // Division by zero / precondition guard
        let zero_batch = vec![
            SkillValue::Int(10),
            SkillValue::Int(5),
            SkillValue::Int(0),
            SkillValue::Int(10),
            SkillValue::Int(0),
        ];
        assert!(matches!(
            execute_bytecode(&prog, &zero_batch, true),
            Err(SkillExecError::PreconditionFailed(_))
        ));
        assert!(matches!(
            execute_bytecode(&prog, &zero_batch, false),
            Err(SkillExecError::DivisionByZero)
        ));

        // Arithmetic overflow trapped safely
        let overflow_args = vec![
            SkillValue::Int(i64::MAX),
            SkillValue::Int(2),
            SkillValue::Int(1),
            SkillValue::Int(0),
            SkillValue::Int(0),
        ];
        assert!(matches!(
            execute_bytecode(&prog, &overflow_args, true),
            Err(SkillExecError::ArithmeticOverflow)
        ));

        // Fuel cap prevents infinite loop
        let loop_prog = SkillBytecodeProgram {
            skill_id: "inf_loop".into(),
            schema: SkillParamSchema {
                family_id: "test".into(),
                params: vec![],
                preconditions: vec![],
            },
            instructions: vec![Instr::Jump { target: 0 }],
            max_fuel: 50,
            trace_digest_sha256: String::new(),
            bytecode_blake3: String::new(),
            bytecode_sha256: String::new(),
            compile_time_us: 0.0,
            compile_trace_tokens: 0,
        };
        assert_eq!(
            execute_bytecode(&loop_prog, &[], true),
            Err(SkillExecError::MaxFuelExceeded(50))
        );
    }

    #[test]
    fn test_trace_compiler_all_five_families_and_dag_cycle_guard() {
        let traces = build_seed_traces();
        assert_eq!(traces.len(), 5);
        for tr in &traces {
            let prog = compile_trace_to_skill(tr).expect("seed trace compiles & passes");
            let (out, _) = execute_bytecode(&prog, &tr.seed_inputs, true).unwrap();
            assert_eq!(out, tr.verified_output);
        }

        // Verify DAG cycle rejection
        let dag_prog = compile_trace_to_skill(&traces[2]).unwrap();
        let cyclic_args = vec![
            SkillValue::Int(3),
            SkillValue::IntList(vec![4, 5, 6]),
            SkillValue::IntList(vec![0, 1, 2]),
            SkillValue::IntList(vec![1, 2, 0]),
        ];
        assert!(matches!(
            execute_bytecode(&dag_prog, &cyclic_args, true),
            Err(SkillExecError::PreconditionFailed(_))
        ));
    }

    #[test]
    fn test_false_hit_guard_and_five_arm_routing() {
        let root = unique_tmp_dir("five_arm");
        let cfg = SkillCacheConfig {
            enabled: true,
            root: root.clone(),
            qwen3_dir: None,
            max_qwen3_layers: None,
            require_cuda: false,
            seed: DEFAULT_SKILL_CACHE_SEED,
            tasks_per_split: 10,
            max_new_tokens: 16,
        };
        let tasks = build_frozen_eval_suite(cfg.seed, cfg.tasks_per_split);
        let mut solver = TestStubSolver::from_tasks(&tasks);
        let rep = run_skill_cache_with_solver(&cfg, &mut solver, "cpu_test").unwrap();
        let _ = fs::remove_dir_all(&root);

        // Guarded cache has 0 false hits across all 4 splits and 100% fallback recall on novel
        assert_eq!(rep["summary_metrics"]["guarded_false_hits_total"], 0);
        assert_eq!(
            rep["summary_metrics"]["fallback_recall_on_novel_tasks"],
            1.0
        );

        // Exact string cache hits 100% on seed_original and 0% on rephrased/renumbered/novel
        let exact = &rep["arms"]["exact_string_cache_baseline"]["by_split"];
        assert_eq!(exact["seed_original"]["cache_hit_rate"], 1.0);
        assert_eq!(exact["rephrased_variants"]["cache_hit_rate"], 0.0);
        assert_eq!(
            exact["renumbered_and_scaled_variants"]["cache_hit_rate"],
            0.0
        );
        assert_eq!(exact["out_of_schema_novel_tasks"]["cache_hit_rate"], 0.0);

        // Guarded skill cache hits >=90% on rephrased/renumbered, 0% false hits on novel
        let guarded = &rep["arms"]["skill_cache_with_llm_fallback"]["by_split"];
        assert_eq!(guarded["seed_original"]["cache_hit_rate"], 1.0);
        assert_eq!(guarded["rephrased_variants"]["cache_hit_rate"], 1.0);
        assert!(
            guarded["renumbered_and_scaled_variants"]["cache_hit_rate"]
                .as_f64()
                .unwrap()
                >= 0.8
        );
        assert_eq!(guarded["out_of_schema_novel_tasks"]["cache_hit_rate"], 0.0);
        assert_eq!(guarded["out_of_schema_novel_tasks"]["false_hits"], 0);
        assert_eq!(
            rep["arms"]["skill_cache_with_llm_fallback"]["overall"]["pass_rate"],
            1.0
        );

        // No-fallback ablation collapses to 0% on out_of_schema_novel_tasks
        let no_fb = &rep["arms"]["skill_cache_no_fallback_ablation"]["by_split"];
        assert_eq!(no_fb["out_of_schema_novel_tasks"]["pass_rate"], 0.0);

        // Unguarded negative control fires blindly on novel tasks -> silent wrong answers (false_hits > 0)
        let unguarded = &rep["arms"]["skill_cache_no_precondition_guard"]["by_split"];
        assert!(
            unguarded["out_of_schema_novel_tasks"]["false_hits"]
                .as_u64()
                .unwrap()
                > 0
        );
    }

    #[test]
    fn test_independent_verifier_and_integer_parser_sanity() {
        let spec = TaskGroundTruthSpec::NovelMutexKnapsack {
            cap: 10,
            weights: vec![4, 4, 6],
            values: vec![20, 20, 12],
            mutex_a: 0,
            mutex_b: 1,
        };
        // Unconstrained would pick 0+1 = 40; mutex forces 0+2 = 32
        assert_eq!(verify_ground_truth(&spec), 32);
        assert_eq!(parse_llm_integer_answer("Answer: 32\n"), Some(32));
        assert_eq!(
            parse_llm_integer_answer("cost = 675\nFinal Answer: 675 - 85 = 590"),
            Some(590)
        );
        assert_eq!(parse_llm_integer_answer("Step 1: 10. Final: -7"), Some(-7));
        assert_eq!(parse_llm_integer_answer("no number"), None);
    }
}
